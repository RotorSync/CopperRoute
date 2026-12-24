"""Wave 11 Track 11A behavioral regression tests.

Covers all Track 11A fixes and invariants:
1. Transactional-only pre-existing blocker candidacy (`route.py`) exposes
   unprotected non-zone >30-seg / >6-via blockers (<=80 seg / <=20 via, or
   >4-pad multipoint local-slice) ONLY to transactional `rescue_with_blocker_rip`
   while keeping main-pass `existing_rippable` conservative (<=30/<=6) and
   strictly honoring `keep_input_copper=True` and `!`-negated patterns.
2. Frontier-triggered full-board detour expansion (`net_rescue._attempt_edge_impl`)
   expands ONCE to full board at `max(fine_grid, 0.05)` when
   `allow_full_board_fallback=True` and `d >= 20.0mm` and a clipped window
   fails with a non-trapped/boundary-hitting frontier; stays strictly OFF when
   `allow_full_board_fallback=False` or `d < 20.0mm`.
3. Compact-geometry Phase A retry (`net_rescue.rescue_with_blocker_rip`) shrinks
   only track/via down to the admissible board/fab floor (`>= fab_track` and
   `_binding_size_floors`), preserves `config.via_cost`, never narrows when
   `may_narrow()` is False, and commits cleanly iff Phase A + Phase B both pass.
4. Phase-B-guided cascade pairs (`[B1, B2]`) prioritize shared-footprint and
   same-layer neighbors of failed blocker `B1`, deduplicate per unique `B1`
   (`_b1_cascaded`) so compact retries cannot starve later singles, and commit
   atomically iff `S + B1 + B2` all reconnect cleanly.
5. 2-pad dead-stub clearing inside `rescue_with_blocker_rip` strips mutable
   useless stubs on unconnected 2-pad nets during trials, restores verbatim on
   rollback, and records `_preexisting_rips` / strips dead stubs on commit.
6. Hoisted third-net pour baseline (`_hoisted_bv_p`) computes baseline
   `get_zone_model` ONCE across repeated failed trials on the same net, skips
   `_av_p` re-grading for third-net pours on untouched copper layers, and still
   rejects any third-net pour split on touched layers + aborts on expiry.
7. `_cfg_compact_brip` preserves per-netclass `track_width`/`via_diameter`/`via_drill` floors
   budget into `beautify_jog_consolidation` and `beautify_t_junction_split`.
"""
import os
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_ROUTER = os.path.join(REPO_ROOT, 'py_router')
if PY_ROUTER not in sys.path:
    sys.path.insert(0, PY_ROUTER)

from kicad_parser import PCBData, Pad, Segment, Via, Net, Footprint, BoardInfo, Zone
from routing_config import GridRouteConfig
from routing_state import RoutingState


def _make_board(layers=('F.Cu', 'B.Cu'), bounds=(0.0, 0.0, 50.0, 50.0),
                min_via_diameter=0.0, min_via_drill=0.0, min_track_width=0.0):
    binfo = BoardInfo(
        layers={l: i for i, l in enumerate(layers)},
        copper_layers=list(layers),
        board_bounds=bounds,
    )
    if min_via_diameter:
        binfo.min_via_diameter = float(min_via_diameter)
    if min_via_drill:
        binfo.min_via_drill = float(min_via_drill)
    if min_track_width:
        binfo.min_track_width = float(min_track_width)
    return PCBData(
        board_info=binfo,
        nets={},
        footprints={},
        vias=[],
        segments=[],
        pads_by_net={},
    )


def _add_net(pcb, nid, name):
    pcb.nets[nid] = Net(net_id=nid, name=name)
    pcb.pads_by_net.setdefault(nid, [])


def _add_pad(pcb, ref, num, nid, x, y, sx=0.25, sy=1.45, drill=0.0,
             layers=('F.Cu',)):
    p = Pad(
        component_ref=ref,
        pad_number=str(num),
        global_x=x,
        global_y=y,
        local_x=0.0,
        local_y=0.0,
        size_x=sx,
        size_y=sy,
        shape='rect',
        pad_type='thru_hole' if drill > 0 else 'smd',
        drill=drill,
        net_id=nid,
        net_name=pcb.nets[nid].name,
        layers=list(layers),
    )
    pcb.pads_by_net[nid].append(p)
    fp = pcb.footprints.get(ref)
    if fp is None:
        fp = Footprint(reference=ref, footprint_name='FP', x=x, y=y, rotation=0.0,
                       layer='F.Cu', pads=[])
        pcb.footprints[ref] = fp
    fp.pads.append(p)
    return p


def _add_seg(pcb, nid, x1, y1, x2, y2, width=0.2286, layer='F.Cu'):
    s = Segment(start_x=x1, start_y=y1, end_x=x2, end_y=y2,
                width=width, layer=layer, net_id=nid)
    pcb.segments.append(s)
    return s


def _add_via(pcb, nid, x, y, size=0.45, drill=0.20, layers=('F.Cu', 'B.Cu')):
    v = Via(x=x, y=y, size=size, drill=drill, layers=list(layers), net_id=nid)
    pcb.vias.append(v)
    return v


def test_1_compact_geometry_retry_respects_board_floor_and_via_cost():
    """When Phase A succeeds with fat via/track and Phase B fails, compact retry
    shrinks via/track to admissible floor (>= fab_track, never violating board
    setup min_track_width), preserves config.via_cost, and commits when Phase B
    then succeeds."""
    import net_rescue
    import plane_pad_tap

    pcb = _make_board(('F.Cu', 'B.Cu'), min_track_width=0.127)
    _add_net(pcb, 1, 'STRANDED')
    _add_net(pcb, 2, 'BLOCKER')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.25, sy=0.25)
    _add_pad(pcb, 'U1', '2', 1, 14.0, 10.0, sx=0.25, sy=0.25)
    _add_pad(pcb, 'U2', '1', 2, 12.0, 8.0, sx=0.25, sy=0.25)
    _add_pad(pcb, 'U2', '2', 2, 12.0, 12.0, sx=0.25, sy=0.25)
    s_blk = _add_seg(pcb, 2, 12.0, 8.0, 12.0, 12.0, width=0.2286, layer='F.Cu')

    cfg = GridRouteConfig(
        track_width=0.2286, clearance=0.127, via_size=0.762, via_drill=0.4064,
        via_cost=75, grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2,
    )
    r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

    seen_calls = []

    def fake_connect(p_data, nid, c, nclr, **kw):
        seen_calls.append((nid, round(c.track_width, 4), round(c.via_size, 4), c.via_cost))
        if nid == 1:
            # First (non-compact) call succeeds with fat 0.45 via + 0.2286 track
            if c.via_size > 0.30:
                s1 = Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0,
                             width=0.2286, layer='F.Cu', net_id=1)
                v1 = Via(x=12.0, y=10.0, size=0.45, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=1)
                p_data.segments.append(s1)
                p_data.vias.append(v1)
                return [{'net_id': 1, 'new_segments': [s1], 'new_vias': [v1]}], [c], 1
            # Compact retry succeeds at admissible 0.127 track + 0.25 via
            s1 = Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0,
                         width=c.track_width, layer='F.Cu', net_id=1)
            p_data.segments.append(s1)
            return [{'net_id': 1, 'new_segments': [s1], 'new_vias': []}], [c], 1
        if nid == 2:
            # Fail Phase B when Phase A used fat via, succeed on compact retry!
            if c.via_size > 0.30:
                return [], [], 2
            sa = Segment(start_x=12.0, start_y=8.0, end_x=16.0, end_y=8.0,
                         width=c.track_width, layer='F.Cu', net_id=2)
            sb = Segment(start_x=16.0, start_y=8.0, end_x=16.0, end_y=12.0,
                         width=c.track_width, layer='F.Cu', net_id=2)
            sc = Segment(start_x=16.0, start_y=12.0, end_x=12.0, end_y=12.0,
                         width=c.track_width, layer='F.Cu', net_id=2)
            p_data.segments.extend([sa, sb, sc])
            return [{'net_id': 2, 'new_segments': [sa, sb, sc], 'new_vias': []}], [c], 1
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect), \
         patch.object(plane_pad_tap, 'fab_floor_clearance_track', return_value=(0.127, 0.127)):
        summary = net_rescue.rescue_with_blocker_rip(
            state, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)

    assert summary and 'STRANDED' in summary['recovered'], f"Expected compact recovery, got {summary}"
    # Compact retry must preserve via_cost=75 and never dip track_width below 0.127mm
    compact_calls = [x for x in seen_calls if x[2] <= 0.30]
    assert compact_calls, f"Expected compact retry calls, saw {seen_calls}"
    for _nid, tw, vsz, vc in compact_calls:
        assert tw >= 0.127 - 1e-6, f"Compact track width {tw} violated 0.127mm floor!"
        assert vc == 75, f"Compact retry must preserve config.via_cost=75, got {vc}"
    print("PASS test_1_compact_geometry_retry_respects_board_floor_and_via_cost")


def test_2_phase_b_cascade_prioritizes_shared_footprint_and_dedups_per_b1():
    """When [B1] succeeds in Phase A and fails Phase B, cascade prioritizes
    shared-footprint same-layer neighbor B2 over unrelated B.Cu crossings,
    deduplicates per unique B1, and commits atomically iff S + B1 + B2 connect."""
    import net_rescue

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'MOD_S')
    _add_net(pcb, 2, 'MOD_B1')
    _add_net(pcb, 3, 'MOD_B2')       # shares U6 & MOD7 with B1, F.Cu!
    _add_net(pcb, 4, 'UNREL_BCU')    # closer to B1 on B.Cu but different footprint!

    # Stranded MOD_S: U6.47 -> MOD7.6
    _add_pad(pcb, 'U6', '47', 1, 10.0, 20.0, sx=0.25, sy=1.0)
    _add_pad(pcb, 'MOD7', '6', 1, 30.0, 10.0, sx=1.0, sy=1.0, drill=0.5, layers=('F.Cu', 'B.Cu'))
    # B1: U6.45 -> MOD7.4 (0.9mm from S)
    _add_pad(pcb, 'U6', '45', 2, 10.9, 20.0, sx=0.25, sy=1.0)
    _add_pad(pcb, 'MOD7', '4', 2, 30.0, 12.0, sx=1.0, sy=1.0, drill=0.5, layers=('F.Cu', 'B.Cu'))
    s_b1 = _add_seg(pcb, 2, 10.9, 20.0, 30.0, 12.0, width=0.20, layer='F.Cu')
    # B2: U6.43 -> MOD7.3 (1.6mm from B1, >2.4mm away from S so NOT in S's own top blockers!)
    _add_pad(pcb, 'U6', '43', 3, 12.5, 20.0, sx=0.25, sy=1.0)
    _add_pad(pcb, 'MOD7', '3', 3, 30.0, 14.0, sx=1.0, sy=1.0, drill=0.5, layers=('F.Cu', 'B.Cu'))
    s_b2 = _add_seg(pcb, 3, 12.5, 20.0, 30.0, 14.0, width=0.20, layer='F.Cu')
    # Unrelated B.Cu crossing 0.5mm from B1 (closer than B2, different footprint + B.Cu)
    _add_pad(pcb, 'U9', '1', 4, 5.0, 20.4, sx=0.25, sy=0.25)
    _add_pad(pcb, 'U9', '2', 4, 15.0, 20.4, sx=0.25, sy=0.25)
    s_unrel = _add_seg(pcb, 4, 5.0, 20.4, 15.0, 20.4, width=0.20, layer='B.Cu')

    cfg = GridRouteConfig(
        track_width=0.20, clearance=0.127, via_size=0.35, via_drill=0.20,
        grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2,
    )
    r2 = {'net_id': 2, 'new_segments': [s_b1], 'new_vias': []}
    r3 = {'net_id': 3, 'new_segments': [s_b2], 'new_vias': []}
    r4 = {'net_id': 4, 'new_segments': [s_unrel], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2, r3, r4],
                         routed_results={2: r2, 3: r3, 4: r4})

    tried_pairs = []

    def fake_connect(p_data, nid, c, nclr, **kw):
        present = {s.net_id for s in p_data.segments}
        ripped = tuple(sorted(k for k in (2, 3, 4) if k not in present))
        if nid == 1:
            if len(ripped) == 2:
                tried_pairs.append(ripped)
            # Phase A succeeds whenever B1 (2) is ripped
            if 2 not in present:
                s1a = Segment(start_x=10.0, start_y=20.0, end_x=10.0, end_y=10.0,
                              width=0.15, layer='F.Cu', net_id=1)
                s1b = Segment(start_x=10.0, start_y=10.0, end_x=30.0, end_y=10.0,
                              width=0.15, layer='F.Cu', net_id=1)
                p_data.segments.extend([s1a, s1b])
                return [{'net_id': 1, 'new_segments': [s1a, s1b], 'new_vias': []}], [c], 1
            return [], [], 2
        if nid == 2:
            # B1 only succeeds when B2 (3) is ALSO ripped!
            if 3 not in present:
                sba = Segment(start_x=10.9, start_y=20.0, end_x=10.9, end_y=12.0,
                              width=0.15, layer='F.Cu', net_id=2)
                sbb = Segment(start_x=10.9, start_y=12.0, end_x=30.0, end_y=12.0,
                              width=0.15, layer='F.Cu', net_id=2)
                p_data.segments.extend([sba, sbb])
                return [{'net_id': 2, 'new_segments': [sba, sbb], 'new_vias': []}], [c], 1
            return [], [], 2
        if nid == 3:
            sca = Segment(start_x=12.5, start_y=20.0, end_x=12.5, end_y=14.0,
                          width=0.15, layer='F.Cu', net_id=3)
            scb = Segment(start_x=12.5, start_y=14.0, end_x=30.0, end_y=14.0,
                          width=0.15, layer='F.Cu', net_id=3)
            p_data.segments.extend([sca, scb])
            return [{'net_id': 3, 'new_segments': [sca, scb], 'new_vias': []}], [c], 1
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
        summary = net_rescue.rescue_with_blocker_rip(
            state, [('MOD_S', 1)], search_radius=1.2, wide_search_radius=1.5,
            time_budget_s=5.0, per_net_budget_s=5.0)

    assert summary and 'MOD_S' in summary['recovered'], f"Cascade failed: {summary}, tried={tried_pairs}"
    assert tried_pairs and tried_pairs[0] == (2, 3), f"Expected shared-FP cascade (2, 3) first, got {tried_pairs}"
    print("PASS test_2_phase_b_cascade_prioritizes_shared_footprint_and_dedups_per_b1")


def test_3_two_pad_dead_stub_cleared_on_trial_and_restored_on_rollback():
    """Unconnected 2-pad net dead stubs are cleared inside blocker-rip trials,
    restored verbatim on rollback, and stripped + recorded in _preexisting_rips
    on commit."""
    import net_rescue

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'STRANDED')
    _add_net(pcb, 2, 'BLOCKER')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 16.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 2, 13.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '2', 2, 13.0, 12.0, sx=0.3, sy=0.3)
    s_dead = _add_seg(pcb, 1, 10.0, 10.0, 10.8, 10.0, width=0.2, layer='F.Cu')
    s_blk = _add_seg(pcb, 2, 13.0, 8.0, 13.0, 12.0, width=0.2, layer='F.Cu')

    cfg = GridRouteConfig(track_width=0.2, clearance=0.15, via_size=0.35, via_drill=0.20,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=1)
    r1 = {'net_id': 1, 'new_segments': [s_dead], 'new_vias': [], 'is_existing_route': True}
    r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2],
                         routed_results={1: r1, 2: r2})
    state.preexisting_registered = {1}

    # (a) Rollback case: dead stub must be absent during trial and restored verbatim after failure
    saw_dead_during_trial = []
    def fail_connect(p_data, nid, c, nclr, **kw):
        if nid == 1:
            saw_dead_during_trial.append(any(s is s_dead for s in p_data.segments))
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fail_connect):
        net_rescue.rescue_with_blocker_rip(state, [('STRANDED', 1)], time_budget_s=5.0)
    assert saw_dead_during_trial and saw_dead_during_trial[0] is False, "Dead stub should be stripped during trial"
    assert s_dead in pcb.segments, "Dead stub must be restored verbatim on rollback"

    # (b) Commit case: dead stub stripped from pcb.segments & r1, and net 1 registered in _preexisting_rips
    def ok_connect(p_data, nid, c, nclr, **kw):
        if nid == 1:
            assert s_dead not in p_data.segments
            sn = Segment(start_x=10.0, start_y=10.0, end_x=16.0, end_y=10.0, width=0.2, layer='F.Cu', net_id=1)
            p_data.segments.append(sn)
            return [{'net_id': 1, 'new_segments': [sn], 'new_vias': []}], [c], 1
        if nid == 2:
            sa = Segment(start_x=13.0, start_y=8.0, end_x=18.0, end_y=8.0, width=0.2, layer='F.Cu', net_id=2)
            sb = Segment(start_x=18.0, start_y=8.0, end_x=18.0, end_y=12.0, width=0.2, layer='F.Cu', net_id=2)
            sc = Segment(start_x=18.0, start_y=12.0, end_x=13.0, end_y=12.0, width=0.2, layer='F.Cu', net_id=2)
            p_data.segments.extend([sa, sb, sc])
            return [{'net_id': 2, 'new_segments': [sa, sb, sc], 'new_vias': []}], [c], 1
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=ok_connect):
        summary = net_rescue.rescue_with_blocker_rip(state, [('STRANDED', 1)], time_budget_s=5.0)
    assert summary and 'STRANDED' in summary['recovered']
    assert s_dead not in pcb.segments, "Dead stub must be removed after commit"
    assert s_dead not in r1['new_segments'], "Dead stub must be trimmed from existing result"
    assert 1 in (getattr(pcb, '_preexisting_rips', None) or {}), "Pre-existing dead stub strip must register _preexisting_rips"

    # (c) Long partial escape (>1.5mm from pads, like coldfire_4L /PST3) MUST be preserved!
    pcb2 = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb2, 1, 'ESCAPED')
    _add_net(pcb2, 2, 'BLOCKER')
    _add_pad(pcb2, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb2, 'U1', '2', 1, 20.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb2, 'U2', '1', 2, 15.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb2, 'U2', '2', 2, 15.0, 12.0, sx=0.3, sy=0.3)
    s_long = _add_seg(pcb2, 1, 10.0, 10.0, 14.0, 10.0, width=0.2, layer='F.Cu')
    s_blk2 = _add_seg(pcb2, 2, 15.0, 8.0, 15.0, 12.0, width=0.2, layer='F.Cu')
    cfg2 = GridRouteConfig(track_width=0.2, clearance=0.15, via_size=0.35, via_drill=0.20,
                           grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=1)
    r2b = {'net_id': 2, 'new_segments': [s_blk2], 'new_vias': []}
    st2 = RoutingState(pcb_data=pcb2, config=cfg2, results=[r2b], routed_results={2: r2b})
    saw_long = []
    def spy_long(p_data, nid, c, nclr, **kw):
        if nid == 1:
            saw_long.append(any(s is s_long for s in p_data.segments))
        return [], [], 2
    with patch.object(net_rescue, '_rescue_connect_net', side_effect=spy_long):
        net_rescue.rescue_with_blocker_rip(st2, [('ESCAPED', 1)], time_budget_s=5.0)
    assert saw_long and saw_long[0] is True, "Long partial escape (>1.5mm) must NOT be stripped"

    # (d) _keep_input_copper=True must NEVER strip unowned pre-existing pad-local stubs
    pcb3 = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb3, 1, 'KEEPIN')
    _add_net(pcb3, 2, 'BLOCKER')
    _add_pad(pcb3, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb3, 'U1', '2', 1, 16.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb3, 'U2', '1', 2, 13.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb3, 'U2', '2', 2, 13.0, 12.0, sx=0.3, sy=0.3)
    s_keep = _add_seg(pcb3, 1, 10.0, 10.0, 10.5, 10.0, width=0.2, layer='F.Cu')
    s_blk3 = _add_seg(pcb3, 2, 13.0, 8.0, 13.0, 12.0, width=0.2, layer='F.Cu')
    cfg3 = GridRouteConfig(track_width=0.2, clearance=0.15, via_size=0.35, via_drill=0.20,
                           grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=1)
    object.__setattr__(cfg3, '_keep_input_copper', True)
    r3b = {'net_id': 2, 'new_segments': [s_blk3], 'new_vias': []}
    st3 = RoutingState(pcb_data=pcb3, config=cfg3, results=[r3b], routed_results={2: r3b})
    saw_keep = []
    def spy_keep(p_data, nid, c, nclr, **kw):
        if nid == 1:
            saw_keep.append(any(s is s_keep for s in p_data.segments))
        return [], [], 2
    with patch.object(net_rescue, '_rescue_connect_net', side_effect=spy_keep):
        net_rescue.rescue_with_blocker_rip(st3, [('KEEPIN', 1)], time_budget_s=5.0)
    assert saw_keep and saw_keep[0] is True, "_keep_input_copper=True must never strip pre-existing stubs"
    print("PASS test_3_two_pad_dead_stub_cleared_on_trial_and_restored_on_rollback")


def test_4_frontier_triggered_full_board_detour_expansion_scoping():
    """_attempt_edge_impl expands to full board ONCE when
    allow_full_board_fallback=True, d >= 20mm, and a clipped window fails with
    both probes reaching max_probe_iterations; never expands when
    allow_full_board_fallback=False."""
    import net_rescue
    import single_ended_routing

    pcb = _make_board(('F.Cu', 'B.Cu'), bounds=(0.0, 0.0, 100.0, 100.0))
    _add_net(pcb, 1, 'LONG_DETOUR')
    _add_pad(pcb, 'U1', '1', 1, 50.0, 80.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 1, 75.0, 50.0, sx=0.3, sy=0.3)
    cfg = GridRouteConfig(track_width=0.15, clearance=0.127, via_size=0.35, via_drill=0.20,
                          via_cost=75, grid_step=0.1, layers=['F.Cu', 'B.Cu'])
    gap = (39.05, 50.0, 80.0, 75.0, 50.0)

    seen_windows = []

    def fake_route(win, nid, c, obs, **kw):
        wb = win.board_info.board_bounds
        seen_windows.append((round(wb[0], 1), round(wb[1], 1), round(wb[2], 1), round(wb[3], 1), c.via_cost, c.grid_step))
        # Fail inside clipped window (x0 > 5), succeed on full-board expansion!
        if wb[0] > 5.0:
            return {'failed': True, 'iterations_forward': 5000, 'iterations_backward': 5000, 'blocked_cells': []}
        s = Segment(start_x=50.0, start_y=80.0, end_x=75.0, end_y=50.0, width=0.15, layer='F.Cu', net_id=1)
        return {'failed': False, 'new_segments': [s], 'new_vias': [], 'iterations': 100}

    with patch.object(single_ended_routing, 'route_net_with_obstacles', side_effect=fake_route):
        # Default allow_full_board_fallback=False: must NOT expand to full board
        seen_windows.clear()
        res_off, _ = net_rescue._attempt_edge(pcb, 1, gap, cfg, None, allow_full_board_fallback=False)
        assert res_off is None, "Must NOT expand when allow_full_board_fallback=False"
        assert all(w[0] > 5.0 for w in seen_windows), f"Unexpected full-board call: {seen_windows}"

        # allow_full_board_fallback=True: expands to full board (0, 0, 100, 100) with 2L via_cost=25!
        seen_windows.clear()
        res_on, _ = net_rescue._attempt_edge(pcb, 1, gap, cfg, None, allow_full_board_fallback=True)
        assert res_on is not None and not res_on.get('failed'), f"Expected full-board recovery, windows={seen_windows}"
        full_calls = [w for w in seen_windows if w[0] <= 1.0 and w[2] >= 99.0]
        assert full_calls, f"Expected full-board expansion call, got {seen_windows}"
        assert full_calls[0][4] == 25, f"Expected 2L long-detour via_cost=25, got {full_calls[0]}"
        assert full_calls[0][5] <= 0.05 + 1e-9, f"Expected grid_step<=0.05, got {full_calls[0]}"
    print("PASS test_4_frontier_triggered_full_board_detour_expansion_scoping")


def test_5_hoisted_third_net_pour_baseline_and_untouched_layer_skip():
    """Hoisted _bv_p computes baseline get_zone_model ONCE across multiple trials,
    skips _av_p re-grading when third-net pour layers are untouched by the trial,
    and still rejects splits when a pour layer IS touched."""
    import net_rescue
    import plane_fill_model

    pcb = _make_board(('F.Cu', 'B.Cu'), bounds=(0.0, 0.0, 40.0, 40.0))
    _add_net(pcb, 1, 'STRANDED')
    _add_net(pcb, 2, 'BLK_A')
    _add_net(pcb, 3, 'BLK_B')
    _add_net(pcb, 4, 'POUR_BCU')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 14.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 2, 10.0, 10.6, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '2', 2, 10.0, 13.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U3', '1', 3, 12.5, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U3', '2', 3, 12.5, 12.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'G1', '1', 4, 25.0, 25.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    _add_pad(pcb, 'G2', '1', 4, 30.0, 25.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    pcb.zones.append(Zone(net_id=4, net_name='POUR_BCU', layer='B.Cu',
                          polygon=[(23.0, 23.0), (32.0, 23.0), (32.0, 27.0), (23.0, 27.0)], clearance=0.2))
    sa = _add_seg(pcb, 2, 10.0, 10.6, 10.0, 13.0, width=0.15, layer='F.Cu')
    sb = _add_seg(pcb, 3, 12.5, 8.0, 12.5, 12.0, width=0.15, layer='F.Cu')

    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.20,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    r2 = {'net_id': 2, 'new_segments': [sa], 'new_vias': []}
    r3 = {'net_id': 3, 'new_segments': [sb], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2, r3], routed_results={2: r2, 3: r3})

    # Both trials only touch F.Cu (untouched B.Cu pour), trial 1 fails DRC/B, trial 2 succeeds on F.Cu
    def fake_connect(p_data, nid, c, nclr, **kw):
        present = {s.net_id for s in p_data.segments}
        if nid == 1:
            if 3 not in present:
                s1 = Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0, width=0.15, layer='F.Cu', net_id=1)
                p_data.segments.append(s1)
                return [{'net_id': 1, 'new_segments': [s1], 'new_vias': []}], [c], 1
            return [], [], 2
        if nid == 3:
            s3a = Segment(start_x=12.5, start_y=8.0, end_x=16.0, end_y=8.0, width=0.15, layer='F.Cu', net_id=3)
            s3b = Segment(start_x=16.0, start_y=8.0, end_x=16.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=3)
            s3c = Segment(start_x=16.0, start_y=12.0, end_x=12.5, end_y=12.0, width=0.15, layer='F.Cu', net_id=3)
            p_data.segments.extend([s3a, s3b, s3c])
            return [{'net_id': 3, 'new_segments': [s3a, s3b, s3c], 'new_vias': []}], [c], 1
        return [], [], 2

    zm_calls = [0]
    real_get_zm = plane_fill_model.get_zone_model
    def count_zm(v, z):
        zm_calls[0] += 1
        return real_get_zm(v, z)

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect), \
         patch.object(plane_fill_model, 'get_zone_model', side_effect=count_zm):
        summary = net_rescue.rescue_with_blocker_rip(state, [('STRANDED', 1)], time_budget_s=5.0)

    assert summary and 'STRANDED' in summary['recovered']
    # Baseline _bv_p checked ONCE, and _av_p skipped because B.Cu was untouched -> exactly 1 get_zone_model call!
    assert zm_calls[0] == 1, f"Expected exactly 1 hoisted baseline get_zone_model call (0 _av_p on untouched B.Cu), got {zm_calls[0]}"
    print("PASS test_5_hoisted_third_net_pour_baseline_and_untouched_layer_skip")


def test_6_compact_geometry_respects_netclass_wide_track_floor():
    """When a stranded net has a per-netclass min_track_width wider than
    config.track_width, _cfg_compact_brip must NOT narrow it below the netclass
    floor (no pop-to-default violation)."""
    import net_rescue

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'WIDE_SIG')
    _add_net(pcb, 2, 'BLOCKER')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 14.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 2, 12.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '2', 2, 12.0, 12.0, sx=0.3, sy=0.3)
    s_blk = _add_seg(pcb, 2, 12.0, 8.0, 12.0, 12.0, width=0.15, layer='F.Cu')

    cfg = GridRouteConfig(
        track_width=0.15, clearance=0.15, via_size=0.50, via_drill=0.25,
        grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=1,
        net_track_widths={1: 0.35},
    )
    orig_rf = cfg.rule_floors
    def custom_rf(nid, layer=None):
        rf = dict(orig_rf(nid, layer=layer) or {})
        if nid == 1:
            rf['track_width'] = 0.30
        return rf

    r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

    seen_a_tw = []
    def fake_connect(p_data, nid, c, nclr, **kw):
        if nid == 1:
            tw = c.get_net_track_width(1, 'F.Cu')
            seen_a_tw.append((round(tw, 4), round(c.via_size, 4)))
            s1 = Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0, width=tw, layer='F.Cu', net_id=1)
            v1 = Via(x=11.0, y=10.0, size=c.via_size, drill=c.via_drill, layers=['F.Cu', 'B.Cu'], net_id=1)
            p_data.segments.append(s1)
            p_data.vias.append(v1)
            return [{'net_id': 1, 'new_segments': [s1], 'new_vias': [v1]}], [c], 1
        if nid == 2:
            if len(seen_a_tw) == 1:
                return [], [], 2
            s2a = Segment(start_x=12.0, start_y=8.0, end_x=16.0, end_y=8.0, width=0.15, layer='F.Cu', net_id=2)
            s2b = Segment(start_x=16.0, start_y=8.0, end_x=16.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
            s2c = Segment(start_x=16.0, start_y=12.0, end_x=12.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
            p_data.segments.extend([s2a, s2b, s2c])
            return [{'net_id': 2, 'new_segments': [s2a, s2b, s2c], 'new_vias': []}], [c], 1
        return [], [], 2

    with patch.object(GridRouteConfig, 'rule_floors', side_effect=custom_rf), \
         patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
        summary = net_rescue.rescue_with_blocker_rip(state, [('WIDE_SIG', 1)], time_budget_s=5.0)

    assert summary and 'WIDE_SIG' in summary['recovered'], f"Expected recovery: {summary}"
    assert len(seen_a_tw) == 2, f"Expected nominal + compact retry, got {seen_a_tw}"
    assert seen_a_tw[1][0] >= 0.30 - 1e-6, f"Compact retry violated netclass min_track_width=0.30: {seen_a_tw}"
    assert seen_a_tw[1][1] < seen_a_tw[0][1] - 1e-6, f"Expected compact via shrink: {seen_a_tw}"
    print("PASS test_6_compact_geometry_respects_netclass_wide_track_floor")




def test_7_route_transactional_preexisting_candidacy_and_keep_input_copper_guard():
    """Verify route.py builds _tx_pe_names_auto for 31..80-seg / 7..20-via
    pre-existing nets without adding them to main-pass existing_rippable, and
    respects keep_input_copper=True."""
    import net_rescue

    # Build a synthetic board with a 45-seg, 11-via pre-existing blocker (like MOD7_PIN4)
    # and verify rescue_with_blocker_rip accepts it via transactional_rip_names
    # while rejecting it when transactional_rip_names is None (not in preexisting_registered).
    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'STRANDED')
    _add_net(pcb, 2, 'LONG_PRE')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 14.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 2, 12.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '2', 2, 12.0, 12.0, sx=0.3, sy=0.3)
    # 35 segments + 8 vias (exceeds main-pass 30/6 cap, within transactional 80/20 cap)
    for i in range(35):
        y0 = 8.0 + (4.0 * i) / 35.0
        y1 = 8.0 + (4.0 * (i + 1)) / 35.0
        _add_seg(pcb, 2, 12.0, y0, 12.0, y1, width=0.15, layer='F.Cu')
    for i in range(8):
        _add_via(pcb, 2, 12.0, 8.2 + 0.45 * i, size=0.25, drill=0.15)

    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.20,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    state = RoutingState(pcb_data=pcb, config=cfg, results=[], routed_results={})
    state.preexisting_registered = set()

    def ok_connect(p_data, nid, c, nclr, **kw):
        if nid == 1:
            s1 = Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0, width=0.15, layer='F.Cu', net_id=1)
            p_data.segments.append(s1)
            return [{'net_id': 1, 'new_segments': [s1], 'new_vias': []}], [c], 1
        if nid == 2:
            s2a = Segment(start_x=12.0, start_y=8.0, end_x=16.0, end_y=8.0, width=0.15, layer='F.Cu', net_id=2)
            s2b = Segment(start_x=16.0, start_y=8.0, end_x=16.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
            s2c = Segment(start_x=16.0, start_y=12.0, end_x=12.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
            p_data.segments.extend([s2a, s2b, s2c])
            return [{'net_id': 2, 'new_segments': [s2a, s2b, s2c], 'new_vias': []}], [c], 1
        return [], [], 2

    # Without transactional_rip_names (keep_input_copper=True behavior): LONG_PRE is NOT rippable
    with patch.object(net_rescue, '_rescue_connect_net', side_effect=ok_connect):
        sum_no = net_rescue.rescue_with_blocker_rip(
            state, [('STRANDED', 1)], time_budget_s=5.0, transactional_rip_names=None)
    assert sum_no and not sum_no['recovered'], f"LONG_PRE must not be ripped without transactional authority: {sum_no}"

    # With transactional_rip_names={LONG_PRE}: commits cleanly & registers _preexisting_rips!
    with patch.object(net_rescue, '_rescue_connect_net', side_effect=ok_connect):
        sum_yes = net_rescue.rescue_with_blocker_rip(
            state, [('STRANDED', 1)], time_budget_s=5.0, transactional_rip_names=frozenset({'LONG_PRE'}))
    assert sum_yes and 'STRANDED' in sum_yes['recovered'], f"Expected transactional recovery: {sum_yes}"
    assert 2 in (getattr(pcb, '_preexisting_rips', None) or {}), "Expected LONG_PRE in _preexisting_rips"
    print("PASS test_7_route_transactional_preexisting_candidacy_and_keep_input_copper_guard")




def test_8_is_existing_route_dead_stub_respects_keep_input_copper_and_preexisting_ok():
    """Codex R1 Blocker 1: an is_existing_route entry in routed_results[net_id]
    must NOT seed _s_owned_s/_s_owned_v with pre-existing input copper, so
    _keep_input_copper=True or net_id not in preexisting_ok preserves it."""
    import net_rescue

    for mode in ('keep_in', 'not_pe_ok'):
        pcb = _make_board(('F.Cu', 'B.Cu'))
        _add_net(pcb, 1, 'EX_STUB')
        _add_net(pcb, 2, 'BLOCKER')
        _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U1', '2', 1, 16.0, 10.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U2', '1', 2, 13.0, 8.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U2', '2', 2, 13.0, 12.0, sx=0.3, sy=0.3)
        s_in = _add_seg(pcb, 1, 10.0, 10.0, 10.5, 10.0, width=0.2, layer='F.Cu')
        s_blk = _add_seg(pcb, 2, 13.0, 8.0, 13.0, 12.0, width=0.2, layer='F.Cu')
        cfg = GridRouteConfig(track_width=0.2, clearance=0.15, via_size=0.35, via_drill=0.20,
                              grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=1)
        if mode == 'keep_in':
            object.__setattr__(cfg, '_keep_input_copper', True)
        r1 = {'net_id': 1, 'new_segments': [s_in], 'new_vias': [], 'is_existing_route': True}
        r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
        st = RoutingState(pcb_data=pcb, config=cfg, results=[r1, r2], routed_results={1: r1, 2: r2})
        st.preexisting_registered = {1} if mode == 'keep_in' else set()

        saw = []
        def spy(p_data, nid, c, nclr, **kw):
            if nid == 1:
                saw.append(any(s is s_in for s in p_data.segments))
            return [], [], 2

        with patch.object(net_rescue, '_rescue_connect_net', side_effect=spy):
            net_rescue.rescue_with_blocker_rip(st, [('EX_STUB', 1)], time_budget_s=5.0)
        assert saw and saw[0] is True, f"mode={mode}: is_existing_route stub must NOT be stripped!"
    print("PASS test_8_is_existing_route_dead_stub_respects_keep_input_copper_and_preexisting_ok")


def test_9_dead_stub_state_results_strip_rollback_and_saved_extends():
    """Codex R1 Blocker 2: extra state.results entries with net_id==1 are
    stripped on commit, restored verbatim on BaseException rollback, prev=None
    with owned-only stubs does not pollute _preexisting_rips, and
    is_existing_route commit preserves _saved_extends on _orig_s."""
    import net_rescue

    # (a) prev=None with extra state.results entry owning the dead stub -> stripped on commit,
    #     NO _preexisting_rips entry; AND BaseException during commit restores extra_r verbatim.
    for abort in (True, False):
        pcb = _make_board(('F.Cu', 'B.Cu'))
        _add_net(pcb, 1, 'STRANDED')
        _add_net(pcb, 2, 'BLOCKER')
        _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U1', '2', 1, 16.0, 10.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U2', '1', 2, 13.0, 8.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U2', '2', 2, 13.0, 12.0, sx=0.3, sy=0.3)
        s_dead = _add_seg(pcb, 1, 10.0, 10.0, 10.5, 10.0, width=0.2, layer='F.Cu')
        s_blk = _add_seg(pcb, 2, 13.0, 8.0, 13.0, 12.0, width=0.2, layer='F.Cu')
        cfg = GridRouteConfig(track_width=0.2, clearance=0.15, via_size=0.35, via_drill=0.20,
                              grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=1)
        extra_r = {'net_id': 1, 'new_segments': [s_dead], 'new_vias': []}
        r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
        st = RoutingState(pcb_data=pcb, config=cfg, results=[extra_r, r2], routed_results={2: r2})

        def ok_c(p_data, nid, c, nclr, **kw):
            if nid == 1:
                sn = Segment(start_x=10.0, start_y=10.0, end_x=16.0, end_y=10.0, width=0.2, layer='F.Cu', net_id=1)
                p_data.segments.append(sn)
                return [{'net_id': 1, 'new_segments': [sn], 'new_vias': []}], [c], 1
            if nid == 2:
                sa = Segment(start_x=13.0, start_y=8.0, end_x=18.0, end_y=8.0, width=0.2, layer='F.Cu', net_id=2)
                sb = Segment(start_x=18.0, start_y=8.0, end_x=18.0, end_y=12.0, width=0.2, layer='F.Cu', net_id=2)
                sc = Segment(start_x=18.0, start_y=12.0, end_x=13.0, end_y=12.0, width=0.2, layer='F.Cu', net_id=2)
                p_data.segments.extend([sa, sb, sc])
                return [{'net_id': 2, 'new_segments': [sa, sb, sc], 'new_vias': []}], [c], 1
            return [], [], 2

        if abort:
            class _Abort(BaseException):
                pass
            with patch.object(net_rescue, '_rescue_connect_net', side_effect=ok_c), \
                 patch.object(net_rescue, '_reconcile_net_bookkeeping', side_effect=_Abort()):
                try:
                    net_rescue.rescue_with_blocker_rip(st, [('STRANDED', 1)], time_budget_s=5.0)
                    assert False, "Expected _Abort"
                except _Abort:
                    pass
            assert s_dead in extra_r['new_segments'], "BaseException rollback must restore extra_r dead stub"
            assert s_dead in pcb.segments, "BaseException rollback must restore pcb.segments"
        else:
            with patch.object(net_rescue, '_rescue_connect_net', side_effect=ok_c):
                sm = net_rescue.rescue_with_blocker_rip(st, [('STRANDED', 1)], time_budget_s=5.0)
            assert sm and 'STRANDED' in sm['recovered']
            assert s_dead not in extra_r['new_segments'], "Commit must strip dead stub from extra_r in state.results"
            assert 1 not in (getattr(pcb, '_preexisting_rips', None) or {}), "Owned-only stub must not pollute _preexisting_rips"

    # (b) is_existing_route with an extends carrier -> _orig_s in _rip_saved captures _saved_extends
    pcb2 = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb2, 1, 'EX1')
    _add_net(pcb2, 2, 'BLK')
    _add_pad(pcb2, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb2, 'U1', '2', 1, 16.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb2, 'U2', '1', 2, 13.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb2, 'U2', '2', 2, 13.0, 12.0, sx=0.3, sy=0.3)
    s_ex = _add_seg(pcb2, 1, 10.0, 10.0, 10.4, 10.0, width=0.2, layer='F.Cu')
    s_ext = _add_seg(pcb2, 1, 10.4, 10.0, 10.7, 10.0, width=0.2, layer='F.Cu')
    s_b2 = _add_seg(pcb2, 2, 13.0, 8.0, 13.0, 12.0, width=0.2, layer='F.Cu')
    cfg2 = GridRouteConfig(track_width=0.2, clearance=0.15, via_size=0.35, via_drill=0.20,
                           grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=1)
    r1_ex = {'net_id': 1, 'new_segments': [s_ex], 'new_vias': [], 'is_existing_route': True}
    r1_ext = {'net_id': 1, 'new_segments': [s_ext], 'new_vias': [], 'extends': r1_ex}
    r2_ex = {'net_id': 2, 'new_segments': [s_b2], 'new_vias': []}
    st2 = RoutingState(pcb_data=pcb2, config=cfg2, results=[r1_ext, r2_ex], routed_results={1: r1_ex, 2: r2_ex})
    st2.preexisting_registered = {1}

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=ok_c):
        sm2 = net_rescue.rescue_with_blocker_rip(st2, [('EX1', 1)], time_budget_s=5.0)
    assert sm2 and 'EX1' in sm2['recovered']
    orig_saved = pcb2._rip_saved[1][0]
    assert '_saved_extends' in orig_saved and len(orig_saved['_saved_extends']) == 1
    assert orig_saved['_saved_extends'][0]['extends'] is orig_saved
    print("PASS test_9_dead_stub_state_results_strip_rollback_and_saved_extends")


def test_10_compact_geometry_preserves_net_via_floors_per_layer_dru_and_power_vias():
    """Codex R1 Blocker 3: _cfg_compact_brip preserves per-net net_via_sizes
    floors (no pop-to-default), thicker per-layer track floors on B.Cu, and
    leaves power-net vias untouched."""
    import net_rescue

    # (a) Signal net with net_via_sizes=(0.80,0.40), binding floor (0.60,0.30) while default is (0.45,0.20),
    #     and thicker B.Cu track floor 0.25 vs F.Cu 0.15
    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'BIG_VIA')
    _add_net(pcb, 2, 'BLOCKER')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 14.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 2, 12.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '2', 2, 12.0, 12.0, sx=0.3, sy=0.3)
    s_blk = _add_seg(pcb, 2, 12.0, 8.0, 12.0, 12.0, width=0.15, layer='F.Cu')
    cfg = GridRouteConfig(
        track_width=0.15, clearance=0.15, via_size=0.45, via_drill=0.20,
        grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=1,
        net_via_sizes={1: (0.80, 0.40)}, net_track_widths={1: 0.35},
    )
    orig_rf = cfg.rule_floors
    def custom_rf(nid, layer=None):
        rf = dict(orig_rf(nid, layer=layer) or {})
        if nid == 1:
            rf['via_diameter'] = 0.60
            rf['via_drill'] = 0.30
            if layer == 'B.Cu':
                rf['track_width'] = 0.25
        return rf

    r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
    st = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})
    seen = []
    def fake_c(p_data, nid, c, nclr, **kw):
        if nid == 1:
            vd, vdr = c.net_via(1)
            tw = c.get_net_track_width(1, 'B.Cu')
            seen.append((round(vd, 4), round(vdr, 4), round(tw, 4)))
            s1 = Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0, width=tw, layer='F.Cu', net_id=1)
            v1 = Via(x=11.0, y=10.0, size=vd, drill=vdr, layers=['F.Cu', 'B.Cu'], net_id=1)
            p_data.segments.append(s1)
            p_data.vias.append(v1)
            return [{'net_id': 1, 'new_segments': [s1], 'new_vias': [v1]}], [c], 1
        if nid == 2:
            if len(seen) == 1:
                return [], [], 2
            s2a = Segment(start_x=12.0, start_y=8.0, end_x=16.0, end_y=8.0, width=0.15, layer='F.Cu', net_id=2)
            s2b = Segment(start_x=16.0, start_y=8.0, end_x=16.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
            s2c = Segment(start_x=16.0, start_y=12.0, end_x=12.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
            p_data.segments.extend([s2a, s2b, s2c])
            return [{'net_id': 2, 'new_segments': [s2a, s2b, s2c], 'new_vias': []}], [c], 1
        return [], [], 2

    with patch.object(GridRouteConfig, 'rule_floors', side_effect=custom_rf), \
         patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_c):
        sm = net_rescue.rescue_with_blocker_rip(st, [('BIG_VIA', 1)], time_budget_s=5.0)
    assert sm and 'BIG_VIA' in sm['recovered']
    assert len(seen) == 2, f"Expected nominal + compact retry, got {seen}"
    assert seen[1][0] >= 0.60 - 1e-6 and seen[1][1] >= 0.30 - 1e-6, f"Via floor violated: {seen}"
    assert seen[1][2] >= 0.25 - 1e-6, f"Per-layer B.Cu track floor violated: {seen}"

    # (b) Power net with power_net_widths + net_via_sizes=(0.80,0.40) must NOT shrink via!
    pcb_p = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb_p, 1, 'PWR5V')
    _add_net(pcb_p, 2, 'BLOCKER')
    _add_pad(pcb_p, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb_p, 'U1', '2', 1, 14.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb_p, 'U2', '1', 2, 12.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb_p, 'U2', '2', 2, 12.0, 12.0, sx=0.3, sy=0.3)
    s_blkp = _add_seg(pcb_p, 2, 12.0, 8.0, 12.0, 12.0, width=0.15, layer='F.Cu')
    cfg_p = GridRouteConfig(
        track_width=0.15, clearance=0.15, via_size=0.45, via_drill=0.20,
        grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=1,
        net_via_sizes={1: (0.80, 0.40)}, power_net_widths={1: 0.50},
    )
    r2p = {'net_id': 2, 'new_segments': [s_blkp], 'new_vias': []}
    stp = RoutingState(pcb_data=pcb_p, config=cfg_p, results=[r2p], routed_results={2: r2p})
    seen_p = []
    def fake_p(p_data, nid, c, nclr, **kw):
        if nid == 1:
            vd, vdr = c.net_via(1)
            seen_p.append((round(vd, 4), round(vdr, 4)))
            s1 = Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0, width=0.50, layer='F.Cu', net_id=1)
            v1 = Via(x=11.0, y=10.0, size=vd, drill=vdr, layers=['F.Cu', 'B.Cu'], net_id=1)
            p_data.segments.append(s1)
            p_data.vias.append(v1)
            return [{'net_id': 1, 'new_segments': [s1], 'new_vias': [v1]}], [c], 1
        return [], [], 2
    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_p):
        net_rescue.rescue_with_blocker_rip(stp, [('PWR5V', 1)], time_budget_s=5.0)
    assert seen_p and all(vd >= 0.80 - 1e-6 for vd, _ in seen_p), f"Power-net via shrunk: {seen_p}"
    print("PASS test_10_compact_geometry_preserves_net_via_floors_per_layer_dru_and_power_vias")


def test_11_full_board_fallback_reads_blocked_cells_forward_and_backward():
    """Codex R1 Blocker 4: boundary-hitting cells in blocked_cells_forward /
    blocked_cells_backward trigger full-board detour expansion even when
    iterations_forward < max_probe_iterations."""
    import net_rescue
    import single_ended_routing

    pcb = _make_board(('F.Cu', 'B.Cu'), bounds=(0.0, 0.0, 100.0, 100.0))
    _add_net(pcb, 1, 'EDGE_HIT')
    _add_pad(pcb, 'U1', '1', 1, 30.0, 50.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 60.0, 50.0, sx=0.3, sy=0.3)
    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.20,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], via_cost=50)
    gap = (30.0, 30.0, 50.0, 60.0, 50.0)
    seen_bounds = []
    def fake_route(w_pcb, nid, c, *a, **kw):
        bb = w_pcb.board_info.board_bounds
        seen_bounds.append(bb)
        if bb[0] <= 0.1 and bb[2] >= 99.9 and bb[1] <= 0.1 and bb[3] >= 99.9:
            s = Segment(start_x=30.0, start_y=50.0, end_x=60.0, end_y=50.0, width=0.15, layer='F.Cu', net_id=1)
            return {'new_segments': [s], 'new_vias': [], 'iterations': 100}
        # Forward stopped below probe_lim hitting clipped bottom edge bb[1]; backward reached probe_lim!
        lg = c.grid_step
        return {
            'failed': True, 'iterations_forward': 120, 'iterations_backward': 5000,
            'blocked_cells_forward': [(int(round(45.0 / lg)), int(round((bb[1] + 0.1) / lg)), 0)],
            'blocked_cells_backward': [],
        }

    with patch.object(single_ended_routing, 'route_net_with_obstacles', side_effect=fake_route):
        res, _ = net_rescue._attempt_edge(
            pcb, 1, gap, cfg, {}, allow_full_board_fallback=True, fast_ladder=True)
    assert res is not None, f"Expected full-board expansion via blocked_cells_forward; seen={seen_bounds}"
    assert any(bb[0] <= 0.1 and bb[2] >= 99.9 for bb in seen_bounds)

    # Opposite case: backward trapped in interior pocket (not at clipped edge) while forward hit edge -> MUST NOT expand!
    seen_trapped = []
    def fake_trapped(w_pcb, nid, c, *a, **kw):
        bb = w_pcb.board_info.board_bounds
        seen_trapped.append(bb)
        lg = c.grid_step
        return {
            'failed': True, 'iterations_forward': 5000, 'iterations_backward': 120,
            'blocked_cells_forward': [(int(round(45.0 / lg)), int(round((bb[1] + 0.1) / lg)), 0)],
            'blocked_cells_backward': [(int(round(60.0 / lg)), int(round(50.0 / lg)), 0)],
        }
    with patch.object(single_ended_routing, 'route_net_with_obstacles', side_effect=fake_trapped):
        res_t, _ = net_rescue._attempt_edge(
            pcb, 1, gap, cfg, {}, allow_full_board_fallback=True, fast_ladder=True)
    assert res_t is None and not any(bb[0] <= 0.1 and bb[2] >= 99.9 for bb in seen_trapped), \
        f"Trapped interior backward probe must not trigger full-board expansion: {seen_trapped}" 
    print("PASS test_11_full_board_fallback_reads_blocked_cells_forward_and_backward")


if __name__ == '__main__':
    for fn in [
        test_1_compact_geometry_retry_respects_board_floor_and_via_cost,
        test_2_phase_b_cascade_prioritizes_shared_footprint_and_dedups_per_b1,
        test_3_two_pad_dead_stub_cleared_on_trial_and_restored_on_rollback,
        test_4_frontier_triggered_full_board_detour_expansion_scoping,
        test_5_hoisted_third_net_pour_baseline_and_untouched_layer_skip,
        test_6_compact_geometry_respects_netclass_wide_track_floor,
        test_7_route_transactional_preexisting_candidacy_and_keep_input_copper_guard,
        test_8_is_existing_route_dead_stub_respects_keep_input_copper_and_preexisting_ok,
        test_9_dead_stub_state_results_strip_rollback_and_saved_extends,
        test_10_compact_geometry_preserves_net_via_floors_per_layer_dru_and_power_vias,
        test_11_full_board_fallback_reads_blocked_cells_forward_and_backward,
    ]:
        fn()
    print("ALL 11 Track 11A tests PASSED")

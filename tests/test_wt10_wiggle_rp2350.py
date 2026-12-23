"""Wave 10 Track 10C behavioral regression tests.

Covers all Track 10C features and Codex Phase 2 R1 invariants:
1. Long-gap chord cap (<=12mm) excludes unrelated mid-board chord crossers from
   ALL blocker-rip trials (rp2350 PIN.4 class; Blocker #7).
2. Crowded SMD footprint outward exit-throat ray (2.0mm past pad tip) and
   same-layer wall prioritization (wiggleport U6 QFP pin-row wall class).
3. Layer-aware local_only mid-run rip slice + single/multi-net exact via-in-pad
   footprint blocker sets preserve adjacent BGA escape vias while locally
   lifting inner-layer traces passing beneath a stranded BGA ball (rp2350
   U2.B2 / U2.B6 / U2.F7 class).
4. Pre-existing blocker commit ledger keeps is_existing_route=True off
   state.results, emits ONLY newly routed Phase B copper without duplicates via
   an extends carrier, marks locally_modified=True / original_copper_intact=False,
   trims ripped original items, and records _preexisting_rips / _rip_saved
   (Blocker #2).
5. Atomic BaseException publication rollback restores board copper, state, and
   in-place _preexisting_rips / _rip_saved dict aliases verbatim (Blocker #1).
6. oracle_links_resolved donors are never ripped, and Phase B/C rejects any
   trial that creates new padless donor copper remnants (Blocker #3).
7. Admissible per-net via-footprint selector respects board/DRU floors, and
   Phase C fail-closed rejects under-floor vias/tracks and third-net pour splits
   (Blocker #4).
8. Exact triggering pad (px, py) is preserved in _vfp_s local-slice trials and
   dedup keys, with whole-net fallback when local slice fails (Blocker #5).
9. cleanup_pipeline: beautify=False, scope_net_ids=None normalization (Blocker #8),
   and giant-net (>400 segs) exclusion across BOTH late strict_check=True passes
   (beautify_stub_repair AND beautify_t_junction_split).
10. Monotonic _RECONCILE_DEADLINE intersects env overrides (KICAD_RESCUE_BUDGET_S,
    KICAD_TERMINAL_ESC_BUDGET_S) and bounds rescue, terminal escalation, and
    blocker-rip rescue (Blocker #6).
"""
import os
import sys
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


def _make_board(layers=('F.Cu', 'B.Cu'), min_via_diameter=0.0, min_via_drill=0.0, min_track_width=0.0):
    binfo = BoardInfo(
        layers={l: i for i, l in enumerate(layers)},
        copper_layers=list(layers),
        board_bounds=(0.0, 0.0, 50.0, 50.0),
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


def _add_pad(pcb, ref, num, nid, x, y, sx=0.25, sy=0.25, drill=0.0, layers=('F.Cu',)):
    p = Pad(
        component_ref=ref, pad_number=str(num),
        global_x=float(x), global_y=float(y),
        local_x=0.0, local_y=0.0,
        size_x=float(sx), size_y=float(sy),
        shape='rect',
        layers=list(layers),
        net_id=nid,
        net_name=pcb.nets[nid].name if nid in pcb.nets else '',
        drill=float(drill),
        pad_type='thru_hole' if drill > 0 else 'smd',
    )
    pcb.pads_by_net.setdefault(nid, []).append(p)
    fp = pcb.footprints.get(ref)
    if fp is None:
        fp = Footprint(reference=ref, footprint_name='FP', x=float(x), y=float(y), rotation=0.0, layer='F.Cu', pads=[])
        pcb.footprints[ref] = fp
    fp.pads.append(p)
    return p


def _add_seg(pcb, nid, x1, y1, x2, y2, layer='F.Cu', width=0.15):
    s = Segment(
        start_x=float(x1), start_y=float(y1),
        end_x=float(x2), end_y=float(y2),
        width=float(width), layer=layer, net_id=nid,
    )
    pcb.segments.append(s)
    return s


def _add_via(pcb, nid, x, y, size=0.35, drill=0.2, layers=('F.Cu', 'B.Cu')):
    v = Via(x=float(x), y=float(y), size=float(size), drill=float(drill),
            layers=list(layers), net_id=nid)
    pcb.vias.append(v)
    return v


def test_long_gap_chord_cap_prefers_near_pad_blocker():
    """For an 18mm stranded net, unrelated mid-board chord crossings (9mm away)
    must be EXCLUDED from all blocker-rip trials (12mm chord cap)."""
    import net_rescue

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'STRANDED_LONG')
    _add_net(pcb, 2, 'NEAR_BLOCKER')
    _add_net(pcb, 3, 'MIDBOARD_CROSSER')

    _add_pad(pcb, 'U1', '1', 1, 5.0, 20.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 1, 23.0, 20.0, sx=0.3, sy=0.3)  # 18mm gap (> 12mm cap)

    _add_pad(pcb, 'U3', '1', 2, 5.0, 17.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U3', '2', 2, 5.0, 23.0, sx=0.3, sy=0.3)
    s_near = _add_seg(pcb, 2, 5.35, 17.0, 5.35, 23.0, layer='F.Cu', width=0.15)

    _add_pad(pcb, 'U4', '1', 3, 14.0, 15.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U4', '2', 3, 14.0, 25.0, sx=0.3, sy=0.3)
    s_mid = _add_seg(pcb, 3, 14.0, 15.0, 14.0, 25.0, layer='F.Cu', width=0.15)

    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.2,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    r2 = {'net_id': 2, 'new_segments': [s_near], 'new_vias': []}
    r3 = {'net_id': 3, 'new_segments': [s_mid], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2, r3], routed_results={2: r2, 3: r3})

    tried_sets = []
    def fake_connect(p_data, nid, c, nclr, **kw):
        if nid == 1:
            present = {s.net_id for s in p_data.segments}
            ripped = sorted({2, 3} - present)
            tried_sets.append(tuple(ripped))
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
        net_rescue.rescue_with_blocker_rip(
            state, [('STRANDED_LONG', 1)], time_budget_s=5.0, per_net_budget_s=5.0)

    assert tried_sets, 'Expected at least one blocker-rip trial for STRANDED_LONG'
    assert tried_sets[0] == (2,), f'Near-pad blocker (2) must be tried first, got {tried_sets}'
    assert all(3 not in t for t in tried_sets), (
        f'Mid-board chord crosser (3) on 18mm gap (>12mm cap) must NOT enter any trial, got {tried_sets}'
    )


def test_smd_exit_throat_ray_prioritizes_same_layer_qfp_wall():
    """On an >=8-pad SMD footprint, a same-layer horizontal wall crossing 1.5mm
    past the pad tip (within the 2.0mm outward exit ray) gets top direct-wall
    priority ahead of an opposite-layer trace at similar distance."""
    import net_rescue

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'QFP_OPEN')
    _add_net(pcb, 2, 'FCU_WALL')
    _add_net(pcb, 3, 'BCU_TRACE')
    for k in range(10, 18):
        _add_net(pcb, k, f'DUMMY_{k}')

    _add_pad(pcb, 'U6', '1', 1, 20.0, 20.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '2', 10, 20.5, 20.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '3', 11, 19.5, 20.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '4', 12, 21.0, 20.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '5', 13, 19.5, 24.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '6', 14, 20.0, 24.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '7', 15, 20.5, 24.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '8', 16, 21.0, 24.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'J1', '1', 1, 20.0, 5.0, sx=0.5, sy=0.5, drill=0.3, layers=('F.Cu', 'B.Cu'))

    _add_pad(pcb, 'R1', '1', 2, 15.0, 18.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'R1', '2', 2, 25.0, 18.0, sx=0.3, sy=0.3)
    s_wall = _add_seg(pcb, 2, 15.0, 18.0, 25.0, 18.0, layer='F.Cu', width=0.15)

    _add_pad(pcb, 'R2', '1', 3, 15.0, 19.2, sx=0.3, sy=0.3, layers=('B.Cu',))
    _add_pad(pcb, 'R2', '2', 3, 25.0, 19.2, sx=0.3, sy=0.3, layers=('B.Cu',))
    s_bcu = _add_seg(pcb, 3, 15.0, 19.2, 25.0, 19.2, layer='B.Cu', width=0.15)

    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.2,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    r2 = {'net_id': 2, 'new_segments': [s_wall], 'new_vias': []}
    r3 = {'net_id': 3, 'new_segments': [s_bcu], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2, r3], routed_results={2: r2, 3: r3})

    tried = []
    def fake_connect(p_data, nid, c, nclr, **kw):
        if nid == 1:
            present = {s.net_id for s in p_data.segments}
            tried.append(tuple(sorted({2, 3} - present)))
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
        net_rescue.rescue_with_blocker_rip(
            state, [('QFP_OPEN', 1)], time_budget_s=5.0, per_net_budget_s=5.0)

    assert tried, 'Expected trials'
    assert tried[0] == (2,), f'Same-layer F.Cu exit-throat wall (2) must be tried first, got {tried}'


def test_bga_local_only_layer_aware_preserves_adjacent_escape_via():
    """For a bare F.Cu BGA ball blocked on In1.Cu by a 2-pad neighbor whose
    In1.Cu trace leaves its own adjacent F.Cu BGA via-in-pad (0.40mm away):
    - local_only=True MUST rip the In1.Cu segment (layer-aware _touches_own_pad),
    - local_only=True MUST preserve the neighbor's non-colliding BGA escape via
      at 0.40mm, AND
    - 1-blocker exact via-footprint set MUST run with local_only=True first."""
    import net_rescue

    layers = ('F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu')
    pcb = _make_board(layers)
    _add_net(pcb, 1, '+3V3')
    _add_net(pcb, 2, 'PIN21')

    _add_pad(pcb, 'U2', 'B2', 1, 10.0, 10.0, sx=0.22, sy=0.22, layers=('F.Cu',))
    _add_pad(pcb, 'C1', '1', 1, 15.0, 10.0, sx=0.4, sy=0.4, layers=('F.Cu',))

    _add_pad(pcb, 'U2', 'C2', 2, 10.0, 10.4, sx=0.22, sy=0.22, layers=('F.Cu',))
    _add_pad(pcb, 'J2', '1', 2, 10.0, 5.0, sx=0.4, sy=0.4, layers=('F.Cu',))
    v_esc = _add_via(pcb, 2, 10.0, 10.4, size=0.25, drill=0.15, layers=('F.Cu', 'B.Cu'))
    s_under = _add_seg(pcb, 2, 10.0, 10.4, 10.0, 9.0, layer='In1.Cu', width=0.10)
    s_mid = _add_seg(pcb, 2, 10.0, 9.0, 10.0, 6.0, layer='In1.Cu', width=0.10)
    s_far = _add_seg(pcb, 2, 10.0, 6.0, 10.0, 5.0, layer='F.Cu', width=0.10)

    cfg = GridRouteConfig(track_width=0.10, clearance=0.10, via_size=0.45, via_drill=0.20,
                          grid_step=0.05, layers=list(layers), max_rip_up_count=2)
    r2 = {'net_id': 2, 'new_segments': [s_under, s_mid, s_far], 'new_vias': [v_esc]}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

    observed_first_trial = {}
    def fake_connect(p_data, nid, c, nclr, **kw):
        if nid == 1 and not observed_first_trial:
            observed_first_trial['s_under_ripped'] = (s_under not in p_data.segments)
            observed_first_trial['s_far_kept'] = (s_far in p_data.segments)
            observed_first_trial['v_esc_kept'] = (v_esc in p_data.vias)
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
        net_rescue.rescue_with_blocker_rip(
            state, [('+3V3', 1)], time_budget_s=5.0, per_net_budget_s=5.0)

    assert observed_first_trial.get('s_under_ripped') is True, (
        f'In1.Cu trace leaving via-in-pad at adjacent F.Cu pad MUST be ripped: {observed_first_trial}'
    )
    assert observed_first_trial.get('v_esc_kept') is True, (
        f'Non-colliding BGA escape via at 0.40mm MUST stay intact: {observed_first_trial}'
    )
    assert observed_first_trial.get('s_far_kept') is True, (
        f'Distant pad stub must stay intact during local_only slice: {observed_first_trial}'
    )


def _make_preexisting_commit_fixture():
    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'STRANDED')
    _add_net(pcb, 2, 'PRE_BLOCKER')

    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)

    _add_pad(pcb, 'P1', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'P2', '1', 2, 11.0, 14.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'P3', '1', 2, 30.0, 30.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'P4', '1', 2, 32.0, 30.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'P5', '1', 2, 34.0, 30.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'P6', '1', 2, 36.0, 30.0, sx=0.3, sy=0.3)
    s_rip = _add_seg(pcb, 2, 11.0, 8.0, 11.0, 14.0, layer='F.Cu', width=0.15)
    s_keep1 = _add_seg(pcb, 2, 11.0, 14.0, 30.0, 30.0, layer='F.Cu', width=0.15)
    s_keep2 = _add_seg(pcb, 2, 30.0, 30.0, 32.0, 30.0, layer='F.Cu', width=0.15)
    s_keep3 = _add_seg(pcb, 2, 32.0, 30.0, 34.0, 30.0, layer='F.Cu', width=0.15)
    s_keep4 = _add_seg(pcb, 2, 34.0, 30.0, 36.0, 30.0, layer='F.Cu', width=0.15)

    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.2,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    b_res = {
        'net_id': 2,
        'new_segments': [s_rip, s_keep1, s_keep2, s_keep3, s_keep4],
        'new_vias': [],
        'is_existing_route': True,
    }
    state = RoutingState(pcb_data=pcb, config=cfg, results=[], routed_results={2: b_res})

    new_s1 = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.15, layer='F.Cu', net_id=1)
    new_s2_a = Segment(start_x=11.0, start_y=8.0, end_x=13.0, end_y=8.0, width=0.15, layer='B.Cu', net_id=2)
    new_s2_b = Segment(start_x=13.0, start_y=8.0, end_x=11.0, end_y=14.0, width=0.15, layer='B.Cu', net_id=2)
    new_v2_a = Via(x=11.0, y=8.0, size=0.35, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=2)
    new_v2_b = Via(x=11.0, y=14.0, size=0.35, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=2)
    return pcb, cfg, state, b_res, (s_rip, s_keep2), (new_s1, new_s2_a, new_s2_b, new_v2_a, new_v2_b)


def test_preexisting_blocker_commit_uses_extends_carrier_without_duplicating_untouched_copper():
    """Blocker #2 + ledger test: b_res stays is_existing_route=True with
    locally_modified=True/original_copper_intact=False, stays OFF state.results,
    emits ONLY new Phase B copper with ZERO duplicates, and preserves unmodified
    _orig_b in _rip_saved."""
    import net_rescue

    pcb, cfg, state, b_res, (s_rip, s_keep2), (new_s1, new_s2_a, new_s2_b, new_v2_a, new_v2_b) = _make_preexisting_commit_fixture()

    def fake_connect(p_data, nid, c, nclr, **kw):
        if nid == 1:
            p_data.segments.append(new_s1)
            return [{'net_id': 1, 'new_segments': [new_s1], 'new_vias': []}], [c], 1
        if nid == 2:
            p_data.segments.extend([new_s2_a, new_s2_b])
            p_data.vias.extend([new_v2_a, new_v2_b])
            return [{'net_id': 2, 'new_segments': [new_s2_a, new_s2_b], 'new_vias': [new_v2_a, new_v2_b]}], [c], 1
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
        summary = net_rescue.rescue_with_blocker_rip(
            state, [('STRANDED', 1)],
            time_budget_s=5.0, per_net_budget_s=5.0,
            transactional_rip_names={'PRE_BLOCKER'},
        )

    assert summary and 'STRANDED' in summary['recovered'], f'Expected recovery, got {summary}'
    assert b_res.get('is_existing_route') is True, 'b_res must stay is_existing_route=True'
    assert b_res.get('locally_modified') is True, 'b_res must be marked locally_modified=True'
    assert b_res.get('original_copper_intact') is False, 'b_res must mark original_copper_intact=False'
    assert all(r is not b_res for r in state.results), 'b_res itself must NOT be appended onto state.results'
    emitted_seg_ids = [id(s) for r in state.results for s in (r.get('new_segments') or [])]
    assert len(emitted_seg_ids) == len(set(emitted_seg_ids)), f'Duplicate segments emitted: {emitted_seg_ids}'
    assert id(s_keep2) not in emitted_seg_ids, 'Untouched pre-existing copper must NOT be re-emitted'
    assert id(new_s2_a) in emitted_seg_ids and id(new_s2_b) in emitted_seg_ids, 'New Phase B copper must be emitted'
    assert id(s_rip) not in {id(s) for s in b_res['new_segments']}, 'Ripped segment must be pruned from b_res'
    assert 2 in (getattr(pcb, '_preexisting_rips', None) or {}), 'Blocker must be registered in _preexisting_rips'
    assert 2 in (getattr(pcb, '_rip_saved', None) or {}), 'Blocker pre-edit snapshot must be in _rip_saved'
    orig_snap = pcb._rip_saved[2][0]
    assert orig_snap.get('is_existing_route') is True and not orig_snap.get('locally_modified'), (
        'Saved original snapshot in _rip_saved must preserve intact pre-edit flags'
    )


def test_publication_baseexception_rollback_restores_inplace_ledger_aliases():
    """Blocker #1: KeyboardInterrupt (BaseException) mid-publication must roll
    back board copper, state.results, routed_results, AND in-place dict aliases
    of _preexisting_rips / _rip_saved cleanly."""
    import net_rescue

    pcb, cfg, state, b_res, (s_rip, s_keep2), (new_s1, new_s2_a, new_s2_b, new_v2_a, new_v2_b) = _make_preexisting_commit_fixture()
    pe_rips_alias = {}
    rip_saved_alias = {}
    pcb._preexisting_rips = pe_rips_alias
    pcb._rip_saved = rip_saved_alias
    orig_seg_ids = [id(s) for s in pcb.segments]
    orig_via_ids = [id(v) for v in pcb.vias]
    orig_b_seg_ids = [id(s) for s in b_res['new_segments']]

    def fake_connect(p_data, nid, c, nclr, **kw):
        if nid == 1:
            p_data.segments.append(new_s1)
            return [{'net_id': 1, 'new_segments': [new_s1], 'new_vias': []}], [c], 1
        if nid == 2:
            p_data.segments.extend([new_s2_a, new_s2_b])
            p_data.vias.extend([new_v2_a, new_v2_b])
            return [{'net_id': 2, 'new_segments': [new_s2_a, new_s2_b], 'new_vias': [new_v2_a, new_v2_b]}], [c], 1
        return [], [], 2

    def interrupt_bookkeeping(*a, **kw):
        raise KeyboardInterrupt('simulated interrupt mid-publication')

    raised = False
    try:
        with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect),              patch.object(net_rescue, '_reconcile_net_bookkeeping', side_effect=interrupt_bookkeeping):
            net_rescue.rescue_with_blocker_rip(
                state, [('STRANDED', 1)],
                time_budget_s=5.0, per_net_budget_s=5.0,
                transactional_rip_names={'PRE_BLOCKER'},
            )
    except KeyboardInterrupt:
        raised = True

    assert raised, 'KeyboardInterrupt must propagate out of rescue_with_blocker_rip'
    assert [id(s) for s in pcb.segments] == orig_seg_ids, 'Board segments must roll back verbatim'
    assert [id(v) for v in pcb.vias] == orig_via_ids, 'Board vias must roll back verbatim'
    assert state.results == [], f'state.results must roll back to empty, got {state.results}'
    assert [id(s) for s in b_res['new_segments']] == orig_b_seg_ids, 'b_res segments must roll back verbatim'
    assert not b_res.get('locally_modified'), 'b_res locally_modified must be rolled back'
    assert pcb._preexisting_rips is pe_rips_alias and pe_rips_alias == {}, (
        f'_preexisting_rips alias must be restored in place, got {pe_rips_alias}'
    )
    assert pcb._rip_saved is rip_saved_alias and rip_saved_alias == {}, (
        f'_rip_saved alias must be restored in place, got {rip_saved_alias}'
    )


def test_oracle_links_resolved_excluded_and_padless_donor_remnant_rejected():
    """Blocker #3: (a) donor in state.oracle_links_resolved must never be ripped;
    (b) trial leaving a new detached padless copper island on a donor must be rejected."""
    import net_rescue

    # (a) oracle_links_resolved exclusion
    pcb_a, cfg_a, state_a, b_res_a, _, _ = _make_preexisting_commit_fixture()
    state_a.oracle_links_resolved = {2}
    calls_a = []
    with patch.object(net_rescue, '_rescue_connect_net', side_effect=lambda *a, **kw: (calls_a.append(1) or ([], [], 2))):
        net_rescue.rescue_with_blocker_rip(
            state_a, [('STRANDED', 1)],
            time_budget_s=5.0, per_net_budget_s=5.0,
            transactional_rip_names={'PRE_BLOCKER'},
        )
    assert not calls_a, f'Donor in oracle_links_resolved must never be ripped, got calls={calls_a}'

    # (b) Padless donor copper remnant rejection
    pcb_b, cfg_b, state_b, b_res_b, _, (new_s1, new_s2_a, new_s2_b, new_v2_a, new_v2_b) = _make_preexisting_commit_fixture()
    orphan_seg = Segment(start_x=45.0, start_y=45.0, end_x=47.0, end_y=45.0, width=0.15, layer='B.Cu', net_id=2)
    orig_seg_count = len(pcb_b.segments)

    def fake_connect_with_orphan(p_data, nid, c, nclr, **kw):
        if nid == 1:
            p_data.segments.append(new_s1)
            return [{'net_id': 1, 'new_segments': [new_s1], 'new_vias': []}], [c], 1
        if nid == 2:
            # Reconnects all pads cleanly, but leaves a detached padless island on net 2!
            p_data.segments.extend([new_s2_a, new_s2_b, orphan_seg])
            p_data.vias.extend([new_v2_a, new_v2_b])
            return [{'net_id': 2, 'new_segments': [new_s2_a, new_s2_b, orphan_seg], 'new_vias': [new_v2_a, new_v2_b]}], [c], 1
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect_with_orphan):
        summary_b = net_rescue.rescue_with_blocker_rip(
            state_b, [('STRANDED', 1)],
            time_budget_s=5.0, per_net_budget_s=5.0,
            transactional_rip_names={'PRE_BLOCKER'},
        )
    assert summary_b and not summary_b['recovered'], (
        f'Trial leaving padless donor copper island must be rejected, got {summary_b}'
    )
    assert len(pcb_b.segments) == orig_seg_count, 'Board must roll back cleanly after padless remnant rejection'


def test_phase_c_via_floor_pour_split_and_admissible_vfp_selector():
    """Blocker #4:
    (a) Fault-injected 0.12/0.05mm via violating 0.45/0.20mm floor must be rejected in Phase C;
    (b) Third-net pour split must be rejected in Phase C;
    (c) Admissible via-footprint selector honors board min_via_diameter=0.50mm (not 0.25mm clamp)."""
    import net_rescue

    # (a) Under-floor via rejection (0.12/0.05mm against 0.45/0.20mm board floor)
    pcb_a = _make_board(('F.Cu', 'B.Cu'), min_via_diameter=0.45, min_via_drill=0.20, min_track_width=0.15)
    _add_net(pcb_a, 1, 'STRANDED')
    _add_net(pcb_a, 2, 'BLOCKER')
    _add_pad(pcb_a, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb_a, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb_a, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb_a, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
    s_blk = _add_seg(pcb_a, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=0.15)
    floor_calls = []
    class _FakeRules:
        def floor(self, kind, net_id, layer=None, type=None):
            floor_calls.append((kind, net_id, type))
            if kind == 'via_diameter' and type == 'via':
                return 0.45
            if kind == 'via_drill' and type == 'via':
                return 0.20
            if kind == 'track_width':
                return 0.15
            return None
    cfg_a = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.45, via_drill=0.20,
                            grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2,
                            rules=_FakeRules())
    r2_a = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
    state_a = RoutingState(pcb_data=pcb_a, config=cfg_a, results=[r2_a], routed_results={2: r2_a})

    bad_v1 = Via(x=10.5, y=10.0, size=0.12, drill=0.05, layers=['F.Cu', 'B.Cu'], net_id=1)
    s1_a = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.15, layer='F.Cu', net_id=1)
    s2_a = Segment(start_x=11.0, start_y=8.0, end_x=11.0, end_y=12.0, width=0.15, layer='B.Cu', net_id=2)
    v2_1 = Via(x=11.0, y=8.0, size=0.45, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)
    v2_2 = Via(x=11.0, y=12.0, size=0.45, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)

    def fake_bad_via(p_data, nid, c, nclr, **kw):
        if nid == 1:
            p_data.segments.append(s1_a)
            p_data.vias.append(bad_v1)
            return [{'net_id': 1, 'new_segments': [s1_a], 'new_vias': [bad_v1]}], [c], 1
        if nid == 2:
            p_data.segments.append(s2_a)
            p_data.vias.extend([v2_1, v2_2])
            return [{'net_id': 2, 'new_segments': [s2_a], 'new_vias': [v2_1, v2_2]}], [c], 1
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_bad_via):
        sum_a = net_rescue.rescue_with_blocker_rip(
            state_a, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)
    assert sum_a and not sum_a['recovered'], f'Under-floor 0.12/0.05mm via must be rejected in Phase C, got {sum_a}'
    assert bad_v1 not in pcb_a.vias, 'Rejected under-floor via must be rolled back'
    assert ('via_diameter', 1, 'via') in floor_calls, f'Expected DesignRules.floor(via_diameter, type=via), got {floor_calls}'

    # (b) Third-net pour split rejection
    pcb_p = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb_p, 1, 'STRANDED')
    _add_net(pcb_p, 2, 'BLOCKER')
    _add_net(pcb_p, 3, 'GND_POUR')
    _add_pad(pcb_p, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb_p, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb_p, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb_p, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
    _add_pad(pcb_p, 'G1', '1', 3, 20.0, 20.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    _add_pad(pcb_p, 'G2', '1', 3, 25.0, 20.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    pcb_p.zones.append(Zone(
        net_id=3, net_name='GND_POUR', layer='B.Cu',
        polygon=[(18.0, 18.0), (27.0, 18.0), (27.0, 22.0), (18.0, 22.0)],
        clearance=0.2,
    ))
    s_blk_p = _add_seg(pcb_p, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=0.15)
    cfg_p = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.20,
                            grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    r2_p = {'net_id': 2, 'new_segments': [s_blk_p], 'new_vias': []}
    state_p = RoutingState(pcb_data=pcb_p, config=cfg_p, results=[r2_p], routed_results={2: r2_p})

    s1_p = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.15, layer='F.Cu', net_id=1)
    # Detour cuts straight across the B.Cu GND_POUR strip from y=17 to y=23 at x=22.5, splitting G1 and G2!
    s2_p1 = Segment(start_x=11.0, start_y=8.0, end_x=22.5, end_y=8.0, width=0.15, layer='B.Cu', net_id=2)
    s2_p2 = Segment(start_x=22.5, start_y=8.0, end_x=22.5, end_y=24.0, width=0.30, layer='B.Cu', net_id=2)
    s2_p3 = Segment(start_x=22.5, start_y=24.0, end_x=11.0, end_y=12.0, width=0.15, layer='B.Cu', net_id=2)
    v2_p1 = Via(x=11.0, y=8.0, size=0.35, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)
    v2_p2 = Via(x=11.0, y=12.0, size=0.35, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)

    def fake_pour_split(p_data, nid, c, nclr, **kw):
        if nid == 1:
            p_data.segments.append(s1_p)
            return [{'net_id': 1, 'new_segments': [s1_p], 'new_vias': []}], [c], 1
        if nid == 2:
            p_data.segments.extend([s2_p1, s2_p2, s2_p3])
            p_data.vias.extend([v2_p1, v2_p2])
            return [{'net_id': 2, 'new_segments': [s2_p1, s2_p2, s2_p3], 'new_vias': [v2_p1, v2_p2]}], [c], 1
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_pour_split):
        sum_p = net_rescue.rescue_with_blocker_rip(
            state_p, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)
    assert sum_p and not sum_p['recovered'], f'Third-net pour split must be rejected in Phase C, got {sum_p}'

    # (c) Admissible via footprint selector respects board min_via_diameter=0.50mm
    layers4 = ('F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu')
    pcb_v = _make_board(layers4, min_via_diameter=0.50, min_via_drill=0.25)
    _add_net(pcb_v, 1, 'SIG_BIG_VIA')
    _add_net(pcb_v, 2, 'INNER_TRACE')
    _add_pad(pcb_v, 'U2', 'A1', 1, 10.0, 10.0, sx=0.22, sy=0.22, layers=('F.Cu',))
    _add_pad(pcb_v, 'J1', '1', 1, 15.0, 10.0, sx=0.4, sy=0.4, layers=('F.Cu',))
    _add_pad(pcb_v, 'R1', '1', 2, 10.35, 14.0, sx=0.3, sy=0.3, layers=('F.Cu',))
    _add_pad(pcb_v, 'R1', '2', 2, 10.35, 6.0, sx=0.3, sy=0.3, layers=('F.Cu',))
    # Distance 0.35mm from U2.A1: outside hardcoded 0.25/2+0.05+0.09=0.265mm,
    # INSIDE admissible 0.50/2+0.05+0.09=0.39mm!
    s_v1 = _add_seg(pcb_v, 2, 10.35, 14.0, 10.35, 11.5, layer='F.Cu', width=0.10)
    s_v2 = _add_seg(pcb_v, 2, 10.35, 11.5, 10.35, 8.5, layer='In1.Cu', width=0.10)
    s_v3 = _add_seg(pcb_v, 2, 10.35, 8.5, 10.35, 6.0, layer='F.Cu', width=0.10)
    cfg_v = GridRouteConfig(track_width=0.10, clearance=0.10, via_size=0.50, via_drill=0.25,
                            grid_step=0.05, layers=list(layers4), max_rip_up_count=2)
    r2_v = {'net_id': 2, 'new_segments': [s_v1, s_v2, s_v3], 'new_vias': []}
    state_v = RoutingState(pcb_data=pcb_v, config=cfg_v, results=[r2_v], routed_results={2: r2_v})

    first_trial_local = {}
    def fake_vfp(p_data, nid, c, nclr, **kw):
        if nid == 1 and not first_trial_local:
            first_trial_local['s_v2_ripped'] = (s_v2 not in p_data.segments)
            first_trial_local['s_v1_kept'] = (s_v1 in p_data.segments)
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_vfp):
        net_rescue.rescue_with_blocker_rip(
            state_v, [('SIG_BIG_VIA', 1)], time_budget_s=5.0, per_net_budget_s=5.0)
    assert first_trial_local.get('s_v2_ripped') is True and first_trial_local.get('s_v1_kept') is True, (
        f'Admissible 0.50mm via footprint must select local_only slice at 0.35mm offset: {first_trial_local}'
    )


def test_vfp_exact_triggering_pad_slice_and_whole_net_fallback():
    """Blocker #5: When a 2-pad stranded net has blocker net 2 crossing ONLY
    pad #2 (16, 10) (not pad #1 (10, 10)), the _vfp_s local trial must slice
    around (16, 10) with preferred_anchor=(16, 10), AND fall back to whole-net
    rip if the local slice fails."""
    import net_rescue

    layers4 = ('F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu')
    pcb = _make_board(layers4)
    _add_net(pcb, 1, 'TWO_PAD_OPEN')
    _add_net(pcb, 2, 'PAD2_BLOCKER')

    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.22, sy=0.22, layers=('F.Cu',))
    _add_pad(pcb, 'U2', '1', 1, 16.0, 10.0, sx=0.22, sy=0.22, layers=('F.Cu',))

    _add_pad(pcb, 'R1', '1', 2, 16.0, 14.0, sx=0.3, sy=0.3, layers=('F.Cu',))
    _add_pad(pcb, 'R1', '2', 2, 16.0, 6.0, sx=0.3, sy=0.3, layers=('F.Cu',))
    s_top = _add_seg(pcb, 2, 16.0, 14.0, 16.0, 11.5, layer='F.Cu', width=0.10)
    s_mid = _add_seg(pcb, 2, 16.0, 11.5, 16.0, 8.5, layer='In1.Cu', width=0.10)
    s_bot = _add_seg(pcb, 2, 16.0, 8.5, 16.0, 6.0, layer='F.Cu', width=0.10)

    cfg = GridRouteConfig(track_width=0.10, clearance=0.10, via_size=0.45, via_drill=0.20,
                          grid_step=0.05, layers=list(layers4), max_rip_up_count=2)
    r2 = {'net_id': 2, 'new_segments': [s_top, s_mid, s_bot], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

    trials_seen = []
    def fake_connect(p_data, nid, c, nclr, **kw):
        if nid == 1:
            trials_seen.append((
                kw.get('preferred_anchor'),
                s_mid not in p_data.segments,
                s_top in p_data.segments,
                s_bot in p_data.segments,
            ))
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
        net_rescue.rescue_with_blocker_rip(
            state, [('TWO_PAD_OPEN', 1)], time_budget_s=5.0, per_net_budget_s=5.0)

    assert len(trials_seen) >= 2, f'Expected local trial + whole-net fallback, got {trials_seen}'
    # First trial: local slice centered on exact triggering pad (16.0, 10.0)
    anchor0, mid_rip0, top_kept0, bot_kept0 = trials_seen[0]
    assert anchor0 is not None and abs(anchor0[0] - 16.0) < 0.05 and abs(anchor0[1] - 10.0) < 0.05, (
        f'First _vfp_s trial must target triggering pad (16, 10), got {anchor0}'
    )
    assert mid_rip0 and top_kept0 and bot_kept0, (
        f'First trial must locally rip ONLY s_mid at (16, 10), got {trials_seen[0]}'
    )
    # Subsequent fallback: whole-net rip (all 3 segments ripped)
    assert any(mid_r and (not top_k) and (not bot_k) for _, mid_r, top_k, bot_k in trials_seen[1:]), (
        f'Expected whole-net fallback after local slice failure, got {trials_seen}'
    )


def test_cleanup_pipeline_beautify_false_scope_none_and_giant_net_strict_cap():
    """Verify (1) beautify=False works without UnboundLocalError, (2) scope_net_ids=None
    normalizes cleanly (Blocker #8), and (3) late strict_check=True micro-passes exclude
    >400-seg giant webs across BOTH beautify_stub_repair AND beautify_t_junction_split."""
    import cleanup_pipeline
    import beautify_stub_repair
    import beautify_jog

    def _build_fixture():
        b = _make_board(('F.Cu', 'B.Cu'))
        _add_net(b, 1, 'SMALL')
        _add_net(b, 2, 'GIANT_GND')
        _add_pad(b, 'U1', '1', 1, 5.0, 20.0)
        _add_pad(b, 'U1', '2', 1, 8.0, 20.0)
        sa = _add_seg(b, 1, 5.0, 20.0, 6.5, 20.0, layer='F.Cu', width=0.15)
        sb = _add_seg(b, 1, 6.5, 20.0, 8.0, 20.0, layer='F.Cu', width=0.15)
        gsegs = []
        gx, gy = 1.0, 1.0
        _add_pad(b, 'G0', '1', 2, gx, gy, sx=0.15, sy=0.15)
        for k in range(203):
            nx = gx + 0.2
            ny = gy + (0.2 if (k % 2 == 0) else -0.2)
            gsegs.append(_add_seg(b, 2, gx, gy, nx, gy, layer='F.Cu', width=0.15))
            gsegs.append(_add_seg(b, 2, nx, gy, nx, ny, layer='F.Cu', width=0.15))
            _add_pad(b, f'GP{k+1}', '1', 2, nx, ny, sx=0.15, sy=0.15)
            gx, gy = nx, ny
        res = [
            {'net_id': 1, 'new_segments': [sa, sb], 'new_vias': []},
            {'net_id': 2, 'new_segments': list(gsegs), 'new_vias': []},
        ]
        return b, res

    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.2,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'])

    # (1) beautify=False must succeed cleanly without UnboundLocalError
    pcb_off, res_off = _build_fixture()
    rep_off = cleanup_pipeline.run_post_route_cleanup(
        res_off, pcb_off, {1, 2}, cfg, beautify=False, strict_collapse=True)
    assert rep_off is not None

    # (2) scope_net_ids=None must normalize cleanly and not crash on `in scope_net_ids`
    pcb_none, res_none = _build_fixture()
    with patch.object(beautify_stub_repair, 'beautify_stub_repair', return_value=([], [])),          patch.object(beautify_stub_repair, 'beautify_t_junction_split', return_value=([], [])),          patch.object(beautify_jog, 'beautify_jog_consolidation', return_value=([], [])):
        rep_none = cleanup_pipeline.run_post_route_cleanup(
            res_none, pcb_none, None, cfg, beautify=True, strict_collapse=True)
    assert rep_none is not None

    # (3) With beautify=True + strict_collapse=True, BOTH bsr and btj must run and exclude net 2 (>400 segs)
    pcb_on, res_on = _build_fixture()
    strict_scopes_seen = []

    def spy_bsr(p, *a, **kw):
        if kw.get('strict_check'):
            n2_segs = sum(1 for s in p.segments if s.net_id == 2)
            strict_scopes_seen.append(('bsr', set(kw.get('scope_net_ids') or ()), n2_segs))
        return [], []

    def spy_btj(p, *a, **kw):
        if kw.get('strict_check'):
            n2_segs = sum(1 for s in p.segments if s.net_id == 2)
            strict_scopes_seen.append(('btj', set(kw.get('scope_net_ids') or ()), n2_segs))
        return [], []

    with patch.object(beautify_stub_repair, 'beautify_stub_repair', side_effect=spy_bsr),          patch.object(beautify_stub_repair, 'beautify_t_junction_split', side_effect=spy_btj),          patch.object(beautify_jog, 'beautify_jog_consolidation', return_value=([], [])):
        rep_on = cleanup_pipeline.run_post_route_cleanup(
            res_on, pcb_on, {1, 2}, cfg, beautify=True, strict_collapse=True)
    assert rep_on is not None
    kinds_seen = {k for k, _, _ in strict_scopes_seen}
    assert kinds_seen == {'bsr', 'btj'}, f'Expected BOTH bsr and btj strict calls, got {kinds_seen}'
    for kind, sc, n2_segs in strict_scopes_seen:
        assert n2_segs > 400, f'Fixture must keep >400 segs on net 2, got {n2_segs}'
        assert 2 not in sc, f'Giant >400-seg net 2 must be excluded from late strict {kind}: {sc}'
        assert 1 in sc, f'Normal net 1 should remain eligible in late strict {kind}: {sc}'


def test_reconcile_deadline_intersects_env_budgets_and_hard_budget_cap():
    """Blocker #6: Monotonic _RECONCILE_DEADLINE must intersect KICAD_RESCUE_BUDGET_S
    and KICAD_TERMINAL_ESC_BUDGET_S so env overrides cannot bypass reconciliation caps,
    and hard_budget_cap_s=0.0 stops blocker-rip immediately before discovery."""
    import route
    import net_rescue

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'OPEN')
    _add_net(pcb, 2, 'BLK')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0)
    _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0)
    _add_pad(pcb, 'U2', '1', 2, 11.0, 8.0)
    _add_pad(pcb, 'U2', '2', 2, 11.0, 12.0)
    s2 = _add_seg(pcb, 2, 11.0, 8.0, 11.0, 12.0)
    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.2,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    r2 = {'net_id': 2, 'new_segments': [s2], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

    # Expired monotonic _RECONCILE_DEADLINE must block rescue_failed_nets,
    # terminal_geometry_escalation, and rescue_with_blocker_rip EVEN WITH huge env budgets!
    assert route._RECONCILE_DEADLINE.get() is None
    tok = route._RECONCILE_DEADLINE.set(time.monotonic() - 1.0)
    try:
        calls = []
        with patch.dict(os.environ, {
            'KICAD_RESCUE_BUDGET_S': '600',
            'KICAD_TERMINAL_ESC_BUDGET_S': '600',
        }), patch.object(net_rescue, '_rescue_connect_net', side_effect=lambda *a, **kw: (calls.append('brip') or ([], [], 2))),              patch.object(net_rescue, '_attempt_edge', side_effect=lambda *a, **kw: (calls.append('edge') or (None, None))):
            rf_res = net_rescue.rescue_failed_nets(state, [('OPEN', 1)], pass_budget_s=100.0)
            esc_res = net_rescue.terminal_geometry_escalation(state, [('OPEN', 1)], pass_budget_s=100.0)
            brip_res = net_rescue.rescue_with_blocker_rip(state, [('OPEN', 1)], time_budget_s=100.0)
        assert not calls, f'Expired _RECONCILE_DEADLINE must prevent rescue work even with env=600s, got {calls}'
        assert rf_res is not None and rf_res['attempted'] == 0
        assert esc_res is None
        assert brip_res is not None and brip_res['attempted'] == 0
    finally:
        route._RECONCILE_DEADLINE.reset(tok)
    assert route._RECONCILE_DEADLINE.get() is None

    # hard_budget_cap_s=0.0 stops immediately without running trials
    calls2 = []
    with patch.object(net_rescue, '_rescue_connect_net', side_effect=lambda *a, **kw: (calls2.append(1) or ([], [], 2))):
        res2 = net_rescue.rescue_with_blocker_rip(
            state, [('OPEN', 1)], time_budget_s=25.0, per_net_budget_s=10.0,
            hard_budget_cap_s=0.0)
    assert res2 is not None and not calls2, f'hard_budget_cap_s=0.0 must prevent trials, got calls={calls2}'



def test_binding_size_floors_allows_auto_tier_advanced_via_rejects_below_fab_min():
    """With real DesignRules(fab_floor={'via_diameter': 0.45, 'via_drill': 0.20})
    under default --fab-tier auto / --escalation fab, Phase C must ALLOW a
    legitimate advanced-tier 0.25/0.15mm via (watchy/rp2350) while still
    REJECTING a fault-injected 0.12/0.05mm via below fab_floor_min."""
    import net_rescue
    from design_rules import DesignRules

    def _run_with_via(v_size, v_drill):
        pcb = _make_board(('F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'))
        _add_net(pcb, 1, 'STRANDED')
        _add_net(pcb, 2, 'BLOCKER')
        _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
        s_blk = _add_seg(pcb, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=0.15)
        dr = DesignRules(
            board_min={},
            classes={'Default': {'priority': 2147483647}},
            memberships={},
            net_names={1: 'STRANDED', 2: 'BLOCKER'},
            rules=[],
            copper_layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
            fab_floor={'clearance': 0.1, 'track_width': 0.0889,
                       'via_diameter': 0.45, 'via_drill': 0.20},
        )
        cfg = GridRouteConfig(track_width=0.15, clearance=0.10, via_size=0.45, via_drill=0.20,
                              grid_step=0.05, layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
                              max_rip_up_count=2, rules=dr)
        r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
        state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

        s1 = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.10, layer='F.Cu', net_id=1)
        v1 = Via(x=10.5, y=10.0, size=v_size, drill=v_drill, layers=['F.Cu', 'B.Cu'], net_id=1)
        s2 = Segment(start_x=11.0, start_y=8.0, end_x=11.0, end_y=12.0, width=0.10, layer='B.Cu', net_id=2)
        v2a = Via(x=11.0, y=8.0, size=0.30, drill=0.15, layers=['F.Cu', 'B.Cu'], net_id=2)
        v2b = Via(x=11.0, y=12.0, size=0.30, drill=0.15, layers=['F.Cu', 'B.Cu'], net_id=2)

        def fake_connect(p_data, nid, c, nclr, **kw):
            if nid == 1:
                p_data.segments.append(s1)
                p_data.vias.append(v1)
                return [{'net_id': 1, 'new_segments': [s1], 'new_vias': [v1]}], [c], 1
            if nid == 2:
                p_data.segments.append(s2)
                p_data.vias.extend([v2a, v2b])
                return [{'net_id': 2, 'new_segments': [s2], 'new_vias': [v2a, v2b]}], [c], 1
            return [], [], 2

        with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
            return net_rescue.rescue_with_blocker_rip(
                state, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)

    ok_res = _run_with_via(0.25, 0.15)
    assert ok_res and 'STRANDED' in ok_res['recovered'], (
        f'Advanced-tier 0.25/0.15mm via under --fab-tier auto must be ACCEPTED, got {ok_res}'
    )
    bad_res = _run_with_via(0.12, 0.05)
    assert bad_res and not bad_res['recovered'], (
        f'Below-fab-min 0.12/0.05mm via must be REJECTED, got {bad_res}'
    )


def test_r2_1_design_rules_dru_copy_does_not_poison_live_cache():
    """Codex R2 #1: dataclasses.replace(rules, ..., _cache={}) must isolate the
    alternate DRU-only resolver cache so live DesignRules._cache is never poisoned."""
    import net_rescue
    from design_rules import DesignRules, parse_dru

    pcb = _make_board(('F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'STRANDED')
    _add_net(pcb, 2, 'BLOCKER')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
    s_blk = _add_seg(pcb, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=0.15)

    # Custom rule on an unrelated net (net 99) so _brip_dru_only is constructed,
    # while board_min declares 0.50mm via diameter on the live DesignRules object.
    dummy_rules = parse_dru('(version 1) (rule "other_net_rule" (condition "A.NetName == \'OTHER\'") (constraint track_width (min 0.20mm)))')[0]
    dr = DesignRules(
        board_min={'min_via_diameter': 0.50, 'min_via_drill': 0.25},
        classes={'Default': {'priority': 2147483647}},
        memberships={},
        net_names={1: 'STRANDED', 2: 'BLOCKER'},
        rules=dummy_rules,
        copper_layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
        fab_floor={'clearance': 0.1, 'track_width': 0.0889,
                   'via_diameter': 0.45, 'via_drill': 0.20},
    )
    cfg = GridRouteConfig(track_width=0.15, clearance=0.10, via_size=0.50, via_drill=0.25,
                          grid_step=0.05, layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
                          max_rip_up_count=2, rules=dr)
    r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

    with patch.object(net_rescue, '_rescue_connect_net', return_value=([], [], 2)):
        net_rescue.rescue_with_blocker_rip(
            state, [('STRANDED', 1)], time_budget_s=2.0, per_net_budget_s=2.0)

    # Live DesignRules._cache MUST NOT have been poisoned with None/0.0 from _brip_dru_only!
    assert dr.floor('via_diameter', 1, layer='F.Cu', type='via') == 0.50, (
        f'Live DesignRules._cache was poisoned! Got {dr.floor("via_diameter", 1, layer="F.Cu", type="via")}'
    )


def test_r2_2_shared_reconcile_deadline_and_discovery_sweep_polling():
    """Codex R2 #2: route._RECONCILE_DEADLINE is net_rescue._RECONCILE_DEADLINE
    (works when route.py runs as CLI __main__), and discovery sweep stops
    immediately when the deadline expires mid-scan."""
    import route
    import net_rescue

    assert route._RECONCILE_DEADLINE is net_rescue._RECONCILE_DEADLINE

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'OPEN')
    _add_net(pcb, 2, 'SEG_CLOUD')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
    segs = [_add_seg(pcb, 2, 11.0 + i * 0.01, 8.0, 11.0 + i * 0.01, 12.0) for i in range(205)]
    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.20,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    r2 = {'net_id': 2, 'new_segments': list(segs), 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

    visited = [0]
    orig_pt_seg = None
    from geometry_utils import point_to_segment_distance as _orig_pt_seg
    orig_pt_seg = _orig_pt_seg

    # Deadline starts at t=100.0 + 1.0 = 101.0; after 12 monotonic checks, clock jumps to 105.0 (expired)
    ticks = [0]
    def fake_mono():
        ticks[0] += 1
        return 100.0 if ticks[0] <= 12 else 105.0

    def counting_pt_seg(*a, **kw):
        visited[0] += 1
        return orig_pt_seg(*a, **kw)

    tok = net_rescue._RECONCILE_DEADLINE.set(101.0)
    try:
        with patch.object(net_rescue.time, 'monotonic', side_effect=fake_mono),              patch('geometry_utils.point_to_segment_distance', side_effect=counting_pt_seg),              patch.object(net_rescue, '_rescue_connect_net', return_value=([], [], 2)):
            net_rescue.rescue_with_blocker_rip(
                state, [('OPEN', 1)], time_budget_s=60.0, per_net_budget_s=60.0)
    finally:
        net_rescue._RECONCILE_DEADLINE.reset(tok)

    assert visited[0] < 50, f'Discovery sweep must abort on deadline expiry, visited {visited[0]} >= 50'


def test_r2_3_phase_c_via_floor_no_min_lowering_no_narrow_and_per_layer_rule():
    """Codex R2 #3:
    (a) Low net_via=(0.12, 0.05) never lowers fab_floor_min (0.25/0.15) -> 0.12/0.05 via REJECTED;
    (b) may_narrow()=False (escalation='off') enforces nominal net_via=(0.60, 0.30) -> 0.25/0.15 via REJECTED;
    (c) Through-via (0.35mm) spanning a B.Cu 0.55mm via rule is REJECTED."""
    import net_rescue
    from design_rules import DesignRules, parse_dru

    def _run_case(via_sz, via_dr, cfg_via_sz, cfg_via_dr, rules=None, narrow_allowed=True):
        layers = ('F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu')
        pcb = _make_board(layers)
        _add_net(pcb, 1, 'STRANDED')
        _add_net(pcb, 2, 'BLOCKER')
        _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
        s_blk = _add_seg(pcb, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=0.15)
        cfg = GridRouteConfig(
            track_width=0.15, clearance=0.10,
            via_size=cfg_via_sz, via_drill=cfg_via_dr,
            net_via_sizes={1: (cfg_via_sz, cfg_via_dr)},
            grid_step=0.05, layers=list(layers), max_rip_up_count=2, rules=rules,
        )
        r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
        state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

        s1 = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.15, layer='F.Cu', net_id=1)
        v1 = Via(x=10.5, y=10.0, size=via_sz, drill=via_dr, layers=['F.Cu', 'B.Cu'], net_id=1)
        s2 = Segment(start_x=11.0, start_y=8.0, end_x=11.0, end_y=12.0, width=0.15, layer='B.Cu', net_id=2)
        v2a = Via(x=11.0, y=8.0, size=max(cfg_via_sz, 0.60), drill=max(cfg_via_dr, 0.30), layers=['F.Cu', 'B.Cu'], net_id=2)
        v2b = Via(x=11.0, y=12.0, size=max(cfg_via_sz, 0.60), drill=max(cfg_via_dr, 0.30), layers=['F.Cu', 'B.Cu'], net_id=2)

        def fake_connect(p_data, nid, c, nclr, **kw):
            if nid == 1:
                p_data.segments.append(s1)
                p_data.vias.append(v1)
                return [{'net_id': 1, 'new_segments': [s1], 'new_vias': [v1]}], [c], 1
            if nid == 2:
                p_data.segments.append(s2)
                p_data.vias.extend([v2a, v2b])
                return [{'net_id': 2, 'new_segments': [s2], 'new_vias': [v2a, v2b]}], [c], 1
            return [], [], 2

        import fab_tiers
        with patch.object(fab_tiers, 'may_narrow', return_value=narrow_allowed),              patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
            return net_rescue.rescue_with_blocker_rip(
                state, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)

    # (a) net_via below fab floor cannot lower fab_floor_min -> 0.12/0.05 via REJECTED
    res_a = _run_case(0.12, 0.05, cfg_via_sz=0.12, cfg_via_dr=0.05, narrow_allowed=True)
    assert res_a and not res_a['recovered'], f'(a) 0.12/0.05 via must be rejected even if net_via=0.12/0.05: {res_a}'

    # (b) may_narrow()=False enforces nominal net_via=(0.60, 0.30) -> 0.25/0.15 via REJECTED
    res_b = _run_case(0.25, 0.15, cfg_via_sz=0.60, cfg_via_dr=0.30, narrow_allowed=False)
    assert res_b and not res_b['recovered'], f'(b) 0.25/0.15 via must be rejected when may_narrow=False & net_via=0.60/0.30: {res_b}'

    # (c) B.Cu-only 0.55mm via rule rejects 0.35mm through-via spanning F.Cu..B.Cu
    bcu_via_rules = parse_dru('(version 1) (rule "bcu_big_via" (layer "B.Cu") (constraint via_diameter (min 0.55mm)))')[0]
    dr_bcu = DesignRules(
        board_min={},
        classes={'Default': {'priority': 2147483647}},
        memberships={},
        net_names={1: 'STRANDED', 2: 'BLOCKER'},
        rules=bcu_via_rules,
        copper_layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
        fab_floor={'clearance': 0.1, 'track_width': 0.0889, 'via_diameter': 0.45, 'via_drill': 0.20},
    )
    res_c = _run_case(0.35, 0.20, cfg_via_sz=0.45, cfg_via_dr=0.20, rules=dr_bcu, narrow_allowed=True)
    assert res_c and not res_c['recovered'], f'(c) 0.35mm through-via crossing B.Cu 0.55mm rule must be rejected: {res_c}'


def test_r2_4_orphan_identity_swap_and_partial_third_net_pour_rejected():
    """Codex R2 #4:
    (a) Replacing 1 pre-existing padless segment with a NEW detached segment elsewhere
        (1 -> 1 count, new identity) must be rejected;
    (b) Splitting a connected pair on an already-partial 3-pad third-net pour (2 -> 3)
        must be rejected."""
    import net_rescue

    # (a) Pre-existing padless segment replaced by a NEW detached segment elsewhere
    pcb_a, cfg_a, state_a, b_res_a, _, (new_s1, new_s2_a, new_s2_b, new_v2_a, new_v2_b) = _make_preexisting_commit_fixture()
    old_orphan = _add_seg(pcb_a, 2, 11.0, 10.0, 11.2, 10.0, layer='B.Cu', width=0.15)  # inside local rip window!
    b_res_a['new_segments'].append(old_orphan)
    new_orphan = Segment(start_x=46.0, start_y=46.0, end_x=48.0, end_y=46.0, width=0.15, layer='B.Cu', net_id=2)

    def fake_swap_orphan(p_data, nid, c, nclr, **kw):
        if nid == 1:
            p_data.segments.append(new_s1)
            return [{'net_id': 1, 'new_segments': [new_s1], 'new_vias': []}], [c], 1
        if nid == 2:
            p_data.segments.extend([new_s2_a, new_s2_b, new_orphan])
            p_data.vias.extend([new_v2_a, new_v2_b])
            return [{'net_id': 2, 'new_segments': [new_s2_a, new_s2_b, new_orphan], 'new_vias': [new_v2_a, new_v2_b]}], [c], 1
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_swap_orphan):
        sum_a = net_rescue.rescue_with_blocker_rip(
            state_a, [('STRANDED', 1)],
            time_budget_s=5.0, per_net_budget_s=5.0,
            transactional_rip_names={'PRE_BLOCKER'},
        )
    assert sum_a and not sum_a['recovered'], (
        f'Replacing old padless island with a NEW detached segment must be rejected: {sum_a}'
    )

    # (b) Already-partial 3-pad third-net pour (2 parts: G1+G2 connected in zone, G3 outside -> split 2 -> 3)
    pcb_p = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb_p, 1, 'STRANDED')
    _add_net(pcb_p, 2, 'BLOCKER')
    _add_net(pcb_p, 3, 'PARTIAL_POUR')
    _add_pad(pcb_p, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb_p, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb_p, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb_p, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
    _add_pad(pcb_p, 'G1', '1', 3, 20.0, 20.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    _add_pad(pcb_p, 'G2', '1', 3, 25.0, 20.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    _add_pad(pcb_p, 'G3', '1', 3, 40.0, 40.0, sx=0.4, sy=0.4, layers=('B.Cu',))  # outside zone -> already 2 parts!
    pcb_p.zones.append(Zone(
        net_id=3, net_name='PARTIAL_POUR', layer='B.Cu',
        polygon=[(18.0, 18.0), (27.0, 18.0), (27.0, 22.0), (18.0, 22.0)],
        clearance=0.2,
    ))
    s_blk_p = _add_seg(pcb_p, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=0.15)
    cfg_p = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.20,
                            grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    r2_p = {'net_id': 2, 'new_segments': [s_blk_p], 'new_vias': []}
    state_p = RoutingState(pcb_data=pcb_p, config=cfg_p, results=[r2_p], routed_results={2: r2_p})

    s1_p = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.15, layer='F.Cu', net_id=1)
    s2_p1 = Segment(start_x=11.0, start_y=8.0, end_x=22.5, end_y=8.0, width=0.15, layer='B.Cu', net_id=2)
    s2_p2 = Segment(start_x=22.5, start_y=8.0, end_x=22.5, end_y=24.0, width=0.30, layer='B.Cu', net_id=2)
    s2_p3 = Segment(start_x=22.5, start_y=24.0, end_x=11.0, end_y=12.0, width=0.15, layer='B.Cu', net_id=2)
    v2_p1 = Via(x=11.0, y=8.0, size=0.35, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)
    v2_p2 = Via(x=11.0, y=12.0, size=0.35, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)

    def fake_split_partial(p_data, nid, c, nclr, **kw):
        if nid == 1:
            p_data.segments.append(s1_p)
            return [{'net_id': 1, 'new_segments': [s1_p], 'new_vias': []}], [c], 1
        if nid == 2:
            p_data.segments.extend([s2_p1, s2_p2, s2_p3])
            p_data.vias.extend([v2_p1, v2_p2])
            return [{'net_id': 2, 'new_segments': [s2_p1, s2_p2, s2_p3], 'new_vias': [v2_p1, v2_p2]}], [c], 1
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_split_partial):
        sum_p = net_rescue.rescue_with_blocker_rip(
            state_p, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)
    assert sum_p and not sum_p['recovered'], (
        f'Splitting connected pair on already-partial 3-pad third-net pour (2 -> 3) must be rejected: {sum_p}'
    )


def test_r2_6_pre_journal_interrupt_does_not_null_working_obstacles():
    """Codex R2 #6: KeyboardInterrupt during pre-publication snapshot copy must
    NOT leave state.working_obstacles cleared to None on the uncached-donor path."""
    import copy as _copy
    import net_rescue

    pcb, cfg, state, b_res, _, (new_s1, new_s2_a, new_s2_b, new_v2_a, new_v2_b) = _make_preexisting_commit_fixture()
    wo_sentinel = object()
    state.working_obstacles = wo_sentinel
    state._base_map_exclusions = set()  # forces _has_uncached_donor = True

    def fake_connect(p_data, nid, c, nclr, **kw):
        if nid == 1:
            p_data.segments.append(new_s1)
            return [{'net_id': 1, 'new_segments': [new_s1], 'new_vias': []}], [c], 1
        if nid == 2:
            p_data.segments.extend([new_s2_a, new_s2_b])
            p_data.vias.extend([new_v2_a, new_v2_b])
            return [{'net_id': 2, 'new_segments': [new_s2_a, new_s2_b], 'new_vias': [new_v2_a, new_v2_b]}], [c], 1
        return [], [], 2

    def interrupt_copy(obj):
        raise KeyboardInterrupt('interrupt during snapshot copy')

    raised = False
    try:
        with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect),              patch.object(_copy, 'copy', side_effect=interrupt_copy):
            net_rescue.rescue_with_blocker_rip(
                state, [('STRANDED', 1)],
                time_budget_s=5.0, per_net_budget_s=5.0,
                transactional_rip_names={'PRE_BLOCKER'},
            )
    except KeyboardInterrupt:
        raised = True

    assert raised, 'KeyboardInterrupt must propagate'
    assert state.working_obstacles is wo_sentinel, (
        'state.working_obstacles must NOT be nulled before entering try/except BaseException'
    )


def test_r3_1_pour_split_retries_with_split_layer_forbidden_and_never_bypasses():
    """Codex R3 #1: Third-net partial pours are NEVER bypassed; when a trial
    splits a B.Cu partial pour (2 -> 3), Phase C rejects it and retries ONCE
    with B.Cu forbidden (-1.0), committing only if the pour-safe retry preserves
    the pour."""
    import net_rescue

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'STRANDED')
    _add_net(pcb, 2, 'BLOCKER')
    _add_net(pcb, 3, 'PARTIAL_POUR')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'G1', '1', 3, 20.0, 20.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    _add_pad(pcb, 'G2', '1', 3, 25.0, 20.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    _add_pad(pcb, 'G3', '1', 3, 40.0, 40.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    pcb.zones.append(Zone(
        net_id=3, net_name='PARTIAL_POUR', layer='B.Cu',
        polygon=[(18.0, 18.0), (27.0, 18.0), (27.0, 22.0), (18.0, 22.0)],
        clearance=0.2,
    ))
    s_blk = _add_seg(pcb, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=0.15)
    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.20,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

    seen_a_forbid = []
    seen_b_forbid = []
    def fake_connect(p_data, nid, c, nclr, **kw):
        lc = list(getattr(c, 'layer_costs', None) or [])
        bcu_forbid = (len(lc) >= 2 and lc[1] < 0)
        if nid == 1:
            seen_a_forbid.append(bcu_forbid)
            s1 = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.15, layer='F.Cu', net_id=1)
            p_data.segments.append(s1)
            return [{'net_id': 1, 'new_segments': [s1], 'new_vias': []}], [c], 1
        if nid == 2:
            seen_b_forbid.append(bcu_forbid)
            if not bcu_forbid:
                # Attempt 1: splits B.Cu pour (2 -> 3)
                sa = Segment(start_x=11.0, start_y=8.0, end_x=22.5, end_y=8.0, width=0.15, layer='B.Cu', net_id=2)
                sb = Segment(start_x=22.5, start_y=8.0, end_x=22.5, end_y=24.0, width=0.30, layer='B.Cu', net_id=2)
                sc = Segment(start_x=22.5, start_y=24.0, end_x=11.0, end_y=12.0, width=0.15, layer='B.Cu', net_id=2)
                va = Via(x=11.0, y=8.0, size=0.35, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)
                vb = Via(x=11.0, y=12.0, size=0.35, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)
                p_data.segments.extend([sa, sb, sc])
                p_data.vias.extend([va, vb])
                return [{'net_id': 2, 'new_segments': [sa, sb, sc], 'new_vias': [va, vb]}], [c], 1
            else:
                # Retry with B.Cu forbidden: routes cleanly around U1.2 on F.Cu without touching B.Cu pour!
                sa = Segment(start_x=11.0, start_y=8.0, end_x=14.0, end_y=8.0, width=0.15, layer='F.Cu', net_id=2)
                sb = Segment(start_x=14.0, start_y=8.0, end_x=14.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
                sc = Segment(start_x=14.0, start_y=12.0, end_x=11.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
                p_data.segments.extend([sa, sb, sc])
                return [{'net_id': 2, 'new_segments': [sa, sb, sc], 'new_vias': []}], [c], 1
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
        summary = net_rescue.rescue_with_blocker_rip(
            state, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)
    assert seen_a_forbid == [False, False], f'Phase A did not split pour, must stay unrestricted: {seen_a_forbid}'
    assert seen_b_forbid == [False, True], f'Phase B split B.Cu pour, must retry with B.Cu forbidden: {seen_b_forbid}'
    assert summary and 'STRANDED' in summary['recovered'], f'Pour-safe retry must commit, got {summary}'
    assert not any(s.layer == 'B.Cu' and s.net_id == 2 for s in pcb.segments), 'Splitting B.Cu copper must NOT ship'


def test_r3_3_donor_slice_ranking_loop_aborts_on_expiry():
    """Codex R3 #3: Expiring immediately after the segment scan must abort the
    donor-slice ranking loop without running 200+ _collect_rip_slice checks."""
    import net_rescue

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'OPEN')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
    results = []
    routed = {}
    # 120 distinct donor nets clustered near U1.1
    for i in range(120):
        nid = 10 + i
        _add_net(pcb, nid, f'D{i}')
        _add_pad(pcb, f'P{i}', '1', nid, 10.2 + (i % 10) * 0.05, 9.5, sx=0.2, sy=0.2)
        _add_pad(pcb, f'P{i}', '2', nid, 10.2 + (i % 10) * 0.05, 10.5, sx=0.2, sy=0.2)
        s = _add_seg(pcb, nid, 10.2 + (i % 10) * 0.05, 9.5, 10.2 + (i % 10) * 0.05, 10.5)
        r = {'net_id': nid, 'new_segments': [s], 'new_vias': []}
        results.append(r)
        routed[nid] = r
    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.20,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    state = RoutingState(pcb_data=pcb, config=cfg, results=results, routed_results=routed)

    # Expire deadline right after the 120-segment scan completes (entering donor-slice loop)
    calls = [0]
    def fake_mono():
        calls[0] += 1
        # Enough checks for setup + 120 segs, then jump past deadline inside donor-slice loop
        return 100.0 if calls[0] <= 260 else 200.0

    slice_buckets_calls = [0]
    orig_buckets = net_rescue._net_copper_buckets
    def count_buckets(pd):
        slice_buckets_calls[0] += 1
        return orig_buckets(pd)

    tok = net_rescue._RECONCILE_DEADLINE.set(110.0)
    try:
        with patch.object(net_rescue.time, 'monotonic', side_effect=fake_mono),              patch.object(net_rescue, '_net_copper_buckets', side_effect=count_buckets),              patch.object(net_rescue, '_rescue_connect_net', return_value=([], [], 2)):
            net_rescue.rescue_with_blocker_rip(
                state, [('OPEN', 1)], time_budget_s=60.0, per_net_budget_s=60.0)
    finally:
        net_rescue._RECONCILE_DEADLINE.reset(tok)

    assert slice_buckets_calls[0] < 40, (
        f'Donor-slice loop must abort on expiry, saw {slice_buckets_calls[0]} bucket calls'
    )


def test_r3_4_per_net_nominal_track_width_when_narrowing_disabled():
    """Codex R3 #4: When may_narrow()=False (escalation='off'), Phase C must use
    per-net get_net_track_width(nid, layer):
    - accepts a valid 0.15mm net-class repair on a 0.25mm global board;
    - rejects a 0.15mm track on a 0.25mm net-class net."""
    import net_rescue
    import fab_tiers

    def _run_tw(net_cls_w, global_w, emitted_w):
        pcb = _make_board(('F.Cu', 'B.Cu'))
        _add_net(pcb, 1, 'STRANDED')
        _add_net(pcb, 2, 'BLOCKER')
        _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
        _add_pad(pcb, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
        s_blk = _add_seg(pcb, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=global_w)
        cfg = GridRouteConfig(
            track_width=global_w, clearance=0.10, via_size=0.45, via_drill=0.20,
            net_track_widths={1: net_cls_w, 2: global_w},
            grid_step=0.05, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2,
        )
        r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
        state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

        s1 = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=emitted_w, layer='F.Cu', net_id=1)
        s2 = Segment(start_x=11.0, start_y=8.0, end_x=11.0, end_y=12.0, width=global_w, layer='B.Cu', net_id=2)
        v2a = Via(x=11.0, y=8.0, size=0.45, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)
        v2b = Via(x=11.0, y=12.0, size=0.45, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)

        def fake_connect(p_data, nid, c, nclr, **kw):
            if nid == 1:
                p_data.segments.append(s1)
                return [{'net_id': 1, 'new_segments': [s1], 'new_vias': []}], [c], 1
            if nid == 2:
                p_data.segments.append(s2)
                p_data.vias.extend([v2a, v2b])
                return [{'net_id': 2, 'new_segments': [s2], 'new_vias': [v2a, v2b]}], [c], 1
            return [], [], 2

        with patch.object(fab_tiers, 'may_narrow', return_value=False),              patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
            return net_rescue.rescue_with_blocker_rip(
                state, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)

    # (a) 0.15mm net-class on 0.25mm global board: 0.15mm track ACCEPTED
    ok = _run_tw(net_cls_w=0.15, global_w=0.25, emitted_w=0.15)
    assert ok and 'STRANDED' in ok['recovered'], f'0.15mm net-class repair on 0.25mm board must be accepted: {ok}'

    # (b) 0.25mm net-class on 0.15mm global board: 0.15mm track REJECTED
    bad = _run_tw(net_cls_w=0.25, global_w=0.15, emitted_w=0.15)
    assert bad and not bad['recovered'], f'0.15mm track on 0.25mm net-class must be rejected when may_narrow=False: {bad}'


def test_r3_2_uncached_donor_rollback_obs_registered_before_clear():
    """Codex R3 #2: On the uncached-donor publication path, _rollback_obs must
    be registered BEFORE state.working_obstacles = None so a BaseException
    immediately after clearing working_obstacles restores the original object."""
    import net_rescue

    pcb, cfg, base_state, b_res, _, (new_s1, new_s2_a, new_s2_b, new_v2_a, new_v2_b) = _make_preexisting_commit_fixture()
    wo_sentinel = object()
    fired = [False]

    class _InterruptOnClearState(RoutingState):
        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)
            if name == 'working_obstacles' and value is None and not fired[0]:
                fired[0] = True
                raise KeyboardInterrupt('interrupt immediately after working_obstacles = None')

    state = _InterruptOnClearState(
        pcb_data=base_state.pcb_data,
        config=base_state.config,
        results=base_state.results,
        routed_results=base_state.routed_results,
        working_obstacles=wo_sentinel,
    )
    state._base_map_exclusions = set()  # forces _has_uncached_donor = True

    def fake_connect(p_data, nid, c, nclr, **kw):
        if nid == 1:
            p_data.segments.append(new_s1)
            return [{'net_id': 1, 'new_segments': [new_s1], 'new_vias': []}], [c], 1
        if nid == 2:
            p_data.segments.extend([new_s2_a, new_s2_b])
            p_data.vias.extend([new_v2_a, new_v2_b])
            return [{'net_id': 2, 'new_segments': [new_s2_a, new_s2_b], 'new_vias': [new_v2_a, new_v2_b]}], [c], 1
        return [], [], 2

    raised = False
    try:
        with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
            net_rescue.rescue_with_blocker_rip(
                state, [('STRANDED', 1)],
                time_budget_s=5.0, per_net_budget_s=5.0,
                transactional_rip_names={'PRE_BLOCKER'},
            )
    except KeyboardInterrupt:
        raised = True

    assert raised and fired[0], 'KeyboardInterrupt must trigger on working_obstacles = None'
    assert state.working_obstacles is wo_sentinel, (
        'working_obstacles must be restored by _rollback_obs when interrupted right after clearing'
    )



def test_r4_1_pour_split_forbids_only_touched_layer_on_multilayer_pour():
    """Codex R4 #1: When a split third-net pour exists on BOTH F.Cu and B.Cu
    but Phase B only drew segments on B.Cu, Phase C must forbid ONLY B.Cu
    (leaving F.Cu routable!) rather than forbidding both F.Cu and B.Cu."""
    import net_rescue

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'STRANDED')
    _add_net(pcb, 2, 'BLOCKER')
    _add_net(pcb, 3, 'DUAL_LAYER_POUR')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'G1', '1', 3, 20.0, 20.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    _add_pad(pcb, 'G2', '1', 3, 25.0, 20.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    # Third-net pour has zones on BOTH F.Cu AND B.Cu!
    pcb.zones.append(Zone(
        net_id=3, net_name='DUAL_LAYER_POUR', layer='F.Cu',
        polygon=[(18.0, 18.0), (27.0, 18.0), (27.0, 22.0), (18.0, 22.0)],
        clearance=0.2,
    ))
    pcb.zones.append(Zone(
        net_id=3, net_name='DUAL_LAYER_POUR', layer='B.Cu',
        polygon=[(18.0, 18.0), (27.0, 18.0), (27.0, 22.0), (18.0, 22.0)],
        clearance=0.2,
    ))
    s_blk = _add_seg(pcb, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=0.15)
    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.20,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

    seen_b_lc = []
    def fake_connect(p_data, nid, c, nclr, **kw):
        lc = list(getattr(c, 'layer_costs', None) or [])
        bcu_forbid = (len(lc) >= 2 and lc[1] < 0)
        fcu_forbid = (len(lc) >= 1 and lc[0] < 0)
        if nid == 1:
            s1 = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.15, layer='F.Cu', net_id=1)
            p_data.segments.append(s1)
            return [{'net_id': 1, 'new_segments': [s1], 'new_vias': []}], [c], 1
        if nid == 2:
            seen_b_lc.append((fcu_forbid, bcu_forbid))
            if not bcu_forbid:
                sa = Segment(start_x=11.0, start_y=8.0, end_x=22.5, end_y=8.0, width=0.15, layer='B.Cu', net_id=2)
                sb = Segment(start_x=22.5, start_y=8.0, end_x=22.5, end_y=24.0, width=0.30, layer='B.Cu', net_id=2)
                sc = Segment(start_x=22.5, start_y=24.0, end_x=11.0, end_y=12.0, width=0.15, layer='B.Cu', net_id=2)
                va = Via(x=11.0, y=8.0, size=0.35, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)
                vb = Via(x=11.0, y=12.0, size=0.35, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=2)
                p_data.segments.extend([sa, sb, sc])
                p_data.vias.extend([va, vb])
                return [{'net_id': 2, 'new_segments': [sa, sb, sc], 'new_vias': [va, vb]}], [c], 1
            else:
                sa = Segment(start_x=11.0, start_y=8.0, end_x=14.0, end_y=8.0, width=0.15, layer='F.Cu', net_id=2)
                sb = Segment(start_x=14.0, start_y=8.0, end_x=14.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
                sc = Segment(start_x=14.0, start_y=12.0, end_x=11.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
                p_data.segments.extend([sa, sb, sc])
                return [{'net_id': 2, 'new_segments': [sa, sb, sc], 'new_vias': []}], [c], 1
        return [], [], 2

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
        summary = net_rescue.rescue_with_blocker_rip(
            state, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)
    assert seen_b_lc == [(False, False), (False, True)], (
        f'Must forbid ONLY touched B.Cu (leaving F.Cu routable), got {seen_b_lc}'
    )
    assert summary and 'STRANDED' in summary['recovered'], f'Retry on F.Cu must succeed: {summary}'


def test_r4_2_rejected_trial_rolls_back_fab_ledger_clearance_and_route_trace():
    """Codex R4 #2: Rejected Phase B/C trials must roll back fab_tiers._LEDGER,
    clearance_ledger._min_clearance, board_info.min_clearance_used, and
    pcb_data._route_trace events/_seq."""
    import net_rescue
    import fab_tiers
    import clearance_ledger
    from route_trace import RouteTrace

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'STRANDED')
    _add_net(pcb, 2, 'BLOCKER')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
    s_blk = _add_seg(pcb, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=0.15)
    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.45, via_drill=0.20,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

    rt = RouteTrace(['F.Cu', 'B.Cu'])
    rt.record_add([s_blk], [], net_id=2, net_name='BLOCKER', event='route')
    pcb._route_trace = rt

    orig_ft = len(fab_tiers._LEDGER['fab_tier'])
    orig_nar = len(fab_tiers._LEDGER['narrowed'])
    orig_cl = clearance_ledger._min_clearance
    pcb.board_info.min_clearance_used = 0.15
    orig_ev_len = len(rt.events)
    orig_seq = rt._seq

    def fake_connect(p_data, nid, c, nclr, **kw):
        # Emit rejected fab_tier / narrowing / clearance / trace entries, then fail Phase B
        fab_tiers._LEDGER['fab_tier'].append('rejected trial escalation')
        fab_tiers.note_narrowing(nid, 'via_diameter', 0.45, 0.25, 'rejected-trial')
        clearance_ledger._min_clearance = 0.05
        p_data.board_info.min_clearance_used = 0.05
        if nid == 1:
            s1 = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.15, layer='F.Cu', net_id=1)
            p_data.segments.append(s1)
            rt.record_add([s1], [], net_id=1, net_name='STRANDED', event='route')
            return [{'net_id': 1, 'new_segments': [s1], 'new_vias': []}], [c], 1
        return [], [], 2  # Phase B fails -> rollback!

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
        summary = net_rescue.rescue_with_blocker_rip(
            state, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)

    assert summary and not summary['recovered']
    assert len(fab_tiers._LEDGER['fab_tier']) == orig_ft, 'Rejected fab_tier entries leaked'
    assert len(fab_tiers._LEDGER['narrowed']) == orig_nar, 'Rejected narrowed entries leaked'
    assert clearance_ledger._min_clearance == orig_cl, 'Rejected clearance_ledger min leaked'
    assert pcb.board_info.min_clearance_used == 0.15, 'Rejected board_info.min_clearance_used leaked'
    assert len(rt.events) == orig_ev_len and rt._seq == orig_seq, 'Rejected RouteTrace events leaked'


def test_r4_3_expiry_during_pour_grading_and_before_publication_aborts_without_commit():
    """Codex R4 #3: Expiring during Phase C pour grading OR immediately before
    publication must roll back cleanly and never commit past deadline."""
    import net_rescue
    import plane_fill_model

    # (a) Expiry during pour grading aborts loop without checking remaining pours or committing
    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'STRANDED')
    _add_net(pcb, 2, 'BLOCKER')
    _add_net(pcb, 3, 'POUR_A')
    _add_net(pcb, 4, 'POUR_B')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'GA1', '1', 3, 20.0, 20.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    _add_pad(pcb, 'GA2', '1', 3, 25.0, 20.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    _add_pad(pcb, 'GB1', '1', 4, 30.0, 30.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    _add_pad(pcb, 'GB2', '1', 4, 35.0, 30.0, sx=0.4, sy=0.4, layers=('B.Cu',))
    pcb.zones.append(Zone(net_id=3, net_name='POUR_A', layer='B.Cu',
                          polygon=[(18.0, 18.0), (27.0, 18.0), (27.0, 22.0), (18.0, 22.0)], clearance=0.2))
    pcb.zones.append(Zone(net_id=4, net_name='POUR_B', layer='B.Cu',
                          polygon=[(28.0, 28.0), (37.0, 28.0), (37.0, 32.0), (28.0, 32.0)], clearance=0.2))
    s_blk = _add_seg(pcb, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=0.15)
    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.20,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'], max_rip_up_count=2)
    r2 = {'net_id': 2, 'new_segments': [s_blk], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})

    def fake_connect_ok(p_data, nid, c, nclr, **kw):
        if nid == 1:
            s1 = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.15, layer='F.Cu', net_id=1)
            p_data.segments.append(s1)
            return [{'net_id': 1, 'new_segments': [s1], 'new_vias': []}], [c], 1
        if nid == 2:
            sa = Segment(start_x=11.0, start_y=8.0, end_x=14.0, end_y=8.0, width=0.15, layer='F.Cu', net_id=2)
            sb = Segment(start_x=14.0, start_y=8.0, end_x=14.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
            sc = Segment(start_x=14.0, start_y=12.0, end_x=11.0, end_y=12.0, width=0.15, layer='F.Cu', net_id=2)
            p_data.segments.extend([sa, sb, sc])
            return [{'net_id': 2, 'new_segments': [sa, sb, sc], 'new_vias': []}], [c], 1
        return [], [], 2

    zm_calls = [0]
    real_get_zm = plane_fill_model.get_zone_model
    tok_ref = [None]
    def expire_on_first_zm(v, z):
        zm_calls[0] += 1
        res = real_get_zm(v, z)
        # Expire reconcile deadline after first zone check
        net_rescue._RECONCILE_DEADLINE.set(time.monotonic() - 1.0)
        return res

    tok = net_rescue._RECONCILE_DEADLINE.set(time.monotonic() + 30.0)
    try:
        with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect_ok),              patch.object(plane_fill_model, 'get_zone_model', side_effect=expire_on_first_zm):
            sum_a = net_rescue.rescue_with_blocker_rip(
                state, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)
    finally:
        net_rescue._RECONCILE_DEADLINE.reset(tok)

    assert zm_calls[0] == 1, f'Pour grading must abort immediately on expiry, saw {zm_calls[0]} calls'
    assert sum_a and not sum_a['recovered'], f'Expired pour grading must NOT commit: {sum_a}'

    # (b) Expiry immediately before publication (after Phase C passes, no zones) must NOT commit
    pcb2 = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb2, 1, 'STRANDED')
    _add_net(pcb2, 2, 'BLOCKER')
    _add_pad(pcb2, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb2, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb2, 'U2', '1', 2, 11.0, 8.0, sx=0.3, sy=0.3)
    _add_pad(pcb2, 'U2', '2', 2, 11.0, 12.0, sx=0.3, sy=0.3)
    s_blk2 = _add_seg(pcb2, 2, 11.0, 8.0, 11.0, 12.0, layer='F.Cu', width=0.15)
    r2_b = {'net_id': 2, 'new_segments': [s_blk2], 'new_vias': []}
    state2 = RoutingState(pcb_data=pcb2, config=cfg, results=[r2_b], routed_results={2: r2_b})

    real_drc_ok = net_rescue._blocker_rip_drc_ok
    def expire_after_drc(*a, **kw):
        ok = real_drc_ok(*a, **kw)
        net_rescue._RECONCILE_DEADLINE.set(time.monotonic() - 1.0)
        return ok

    tok2 = net_rescue._RECONCILE_DEADLINE.set(time.monotonic() + 30.0)
    try:
        with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect_ok),              patch.object(net_rescue, '_blocker_rip_drc_ok', side_effect=expire_after_drc):
            sum_b = net_rescue.rescue_with_blocker_rip(
                state2, [('STRANDED', 1)], time_budget_s=5.0, per_net_budget_s=5.0)
    finally:
        net_rescue._RECONCILE_DEADLINE.reset(tok2)

    assert sum_b and not sum_b['recovered'], f'Expired trial must NOT publish past deadline: {sum_b}'
    assert len(pcb2.segments) == 1 and pcb2.segments[0] is s_blk2, 'Board copper must be rolled back on pre-pub expiry'




def test_starved_pad_compact_window_fallback():
    """When a gap-centered rescue window clips the board close to another pad
    or island vertex of a compact (<=16-pad) net (< RESCUE_WINDOW_MARGIN) and
    fails, _attempt_edge_impl retries once with an expanded window covering
    all net pads and island vertices + breathing room (capped to fine-grid
    cell budget). Covers >=65 island points, small (<0.5mm) edge growth that
    widens routable grid bounds, strict_endpoints guard, and >16-pad guard."""
    import math
    import net_rescue
    import single_ended_routing as ser

    pcb = _make_board(('F.Cu', 'B.Cu'))
    pcb.board_info.board_bounds = (90.0, 40.0, 112.0, 62.0)
    _add_net(pcb, 1, 'COMPACT')
    _add_pad(pcb, 'U1', '1', 1, 94.0, 48.0, sx=0.4, sy=0.4)
    _add_pad(pcb, 'U1', '2', 1, 97.8, 53.5, sx=0.4, sy=0.4)
    _add_pad(pcb, 'R1', '1', 1, 102.0, 54.6, sx=0.4, sy=0.4)
    _add_pad(pcb, 'R2', '1', 1, 96.7, 44.5, sx=0.4, sy=0.4)
    _add_seg(pcb, 1, 97.8, 53.5, 102.0, 54.6, layer='F.Cu', width=0.15)
    cfg = GridRouteConfig(
        track_width=0.15, clearance=0.10, grid_step=0.1,
        via_size=0.45, via_drill=0.2, layers=['F.Cu', 'B.Cu'],
    )
    gap = (math.hypot(97.8 - 94.0, 53.5 - 48.0), 97.8, 53.5, 94.0, 48.0)

    # (a) Initial gap-centered window clips at x~103.2 (<4mm past R1 at 102.0) and fails;
    #     expanded retry covers >= 107.5 and succeeds cleanly.
    seen_bounds = []
    def fake_route(window, nid, c, obs, bounds=None, **kw):
        wb = window.board_info.board_bounds
        seen_bounds.append(wb)
        if wb[2] >= 107.0:
            seg = Segment(start_x=97.8, start_y=53.5, end_x=94.0, end_y=48.0,
                          width=c.track_width, layer='F.Cu', net_id=nid)
            return {'net_id': nid, 'new_segments': [seg], 'new_vias': [], 'iterations': 1}
        return {'failed': True}

    with patch.object(ser, 'route_net_with_obstacles', side_effect=fake_route):
        res, used = net_rescue._attempt_edge(pcb, 1, gap, cfg, None)
    assert res is not None and used is not None, 'Expected expanded-window retry to succeed'
    assert any(b[2] < 104.0 for b in seen_bounds), f'Initial window should be gap-centered: {seen_bounds}'
    assert seen_bounds[-1][2] >= 107.0, f'Expanded retry must cover R1 + margin: {seen_bounds[-1]}'

    # (b) >=65 island_points where ONLY an island vertex is near the clipped edge still triggers expansion
    pcb_isl = _make_board(('F.Cu', 'B.Cu'))
    pcb_isl.board_info.board_bounds = (90.0, 40.0, 112.0, 62.0)
    _add_net(pcb_isl, 1, 'ISL65')
    _add_pad(pcb_isl, 'U1', '1', 1, 95.0, 50.0, sx=0.4, sy=0.4)
    _add_pad(pcb_isl, 'U1', '2', 1, 97.0, 50.0, sx=0.4, sy=0.4)
    gap_isl = (2.0, 95.0, 50.0, 97.0, 50.0)  # cx=96.0, half=6.0 -> wx1=102.0
    isl_pts = [(95.0 + 0.03 * i, 50.0) for i in range(65)] + [(101.0, 50.0)]  # ordered: decisive vertex at index 65
    seen_isl = []
    def fake_route_isl(window, nid, c, obs, bounds=None, **kw):
        wb = window.board_info.board_bounds
        seen_isl.append(wb)
        if wb[2] >= 106.5:
            seg = Segment(start_x=95.0, start_y=50.0, end_x=97.0, end_y=50.0,
                          width=c.track_width, layer='F.Cu', net_id=nid)
            return {'net_id': nid, 'new_segments': [seg], 'new_vias': [], 'iterations': 1}
        return {'failed': True}
    with patch.object(ser, 'route_net_with_obstacles', side_effect=fake_route_isl):
        res_i, _ = net_rescue._attempt_edge(pcb_isl, 1, gap_isl, cfg, None, island_points=isl_pts)
    assert res_i is not None and seen_isl[-1][2] >= 106.5, (
        f'>=65 island_points must still expand when island vertex is starved: {seen_isl}'
    )

    # (c) Small 0.4mm expansion to board edge (widening routable grid bounds) still runs
    pcb_sm = _make_board(('F.Cu', 'B.Cu'))
    pcb_sm.board_info.board_bounds = (90.0, 44.0, 102.4, 56.0)  # wx1=102.0, bx1=102.4 (+0.4mm)
    _add_net(pcb_sm, 1, 'SMALLGROW')
    _add_pad(pcb_sm, 'U1', '1', 1, 95.0, 50.0, sx=0.4, sy=0.4)
    _add_pad(pcb_sm, 'U1', '2', 1, 97.0, 50.0, sx=0.4, sy=0.4)
    _add_pad(pcb_sm, 'R1', '1', 1, 98.3, 50.0, sx=0.4, sy=0.4)  # 3.7mm from wx1=102.0 (<4.0mm)
    seen_sm = []
    def fake_route_sm(window, nid, c, obs, bounds=None, **kw):
        wb = window.board_info.board_bounds
        seen_sm.append(wb)
        if wb[2] >= 102.39:
            seg = Segment(start_x=95.0, start_y=50.0, end_x=97.0, end_y=50.0,
                          width=c.track_width, layer='F.Cu', net_id=nid)
            return {'net_id': nid, 'new_segments': [seg], 'new_vias': [], 'iterations': 1}
        return {'failed': True}
    with patch.object(ser, 'route_net_with_obstacles', side_effect=fake_route_sm):
        res_sm, _ = net_rescue._attempt_edge(pcb_sm, 1, gap_isl, cfg, None)
    assert res_sm is not None and seen_sm[-1][2] >= 102.39, (
        f'0.4mm expansion to board edge must run when grid bounds widen: {seen_sm}'
    )

    # (c2) 0.20mm clipping variant (below old 0.25mm cutoff) also expands to x=102.20
    pcb_sm2 = _make_board(('F.Cu', 'B.Cu'))
    pcb_sm2.board_info.board_bounds = (90.0, 44.0, 102.20, 56.0)
    _add_net(pcb_sm2, 1, 'SMALLGROW2')
    _add_pad(pcb_sm2, 'U1', '1', 1, 95.0, 50.0, sx=0.4, sy=0.4)
    _add_pad(pcb_sm2, 'U1', '2', 1, 97.0, 50.0, sx=0.4, sy=0.4)
    _add_pad(pcb_sm2, 'R1', '1', 1, 98.0005, 50.0, sx=0.4, sy=0.4)  # 3.9995mm from wx1=102.0 (< 4.0mm)
    seen_sm2 = []
    def fake_route_sm2(window, nid, c, obs, bounds=None, **kw):
        wb = window.board_info.board_bounds
        seen_sm2.append(wb)
        if wb[2] >= 102.19:
            seg = Segment(start_x=95.0, start_y=50.0, end_x=97.0, end_y=50.0,
                          width=c.track_width, layer='F.Cu', net_id=nid)
            return {'net_id': nid, 'new_segments': [seg], 'new_vias': [], 'iterations': 1}
        return {'failed': True}
    with patch.object(ser, 'route_net_with_obstacles', side_effect=fake_route_sm2):
        res_sm2, _ = net_rescue._attempt_edge(pcb_sm2, 1, gap_isl, cfg, None)
    assert res_sm2 is not None and seen_sm2[-1][2] >= 102.19, (
        f'0.20mm clipping variant (margin 3.9995mm) must expand to board edge: {seen_sm2}'
    )

    # (d) strict_endpoints=True must NOT trigger expanded retry
    seen_strict = []
    def fake_route_fail(window, nid, c, obs, bounds=None, **kw):
        seen_strict.append(window.board_info.board_bounds)
        return {'failed': True}
    with patch.object(ser, 'route_net_with_obstacles', side_effect=fake_route_fail):
        res_s, _ = net_rescue._attempt_edge(pcb, 1, gap, cfg, None, strict_endpoints=True)
    assert res_s is None and all(b[2] < 104.0 for b in seen_strict), (
        f'strict_endpoints must not expand window: {seen_strict}'
    )

    # (e) >16-pad net must NOT trigger expanded retry
    pcb_big = _make_board(('F.Cu', 'B.Cu'))
    pcb_big.board_info.board_bounds = (90.0, 40.0, 112.0, 62.0)
    _add_net(pcb_big, 1, 'BIG')
    for idx in range(17):
        _add_pad(pcb_big, f'P{idx}', '1', 1, 94.0 + 0.5 * idx, 48.0 + 0.4 * idx, sx=0.3, sy=0.3)
    seen_big = []
    def fake_route_big(window, nid, c, obs, bounds=None, **kw):
        seen_big.append(window.board_info.board_bounds)
        return {'failed': True}
    with patch.object(ser, 'route_net_with_obstacles', side_effect=fake_route_big):
        res_b, _ = net_rescue._attempt_edge(pcb_big, 1, gap, cfg, None)
    assert res_b is None and all(b[2] < 104.0 for b in seen_big), (
        f'>16-pad net must not expand window: {seen_big}'
    )

if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'PASS {name}')
    print('ALL WT10 WIGGLE/RP2350 TESTS PASSED')

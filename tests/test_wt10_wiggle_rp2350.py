"""Wave 10 Track 10C behavioral regression tests.

Covers:
1. Long-gap chord cap (<=12mm) in rescue_with_blocker_rip prevents unrelated
   mid-board nets from drowning out near-pad blockers (rp2350 PIN.4 class).
2. Crowded SMD footprint outward exit-throat ray (2.0mm past pad tip) and
   same-layer wall prioritization (wiggleport U6 QFP pin-row wall class).
3. Layer-aware local_only mid-run rip slice + single/multi-net exact via-in-pad
   footprint blocker sets preserve adjacent BGA escape vias while locally
   lifting inner-layer traces passing beneath a stranded BGA ball (rp2350
   U2.B2 / U2.B6 / U2.F7 class).
4. Pre-existing blocker commit ledger keeps is_existing_route=True off
   state.results, emits ONLY newly routed Phase B copper via an extends
   carrier, trims ripped original items, and records _preexisting_rips and
   _rip_saved (prevents #284/file_only_copper duplicate stripping).
5. cleanup_pipeline & _late_post_collapse_polish:
   - beautify=False does not raise UnboundLocalError (_b_lim_s init).
   - Giant-net cap (>400 segs / >200 pads) skips late strict_check=True
     micro-passes while normal nets still execute.
   - Deferred strict collapse skips duplicate late strict_check=True stub
     repair when no via nudges moved nets.
6. _RECONCILE_DEADLINE ContextVar + hard_budget_cap_s bound nested rescue
   calls strictly within the reconciliation deadline.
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

from kicad_parser import PCBData, Pad, Segment, Via, Net, Footprint, BoardInfo
from routing_config import GridRouteConfig
from routing_state import RoutingState


def _make_board(layers=('F.Cu', 'B.Cu')):
    binfo = BoardInfo(
        layers={l: i for i, l in enumerate(layers)},
        copper_layers=list(layers),
        board_bounds=(0.0, 0.0, 50.0, 50.0),
    )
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
    must NOT outrank or flood out a near-pad blocker (0.35mm from the pad)."""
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
        # Record which blockers were ripped when Phase A is called for net 1
        if nid == 1:
            present = {s.net_id for s in p_data.segments}
            ripped = sorted({2, 3} - present)
            tried_sets.append(tuple(ripped))
        return [], [], 2  # keep failing so we inspect candidate order

    with patch.object(net_rescue, '_rescue_connect_net', side_effect=fake_connect):
        net_rescue.rescue_with_blocker_rip(
            state, [('STRANDED_LONG', 1)], time_budget_s=5.0, per_net_budget_s=5.0)

    assert tried_sets, 'Expected at least one blocker-rip trial for STRANDED_LONG'
    assert tried_sets[0] == (2,), f'Near-pad blocker (2) must be tried first before distant chord crosser (3), got {tried_sets}'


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

    # 8-pad SMD QFP footprint centered at (20, 22): north row at y=20, south row at y=24
    _add_pad(pcb, 'U6', '1', 1, 20.0, 20.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '2', 10, 20.5, 20.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '3', 11, 19.5, 20.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '4', 12, 21.0, 20.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '5', 13, 19.5, 24.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '6', 14, 20.0, 24.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '7', 15, 20.5, 24.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    _add_pad(pcb, 'U6', '8', 16, 21.0, 24.0, sx=0.3, sy=1.0, layers=('F.Cu',))
    # Remote destination for QFP_OPEN
    _add_pad(pcb, 'J1', '1', 1, 20.0, 5.0, sx=0.5, sy=0.5, drill=0.3, layers=('F.Cu', 'B.Cu'))

    # FCU_WALL crosses north outward ray at y=18.0 (pad tip is 19.5 -> 1.5mm past tip, <=2.0mm)
    _add_pad(pcb, 'R1', '1', 2, 15.0, 18.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'R1', '2', 2, 25.0, 18.0, sx=0.3, sy=0.3)
    s_wall = _add_seg(pcb, 2, 15.0, 18.0, 25.0, 18.0, layer='F.Cu', width=0.15)

    # BCU_TRACE passes on B.Cu at y=19.2 (closer to pad center, but opposite layer)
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

    # Stranded BGA ball U2.B2 at (10.0, 10.0) and main island at (15.0, 10.0)
    _add_pad(pcb, 'U2', 'B2', 1, 10.0, 10.0, sx=0.22, sy=0.22, layers=('F.Cu',))
    _add_pad(pcb, 'C1', '1', 1, 15.0, 10.0, sx=0.4, sy=0.4, layers=('F.Cu',))

    # Neighbor BGA net PIN21: pad U2.C2 at (10.0, 10.4) (0.40mm away) with via-in-pad,
    # an In1.Cu segment starting AT (10.0, 10.4) and running directly under U2.B2 (10.0, 10.0)
    # to (10.0, 9.0), plus continuation segments to far pad at (10.0, 5.0).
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


def test_preexisting_blocker_commit_uses_extends_carrier_without_duplicating_untouched_copper():
    """When rescue_with_blocker_rip commits a local rip on an authorized
    pre-existing blocker (is_existing_route=True), b_res must stay OFF
    state.results, untouched original segments must NOT be re-emitted into
    state.results, ONLY new Phase B segments appear via an extends carrier,
    and _preexisting_rips / _rip_saved record the edit."""
    import net_rescue

    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'STRANDED')
    _add_net(pcb, 2, 'PRE_BLOCKER')

    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0, sx=0.3, sy=0.3)
    _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0, sx=0.3, sy=0.3)

    # 6-pad pre-existing blocker so _collect_rip_slice takes a local slice (keeps s_keep, rips s_rip)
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
    assert all(r is not b_res for r in state.results), 'b_res itself must NOT be appended onto state.results'
    emitted_seg_ids = {id(s) for r in state.results for s in (r.get('new_segments') or [])}
    assert id(s_keep2) not in emitted_seg_ids, 'Untouched pre-existing copper must NOT be re-emitted'
    assert id(new_s2_a) in emitted_seg_ids and id(new_s2_b) in emitted_seg_ids, 'New Phase B copper must be emitted'
    assert id(s_rip) not in {id(s) for s in b_res['new_segments']}, 'Ripped segment must be pruned from b_res'
    assert 2 in (getattr(pcb, '_preexisting_rips', None) or {}), 'Blocker must be registered in _preexisting_rips'
    assert 2 in (getattr(pcb, '_rip_saved', None) or {}), 'Blocker pre-edit snapshot must be in _rip_saved'


def test_cleanup_pipeline_beautify_false_and_giant_net_strict_cap():
    """Verify (1) beautify=False does not crash on _b_lim_s, and (2) late
    strict_check=True micro-passes exclude >400-seg giant webs while running on
    normal-sized nets."""
    import cleanup_pipeline
    import beautify_stub_repair

    def _build_fixture():
        b = _make_board(('F.Cu', 'B.Cu'))
        _add_net(b, 1, 'SMALL')
        _add_net(b, 2, 'GIANT_GND')
        _add_pad(b, 'U1', '1', 1, 5.0, 20.0)
        _add_pad(b, 'U1', '2', 1, 8.0, 20.0)
        sa = _add_seg(b, 1, 5.0, 20.0, 6.5, 20.0, layer='F.Cu', width=0.15)
        sb = _add_seg(b, 1, 6.5, 20.0, 8.0, 20.0, layer='F.Cu', width=0.15)
        # Build a 406-segment non-collinear staircase chain between 205 pads so
        # dead-end / collinear merge leaves >400 segments on net 2.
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

    # (2) With beautify=True + strict_collapse=True, late strict_check=True calls must exclude net 2 (>400 segs)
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

    import beautify_jog
    with patch.object(beautify_stub_repair, 'beautify_stub_repair', side_effect=spy_bsr),          patch.object(beautify_stub_repair, 'beautify_t_junction_split', side_effect=spy_btj),          patch.object(beautify_jog, 'beautify_jog_consolidation', return_value=([], [])):
        rep_on = cleanup_pipeline.run_post_route_cleanup(
            res_on, pcb_on, {1, 2}, cfg, beautify=True, strict_collapse=True)
    assert rep_on is not None
    assert strict_scopes_seen, 'Expected late strict_check=True micro-pass to run on normal net 1'
    for kind, sc, n2_segs in strict_scopes_seen:
        assert n2_segs > 400, f'Fixture must keep >400 segs on net 2, got {n2_segs}'
        assert 2 not in sc, f'Giant >400-seg net 2 must be excluded from late strict {kind}: {sc}'
        assert 1 in sc, f'Normal net 1 should remain eligible in late strict {kind}: {sc}'

def test_reconcile_deadline_and_hard_budget_cap():
    """Verify _RECONCILE_DEADLINE ContextVar exists/resets cleanly and
    rescue_with_blocker_rip strictly respects hard_budget_cap_s."""
    import route
    import net_rescue

    assert route._RECONCILE_DEADLINE.get() is None
    tok = route._RECONCILE_DEADLINE.set(time.time() + 12.0)
    try:
        assert route._RECONCILE_DEADLINE.get() is not None
    finally:
        route._RECONCILE_DEADLINE.reset(tok)
    assert route._RECONCILE_DEADLINE.get() is None

    # hard_budget_cap_s=0.0 stops immediately without running trials
    pcb = _make_board(('F.Cu', 'B.Cu'))
    _add_net(pcb, 1, 'OPEN')
    _add_net(pcb, 2, 'BLK')
    _add_pad(pcb, 'U1', '1', 1, 10.0, 10.0)
    _add_pad(pcb, 'U1', '2', 1, 12.0, 10.0)
    _add_pad(pcb, 'U2', '1', 2, 11.0, 8.0)
    _add_pad(pcb, 'U2', '2', 2, 11.0, 12.0)
    s2 = _add_seg(pcb, 2, 11.0, 8.0, 11.0, 12.0)
    cfg = GridRouteConfig(track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.2,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'])
    r2 = {'net_id': 2, 'new_segments': [s2], 'new_vias': []}
    state = RoutingState(pcb_data=pcb, config=cfg, results=[r2], routed_results={2: r2})
    calls = []
    with patch.object(net_rescue, '_rescue_connect_net', side_effect=lambda *a, **kw: (calls.append(1) or ([], [], 2))):
        res = net_rescue.rescue_with_blocker_rip(
            state, [('OPEN', 1)], time_budget_s=25.0, per_net_budget_s=10.0,
            hard_budget_cap_s=0.0)
    assert res is not None and not calls, f'hard_budget_cap_s=0.0 must prevent trials, got calls={calls}'


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'PASS {name}')
    print('ALL WT10 WIGGLE/RP2350 TESTS PASSED')

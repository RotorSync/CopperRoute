#!/usr/bin/env python3
"""Unit tests for R3-5: joint k=2 blocker-rip, pre-existing blocker promotion,
multipoint partial progress, and strict time-budget gating."""
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'py_router'), os.path.join(ROOT, 'py_tools')):
    if p not in sys.path:
        sys.path.insert(0, p)

from kicad_parser import Pad, Segment, Via, Net, PCBData, Footprint
from routing_config import GridRouteConfig
import net_rescue
from net_rescue import rescue_with_blocker_rip

RUN_ALL_FAST_OK = True


def _pad(ref, num, x, y, net_id, layer='F.Cu'):
    return Pad(
        component_ref=ref, pad_number=num, global_x=x, global_y=y,
        local_x=0.0, local_y=0.0, size_x=0.5, size_y=0.5, shape='rect',
        layers=[layer], net_id=net_id, net_name=f'/N{net_id}',
        rotation=0.0, drill=0.0, pad_type='smd',
    )


def test_joint_k2_blocker_rip_and_preexisting_promotion():
    # Net 1 (stranded) has pads at (0,0) and (8,0).
    # Two blockers sit right at (0,0):
    #   Net 2 (this-run): (0,-2)->(0,2) on In1.Cu
    #   Net 3 (pre-existing registered!): (0.2,-2)->(0.2,2) on B.Cu
    # Stranded net 1 ONLY succeeds when BOTH net 2 AND net 3 are ripped together!
    p1a, p1b = _pad('U1', '1', 0.0, 0.0, 1), _pad('U2', '1', 8.0, 0.0, 1)
    p2a, p2b = _pad('R1', '1', 0.0, -2.0, 2), _pad('R2', '1', 0.0, 2.0, 2)
    p3a, p3b = _pad('R3', '1', 1.2, -2.0, 3), _pad('R4', '1', 1.2, 2.0, 3)
    fps = {
        'U1': Footprint('U1', 'FP', 0.0, 0.0, 0.0, 'F.Cu', [p1a]),
        'U2': Footprint('U2', 'FP', 8.0, 0.0, 0.0, 'F.Cu', [p1b]),
        'R1': Footprint('R1', 'FP', 0.0, -2.0, 0.0, 'F.Cu', [p2a]),
        'R2': Footprint('R2', 'FP', 0.0, 2.0, 0.0, 'F.Cu', [p2b]),
        'R3': Footprint('R3', 'FP', 1.2, -2.0, 0.0, 'F.Cu', [p3a]),
        'R4': Footprint('R4', 'FP', 1.2, 2.0, 0.0, 'F.Cu', [p3b]),
    }
    s2 = Segment(0.0, -2.0, 0.0, 2.0, 0.2, 'In1.Cu', 2)
    v2a, v2b = Via(0.0, -2.0, 0.45, 0.25, ['F.Cu', 'B.Cu'], 2), Via(0.0, 2.0, 0.45, 0.25, ['F.Cu', 'B.Cu'], 2)
    s3 = Segment(1.2, -2.0, 0.2, 0.0, 0.2, 'B.Cu', 3)
    s3b = Segment(0.2, 0.0, 1.2, 2.0, 0.2, 'B.Cu', 3)
    v3a, v3b = Via(1.2, -2.0, 0.45, 0.25, ['F.Cu', 'B.Cu'], 3), Via(1.2, 2.0, 0.45, 0.25, ['F.Cu', 'B.Cu'], 3)
    bi = SimpleNamespace(
        copper_layers=['F.Cu', 'In1.Cu', 'B.Cu'],
        board_bounds=(-5.0, -5.0, 12.0, 5.0),
        board_outline=[], keepouts=[],
    )
    pcb = PCBData(
        board_info=bi,
        nets={1: Net(1, '/N1'), 2: Net(2, '/N2'), 3: Net(3, '/N3_PRE')},
        footprints=fps,
        vias=[v2a, v2b, v3a, v3b],
        segments=[s2, s3, s3b],
        pads_by_net={1: [p1a, p1b], 2: [p2a, p2b], 3: [p3a, p3b]},
        zones=[],
    )
    cfg = GridRouteConfig(
        track_width=0.20, clearance=0.20, grid_step=0.1,
        via_size=0.45, via_drill=0.25, layers=['F.Cu', 'In1.Cu', 'B.Cu'],
    )
    res2 = {'net_name': '/N2', 'net_id': 2, 'new_segments': [s2], 'new_vias': [v2a, v2b]}
    res3 = {'net_name': '/N3_PRE', 'net_id': 3, 'new_segments': [s3, s3b], 'new_vias': [v3a, v3b],
            'is_existing_route': True}
    state = SimpleNamespace(
        pcb_data=pcb,
        config=cfg,
        results=[res2],  # Note: res3 starts NOT in results (pre-existing custody)
        routed_results={2: res2, 3: res3},
        remaining_net_ids=[1],
        routed_net_ids=[2, 3],
        preexisting_registered={3},
        working_obstacles=None,
        net_obstacles_cache=None,
    )

    def fake_attempt(pcb_data, net_id, gap, config, net_clearances, **kw):
        has_2 = any(s.net_id == 2 for s in pcb_data.segments)
        has_3 = any(s.net_id == 3 for s in pcb_data.segments)
        if net_id == 1:
            # Succeeds ONLY when BOTH blockers 2 and 3 are ripped jointly (k=2)!
            if has_2 or has_3:
                return None, None
            s = Segment(0.0, 0.0, 8.0, 0.0, 0.2, 'F.Cu', 1)
            return {'net_id': 1, 'new_segments': [s], 'new_vias': [], 'iterations': 5}, cfg
        elif net_id == 2:
            segs = [Segment(0.0, -2.0, -2.0, -2.0, 0.2, 'In1.Cu', 2),
                    Segment(-2.0, -2.0, -2.0, 2.0, 0.2, 'In1.Cu', 2),
                    Segment(-2.0, 2.0, 0.0, 2.0, 0.2, 'In1.Cu', 2)]
            vias = [Via(0.0, -2.0, 0.45, 0.25, ['F.Cu', 'B.Cu'], 2),
                    Via(0.0, 2.0, 0.45, 0.25, ['F.Cu', 'B.Cu'], 2)]
            return {'net_id': 2, 'new_segments': segs, 'new_vias': vias, 'iterations': 6}, cfg
        elif net_id == 3:
            segs = [Segment(1.2, -2.0, 2.5, -2.0, 0.2, 'B.Cu', 3),
                    Segment(2.5, -2.0, 2.5, 2.0, 0.2, 'B.Cu', 3),
                    Segment(2.5, 2.0, 1.2, 2.0, 0.2, 'B.Cu', 3)]
            vias = [Via(1.2, -2.0, 0.45, 0.25, ['F.Cu', 'B.Cu'], 3),
                    Via(1.2, 2.0, 0.45, 0.25, ['F.Cu', 'B.Cu'], 3)]
            repl_net3['segs'] = list(segs)
            repl_net3['vias'] = list(vias)
            return {'net_id': 3, 'new_segments': segs, 'new_vias': vias, 'iterations': 6}, cfg
        return None, None

    repl_net3 = {}
    with patch.object(net_rescue, '_attempt_edge', side_effect=fake_attempt):
        out = rescue_with_blocker_rip(state, [('/N1', 1), ('/N2', 2), ('/N3_PRE', 3)])

    assert out is not None and out['recovered'] == ['/N1'], f"expected k=2 recovery, got {out}"
    # Verify pre-existing net 3 stays OFF state.results (is_existing_route=True, locally_modified=True,
    # original_copper_intact=False) and emits ONLY newly routed copper via an extends carrier while
    # registering in _preexisting_rips / _rip_saved (Wave 10 Track 10C custody contract, prevents #284 dupes).
    assert res3.get('is_existing_route') is True, "pre-existing blocker stays is_existing_route=True"
    assert res3.get('locally_modified') is True, "pre-existing blocker must be marked locally_modified=True"
    assert res3.get('original_copper_intact') is False, "pre-existing blocker must mark original_copper_intact=False"
    assert all(r is not res3 for r in state.results), "pre-existing blocker must stay OFF state.results"
    n3_emitters = [
        r for r in state.results
        if any(s.net_id == 3 for s in (r.get('new_segments') or []))
        or any(v.net_id == 3 for v in (r.get('new_vias') or []))
    ]
    assert n3_emitters and all(r.get('extends') is res3 for r in n3_emitters), (
        "every writable result emitting net-3 copper must be an extends carrier of res3"
    )
    emitted_n3_segs = [s for r in state.results for s in (r.get('new_segments') or []) if s.net_id == 3]
    emitted_n3_vias = [v for r in state.results for v in (r.get('new_vias') or []) if v.net_id == 3]
    assert len(emitted_n3_segs) == len(repl_net3['segs']) == 3 and {id(s) for s in emitted_n3_segs} == {id(s) for s in repl_net3['segs']}, (
        "state.results must emit each of the 3 replacement net-3 segments exactly once"
    )
    assert len(emitted_n3_vias) == len(repl_net3['vias']) == 2 and {id(v) for v in emitted_n3_vias} == {id(v) for v in repl_net3['vias']}, (
        "state.results must emit each of the 2 replacement net-3 vias exactly once"
    )
    assert 3 in getattr(pcb, '_preexisting_rips', {}), "pre-existing blocker must register in _preexisting_rips"
    saved_entry = getattr(pcb, '_rip_saved', {}).get(3)
    assert saved_entry is not None, "pre-existing blocker must preserve original payload in _rip_saved"
    saved_orig, saved_ids, saved_was_in = saved_entry
    assert saved_orig is not res3, "_rip_saved must store a snapshot distinct from mutated res3"
    assert saved_orig.get('is_existing_route') is True and not saved_orig.get('locally_modified') and 'original_copper_intact' not in saved_orig
    assert [id(s) for s in saved_orig.get('new_segments', [])] == [id(s3), id(s3b)]
    assert [id(v) for v in saved_orig.get('new_vias', [])] == [id(v3a), id(v3b)]
    assert saved_ids == [3] and saved_was_in is False
    assert net_rescue._net_component_info(pcb, 1)[0] == 1
    assert net_rescue._net_component_info(pcb, 2)[0] == 1
    assert net_rescue._net_component_info(pcb, 3)[0] == 1
    print("  PASS: joint k=2 blocker-rip recovered stranded net & promoted pre-existing blocker cleanly")


def main():
    test_joint_k2_blocker_rip_and_preexisting_promotion()
    print("ALL PASS")
    return 0


if __name__ == '__main__':
    sys.exit(main())

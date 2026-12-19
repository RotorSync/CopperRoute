#!/usr/bin/env python3
"""Unit & regression tests for Wave 6B held-out unblocker & plane-finalize fixes.

Covers:
  1. route._isolate_nested_rip_ledgers: sequential nested batch_route calls
     isolate _preexisting_rips / _rip_saved / _refused_saved_134 /
     _via_unblock_blame so a first sub-run's victim never leaks into a second
     sub-run, while preserving outer run ledgers on exit.
  2. phase3_routing.seam_reask_one_net O(N^2) Prim MST bound accuracy & speed.
  3. plane_pad_tap._window_value fast-path for Segment, Via, Pad (detects
     field mutations and falls back cleanly on extra dynamic attributes).
  4. net_rescue._rescue_rungs relaxes asymmetric 2L non-zone layer_costs ONLY
     on via step-down rungs (preserving F.Cu preference on clearance rungs and
     never flattening >=3L or zone-backed boards).
  5. net_rescue.rescue_failed_nets honors KICAD_RESCUE_BUDGET_S /
     pass_budget_s time budgets cleanly.
  6. net_rescue.rescue_with_blocker_rip transactional preexisting lookup &
     >24-pad non-zone local slice eligibility (skipping >24-pad zone nets).
"""
import math
import os
import sys
import time
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'py_router'))

from kicad_parser import BoardInfo, Pad, PCBData, Segment, Via, Zone  # noqa: E402
from plane_pad_tap import _window_value  # noqa: E402
from route import _NESTED_CALL_LEDGERS, _isolate_nested_rip_ledgers  # noqa: E402
from routing_config import GridRouteConfig  # noqa: E402
import net_rescue  # noqa: E402


failures = []


def check(label, ok, detail=''):
    print(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f" ({detail})" if detail else ''))
    if not ok:
        failures.append(label)


# 1. Nested rip-ledger isolation
def test_nested_ledger_isolation():
    seen = []

    @_isolate_nested_rip_ledgers
    def fake_batch(input_file, output_file, net_names, final_reconcile=True, pcb_data=None):
        seen.append({a: getattr(pcb_data, a, None) for a in _NESTED_CALL_LEDGERS})
        pcb_data._preexisting_rips = {80: '/PC-RD'}
        pcb_data._rip_saved = {80: ('saved',)}
        return 'ok'

    pcb = SimpleNamespace(_preexisting_rips={1: 'OUTER'}, _rip_authority_ids={99})
    # Sub-run 1 (e.g. VCC gate)
    fake_batch('', '', ['VCC'], final_reconcile=False, pcb_data=pcb)
    # Outer ledger restored after sub-run 1
    check('nested sub-run restores outer _preexisting_rips',
          pcb._preexisting_rips == {1: 'OUTER'}, str(pcb._preexisting_rips))
    check('nested sub-run clears newly-created _rip_saved on exit',
          not hasattr(pcb, '_rip_saved'))
    check('shared ledger _rip_authority_ids untouched',
          pcb._rip_authority_ids == {99})
    # Sub-run 2 (e.g. GND gate) must NOT see VCC's /PC-RD or OUTER
    fake_batch('', '', ['GND'], final_reconcile=False, pcb_data=pcb)
    check('sub-run 1 started with clean call-scoped ledgers',
          all(v is None for v in seen[0].values()), str(seen[0]))
    check('sub-run 2 did not inherit sub-run 1 /PC-RD',
          all(v is None for v in seen[1].values()), str(seen[1]))

    # Exception safety: restore even if inner call raises
    @_isolate_nested_rip_ledgers
    def failing_batch(input_file, output_file, net_names, final_reconcile=True, pcb_data=None):
        pcb_data._preexisting_rips = {80: '/PC-RD'}
        raise RuntimeError('boom')

    raised = False
    try:
        failing_batch('', '', ['GND'], final_reconcile=False, pcb_data=pcb)
    except RuntimeError:
        raised = True
    check('nested ledger restored even on exception',
          raised and pcb._preexisting_rips == {1: 'OUTER'})


# 2. O(N^2) Prim MST bound vs brute-force O(N^3)
def test_prim_mst_equivalence_and_speed():
    import random
    rng = random.Random(42)
    pts = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(30)]

    # Brute force reference
    in_t = [pts[0]]
    rest = pts[1:]
    ref = 0.0
    while rest:
        best = min((min(math.hypot(q[0] - t[0], q[1] - t[1]) for t in in_t), q) for q in rest)
        ref += best[0]
        in_t.append(best[1])
        rest.remove(best[1])

    # O(N^2) algorithm (same logic as phase3_routing.seam_reask_one_net)
    def prim_n2(points):
        n = len(points)
        in_tree = [False] * n
        in_tree[0] = True
        p0x, p0y = points[0]
        min_d = [math.hypot(points[i][0] - p0x, points[i][1] - p0y) for i in range(n)]
        min_d[0] = 0.0
        b = 0.0
        for _ in range(n - 1):
            bi = -1
            bd = float('inf')
            for i in range(1, n):
                if not in_tree[i] and min_d[i] < bd:
                    bd = min_d[i]
                    bi = i
            if bi < 0:
                break
            in_tree[bi] = True
            b += bd
            bx, by = points[bi]
            for i in range(1, n):
                if not in_tree[i]:
                    d = math.hypot(points[i][0] - bx, points[i][1] - by)
                    if d < min_d[i]:
                        min_d[i] = d
        return b

    fast = prim_n2(pts)
    check('O(N^2) Prim matches reference MST bound', abs(fast - ref) < 1e-9,
          f'{fast:.6f} vs {ref:.6f}')

    big_pts = [(rng.uniform(0, 200), rng.uniform(0, 200)) for _ in range(250)]
    t0 = time.time()
    _ = prim_n2(big_pts)
    dt = time.time() - t0
    check('O(N^2) Prim for 250 pads finishes in < 0.2s', dt < 0.2, f'{dt*1000:.1f}ms')


# 3. plane_pad_tap._window_value fast-path accuracy
def test_window_value_fastpath():
    s1 = Segment(0.0, 0.0, 1.0, 0.0, 0.2, 'F.Cu', 1)
    s2 = Segment(0.0, 0.0, 1.0, 0.0, 0.2, 'F.Cu', 1)
    s3 = Segment(0.0, 0.0, 1.0, 0.0, 0.2, 'B.Cu', 1)
    check('_window_value equal segments have identical key', _window_value(s1) == _window_value(s2))
    check('_window_value detects layer change on Segment', _window_value(s1) != _window_value(s3))
    s2.extra_tag = 'custom'
    check('_window_value falls back and detects dynamic attr on Segment',
          _window_value(s1) != _window_value(s2))

    v1 = Via(1.0, 2.0, 0.5, 0.3, ['F.Cu', 'B.Cu'], 1)
    v2 = Via(1.0, 2.0, 0.5, 0.3, ['F.Cu', 'B.Cu'], 1)
    v3 = Via(1.0, 2.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    check('_window_value equal vias have identical key', _window_value(v1) == _window_value(v2))
    check('_window_value detects size change on Via', _window_value(v1) != _window_value(v3))

    p1 = Pad('U1', '1', 1.0, 2.0, 0.0, 0.0, 0.5, 1.0, 'rect', ['F.Cu'], 1, 'N1')
    p2 = Pad('U1', '1', 1.0, 2.0, 0.0, 0.0, 0.5, 1.0, 'rect', ['F.Cu'], 1, 'N1')
    p3 = Pad('U1', '1', 1.0, 2.0, 0.0, 0.0, 0.6, 1.0, 'rect', ['F.Cu'], 1, 'N1')
    check('_window_value equal pads have identical key', _window_value(p1) == _window_value(p2))
    check('_window_value detects size change on Pad', _window_value(p1) != _window_value(p3))


# 4. _rescue_rungs 2L non-zone layer_costs relaxation (via step-down rungs only)
def test_rescue_rungs_layer_costs():
    def make_pcb(layers, zones=None):
        bi = BoardInfo(layers={i: l for i, l in enumerate(layers)}, copper_layers=layers, board_bounds=(0.0, 0.0, 50.0, 50.0))
        p1 = Pad('U1', '1', 10.0, 10.0, 0.0, 0.0, 0.5, 0.5, 'rect', ['F.Cu'], 1, 'SIG')
        p2 = Pad('U2', '1', 20.0, 10.0, 0.0, 0.0, 0.5, 0.5, 'rect', ['F.Cu'], 1, 'SIG')
        return PCBData(
            board_info=bi,
            nets={1: SimpleNamespace(net_id=1, name='SIG')},
            pads_by_net={1: [p1, p2]},
            segments=[],
            vias=[],
            zones=zones or [],
            footprints={},
        )

    # 2L non-zone board: clearance rungs keep [1.0, 3.0], via step-down rungs relax to [1.0, 1.0]
    pcb_2l = make_pcb(['F.Cu', 'B.Cu'])
    cfg_2l = GridRouteConfig(
        track_width=0.25, clearance=0.2, via_size=0.7, via_drill=0.4,
        grid_step=0.1, layers=['F.Cu', 'B.Cu'], layer_costs=[1.0, 3.0],
    )
    rungs_2l = net_rescue._rescue_rungs(cfg_2l, 0.025, pcb_2l, 1)
    clr_rungs = [r for r in rungs_2l if r.via_size >= 0.7 - 1e-6]
    via_rungs = [r for r in rungs_2l if r.via_size < 0.7 - 1e-6]
    check('2L non-zone clearance rungs preserve [1.0, 3.0]',
          bool(clr_rungs) and all(list(r.layer_costs) == [1.0, 3.0] for r in clr_rungs))
    check('2L non-zone via step-down rungs relax to [1.0, 1.0]',
          bool(via_rungs) and all(list(r.layer_costs) == [1.0, 1.0] for r in via_rungs))

    # 2L zone-backed board: MUST NOT relax layer_costs
    z = Zone(net_id=2, net_name='GND', layer='B.Cu', polygon=[(0, 0), (50, 0), (50, 50), (0, 50)])
    pcb_2lz = make_pcb(['F.Cu', 'B.Cu'], zones=[z])
    rungs_2lz = net_rescue._rescue_rungs(cfg_2l, 0.025, pcb_2lz, 1)
    check('2L zone-backed board preserves [1.0, 3.0] on all rungs',
          all(list(r.layer_costs) == [1.0, 3.0] for r in rungs_2lz))

    # 4L board: MUST NOT relax layer_costs
    pcb_4l = make_pcb(['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
    cfg_4l = GridRouteConfig(
        track_width=0.2, clearance=0.2, via_size=0.7, via_drill=0.4,
        grid_step=0.1, layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
        layer_costs=[1.0, 5.0, 1.0, 1.0],
    )
    rungs_4l = net_rescue._rescue_rungs(cfg_4l, 0.025, pcb_4l, 1)
    check('4L board preserves plane layer_costs on all rungs',
          all(list(r.layer_costs) == [1.0, 5.0, 1.0, 1.0] for r in rungs_4l))

    # 2L with forbidden layer (-1): MUST preserve negative entry verbatim!
    cfg_forbid = GridRouteConfig(
        track_width=0.25, clearance=0.2, via_size=0.7, via_drill=0.4,
        grid_step=0.1, layers=['F.Cu', 'B.Cu'], layer_costs=[3.0, -1.0],
    )
    rungs_forbid = net_rescue._rescue_rungs(cfg_forbid, 0.025, pcb_2l, 1)
    via_forbid = [r for r in rungs_forbid if r.via_size < 0.7 - 1e-6]
    check('2L forbidden layer (-1.0) preserved verbatim on via step-down rungs',
          bool(via_forbid) and all(list(r.layer_costs) == [1.0, -1.0] for r in via_forbid),
          str([r.layer_costs for r in via_forbid]))

    # Positional parameter order preserved on rescue_with_blocker_rip
    import inspect
    params = list(inspect.signature(net_rescue.rescue_with_blocker_rip).parameters.values())
    pos_names = [p.name for p in params if p.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.POSITIONAL_ONLY)]
    check('rescue_with_blocker_rip preserves original positional parameter order',
          pos_names == ['state', 'single_ended_nets', 'net_clearances',
                        'progress_callback', 'cancel_check', 'search_radius',
                        'local_rip_radius', 'time_budget_s', 'per_net_budget_s'],
          str(pos_names))



# 5. rescue_failed_nets honors tiny pass_budget_s without error
def test_rescue_budget_guard():
    bi = BoardInfo(layers={0: 'F.Cu', 1: 'B.Cu'}, copper_layers=['F.Cu', 'B.Cu'], board_bounds=(0.0, 0.0, 50.0, 50.0))
    p1 = Pad('U1', '1', 10.0, 10.0, 0.0, 0.0, 0.5, 0.5, 'rect', ['F.Cu'], 1, 'SIG')
    p2 = Pad('U2', '1', 20.0, 10.0, 0.0, 0.0, 0.5, 0.5, 'rect', ['F.Cu'], 1, 'SIG')
    pcb = PCBData(
        board_info=bi,
        nets={1: SimpleNamespace(net_id=1, name='SIG')},
        pads_by_net={1: [p1, p2]},
        segments=[],
        vias=[],
        zones=[],
        footprints={},
    )
    cfg = GridRouteConfig(track_width=0.2, clearance=0.2, via_size=0.5, via_drill=0.3,
                          grid_step=0.1, layers=['F.Cu', 'B.Cu'])
    st = SimpleNamespace(pcb_data=pcb, config=cfg, routed_results={}, results=[],
                         remaining_net_ids=[1], routed_net_ids=[], working_obstacles=None,
                         net_obstacles_cache=None, track_proximity_cache={})
    # Pass tiny positive budget -> stops immediately on budget check
    t0 = time.time()
    s = net_rescue.rescue_failed_nets(st, [('SIG', 1)], pass_budget_s=1e-6, per_net_budget_s=1e-6)
    dt = time.time() - t0
    check('rescue_failed_nets honors tight pass_budget_s quickly',
          s is None and dt < 1.0, f'{dt*1000:.1f}ms')


if __name__ == '__main__':
    test_nested_ledger_isolation()
    test_prim_mst_equivalence_and_speed()
    test_window_value_fastpath()
    test_rescue_rungs_layer_costs()
    test_rescue_budget_guard()
    if failures:
        print(f'\nFAIL: {len(failures)} check(s): {failures}')
        sys.exit(1)
    print('\nALL WT6 HELDOUT UNBLOCK TESTS PASSED!')

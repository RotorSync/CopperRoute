"""Wave 71 witness tests: routing-map cache normalization guards (Codex H1/M1/L1)
and positive cache-sharing across via rungs when no keepouts/sense branches exist."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py_router'))

from dataclasses import replace
from kicad_parser import PCBData, BoardInfo, Net, Pad, Via
from routing_config import GridRouteConfig
from plane_pad_tap import _tap_window_key, _memo_window_build
from plane_obstacle_builder import build_routing_obstacle_map
from sense_branch import SenseBranch


def _make_board():
    bi = BoardInfo(
        layers={0: 'F.Cu', 31: 'B.Cu'},
        board_bounds=(0.0, 0.0, 30.0, 30.0),
        copper_layers=['F.Cu', 'B.Cu'],
    )
    nets = {0: Net(0, ''), 1: Net(1, 'SIG1'), 2: Net(2, 'SIG2')}
    pads_by_net = {
        1: [Pad(component_ref='U1', pad_number='1', global_x=5.0, global_y=15.0,
                local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8,
                shape='rect', layers=['F.Cu'], net_id=1, net_name='SIG1')],
        2: [Pad(component_ref='U2', pad_number='1', global_x=20.0, global_y=15.0,
                local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8,
                shape='rect', layers=['F.Cu'], net_id=2, net_name='SIG2')],
    }
    return PCBData(
        board_info=bi, nets=nets, pads_by_net=pads_by_net,
        segments=[], vias=[], zones=[], footprints={},
    )


def test_clean_routing_map_shares_cache_across_via_sizes():
    pcb = _make_board()
    wkey = _tap_window_key(pcb, pcb)
    cfg1 = GridRouteConfig(grid_step=0.1, clearance=0.15, track_width=0.15,
                           via_size=0.6, via_drill=0.3, layers=['F.Cu', 'B.Cu'])
    cfg2 = replace(cfg1, via_size=0.25, via_drill=0.15)
    m1 = _memo_window_build(pcb, build_routing_obstacle_map, wkey, pcb, cfg1, 1, 'F.Cu',
                            skip_pad_blocking=False, verbose=False)
    cache = pcb.__dict__['_tap_map_cache']
    assert len(cache) == 1
    m2 = _memo_window_build(pcb, build_routing_obstacle_map, wkey, pcb, cfg2, 1, 'F.Cu',
                            skip_pad_blocking=False, verbose=False)
    assert len(cache) == 1, "Clean routing map should hit cache across via_size changes"
    assert m1.is_blocked(200, 150, 0) == m2.is_blocked(200, 150, 0)


def test_codex_h1_net_keepin_does_not_share_across_via_sizes():
    pcb = _make_board()
    pcb._net_keepouts = [{
        'net_id': 1,
        'nets': frozenset({'SIG1'}),
        'polygon': [(10.0, 5.0), (25.0, 5.0), (25.0, 25.0), (10.0, 25.0)],
        'layers': {'F.Cu'},
        'tracks_allowed': False,
        'vias_allowed': False,
        'keep_in': True,
    }]
    wkey = _tap_window_key(pcb, pcb)
    cfg1 = GridRouteConfig(grid_step=0.05, clearance=0.15, track_width=0.15,
                           via_size=0.6, via_drill=0.3, layers=['F.Cu', 'B.Cu'])
    cfg2 = replace(cfg1, via_size=0.3, via_drill=0.15)
    m1 = _memo_window_build(pcb, build_routing_obstacle_map, wkey, pcb, cfg1, 1, 'F.Cu',
                            skip_pad_blocking=False, verbose=False)
    m2 = _memo_window_build(pcb, build_routing_obstacle_map, wkey, pcb, cfg2, 1, 'F.Cu',
                            skip_pad_blocking=False, verbose=False)
    assert len(pcb.__dict__['_tap_map_cache']) == 2, "H1: _net_keepouts must NOT normalize via_size"
    fresh2 = build_routing_obstacle_map(pcb, cfg2, 1, 'F.Cu', skip_pad_blocking=False, verbose=False)
    assert m2.is_blocked(180, 300, 0) == fresh2.is_blocked(180, 300, 0)
    assert m1.is_blocked(180, 300, 0) != m2.is_blocked(180, 300, 0), "H1 witness cell must differ"


def test_codex_m1_sense_branch_does_not_share_across_via_sizes():
    pcb = _make_board()
    sb = SenseBranch('sense:U1.1', 'u1', [])
    sb.net_id = 1
    sb.reason = None
    sb.vias = [Via(x=10.0, y=15.0, size=0.0, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)]
    sb.segments = []
    sb.join = pcb.pads_by_net[1][0]
    pcb.sense_branches = [sb]
    wkey = _tap_window_key(pcb, pcb)
    cfg1 = GridRouteConfig(grid_step=0.1, clearance=0.15, track_width=0.15,
                           via_size=0.3, via_drill=0.15, layers=['F.Cu', 'B.Cu'])
    cfg2 = replace(cfg1, via_size=0.6, via_drill=0.3)
    m1 = _memo_window_build(pcb, build_routing_obstacle_map, wkey, pcb, cfg1, 1, 'F.Cu',
                            skip_pad_blocking=False, verbose=False)
    m2 = _memo_window_build(pcb, build_routing_obstacle_map, wkey, pcb, cfg2, 1, 'F.Cu',
                            skip_pad_blocking=False, verbose=False)
    assert len(pcb.__dict__['_tap_map_cache']) == 2, "M1: sense_branches must NOT normalize via_size"
    fresh2 = build_routing_obstacle_map(pcb, cfg2, 1, 'F.Cu', skip_pad_blocking=False, verbose=False)
    # 0.5mm from via center (gx=105, gy=150): blocked for 0.60mm via, open for 0.30mm via
    assert m2.is_blocked(105, 150, 0) == fresh2.is_blocked(105, 150, 0)
    assert m1.is_blocked(105, 150, 0) != m2.is_blocked(105, 150, 0), "M1 witness cell must differ"


def test_codex_l1_dynamic_config_attr_does_not_share_cache():
    pcb = _make_board()
    wkey = _tap_window_key(pcb, pcb)
    cfg1 = GridRouteConfig(grid_step=0.1, clearance=0.15, track_width=0.15,
                           via_size=0.6, via_drill=0.3, layers=['F.Cu', 'B.Cu'])
    cfg2 = GridRouteConfig(grid_step=0.1, clearance=0.15, track_width=0.15,
                           via_size=0.3, via_drill=0.15, layers=['F.Cu', 'B.Cu'])
    cfg1.get_track_width = lambda _lyr: 0.15
    cfg2.get_track_width = lambda _lyr: 0.80
    _memo_window_build(pcb, build_routing_obstacle_map, wkey, pcb, cfg1, 1, 'F.Cu',
                       skip_pad_blocking=False, verbose=False)
    _memo_window_build(pcb, build_routing_obstacle_map, wkey, pcb, cfg2, 1, 'F.Cu',
                       skip_pad_blocking=False, verbose=False)
    assert len(pcb.__dict__['_tap_map_cache']) == 2, "L1: dynamic config attr must NOT normalize config"


if __name__ == '__main__':
    test_clean_routing_map_shares_cache_across_via_sizes()
    test_codex_h1_net_keepin_does_not_share_across_via_sizes()
    test_codex_m1_sense_branch_does_not_share_across_via_sizes()
    test_codex_l1_dynamic_config_attr_does_not_share_cache()
    print("ALL wave71 witness tests PASSED")

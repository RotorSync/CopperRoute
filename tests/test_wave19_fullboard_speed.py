"""Wave 19 regression tests: full-board speedups (SI ref-plane cache, pairwise moat
incremental/baked masks + Rust span extraction, net_keepouts direct span dedup &
bbox prefilter, plane_fragility dirty-net publish, connectivity stub memo, moat grid
tail-append)."""
import os
import sys
import numpy as np
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'py_router'))
sys.path.insert(0, os.path.join(ROOT, 'rust_router'))


def test_rust_span_and_halo_kernels():
    from grid_router import (
        mask2d_to_vertical_spans_rs,
        cells_to_vertical_spans_rs,
        concat_cells_to_vertical_spans_rs,
        paint_domain_halo_rs,
        paint_domain_halo_or_rs,
    )
    from pairwise_clearances import _shell_of_mask

    # 1) mask2d_to_vertical_spans_rs bit-exact vs _shell_of_mask for <=40k and >40k
    for ny, nx in [(20, 25), (260, 260)]:
        for border in (False, True):
            m = np.zeros((ny, nx), dtype=bool)
            if border:
                m[0:min(ny - 2, 220), 0:min(nx - 2, 220)] = True
            else:
                m[2:min(ny - 2, 230), 3:min(nx - 2, 230)] = True
            for wall in (0, 5):
                sh_py = _shell_of_mask(m, wall_cells=wall) if wall > 0 else m
                sp = mask2d_to_vertical_spans_rs(m, 50, 70, 2 if wall else -1, wall)
                rec = np.zeros((ny, nx), dtype=bool)
                for row in sp:
                    gx, y0, y1 = int(row[0]), int(row[1]), int(row[2])
                    if wall:
                        assert int(row[3]) == 2
                    rec[y0 - 70:y1 - 70 + 1, gx - 50] = True
                assert np.array_equal(sh_py, rec), f'mask2d mismatch {(ny, nx, border, wall)}'

    # 2) concat_cells_to_vertical_spans_rs matches cells_to_vertical_spans_rs
    a1 = np.array([[5, 10, 0], [5, 11, 0], [5, 12, 0], [6, 10, 1]], dtype=np.int32)
    a2 = np.array([[5, 11, 0], [5, 13, 0], [6, 11, 1]], dtype=np.int32)
    sp_cat = concat_cells_to_vertical_spans_rs([a1, a2], 3)
    sp_one = cells_to_vertical_spans_rs(np.vstack([a1, a2]))
    assert np.array_equal(sp_cat, sp_one)
    assert sp_cat.tolist() == [[5, 10, 13, 0], [6, 10, 11, 1]]

    b1 = np.array([[3, 4], [3, 5]], dtype=np.int32)
    b2 = np.array([[3, 5], [3, 6], [9, 1]], dtype=np.int32)
    sp_v = concat_cells_to_vertical_spans_rs([b1, b2], 2)
    assert sp_v.tolist() == [[3, 4, 6], [9, 1, 1]]

    # 3) paint_domain_halo_or_rs matches painting together
    m1 = paint_domain_halo_rs(60, 60, 0, 0, 0.0, 0.0, 6.0, 6.0, 0.1, [(1.5, 1.5, 0.4)], [])
    m2 = paint_domain_halo_or_rs(m1, 0, 0, 0.0, 0.0, 6.0, 6.0, 0.1, [(4.0, 4.0, 0.5)], [(1.0, 4.0, 3.0, 4.0, 0.3)])
    mall = paint_domain_halo_rs(60, 60, 0, 0, 0.0, 0.0, 6.0, 6.0, 0.1, [(1.5, 1.5, 0.4), (4.0, 4.0, 0.5)], [(1.0, 4.0, 3.0, 4.0, 0.3)])
    assert np.array_equal(m2, mall)
    print('  PASS: Rust span and incremental halo kernels')


def test_pairwise_incremental_and_rip_coherence():
    from pairwise_clearances import attach, _spans_for, _cells_for
    from routing_config import GridRouteConfig

    cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.1,
                          via_size=0.4, via_drill=0.2, layers=['F.Cu', 'B.Cu'])
    seg = lambda x1, y1, x2, y2, nid, ly='F.Cu': SimpleNamespace(
        start_x=x1, start_y=y1, end_x=x2, end_y=y2, width=0.15, layer=ly, net_id=nid)
    pcb = SimpleNamespace(
        board_info=SimpleNamespace(board_bounds=(0.0, 0.0, 20.0, 20.0), copper_layers=['F.Cu', 'B.Cu']),
        pads_by_net={}, zones=[], vias=[],
        segments=[seg(2.0, 2.0, 4.0, 2.0, 10)],
    )
    moats = [{'group_a': frozenset({10}), 'group_b': frozenset({20}),
              'clearance': 1.0, 'layers': frozenset({'F.Cu', 'B.Cu'}), 'rule': 'test'}]
    attach(pcb, moats)

    def _expand_spans(sp):
        pts = set()
        for row in sp:
            if len(row) == 4:
                gx, y0, y1, li = map(int, row)
                for y in range(y0, y1 + 1):
                    pts.add((gx, y, li))
            else:
                gx, y0, y1 = map(int, row)
                for y in range(y0, y1 + 1):
                    pts.add((gx, y))
        return pts

    # Initial
    ts0, vs0 = _spans_for(pcb, (20,), cfg)
    tc0, vc0 = _cells_for(pcb, (20,), cfg)
    assert _expand_spans(ts0) == {tuple(map(int, r)) for r in tc0}
    assert _expand_spans(vs0) == {tuple(map(int, r)) for r in vc0}

    # Append segment -> incremental path
    pcb.segments.append(seg(12.0, 12.0, 14.0, 12.0, 10))
    ts1, vs1 = _spans_for(pcb, (20,), cfg)
    tc1, vc1 = _cells_for(pcb, (20,), cfg)
    assert len(ts1) > len(ts0)
    assert _expand_spans(ts1) == {tuple(map(int, r)) for r in tc1}

    # Rip segment -> must shrink back to exact initial halo!
    pcb.segments.pop()
    ts2, vs2 = _spans_for(pcb, (20,), cfg)
    assert _expand_spans(ts2) == _expand_spans(ts0)
    assert _expand_spans(vs2) == _expand_spans(vs0)

    # Local rescue sub-window far from copper -> empty
    pcb_win = SimpleNamespace(
        board_info=SimpleNamespace(board_bounds=(14.0, 14.0, 19.0, 19.0), copper_layers=['F.Cu', 'B.Cu']),
        pads_by_net=pcb.pads_by_net, zones=pcb.zones, vias=pcb.vias, segments=pcb.segments,
        _pairwise_clearances=pcb._pairwise_clearances,
        _pairwise_clearance_spans=pcb._pairwise_clearance_spans,
        _pairwise_dyn_masks=pcb._pairwise_dyn_masks,
        _pairwise_static_geom=pcb._pairwise_static_geom,
        _pairwise_max_clip_area=400.0,
    )
    tw, vw = _spans_for(pcb_win, (20,), cfg)
    assert len(tw) == 0 and len(vw) == 0
    print('  PASS: pairwise_clearances incremental append, rip shrink, and distant sub-window')


def test_plane_fragility_dirty_nets_publish():
    from plane_fragility import _publish_by_net, fragility_cache_key
    cache = {}
    r1 = [np.array([[0, 1, 1, 5], [0, 1, 1, 9]], dtype=np.int32)]
    r2 = [np.array([[0, 2, 2, 4]], dtype=np.int32)]
    pub = _publish_by_net(cache, {1: r1, 2: r2}, ())
    assert cache[fragility_cache_key(1)].tolist() == [[0, 1, 1, 9]]
    assert cache[fragility_cache_key(2)].tolist() == [[0, 2, 2, 4]]
    # Update only net 2 via dirty_nets={2}
    r2_new = [np.array([[0, 2, 2, 12]], dtype=np.int32)]
    old_n1_arr = cache[fragility_cache_key(1)]
    pub = _publish_by_net(cache, {1: r1, 2: r2_new}, pub, dirty_nets={2})
    assert cache[fragility_cache_key(1)] is old_n1_arr  # untouched!
    assert cache[fragility_cache_key(2)].tolist() == [[0, 2, 2, 12]]
    print('  PASS: plane_fragility dirty_nets selective publish')


def test_get_stub_endpoints_memo_coherence():
    from connectivity import get_stub_endpoints
    seg = lambda x1, y1, x2, y2, nid: SimpleNamespace(
        start_x=x1, start_y=y1, end_x=x2, end_y=y2, layer='F.Cu', net_id=nid, width=0.15)
    pad = lambda x, y, nid: SimpleNamespace(global_x=x, global_y=y, layers=['F.Cu'], net_id=nid,
                                            size_x=0.5, size_y=0.5, pad_type='smd')
    pcb = SimpleNamespace(
        segments=[seg(0.0, 0.0, 2.0, 0.0, 5), seg(10.0, 0.0, 12.0, 0.0, 5)],
        vias=[],
        pads_by_net={5: [pad(0.0, 0.0, 5), pad(12.0, 0.0, 5)]},
    )
    e1 = get_stub_endpoints(pcb, [5])
    e2 = get_stub_endpoints(pcb, [5])
    assert e1 == e2 and len(e1) == 2
    # Bridge the two stubs -> should now be 1 group -> 0 stub endpoints!
    pcb.segments.append(seg(2.0, 0.0, 10.0, 0.0, 5))
    e3 = get_stub_endpoints(pcb, [5])
    assert e3 == []
    print('  PASS: get_stub_endpoints memo coherence')


def test_moat_copper_grid_trusted_tail_append():
    from clearance_core import segment_violates_pairwise_moats
    seg = lambda x1, y1, x2, y2, nid: SimpleNamespace(
        start_x=x1, start_y=y1, end_x=x2, end_y=y2, layer='F.Cu', net_id=nid, width=0.15)
    pcb = SimpleNamespace(
        segments=[seg(0.0, 0.0, 1.0, 0.0, 10)],
        vias=[],
        pads_by_net={},
        _foreign_seg_arr_trust=True,
        _pairwise_clearances=[{
            'group_a': frozenset({10}), 'group_b': frozenset({20}),
            'clearance': 2.0, 'layers': frozenset({'F.Cu'}), 'rule': 'r',
        }],
    )
    assert not segment_violates_pairwise_moats(pcb, 20, 10.0, 10.0, 11.0, 10.0, 'F.Cu', 0.15)
    # Tail-append a violating segment on net 10 while trusted
    pcb.segments.append(seg(10.0, 10.5, 11.0, 10.5, 10))
    assert segment_violates_pairwise_moats(pcb, 20, 10.0, 10.0, 11.0, 10.0, 'F.Cu', 0.15)
    print('  PASS: moat copper grid trusted tail-append coherence')


if __name__ == '__main__':
    test_rust_span_and_halo_kernels()
    test_pairwise_incremental_and_rip_coherence()
    test_plane_fragility_dirty_nets_publish()
    test_get_stub_endpoints_memo_coherence()
    test_moat_copper_grid_trusted_tail_append()
    print('ALL WAVE 19 TESTS PASSED')


def test_audit_regressions():
    """Verify Wave 19 audit fixes: keep_in full-window block, pairwise width/layer/pad
    mutation invalidation, and get_stub_endpoints pad-move invalidation."""
    from net_keepouts import attach as nk_attach, _spans_for as nk_spans_for
    from pairwise_clearances import attach as pw_attach, _spans_for as pw_spans_for
    from connectivity import get_stub_endpoints
    from routing_config import GridRouteConfig

    cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.1,
                          via_size=0.4, via_drill=0.2, layers=['F.Cu', 'B.Cu'])

    # 1) HIGH #1: keep_in on a distant local clip must block the ENTIRE clip (never empty!)
    ki = {
        'keep_in': True,
        'polygon': [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)],
        'polygons': [([(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)], [])],
        'layers': {'F.Cu', 'B.Cu'},
        'tracks_allowed': False,
        'vias_allowed': False,
        'nets': {'ISO_NET'},
    }
    pcb_ki = SimpleNamespace(
        board_info=SimpleNamespace(board_bounds=(0.0, 0.0, 30.0, 30.0)),
        nets={1: SimpleNamespace(name='ISO_NET')},
    )
    nk_attach(pcb_ki, [ki])
    _ = nk_spans_for(pcb_ki, (0,), cfg)  # prime whole-board cache
    # Now query a distant local clip (20..24, 20..24) completely outside keep_in!
    pcb_ki.board_info = SimpleNamespace(board_bounds=(20.0, 20.0, 24.0, 24.0))
    cs_ki, vs_ki = nk_spans_for(pcb_ki, (0,), cfg)
    assert len(cs_ki) > 0 and len(vs_ki) > 0, 'keep_in distant window must be blocked, not empty!'

    # 2) HIGH #2 & #3: pairwise width change + pad move must invalidate halo cache
    seg = SimpleNamespace(start_x=2.0, start_y=2.0, end_x=4.0, end_y=2.0,
                          width=0.15, layer='F.Cu', net_id=10)
    pad = SimpleNamespace(global_x=8.0, global_y=8.0, size_x=0.6, size_y=0.6,
                          layers=['F.Cu'], pad_type='smd')
    pcb_pw = SimpleNamespace(
        board_info=SimpleNamespace(board_bounds=(0.0, 0.0, 20.0, 20.0), copper_layers=['F.Cu', 'B.Cu']),
        pads_by_net={10: [pad]}, zones=[], vias=[], segments=[seg],
    )
    pw_attach(pcb_pw, [{'group_a': frozenset({10}), 'group_b': frozenset({20}),
                        'clearance': 1.0, 'layers': frozenset({'F.Cu', 'B.Cu'}), 'rule': 'r'}])
    ts_a, _ = pw_spans_for(pcb_pw, (20,), cfg)
    # In-place width increase with identical endpoints
    seg.width = 2.0
    ts_b, _ = pw_spans_for(pcb_pw, (20,), cfg)
    assert not np.array_equal(ts_a, ts_b), 'In-place width edit must invalidate pairwise halo!'
    # In-place pad relocation
    pad.global_x = 15.0
    ts_c, _ = pw_spans_for(pcb_pw, (20,), cfg)
    assert not np.array_equal(ts_b, ts_c), 'In-place pad move must invalidate pairwise halo!'

    # 3) MEDIUM #6: get_stub_endpoints detects pad relocation
    s1 = SimpleNamespace(start_x=0.0, start_y=0.0, end_x=2.0, end_y=0.0, layer='F.Cu', net_id=5, width=0.15)
    s2 = SimpleNamespace(start_x=10.0, start_y=0.0, end_x=12.0, end_y=0.0, layer='F.Cu', net_id=5, width=0.15)
    p1 = SimpleNamespace(global_x=0.0, global_y=0.0, layers=['F.Cu'], net_id=5, size_x=0.5, size_y=0.5, pad_type='smd')
    p2 = SimpleNamespace(global_x=12.0, global_y=0.0, layers=['F.Cu'], net_id=5, size_x=0.5, size_y=0.5, pad_type='smd')
    pcb_s = SimpleNamespace(segments=[s1, s2], vias=[], pads_by_net={5: [p1, p2]})
    e_before = get_stub_endpoints(pcb_s, [5])
    # Move p1 to the other end of s1 -> free end must flip from (2.0, 0.0) to (0.0, 0.0)!
    p1.global_x = 2.0
    e_after = get_stub_endpoints(pcb_s, [5])
    assert e_before != e_after, 'Pad move must invalidate get_stub_endpoints memo!'
    print('  PASS: Wave 19 audit regressions (keep_in, pairwise width/pad, stub pad-move)')


if __name__ == '__main__':
    test_audit_regressions()

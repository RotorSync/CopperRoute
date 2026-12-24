import os
import sys
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'py_router'))

from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via
from beautify import beautify_pad_entry, beautify_channel_center
from beautify_jog import beautify_jog_consolidation, _pro_octolinear_candidates
from beautify_stub_repair import beautify_stub_repair, beautify_t_junction_split


def _make_pad(ref, num, x, y, sx, sy, nid, shape='rect', layers=None):
    return Pad(
        component_ref=ref, pad_number=str(num),
        local_x=0.0, local_y=0.0, global_x=x, global_y=y,
        size_x=sx, size_y=sy, shape=shape,
        layers=layers or ['F.Cu'], net_id=nid, net_name=f'N{nid}', pad_type='smd',
    )


def _make_pcb(segments=None, vias=None, pads=None, layers=None):
    pads_by_net = {}
    for p in (pads or []):
        pads_by_net.setdefault(p.net_id, []).append(p)
    return PCBData(
        board_info=BoardInfo(
            layers={},
            copper_layers=layers or ['F.Cu', 'B.Cu'],
            board_bounds=(0.0, 0.0, 50.0, 50.0),
        ),
        nets={0: Net(0, ''), 1: Net(1, 'N1'), 2: Net(2, 'N2')},
        footprints={},
        vias=list(vias or []),
        segments=list(segments or []),
        pads_by_net=pads_by_net,
    )


class TestWave11IntegrationFixes(unittest.TestCase):
    def test_conservative_flag_disables_micro_90_fallback(self):
        # Span with a <0.45mm micro-chamfer leg: allow_micro_90=True emits 90-deg
        # L-bend corners; allow_micro_90=False (conservative=True) suppresses them.
        A = (0.0, 0.0)
        B = (2.0, 2.0)
        span = [(0.0, 0.0), (0.2, 0.0), (0.2, 1.8), (2.0, 1.8), (2.0, 2.0)]
        c_full = _pro_octolinear_candidates(A, B, span, cur_bends=3, max_dev=1.0,
                                            prefer_face_corners=False, allow_micro_90=True)
        c_cons = _pro_octolinear_candidates(A, B, span, cur_bends=3, max_dev=1.0,
                                            prefer_face_corners=False, allow_micro_90=False)
        self.assertIn([(0.0, 2.0)], c_full)
        self.assertNotIn([(0.0, 2.0)], c_cons)

    def test_conservative_flag_accepted_across_all_beautify_passes(self):
        # Smoke/API test: all 5 beautify functions accept conservative=True cleanly.
        p1 = _make_pad('U1', 1, 5.0, 5.0, 1.0, 1.0, 1, shape='oval')
        p2 = _make_pad('U2', 1, 10.0, 10.0, 1.0, 1.0, 1, shape='circle')
        s1 = Segment(start_x=5.0, start_y=5.0, end_x=10.0, end_y=10.0,
                     width=0.2, layer='F.Cu', net_id=1)
        pcb = _make_pcb(segments=[s1], pads=[p1, p2])
        cfg = SimpleNamespace(clearance=0.15)
        for fn in (beautify_jog_consolidation, beautify_pad_entry,
                   beautify_channel_center, beautify_stub_repair,
                   beautify_t_junction_split):
            rem, add = fn(pcb, config=cfg, conservative=True)
            self.assertIsInstance(rem, list)
            self.assertIsInstance(add, list)

    def test_route_oracle_links_resolves_none_layer_via_endpoints(self):
        # Regression: forced oracle link with layer=None at a via/PTH must resolve
        # the spanned copper layers instead of aborting as 'not in the routing stack'.
        import single_ended_routing as ser
        v = Via(x=10.0, y=10.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1)
        p = _make_pad('J1', 1, 15.0, 10.0, 1.0, 1.0, 1, layers=['*.Cu'])
        p.pad_type = 'thru_hole'
        pcb = _make_pcb(vias=[v], pads=[p], layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        cfg = SimpleNamespace(grid_step=0.1, layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        captured = {}
        orig_fn = ser.route_net_with_obstacles
        def fake_route(pcb_d, nid, c, obs, attraction_path=None,
                       sources_override=None, targets_override=None):
            captured['src'] = sources_override
            captured['tgt'] = targets_override
            return {'failed': False, 'iterations': 1, 'new_segments': [Segment(start_x=10.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.2, layer='F.Cu', net_id=1)], 'new_vias': []}
        ser.route_net_with_obstacles = fake_route
        try:
            res = ser.route_oracle_links(
                pcb, 1, cfg, obstacles=None,
                links=[((10.0, 10.0, None, 'via'), (15.0, 10.0, None, 'pad'))],
            )
        finally:
            ser.route_net_with_obstacles = orig_fn
        self.assertFalse(res.get('failed'))
        self.assertEqual([t[2] for t in captured['src']], [0, 1, 2, 3])
        self.assertEqual([t[2] for t in captured['tgt']], [0, 1, 2, 3])

    def test_stale_strip_mirror_preserves_live_emitted_copper(self):
        # Verify route.py guards _stale_ids/_stale_via_ids against live emitted results
        # and shallow-copies #134 partial restore copper so no object aliasing occurs.
        with open(os.path.join(ROOT, 'py_router', 'route.py')) as _fh:
            src = _fh.read()
        self.assertIn('_live_emit_seg_ids', src)
        self.assertIn('_live_emit_via_ids', src)
        self.assertIn('_stale_ids = {id(s) for s in _stale_input_segs} - _live_emit_seg_ids', src)
        self.assertIn('_stale_via_ids = {id(v) for v in stale_input_vias} - _live_emit_via_ids', src)
        self.assertIn("pruned['new_segments'] = [_c134(_sg) for _sg in keep_segs]", src)


    def test_cleanup_pipeline_conservative_when_strict_collapse_deferred(self):
        with open(os.path.join(ROOT, 'py_router', 'cleanup_pipeline.py')) as _fh:
            src = _fh.read()
        self.assertIn('_bj_cons = bool(protect_net_ids) or strict_collapse_deferred()', src)
        import cleanup_pipeline as cp
        self.assertFalse(cp.strict_collapse_deferred())
        cp.defer_strict_collapse(+1)
        try:
            self.assertTrue(cp.strict_collapse_deferred())
        finally:
            cp.defer_strict_collapse(-1)
        self.assertFalse(cp.strict_collapse_deferred())

    def test_return_via_stitcher_emits_free_vias(self):
        # Return vias placed on pours must carry free=True and emit (free yes)
        # so KiCad LoadBoard never reassigns them to another net's stale zone fill.
        with open(os.path.join(ROOT, 'py_router', 'return_via_stitcher.py')) as _fh:
            rvs_src = _fh.read()
        self.assertIn('free=True,', rvs_src)
        with open(os.path.join(ROOT, 'py_router', 'route.py')) as _fh:
            rt_src = _fh.read()
        self.assertIn("free=getattr(_v, 'free', False)", rt_src)
        from kicad_writer import generate_via_sexpr
        sx = generate_via_sexpr(118.95, 110.8, 0.5, 0.3, ['F.Cu', 'B.Cu'], 91, free=True)
        self.assertIn('(free yes)', sx)


if __name__ == '__main__':
    unittest.main()

"""Wave 81 regression tests: bbox-scoped fast_foreign_copper_digest,
deterministic content-hashed kept_fill _kept_version, exact higher-pour bbox
scoping & base warming in _pour_trial_views, and replay-loop cache reuse
(GitHub #52)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py_router'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rust_router'))

import grid_router as gr
from kicad_parser import PCBData, BoardInfo, Net, Footprint, Pad, Segment, Via, Zone
import plane_fill_model as pfm
from beautify_stub_repair import _pour_trial_views
from beautify_jog import beautify_jog_consolidation, _net_gate_passes


def _make_split_plane_board():
    bi = BoardInfo(
        layers={0: 'F.Cu', 1: 'In1.Cu', 2: 'In2.Cu', 31: 'B.Cu'},
        board_bounds=(0.0, 0.0, 120.0, 80.0),
        copper_layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
    )
    nets = {
        1: Net(1, 'GND'),
        2: Net(2, '+3V3'),
        3: Net(3, '+24V'),
        4: Net(4, '+5V'),
        5: Net(5, 'SIG1'),
    }
    pads_by_net = {k: [] for k in nets}
    fps = {}

    def add_pth(ref, x, y, nid):
        p = Pad(
            local_x=0.0, local_y=0.0, global_x=x, global_y=y,
            size_x=1.2, size_y=1.2, shape='circle', layers=['*.Cu'],
            net_id=nid, net_name=nets[nid].name, pad_type='thru_hole',
            drill=0.7, component_ref=ref, pad_number='1',
        )
        fps[ref] = Footprint(
            reference=ref, footprint_name='J', value='J',
            x=x, y=y, rotation=0.0, layer='F.Cu', pads=[p],
        )
        pads_by_net[nid].append(p)

    add_pth('P_GND1', 10.0, 10.0, 1)
    add_pth('P_GND2', 110.0, 70.0, 1)
    add_pth('P_3V3_1', 60.0, 10.0, 2)
    add_pth('P_3V3_2', 60.0, 70.0, 2)
    add_pth('P_24V_1', 15.0, 15.0, 3)
    add_pth('P_24V_2', 35.0, 35.0, 3)
    add_pth('P_5V_1', 90.0, 50.0, 4)
    add_pth('P_5V_2', 105.0, 65.0, 4)

    zones = [
        Zone(net_id=1, net_name='GND', layer='In1.Cu', priority=0, clearance=0.2, min_thickness=0.2,
             polygon=[(2.0, 2.0), (118.0, 2.0), (118.0, 78.0), (2.0, 78.0)]),
        Zone(net_id=2, net_name='+3V3', layer='In2.Cu', priority=0, clearance=0.2, min_thickness=0.2,
             polygon=[(2.0, 2.0), (118.0, 2.0), (118.0, 78.0), (2.0, 78.0)]),
        Zone(net_id=3, net_name='+24V', layer='In2.Cu', priority=1, clearance=0.2, min_thickness=0.2,
             polygon=[(8.0, 8.0), (42.0, 8.0), (42.0, 42.0), (8.0, 42.0)]),
        Zone(net_id=4, net_name='+5V', layer='In2.Cu', priority=1, clearance=0.2, min_thickness=0.2,
             polygon=[(82.0, 44.0), (112.0, 44.0), (112.0, 72.0), (82.0, 72.0)]),
    ]
    return PCBData(
        board_info=bi, nets=nets, footprints=fps, pads_by_net=pads_by_net,
        segments=[], vias=[], zones=zones,
    )


class TestWave81ZoneCacheAndReplaySpeed(unittest.TestCase):
    def setUp(self):
        pfm.clear_fill_model_caches()

    def test_rust_fast_foreign_copper_digest_bbox_scoping_and_guards(self):
        bbox = (10.0, 10.0, 40.0, 40.0, 1.0)
        s_in = Segment(20.0, 20.0, 25.0, 20.0, 0.2, 'In2.Cu', 5)
        s_out1 = Segment(90.0, 60.0, 95.0, 60.0, 0.2, 'In2.Cu', 5)
        s_out2 = Segment(92.0, 62.0, 97.0, 62.0, 0.2, 'In2.Cu', 5)
        v_in = Via(22.0, 22.0, 0.6, 0.3, ['F.Cu', 'B.Cu'], 5)
        v_out1 = Via(100.0, 70.0, 0.6, 0.3, ['F.Cu', 'B.Cu'], 5)
        v_out2 = Via(105.0, 72.0, 0.6, 0.3, ['F.Cu', 'B.Cu'], 5)

        d1 = gr.fast_foreign_copper_digest([s_in, s_out1], [v_in, v_out1], 3, 'In2.Cu', bbox)
        d2 = gr.fast_foreign_copper_digest([s_in, s_out2], [v_in, v_out2], 3, 'In2.Cu', bbox)
        self.assertIsNotNone(d1)
        self.assertEqual(d1, d2, 'Out-of-bbox foreign edits must keep bbox-scoped digest invariant')

        # Unscoped 4-arg call must still detect out-of-bbox edits
        u1 = gr.fast_foreign_copper_digest([s_in, s_out1], [v_in, v_out1], 3, 'In2.Cu')
        u2 = gr.fast_foreign_copper_digest([s_in, s_out2], [v_in, v_out2], 3, 'In2.Cu')
        self.assertNotEqual(u1, u2)

        # In-bbox edit must change digest
        s_in_mod = Segment(20.0, 21.0, 25.0, 21.0, 0.2, 'In2.Cu', 5)
        d3 = gr.fast_foreign_copper_digest([s_in_mod, s_out1], [v_in, v_out1], 3, 'In2.Cu', bbox)
        self.assertNotEqual(d1, d3)

        # C2: graphic_filled segment outside bbox MUST NOT be skipped
        s_gf1 = Segment(90.0, 60.0, 95.0, 60.0, 0.2, 'In2.Cu', 5)
        s_gf1.graphic_filled = True
        s_gf2 = Segment(91.0, 60.0, 96.0, 60.0, 0.2, 'In2.Cu', 5)
        s_gf2.graphic_filled = True
        dg1 = gr.fast_foreign_copper_digest([s_in, s_gf1], [v_in], 3, 'In2.Cu', bbox)
        dg2 = gr.fast_foreign_copper_digest([s_in, s_gf2], [v_in], 3, 'In2.Cu', bbox)
        self.assertNotEqual(dg1, dg2, 'graphic_filled segments outside bbox must always be hashed')

        # Non-finite bbox / negative margin / NaN segment / missing via drill fall back to None
        self.assertIsNone(gr.fast_foreign_copper_digest([s_in], [v_in], 3, 'In2.Cu', (float('nan'), 0.0, 10.0, 10.0, 1.0)))
        self.assertIsNone(gr.fast_foreign_copper_digest([s_in], [v_in], 3, 'In2.Cu', (0.0, 0.0, 10.0, 10.0, -0.1)))
        s_nan_out = Segment(float('nan'), 60.0, 95.0, 60.0, 0.2, 'In2.Cu', 5)
        self.assertIsNone(gr.fast_foreign_copper_digest([s_in, s_nan_out], [v_in], 3, 'In2.Cu', bbox))
        v_nodrill = Via(100.0, 70.0, 0.6, None, ['F.Cu', 'B.Cu'], 5)
        self.assertIsNone(gr.fast_foreign_copper_digest([s_in], [v_nodrill], 3, 'In2.Cu', bbox))

    def test_kept_fill_version_deterministic_across_views_and_reuses_lower_zone(self):
        pcb = _make_split_plane_board()
        z_3v3 = pcb.zones[1]
        z_24v = pcb.zones[2]
        m_base = pfm.get_zone_model(pcb, z_3v3)
        self.assertTrue(m_base.ok)

        # Build two distinct CopperViews that add a +3V3 segment well outside +24V/+5V:
        # both views must produce identical _kept_version on +24V/+5V and reuse z_3v3's labels array.
        s_a = Segment(60.0, 30.0, 65.0, 30.0, 0.25, 'In2.Cu', 2)
        s_b = Segment(60.0, 35.0, 65.0, 35.0, 0.25, 'In2.Cu', 2)
        v1 = pfm.CopperView(pcb, [s_a], [])
        v2 = pfm.CopperView(pcb, [s_b], [])
        m1 = pfm.get_zone_model(v1, z_3v3)
        m2 = pfm.get_zone_model(v2, z_3v3)
        self.assertIs(m1.labels, m_base.labels)
        self.assertIs(m2.labels, m_base.labels)

        # Now add a +3V3 segment INSIDE +24V that actually carves +24V's kept_fill:
        # _kept_version MUST change and z_3v3 MUST rebuild with a distinct labels array.
        s_carve = Segment(20.0, 25.0, 30.0, 25.0, 1.0, 'In2.Cu', 2)
        v3 = pfm.CopperView(pcb, [s_carve], [])
        m24_base = pfm._cached_model(pcb, z_24v)
        pfm.kept_fill(pcb, z_24v, m24_base)
        m24_v3 = pfm._cached_model(v3, z_24v)
        pfm.kept_fill(v3, z_24v, m24_v3)
        self.assertNotEqual(m24_base._kept_version, m24_v3._kept_version)
        m3 = pfm.get_zone_model(v3, z_3v3)
        self.assertIsNot(m3.labels, m_base.labels)

    def test_pour_trial_views_bbox_scoping_three_tier_and_need_base(self):
        pcb = _make_split_plane_board()
        s_out = Segment(60.0, 30.0, 65.0, 30.0, 0.25, 'In2.Cu', 2)
        s_out_new = Segment(60.0, 30.0, 65.0, 31.0, 0.25, 'In2.Cu', 2)
        s_in = Segment(20.0, 20.0, 25.0, 20.0, 0.25, 'In2.Cu', 2)
        s_in_new = Segment(20.0, 20.0, 25.0, 21.0, 0.25, 'In2.Cu', 2)
        pcb.segments = [s_out, s_in]
        zones_3v3 = [pcb.zones[1]]
        nc = {}

        # Outside +24V/+5V: touches_higher=False, reuses cv, warms pcb_data
        b1, t1 = _pour_trial_views(pcb, 2, zones_3v3, {id(s_out)}, [s_out_new], nc)
        self.assertIs(b1, t1)
        self.assertTrue(nc['_last_trial_used_cv'])
        self.assertNotIn((2, 'In2.Cu', id(pcb.zones[1])), getattr(pcb, pfm._CACHE_ATTR, {}))
        wv = getattr(pcb, '_pv_warm_view', None)
        self.assertIsNotNone(wv)
        self.assertIn((2, 'In2.Cu', id(pcb.zones[1])), getattr(wv, pfm._CACHE_ATTR, {}))

        # Inside +24V with need_base=False: touches_higher=True, base_v is None, cv preserved on rejection
        b2, t2 = _pour_trial_views(pcb, 2, zones_3v3, {id(s_in)}, [s_in_new], nc, need_base=False)
        self.assertIsNone(b2)
        self.assertIsNotNone(t2)
        self.assertFalse(nc['_last_trial_used_cv'])
        self.assertIs(nc.get('_cv'), b1, 'Speculative trial must not wipe _cv before acceptance')

        # 3-tier same-net higher pour (net 2 prio 0 < net 3 prio 1 < net 2 prio 2): must stay conservative
        z_top = Zone(net_id=2, net_name='+3V3', layer='In2.Cu', priority=2, clearance=0.2, min_thickness=0.2,
                     polygon=[(12.0, 12.0), (22.0, 12.0), (22.0, 22.0), (12.0, 22.0)])
        pcb.zones.append(z_top)
        nc3 = {}
        b3, t3 = _pour_trial_views(pcb, 2, [pcb.zones[1], z_top], {id(s_out)}, [s_out_new], nc3)
        self.assertIsNot(b3, t3)
        self.assertFalse(nc3['_last_trial_used_cv'])
        self.assertEqual(nc3['_higher_pour_info']['In2.Cu'], 'always')

    def test_beautify_jog_and_replay_cache_reuse_reduces_zone_builds(self):
        pcb = _make_split_plane_board()
        for i in range(6):
            cx = 50.0 + (i % 3) * 8.0
            cy = 15.0 + (i // 3) * 20.0
            pcb.vias.append(Via(cx, cy, 0.6, 0.3, ['F.Cu', 'B.Cu'], 2))
            pcb.vias.append(Via(cx + 5.0, cy, 0.6, 0.3, ['F.Cu', 'B.Cu'], 2))
            pcb.segments.extend([
                Segment(cx, cy, cx + 2.0, cy, 0.25, 'In2.Cu', 2),
                Segment(cx + 2.0, cy, cx + 2.5, cy + 0.5, 0.25, 'In2.Cu', 2),
                Segment(cx + 2.5, cy + 0.5, cx + 3.0, cy, 0.25, 'In2.Cu', 2),
                Segment(cx + 3.0, cy, cx + 5.0, cy, 0.25, 'In2.Cu', 2),
            ])
        for lyr in ('F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'):
            cx, cy = 50.0, 58.0
            pcb.vias.append(Via(cx, cy, 0.6, 0.3, ['F.Cu', 'B.Cu'], 1))
            pcb.vias.append(Via(cx + 5.0, cy, 0.6, 0.3, ['F.Cu', 'B.Cu'], 1))
            pcb.segments.extend([
                Segment(cx, cy, cx + 2.0, cy, 0.25, lyr, 1),
                Segment(cx + 2.0, cy, cx + 2.5, cy + 0.5, 0.25, lyr, 1),
                Segment(cx + 2.5, cy + 0.5, cx + 3.0, cy, 0.25, lyr, 1),
                Segment(cx + 3.0, cy, cx + 5.0, cy, 0.25, lyr, 1),
            ])

        orig_init = pfm.ZoneFillModel.__init__
        build_count = [0]

        def counting_init(self_m, *args, **kwargs):
            build_count[0] += 1
            return orig_init(self_m, *args, **kwargs)

        pfm.ZoneFillModel.__init__ = counting_init
        try:
            rem, add = beautify_jog_consolidation(pcb, scope_net_ids={1, 2})
            self.assertGreater(len(rem), 0)
            self.assertGreater(len(add), 0)
            self.assertLessEqual(build_count[0], 4, f'Expected <=4 builds, got {build_count[0]}')

            segs_3v3 = [s for s in pcb.segments if s.net_id == 2]
            vias_3v3 = [v for v in pcb.vias if v.net_id == 2]
            pads_3v3 = pcb.pads_by_net[2]
            zones_3v3 = [pcb.zones[1]]
            ngc = {}
            work = list(segs_3v3)
            before_replay_builds = build_count[0]
            for k in range(6):
                er = segs_3v3[k * 4:(k + 1) * 4]
                ea = [Segment(er[0].start_x, er[0].start_y, er[-1].end_x, er[-1].end_y, 0.25, 'In2.Cu', 2)]
                ok = _net_gate_passes(2, work, vias_3v3, pads_3v3, zones_3v3, {id(s) for s in er}, ea, pcb, before_cache=ngc)
                self.assertTrue(ok)
                work = [s for s in work if id(s) not in {id(s) for s in er}] + ea
            self.assertEqual(build_count[0], before_replay_builds, 'Out-of-bbox replay edits must trigger 0 ZoneFillModel builds')
        finally:
            pfm.ZoneFillModel.__init__ = orig_init



class TestWave81CodexAuditWitnesses(unittest.TestCase):
    def setUp(self):
        pfm.clear_fill_model_caches()

    def test_h1_teardrop_connected_jog_not_disconnected(self):
        """Codex H1: beautify_jog_consolidation must not disconnect a pad connected via teardrop."""
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(-5.0, -5.0, 10.0, 10.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        nets = {1: Net(1, 'N1')}
        pads = []
        fps = {}
        for idx, (x, y) in enumerate(((0.0, 0.0), (3.0, 0.0), (2.0, 1.6)), 1):
            p = Pad(
                local_x=0.0, local_y=0.0, global_x=x, global_y=y,
                size_x=0.4, size_y=0.4, shape='circle', layers=['F.Cu'],
                net_id=1, net_name='N1', pad_type='smd', drill=0.0,
                component_ref=f'U{idx}', pad_number='1',
            )
            fps[f'U{idx}'] = Footprint(
                reference=f'U{idx}', footprint_name='R', value='R',
                x=x, y=y, rotation=0.0, layer='F.Cu', pads=[p],
            )
            pads.append(p)
        segs = [
            Segment(0.0, 0.0, 1.0, 1.0, 0.2, 'F.Cu', 1),
            Segment(1.0, 1.0, 2.0, 1.0, 0.2, 'F.Cu', 1),
            Segment(2.0, 1.0, 3.0, 0.0, 0.2, 'F.Cu', 1),
        ]
        td = Zone(
            net_id=1, net_name='N1', layer='F.Cu', priority=0, clearance=0.2, min_thickness=0.1,
            polygon=[(1.7, 0.9), (2.3, 0.9), (2.3, 1.9), (1.7, 1.9)],
        )
        td.teardrop = True
        pcb = PCBData(
            board_info=bi, nets=nets, footprints=fps, pads_by_net={1: pads},
            segments=segs, vias=[], zones=[td],
        )
        rem, add = beautify_jog_consolidation(pcb, scope_net_ids={1})
        self.assertEqual(len(rem), 0, 'Must not straighten jog and drop teardrop-connected pad')
        self.assertEqual(len(add), 0)

    def test_h2_graphic_ring_outside_bbox_protected_in_rust_and_python(self):
        """Codex H2: segment with graphic=False, graphic_filled=False, graphic_ring!=None
        must NEVER be bbox-skipped in Rust digest or Python _pour_trial_views."""
        bbox = (0.0, 0.0, 2.0, 2.0, 0.5)
        s_ring = Segment(-10.0, -10.0, 10.0, -10.0, 0.2, 'F.Cu', 2)
        s_ring.graphic = False
        s_ring.graphic_filled = False
        s_ring.graphic_ring = ((-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0))
        d_empty = gr.fast_foreign_copper_digest([], [], 1, 'F.Cu', bbox)
        d_ring = gr.fast_foreign_copper_digest([s_ring], [], 1, 'F.Cu', bbox)
        self.assertNotEqual(d_empty, d_ring, 'Rust bbox digest must hash graphic_ring even when graphic=False')

        # Python _pour_trial_views witness
        pcb = _make_split_plane_board()
        s_ring_in2 = Segment(-10.0, -10.0, 10.0, -10.0, 0.2, 'In2.Cu', 2)
        s_ring_in2.graphic = False
        s_ring_in2.graphic_filled = False
        s_ring_in2.graphic_ring = ((-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0))
        pcb.segments = [s_ring_in2]
        nc = {}
        b, t = _pour_trial_views(pcb, 2, [pcb.zones[1]], {id(s_ring_in2)}, [], nc)
        self.assertIsNot(b, t)
        self.assertFalse(nc['_last_trial_used_cv'])

    def test_m1_m2_m3_m4_m5_m6_codex_witnesses(self):
        """Codex M1-M6 witnesses: netclass/rules invalidation, stale conn baseline,
        float subclass & pad mutation & override drift, net-0 & foreign removal,
        register=False prewarm isolation, and read-only kept_fill mask."""
        # M1: netclass clearance change invalidates _higher_pour_info & _cv
        pcb = _make_split_plane_board()
        s_near = Segment(6.5, 10.0, 6.5, 35.0, 0.2, 'In2.Cu', 2)
        pcb.segments = [s_near]
        nc = {}
        b1, t1 = _pour_trial_views(pcb, 2, [pcb.zones[1]], {id(s_near)}, [], nc)
        self.assertIs(b1, t1)
        pfm.set_board_net_clearances(pcb, {2: 3.0})
        b2, t2 = _pour_trial_views(pcb, 2, [pcb.zones[1]], {id(s_near)}, [], nc)
        self.assertIsNot(b2, t2, 'Raising netclass clearance must invalidate cached _higher_pour_info')

        # M2: board epoch mutation invalidates cached conn & forces base_v even if need_base=False
        nc2 = {}
        _pour_trial_views(pcb, 2, [pcb.zones[1]], set(), [], nc2)
        nc2['conn'] = {'connected': False, 'num_components': 2, 'disconnected_pads': []}
        pcb._copper_epoch = getattr(pcb, '_copper_epoch', 0) + 1
        b_m2, t_m2 = _pour_trial_views(pcb, 2, [pcb.zones[1]], {id(s_near)}, [], nc2, need_base=False)
        self.assertIsNotNone(b_m2, 'Epoch change must force need_base=True')
        self.assertNotIn('conn', nc2, 'Epoch change must invalidate cached conn baseline')

        # M3c: custom float subclass must trigger conservative isolation
        class LyingFloat(float):
            def __float__(self):
                return 1000.0
        pfm.set_board_net_clearances(pcb, {})
        s_lie = Segment(LyingFloat(20.0), 20.0, 25.0, 20.0, 0.2, 'In2.Cu', 2)
        pcb.segments = [s_lie]
        nc3 = {}
        b3, t3 = _pour_trial_views(pcb, 2, [pcb.zones[1]], {id(s_lie)}, [], nc3)
        self.assertIsNot(b3, t3, 'Float subclass must not bypass touches_higher')

        # M4: net-0 and foreign segment removal must force full isolation
        s_for = Segment(60.0, 30.0, 65.0, 30.0, 0.2, 'In2.Cu', 5)
        pcb.segments = [s_for]
        nc4 = {}
        bf, tf = _pour_trial_views(pcb, 2, [pcb.zones[1]], {id(s_for)}, [], nc4)
        self.assertIsNot(bf, tf, 'Foreign removal must force isolated views')
        z0 = Zone(net_id=0, net_name='', layer='F.Cu', priority=0, clearance=0.2, min_thickness=0.2,
                  polygon=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)])
        s0 = Segment(5.0, 0.0, 5.0, 10.0, 0.2, 'F.Cu', 0)
        pcb.zones.append(z0)
        pcb.segments.append(s0)
        nc0 = {}
        b0, t0 = _pour_trial_views(pcb, 0, [z0], {id(s0)}, [], nc0)
        self.assertIsNot(b0, t0, 'Net-0 trial must always isolate views')

        # M5b: prewarming board B sharing zone object must NOT hijack board A's lookup_zone_model
        pcb_a = _make_split_plane_board()
        pcb_b = _make_split_plane_board()
        shared_z = pcb_a.zones[0]
        pcb_b.zones[0] = shared_z
        pcb_b.segments = [Segment(2.0, 40.0, 118.0, 40.0, 2.0, 'In1.Cu', 5)]
        m_a = pfm.get_zone_model(pcb_a, shared_z)
        _pour_trial_views(pcb_b, 1, [shared_z], set(), [], {})
        m_lookup = pfm.lookup_zone_model(shared_z)
        self.assertIs(m_lookup.labels, m_a.labels, 'Prewarming board B must not overwrite board A registry owner')

        # M6: kept_fill mask returned by kept_fill() must be read-only
        z24 = pcb_a.zones[2]
        m24 = pfm._cached_model(pcb_a, z24)
        kf = pfm.kept_fill(pcb_a, z24, m24)
        self.assertIsNotNone(kf)
        self.assertFalse(kf.flags.writeable, 'Memoized kept_fill mask must be read-only')
        with self.assertRaises(ValueError):
            kf[0, 0] = False

if __name__ == '__main__':
    unittest.main()

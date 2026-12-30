"""Wave 84 regression tests:
- Wave 84A: _foreign_hole_capsules O(1) _foreign_pad_arr_trust reuse & invalidation
- Wave 84B: _seg_overlaps_pour axis-aligned rect fast path, ring/edge bbox prefilter,
  and rule memo parity (incl. holes, non-rect polygons, pad_m == 0)
- Wave 84D: _pad_copper_bbox analytic SMD fast path vs custom/trapezoid/drilled pads;
  beautify_stub_repair count_near center-cell-first parity
- Wave 84E: _foreign_seg_exempt shared read-only empty mask & non-empty graphic lift mask
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py_router'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rust_router'))

import numpy as np
from kicad_parser import PCBData, BoardInfo, Net, Footprint, Pad, Segment, Zone
from routing_config import GridRouteConfig
import single_ended_routing as ser
import pcb_modification as pm
import beautify_stub_repair as bsr


class TestWave84CleanupSpeed(unittest.TestCase):
    def test_wave84a_foreign_hole_capsules_trust_and_invalidation(self):
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 50.0, 50.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        p_smd = Pad(local_x=0.0, local_y=0.0, global_x=10.0, global_y=10.0,
                    size_x=1.0, size_y=1.0, shape='rect', layers=['F.Cu'],
                    net_id=1, net_name='N1', pad_type='smd', drill=0.0,
                    component_ref='U1', pad_number='1')
        p_npth = Pad(local_x=0.0, local_y=0.0, global_x=25.0, global_y=25.0,
                     size_x=0.0, size_y=0.0, shape='circle', layers=['*.Mask'],
                     net_id=0, net_name='', pad_type='np_thru_hole', drill=2.0,
                     component_ref='H1', pad_number='1')
        pcb = PCBData(
            board_info=bi, nets={0: Net(0, ''), 1: Net(1, 'N1')},
            footprints={}, pads_by_net={0: [p_npth], 1: [p_smd]},
            segments=[], vias=[], zones=[],
        )
        ser._ensure_pad_bounds_meta(pcb)
        pcb._foreign_pad_arr_trust = True
        a1 = ser._foreign_hole_capsules(pcb)
        self.assertEqual(len(a1[0]), 1)
        # Bumping _copper_epoch under _foreign_pad_arr_trust must NOT rebuild hole capsules
        pcb._copper_epoch = getattr(pcb, '_copper_epoch', 0) + 1
        a2 = ser._foreign_hole_capsules(pcb)
        self.assertIs(a1[0], a2[0], 'Under _foreign_pad_arr_trust, segment/via _copper_epoch bump must reuse hole capsules')
        # Outside trust mode, bumping _copper_epoch after in-place pad mutation MUST rebuild
        pcb._foreign_pad_arr_trust = False
        p_npth.drill = 3.0
        pcb._copper_epoch += 1
        a3 = ser._foreign_hole_capsules(pcb)
        self.assertAlmostEqual(float(a3[5][0]), 1.5, places=5)

    def test_wave84e_foreign_seg_exempt_shared_readonly_empty_mask(self):
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 50.0, 50.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        segs = [
            Segment(5.0, 5.0, 10.0, 5.0, 0.2, 'F.Cu', 1),
            Segment(5.0, 8.0, 10.0, 8.0, 0.2, 'F.Cu', 2),
        ]
        pcb = PCBData(
            board_info=bi, nets={1: Net(1, 'N1'), 2: Net(2, 'N2')},
            footprints={}, pads_by_net={}, segments=segs, vias=[], zones=[],
        )
        nid, *_ = ser._foreign_seg_arrays(pcb, 'F.Cu')
        m1 = ser._foreign_seg_exempt(pcb, 'F.Cu', 1, nid.size, validated=True)
        m2 = ser._foreign_seg_exempt(pcb, 'F.Cu', 2, nid.size, validated=True)
        self.assertIs(m1, m2, 'Empty exempt masks for distinct nets on same layer should share one read-only zero array')
        self.assertFalse(m1.flags.writeable)
        self.assertFalse(bool(m1.any()))

    def test_wave84d_pad_copper_bbox_and_count_near_parity(self):
        p_smd = Pad(local_x=0.0, local_y=0.0, global_x=10.0, global_y=20.0,
                    size_x=1.6, size_y=0.8, shape='rect', layers=['F.Cu'],
                    net_id=1, net_name='N1', pad_type='smd', drill=0.0,
                    component_ref='U1', pad_number='1')
        self.assertEqual(pm._pad_copper_bbox(p_smd), (9.2, 19.6, 10.8, 20.4))

        p_th = Pad(local_x=0.0, local_y=0.0, global_x=10.0, global_y=20.0,
                   size_x=0.4, size_y=0.4, shape='circle', layers=['*.Cu'],
                   net_id=1, net_name='N1', pad_type='thru_hole', drill=2.0,
                   component_ref='U2', pad_number='1')
        bx0, by0, bx1, by1 = pm._pad_copper_bbox(p_th)
        self.assertLessEqual(bx0, 9.0 + 1e-6)
        self.assertGreaterEqual(bx1, 11.0 - 1e-6)

        # count_near via _dangling_endpoints_layered: connected L-corner has 0 dangling at corner, 2 at free ends
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 50.0, 50.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        segs = [
            Segment(10.0, 10.0, 20.0, 10.0, 0.2, 'F.Cu', 1),
            Segment(20.0, 10.0, 20.0, 20.0, 0.2, 'F.Cu', 1),
        ]
        pcb = PCBData(
            board_info=bi, nets={1: Net(1, 'N1')},
            footprints={}, pads_by_net={}, segments=segs, vias=[], zones=[],
        )
        dang = bsr._dangling_endpoints_layered(pcb)
        pts = {(round(x, 3), round(y, 3)) for (x, y, _s, _nid, _l) in dang}
        self.assertEqual(pts, {(10.0, 10.0), (20.0, 20.0)})


    def test_codex_h1_m1_l5_mirror_cap_moves_and_stale_promotion_blocked(self):
        from net_rescue import mirror_cap_moves
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 50.0, 50.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        p_npth = Pad(local_x=0.0, local_y=0.0, global_x=5.0, global_y=15.0,
                     size_x=0.0, size_y=0.0, shape='circle', layers=['*.Mask'],
                     net_id=0, net_name='', pad_type='np_thru_hole', drill=1.0,
                     component_ref='H1', pad_number='1')
        fp = Footprint(reference='H1', footprint_name='H', x=5.0, y=15.0, rotation=0.0, layer='F.Cu', pads=[p_npth])
        pcb = PCBData(
            board_info=bi, nets={0: Net(0, ''), 1: Net(1, 'N1')},
            footprints={'H1': fp}, pads_by_net={0: [p_npth]},
            segments=[], vias=[], zones=[],
        )
        ser._ensure_pad_bounds_meta(pcb)
        pcb._foreign_pad_arr_trust = True
        clears = pm._make_exact_segment_clearance_checker(pcb, 0.15)
        self.assertTrue(clears(14.0, 15.0, 16.0, 15.0, 'F.Cu', 1, 0.2))
        # H1: mirror_cap_moves under trust must invalidate hole capsules
        mirror_cap_moves(pcb, [{'reference': 'H1', 'new_x': 15.0, 'new_y': 15.0}])
        self.assertFalse(clears(14.0, 15.0, 16.0, 15.0, 'F.Cu', 1, 0.2),
                         'Moved drill via mirror_cap_moves must immediately block track under trust')

        # M1: unannounced move between trust scopes must NOT promote old arrays to new trust_key
        pcb._foreign_pad_arr_trust = False
        p_npth.global_x = 30.0
        pcb._board_pad_bounds_meta = None
        ser._ensure_pad_bounds_meta(pcb)
        pcb._foreign_pad_arr_trust = True
        caps = ser._foreign_hole_capsules(pcb)
        self.assertAlmostEqual(float(caps[1][0]), 30.0, places=5)

    def test_codex_h2_m2_l2_nan_pour_rotation_fallback_and_hypot_boundary(self):
        # M2: Pad with rotation=45.0, rect_rotation=0.0 must preserve rotated bbox
        p_rot = Pad(local_x=0.0, local_y=0.0, global_x=10.0, global_y=10.0,
                    size_x=4.0, size_y=1.0, shape='rect', layers=['F.Cu'],
                    net_id=1, net_name='N1', pad_type='smd', drill=0.0,
                    rotation=45.0, rect_rotation=0.0,
                    component_ref='U1', pad_number='1')
        bx0, by0, bx1, by1 = pm._pad_copper_bbox(p_rot)
        self.assertLess(bx0, 8.0, 'rotation=45.0 fallback must expand bbox beyond axis-aligned size_x')
        self.assertGreater(bx1, 12.0)

        # L2: exact hypot boundary parity in count_near (0.0056, 0.0192) -> hypot==0.02, sq>0.0004
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 50.0, 50.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        p_end = Pad(local_x=0.0, local_y=0.0, global_x=1e-05, global_y=0.019999997499999846,
                    size_x=0.5, size_y=0.5, shape='circle', layers=['F.Cu'],
                    net_id=1, net_name='N1', pad_type='smd', drill=0.0,
                    component_ref='U1', pad_number='1')
        seg = Segment(0.0, 0.0, 5.0, 0.0, 0.2, 'F.Cu', 1)
        pcb = PCBData(
            board_info=bi, nets={1: Net(1, 'N1')},
            footprints={'U1': Footprint(reference='U1', footprint_name='F', x=1e-05, y=0.019999997499999846, rotation=0.0, layer='F.Cu', pads=[p_end])},
            pads_by_net={1: [p_end]}, segments=[seg], vias=[], zones=[],
        )
        dang = bsr._dangling_endpoints_layered(pcb, tol=0.02)
        pts = {(round(x, 4), round(y, 4)) for (x, y, _s, _nid, _l) in dang}
        self.assertNotIn((0.0, 0.0), pts, 'Endpoint at hypot<=0.02 & sq>0.0004 must stay connected (Codex L2)')

        # H2: NaN net clearance must conservatively block hop across B.Cu pour
        from kicad_parser import Via
        bi2 = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 100.0, 100.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        z = Zone(net_id=2, net_name='GND', layer='B.Cu',
                 polygon=[(50.4, 40.0), (50.6, 40.0), (50.6, 60.0), (50.4, 60.0)],
                 clearance=0.15)
        v1 = Via(x=50.0, y=50.0, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1)
        v2 = Via(x=53.0, y=50.0, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1)
        s_top = Segment(50.0, 50.0, 53.0, 50.0, 0.2, 'F.Cu', 1)
        s_b1 = Segment(48.0, 50.0, 50.0, 50.0, 0.2, 'B.Cu', 1)
        s_b2 = Segment(53.0, 50.0, 55.0, 50.0, 0.2, 'B.Cu', 1)
        pcb2 = PCBData(
            board_info=bi2, nets={1: Net(1, 'SIG'), 2: Net(2, 'GND')},
            footprints={}, pads_by_net={}, segments=[s_top, s_b1, s_b2],
            vias=[v1, v2], zones=[z],
        )
        cfg2 = GridRouteConfig(track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25,
                               grid_step=0.1, layers=['F.Cu', 'B.Cu'],
                               layer_costs=[1.0, 1.0], net_clearances={1: float('nan')})
        hops, _, _, _, _, _ = pm.eliminate_redundant_layer_hops(
            [{'net_id': 1, 'new_segments': [s_top, s_b1, s_b2], 'new_vias': [v1, v2]}],
            pcb2, config=cfg2)
        self.assertEqual(hops, 0, 'NaN net clearance must never allow collapsing a hop through a pour (Codex H2)')

if __name__ == '__main__':
    unittest.main()

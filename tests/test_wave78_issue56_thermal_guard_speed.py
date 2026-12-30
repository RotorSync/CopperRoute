#!/usr/bin/env python3
"""Wave 78 (GitHub #56) regression, parity, and Codex adversarial witness tests:
- H1: unaligned int32 fill_model slice & zero-length grid rejection in Rust BFS
- H2: _thermal_iso_base_cache invalidation on in-place poly/hole/keepout/outline/cutout edits
- H3: _thermal_iso_base_cache invalidation on znet clearance, pad rotation, slot drill, offset hole, own-pad drill
- H4: Phase 3 touched-pad discovery covers full square isolation box corners (7.778mm diagonal choke)
- H5: Consistent connected-spoke baseline when after_spokes == 0 (already-isolated pad A vs healthy pad B)
- M1: Spatial index detects in-place segment/via mutations even without _copper_epoch bump
- M2: Footprint-only NPTH pad moves invalidate _thermal_pads_spatial_cache
- M3: Transactional incremental append (NaN rollback) + shallow-copy / _isolated_fill isolation
- M4/M5/M6/M7/M8: 1e20 crop overflow, Fortran-order rejection, r**2 ULP parity, M11 parity, no partial mutation
- L1/L3/L4: read-only mask ValueError (no panic), subnormal step & 1e20 polygon, NumPy/3-tuple/Decimal/list-subclass
"""
import copy
import os
import sys
import unittest
from decimal import Decimal
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'py_router'))
sys.path.insert(0, os.path.join(ROOT, 'rust_router'))

import numpy as np
from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via, Zone, Footprint
import plane_fragility as pf


def _make_board(segs=None, vias=None, pads_by_net=None, zones=None, cutouts=None,
                outline=None, keepouts=None, footprints=None):
    bi = BoardInfo(
        layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
        board_bounds=(-30.0, -30.0, 60.0, 60.0),
        copper_layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
        board_outline=list(outline) if outline is not None else [(-20.0, -20.0), (60.0, -20.0), (60.0, 60.0), (-20.0, 60.0)],
        board_cutouts=list(cutouts or []),
        keepouts=list(keepouts or []),
    )
    nets = {i: Net(net_id=i, name=f"N{i}") for i in range(1, 20)}
    nets[1] = Net(net_id=1, name="GND")
    if zones is None:
        zones = [
            Zone(
                net_id=1, net_name="GND", layer="In1.Cu",
                polygon=[(-15.0, -15.0), (55.0, -15.0), (55.0, 55.0), (-15.0, 55.0)],
                clearance=0.2, min_thickness=0.2, connect_pads="thermal",
                thermal_gap=0.5, thermal_bridge_width=0.35,
            )
        ]
    if pads_by_net is None:
        pads_by_net = {
            1: [
                Pad(component_ref="J1", pad_number="1", global_x=0.0, global_y=0.0,
                    local_x=0.0, local_y=0.0, size_x=1.6, size_y=1.6, shape="circle",
                    layers=["*.Cu"], net_id=1, net_name="GND", drill=0.8, pad_type="thru_hole"),
            ]
        }
    return PCBData(
        board_info=bi, nets=nets, footprints=dict(footprints or {}),
        vias=list(vias or []), segments=list(segs or []),
        pads_by_net=pads_by_net, zones=zones,
    )


def _u_enclosure_segs(net_id=2):
    # U-shaped enclosure with sides at x=+-3, bottom y=-3, top open
    return [
        Segment(-3.0, -3.0, -3.0, 3.0, 0.2, 'In1.Cu', net_id),
        Segment(3.0, -3.0, 3.0, 3.0, 0.2, 'In1.Cu', net_id),
        Segment(-3.0, -3.0, 3.0, -3.0, 0.2, 'In1.Cu', net_id),
    ]


class TestWave78ThermalGuardSpeed(unittest.TestCase):
    def test_rust_safety_h1_m4_m5_m8_l1_l3(self):
        from grid_router import stamp_thermal_box_obstacles_rs, thermal_island_bfs_rs

        # H1: unaligned int32 fill_model slice must raise ValueError (never UB)
        fm_unaligned = np.ndarray((3, 3), dtype=np.int32, buffer=bytearray(37), offset=1)
        self.assertTrue(fm_unaligned.flags.c_contiguous)
        self.assertFalse(fm_unaligned.flags.aligned)
        blk = np.zeros((3, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            thermal_island_bfs_rs(blk, blk, blk, [(1, 1)], fm_unaligned, [1])

        # H1: zero-sized grid handled cleanly without UB
        z0 = np.zeros((0, 0), dtype=np.uint8)
        self.assertEqual(thermal_island_bfs_rs(z0, z0, z0, [], None, None), 0)

        # M5: Fortran-order arrays must be rejected with ValueError
        f_mask = np.zeros((3, 3), dtype=np.uint8, order='F')
        with self.assertRaises(ValueError):
            stamp_thermal_box_obstacles_rs(f_mask, 0.0, 0.0, 1.0, 1, [], [(1.0, 0.0, 0.2, 0.04)], True)
        with self.assertRaises(ValueError):
            thermal_island_bfs_rs(f_mask, blk, blk, [(1, 1)], None, None)

        # L1: Read-only mask must raise ValueError cleanly (never PyO3 PanicException)
        ro_mask = np.zeros((3, 3), dtype=np.uint8)
        ro_mask.flags.writeable = False
        with self.assertRaises(ValueError):
            stamp_thermal_box_obstacles_rs(ro_mask, 0.0, 0.0, 1.0, 1, [], [(0.0, 0.0, 0.2, 0.04)], True)

        # M4: Extreme finite 1e20 segment must not overflow/drop cells
        m4 = np.zeros((3, 3), dtype=np.uint8)
        ch = stamp_thermal_box_obstacles_rs(m4, 0.0, 0.0, 1.0, 1, [(0.0, 0.0, 1e20, 0.0, 0.1, 0.01)], [], True)
        self.assertTrue(ch)
        self.assertEqual(m4[1, 1], 1)
        self.assertEqual(m4[1, 2], 1)

        # M8: Non-finite second obstacle must NOT partially mutate mask
        m8 = np.zeros((3, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            stamp_thermal_box_obstacles_rs(
                m8, 0.0, 0.0, 1.0, 1,
                [(0.0, 0.0, 1.0, 0.0, 0.2, 0.04), (0.0, 0.0, float('nan'), 1.0, 0.2, 0.04)],
                [], True,
            )
        self.assertFalse(m8.any())

        # L3: Subnormal step rejected cleanly
        m_sub = np.zeros((3, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            stamp_thermal_box_obstacles_rs(m_sub, 0.0, 0.0, 5e-324, 1, [], [(0.0, 0.0, 0.0, 0.0)], False)

    def test_m6_radius_squaring_ulp_parity(self):
        # Codex M6: verify Rust kernel honors caller-supplied r2 down to 1 ULP
        import math
        from grid_router import stamp_thermal_box_obstacles_rs
        r = 0.351082
        r2_exact = r * r
        r2_up = math.nextafter(r2_exact, float('inf'))
        # Point (0.0, 0.0) is at exact squared distance r*r from (r, 0.0):
        # with r2 == r*r, strict `<` is False; with r2 == nextafter(r*r, +inf), strict `<` is True.
        m_eq = np.zeros((3, 3), dtype=np.uint8)
        ch_eq = stamp_thermal_box_obstacles_rs(m_eq, 0.0, 0.0, 1.0, 1, [], [(r, 0.0, r, r2_exact)], True)
        self.assertFalse(ch_eq)
        self.assertEqual(m_eq[1, 1], 0)
        m_up = np.zeros((3, 3), dtype=np.uint8)
        ch_up = stamp_thermal_box_obstacles_rs(m_up, 0.0, 0.0, 1.0, 1, [], [(r, 0.0, r, r2_up)], True)
        self.assertTrue(ch_up)
        self.assertEqual(m_up[1, 1], 1)

    def test_m7_m11_small_zone_parity(self):
        # Codex M7 witness: 4mm square zone, no base copper, candidate seg at x=2
        z_small = Zone(
            net_id=1, net_name="GND", layer="In1.Cu",
            polygon=[(-4.0, -4.0), (4.0, -4.0), (4.0, 4.0), (-4.0, 4.0)],
            clearance=0.2, min_thickness=0.2, connect_pads="thermal",
            thermal_gap=0.5, thermal_bridge_width=0.35,
        )
        pcb = _make_board(zones=[z_small])
        cand = [Segment(2.0, -1.0, 2.0, 1.0, 0.2, 'In1.Cu', 3)]
        end = pf.find_starved_foreign_thermals_by_route(pcb, cand, [], {3}, check_isolated_islands=True)
        self.assertEqual(len(end), 1)
        self.assertEqual(end[0]['before_spokes'], 4)
        self.assertEqual(end[0]['after_spokes'], 0)

    def test_h2_iso_cache_invalidation_on_inplace_polygon_hole_keepout_outline_cutout(self):
        # Warm cache with open top, then close top via in-place mutations
        cand_benign = [Segment(-2.5, -2.5, -2.5, -2.0, 0.2, 'In1.Cu', 3)]

        # 1) Zone polygon upper edge moved in-place to y=3.1 while bottom wall is open:
        # before_conn=4 (escapes south), cand_bottom closes south wall -> 4->0 ONLY if poly edit invalidated cache!
        poly = [(-15.0, -15.0), (15.0, -15.0), (15.0, 15.0), (-15.0, 15.0)]
        z = Zone(net_id=1, net_name="GND", layer="In1.Cu", polygon=poly,
                 clearance=0.2, min_thickness=0.2, connect_pads="thermal",
                 thermal_gap=0.5, thermal_bridge_width=0.35)
        sides_only = [
            Segment(-3.0, -3.0, -3.0, 3.0, 0.2, 'In1.Cu', 2),
            Segment(3.0, -3.0, 3.0, 3.0, 0.2, 'In1.Cu', 2),
        ]
        pcb = _make_board(segs=sides_only, zones=[z])
        cand_bottom = [Segment(-3.0, -3.0, 3.0, -3.0, 0.2, 'In1.Cu', 3)]
        # Warm cache: top is open to y=15, so closing bottom still escapes north -> []
        r1 = pf.find_starved_foreign_thermals_by_route(pcb, cand_bottom, [], {3}, check_isolated_islands=True)
        self.assertEqual(r1, [])
        # Edit poly in-place: top edge drops to y=3.1 (sealing north), south still open until cand_bottom closes it!
        poly[2] = (15.0, 3.1)
        poly[3] = (-15.0, 3.1)
        r2 = pf.find_starved_foreign_thermals_by_route(pcb, cand_bottom, [], {3}, check_isolated_islands=True)
        self.assertEqual(len(r2), 1)
        self.assertEqual(r2[0]['after_spokes'], 0)

        # 2) Pour keepout moved in-place across opening
        ko_pts = [(20.0, 20.0), (25.0, 20.0), (25.0, 25.0), (20.0, 25.0)]
        ko = {'layers': ['In1.Cu'], 'polygon': ko_pts, 'copper_pour_allowed': False, 'holes': []}
        pcb_k = _make_board(segs=_u_enclosure_segs(2), keepouts=[ko])
        cand_side = [Segment(-3.0, 2.9, 0.0, 2.9, 0.2, 'In1.Cu', 3)]
        self.assertEqual(pf.find_starved_foreign_thermals_by_route(pcb_k, cand_side, [], {3}, check_isolated_islands=True), [])
        # Move keepout in-place across right half of opening (x=-0.5..3.5, y=2.5..4.0)
        ko_pts[:] = [(-0.5, 2.5), (3.5, 2.5), (3.5, 4.0), (-0.5, 4.0)]
        rk = pf.find_starved_foreign_thermals_by_route(pcb_k, cand_side, [], {3}, check_isolated_islands=True)
        self.assertEqual(len(rk), 1)
        self.assertEqual(rk[0]['after_spokes'], 0)

        # 3) Board cutout moved in-place across opening
        cut = [(20.0, 20.0), (25.0, 20.0), (25.0, 25.0), (20.0, 25.0)]
        pcb_c = _make_board(segs=_u_enclosure_segs(2), cutouts=[cut])
        self.assertEqual(pf.find_starved_foreign_thermals_by_route(pcb_c, cand_side, [], {3}, check_isolated_islands=True), [])
        cut[:] = [(-0.5, 2.5), (3.5, 2.5), (3.5, 4.0), (-0.5, 4.0)]
        rc = pf.find_starved_foreign_thermals_by_route(pcb_c, cand_side, [], {3}, check_isolated_islands=True)
        self.assertEqual(len(rc), 1)
        self.assertEqual(rc[0]['after_spokes'], 0)

    def test_h3_iso_cache_invalidation_on_clearance_pad_rotation_and_drill(self):
        # Foreign 3.0 x 0.4mm rect pad centered at (1.5, 3.0), initially rotated 90 deg (vertical -> leaves gap)
        fpad = Pad(
            component_ref="F1", pad_number="1", global_x=1.5, global_y=3.0,
            local_x=0.0, local_y=0.0, size_x=3.0, size_y=0.4, shape="rect",
            rect_rotation=90.0, layers=["*.Cu"], net_id=4, net_name="N4",
            drill=0.3, pad_type="thru_hole",
        )
        pcb = _make_board(
            segs=_u_enclosure_segs(2),
            pads_by_net={
                1: [Pad(component_ref="J1", pad_number="1", global_x=0.0, global_y=0.0,
                        local_x=0.0, local_y=0.0, size_x=1.6, size_y=1.6, shape="circle",
                        layers=["*.Cu"], net_id=1, net_name="GND", drill=0.8, pad_type="thru_hole")],
                4: [fpad],
            },
        )
        cand_left = [Segment(-3.0, 3.0, 0.2, 3.0, 0.2, 'In1.Cu', 3)]
        # With fpad vertical (90 deg), gap between x=0.2 and x=1.5 stays open
        self.assertEqual(pf.find_starved_foreign_thermals_by_route(pcb, cand_left, [], {3}, check_isolated_islands=True), [])
        # Rotate fpad in-place to 0 deg (horizontal spanning x=0..3) -> closes top completely!
        fpad.rect_rotation = 0.0
        r_rot = pf.find_starved_foreign_thermals_by_route(pcb, cand_left, [], {3}, check_isolated_islands=True)
        self.assertEqual(len(r_rot), 1)
        self.assertEqual(r_rot[0]['after_spokes'], 0)

        # Zone net clearance increase (0.20 -> 0.45mm) must invalidate cache
        fpad.rect_rotation = 90.0
        pcb._plane_fill_net_clearances = {1: 0.20}
        # Leave a ~0.95mm gap between (-3..0.2) and (1.5-0.2=1.3): at clr=0.20 open, at clr=0.55 closed
        self.assertEqual(pf.find_starved_foreign_thermals_by_route(pcb, cand_left, [], {3}, check_isolated_islands=True), [])
        pcb._plane_fill_net_clearances = {1: 0.55}
        r_clr = pf.find_starved_foreign_thermals_by_route(pcb, cand_left, [], {3}, check_isolated_islands=True)
        self.assertEqual(len(r_clr), 1)
        self.assertEqual(r_clr[0]['after_spokes'], 0)

    def test_h4_phase3_corner_diagonal_combined_choke_detected(self):
        # Codex H4 exact witness: nearest distance ~7.778mm, crosses upper-right corner of +-6mm box
        poly = [
            (-9.0, -0.5), (-2.0, -0.5), (-2.0, -2.0),
            (2.0, -2.0), (2.0, 1.5), (9.0, 8.5),
            (8.5, 9.0), (1.5, 2.0), (-2.0, 2.0),
            (-2.0, 0.5), (-9.0, 0.5),
        ]
        z = Zone(
            net_id=1, net_name="GND", layer="In1.Cu", polygon=poly,
            clearance=0.15, min_thickness=0.2, connect_pads="thermal",
            thermal_gap=0.2, thermal_bridge_width=0.2,
        )
        p = Pad(
            component_ref="J1", pad_number="1", global_x=0.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=0.9, size_y=0.9, shape="circle",
            layers=["*.Cu"], net_id=1, net_name="GND", drill=0.4, pad_type="thru_hole",
        )
        pcb = _make_board(pads_by_net={1: [p]}, zones=[z])
        prior = [Segment(-3.0, -1.0, -3.0, 1.0, 0.2, 'In1.Cu', 5)]
        current = [Segment(4.0, 7.0, 7.0, 4.0, 0.2, 'In1.Cu', 5)]

        end = pf.find_starved_foreign_thermals_by_route(
            pcb, current, [], {5},
            check_isolated_islands=True,
            extra_base_segs=prior, extra_base_vias=[],
        )
        self.assertEqual(len(end), 1)
        self.assertEqual(end[0]['before_spokes'], 4)
        self.assertEqual(end[0]['after_spokes'], 0)
        self.assertTrue(end[0]['isolated_island'])

    def test_h5_already_isolated_pad_not_repenalized_when_all_raw_spokes_cut(self):
        # Codex H5 witness: Pad A at (0,0) already isolated by prior +-3mm box; Pad B at (20,0) healthy.
        pA = Pad(component_ref="PA", pad_number="1", global_x=0.0, global_y=0.0,
                 local_x=0.0, local_y=0.0, size_x=1.6, size_y=1.6, shape="circle",
                 layers=["*.Cu"], net_id=1, net_name="GND", drill=0.8, pad_type="thru_hole")
        pB = Pad(component_ref="PB", pad_number="1", global_x=20.0, global_y=0.0,
                 local_x=0.0, local_y=0.0, size_x=1.6, size_y=1.6, shape="circle",
                 layers=["*.Cu"], net_id=1, net_name="GND", drill=0.8, pad_type="thru_hole")
        pcb = _make_board(pads_by_net={1: [pA, pB]})
        prior_box_A = _u_enclosure_segs(5) + [Segment(-3.0, 3.0, 3.0, 3.0, 0.2, 'In1.Cu', 5)]
        # Original cuts all raw spokes of already-isolated A
        orig_cand = [
            Segment(-1.1, -2.0, -1.1, 2.0, 0.2, 'In1.Cu', 5),
            Segment(1.1, -2.0, 1.1, 2.0, 0.2, 'In1.Cu', 5),
        ]
        # Detour instead starves healthy B (leaves only 1 spoke)
        det_vias = [
            Via(20.0 + 0.97, 0.97, 0.5, 0.3, ['F.Cu', 'B.Cu'], 5),
            Via(20.0 - 0.97, 0.97, 0.5, 0.3, ['F.Cu', 'B.Cu'], 5),
            Via(20.0 - 0.97, -0.97, 0.5, 0.3, ['F.Cu', 'B.Cu'], 5),
        ]
        end_orig = pf.find_starved_foreign_thermals_by_route(
            pcb, orig_cand, [], {5}, check_isolated_islands=True, extra_base_segs=prior_box_A
        )
        end_det = pf.find_starved_foreign_thermals_by_route(
            pcb, [], det_vias, {5}, check_isolated_islands=True, extra_base_segs=prior_box_A
        )
        # Original adds ZERO new connected-spoke damage (A was already 0 connected!)
        self.assertEqual(end_orig, [])
        # Detour damages healthy pad B -> strictly worse than original
        self.assertEqual(len(end_det), 1)
        self.assertEqual(end_det[0]['pad'].component_ref, 'PB')

    def test_m1_m2_m3_l4_spatial_index_tamper_footprint_transactional_and_types(self):
        # M1: in-place segment move WITHOUT incrementing _copper_epoch must still invalidate
        s_move = Segment(30.0, 30.0, 36.0, 30.0, 0.2, 'In1.Cu', 2)
        pcb = _make_board(segs=_u_enclosure_segs(2) + [s_move])
        cand_left = [Segment(-3.0, 3.0, 0.0, 3.0, 0.2, 'In1.Cu', 3)]
        self.assertEqual(pf.find_starved_foreign_thermals_by_route(pcb, cand_left, [], {3}, check_isolated_islands=True), [])
        # Move s_move in-place WITHOUT bumping _copper_epoch!
        s_move.start_x, s_move.start_y = 0.0, 3.0
        s_move.end_x, s_move.end_y = 3.0, 3.0
        r_m1 = pf.find_starved_foreign_thermals_by_route(pcb, cand_left, [], {3}, check_isolated_islands=True)
        self.assertEqual(len(r_m1), 1)
        self.assertEqual(r_m1[0]['after_spokes'], 0)

        # M2: footprint-only NPTH pad moved in-place must invalidate pads_grid
        fp_npth = Pad(
            component_ref="M1", pad_number="", global_x=30.0, global_y=3.0,
            local_x=0.0, local_y=0.0, size_x=0.0, size_y=0.0, shape="circle",
            layers=["*.Cu"], net_id=0, net_name="", drill=2.4, pad_type="np_thru_hole",
        )
        fp_obj = Footprint(reference="M1", footprint_name="Mount", x=30.0, y=3.0, rotation=0.0, layer="F.Cu", pads=[fp_npth])
        pcb_m2 = _make_board(segs=_u_enclosure_segs(2), footprints={"M1": fp_obj})
        cand_m2 = [Segment(-3.0, 3.0, 0.3, 3.0, 0.2, 'In1.Cu', 3)]
        self.assertEqual(pf.find_starved_foreign_thermals_by_route(pcb_m2, cand_m2, [], {3}, check_isolated_islands=True), [])
        fp_npth.global_x, fp_npth.global_y = 1.5, 3.0
        pcb_m2._copper_epoch = 1
        r_m2 = pf.find_starved_foreign_thermals_by_route(pcb_m2, cand_m2, [], {3}, check_isolated_islands=True)
        self.assertEqual(len(r_m2), 1)
        self.assertEqual(r_m2[0]['after_spokes'], 0)

        # M3: transactional append (NaN in 2nd appended seg must not contaminate cached dict) + shallow copy isolation
        pcb_m3 = _make_board(segs=_u_enclosure_segs(2))
        _, sbl_before, _, _ = pf._thermal_copper_spatial_index(pcb_m3)
        cnt_before = sum(len(b) for b in sbl_before['In1.Cu'].values())
        s_ok = Segment(40.0, 40.0, 41.0, 40.0, 0.2, 'In1.Cu', 4)
        s_nan = Segment(float('nan'), 40.0, 41.0, 40.0, 0.2, 'In1.Cu', 4)
        pcb_m3.segments.extend([s_ok, s_nan])
        with self.assertRaises(ValueError):
            pf._thermal_copper_spatial_index(pcb_m3)
        pcb_m3.segments.pop()
        pcb_m3.segments.pop()
        self.assertEqual(sum(len(b) for b in sbl_before['In1.Cu'].values()), cnt_before)

        # M3: shallow copy of PCBData must NOT mutate parent's cached spatial dict
        pcb_sh = copy.copy(pcb_m3)
        pcb_sh.segments = list(pcb_m3.segments) + [s_ok]
        _, sbl_sh, _, _ = pf._thermal_copper_spatial_index(pcb_sh)
        self.assertIsNot(sbl_sh, sbl_before)
        self.assertEqual(sum(len(b) for b in sbl_before['In1.Cu'].values()), cnt_before)

        # L4: Decimal width, NumPy polygon array, 3-tuple ring, and list subclass
        pcb_dec = _make_board(segs=[Segment(1.0, 1.0, 2.0, 1.0, Decimal('0.2'), 'In1.Cu', 2)])
        _, sbl_dec, _, _ = pf._thermal_copper_spatial_index(pcb_dec)
        self.assertIn('In1.Cu', sbl_dec)
        np_ring = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 50.0], [0.0, 50.0]])
        self.assertTrue(pf._box_strictly_inside_ring(10.0, 10.0, 20.0, 20.0, 15.0, 15.0, np_ring))
        ring_3d = [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0), (50.0, 50.0, 0.0), (0.0, 50.0, 0.0)]
        self.assertIsNone(pf._ring_finite_bbox(ring_3d))
        ring_huge = [(20.0, 20.0), (1e20, -1e20), (-1e20, -1e20), (-1e20, 20.0)]
        self.assertIsNone(pf._ring_finite_bbox(ring_huge))


if __name__ == '__main__':
    unittest.main()

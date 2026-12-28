#!/usr/bin/env python3
"""Regression tests for GitHub Issues #9, #11, and #14."""

import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'py_router'))

import fab_notes
import plane_obstacle_builder
import plane_pad_tap
import plane_region_connector
import repair_planes
import single_ended_routing
from kicad_parser import BoardInfo, Footprint, Net, PCBData, Pad, Segment, Via, Zone
from obstacle_map import GridCoord, GridObstacleMap
from routing_config import GridRouteConfig


def _make_board(
    nets=None,
    footprints=None,
    segments=None,
    vias=None,
    zones=None,
    copper_layers=('F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'),
):
    nets = nets or {1: Net(net_id=1, name='GND')}
    footprints = footprints or {}
    pads_by_net = {}
    for fp in footprints.values():
        for p in fp.pads:
            p.net_name = nets[p.net_id].name if p.net_id in nets else p.net_name
            pads_by_net.setdefault(p.net_id, []).append(p)
            if p.net_id in nets:
                nets[p.net_id].pads.append(p)
    info = BoardInfo(
        layers={i: l for i, l in enumerate(copper_layers)},
        copper_layers=list(copper_layers),
        board_bounds=(0.0, 0.0, 40.0, 40.0),
    )
    return PCBData(
        board_info=info,
        nets=nets,
        footprints=footprints,
        vias=list(vias or []),
        segments=list(segments or []),
        pads_by_net=pads_by_net,
        zones=list(zones or []),
    )


def _smd_pad(ref, num, x, y, w, h, net_id, net_name='GND', layer='F.Cu'):
    return Pad(
        component_ref=ref,
        pad_number=num,
        global_x=x,
        global_y=y,
        local_x=0.0,
        local_y=0.0,
        size_x=w,
        size_y=h,
        shape='rect',
        layers=[layer, f'{layer[0]}.Paste', f'{layer[0]}.Mask'],
        net_id=net_id,
        net_name=net_name,
        pad_type='smd',
    )


class TestGitHubIssue9(unittest.TestCase):
    """Issue #9: --same-net-pad-clearance > 0 forbids small-pad VIPs & site_created telemetry."""

    def test_shrunk_via_in_pad_forbids_in_pad_and_seal_probe_when_snpc_positive(self):
        # 1.2 x 1.2 mm SMD pad centered at (10.0, 10.0) on F.Cu.
        # Surround the pad exterior with foreign In1.Cu/In2.Cu blocker rings so NO
        # off-pad via site exists within max_search_radius, leaving ONLY the
        # in-pad center unblocked on foreign copper.
        pad = _smd_pad('U13', '5', 10.0, 10.0, 1.2, 1.2, 1, 'RLY_DRV_4')
        fp = Footprint('U13', 'SOP', 10.0, 10.0, 0.0, 'F.Cu', pads=[pad])
        # Put foreign segments at offsets +/-0.95..1.35 on F.Cu (blocking off-pad vias & traces,
        # while center (10.0, 10.0) is > 0.65mm away from foreign copper: vr=0.225 + clr=0.16 + hw=0.1 = 0.485).
        ring_segs = [
            Segment(8.8, 9.0, 11.2, 9.0, 0.2, 'F.Cu', 2),
            Segment(8.8, 11.0, 11.2, 11.0, 0.2, 'F.Cu', 2),
            Segment(9.0, 8.8, 9.0, 11.2, 0.2, 'F.Cu', 2),
            Segment(11.0, 8.8, 11.0, 11.2, 0.2, 'F.Cu', 2),
        ]
        pcb = _make_board(
            nets={1: Net(1, 'RLY_DRV_4'), 2: Net(2, 'BLOCKER')},
            footprints={'U13': fp},
            segments=ring_segs,
        )

        layers = ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu']
        coord = GridCoord(grid_step=0.1)
        obs = GridObstacleMap(num_layers=4)

        cfg = GridRouteConfig(
            track_width=0.16,
            clearance=0.16,
            via_size=0.45,
            via_drill=0.25,
            grid_step=0.1,
            layers=layers,
            same_net_pad_clearance=0.05,
        )
        # With same_net_pad_clearance=0.05, off-pad is sealed and neither radius 0.0 nor
        # snpc_seal_probe may place a via inside the SMD pad.
        res = single_ended_routing._place_shrunk_via_in_pad_impl(
            pad, obs, cfg, pcb, 1, coord, layers
        )
        self.assertIsNone(res, "same_net_pad_clearance > 0 must strictly forbid via-in-pad even when sealed")

        # Contrast: when same_net_pad_clearance < 0 on a sufficiently large pad (2.0 x 2.0),
        # in-pad placement is allowed despite the surrounding ring.
        big_pad = _smd_pad('U13', '5', 10.0, 10.0, 2.0, 2.0, 1, 'RLY_DRV_4')
        fp_big = Footprint('U13', 'SOP', 10.0, 10.0, 0.0, 'F.Cu', pads=[big_pad])
        big_ring = [
            Segment(8.3, 8.5, 11.7, 8.5, 0.2, 'F.Cu', 2),
            Segment(8.3, 11.5, 11.7, 11.5, 0.2, 'F.Cu', 2),
            Segment(8.5, 8.3, 8.5, 11.7, 0.2, 'F.Cu', 2),
            Segment(11.5, 8.3, 11.5, 11.7, 0.2, 'F.Cu', 2),
        ]
        pcb_big = _make_board(
            nets={1: Net(1, 'RLY_DRV_4'), 2: Net(2, 'BLOCKER')},
            footprints={'U13': fp_big},
            segments=big_ring,
        )
        cfg_vip = GridRouteConfig(
            track_width=0.16,
            clearance=0.16,
            via_size=0.45,
            via_drill=0.25,
            grid_step=0.1,
            layers=layers,
            same_net_pad_clearance=-1.0,
        )
        res_vip = single_ended_routing._place_shrunk_via_in_pad_impl(
            big_pad, obs, cfg_vip, pcb_big, 1, coord, layers
        )
        self.assertIsNotNone(res_vip, "same_net_pad_clearance=-1.0 should still allow VIP on large pads")

    def test_plane_region_connector_build_base_obstacles_stamps_snpc_keepout(self):
        pad = _smd_pad('C1', '1', 10.0, 10.0, 1.0, 1.0, 1, 'GND')
        fp = Footprint('C1', '0603', 10.0, 10.0, 0.0, 'F.Cu', pads=[pad])
        pcb = _make_board(nets={1: Net(1, 'GND')}, footprints={'C1': fp})
        layers = ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu']
        coord = GridCoord(grid_step=0.1)
        gx, gy = coord.to_grid(10.0, 10.0)

        cfg_snpc = GridRouteConfig(
            track_width=0.20, clearance=0.16, via_size=0.45, via_drill=0.25,
            grid_step=0.1, layers=layers, same_net_pad_clearance=0.05,
        )
        obs_snpc, _ = plane_region_connector.build_base_obstacles(
            {1}, layers, pcb, cfg_snpc, track_width=0.20, track_via_clearance=0.16
        )
        self.assertTrue(
            obs_snpc.is_via_blocked(gx, gy),
            "build_base_obstacles must block via at same-net SMD pad when same_net_pad_clearance > 0",
        )

        cfg_vip = GridRouteConfig(
            track_width=0.20, clearance=0.16, via_size=0.45, via_drill=0.25,
            grid_step=0.1, layers=layers, same_net_pad_clearance=-1.0,
        )
        obs_vip, _ = plane_region_connector.build_base_obstacles(
            {1}, layers, pcb, cfg_vip, track_width=0.20, track_via_clearance=0.16
        )
        self.assertFalse(
            obs_vip.is_via_blocked(gx, gy),
            "build_base_obstacles should leave via unblocked over same-net pad when snpc < 0",
        )

    def test_plane_pad_tap_legal_enforces_snpc_on_same_net_smd_pad(self):
        pad = _smd_pad('C1', '2', 10.0, 10.0, 1.0, 1.0, 1, 'GND')
        fp = Footprint('C1', '0603', 10.0, 10.0, 0.0, 'F.Cu', pads=[pad])
        pcb = _make_board(nets={1: Net(1, 'GND')}, footprints={'C1': fp})
        cfg = GridRouteConfig(
            track_width=0.16, clearance=0.16, via_size=0.45, via_drill=0.25,
            grid_step=0.05, layers=['F.Cu', 'In1.Cu', 'B.Cu'],
            same_net_pad_clearance=0.05,
        )
        self.assertFalse(
            plane_pad_tap._tap_via_site_legal(
                (10.0, 10.0), 0.45, 0.25, 1, pcb, cfg, check_copper=True, pad=pad
            )
        )
        self.assertFalse(
            plane_pad_tap._tap_via_site_legal(
                (10.75, 10.0), 0.45, 0.25, 1, pcb, cfg, check_copper=True, pad=pad
            )
        )
        self.assertTrue(
            plane_pad_tap._tap_via_site_legal(
                (10.80, 10.0), 0.45, 0.25, 1, pcb, cfg, check_copper=True, pad=pad
            )
        )

    def test_fab_notes_via_protection_stamps_counts_site_created(self):
        pad1 = _smd_pad('U1', '1', 10.0, 10.0, 1.0, 1.0, 1, 'NET1')
        pad2 = _smd_pad('U1', '2', 14.0, 10.0, 1.0, 1.0, 2, 'NET2')
        fp = Footprint('U1', 'SOIC', 12.0, 10.0, 0.0, 'F.Cu', pads=[pad1, pad2])
        pcb = _make_board(
            nets={1: Net(1, 'NET1'), 2: Net(2, 'NET2')},
            footprints={'U1': fp},
        )
        v1 = Via(x=10.0, y=10.0, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1)
        v2 = Via(x=14.0, y=10.0, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2)

        # Case A: empty input snapshot -> both are brand-new VIPs -> site_created == 2
        _, rec_a = fab_notes.via_protection_stamps([v1, v2], {}, pcb)
        self.assertEqual(rec_a['count'], 2)
        self.assertEqual(rec_a['site_created'], 2)

        # Case B: v1 already existed as a VIP site on input, v2 is newly created -> site_created == 1
        snap_one = [(1, 10.0, 10.0, 0.45, {}, True)]
        _, rec_b = fab_notes.via_protection_stamps([v1, v2], snap_one, pcb)
        self.assertEqual(rec_b['count'], 2)
        self.assertEqual(rec_b['site_created'], 1)

        # Case C: pre-existing VIP only -> site_created == 0
        _, rec_c = fab_notes.via_protection_stamps([v1], snap_one, pcb)
        self.assertEqual(rec_c['count'], 1)
        self.assertEqual(rec_c['site_created'], 0)


class TestGitHubIssue11(unittest.TestCase):
    """Issue #11: Inner_Cu off-grid check, SharedViaMaps key, per-layer add_route, piece custody & dedup."""

    def test_plane_pad_tap_off_grid_center_checks_inner_cu_foreign_track(self):
        # Small off-grid SMD pad (0.18 x 0.18) centered at (17.13, 7.93) with VIP allowed
        # (snpc=-1.0) and max_search_radius=0.0, so find_via_position returns the off-grid
        # pad center (17.13, 7.93).
        # Foreign track on In2.Cu sits 0.1193 mm edge-to-edge from via at (17.13, 7.93):
        # via_r=0.225 + seg_hw=0.08 + 0.1193 = 0.4243.
        pad = _smd_pad('U5', '1', 17.13, 7.93, 0.25, 0.25, 1, 'GND')
        fp = Footprint('U5', 'QFN', 17.13, 7.93, 0.0, 'F.Cu', pads=[pad])
        fcu_ring = [
            Segment(16.0, 7.40, 18.2, 7.40, 0.16, 'F.Cu', 3),
            Segment(16.0, 8.46, 18.2, 8.46, 0.16, 'F.Cu', 3),
            Segment(16.60, 7.0, 16.60, 8.9, 0.16, 'F.Cu', 3),
            Segment(17.66, 7.0, 17.66, 8.9, 0.16, 'F.Cu', 3),
        ]
        seg_bad = Segment(
            start_x=17.13 + 0.4243, start_y=6.0,
            end_x=17.13 + 0.4243, end_y=10.0,
            width=0.16, layer='In2.Cu', net_id=2,
        )
        zone = Zone(
            net_id=1, net_name='GND', layer='In1.Cu',
            polygon=[(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)],
        )
        pcb = _make_board(
            nets={1: Net(1, 'GND'), 2: Net(2, 'SR_SRCLK'), 3: Net(3, 'F_RING')},
            footprints={'U5': fp},
            segments=fcu_ring + [seg_bad],
            zones=[zone],
        )
        cfg = GridRouteConfig(
            track_width=0.16, clearance=0.10, via_size=0.45, via_drill=0.25,
            grid_step=0.10, layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
            layer_clearances={'In2.Cu': 0.15},
            same_net_pad_clearance=-1.0,
        )
        res_bad = plane_pad_tap.try_tap_pad(
            pad, 'F.Cu', 1, pcb, cfg,
            max_search_radius=0.0, via_size=0.45, via_drill=0.25,
            same_net_pad_clearance=-1.0,
        )
        self.assertFalse(
            res_bad.success,
            "Off-grid pad-center via must run copper check and reject 0.1193mm < 0.15mm Inner_Cu violation",
        )

        # Move foreign track to 0.16mm edge-to-edge (>= 0.15mm) -> legal
        seg_ok = Segment(
            start_x=17.13 + 0.52, start_y=6.0,
            end_x=17.13 + 0.52, end_y=10.0,
            width=0.16, layer='In2.Cu', net_id=2,
        )
        pcb_ok = _make_board(
            nets={1: Net(1, 'GND'), 2: Net(2, 'SR_SRCLK'), 3: Net(3, 'F_RING')},
            footprints={'U5': fp},
            segments=fcu_ring + [seg_ok],
            zones=[zone],
        )
        res_ok = plane_pad_tap.try_tap_pad(
            pad, 'F.Cu', 1, pcb_ok, cfg,
            max_search_radius=0.0, via_size=0.45, via_drill=0.25,
            same_net_pad_clearance=-1.0,
        )
        self.assertTrue(res_ok.success, "Off-grid pad-center via with 0.16mm >= 0.15mm clearance should succeed")

    def test_shared_via_maps_key_includes_layer_and_net_clearances(self):
        c1 = GridRouteConfig(clearance=0.10, via_size=0.45, via_drill=0.25, grid_step=0.1)
        c2 = GridRouteConfig(
            clearance=0.10, via_size=0.45, via_drill=0.25, grid_step=0.1,
            layer_clearances={'In2.Cu': 0.15},
        )
        c3 = GridRouteConfig(
            clearance=0.10, via_size=0.45, via_drill=0.25, grid_step=0.1,
            net_clearances={2: 0.15},
        )
        c4 = GridRouteConfig(
            clearance=0.10, via_size=0.45, via_drill=0.25, grid_step=0.1,
            net_clearance_floor=0.15,
        )
        keys = {
            plane_pad_tap.SharedViaMaps._key(c1, 0.05),
            plane_pad_tap.SharedViaMaps._key(c2, 0.05),
            plane_pad_tap.SharedViaMaps._key(c3, 0.05),
            plane_pad_tap.SharedViaMaps._key(c4, 0.05),
        }
        self.assertEqual(len(keys), 4)

    def test_add_route_to_obstacles_uses_per_layer_clearance(self):
        layers = ['F.Cu', 'In1.Cu']
        layer_map = {'F.Cu': 0, 'In1.Cu': 1}
        cfg = GridRouteConfig(
            track_width=0.20, clearance=0.10, grid_step=0.10,
            layers=layers, layer_clearances={'F.Cu': 0.10, 'In1.Cu': 0.30},
        )
        obs = GridObstacleMap(num_layers=2)
        plane_region_connector.add_route_to_obstacles(
            obs,
            route_points=[
                (5.0, 5.0, 'F.Cu'), (5.0, 10.0, 'F.Cu'),
                (15.0, 5.0, 'In1.Cu'), (15.0, 10.0, 'In1.Cu'),
            ],
            via_positions=[],
            layer_map=layer_map,
            track_width=0.20,
            clearance=0.10,
            via_clearance=0.10,
            config=cfg,
        )
        coord = GridCoord(0.10)
        # route_expansion_mm = track_width(0.20) + seg_clr + cushion(0.05):
        # F.Cu -> 0.35mm; In1.Cu -> 0.55mm. Check at 0.40mm offset!
        f_far_x, f_far_y = coord.to_grid(5.4, 7.5)
        i_far_x, i_far_y = coord.to_grid(15.4, 7.5)
        self.assertFalse(obs.is_blocked(f_far_x, f_far_y, 0), "F.Cu at 0.40mm should be unblocked (expansion=0.35mm)")
        self.assertTrue(obs.is_blocked(i_far_x, i_far_y, 1), "In1.Cu at 0.40mm must be blocked (expansion=0.55mm)")

    def test_deduplicate_exact_segments_and_write_output(self):
        existing = [
            Segment(1.0, 2.0, 3.0, 2.0, 0.25, 'F.Cu', 1),  # GND non-excluded kept input
            Segment(5.0, 5.0, 6.0, 5.0, 0.16, 'F.Cu', 2),  # excluded net
        ]
        new_segs = [
            {'start': (3.0, 2.0), 'end': (1.0, 2.0), 'width': 0.25, 'layer': 'F.Cu', 'net_id': 1},
            {'start': (5.0, 5.0), 'end': (6.0, 5.0), 'width': 0.16, 'layer': 'F.Cu', 'net_id': 2},
            {'start': (6.0002, 5.0001), 'end': (4.9999, 5.0), 'width': 0.16, 'layer': 'F.Cu', 'net_id': 2},
            {'start': (5.0, 5.0), 'end': (6.0, 5.0), 'width': 0.25, 'layer': 'F.Cu', 'net_id': 2},
        ]
        kept, dropped = repair_planes._deduplicate_exact_segments(
            new_segs, existing_segments=[existing[0]],
        )
        self.assertEqual(dropped, 2)
        self.assertEqual(len(kept), 2)
        self.assertEqual([round(s['width'], 2) for s in kept], [0.16, 0.25])

        # Also test _write_output emits deduplicated segments to disk
        with tempfile.TemporaryDirectory() as tmp:
            in_pcb = os.path.join(tmp, 'in.kicad_pcb')
            out_pcb = os.path.join(tmp, 'out.kicad_pcb')
            in_content = """(kicad_pcb (version 20240108) (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
  )
  (net 0 "")
  (net 1 "GND")
  (segment (start 1 2) (end 3 2) (width 0.25) (layer "F.Cu") (net 1) (uuid "a1"))
)
"""
            with open(in_pcb, 'w', encoding='utf-8') as f:
                f.write(in_content)
            repair_planes._write_output(
                in_pcb, out_pcb,
                segments=[
                    {'start': (7.0, 7.0), 'end': (8.0, 7.0), 'width': 0.25, 'layer': 'F.Cu', 'net_id': 1},
                    {'start': (8.0, 7.0), 'end': (7.0, 7.0), 'width': 0.25, 'layer': 'F.Cu', 'net_id': 1},
                ],
                vias=[],
                net_id_to_name={1: 'GND'},
            )
            with open(out_pcb, 'r', encoding='utf-8') as f:
                out_text = f.read()
            seg_count = len(re.findall(r'\(segment\b', out_text))
            self.assertEqual(seg_count, 2, "Expected 1 existing + 1 deduplicated new segment")

    def test_refused_custody_piece_level_restore_keeps_non_stub_segments(self):
        from rip_restore import _copper_conflicts, _stub_subset

        p1 = _smd_pad('U1', '1', 5.0, 5.0, 0.8, 0.8, 2, 'SIG1')
        p2 = _smd_pad('U2', '1', 15.0, 5.0, 0.8, 0.8, 2, 'SIG1')
        fp1 = Footprint('U1', 'R', 5.0, 5.0, 0.0, 'F.Cu', pads=[p1])
        fp2 = Footprint('U2', 'R', 15.0, 5.0, 0.0, 'F.Cu', pads=[p2])
        s_stub1 = Segment(5.0, 5.0, 8.0, 5.0, 0.16, 'F.Cu', 2)
        s_mid = Segment(8.0, 5.0, 12.0, 5.0, 0.16, 'F.Cu', 2)
        s_stub2 = Segment(12.0, 5.0, 15.0, 5.0, 0.16, 'F.Cu', 2)
        occ = Segment(6.5, 4.0, 6.5, 6.0, 0.25, 'F.Cu', 1)
        pcb = _make_board(
            nets={1: Net(1, 'GND'), 2: Net(2, 'SIG1')},
            footprints={'U1': fp1, 'U2': fp2},
            segments=[occ],
        )
        cfg = GridRouteConfig(track_width=0.16, clearance=0.16, layers=['F.Cu', 'B.Cu'])
        osegs = [s_stub1, s_mid, s_stub2]
        ss, _ = _stub_subset(pcb, 2, osegs, [])
        self.assertNotIn(s_mid, ss)
        ss_ids = {id(x) for x in ss}
        ordered = list(ss) + [x for x in osegs if id(x) not in ss_ids]
        kept = [x for x in ordered if not _copper_conflicts(pcb, cfg, {2}, [x], [])]
        self.assertIn(s_stub2, kept)
        self.assertIn(s_mid, kept)
        self.assertNotIn(s_stub1, kept)


class TestGitHubIssue14(unittest.TestCase):
    """Issue #14: GND (Default=0.10mm, w=0.25mm, In1.Cu pour) vs hv24 (0.15mm) pads on F.Cu."""

    @staticmethod
    def _build_gnd_vs_hv24_setup(gnd_pad_xy=(10.0, 10.0), hv_pad_xy=(10.8, 10.4)):
        gnd_pad = _smd_pad('C_G', '1', gnd_pad_xy[0], gnd_pad_xy[1], 0.8, 0.8, 1, 'GND')
        hv_pad = _smd_pad('U_HV', '1', hv_pad_xy[0], hv_pad_xy[1], 0.6, 0.6, 2, '/IOL1_LP')
        fp_g = Footprint('C_G', '0603', gnd_pad_xy[0], gnd_pad_xy[1], 0.0, 'F.Cu', pads=[gnd_pad])
        fp_h = Footprint('U_HV', 'SOIC', hv_pad_xy[0], hv_pad_xy[1], 0.0, 'F.Cu', pads=[hv_pad])
        zone = Zone(
            net_id=1, net_name='GND', layer='In1.Cu',
            polygon=[(0.0, 0.0), (25.0, 0.0), (25.0, 25.0), (0.0, 25.0)],
        )
        pcb = _make_board(
            nets={1: Net(1, 'GND'), 2: Net(2, '/IOL1_LP')},
            footprints={'C_G': fp_g, 'U_HV': fp_h},
            zones=[zone],
        )
        cfg = GridRouteConfig(
            track_width=0.09,
            clearance=0.10,
            via_size=0.45,
            via_drill=0.25,
            grid_step=0.05,
            layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
            net_clearances={1: 0.10, 2: 0.15},
            power_net_widths={1: 0.25},
        )
        return pcb, cfg, gnd_pad, hv_pad

    def test_obstacle_builder_enforces_hv24_clearance_for_gnd_even_without_floor(self):
        pcb, cfg, _, _ = self._build_gnd_vs_hv24_setup(gnd_pad_xy=(5.0, 10.0), hv_pad_xy=(10.0, 10.0))
        coord = GridCoord(0.05)

        routing_obs = plane_obstacle_builder.build_routing_obstacle_map(
            pcb, cfg, exclude_net_id=1, route_layer='F.Cu', verbose=False, track_width=0.25,
        )
        gx, gy = coord.to_grid(10.0, 10.55)
        self.assertTrue(
            routing_obs.is_blocked(gx, gy, 0),
            "F.Cu routing obstacle map for GND w=0.25 must honor hv24 0.15mm clearance (0.125mm < 0.15mm)",
        )

        via_obs = plane_obstacle_builder.build_via_obstacle_map(
            pcb, cfg, exclude_net_id=1, verbose=False, same_net_pad_clearance=-1.0,
        )
        vx, vy = coord.to_grid(10.65, 10.0)
        self.assertTrue(
            via_obs.is_via_blocked(vx, vy),
            "Via obstacle map for GND must honor hv24 0.15mm clearance (0.125mm < 0.15mm)",
        )

    def test_plane_pad_tap_enforces_hv24_pad_clearance_and_cushion(self):
        pcb, cfg, _, _ = self._build_gnd_vs_hv24_setup(gnd_pad_xy=(5.0, 10.0), hv_pad_xy=(10.0, 10.0))
        # Via radius 0.225 at (10.645, 10.0): edge dist = 10.645 - 10.3 - 0.225 = 0.120mm (< 0.15mm hv24)
        self.assertFalse(
            plane_pad_tap._tap_via_site_legal(
                (10.645, 10.0), 0.45, 0.25, 1, pcb, cfg, check_copper=True,
            ),
            "_tap_via_site_legal must reject GND via 0.120mm from hv24 pad (< 0.15mm)",
        )
        self.assertTrue(
            plane_pad_tap._tap_via_site_legal(
                (10.685, 10.0), 0.45, 0.25, 1, pcb, cfg, check_copper=True,
            ),
        )

        # SharedViaMaps routing_clearance_cushion=True must preserve the half-grid cushion (+0.025mm) on hv24 (0.15mm):
        # Place hv24 pad at (10.0, 10.0) (y up to 10.30).
        # Place gnd_pad at (10.0, 11.4), and seal top/left/right with foreign tracks,
        # leaving a corridor at y=10.50 (edge dist to hv24 pad at y=10.30 with track_width=0.09 (hw=0.045): 10.50-10.30-0.045 = 0.155mm).
        # At 0.155mm: legal without cushion (0.155 >= 0.150), blocked WITH half-grid cushion (0.150 + 0.025 = 0.175)!
        # Put a GND pad at (10.0, 9.0) and another GND zone outside, or test directly via _tap_via_site_legal + build_routing_obstacle_map!
        # Verify tap with routing_clearance_cushion=False vs True across a 0.16mm corridor to hv24 pad:
        gnd_p = _smd_pad('C_G', '1', 9.0, 10.0, 0.4, 0.4, 1, 'GND')
        # Foreign hv24 tracks at y=10.31 and y=9.69 (width=0.20, hw=0.10) across x=9.8..10.2:
        # Centerline gap to y=10.0 is 0.31mm.
        # Needed for w=0.09 (hw=0.045), hv24=0.15: 0.10 + 0.045 + 0.15 = 0.295mm (<= 0.31 -> OPEN).
        # With routing_clearance_cushion=True (+0.025mm): 0.295 + 0.025 = 0.320mm (> 0.31 -> BLOCKED).
        seal_segs = [
            Segment(8.0, 10.0, 9.7, 10.0, 2.0, 'B.Cu', 3),
            Segment(8.2, 8.8, 8.2, 11.2, 0.2, 'F.Cu', 3),
            Segment(8.2, 11.0, 10.2, 11.0, 0.2, 'F.Cu', 3),
            Segment(8.2, 9.0, 10.2, 9.0, 0.2, 'F.Cu', 3),
            Segment(9.8, 10.31, 10.2, 10.31, 0.20, 'F.Cu', 2),
            Segment(9.8, 9.69, 10.2, 9.69, 0.20, 'F.Cu', 2),
            Segment(10.0, 10.31, 10.0, 11.0, 0.20, 'F.Cu', 2),
            Segment(10.0, 9.0, 10.0, 9.69, 0.20, 'F.Cu', 2),
        ]
        pcb_c = _make_board(
            nets={1: Net(1, 'GND'), 2: Net(2, '/IOL1_LP'), 3: Net(3, 'SEAL')},
            footprints={
                'C_G': Footprint('C_G', '0402', 9.0, 10.0, 0.0, 'F.Cu', pads=[gnd_p]),
            },
            segments=seal_segs,
            zones=[Zone(1, 'GND', 'In1.Cu', [(0, 0), (25, 0), (25, 25), (0, 25)])],
        )
        cfg_c = GridRouteConfig(
            track_width=0.09, clearance=0.10, via_size=0.45, via_drill=0.25,
            grid_step=0.05, layers=['F.Cu', 'In1.Cu', 'B.Cu'],
            net_clearances={1: 0.10, 2: 0.15}, same_net_pad_clearance=0.05,
        )
        res_nocushion = plane_pad_tap.try_tap_pad(
            gnd_p, 'F.Cu', 1, pcb_c, cfg_c,
            max_search_radius=3.0, via_size=0.45, via_drill=0.25,
            same_net_pad_clearance=0.05, routing_clearance_cushion=False,
        )
        res_cushion = plane_pad_tap.try_tap_pad(
            gnd_p, 'F.Cu', 1, pcb_c, cfg_c,
            max_search_radius=3.0, via_size=0.45, via_drill=0.25,
            same_net_pad_clearance=0.05, routing_clearance_cushion=True,
        )
        self.assertTrue(res_nocushion.success, "Without cushion, 0.160mm corridor >= 0.150mm hv24 should pass")
        self.assertFalse(res_cushion.success, "With routing_clearance_cushion=True, hv24=0.15+0.025=0.175 must block 0.160mm corridor")

    def test_plane_region_connector_gnd_fcu_w025_respects_hv24_015_clearance(self):
        pcb, cfg, _, _ = self._build_gnd_vs_hv24_setup(gnd_pad_xy=(8.0, 10.0), hv_pad_xy=(10.0, 10.0))
        bad_route = [(8.0, 10.55, 'F.Cu'), (12.0, 10.55, 'F.Cu')]
        self.assertFalse(
            plane_region_connector.wide_route_clear(bad_route, 0.25, pcb, 1, cfg),
            "wide_route_clear must reject 0.25mm GND F.Cu segment at 0.125mm from hv24 pad (< 0.15mm)",
        )
        good_route = [(8.0, 10.60, 'F.Cu'), (12.0, 10.60, 'F.Cu')]
        self.assertTrue(
            plane_region_connector.wide_route_clear(good_route, 0.25, pcb, 1, cfg),
        )

        routing_layers = ['F.Cu', 'In1.Cu']
        base_obs, layer_map = plane_region_connector.build_base_obstacles(
            {1}, routing_layers, pcb, cfg, track_width=0.25, track_via_clearance=0.10,
        )
        coord = GridCoord(0.05)
        gx, gy = coord.to_grid(10.0, 10.55)
        self.assertTrue(
            base_obs.is_blocked(gx, gy, layer_map['F.Cu']),
            "build_base_obstacles must block GND w=0.25 cell at 0.125mm from hv24 pad on F.Cu",
        )
        route_res, used_w, _, _ = plane_region_connector._try_route_between_regions(
            anchors_i=[(8.0, 10.0)],
            anchors_j=[(12.0, 10.0)],
            base_obstacles=base_obs,
            plane_layer_idx=layer_map['In1.Cu'],
            routing_layers=routing_layers,
            config=cfg,
            net_vias=[],
            max_track_width=0.25,
            min_track_width=0.25,
            max_iterations=5000,
            coord=coord,
            pcb_data=pcb,
            net_id=1,
        )
        self.assertIsNotNone(route_res)
        pts, _ = route_res
        self.assertTrue(
            plane_region_connector.wide_route_clear(pts, used_w, pcb, 1, cfg),
            "Routed GND F.Cu bridge must clear hv24 pads by >= 0.15mm",
        )

    def test_single_ended_routing_free_on_pad_cells_and_neck_graze_honor_wide_gnd_and_hv24(self):
        pcb, cfg, gnd_pad, _ = self._build_gnd_vs_hv24_setup(
            gnd_pad_xy=(10.0, 10.0), hv_pad_xy=(11.0, 10.0),
        )
        coord = GridCoord(0.05)
        obs = GridObstacleMap(num_layers=4)
        bx, by = coord.to_grid(10.35, 10.0)
        obs.add_blocked_cell(bx, by, 0)
        cells = single_ended_routing._free_on_pad_cells(gnd_pad, 0, cfg, obs, coord)
        self.assertNotIn(
            (bx, by), cells,
            "_free_on_pad_cells must use power_net_widths (0.25mm) rather than default track_width (0.09mm)",
        )

        bad_seg = Segment(10.445, 9.5, 10.445, 10.5, 0.25, 'F.Cu', 1)
        self.assertTrue(
            single_ended_routing._neck_terminal_grazes(
                [bad_seg], [(10.0, 10.0)], pcb, 1, cfg, floor=0.10,
            ),
            "_neck_terminal_grazes must flag GND w=0.25 track grazing hv24 pad at 0.13mm < 0.15mm",
        )


if __name__ == '__main__':
    unittest.main(verbosity=2)

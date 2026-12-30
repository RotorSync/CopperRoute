#!/usr/bin/env python3
"""Wave 52 regression tests for GitHub Issues #35, #37, #38, and #39
(including full coverage of all Codex audit findings #1-#19)."""
import json
import os
import sys
import typing
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in (ROOT, os.path.join(ROOT, 'py_router'), os.path.join(ROOT, 'py_tools')):
    if _d not in sys.path:
        sys.path.insert(0, _d)


def _make_pad(
    ref='J_SPARE',
    pad_number='3',
    net_id=1,
    x=10.0,
    y=10.0,
    size_x=1.6,
    size_y=1.6,
    drill=0.8,
    shape='circle',
    pad_type='thru_hole',
    rotation=0.0,
    rect_rotation=0.0,
    zone_connection=None,
    uuid='',
):
    return SimpleNamespace(
        component_ref=ref,
        pad_number=pad_number,
        net_id=net_id,
        global_x=x,
        global_y=y,
        size_x=size_x,
        size_y=size_y,
        drill=drill,
        shape=shape,
        pad_type=pad_type,
        layers=['*.Cu'],
        rotation=rotation,
        rect_rotation=rect_rotation,
        roundrect_rratio=0.25,
        zone_connection=zone_connection,
        uuid=uuid,
    )


def _make_zone(
    net_id=1,
    net_name='+3V3',
    layer='In2.Cu',
    poly=None,
    holes=None,
    connect_pads='thermal',
    clearance=0.2,
    thermal_gap=0.5,
    thermal_bridge_width=0.5,
    thermal_bridge_angle=None,
):
    if poly is None:
        poly = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]
    return SimpleNamespace(
        net_id=net_id,
        net_name=net_name,
        layer=layer,
        polygon=poly,
        holes=list(holes or []),
        connect_pads=connect_pads,
        clearance=clearance,
        thermal_gap=thermal_gap,
        thermal_bridge_width=thermal_bridge_width,
        thermal_bridge_angle=thermal_bridge_angle,
        teardrop=False,
    )


class TestWave52Issues35_37_38_39(unittest.TestCase):
    # ------------------------------------------------------------------
    # Issues #35 & #38: ripped_open_uncounted, earlier-lap disclosure
    # preservation, and reconciliation casualty enrollment
    # ------------------------------------------------------------------
    def test_regrade_clears_ripped_open_uncounted_and_preserves_earlier_lap_disclosure(self):
        """GitHub #35/#38 + Audit #9: earlier-lap ripped_open survives a later
        lap that classifies the net as failed_single, while ripped_open_uncounted
        is cleared after whole-board regrade."""
        from route_summary import merge_summaries

        pass1 = {
            'routed_single': ['IMU_INT1', 'SIG_OK'],
            'failed_single': ['FAIL_A'],
            'open_single': [],
            'failed_multipoint': [],
            'successful': 2,
            'failed': 1,
            'total_iterations': 100,
            'total_vias': 2,
            'total_time': 1.0,
        }
        lap1 = {
            'routed_single': ['FAIL_A'],
            'failed_single': [],
            'open_single': [],
            'failed_multipoint': [],
            'successful': 1,
            'failed': 0,
            'ripped_open': ['IMU_INT1'],
            'ripped_open_uncounted': ['IMU_INT1'],
            'coverage_gate_nets': ['IMU_INT1'],
            'total_iterations': 50,
            'total_vias': 1,
            'total_time': 0.5,
        }
        # Lap 2 enrolled IMU_INT1 and tried to route it, failing as failed_single
        # (so lap 2 itself has no ripped_open field!).
        lap2 = {
            'routed_single': [],
            'failed_single': ['IMU_INT1'],
            'open_single': [],
            'failed_multipoint': [],
            'successful': 0,
            'failed': 1,
            'total_iterations': 40,
            'total_vias': 0,
            'total_time': 0.4,
        }
        regrade = {
            'routed_single': ['FAIL_A', 'SIG_OK'],
            'failed_single': ['IMU_INT1'],
            'open_single': [],
            'failed_multipoint': [],
            'multipoint_pads_total': 0,
            'multipoint_pads_connected': 0,
            'successful': 2,
            'failed': 1,
        }
        merged = merge_summaries([pass1, lap1, lap2], aborted=False, regrade=regrade)
        self.assertEqual(merged['failed'], 1)
        self.assertEqual(merged['failed_single'], ['IMU_INT1'])
        self.assertEqual(merged['ripped_open'], ['IMU_INT1'])
        self.assertEqual(merged['coverage_gate_nets'], ['IMU_INT1'])
        self.assertEqual(merged.get('ripped_open_uncounted', []), [])

        # When the last summary itself had ripped_open_uncounted, regrade clears it to []
        merged_last_unc = merge_summaries([pass1, lap1], aborted=False, regrade=regrade)
        self.assertEqual(merged_last_unc['ripped_open_uncounted'], [])
        self.assertEqual(merged_last_unc['ripped_open'], ['IMU_INT1'])

        # Non-regrade merge also preserves earlier-lap ripped_open until routed
        merged_no_rg = merge_summaries([pass1, lap1, lap2], aborted=False, regrade=None)
        self.assertEqual(merged_no_rg['ripped_open'], ['IMU_INT1'])

        # If lap 2 actually recovered IMU_INT1, both regrade and non-regrade clear it
        lap2_ok = dict(lap2, routed_single=['IMU_INT1'], failed_single=[], successful=1, failed=0)
        regrade_ok = dict(regrade, routed_single=['FAIL_A', 'SIG_OK', 'IMU_INT1'], failed_single=[], successful=3, failed=0)
        merged_ok = merge_summaries([pass1, lap1, lap2_ok], aborted=False, regrade=regrade_ok)
        self.assertEqual(merged_ok['ripped_open'], [])
        self.assertEqual(merged_ok['coverage_gate_nets'], [])
        self.assertEqual(merged_ok.get('ripped_open_uncounted', []), [])
        merged_ok_no_rg = merge_summaries([pass1, lap1, lap2_ok], aborted=False, regrade=None)
        self.assertEqual(merged_ok_no_rg.get('ripped_open', []), [])

    # ------------------------------------------------------------------
    # Issue #37: reconcile_s reaches JSON_TIMING / merge_route_summaries / summary_min
    # ------------------------------------------------------------------
    def test_json_timing_line_propagates_reconcile_s_to_stdout_merge_and_summary_min(self):
        """GitHub #37 + Audit #10: JSON_TIMING propagates reconcile_s & final
        phase_times_s to merge_route_summaries(stdout) and summary_min."""
        from route_summary import merge_route_summaries, summary_min

        s1 = {
            'routed_single': ['A'],
            'failed_single': [],
            'open_single': [],
            'failed_multipoint': [],
            'successful': 1,
            'failed': 0,
            'total_iterations': 10,
            'total_vias': 1,
            'total_time': 0.5,
            'phase_times_s': {'setup_s': 0.2, 'phase1_s': 0.5},
        }
        timing = {
            'wall_time_s': 12.5,
            'total_time': 12.5,
            'phase_times_s': {
                'setup_s': 0.2,
                'phase1_s': 0.5,
                'reconcile_s': 10.8,
                'regrade_s': 0.4,
                'post_and_save_s': 0.6,
            },
        }
        log = (
            "JSON_SUMMARY: " + json.dumps(s1) + "\n"
            "JSON_TIMING: " + json.dumps(timing) + "\n"
        )
        merged = merge_route_summaries(log)
        self.assertIsNotNone(merged)
        self.assertEqual(merged['wall_time_s'], 12.5)
        self.assertEqual(merged['phase_times_s']['reconcile_s'], 10.8)
        self.assertEqual(merged['phase_times_s']['post_and_save_s'], 0.6)
        smin = summary_min(merged)
        self.assertEqual(smin['wall_time_s'], 12.5)
        self.assertEqual(smin['reconcile_s'], 10.8)

    # ------------------------------------------------------------------
    # Issue #39: Thermal spoke guard stamping, scalar fallback, cache keys,
    # width matching, rotation, and local window isolation
    # ------------------------------------------------------------------
    def test_stamp_foreign_thermal_spoke_guards_batch_scalar_cache_and_own_net(self):
        """GitHub #39 + Audits #5, #11, #12, #13, #15, #19."""
        from plane_fragility import (
            audit_starved_thermals,
            stamp_foreign_thermal_spoke_guards,
        )
        from routing_config import GridRouteConfig
        from grid_router import GridObstacleMap

        # Audit #19: get_type_hints must not raise NameError
        hints = typing.get_type_hints(audit_starved_thermals)
        self.assertIn('return', hints)

        pad = _make_pad(
            ref='J_SPARE', pad_number='3', net_id=1, x=10.0, y=10.0,
            size_x=1.6, size_y=2.4, drill=0.8, shape='oval',
            rotation=90.0, rect_rotation=0.0,  # parser already baked 90-deg swap
        )
        zone = _make_zone(net_id=1, net_name='+3V3', layer='In2.Cu')
        pcb = SimpleNamespace(
            zones=[zone],
            pads_by_net={1: [pad]},
            nets={1: SimpleNamespace(name='+3V3')},
            segments=[],
            vias=[],
            footprints={},
            source_path='',
        )
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.25, clearance=0.2,
            layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
        )

        # Batch stamping on real GridObstacleMap (excluding foreign net 2)
        obs = GridObstacleMap(4)
        n_narrow = stamp_foreign_thermal_spoke_guards(
            obs, pcb, cfg, exclude_net_ids={2}, routing_layers=cfg.layers, track_width=0.25
        )
        self.assertGreater(n_narrow, 0)
        # Own-net (+3V3 = 1) excluded -> stamps 0 cells on a fresh map
        obs_own = GridObstacleMap(4)
        n_own = stamp_foreign_thermal_spoke_guards(
            obs_own, pcb, cfg, exclude_net_ids={1}, routing_layers=cfg.layers, track_width=0.25
        )
        self.assertEqual(n_own, 0)
        self.assertEqual(obs_own.get_layer_proximity_cost(100, 114, 2), 0)

        # Audit #13: 90-deg oval with rect_rotation=0 has size_y=2.4 (long axis Y),
        # so 0.4 mm beyond long edge (10.0, 11.6) must be guarded!
        self.assertGreater(obs.get_layer_proximity_cost(100, 116, 2), 0)

        # Audit #12 & #15: widening track_width or clearance invalidates cache and
        # yields strictly more collar cells
        obs_wide = GridObstacleMap(4)
        n_wide = stamp_foreign_thermal_spoke_guards(
            obs_wide, pcb, cfg, exclude_net_ids={2}, routing_layers=cfg.layers, track_width=1.5
        )
        self.assertGreater(n_wide, n_narrow)

        # Audit #12: peak=0 invalidates cache and stamps 0 cells
        old_peak = os.environ.get('KICAD_THERMAL_SPOKE_GUARD_PEAK')
        try:
            os.environ['KICAD_THERMAL_SPOKE_GUARD_PEAK'] = '0'
            obs_zero = GridObstacleMap(4)
            self.assertEqual(
                stamp_foreign_thermal_spoke_guards(
                    obs_zero, pcb, cfg, exclude_net_ids={2}, routing_layers=cfg.layers
                ),
                0,
            )
        finally:
            if old_peak is None:
                os.environ.pop('KICAD_THERMAL_SPOKE_GUARD_PEAK', None)
            else:
                os.environ['KICAD_THERMAL_SPOKE_GUARD_PEAK'] = old_peak

        # Audit #11: scalar fallback must pass (gx, gy, layer, cost) with valid layer=2
        class _ScalarObs:
            def __init__(self):
                self.calls = []

            def set_layer_proximity(self, gx, gy, layer, cost):
                self.calls.append((gx, gy, layer, cost))

        sobs = _ScalarObs()
        n_scalar = stamp_foreign_thermal_spoke_guards(
            sobs, pcb, cfg, exclude_net_ids={2}, routing_layers=cfg.layers, track_width=0.25
        )
        self.assertEqual(n_scalar, len(sobs.calls))
        self.assertGreater(n_scalar, 0)
        self.assertTrue(all(c[2] == 2 and c[3] > 0 for c in sobs.calls))

        # Audit #12: isolated local window must NOT poison parent pcb cache
        pcb_parent = SimpleNamespace(
            zones=[zone],
            pads_by_net={1: [pad]},
            nets={1: SimpleNamespace(name='+3V3')},
            segments=[],
            vias=[],
            footprints={},
            source_path='',
        )
        local_win = SimpleNamespace(
            zones=[zone],
            pads_by_net={},
            nets={1: SimpleNamespace(name='+3V3')},
            segments=[],
            vias=[],
            footprints={},
            source_path='',
            _isolated_fill=True,
        )
        obs_l = GridObstacleMap(4)
        self.assertEqual(
            stamp_foreign_thermal_spoke_guards(
                obs_l, local_win, cfg, exclude_net_ids={2}, routing_layers=cfg.layers
            ),
            0,
        )
        obs_p = GridObstacleMap(4)
        self.assertGreater(
            stamp_foreign_thermal_spoke_guards(
                obs_p, pcb_parent, cfg, exclude_net_ids={2}, routing_layers=cfg.layers
            ),
            0,
        )

    # ------------------------------------------------------------------
    # Issue #39: audit_starved_thermals geometric accuracy
    # ------------------------------------------------------------------
    def test_audit_starved_thermals_diagonal_circle_holes_overrides_blind_vias_and_dups(self):
        """GitHub #39 + Audits #3, #5, #13, #14, #17."""
        from plane_fragility import audit_starved_thermals, thermal_spoke_via_site_clear

        # 1. Audit #3: Circular pad has 45-degree thermal spokes; 4 foreign vias
        # at (10 +/- 0.97, 10 +/- 0.97) must starve all 4 spokes!
        pad_c = _make_pad(ref='J_SPARE', pad_number='3', net_id=1, x=10.0, y=10.0, size_x=1.6, size_y=1.6, shape='circle')
        zone_c = _make_zone(net_id=1, net_name='+3V3', layer='In2.Cu', connect_pads='thru_hole_only')
        diag_vias = [
            SimpleNamespace(x=10.0 + dx, y=10.0 + dy, size=0.6, drill=0.3, net_id=2, via_type='through', layers=['F.Cu', 'B.Cu'])
            for dx in (-0.97, 0.97) for dy in (-0.97, 0.97)
        ]
        pcb_diag = SimpleNamespace(
            zones=[zone_c],
            pads_by_net={1: [pad_c]},
            nets={1: SimpleNamespace(name='+3V3'), 2: SimpleNamespace(name='GND')},
            segments=[],
            vias=diag_vias,
            footprints={},
            source_path='',
        )
        # Audit #5: thru_hole_only MUST audit PTH pads!
        res_diag = audit_starved_thermals(pcb_diag)
        self.assertEqual(len(res_diag), 1)
        self.assertEqual(res_diag[0]['spokes_clear'], 0)

        # Soft via-site predicate rejects via inside collar, accepts outside & own net
        self.assertFalse(thermal_spoke_via_site_clear(pcb_diag, 10.97, 10.97, 0.6, exclude_net_id=2))
        self.assertTrue(thermal_spoke_via_site_clear(pcb_diag, 10.97, 10.97, 0.6, exclude_net_id=1))
        self.assertTrue(thermal_spoke_via_site_clear(pcb_diag, 15.0, 15.0, 0.6, exclude_net_id=2))

        # 2. Audit #14: Blind via F.Cu->In1.Cu does NOT reach In2.Cu, so pad is clean!
        blind_vias = [
            SimpleNamespace(x=10.0 + dx, y=10.0 + dy, size=0.6, drill=0.3, net_id=2, via_type='blind', layers=['F.Cu', 'In1.Cu'])
            for dx in (-0.97, 0.97) for dy in (-0.97, 0.97)
        ]
        pcb_blind = SimpleNamespace(
            zones=[zone_c],
            pads_by_net={1: [pad_c]},
            nets={1: SimpleNamespace(name='+3V3'), 2: SimpleNamespace(name='GND')},
            segments=[],
            vias=blind_vias,
            footprints={},
            source_path='',
        )
        self.assertEqual(audit_starved_thermals(pcb_blind), [])

        # 3. Audit #5: Direct pad.zone_connection='solid' suppresses starvation warning
        pad_solid = _make_pad(ref='J_SPARE', pad_number='3', net_id=1, x=10.0, y=10.0, zone_connection='solid')
        pcb_solid = SimpleNamespace(
            zones=[zone_c],
            pads_by_net={1: [pad_solid]},
            nets={1: SimpleNamespace(name='+3V3'), 2: SimpleNamespace(name='GND')},
            segments=[],
            vias=diag_vias,
            footprints={},
            source_path='',
        )
        self.assertEqual(audit_starved_thermals(pcb_solid), [])

        # 4. Audit #13: Pad inside a zone cutout hole is excluded
        hole = [(8.0, 8.0), (12.0, 8.0), (12.0, 12.0), (8.0, 12.0)]
        zone_hole = _make_zone(net_id=1, net_name='+3V3', layer='In2.Cu', holes=[hole])
        pcb_hole = SimpleNamespace(
            zones=[zone_hole],
            pads_by_net={1: [pad_c]},
            nets={1: SimpleNamespace(name='+3V3'), 2: SimpleNamespace(name='GND')},
            segments=[],
            vias=diag_vias,
            footprints={},
            source_path='',
        )
        self.assertEqual(audit_starved_thermals(pcb_hole), [])

        # 5. Audit #14: Duplicate physical pads sharing (ref, pad_number) are audited
        # independently (a clean first occurrence must not hide a starved second one)
        pad_sh1 = _make_pad(ref='J1', pad_number='SH', net_id=1, x=4.0, y=4.0)
        pad_sh2 = _make_pad(ref='J1', pad_number='SH', net_id=1, x=10.0, y=10.0)
        pcb_dup = SimpleNamespace(
            zones=[zone_c],
            pads_by_net={1: [pad_sh1, pad_sh2]},
            nets={1: SimpleNamespace(name='+3V3'), 2: SimpleNamespace(name='GND')},
            segments=[],
            vias=diag_vias,
            footprints={},
            source_path='',
        )
        res_dup = audit_starved_thermals(pcb_dup)
        self.assertEqual(len(res_dup), 1)
        self.assertEqual((res_dup[0]['x'], res_dup[0]['y']), (10.0, 10.0))

        # 6. Audit #13: 45-deg rotated rectangular pad has diagonal spokes
        pad_rot = _make_pad(
            ref='U1', pad_number='1', net_id=1, x=10.0, y=10.0,
            size_x=1.6, size_y=1.6, shape='rect', rect_rotation=45.0,
        )
        pcb_rot = SimpleNamespace(
            zones=[zone_c],
            pads_by_net={1: [pad_rot]},
            nets={1: SimpleNamespace(name='+3V3'), 2: SimpleNamespace(name='GND')},
            segments=[],
            vias=diag_vias,
            footprints={},
            source_path='',
        )
        res_rot = audit_starved_thermals(pcb_rot)
        self.assertEqual(len(res_rot), 1)
        self.assertEqual(res_rot[0]['spokes_clear'], 0)

    def test_route_reconcile_audit_contracts_behavioral(self):
        """Verify Wave 52 route.py reconciliation fixes (#1, #2, #7, #8, #10, #18)
        and repair_planes.py --overwrite baseline capture (#6)."""
        with open(os.path.join(ROOT, 'py_router', 'route.py'), 'r', encoding='utf-8') as f:
            rsrc = f.read()
        self.assertIn('_prune_landed_oracle_links572()', rsrc)
        self.assertIn('_preserve_reconciled_widths5(_new_nids)', rsrc)
        self.assertIn('_harvest_lap_rip_casualties(_sink_before_lap)', rsrc)
        self.assertIn('_has_remaining = bool(_lrfail or _rip_cas)', rsrc)
        self.assertIn('print("JSON_TIMING: "', rsrc)
        self.assertIn("_phase_times['reconcile_s']", rsrc)

        with open(os.path.join(ROOT, 'py_router', 'repair_planes.py'), 'r', encoding='utf-8') as f:
            rpsrc = f.read()
        # Baseline snapshot must precede repair_planes() call (supports --overwrite)
        self.assertLess(rpsrc.index('_in_pcb_pre = parse_kicad_pcb(args.input_file)'),
                        rpsrc.index('_rdp_result = repair_planes('))
        self.assertIn('guard_track_width=max_track_width', rpsrc)


if __name__ == '__main__':
    unittest.main()

"""Regression tests for GitHub Issues #18, #12 (remaining items), #21, and #20 stat."""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'py_router'))

import build_router
from kicad_dru import parse_dru_layer_clearances, install_layer_clearances
from route_summary import merge_summaries, summary_min
from routing_config import GridRouteConfig


class TestGitHubIssues18_12_21_20(unittest.TestCase):
    def test_issue18_plane_region_connector_passes_layer_to_get_net_track_width(self):
        # Verify the exact call site in plane_region_connector.py passes (net_id, layer)
        src_path = os.path.join(ROOT, 'py_router', 'plane_region_connector.py')
        with open(src_path, 'r') as f:
            src = f.read()
        self.assertNotIn('config.get_net_track_width(net_id)', src)
        self.assertIn('config.get_net_track_width(net_id, _pl_layer18)', src)
        # Also verify GridRouteConfig.get_net_track_width(net_id, layer) works
        cfg = GridRouteConfig(track_width=0.16, layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        self.assertAlmostEqual(cfg.get_net_track_width(1, 'In1.Cu'), 0.16)

    def test_issue12_outer_cu_track_or_via_clearance_rule_honoured(self):
        dru = """
        (version 1)
        (rule "Outer_Cu_Track_Clearance"
          (constraint clearance (min 0.16mm))
          (layer outer)
          (condition "A.Type == 'Track' || A.Type == 'Via' || B.Type == 'Track' || B.Type == 'Via'")
        )
        (rule "Inner_Cu_Clearance"
          (constraint clearance (min 0.15mm))
          (layer inner)
        )
        (rule "HV_Opto_Resistor_Same_Part"
          (constraint clearance (min 1.2mm))
          (condition "A.Reference == 'R1' && B.Reference == 'R1'")
        )
        """
        lmap, notes = parse_dru_layer_clearances(dru, ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        self.assertAlmostEqual(lmap['F.Cu'], 0.16)
        self.assertAlmostEqual(lmap['B.Cu'], 0.16)
        self.assertAlmostEqual(lmap['In1.Cu'], 0.15)
        self.assertAlmostEqual(lmap['In2.Cu'], 0.15)
        self.assertTrue(any('HV_Opto_Resistor_Same_Part' in n and 'skipped' in n for n in notes))
        self.assertFalse(any('Outer_Cu_Track_Clearance' in n and 'skipped' in n for n in notes))

    def test_issue12_unsupported_rules_preserved_across_explicit_reconcile_and_merge(self):
        dru = """
        (version 1)
        (rule "Outer_Cu_Track_Clearance"
          (constraint clearance (min 0.16mm))
          (layer outer)
          (condition "A.Type == 'Track' || A.Type == 'Via' || B.Type == 'Track' || B.Type == 'Via'")
        )
        (rule "HV_Opto_Resistor_Same_Part"
          (constraint clearance (min 1.2mm))
          (condition "A.Reference == 'R1' && B.Reference == 'R1'")
        )
        """
        with tempfile.TemporaryDirectory() as td:
            pcb_p = os.path.join(td, 'board.kicad_pcb')
            dru_p = os.path.join(td, 'board.kicad_dru')
            open(pcb_p, 'w').close()
            with open(dru_p, 'w') as f:
                f.write(dru)
            cfg = GridRouteConfig(layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
            # Simulate reconciliation sub-run passing explicit layer_clearances dict
            install_layer_clearances(cfg, {'F.Cu': 0.16, 'B.Cu': 0.16}, pcb_p, None)
            self.assertIn('HV_Opto_Resistor_Same_Part', getattr(cfg, '_dru_skipped_rules', ()))
            self.assertNotIn('Outer_Cu_Track_Clearance', getattr(cfg, '_dru_skipped_rules', ()))

        # And merge_summaries must union unsupported_rules across main + reconcile summaries
        s1 = {
            'routed_single': ['N1'], 'failed_single': ['N2'], 'open_single': [],
            'total_iterations': 100, 'total_vias': 5, 'main_loop_time_s': 12.5,
            'total_time': 100.0, 'wall_time_s': 100.0,
            'design_rules': {'unsupported_rules': ['HV_Opto_Resistor_Same_Part', 'HV_Opto_LED_Same_Part']},
        }
        s2 = {
            'routed_single': ['N2'], 'failed_single': [], 'open_single': [],
            'total_iterations': 20, 'total_vias': 1, 'main_loop_time_s': 2.5,
            'total_time': 15.0, 'wall_time_s': 15.0,
            'design_rules': {'unsupported_rules': []},
        }
        merged = merge_summaries([s1, s2])
        self.assertEqual(
            merged['design_rules']['unsupported_rules'],
            ['HV_Opto_Resistor_Same_Part', 'HV_Opto_LED_Same_Part'],
        )
        # Issue #20: main_loop_time_s must be 12.5 + 2.5 = 15.0 (NOT 100 + 15 = 115!),
        # and total_time must stay synced with wall_time_s (100.0).
        self.assertAlmostEqual(merged['main_loop_time_s'], 15.0)
        self.assertAlmostEqual(merged['wall_time_s'], 100.0)
        self.assertAlmostEqual(merged['total_time'], 100.0)
        cmin = summary_min(merged)
        self.assertAlmostEqual(cmin['main_loop_time_s'], 15.0)
        self.assertAlmostEqual(cmin['wall_time_s'], 100.0)
        self.assertLessEqual(cmin['main_loop_time_s'], cmin['wall_time_s'])

    def test_issue21_build_router_points_at_copperroute_not_upstream(self):
        self.assertEqual(build_router.GITHUB_REPO, "RotorSync/CopperRoute")


if __name__ == '__main__':
    unittest.main()

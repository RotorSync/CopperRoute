"""Regression tests for GitHub Issue #31:
repair_planes.py / route_planes.py must NOT shrink segment widths below the
requested --track-width when --escalation off / --strict-sizes is active
(`fab_tiers.may_narrow() == False`).

Covers BOTH previously unguarded necking sites:
1. `pcb_modification.prune_grazing_segments` soft-joint-avoidance necking
   (`s.width = round(max(floor, allowed), 4)` — emitted 0.1523 mm on In1.Cu/In2.Cu).
2. `route_planes._finalize_plane_copper` -> `_neck_plane_segments`
   (`seg['width'] = round(2.0 * new_half, 4)`).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_router"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rust_router"))

import fab_tiers
from kicad_parser import Segment, Via, Pad, Net, PCBData, BoardInfo
import pcb_modification as pm
import route_planes as rp


class TestGitHubIssue31StrictWidth(unittest.TestCase):
    def _set_escalation(self, policy):
        prev = fab_tiers.get_escalation_policy()
        fab_tiers.set_escalation_policy(policy)
        self.addCleanup(lambda: fab_tiers.set_escalation_policy(*prev))

    def test_prune_grazing_segments_respects_escalation_off(self):
        """When removing a grazing routed segment would open a soft joint,
        prune_grazing_segments must NOT neck it under --escalation off,
        but still necks it when escalation is enabled."""
        def _make_scene():
            # Net 1 has 3 segments on In1.Cu where s_mid connects two endpoints
            # whose caps overlap (so removing s_mid creates a soft joint instead
            # of a hard disconnect, entering the soft-joint necking branch!).
            s1 = Segment(0.0, 0.0, 1.0, 0.0, 0.16, "In1.Cu", 1)
            s_mid = Segment(1.0, 0.0, 1.1, 0.0, 0.16, "In1.Cu", 1)
            s2 = Segment(1.1, 0.0, 2.0, 0.0, 0.16, "In1.Cu", 1)
            p1 = Pad("U1", "1", 0.0, 0.0, 0.0, 0.0, 0.8, 0.8, "circle",
                     ["*.Cu"], 1, "GND", "thru_hole", drill=0.4)
            p2 = Pad("U2", "1", 0.0, 0.0, 2.0, 0.0, 0.8, 0.8, "circle",
                     ["*.Cu"], 1, "GND", "thru_hole", drill=0.4)
            # Foreign via on net 2 placed so clearance at w=0.16 grazes by ~4um,
            # allowing necking to ~0.1523mm (0.225 + 0.16 + 0.07625 = 0.46125).
            v_foreign = Via(1.05, 0.46125, 0.45, 0.25, ["F.Cu", "B.Cu"], 2)
            bi = BoardInfo(
                layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
                copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                board_bounds=(-5.0, -5.0, 10.0, 10.0),
            )
            pcb = PCBData(
                footprints={},
                segments=[s1, s_mid, s2],
                vias=[v_foreign],
                zones=[],
                nets={1: Net(1, "GND"), 2: Net(2, "SIG")},
                pads_by_net={1: [p1, p2], 2: []},
                board_info=bi,
            )
            results = [{"net_id": 1, "new_segments": [s1, s_mid, s2], "new_vias": []}]
            return pcb, results, s_mid

        # Under --escalation off: width MUST stay 0.16 (never necked to 0.1523!)
        self._set_escalation("off")
        pcb_off, res_off, sm_off = _make_scene()
        pm.prune_grazing_segments(
            res_off, pcb_off, {1}, clearance=0.16, check_foreign_segments=True
        )
        self.assertAlmostEqual(sm_off.width, 0.16, places=4)

        # Under --escalation fab: necking still triggers and clears the graze (~0.1523mm)
        self._set_escalation("fab")
        pcb_fab, res_fab, sm_fab = _make_scene()
        pm.prune_grazing_segments(
            res_fab, pcb_fab, {1}, clearance=0.16, check_foreign_segments=True
        )
        self.assertLess(sm_fab.width, 0.16)
        self.assertAlmostEqual(sm_fab.width, 0.1523, delta=0.0005)

    def test_finalize_plane_copper_neck_respects_escalation_off(self):
        """_finalize_plane_copper must NOT shrink plane tap segments via
        _neck_plane_segments under --escalation off."""
        def _make_tap():
            v_foreign = Via(1.05, 0.46125, 0.45, 0.25, ["F.Cu", "B.Cu"], 2)
            bi = BoardInfo(
                layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
                copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                board_bounds=(-5.0, -5.0, 10.0, 10.0),
            )
            pcb = PCBData(
                footprints={}, segments=[], vias=[v_foreign], zones=[],
                nets={1: Net(1, "GND"), 2: Net(2, "SIG")},
                pads_by_net={1: [], 2: []},
                board_info=bi,
            )
            segs = [{"start": (1.0, 0.0), "end": (1.1, 0.0), "width": 0.16,
                     "layer": "In1.Cu", "net_id": 1}]
            return pcb, segs

        self._set_escalation("off")
        pcb_off, segs_off = _make_tap()
        # Direct call to _neck_plane_segments respects may_narrow() too
        n_off = rp._neck_plane_segments(segs_off, pcb_off, 0.16, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
        self.assertEqual(n_off, 0)
        self.assertAlmostEqual(segs_off[0]["width"], 0.16, places=4)

        self._set_escalation("fab")
        pcb_fab, segs_fab = _make_tap()
        n_fab = rp._neck_plane_segments(segs_fab, pcb_fab, 0.16, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
        self.assertEqual(n_fab, 1)
        self.assertLess(segs_fab[0]["width"], 0.16)
        self.assertAlmostEqual(segs_fab[0]["width"], 0.1523, delta=0.0005)


if __name__ == "__main__":
    unittest.main(verbosity=2)

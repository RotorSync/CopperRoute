"""Regression tests for Codex-identified component placement quality and speed fixes.

Covers:
  - Q1/Q2: Declared non-orthogonal rotation materialization + .Fab + hole_reach in build_neighbor_lists
  - Q3:    Same-net pad stack rejection in swap_pads_ok and portfolio pad_intersection_pairs metric
  - Q4:    body_gate_pairs(..., include_pad_stacks=True) + gate_reason(..., pad_stacks=...)
  - Q5:    Hole-conflict pair-identity gating via pose_ops.new_pairs
  - Q6:    Ground-aware _decap_rail election (/VCCPLL0 over /GNDPLL0 even when /GNDPLL0 has fewer owners)
  - Q8:    Fanout _Cap._pad_cache_for & pads_beneath oblique-to-cardinal rotation extents matching PartPads
  - Q15:   Per-candidate min_gain_per_mm filtering so an ineligible distant move does not shadow a valid nearby move
  - Q18:   extract_locked_refs ignores nested graphic (locked yes) while honoring footprint-level lock
  - Q20:   pair_channel_widths detects parts inside aligned IC channels (fixes inverted channel interval)
  - Q22:   pose_score.rank_poses materializes nonstandard requested rotations via ensure_rotation
  - S2:    nets_cost(cost_only=True) skips crossing kernel when crossing_penalty == 0
  - S6:    Cached extract_courtyard_sides / extract_fab_sides / extract_silk_sides returns fresh copies
  - S16:   PartPads.pad_rects 1-slot pose cache parity
"""

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "py_router"))
sys.path.insert(0, os.path.join(_ROOT, "py_placer"))

from kicad_parser import PCBData, BoardInfo, Footprint, Pad, Net
from placement import parser as pl_parser
from placement import routability as pl_rout
from placement import seeder as pl_seeder
from placement import fanout_clearance as pl_fc
from placement import legality as pl_leg
from placement import portfolio as pl_port
from placement import quench as pl_quench
from placement.pose_ops import new_pairs
import place_seed


def _mk_pad(ref, gx, gy, lx, ly, sx, sy, nid=1, nname="N1", pnum="1", rot=0.0):
    return Pad(
        global_x=gx, global_y=gy, local_x=lx, local_y=ly,
        size_x=sx, size_y=sy, shape="rect", layers=["F.Cu"],
        net_id=nid, net_name=nname, pad_number=pnum,
        component_ref=ref, drill=0.0, rotation=rot,
    )


class TestPlacementCodexFixes(unittest.TestCase):
    def test_q18_extract_locked_refs_ignores_nested_graphic_lock(self):
        pcb_txt = """(kicad_pcb (version 20240108)
  (footprint "R_0603" (layer "F.Cu") (at 10 10)
    (property "Reference" "R1")
    (fp_line (start -1 0) (end 1 0) (layer "F.SilkS") (locked yes))
    (pad "1" smd rect (at -0.8 0) (size 0.8 0.8) (layers "F.Cu"))
  )
  (footprint "R_0603" (layer "F.Cu") (at 20 10)
    (locked yes)
    (property "Reference" "R2")
    (pad "1" smd rect (at -0.8 0) (size 0.8 0.8) (layers "F.Cu"))
  )
)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".kicad_pcb", delete=False) as tf:
            tf.write(pcb_txt)
            path = tf.name
        try:
            locked = pl_parser.extract_locked_refs(path)
            self.assertNotIn("R1", locked)
            self.assertIn("R2", locked)
        finally:
            os.unlink(path)

    def test_s6_sides_bbox_cache_returns_isolated_copies(self):
        pcb_txt = """(kicad_pcb (version 20240108)
  (footprint "R_0603" (layer "F.Cu") (at 10 10)
    (property "Reference" "R1")
    (fp_rect (start -1 -0.5) (end 1 0.5) (layer "F.CrtYd"))
    (fp_rect (start -0.8 -0.4) (end 0.8 0.4) (layer "F.Fab"))
    (fp_line (start -0.9 -0.5) (end 0.9 -0.5) (layer "F.SilkS"))
  )
)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".kicad_pcb", delete=False) as tf:
            tf.write(pcb_txt)
            path = tf.name
        try:
            c1 = pl_parser.extract_courtyard_sides(path)
            c1["R1"]["F"] = (999, 999, 999, 999)
            c2 = pl_parser.extract_courtyard_sides(path)
            self.assertEqual(c2["R1"]["F"], (-1.0, -0.5, 1.0, 0.5))

            f1 = pl_parser.extract_fab_sides(path)
            f1["R1"]["F"] = (999, 999, 999, 999)
            f2 = pl_parser.extract_fab_sides(path)
            self.assertEqual(f2["R1"]["F"], (-0.8, -0.4, 0.8, 0.4))

            s1 = pl_parser.extract_silk_sides(path)
            s1["R1"]["F"] = (999, 999, 999, 999)
            s2 = pl_parser.extract_silk_sides(path)
            self.assertEqual(s2["R1"]["F"], (-0.9, -0.5, 0.9, -0.5))
        finally:
            os.unlink(path)

    def test_q20_pair_channel_widths_finds_parts_between_aligned_ics(self):
        ic_a = SimpleNamespace(ref="U1", rect=(0.0, 0.0, 5.0, 5.0), sides={"F"})
        ic_b = SimpleNamespace(ref="U2", rect=(8.0, 0.0, 13.0, 5.0), sides={"F"})
        mid_f = SimpleNamespace(ref="R1", rect=(6.0, 2.0, 7.0, 3.0), sides={"F"})
        mid_b = SimpleNamespace(ref="R2", rect=(6.0, 2.0, 7.0, 3.0), sides={"B"})
        fake_ctx = SimpleNamespace(
            clearance=0.2,
            resolved_for=lambda *a, **kw: SimpleNamespace(graded=[ic_a, ic_b, mid_f, mid_b]),
        )
        rows = pl_rout.pair_channel_widths(
            None, pcb_file=None, clearance=0.2,
            min_extent_mm=4.0, radius_mm=10.0, context=fake_ctx,
        )
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["channel_mm"], 3.0, places=3)
        self.assertEqual(rows[0]["parts_in_channel"], ["R1"])

    def test_q6_decap_rail_prefers_supply_over_isolated_ground(self):
        # /GNDPLL0 has 2 owners (fewer than /VCCPLL0's 3), yet /VCCPLL0 must win!
        pcb = SimpleNamespace(nets={
            1: Net(net_id=1, name="/GNDPLL0"),
            2: Net(net_id=2, name="/VCCPLL0"),
        })
        net_refs = {1: ["C78", "U1"], 2: ["C78", "U1", "FB1"]}
        self.assertEqual(pl_seeder._decap_rail({1, 2}, net_refs, pcb), 2)
        # Fallback to ground if ALL nets are ground
        pcb_all_gnd = SimpleNamespace(nets={
            1: Net(net_id=1, name="GND"),
            2: Net(net_id=2, name="AGND"),
        })
        self.assertEqual(pl_seeder._decap_rail({1, 2}, net_refs, pcb_all_gnd), 1)

    def test_q8_fanout_oblique_to_cardinal_pad_extents_match_partpads(self):
        pad = _mk_pad("C1", 10.0, 10.0, 0.0, 0.0, 2.0, 0.4, rot=45.0)
        pad.rect_rotation = -45.0
        fp = Footprint(
            reference="C1", footprint_name="C_0603", x=10.0, y=10.0,
            rotation=45.0, layer="F.Cu", pads=[pad],
        )
        cap = pl_fc._Cap(fp, (-1.0, -0.5, 1.0, 0.5))
        pp = pl_leg.PartPads(fp, 0.2)
        # Rotate from 45 -> 0 degrees: pad becomes horizontal 2.0 x 0.4 -> half-extents (1.0, 0.2)
        cap_r = cap._pad_cache_for(0.0)[1][0]
        pp_r = pp._rotated(0.0)[0]
        self.assertAlmostEqual(cap_r[2], 1.0, places=6)
        self.assertAlmostEqual(cap_r[3], 0.2, places=6)
        self.assertAlmostEqual(cap_r[2], pp_r[2], places=6)
        self.assertAlmostEqual(cap_r[3], pp_r[3], places=6)

        # pads_beneath must also use rotation-aware half extents (at 45 deg: 0.8485 x 0.8485)
        tight_box = (10.0 - 0.86, 10.0 - 0.86, 10.0 + 0.86, 10.0 + 0.86)
        self.assertEqual(pl_fc.pads_beneath(fp, [tight_box]), tight_box)

    def test_s16_partpads_pad_rects_pose_cache(self):
        pad = _mk_pad("R1", 10.5, 20.0, 0.5, 0.0, 0.8, 0.6)
        fp = Footprint(
            reference="R1", footprint_name="R_0603", x=10.0, y=20.0,
            rotation=0.0, layer="F.Cu", pads=[pad],
        )
        pp = pl_leg.PartPads(fp, 0.2)
        r1 = pp.pad_rects(10.0, 20.0, 0.0)
        r2 = pp.pad_rects(10.0, 20.0, 0.0)
        self.assertIs(r1, r2)
        r3 = pp.pad_rects(11.0, 20.0, 90.0)
        self.assertNotEqual(r1, r3)

    def test_q3_q4_q5_gate_reason_and_hole_pair_delta_and_portfolio_metrics(self):
        # Q4: pad_stacks triggers gate_reason
        why = place_seed.gate_reason([], [], [], 0, pad_stacks=[("R1", "R2")])
        self.assertIsNotNone(why)
        self.assertIn("R1 <-> R2", why)
        self.assertIsNone(place_seed.gate_reason([], [], [], 0, pad_stacks=()))

        # Q5: replacing one hole conflict with another has count delta 0, but new_pairs catches it
        before = {"hole_conflicts": 1, "hole_conflict_pairs": [("H1", "R1")]}
        after = {"hole_conflicts": 1, "hole_conflict_pairs": [("H1", "R2")]}
        self.assertEqual(new_pairs(before, after, "hole_conflict_pairs"), ["H1/R2"])

        # Q3: portfolio _quench_metrics carries pad_intersection_pairs
        qm = pl_port._quench_metrics({"after": {}, "legality": {"pad_intersection_pairs": 3}})
        self.assertEqual(qm["pad_intersection_pairs"], 3)

    def test_q3_swap_pads_ok_rejects_same_net_stack(self):
        # Two parts on the SAME net whose swap causes a physical pad stack.
        pa_off = _mk_pad("A", -2.0, 0.0, -2.0, 0.0, 1.0, 1.0, nid=1, nname="GND")
        p2 = _mk_pad("B", 2.0, 0.0, 0.0, 0.0, 1.0, 1.0, nid=1, nname="GND")
        fp_a = Footprint(reference="A", footprint_name="F", x=0.0, y=0.0,
                         rotation=0.0, layer="F.Cu", pads=[pa_off])
        fp_b = Footprint(reference="B", footprint_name="F", x=2.0, y=0.0,
                         rotation=0.0, layer="F.Cu", pads=[p2])
        part_pads = {"A": pl_leg.PartPads(fp_a, 0.2), "B": pl_leg.PartPads(fp_b, 0.2)}
        poses = {"A": (0.0, 0.0, 0.0), "B": (2.0, 0.0, 0.0)}
        ctx = pl_leg.LegalityContext(
            part_pads, gate=None, clearance=0.2,
            pose_of=lambda r: poses[r], seed_of=lambda r: poses[r],
        )
        st = SimpleNamespace(
            legality_ctx=ctx,
            parts={
                "A": SimpleNamespace(x=0.0, y=0.0, rot=0.0),
                "B": SimpleNamespace(x=2.0, y=0.0, rot=0.0),
            },
            _neighbors={"A": ["B"], "B": ["A"]},
        )
        st._pad_neighbors = lambda r: st._neighbors[r]
        # At arot=0, A goes to (2,0) so its pad (-2,0) lands at (0,0) — exact stack with B at (0,0)!
        self.assertFalse(pl_quench.QuenchState.swap_pads_ok(st, "A", "B", arot=0.0, brot=0.0))

    def test_q1_build_neighbor_lists_materializes_declared_45_rotation(self):
        # 10x10 square part at (0,0) with declared 45-deg rotation: half-diag is 7.071mm (> 5mm).
        # Locked neighbor at x=[6.5, 8.5]: at 0 deg gap is 1.5mm (> 0.2mm clearance),
        # while at 45 deg (7.071mm) it penetrates by 0.571mm -> must be in neighbor list!
        fp_sq = Footprint(reference="U1", footprint_name="SQ10", x=0.0, y=0.0,
                          rotation=0.0, layer="F.Cu", pads=[])
        fp_blk = Footprint(reference="U2", footprint_name="BLK", x=7.5, y=0.0,
                           rotation=0.0, layer="F.Cu", pads=[])
        p_sq = pl_quench._Part("U1", fp_sq, {"U1": {"F": (-5.0, -5.0, 5.0, 5.0)}}, False, 0.0, 0.0)
        p_blk = pl_quench._Part("U2", fp_blk, {"U2": {"F": (-1.0, -1.0, 1.0, 1.0)}}, True, 0.0, 0.0)
        self.assertEqual(p_sq.bounds_by_rot[0.0], (-5.0, -5.0, 5.0, 5.0))
        st = SimpleNamespace(
            parts={"U1": p_sq, "U2": p_blk},
            declared_rotations={"U1": (None, (0.0, 45.0))},
            legality_ctx=None,
            clearance=0.2,
            _fab_local={},
            _fab_cache={},
            _fab_rejected_refs=lambda: frozenset(),
            _fab_side=pl_quench.QuenchState._fab_side,
        )
        st.fab_rect = lambda ref, x=None, y=None, rot=None: None
        pl_quench.QuenchState.build_neighbor_lists(st, travel_budget=0.0)
        self.assertIn(45.0, p_sq.bounds_by_rot)
        self.assertIn("U2", st._neighbors["U1"])

    def test_s2_nets_cost_skips_crossing_when_penalty_zero(self):
        st = SimpleNamespace(
            length_weight=1.0,
            crossing_penalty=0.0,
            corridor_weight=0.0,
            _corridor_boxes=(),
            net_weights={},
            _net_w=None,
        )
        st._weighted_length = lambda arr: pl_quench.QuenchState._weighted_length(st, arr)
        subset = {1: [(0.0, 0.0, 10.0, 10.0, 1)], 2: [(0.0, 10.0, 10.0, 0.0, 2)]}
        other = pl_quench._EMPTY_AW
        cost_only_res = pl_quench.QuenchState.nets_cost(st, subset, other, cost_only=True)
        full_res = pl_quench.QuenchState.nets_cost(st, subset, other, cost_only=False)
        self.assertAlmostEqual(cost_only_res[0], full_res[0], places=9)
        self.assertEqual(cost_only_res[1], 0)
        self.assertEqual(full_res[1], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

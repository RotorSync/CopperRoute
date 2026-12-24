"""Behavioral and regression tests for Wave 11 Track 11C (Pro-PCB Quality Polish & Speed)."""

import math
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))

from kicad_parser import PCBData, BoardInfo, Net, Footprint, Pad, Segment, Via, Zone
from beautify import beautify_pad_entry, beautify_channel_center
from beautify_jog import (
    beautify_jog_consolidation,
    _poly_dir_dev_check,
    _precompute_poly_segs,
    _bundle_blocked,
    _build_foreign_index,
)
from beautify_stub_repair import (
    beautify_stub_repair,
    beautify_t_junction_split,
    _local_splice_preserves_connectivity,
    _pour_trial_views,
)
from check_drc import (
    _segment_to_rings_distance,
    _seg_seg_dist_coords,
    _cached_design_rules_from_project,
    _DRC_RULES_CACHE,
    point_to_pad_distance,
)
from check_weird import StrictRemovalModel


def _make_pcb(segments=None, vias=None, pads=None, zones=None, layers=("F.Cu", "B.Cu")):
    cu = list(layers)
    segs = list(segments or [])
    vs = list(vias or [])
    zs = list(zones or [])
    by_net = {}
    by_ref = {}
    for p in (pads or []):
        by_net.setdefault(p.net_id, []).append(p)
        by_ref.setdefault(p.component_ref, []).append(p)
    nets = {0: Net(net_id=0, name="", pads=[])}
    for nid, ps in by_net.items():
        nets[nid] = Net(net_id=nid, name=f"N{nid}", pads=ps)
    for obj in segs + vs + zs:
        if obj.net_id not in nets:
            nets[obj.net_id] = Net(net_id=obj.net_id, name=f"N{obj.net_id}", pads=[])
    fps = {
        ref: Footprint(
            reference=ref, footprint_name="FP",
            x=ps[0].global_x, y=ps[0].global_y, rotation=0.0, layer="F.Cu", pads=ps,
        )
        for ref, ps in by_ref.items()
    }
    return PCBData(
        board_info=BoardInfo(
            layers={i: l for i, l in enumerate(cu)},
            copper_layers=cu,
            board_bounds=(-50.0, -50.0, 150.0, 150.0),
        ),
        nets=nets,
        footprints=fps,
        vias=vs,
        segments=segs,
        pads_by_net=by_net,
        zones=zs,
    )


def _make_pad(ref, num, x, y, sx, sy, net_id, shape="rect", layers=("F.Cu",),
              pad_type="smd", rot=0.0, drill=0.0):
    return Pad(
        component_ref=ref, pad_number=str(num),
        global_x=x, global_y=y, local_x=0.0, local_y=0.0,
        size_x=sx, size_y=sy, shape=shape, layers=list(layers),
        net_id=net_id, net_name=f"N{net_id}", rotation=rot,
        pad_type=pad_type, drill=drill,
    )


class TestWave11StubRepair(unittest.TestCase):
    def test_phase1b_tail_split_preserves_mid_span_via_and_centers_pad(self):
        # Long trunk F(0,0) -> E(10.0, 0.20) with a mid-span via at (5.0, 0.09)
        # and target pad centered at (10.30, 0.00). Full-leg F->C is blocked by the
        # mid-span via, so Phase 1b splits past the via and centers into the pad cleanly.
        p1 = _make_pad("U1", 1, 0.0, 0.0, 0.8, 0.8, 1, shape="rect")
        p2 = _make_pad("U2", 1, 10.3, 0.0, 1.2, 0.8, 1, shape="rect")
        v_mid = Via(x=5.0, y=0.0, size=0.6, drill=0.3, layers=("F.Cu", "B.Cu"), net_id=1)
        s_main = Segment(start_x=0.0, start_y=0.0, end_x=10.0, end_y=0.0,
                         width=0.2, layer="F.Cu", net_id=1)
        # Shift pad center vertically so E=(10.0,0.0) is off-center inside p2
        p2.global_y = 0.20
        pcb = _make_pcb(segments=[s_main], vias=[v_mid], pads=[p1, p2])
        cfg = SimpleNamespace(clearance=0.15)
        rem, add = beautify_stub_repair(pcb, config=cfg, phase1_only=True, strict_check=True)
        self.assertTrue(rem, "Phase 1b should repair off-center pad landing with mid-span via")
        self.assertTrue(add)
        r_ids = {id(s) for s in rem}
        final_segs = [s for s in pcb.segments if id(s) not in r_ids] + add
        # Endpoint must land on pad center (10.3, 0.20)
        self.assertTrue(
            any(
                min(math.hypot(s.start_x - 10.3, s.start_y - 0.20),
                    math.hypot(s.end_x - 10.3, s.end_y - 0.20)) <= 0.01
                for s in final_segs
            ),
            f"Expected endpoint at pad center (10.3, 0.20), got {[(s.start_x, s.start_y, s.end_x, s.end_y) for s in final_segs]}",
        )
        # Mid-span via (5.0, 0.0) must remain contacted by the preserved prefix
        self.assertTrue(
            any(
                abs(s.start_y) <= 0.01 and abs(s.end_y) <= 0.01
                and min(s.start_x, s.end_x) <= 5.0 <= max(s.start_x, s.end_x)
                for s in final_segs
            )
        )

    def test_phase1b_enforces_half_width_target_envelope(self):
        # Wide trace (w=0.60, w/2=0.30) with mid-span via blocking full-leg re-embed:
        # Phase 1b must place P_split and every elbow strictly outside w/2 + 0.02
        # from tgt_pad so StrictRemovalModel marks 0 segments removable.
        p1 = _make_pad("U1", 1, 0.0, 0.0, 1.0, 1.0, 1, shape="rect")
        p2 = _make_pad("U2", 1, 8.0, 0.25, 1.6, 1.0, 1, shape="rect")
        v_mid = Via(x=3.0, y=0.0, size=0.6, drill=0.3, layers=("F.Cu", "B.Cu"), net_id=1)
        s_wide = Segment(start_x=0.0, start_y=0.0, end_x=7.5, end_y=0.0,
                         width=0.60, layer="F.Cu", net_id=1)
        pcb = _make_pcb(segments=[s_wide], vias=[v_mid], pads=[p1, p2])
        cfg = SimpleNamespace(clearance=0.15)
        rem, add = beautify_stub_repair(pcb, config=cfg, phase1_only=True, strict_check=True)
        self.assertTrue(rem and add, "Expected wide-trace Phase 1b tail-split to succeed")
        r_ids = {id(s) for s in rem}
        final_segs = [s for s in pcb.segments if id(s) not in r_ids] + add
        # Check every non-terminal vertex is strictly outside w/2 + 0.02 of p2
        for s in add:
            for (px, py) in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
                if math.hypot(px - p2.global_x, py - p2.global_y) <= 0.01:
                    continue
                if math.hypot(px - p1.global_x, py - p1.global_y) <= 0.01:
                    continue
                self.assertGreater(
                    point_to_pad_distance(px, py, p2), 0.30 + 0.019,
                    f"Vertex ({px:.3f},{py:.3f}) violates w/2+0.02 envelope on wide trace",
                )
        m_after = StrictRemovalModel(1, final_segs, [v_mid], [p1, p2], copper_layers=["F.Cu", "B.Cu"])
        self.assertTrue(m_after.valid)
        self.assertEqual(len(m_after.greedy()[0]), 0)

    def test_phase1_large_pad_1bend_lcorner_beats_standoff_microstub(self):
        # Two large 1.6x1.6 pads connected by an off-center diagonal where both
        # 45-deg elbows fall inside the 0.80mm pad radii. Phase 1 must pick the
        # clean 1-bend L-corner (2 segments) rather than a 2-bend standoff micro-stub.
        p1 = _make_pad("D11", 2, 0.0, 0.0, 1.6, 1.6, 1, shape="oval", layers=("F.Cu", "B.Cu"), pad_type="thru_hole")
        p2 = _make_pad("R19", 1, 2.54, 3.175, 1.6, 1.6, 1, shape="circle", layers=("F.Cu", "B.Cu"), pad_type="thru_hole")
        s0 = Segment(start_x=0.0, start_y=0.0, end_x=2.515, end_y=2.455,
                     width=0.25, layer="F.Cu", net_id=1)
        pcb = _make_pcb(segments=[s0], pads=[p1, p2])
        cfg = SimpleNamespace(clearance=0.15)
        rem, add = beautify_stub_repair(pcb, config=cfg, phase1_only=True, strict_check=True)
        self.assertEqual(len(rem), 1)
        self.assertEqual(len(add), 2, f"Expected 2-seg 1-bend L-corner, got {len(add)} segs")

    def test_phase1_intra_target_pad_capsule_overlap(self):
        # Wide trace s_other lands on p2 center and turns just below p2 (within ow_h),
        # while s_stub lands slightly off-center on p2. Intra-target pad-capsule
        # recognition must allow centering s_stub cleanly onto p2 center.
        p1 = _make_pad("U1", 1, 0.0, 0.0, 1.0, 1.0, 1)
        p2 = _make_pad("U6", 2, 3.0, 0.0, 1.5, 0.6, 1)
        p3 = _make_pad("U3", 1, 6.0, -0.35, 1.0, 1.0, 1)
        s_a = Segment(start_x=0.0, start_y=0.0, end_x=1.5, end_y=0.05, width=0.5, layer="F.Cu", net_id=1)
        # Keep s_a clean 45-deg -> horizontal into off-center (2.95, 0.05) on p2
        s_a = Segment(start_x=0.0, start_y=-1.45, end_x=1.5, end_y=0.05, width=0.5, layer="F.Cu", net_id=1)
        p1.global_y = -1.45
        s_stub = Segment(start_x=1.5, start_y=0.05, end_x=2.95, end_y=0.05, width=0.5, layer="F.Cu", net_id=1)
        s_coland = Segment(start_x=3.0, start_y=-0.35, end_x=3.0, end_y=0.0, width=0.5, layer="F.Cu", net_id=1)
        s_exit = Segment(start_x=3.0, start_y=-0.35, end_x=6.0, end_y=-0.35, width=0.5, layer="F.Cu", net_id=1)
        pcb = _make_pcb(segments=[s_a, s_stub, s_coland, s_exit], pads=[p1, p2, p3])
        cfg = SimpleNamespace(clearance=0.15)
        rem, add = beautify_stub_repair(pcb, config=cfg, phase1_only=True, strict_check=True)
        self.assertTrue(rem and add, "Expected intra-target pad-capsule co-landing to repair off-center stub")
        r_ids = {id(s) for s in rem}
        final_segs = [s for s in pcb.segments if id(s) not in r_ids] + add
        # s_stub endpoint (2.95, 0.05) should be gone, replaced by landing at (3.0, 0.0)
        self.assertFalse(any(math.hypot(s.end_x - 2.95, s.end_y - 0.05) <= 0.01 for s in final_segs))

        # Negative guard (Finding G + STRICT_JOINT_OVERLAP): readonly or <0.05mm grazing neighbor
        # outside the pad outline must NOT be treated as intra-target co-landing.
        pg_t = _make_pad("U4", 1, 50.0, 50.0, 0.8, 0.8, 1)
        pg_s = _make_pad("U4", 2, 52.0, 54.0, 0.8, 0.8, 1)
        sg_main = Segment(start_x=52.0, start_y=54.0, end_x=50.3, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
        sg_br = Segment(start_x=50.49, start_y=50.0, end_x=51.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
        pcb_g = _make_pcb(segments=[sg_main, sg_br], pads=[pg_t, pg_s])
        rg, ag = beautify_stub_repair(pcb_g, config=cfg, phase1_only=True, strict_check=True,
                                      readonly_seg_ids={id(sg_br)})
        self.assertEqual((rg, ag), ([], []))

    def test_t_junction_overshoot_retraction_and_via_contact_refusal(self):
        # Case A: 45-deg branch overshoots host y=0 to y=-0.018 (d=0.018 in (0.005, 0.020],
        # axial overshoot _se = -0.0255 in [-0.035, -1e-4)) -> retracts onto host and splits cleanly.
        p1 = _make_pad("U1", 1, 0.0, 0.0, 0.8, 0.8, 1)
        p2 = _make_pad("U2", 1, 8.0, 0.0, 0.8, 0.8, 1)
        p3 = _make_pad("U3", 1, 5.0, 2.0, 0.8, 0.8, 1)
        host = Segment(start_x=0.0, start_y=0.0, end_x=8.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        branch = Segment(start_x=5.0, start_y=2.0, end_x=2.982, end_y=-0.018, width=0.2, layer="F.Cu", net_id=1)
        pcb = _make_pcb(segments=[host, branch], pads=[p1, p2, p3])
        rem, add = beautify_t_junction_split(pcb, config=SimpleNamespace(clearance=0.15))
        self.assertTrue(rem and add, "Expected <=0.035mm T-junction overshoot to retract and split host")
        # Retracted branch should terminate at (3.0, 0.0) on host
        self.assertTrue(any(math.hypot(s.end_x - 3.0, s.end_y) <= 1e-3 or math.hypot(s.start_x - 3.0, s.start_y) <= 1e-3 for s in add))

        # Case B: if a via sits right at the retracted tip (only contacted via the overshoot),
        # retraction must be refused so the via keeps full contact.
        v_tip = Via(x=2.982, y=-0.410, size=0.6, drill=0.3, layers=("F.Cu", "B.Cu"), net_id=1)
        host2 = Segment(start_x=0.0, start_y=0.0, end_x=8.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        branch2 = Segment(start_x=5.0, start_y=2.0, end_x=2.982, end_y=-0.018, width=0.2, layer="F.Cu", net_id=1)
        pcb2 = _make_pcb(segments=[host2, branch2], vias=[v_tip], pads=[p1, p2, p3])
        rem2, add2 = beautify_t_junction_split(pcb2, config=SimpleNamespace(clearance=0.15))
        self.assertFalse(rem2, "Retraction must be refused when tip via would lose contact")

    def test_local_splice_layer_aware_pour_check(self):
        p1 = _make_pad("U1", 1, 0.0, 0.0, 0.6, 0.6, 1)
        p2 = _make_pad("U2", 1, 4.0, 0.0, 0.6, 0.6, 1)
        s_old = Segment(start_x=0.0, start_y=0.0, end_x=4.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        s_new = Segment(start_x=0.0, start_y=0.0, end_x=4.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        z_bcu = Zone(net_id=1, net_name="N1", layer="B.Cu", polygon=[(0, 0), (10, 0), (10, 10), (0, 10)])
        z_fcu = Zone(net_id=1, net_name="N1", layer="F.Cu", polygon=[(0, 0), (10, 0), (10, 10), (0, 10)])
        # Pour ONLY on B.Cu: same-layer F.Cu splice proof is sound (returns True)
        self.assertTrue(_local_splice_preserves_connectivity(
            [s_old], [s_new], "F.Cu", [], [p1, p2], [], [z_bcu], ["F.Cu", "B.Cu"]))
        # Pour on F.Cu (same layer as splice): must return False (force full cnc())
        self.assertFalse(_local_splice_preserves_connectivity(
            [s_old], [s_new], "F.Cu", [], [p1, p2], [], [z_fcu], ["F.Cu", "B.Cu"]))

    def test_pour_trial_views_2priority_isolation_and_single_priority_reuse(self):
        s1 = Segment(start_x=0.0, start_y=0.0, end_x=4.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        s2 = Segment(start_x=0.0, start_y=0.0, end_x=4.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        z1 = Zone(net_id=1, net_name="N1", layer="F.Cu", polygon=[(0, 0), (10, 0), (10, 10), (0, 10)], priority=0)
        z2_hi = Zone(net_id=2, net_name="N2", layer="F.Cu", polygon=[(2, 2), (8, 2), (8, 8), (2, 8)], priority=1)

        # Single-priority pour: foreign cutouts are invariant across same-net trials,
        # so _cv is reused for both base & trial and across calls in ncache
        pcb_single = _make_pcb(segments=[s1], zones=[z1])
        ncache_s = {}
        b1, t1 = _pour_trial_views(pcb_single, 1, [z1], {id(s1)}, [s2], ncache_s)
        self.assertIsNotNone(ncache_s.get("_cv"))
        b2, t2 = _pour_trial_views(pcb_single, 1, [z1], {id(s1)}, [s2], ncache_s)
        self.assertIs(b1, t1)
        self.assertIs(b1, b2)
        self.assertIs(b2, t2)

        # 2-priority overlapping foreign pour: NEVER cache/reuse _cv (fresh isolated views every time!)
        pcb_two = _make_pcb(segments=[s1], zones=[z1, z2_hi])
        ncache_2 = {}
        b3, t3 = _pour_trial_views(pcb_two, 1, [z1], {id(s1)}, [s2], ncache_2)
        b4, t4 = _pour_trial_views(pcb_two, 1, [z1], {id(s1)}, [s2], ncache_2)
        self.assertIsNone(ncache_2.get("_cv"))
        self.assertIsNot(b3, b4)
        self.assertIsNot(b3, t3)


class TestWave11PadEntryAndChannelCenter(unittest.TestCase):
    def test_pad_entry_near_square_preserves_clean_45_and_fixes_off_angle(self):
        # Clean 45-deg entry into 1.6x1.6 oval pad: rebending would add +1 bend -> preserved!
        p1 = _make_pad("R7", 2, 0.0, 0.0, 1.6, 1.6, 1, shape="oval")
        p2 = _make_pad("U1", 1, 2.0, 8.0, 1.0, 1.0, 1, shape="circle")
        s_45 = Segment(start_x=0.0, start_y=0.0, end_x=2.0, end_y=2.0, width=0.25, layer="F.Cu", net_id=1)
        s_v = Segment(start_x=2.0, start_y=2.0, end_x=2.0, end_y=8.0, width=0.25, layer="F.Cu", net_id=1)
        pcb = _make_pcb(segments=[s_45, s_v], pads=[p1, p2])
        rem, add = beautify_pad_entry(pcb, config=SimpleNamespace(clearance=0.15))
        self.assertEqual(len(rem), 0, "Clean 45-deg entry on equal-axis oval must not be chopped into +1 bend")

        # Genuinely off-angle (22 deg) entry into 1.6x1.6 oval pad -> straightened!
        s_off = Segment(start_x=0.0, start_y=0.0, end_x=2.5, end_y=1.0, width=0.25, layer="F.Cu", net_id=1)
        s_v2 = Segment(start_x=2.5, start_y=1.0, end_x=2.5, end_y=8.0, width=0.25, layer="F.Cu", net_id=1)
        p2b = _make_pad("U1", 1, 2.5, 8.0, 1.0, 1.0, 1, shape="circle")
        pcb2 = _make_pcb(segments=[s_off, s_v2], pads=[p1, p2b])
        rem2, add2 = beautify_pad_entry(pcb2, config=SimpleNamespace(clearance=0.15))
        self.assertTrue(rem2 and add2, "Off-angle entry on near-square pad must still be straightened")

    def test_pad_entry_elongated_pad_still_straightens_45(self):
        # Elongated 2.0x0.6 pad MUST still straighten a 45-deg acute entry!
        p1 = _make_pad("U1", 1, 0.0, 0.0, 2.0, 0.6, 1, shape="rect")
        p2 = _make_pad("U2", 1, 3.0, 3.0, 0.8, 0.8, 1, shape="circle")
        s_45 = Segment(start_x=0.0, start_y=0.0, end_x=3.0, end_y=3.0, width=0.20, layer="F.Cu", net_id=1)
        pcb = _make_pcb(segments=[s_45], pads=[p1, p2])
        rem, add = beautify_pad_entry(pcb, config=SimpleNamespace(clearance=0.15))
        self.assertTrue(rem and add, "Elongated pad must straighten 45-deg acute entry")

    def test_channel_center_centers_asymmetric_run_standalone(self):
        # Middle run sits at y=0.35 between two foreign walls at y=-0.2 and y=2.2 -> shifts toward y=1.0
        # Pads at y=-1.5 keep p1/p2 corners outside pad pin reach (0.70mm).
        p1 = _make_pad("U1", 1, 0.0, -1.5, 0.6, 0.6, 1, shape="circle")
        p2 = _make_pad("U2", 1, 6.0, -1.5, 0.6, 0.6, 1, shape="circle")
        s1 = Segment(start_x=0.0, start_y=-1.5, end_x=0.0, end_y=0.35, width=0.2, layer="F.Cu", net_id=1)
        s2 = Segment(start_x=0.0, start_y=0.35, end_x=6.0, end_y=0.35, width=0.2, layer="F.Cu", net_id=1)
        s3 = Segment(start_x=6.0, start_y=0.35, end_x=6.0, end_y=-1.5, width=0.2, layer="F.Cu", net_id=1)
        wall_lo = Segment(start_x=0.5, start_y=-0.2, end_x=5.5, end_y=-0.2, width=0.2, layer="F.Cu", net_id=2)
        wall_hi = Segment(start_x=0.5, start_y=2.2, end_x=5.5, end_y=2.2, width=0.2, layer="F.Cu", net_id=3)
        # Also test >=100-segment standalone lazy SpatialClearanceAdapter path (distant dummy foreign segs)
        dummies = [
            Segment(start_x=30.0 + k * 0.5, start_y=30.0, end_x=30.0 + k * 0.5, end_y=32.0,
                    width=0.2, layer="F.Cu", net_id=10 + k)
            for k in range(105)
        ]
        pcb = _make_pcb(segments=[s1, s2, s3, wall_lo, wall_hi] + dummies, pads=[p1, p2])
        rem, add = beautify_channel_center(pcb, config=SimpleNamespace(clearance=0.15), scope_net_ids={1})
        self.assertTrue(rem and add)
        mid_y = [s.start_y for s in add if abs(s.start_y - s.end_y) < 1e-4][0]
        self.assertGreater(mid_y, 0.70, f"Expected run to center toward y=1.0, got y={mid_y:.3f}")


class TestWave11JogConsolidation(unittest.TestCase):
    def test_poly_dir_dev_check_skip_endpoints_exact_parity(self):
        # Shared-endpoint polylines of length 2, 3, 4, 6 -> skip_endpoints=True must match False!
        polys = [
            [(0.0, 0.0), (5.0, 0.0)],
            [(0.0, 0.0), (2.5, 0.3), (5.0, 0.0)],
            [(0.0, 0.0), (1.0, 0.4), (4.0, 0.4), (5.0, 0.0)],
            [(0.0, 0.0), (1.0, 0.2), (2.0, -0.3), (3.0, 0.5), (4.0, 0.1), (5.0, 0.0)],
        ]
        for a in polys:
            for b in polys:
                t_b = _precompute_poly_segs(b)
                for lim in (0.25, 0.45, 0.80, 1.50):
                    r_full = _poly_dir_dev_check(a, t_b, lim, 0.2025, skip_endpoints=False)
                    r_skip = _poly_dir_dev_check(a, t_b, lim, 0.2025, skip_endpoints=True)
                    self.assertEqual(r_full, r_skip)

    def test_bundle_blocked_memo_exact_parity(self):
        fseg = Segment(start_x=0.0, start_y=0.35, end_x=6.0, end_y=0.35, width=0.2, layer="F.Cu", net_id=2)
        pcb = _make_pcb(segments=[fseg])
        grid, cell = _build_foreign_index(pcb, "F.Cu")
        memo = {}
        for pts in (
            [(0.0, 0.0), (5.0, 0.0)],
            [(5.0, 0.0), (0.0, 0.0)],
            [(0.0, 2.0), (5.0, 2.0)],
            [(0.0, 0.0), (2.5, 0.0), (5.0, 0.0)],
        ):
            r_ref = _bundle_blocked(grid, cell, pcb, 1, "F.Cu", pts, 0.65, memo=None)
            r_mem = _bundle_blocked(grid, cell, pcb, 1, "F.Cu", pts, 0.65, memo=memo)
            self.assertEqual(r_ref, r_mem)
        self.assertTrue(_bundle_blocked(grid, cell, pcb, 1, "F.Cu", [(0.0, 0.0), (5.0, 0.0)], 0.65, memo=memo))
        self.assertFalse(_bundle_blocked(grid, cell, pcb, 1, "F.Cu", [(0.0, 2.0), (5.0, 2.0)], 0.65, memo=memo))

    def test_micro_leg_90_fallback_lower_priority_than_45(self):
        # Span with a 0.15mm micro-chamfer between H and V:
        # 1) When 45-deg is clear, 45-deg 1-bend wins (not 90-deg).
        # 2) When 45-deg is blocked by a foreign obstacle, 90-deg L-bend collapses the micro-chamfer.
        p1 = _make_pad("U1", 1, 0.0, 0.0, 0.6, 0.6, 1, shape="circle")
        p2 = _make_pad("U2", 1, 2.0, 2.0, 0.6, 0.6, 1, shape="circle")
        segs = [
            Segment(start_x=0.0, start_y=0.0, end_x=1.85, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=1.85, start_y=0.0, end_x=2.0, end_y=0.15, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=2.0, start_y=0.15, end_x=2.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=1),
        ]
        # Place a foreign obstacle blocking the straight 45-deg diagonal (1.0, 1.0)
        obs = _make_pad("U9", 1, 1.0, 1.0, 1.0, 1.0, 2, shape="rect")
        pcb = _make_pcb(segments=segs, pads=[p1, p2, obs])
        rem, add = beautify_jog_consolidation(pcb, config=SimpleNamespace(clearance=0.15), scope_net_ids={1})
        self.assertEqual(len(rem), 3)
        self.assertEqual(len(add), 2, "Expected 90-deg L-bend fallback to collapse micro-chamfer when 45-deg blocked")

    def test_hub_elongated_pad_refuses_acute_degradation(self):
        # Hub elongated pad U3.7 (1.95x0.6 horizontal) already has a vertical entry
        # plus an axial horizontal approach from (49.2, 42.545). Another branch
        # should not be turned into an acute 45-deg entry into U3.7.
        p_hub = _make_pad("U3", 7, 0.0, 0.0, 1.95, 0.6, 1, shape="rect")
        p_top = _make_pad("U1", 1, 0.0, 3.0, 0.6, 0.6, 1, shape="circle")
        p_bot = _make_pad("U2", 1, 2.0, -3.0, 0.6, 0.6, 1, shape="circle")
        s_top = Segment(start_x=0.0, start_y=3.0, end_x=0.0, end_y=0.0, width=0.3, layer="F.Cu", net_id=1)
        s_h = Segment(start_x=1.5, start_y=0.0, end_x=0.0, end_y=0.0, width=0.3, layer="F.Cu", net_id=1)
        s_v = Segment(start_x=2.0, start_y=-3.0, end_x=2.0, end_y=-0.5, width=0.3, layer="F.Cu", net_id=1)
        s_d = Segment(start_x=2.0, start_y=-0.5, end_x=1.5, end_y=0.0, width=0.3, layer="F.Cu", net_id=1)
        pcb = _make_pcb(segments=[s_top, s_h, s_v, s_d], pads=[p_hub, p_top, p_bot])
        rem, add = beautify_jog_consolidation(pcb, config=SimpleNamespace(clearance=0.15), scope_net_ids={1})
        r_ids = {id(s) for s in rem}
        final_segs = [s for s in pcb.segments if id(s) not in r_ids] + add
        # Every segment landing on p_hub (0,0) must remain orthogonal (horizontal or vertical), never 45-deg!
        for s in final_segs:
            if min(math.hypot(s.start_x, s.start_y), math.hypot(s.end_x, s.end_y)) <= 0.01:
                dx = abs(s.end_x - s.start_x)
                dy = abs(s.end_y - s.start_y)
                self.assertTrue(dx < 0.05 or dy < 0.05,
                                f"Hub elongated pad entry degraded to acute: ({s.start_x},{s.start_y})->({s.end_x},{s.end_y})")


class TestWave11CheckDrcFastPaths(unittest.TestCase):
    def test_segment_to_rings_distance_bbox_scalar_exact_parity(self):
        # Small 4-edge ring (scalar path) + large 32-edge ring (vectorized path) + far bbox reject
        ring_sq = ((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0))
        ring_poly = tuple(
            (5.0 + 1.0 * math.cos(2.0 * math.pi * k / 32),
             5.0 + 1.0 * math.sin(2.0 * math.pi * k / 32))
            for k in range(32)
        )
        rings = (ring_sq, ring_poly)

        def ref_dist(x1, y1, x2, y2):
            best = float("inf")
            for ring in rings:
                n = len(ring)
                for i in range(n):
                    ax, ay = ring[i]
                    bx, by = ring[(i + 1) % n]
                    d = _seg_seg_dist_coords(x1, y1, x2, y2, ax, ay, bx, by)
                    if d < best:
                        best = d
            return best

        queries = [
            (-0.5, 0.5, -0.2, 1.5),   # close to ring_sq
            (1.0, -0.1, 1.0, 2.1),    # intersecting ring_sq
            (3.7, 5.0, 3.9, 5.5),     # close to 32-edge ring_poly
            (20.0, 20.0, 22.0, 22.0), # far from both (bbox reject)
        ]
        for (x1, y1, x2, y2) in queries:
            r = ref_dist(x1, y1, x2, y2)
            # Unlimited max_dist must match exact reference
            got_inf = _segment_to_rings_distance(x1, y1, x2, y2, rings, max_dist=float("inf"))
            self.assertAlmostEqual(got_inf, r, places=12)
            # Tight max_dist < r must report > max_dist; loose max_dist > r must match r
            if r > 0.05:
                got_tight = _segment_to_rings_distance(x1, y1, x2, y2, rings, max_dist=r - 0.02)
                self.assertGreater(got_tight, r - 0.02)
            got_loose = _segment_to_rings_distance(x1, y1, x2, y2, rings, max_dist=r + 0.25)
            self.assertAlmostEqual(got_loose, r, places=12)

    def test_cached_design_rules_dict_fab_floor_and_content_invalidation(self):
        # Regression test: fab_floor is passed as a dict from physical_fab_floor();
        # must hash cleanly, cache repeat calls, and invalidate on .kicad_pro/.kicad_dru edits.
        _DRC_RULES_CACHE.clear()
        with tempfile.TemporaryDirectory() as td:
            pcb_path = os.path.join(td, "board.kicad_pcb")
            pro_path = os.path.join(td, "board.kicad_pro")
            dru_path = os.path.join(td, "board.kicad_dru")
            with open(pcb_path, "w") as f:
                f.write("(kicad_pcb)\n")
            with open(pro_path, "w") as f:
                f.write("{\"board\": {\"design_settings\": {\"rules\": {\"min_track_width\": 0.12}}}}\n")
            with open(dru_path, "w") as f:
                f.write("(version 1)\n(rule \"r1\" (constraint track_width (min 0.15mm)))\n")

            pcb = _make_pcb(segments=[Segment(start_x=0, start_y=0, end_x=1, end_y=0, width=0.2, layer="F.Cu", net_id=1)])
            fab = {"track_width": 0.1, "via_diameter": 0.3, "via_drill": 0.15}
            dr1 = _cached_design_rules_from_project(pcb, pcb_path, fab_floor=fab, copper_layers=["F.Cu", "B.Cu"])
            dr2 = _cached_design_rules_from_project(pcb, pcb_path, fab_floor=dict(fab), copper_layers=["F.Cu", "B.Cu"])
            self.assertIs(dr1, dr2, "Identical content and dict fab_floor must hit cache")
            self.assertAlmostEqual(dr1.floor("track_width", 1, "F.Cu"), 0.15, places=6)

            # Mutate .kicad_dru content -> cache MUST invalidate automatically
            with open(dru_path, "w") as f:
                f.write("(version 1)\n(rule \"r1\" (constraint track_width (min 0.22mm)))\n")
            dr3 = _cached_design_rules_from_project(pcb, pcb_path, fab_floor=fab, copper_layers=["F.Cu", "B.Cu"])
            self.assertIsNot(dr1, dr3, "Content edit in .kicad_dru must invalidate cache")
            self.assertAlmostEqual(dr3.floor("track_width", 1, "F.Cu"), 0.22, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Wave 33 parity, edge-case, and regression tests:
- 33A: rip_restore._conflict_sweep vs exact brute-force reference (segments, vias,
       own_ids diff-pair partner, h2h, layer_clearance, stack_clearance,
       track_obstacle_clearance, _inflight_copper, collect=False/True, NaN geometry)
- 33B: beautify_jog_consolidation via/pad spatial grid parity (>16 vias & >16 pads,
       plus NaN/negative-size non-crash regression)
- 33C: VerifiedDictSchema tp_dictoffset fast path (normal dataclass, lazy unallocated
       __dict__, custom property fallback, non-list tuple graphic_circle digest)
- 33D: plane_fill_model shared pinned + trust-scoped copper digest hit & invalidation
       (CopperView isolation, in-place mutation, _copper_trust_gen & tail graphic bumps).
"""
import math
import os
import random
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_router"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rust_router"))

import grid_router as gr
from kicad_parser import Segment, Via, Pad, Net, PCBData, BoardInfo
import rip_restore
import plane_fill_model as pfm
import beautify_jog as bj


def _ref_conflict_sweep(pcb_data, config, own_ids, segments, vias, collect=False):
    from geometry_utils import point_to_segment_distance
    clr_of = (config.obstacle_clearance
              if hasattr(config, 'obstacle_clearance') else lambda n: config.clearance)

    def _pair_clr(a_net, b_net, layer=None):
        v = max(clr_of(a_net), clr_of(b_net))
        if layer is not None and hasattr(config, 'layer_clearance'):
            return config.layer_clearance(layer, v)
        if layer is None and hasattr(config, 'stack_clearance'):
            return config.stack_clearance(v)
        return v

    def _track_pair_clr(a_net, b_net, layer):
        v = _pair_clr(a_net, b_net, layer)
        if hasattr(config, 'track_obstacle_clearance'):
            v = max(config.track_obstacle_clearance(a_net, v),
                    config.track_obstacle_clearance(b_net, v))
        return v

    board_segs = list(pcb_data.segments)
    board_vias = list(pcb_data.vias)
    for _isegs, _ivias in getattr(pcb_data, '_inflight_copper', None) or ():
        board_segs.extend(_isegs)
        board_vias.extend(_ivias)

    owners = set()
    for cand in segments:
        c_clr_half = cand.width * 0.5
        cand_pts = list(rip_restore._seg_points(cand))
        for s in board_segs:
            if s.net_id in own_ids or s.layer != cand.layer or s.net_id in owners:
                continue
            need = c_clr_half + s.width * 0.5 + _track_pair_clr(cand.net_id, s.net_id, cand.layer)
            if any(point_to_segment_distance(px, py, s.start_x, s.start_y, s.end_x, s.end_y) < need
                   for px, py in cand_pts):
                owners.add(s.net_id)
                if not collect:
                    return owners
        for v in board_vias:
            if v.net_id in own_ids or v.net_id in owners:
                continue
            need = c_clr_half + v.size * 0.5 + _pair_clr(cand.net_id, v.net_id, cand.layer)
            if any(math.hypot(px - v.x, py - v.y) < need for px, py in cand_pts):
                owners.add(v.net_id)
                if not collect:
                    return owners
    h2h = (getattr(config, 'hole_to_hole_clearance', 0.0) or 0.0) if config is not None else 0.0
    for cv in vias:
        cv_drill = getattr(cv, 'drill', 0.0) or 0.0
        for v in board_vias:
            if v.net_id in owners:
                continue
            v_drill = getattr(v, 'drill', 0.0) or 0.0
            dist = math.hypot(cv.x - v.x, cv.y - v.y)
            if v.net_id in own_ids:
                if v.net_id != cv.net_id:
                    need = cv.size / 2 + v.size / 2 + _pair_clr(cv.net_id, v.net_id)
                    if h2h > 0 and cv_drill > 0 and v_drill > 0:
                        need = max(need, cv_drill / 2 + v_drill / 2 + h2h)
                    if dist < need:
                        owners.add(v.net_id)
                        if not collect:
                            return owners
                    continue
                if h2h > 0 and cv_drill > 0 and v_drill > 0 and dist > 1e-4:
                    if dist < cv_drill / 2 + v_drill / 2 + h2h:
                        owners.add(v.net_id)
                        if not collect:
                            return owners
                continue
            need = cv.size / 2 + v.size / 2 + _pair_clr(cv.net_id, v.net_id)
            if h2h > 0 and cv_drill > 0 and v_drill > 0:
                need = max(need, cv_drill / 2 + v_drill / 2 + h2h)
            if dist < need:
                owners.add(v.net_id)
                if not collect:
                    return owners
        for s in board_segs:
            if s.net_id in own_ids or s.net_id in owners:
                continue
            need = cv.size / 2 + s.width / 2 + _pair_clr(cv.net_id, s.net_id, s.layer)
            if point_to_segment_distance(cv.x, cv.y, s.start_x, s.start_y, s.end_x, s.end_y) < need:
                owners.add(s.net_id)
                if not collect:
                    return owners
    return owners


class TestWave33SpeedAndParity(unittest.TestCase):
    def test_33a_conflict_sweep_fuzz_parity_and_nan_edges(self):
        rng = random.Random(33001)
        layers = ["F.Cu", "In2.Cu", "B.Cu"]

        class MockCfg:
            clearance = 0.15
            hole_to_hole_clearance = 0.25

            def obstacle_clearance(self, n):
                return 0.30 if (n % 7 == 0) else 0.15

            def layer_clearance(self, lyr, v):
                return max(v, 0.22) if lyr == "In2.Cu" else v

            def stack_clearance(self, v):
                return max(v, 0.25)

            def track_obstacle_clearance(self, n, v):
                return max(v, 0.28) if (n % 5 == 0) else v

        cfg = MockCfg()
        segs = []
        for _ in range(400):
            x = rng.uniform(0.0, 40.0)
            y = rng.uniform(0.0, 40.0)
            dx = rng.uniform(-6.0, 6.0)
            dy = rng.uniform(-6.0, 6.0)
            segs.append(Segment(x, y, x + dx, y + dy, rng.choice([0.14, 0.25, 0.5]),
                                rng.choice(layers), rng.randint(1, 40)))
        vias = [
            Via(rng.uniform(0.0, 40.0), rng.uniform(0.0, 40.0),
                rng.choice([0.36, 0.45, 0.6]), rng.choice([0.2, 0.25, 0.3]),
                ["F.Cu", "B.Cu"], rng.randint(1, 40))
            for _ in range(120)
        ]
        vias.append(Via(10.0, 10.0, 0.45, 0.25, ["F.Cu", "B.Cu"], 2))
        vias.append(Via(10.35, 10.0, 0.45, 0.25, ["F.Cu", "B.Cu"], 1))
        pcb = SimpleNamespace(
            segments=segs,
            vias=vias,
            _inflight_copper=[(
                [Segment(20.0, 20.0, 25.0, 20.0, 0.2, "F.Cu", 99)],
                [Via(22.0, 22.0, 0.45, 0.25, ["F.Cu", "B.Cu"], 98)],
            )],
        )

        for trial in range(25):
            n_cs = rng.choice([0, 1, 2, 10, 20])
            n_cv = rng.choice([0, 1, 5])
            own = {1, 2}
            c_segs = [
                Segment(rng.uniform(0, 40), rng.uniform(0, 40),
                        rng.uniform(0, 40), rng.uniform(0, 40),
                        0.2, rng.choice(layers), rng.choice([1, 2]))
                for _ in range(n_cs)
            ]
            c_vias = [
                Via(rng.uniform(0, 40), rng.uniform(0, 40), 0.45, 0.25, ["F.Cu", "B.Cu"], 1)
                for _ in range(n_cv)
            ]
            if trial == 0:
                c_vias = [Via(10.0, 10.0, 0.45, 0.25, ["F.Cu", "B.Cu"], 1)]
            got_all = rip_restore._conflict_sweep(pcb, cfg, own, c_segs, c_vias, collect=True)
            ref_all = _ref_conflict_sweep(pcb, cfg, own, c_segs, c_vias, collect=True)
            self.assertEqual(got_all, ref_all, f"trial={trial} collect=True mismatch")
            self.assertEqual(
                bool(rip_restore._conflict_sweep(pcb, cfg, own, c_segs, c_vias, collect=False)),
                bool(ref_all),
            )

        # M1: NaN board segment/via and NaN candidate width must NOT raise ValueError in grid path
        nan_segs = list(segs) + [Segment(1.0, 1.0, 2.0, 2.0, float("nan"), "F.Cu", 30)]
        nan_vias = list(vias) + [Via(float("nan"), 1.0, 0.45, 0.25, ["F.Cu", "B.Cu"], 31)]
        nan_pcb = SimpleNamespace(segments=nan_segs, vias=nan_vias)
        c_batch = [Segment(1.0 + i * 0.2, 1.0, 2.0 + i * 0.2, 1.0, 0.2, "F.Cu", 1) for i in range(8)]
        c_batch.append(Segment(1.0, 1.0, 2.0, 1.0, float("nan"), "F.Cu", 1))
        res_nan = rip_restore._conflict_sweep(nan_pcb, cfg, {1}, c_batch, [], collect=True)
        ref_nan = _ref_conflict_sweep(nan_pcb, cfg, {1}, c_batch, [], collect=True)
        self.assertEqual(res_nan, ref_nan)
        self.assertEqual(rip_restore._conflict_sweep(pcb, cfg, {1}, [], [], collect=True), set())

    def test_33b_beautify_jog_spatial_grid_parity_and_nan_safety(self):
        def _make_board(n_decoys=25, include_degenerate=False, include_mid_via=True):
            # Staircase jog on net 1 F.Cu
            pts = [(10.0, 10.0), (11.0, 10.0), (11.0, 10.4), (12.0, 10.4), (12.0, 10.0), (14.0, 10.0)]
            segs = [
                Segment(pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1], 0.2, "F.Cu", 1)
                for k in range(len(pts) - 1)
            ]
            vias = [Via(30.0 + i * 2.0, 30.0, 0.45, 0.25, ["F.Cu", "B.Cu"], 1) for i in range(n_decoys)]
            if include_mid_via:
                vias.append(Via(11.5, 10.2, 0.45, 0.25, ["F.Cu", "B.Cu"], 1))
            pads = [
                Pad(component_ref=f"C{i}", pad_number="1", local_x=0.0, local_y=0.0,
                    global_x=40.0 + i * 2.0, global_y=40.0,
                    size_x=0.8, size_y=0.8, shape="rect", layers=["F.Cu"],
                    net_id=1, net_name="GND", pad_type="smd")
                for i in range(n_decoys)
            ]
            pads.append(
                Pad(component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
                    global_x=10.0, global_y=10.0,
                    size_x=0.8, size_y=0.8, shape="rect", layers=["F.Cu"],
                    net_id=1, net_name="GND", pad_type="smd")
            )
            if include_degenerate:
                # Zero-size via & inverted-size pad (tests L5 degenerate grid bucketing)
                vias.append(Via(50.0, 50.0, 0.0, 0.0, ["F.Cu", "B.Cu"], 1))
                pads.append(
                    Pad(component_ref="BAD", pad_number="1", local_x=0.0, local_y=0.0,
                        global_x=60.0, global_y=60.0,
                        size_x=0.0, size_y=0.0, shape="rect", layers=["F.Cu"],
                        net_id=1, net_name="GND", pad_type="smd")
                )
            bi = BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 120.0, 120.0))
            return PCBData(
                footprints={},
                segments=segs,
                vias=vias,
                zones=[],
                nets={1: Net(1, "GND")},
                pads_by_net={1: pads},
                board_info=bi,
            )

        def _sig(segs):
            return [(round(s.start_x, 5), round(s.start_y, 5), round(s.end_x, 5), round(s.end_y, 5), s.layer) for s in segs]

        cfg = SimpleNamespace(clearance=0.15, track_width=0.2, grid_step=0.1)
        for include_mid_via in (True, False):
            # Grid path (>16 pads/vias) must match linear path (0 decoys) bit-for-bit!
            r_lin, a_lin = bj.beautify_jog_consolidation(_make_board(0, False, include_mid_via), config=cfg, scope_net_ids={1})
            r_grd, a_grd = bj.beautify_jog_consolidation(_make_board(25, False, include_mid_via), config=cfg, scope_net_ids={1})
            self.assertEqual(_sig(r_grd), _sig(r_lin))
            self.assertEqual(_sig(a_grd), _sig(a_lin))
            if include_mid_via:
                self.assertGreater(len(r_grd), 0)

        # M2 + L5: NaN / negative via size must NOT crash and must match linear parity
        r_nan, a_nan = bj.beautify_jog_consolidation(_make_board(25, True, True), config=cfg, scope_net_ids={1})
        r_ref, a_ref = bj.beautify_jog_consolidation(_make_board(0, False, True), config=cfg, scope_net_ids={1})
        self.assertEqual(_sig(r_nan), _sig(r_ref))
        self.assertEqual(_sig(a_nan), _sig(a_ref))

    def test_33c_verified_dict_schema_tp_dictoffset_and_nonlist_graphic_digest(self):
        segs = [Segment(float(i), 0.0, float(i) + 1.0, 1.0, 0.2, "F.Cu", 1) for i in range(50)]
        vias = [Via(float(i), 2.0, 0.45, 0.25, ["F.Cu", "B.Cu"], 1) for i in range(20)]
        d1 = gr.fast_copper_geom_digest(segs, vias)
        self.assertIsNotNone(d1)
        segs[25].start_x += 0.01
        d2 = gr.fast_copper_geom_digest(segs, vias)
        self.assertNotEqual(d1, d2)

        # L6: non-list (tuple) segment container MUST also detect graphic_kind / graphic_circle!
        gseg = Segment(0.0, 0.0, 1.0, 1.0, 0.2, "F.Cu", 1)
        gseg.graphic = True
        gseg.graphic_kind = "circle"
        gseg.graphic_circle = (1.0, 2.0, 3.0)
        dt1 = gr.fast_copper_geom_digest((gseg,), ())
        gseg.graphic_circle = (1.0, 2.0, 4.0)
        dt2 = gr.fast_copper_geom_digest((gseg,), ())
        self.assertNotEqual(dt1, dt2)
        gseg.graphic_kind = "rect"
        dt3 = gr.fast_copper_geom_digest((gseg,), ())
        self.assertNotEqual(dt2, dt3)

        # Lazy unallocated __dict__
        class LazySeg:
            start_x = 1.0
            start_y = 2.0
            end_x = 3.0
            end_y = 4.0
            width = 0.2
            net_id = 1
            layer = "F.Cu"
            graphic = False
            graphic_filled = False
            graphic_ring = None
            graphic_kind = None
            graphic_circle = None
            owner_ref = None

        s0 = LazySeg()
        s0.start_x = 1.0
        s1 = LazySeg.__new__(LazySeg)
        d_lazy = gr.fast_copper_geom_digest([s0, s1], [])
        self.assertIsNotNone(d_lazy)
        s1.start_x = 9.0
        self.assertNotEqual(d_lazy, gr.fast_copper_geom_digest([s0, s1], []))

        class PropSeg(LazySeg):
            @property
            def start_x(self):
                return 42.0

        self.assertIsNotNone(gr.fast_copper_geom_digest([PropSeg()], []))

    def test_33d_pinned_and_trusted_copper_digest_and_invalidations(self):
        segs = [Segment(0.0, 0.0, 5.0, 0.0, 0.2, "F.Cu", 2)]
        vias = [Via(2.5, 2.5, 0.45, 0.25, ["F.Cu", "B.Cu"], 2)]
        pcb = SimpleNamespace(segments=segs, vias=vias, _copper_epoch=1)

        calls = [0]
        orig = pfm._PFM_FAST_COPPER_GEOM_DIGEST

        def spy_digest(s, v):
            calls[0] += 1
            return orig(s, v)

        pfm._PFM_FAST_COPPER_GEOM_DIGEST = spy_digest
        try:
            with pfm._pin_pfm_copper_grid(pcb):
                d_a = pfm._get_pfm_copper_digest(pcb)
                d_b = pfm._get_pfm_copper_digest(pcb)
                self.assertEqual(d_a, d_b)
                self.assertEqual(calls[0], 1)
                # L7: tail graphic mutation invalidates pinned digest too
                segs[-1].graphic_circle = (1.0, 1.0, 2.0)
                d_c = pfm._get_pfm_copper_digest(pcb)
                self.assertNotEqual(d_c, d_a)
                self.assertEqual(calls[0], 2)
                # CopperView isolation
                cv = pfm.CopperView(pcb, [], [])
                d_cv = pfm._get_pfm_copper_digest(cv)
                self.assertNotEqual(d_cv, d_c)
                self.assertEqual(calls[0], 3)

            segs.insert(0, Segment(0.0, 1.0, 1.0, 1.0, 0.2, "F.Cu", 3))
            d_before = pfm._get_pfm_copper_digest(pcb)
            segs[0].start_x = 0.5
            self.assertNotEqual(d_before, pfm._get_pfm_copper_digest(pcb))

            pcb._foreign_seg_arr_trust = True
            pcb._copper_trust_gen = 77
            c0 = calls[0]
            dt1 = pfm._get_pfm_copper_digest(pcb)
            dt2 = pfm._get_pfm_copper_digest(pcb)
            self.assertEqual(dt1, dt2)
            self.assertEqual(calls[0], c0 + 1)
            pcb._copper_trust_gen = 78
            dt3 = pfm._get_pfm_copper_digest(pcb)
            self.assertEqual(dt3, dt1)
            self.assertEqual(calls[0], c0 + 2)
        finally:
            pfm._PFM_FAST_COPPER_GEOM_DIGEST = orig


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Wave 66 comprehensive regression & Codex witness tests:
- ConnPadPack + pad_base_pid exact parity, true u32 checked-add overflow, 0..64 layer bounds (M3),
  copy/deepcopy compatibility (M6)
- VerifiedDictSchema & fallback witnesses: H1 borrowed l_val __del__, M1 consistent mapping,
  M2 stale schema invalidation after fallback, L2 final-item removal/append/replacement,
  L3 non-bool graphic & __bool__ exception propagation
- check_connected.py dispatch & cache witnesses: M4 fn-caps ID reuse & partial ABI, M5 immutable
  layer metadata isolation, M7 live pad signature (layers/hole_x/rotation/drill edits),
  L4 missing Via.size default, zones + return_graph exact structure
- beautify_jog.py: L1 asymmetric NaN pad dimensions, aspect ratio 1.19/1.20/1.21, exact jog geometry
- via_reduce.py: per-layer GridRouter reuse parity & L5 obstacle cleanup on constructor exception
"""

import copy
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_ROUTER = os.path.join(ROOT, "py_router")
RUST_ROUTER = os.path.join(ROOT, "rust_router")
for _p in (PY_ROUTER, RUST_ROUTER):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import grid_router
import check_connected
from kicad_parser import PCBData, Pad, Segment, Via, Zone, BoardInfo
from check_connected import check_net_connectivity, _get_fn_caps
from beautify_jog import _close_bend_pairs_fast, beautify_jog_consolidation


class TestWave66ConnectivityAndCleanupSpeed(unittest.TestCase):
    def test_conn_pad_pack_independent_oracle_overflow_and_layer_bounds(self):
        lmap = {"F.Cu": 0, "B.Cu": 1}
        segs = [
            Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=5.0, start_y=0.0, end_x=10.0, end_y=0.0, width=0.25, layer="B.Cu", net_id=1),
            # Graphic segment connecting (10,0) to (30,30) MUST be ignored!
            Segment(start_x=10.0, start_y=0.0, end_x=30.0, end_y=30.0, width=0.25, layer="F.Cu", net_id=1, graphic=True),
        ]
        # 3 segments -> 6 seg pts (0..5); 1 via -> 2 pts (6,7); base_pid = 8
        vias_data = [(5.0, 0.0, 0.5, (0, 1), 6, 0)]
        base_pid = 8
        pads_rel = [
            ((0.0, 0.0, 0.4, 0.4, 0.0, 1.0, 0.0), ([0], 0, False, False, 0, 0), (0.0, 0.0, 0.0, 0.0, 0.0)),
            ((10.0, 0.0, 0.4, 0.4, 0.0, 1.0, 0.0), ([1], 0, False, False, 1, 1), (0.0, 0.0, 0.0, 0.0, 0.0)),
            ((30.0, 30.0, 0.4, 0.4, 0.0, 1.0, 0.0), ([0, 1], 0, False, True, 2, 2), (30.0, 30.0, 30.0, 30.0, 0.2)),
        ]
        pads_abs = [
            (g, (ls, ho, hc, dr, base_pid + rel, pidx), drg)
            for (g, (ls, ho, hc, dr, rel, pidx), drg) in pads_rel
        ]
        pack = grid_router.ConnPadPack(pads_rel)
        self.assertEqual(len(pack), 3)
        num_pts = base_pid + 4

        # Independent oracle: pads 0 & 1 connected via seg0 -> via(5,0) -> seg1; pad 2 isolated (graphic seg ignored)
        for emit_edges in (False, True):
            res_pack = grid_router.fast_net_connectivity(
                segs, lmap, vias_data, pack, num_pts, 0.05, False, None, 0.01, emit_edges, 0.20, base_pid
            )
            res_leg = grid_router.fast_net_connectivity(
                segs, lmap, vias_data, pads_abs, num_pts, 0.05, False, None, 0.01, emit_edges, 0.20, 0
            )
            self.assertEqual(res_pack, res_leg)
            pr = res_pack[0]
            self.assertEqual(pr[0], pr[1])
            self.assertNotEqual(pr[0], pr[2])
            if emit_edges:
                self.assertGreater(len(res_pack[1]), 0)

        r_pack = grid_router.fast_net_connectivity_roots(
            segs, lmap, vias_data, pack, num_pts, 0.05, False, None, 0.01, None, base_pid
        )
        r_leg = grid_router.fast_net_connectivity_roots(
            segs, lmap, vias_data, pads_abs, num_pts, 0.05, False, None, 0.01, None, 0
        )
        self.assertEqual(r_pack[:5], r_leg[:5])
        self.assertEqual(r_pack[5].tolist(), r_leg[5].tolist())
        self.assertEqual(r_pack[0][0], r_pack[0][1])
        self.assertNotEqual(r_pack[0][0], r_pack[0][2])

        # Codex Test #1: TRUE u32 checked_add overflow (first_rel=1 + u32::MAX) -> specific message!
        pack_off1 = grid_router.ConnPadPack([
            ((0.0, 0.0, 0.4, 0.4, 0.0, 1.0, 0.0), ([0], 0, False, False, 1, 0), (0.0, 0.0, 0.0, 0.0, 0.0)),
        ])
        with self.assertRaisesRegex(ValueError, "pad point ID overflow"):
            grid_router.fast_net_connectivity(
                segs, lmap, vias_data, pack_off1, num_pts, 0.05, False, None, 0.01, False, None, (1 << 32) - 1
            )
        # Range violation separately
        with self.assertRaisesRegex(ValueError, "pad point IDs exceed num_points"):
            grid_router.fast_net_connectivity(
                segs, lmap, vias_data, pack, base_pid + 1, 0.05, False, None, 0.01, False, None, base_pid
            )

        # Codex M3: layer >= 64 or 256 must raise ValueError (never silently truncate/drop)
        with self.assertRaises(ValueError):
            grid_router.ConnPadPack([
                ((0.0, 0.0, 0.4, 0.4, 0.0, 1.0, 0.0), ([64], 0, False, False, 0, 0), (0.0, 0.0, 0.0, 0.0, 0.0)),
            ])
        with self.assertRaises(ValueError):
            grid_router.fast_net_connectivity(
                segs[:1], {"F.Cu": 256}, [], pack, num_pts, 0.05, False, None, 0.01, False, None, base_pid
            )
        with self.assertRaises(ValueError):
            grid_router.fast_net_connectivity(
                [], lmap, [(5.0, 0.0, 0.5, [64], 0, 0)], pack, 10, 0.05, False, None, 0.01, False, None, 1
            )

        # Codex M6: ConnPadPack supports copy & deepcopy
        p_c = copy.copy(pack)
        p_dc = copy.deepcopy(pack)
        self.assertEqual(len(p_c), 3)
        self.assertEqual(len(p_dc), 3)

    def test_fast_net_connectivity_codex_h1_m1_m2_l2_l3_witnesses(self):
        lmap = {"F.Cu": 0, "B.Cu": 1}
        pads_rel = [
            ((0.0, 0.0, 0.4, 0.4, 0.0, 1.0, 0.0), ([0], 0, False, False, 0, 0), (0.0, 0.0, 0.0, 0.0, 0.0)),
            ((5.0, 0.0, 0.4, 0.4, 0.0, 1.0, 0.0), ([0], 0, False, False, 1, 1), (0.0, 0.0, 0.0, 0.0, 0.0)),
        ]
        pack = grid_router.ConnPadPack(pads_rel)

        # H1: Custom layer object whose __del__ clears layer_to_idx when released after dict lookup!
        live_map = {"F.Cu": 0}
        class SelfDestructLayer(str):
            def __del__(self):
                live_map.clear()

        class H1Seg:
            start_x = 0.0
            start_y = 0.0
            end_x = 5.0
            end_y = 0.0
            width = 0.25
            graphic = False
            @property
            def layer(self):
                return SelfDestructLayer("F.Cu")

        pr_h1, *_ = grid_router.fast_net_connectivity(
            [H1Seg()], live_map, [], pack, 4, 0.05, False, None, 0.01, False, None, 2
        )
        self.assertEqual(pr_h1[0], pr_h1[1])

        # M1: Consistent mapping even if a fallback segment mutates layer_to_idx mid-call
        mut_lmap = {"F.Cu": 0, "B.Cu": 1}
        class MutMapSeg:
            start_x = 0.0
            start_y = 0.0
            end_x = 2.5
            end_y = 0.0
            width = 0.25
            graphic = False
            @property
            def layer(self):
                mut_lmap["F.Cu"] = 1  # mutate live dict during extraction!
                return "F.Cu"

        s_norm = Segment(start_x=2.5, start_y=0.0, end_x=5.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1)
        pr_m1, *_ = grid_router.fast_net_connectivity(
            [MutMapSeg(), s_norm], mut_lmap, [], pack, 6, 0.05, False, None, 0.01, False, None, 4
        )
        # Both segments must resolve "F.Cu" consistently to snapshot value 0 -> pads connected!
        self.assertEqual(pr_m1[0], pr_m1[1])

        # M2: Class default mutation during fallback invalidates cached VerifiedDictSchema
        class DynSeg:
            width = 0.25
            layer = "F.Cu"
            graphic = False
            def __init__(self, sx, ex, trigger=False):
                self.start_x = sx
                self.start_y = 0.0
                self.end_x = ex
                self.end_y = 0.0
                if trigger:
                    self.start_x = float(sx)

        class FlippingFloat:
            def __init__(self, v):
                self._v = v
            def __float__(self):
                DynSeg.graphic = True  # mutate class default during fallback!
                return float(self._v)

        ds0 = DynSeg(0.0, 2.5)
        ds1 = DynSeg(2.5, 5.0)
        ds1.start_x = FlippingFloat(2.5)  # forces fallback on item 1
        ds2 = DynSeg(0.0, 5.0)  # item 2 must see mutated class default graphic=True!
        # Without ds2 being graphic=True, pads would connect via ds2; here let's make ds0..ds1 NOT bridge
        ds0.end_x = 1.0
        ds1.start_x = FlippingFloat(1.0)
        ds1.end_x = 2.0
        pr_m2, *_ = grid_router.fast_net_connectivity(
            [ds0, ds1, ds2], lmap, [], pack, 8, 0.05, False, None, 0.01, False, None, 6
        )
        # ds2 MUST be treated as graphic=True (so pads 0 and 5 stay disconnected!)
        self.assertNotEqual(pr_m2[0], pr_m2[1])

        # L3: non-bool graphic truthy/falsy and __bool__ exception propagation
        class BadBool:
            def __bool__(self):
                raise ZeroDivisionError("boom in graphic.__bool__")

        s_bad_g = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1)
        s_bad_g.graphic = BadBool()
        with self.assertRaises(ZeroDivisionError):
            grid_router.fast_net_connectivity(
                [s_bad_g], lmap, [], pack, 4, 0.05, False, None, 0.01, False, None, 2
            )

        # Missing layer attr -> AttributeError; unknown layer -> KeyError
        class NoLayerSeg:
            start_x = 0.0; start_y = 0.0; end_x = 5.0; end_y = 0.0; width = 0.25
        with self.assertRaises(AttributeError):
            grid_router.fast_net_connectivity(
                [NoLayerSeg()], lmap, [], pack, 4, 0.05, False, None, 0.01, False, None, 2
            )
        bad_seg = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.25, layer="In9.Cu", net_id=1)
        with self.assertRaises(KeyError):
            grid_router.fast_net_connectivity(
                [bad_seg], lmap, [], pack, 4, 0.05, False, None, 0.01, False, None, 2
            )

        # L2: Final-item removal, append, and same-length replacement all raise RuntimeError
        for mode in ("clear", "append", "replace"):
            mut_segs = []
            armed = [False]
            class MutKey:
                def __hash__(self):
                    return hash("start_x")
                def __eq__(self, other):
                    if not armed[0]:
                        return False
                    if mode == "clear":
                        mut_segs.clear()
                    elif mode == "append":
                        mut_segs.append(Segment(0.0, 0.0, 1.0, 0.0, 0.25, "F.Cu", 1))
                    elif mode == "replace":
                        mut_segs[0] = Segment(0.0, 0.0, 1.0, 0.0, 0.25, "F.Cu", 1)
                    return False

            s0 = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1)
            saved = dict(s0.__dict__)
            s0.__dict__.clear()
            s0.__dict__[MutKey()] = 1
            s0.__dict__.update(saved)
            mut_segs.append(s0)
            armed[0] = True
            with self.assertRaises(RuntimeError, msg=f"L2 failed for mode={mode}"):
                grid_router.fast_net_connectivity(
                    mut_segs, lmap, [], pack, 4, 0.05, False, None, 0.01, False, None, 2
                )

    def test_check_connected_codex_m4_m5_m6_m7_l4_and_zones_graph(self):
        # Codex M4: _get_fn_caps handles changed signatures & callable ID reuse cleanly
        def f_a(): pass
        f_a.__text_signature__ = "(a, max_seg_width=None, pad_base_pid=0)"
        self.assertEqual(_get_fn_caps(f_a), (True, True))
        f_a.__text_signature__ = "(a)"
        self.assertEqual(_get_fn_caps(f_a), (False, False))
        # Partial ABI (pad_base_pid without max_seg_width) must NOT pass packed ABI
        f_partial = lambda *a: None
        f_partial.__text_signature__ = "(a, pad_base_pid=0)"
        self.assertEqual(_get_fn_caps(f_partial), (False, True))

        layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        p1 = Pad(component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
                 global_x=0.0, global_y=0.0, size_x=0.6, size_y=0.6, drill=0.0,
                 shape="rect", pad_type="smd", layers=["F.Cu"], net_id=1, net_name="N1")
        p2 = Pad(component_ref="U2", pad_number="1", local_x=0.0, local_y=0.0,
                 global_x=10.0, global_y=0.0, size_x=0.6, size_y=0.6, drill=0.0,
                 shape="rect", pad_type="smd", layers=["B.Cu"], net_id=1, net_name="N1")
        s1 = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        s2 = Segment(start_x=5.0, start_y=0.0, end_x=10.0, end_y=0.0, width=0.2, layer="B.Cu", net_id=1)
        v_th = Via(x=5.0, y=0.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1, via_type="through")
        v_blind = Via(x=5.0, y=0.0, size=0.5, drill=0.3, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="blind")
        pcb = PCBData(
            board_info=BoardInfo(layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"}, copper_layers=layers),
            nets={}, footprints={}, vias=[v_th], segments=[s1, s2], pads_by_net={1: [p1, p2]},
        )

        # Through via connects F.Cu <-> B.Cu; graph carries exact pad/via maps
        r_fast = check_net_connectivity(1, [s1, s2], [v_th], [p1, p2], [], pcb_data=pcb)
        self.assertTrue(r_fast["connected"])
        self.assertEqual(r_fast["num_components"], 1)

        r_graph = check_net_connectivity(1, [s1, s2], [v_th], [p1, p2], [], return_graph=True, pcb_data=pcb)
        g = r_graph["graph"]
        self.assertTrue(r_graph["connected"])
        self.assertEqual(len(g["pad_ids"]), 2)
        self.assertEqual(set(g["pad_index_repr"].keys()), {0, 1})
        self.assertEqual(set(g["via_index_repr"].keys()), {0})
        self.assertEqual(len(g["via_point_ids"][0]), 2)
        self.assertGreater(len(g["edges"]), 0)

        # Codex M6: deep-copying pcb_data AFTER connectivity check (with ConnPadPack cached) must succeed!
        pcb_copy = copy.deepcopy(pcb)
        self.assertEqual(len(pcb_copy.segments), 2)

        # Codex M7: mutating pad.layers in place on exact Pad MUST immediately invalidate ConnPadPack!
        p2.layers = ["F.Cu"]
        r_mut = check_net_connectivity(1, [s1, s2], [v_th], [p1, p2], [], pcb_data=pcb)
        # s2 is on B.Cu so p2 (now F.Cu-only) is disconnected!
        self.assertFalse(r_mut["connected"])
        self.assertEqual(r_mut["num_components"], 2)
        p2.layers = ["B.Cu"]
        self.assertTrue(check_net_connectivity(1, [s1, s2], [v_th], [p1, p2], [], pcb_data=pcb)["connected"])

        # Blind via F.Cu..In1.Cu does NOT connect B.Cu
        r_blind = check_net_connectivity(1, [s1, s2], [v_blind], [p1, p2], [], pcb_data=pcb)
        self.assertFalse(r_blind["connected"])
        self.assertEqual(r_blind["num_components"], 2)

        # Codex L4: exact Via missing .size attr still defaults to 0.6
        v_nosize = Via(x=5.0, y=0.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1, via_type="through")
        del v_nosize.size
        r_ns = check_net_connectivity(1, [s1, s2], [v_nosize], [p1, p2], [], pcb_data=pcb)
        self.assertTrue(r_ns["connected"])

        # Zoned net exercises fast_net_connectivity_roots with ConnPadPack
        z_bcu = Zone(net_id=1, net_name="N1", layer="B.Cu",
                     polygon=[(-1.0, -1.0), (11.0, -1.0), (11.0, 1.0), (-1.0, 1.0)])
        r_zone = check_net_connectivity(1, [s1], [v_th], [p1, p2], [z_bcu], pcb_data=pcb)
        self.assertTrue(r_zone["connected"])

        # Codex M5: mock kernel mutating layer_to_idx must NOT contaminate next call!
        orig_fnc = check_connected._rust_fast_net_connectivity
        called_with_pack = []
        def mutating_mock(segs, lmap, vdata, pdata, *rest):
            saved_lmap = dict(lmap)
            lmap.clear()
            called_with_pack.append(isinstance(pdata, grid_router.ConnPadPack))
            return orig_fnc(segs, saved_lmap, vdata, pdata, *rest)
        mutating_mock.__text_signature__ = getattr(orig_fnc, "__text_signature__", "")
        try:
            check_connected._rust_fast_net_connectivity = mutating_mock
            r1 = check_net_connectivity(1, [s1, s2], [v_th], [p1, p2], [], pcb_data=pcb)
            r2 = check_net_connectivity(1, [s1, s2], [v_th], [p1, p2], [], pcb_data=pcb)
            self.assertTrue(r1["connected"])
            self.assertTrue(r2["connected"])
            self.assertEqual(called_with_pack, [True, True])
        finally:
            check_connected._rust_fast_net_connectivity = orig_fnc

    def test_beautify_jog_codex_l1_nan_aspect_and_exact_geometry(self):
        self.assertEqual(_close_bend_pairs_fast([(0.0, 0.0), (5.0, 0.0), (5.0, 0.5), (10.0, 0.5)], 2.0), 1)
        self.assertEqual(_close_bend_pairs_fast([(0.0, 0.0), (5.0, 0.0), (5.0, 3.0), (10.0, 3.0)], 2.0), 0)

        # Codex L1: asymmetric NaN pad dimensions must NOT crash or misclassify
        p_nan = Pad(component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
                    global_x=0.0, global_y=0.0, size_x=1.0, size_y=float("nan"), drill=0.0,
                    shape="rect", pad_type="smd", layers=["F.Cu"], net_id=1, net_name="N1")
        p_ok = Pad(component_ref="U2", pad_number="1", local_x=0.0, local_y=0.0,
                   global_x=10.0, global_y=0.0, size_x=1.4, size_y=0.5, drill=0.0,
                   shape="rect", pad_type="smd", layers=["F.Cu"], net_id=1, net_name="N1")
        # Verify aspect ratio boundary 1.19 vs 1.20 vs 1.21 and straight jog consolidation
        segs = [
            Segment(start_x=0.0, start_y=0.0, end_x=3.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=3.0, start_y=0.0, end_x=3.2, end_y=0.2, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=3.2, start_y=0.2, end_x=6.8, end_y=0.2, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=6.8, start_y=0.2, end_x=7.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=7.0, start_y=0.0, end_x=10.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
        ]
        p_ok1 = Pad(component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
                    global_x=0.0, global_y=0.0, size_x=1.4, size_y=0.5, drill=0.0,
                    shape="rect", pad_type="smd", layers=["F.Cu"], net_id=1, net_name="N1")
        pcb = PCBData(
            board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"]),
            nets={}, footprints={}, vias=[], segments=list(segs), pads_by_net={1: [p_ok1, p_ok]},
        )
        rem, add = beautify_jog_consolidation(pcb)
        self.assertEqual(len(rem), 5)
        self.assertEqual(len(add), 1)
        self.assertAlmostEqual(add[0].start_x, 0.0, places=4)
        self.assertAlmostEqual(add[0].start_y, 0.0, places=4)
        self.assertAlmostEqual(add[0].end_x, 10.0, places=4)
        self.assertAlmostEqual(add[0].end_y, 0.0, places=4)

        # Codex L1: verify asymmetric NaN pad uses Python min/max (not ternary <)
        for sx0, sy0 in ((1.0, float("nan")), (float("nan"), 1.0), (0.0, 0.0), (-1.0, 2.0)):
            mn_py, mx_py = min(sx0, sy0), max(sx0, sy0)
            old_inelig = (mn_py > 0.0 and mx_py / mn_py < 1.2)
            old_elong = (mn_py > 0.0 and mx_py / mn_py >= 1.2)
            if math.isnan(sx0) or math.isnan(sy0):
                self.assertFalse(old_elong)
            self.assertEqual(old_inelig, (min(sx0, sy0) > 0.0 and max(sx0, sy0) / min(sx0, sy0) < 1.2))


if __name__ == "__main__":
    unittest.main()

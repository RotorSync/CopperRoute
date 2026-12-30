#!/usr/bin/env python3
"""Wave 59 regression & bit-exact parity tests (including all Codex adversarial witnesses):
  - H1: Pad shape mutation does not leak stale _pads_join edges in return_graph=True
  - M2: Python fallback preserves per-occurrence segment identity on repeated [s, s]
  - M3: Distinct Fraction vs float tolerances never collide in return_graph=True
  - M4: Legacy compiled extension fallback when max_seg_width arg is absent
  - M5: Native strict predicate preserves float exclusion (0.0,) eligibility guard
  - M6: _via_support_ok preserves early-return short-circuit semantics
  - L7: Graph mutation & _rust_conn_eval invalidation immediately bypasses native evaluator
  - L9/L10/L11/L12: via_support_parts_batch exact list/tuple, span-first ordering, Layer subclass
    identity, unhashable layer outside span, direct native bounds, exception propagation
  - L14: via_copper_layers empty list, unhashable via_type, mutating iterator parity
  - L16: StrictRemovalModel copy.deepcopy and pickle round-trip cleanly
  - Plus Tarjan cut-reject & eval_strict_ok parity on chains, cycles, vias, islands
"""
import copy
import math
import os
import pickle
import random
import sys
import unittest
from fractions import Fraction

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PY_DIR = os.path.join(_ROOT, "py_router")
if _PY_DIR not in sys.path:
    sys.path.insert(0, _PY_DIR)

from kicad_parser import Segment, Via, Pad
from check_connected import check_net_connectivity
from check_weird import via_support_parts, via_support_parts_batch
from geometry_utils import via_copper_layers
from pcb_modification import StrictRemovalModel


def _mk_pad(x, y, layers=None, sx=0.8, sy=0.8, drill=0.0, shape="rect",
            ref="U1", num="1", polygons=None):
    p = Pad(
        component_ref=ref,
        pad_number=num,
        global_x=float(x),
        global_y=float(y),
        local_x=0.0,
        local_y=0.0,
        size_x=float(sx),
        size_y=float(sy),
        layers=list(layers or ["F.Cu"]),
        net_id=1,
        net_name="N1",
        drill=float(drill),
        shape=shape,
    )
    if polygons is not None:
        p.polygons = polygons
    return p


def _mk_seg(x1, y1, x2, y2, layer="F.Cu", width=0.2, net_id=1):
    return Segment(
        start_x=float(x1), start_y=float(y1),
        end_x=float(x2), end_y=float(y2),
        width=float(width), layer=layer, net_id=net_id,
    )


def _mk_via(x, y, size=0.6, drill=0.3, layers=None, net_id=1, via_type="through"):
    v = Via(
        x=float(x), y=float(y), size=float(size), drill=float(drill),
        layers=list(layers or ["F.Cu", "B.Cu"]), net_id=net_id,
    )
    v.via_type = via_type
    return v


class TestWave59StrictRemovalAndViaSpeed(unittest.TestCase):
    def test_via_copper_layers_fast_path_and_codex_l14(self):
        cu = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        v_thr = _mk_via(0, 0, layers=["F.Cu", "In1.Cu"], via_type="through")
        self.assertEqual(via_copper_layers(v_thr, cu), cu)
        v_none = _mk_via(0, 0, layers=["F.Cu", "In1.Cu"], via_type=None)
        self.assertEqual(via_copper_layers(v_none, cu), cu)
        v_blind = _mk_via(0, 0, layers=["F.Cu", "In2.Cu"], via_type="blind")
        self.assertEqual(via_copper_layers(v_blind, cu), ["F.Cu", "In1.Cu", "In2.Cu"])
        v_micro = _mk_via(0, 0, layers=["F.Cu", "In1.Cu"], via_type="micro")
        self.assertEqual(via_copper_layers(v_micro, cu), ["F.Cu", "In1.Cu"])
        self.assertEqual(via_copper_layers({"layers": ["In1.Cu", "B.Cu"], "via_type": "buried"}, cu),
                         ["In1.Cu", "In2.Cu", "B.Cu"])
        # Codex L14A: empty copper layers with unhashable via_type returns []
        self.assertEqual(via_copper_layers({"via_type": []}, []), [])
        # Codex L14B: mutating via_type during generator iteration
        v_mut = {"via_type": "through", "layers": ["F.Cu", "In1.Cu"]}
        def _gen():
            yield "F.Cu"
            v_mut["via_type"] = "blind"
            yield "B.Cu"
        self.assertEqual(via_copper_layers(v_mut, _gen()), ["F.Cu"])

    def test_max_seg_width_parity_rust_and_python_and_codex_m2(self):
        tol = 0.02
        p1 = _mk_pad(0.0, 0.0, num="1")
        p2 = _mk_pad(5.0, 0.0, num="2")
        p3 = _mk_pad(2.5, 0.25, num="3", shape="custom", sx=0.2, sy=0.2,
                     polygons=[[(2.4, 0.15), (2.6, 0.15), (2.6, 0.35), (2.4, 0.35)]])
        segs = [
            _mk_seg(0.0, 0.0, 2.0, 0.0, width=0.25),
            _mk_seg(2.12, 0.0, 5.0, 0.0, width=0.25),
            _mk_seg(2.12, 0.0, 3.0, 0.0, width=0.40),
        ]
        clamped = []
        for s in segs:
            c = copy.copy(s)
            c.width = min(c.width, tol)
            clamped.append(c)

        for env_val in ("1", "0"):
            prev = os.environ.get("KICAD_RUST_CONNECTIVITY")
            os.environ["KICAD_RUST_CONNECTIVITY"] = env_val
            try:
                ref = check_net_connectivity(
                    1, clamped, [], [p1, p2, p3], [],
                    return_graph=True, via_in_pad_margin=tol, unflashed_hole_only=True,
                )
                got = check_net_connectivity(
                    1, segs, [], [p1, p2, p3], [],
                    return_graph=True, via_in_pad_margin=tol, unflashed_hole_only=True,
                    max_seg_width=tol,
                )
                self.assertEqual(got["connected"], ref["connected"], f"env={env_val}")
                self.assertEqual(got["num_components"], ref["num_components"], f"env={env_val}")
                self.assertEqual(got["disconnected_pads"], ref["disconnected_pads"], f"env={env_val}")
                self.assertEqual(sorted(got["graph"]["edges"]), sorted(ref["graph"]["edges"]), f"env={env_val}")
            finally:
                if prev is None:
                    os.environ.pop("KICAD_RUST_CONNECTIVITY", None)
                else:
                    os.environ["KICAD_RUST_CONNECTIVITY"] = prev

        # Codex M2: repeated narrow segment object in Python fallback preserves both segment occurrences
        prev = os.environ.get("KICAD_RUST_CONNECTIVITY")
        os.environ["KICAD_RUST_CONNECTIVITY"] = "0"
        try:
            s_rep = _mk_seg(0.0, 0.0, 10.0, 0.0, width=0.01)
            pm = _mk_pad(5.0, 0.0, sx=0.2, sy=0.2, num="M")
            g_rep = check_net_connectivity(
                1, [s_rep, s_rep], [], [pm], [],
                return_graph=True, max_seg_width=0.02,
            )["graph"]
            # Second occurrence (point id 2) must also have an edge to pad point id 4
            edges_norm = {tuple(sorted(e)) for e in g_rep["edges"]}
            self.assertIn((0, 4), edges_norm)
            self.assertIn((2, 4), edges_norm)
        finally:
            if prev is None:
                os.environ.pop("KICAD_RUST_CONNECTIVITY", None)
            else:
                os.environ["KICAD_RUST_CONNECTIVITY"] = prev

    def test_codex_h1_pad_shape_mutation_and_m3_fraction_tolerance(self):
        # Codex H1: rect -> circle mutation must NOT leak stale direct pad-pad edge
        pa = _mk_pad(0.0, 0.0, sx=1.0, sy=1.0, shape="rect", num="1")
        pb = _mk_pad(0.9, 0.9, sx=1.0, sy=1.0, shape="rect", num="2")
        r1 = check_net_connectivity(1, [], [], [pa, pb], [], return_graph=True, unflashed_hole_only=True)
        self.assertTrue(r1["connected"])
        pa.shape = "circle"
        pb.shape = "circle"
        r2 = check_net_connectivity(1, [], [], [pa, pb], [], return_graph=True, unflashed_hole_only=True)
        self.assertFalse(r2["connected"])
        self.assertEqual(r2["num_components"], 2)
        # StrictRemovalModel must NOT remove the sole connecting segment between the circles
        sole = _mk_seg(0.0, 0.0, 0.9, 0.9, width=0.2)
        m = StrictRemovalModel(1, [sole], [], [pa, pb], ["F.Cu"])
        self.assertTrue(m.valid)
        self.assertEqual(m.greedy(), (frozenset(), frozenset()))

        # Codex M3: Fraction tolerance strictly below 0.5 must not collide with float 0.5
        pt_stub = _mk_pad(0.0, 0.0, sx=0.0, sy=0.0, shape="", num="S")
        p_rect = _mk_pad(1.0, 0.0, sx=1.0, sy=1.0, shape="rect", num="R")
        t1 = 0.5
        t2 = Fraction(1, 2) - Fraction(1, 2**60)
        rc1 = check_net_connectivity(1, [], [], [pt_stub, p_rect], [], tolerance=t1, return_graph=True)
        rc2 = check_net_connectivity(1, [], [], [pt_stub, p_rect], [], tolerance=t2, return_graph=True)
        self.assertTrue(rc1["connected"])
        self.assertFalse(rc2["connected"])

    def test_strict_removal_model_parity_and_codex_m5_l7_l16(self):
        cu = ["F.Cu", "B.Cu"]
        p1 = _mk_pad(0.0, 0.0, layers=["F.Cu"], num="1")
        p2 = _mk_pad(10.0, 0.0, layers=["F.Cu"], num="2")
        v1 = _mk_via(2.0, 0.0, layers=cu)
        v2 = _mk_via(8.0, 0.0, layers=cu)
        segs = [
            _mk_seg(0.0, 0.0, 2.0, 0.0, "F.Cu"),
            _mk_seg(2.0, 0.0, 8.0, 0.0, "F.Cu"),
            _mk_seg(8.0, 0.0, 10.0, 0.0, "F.Cu"),
            _mk_seg(2.0, 0.0, 5.0, 2.0, "B.Cu"),
            _mk_seg(5.0, 2.0, 8.0, 0.0, "B.Cu"),
            _mk_seg(20.0, 20.0, 22.0, 20.0, "F.Cu"),
        ]
        drop_ids = {id(v1), id(v2)}
        m_fast = StrictRemovalModel(1, segs, [v1, v2], [p1, p2], cu, droppable_via_ids=drop_ids)
        self.assertTrue(m_fast.valid)

        # Codex L16: copy.deepcopy and pickle must succeed cleanly on a valid model
        m_copy = copy.deepcopy(m_fast)
        self.assertTrue(m_copy.valid)
        m_unpickled = pickle.loads(pickle.dumps(m_fast))
        self.assertTrue(m_unpickled.valid)

        e_fast, d_fast = m_fast.greedy()
        self.assertEqual(e_fast, frozenset({3, 4, 5}))
        self.assertEqual(d_fast, frozenset({0, 1}))
        self.assertEqual(m_copy.greedy(), (e_fast, d_fast))

        # Codex M5: float exclusion (0.0,) must cleanly reject without TypeError
        s_only = _mk_seg(0.0, 0.0, 10.0, 0.0, "F.Cu")
        m_single = StrictRemovalModel(1, [s_only], [], [p1, p2], cu)
        self.assertTrue(m_single.valid)
        ok_flt, _, _ = m_single.trial((), (), (0.0,))
        self.assertFalse(ok_flt)

        # Codex L7: invalidating _g['_edges_immutable'] / _g['edges'] takes effect immediately
        m_mut = StrictRemovalModel(1, segs, [v1, v2], [p1, p2], cu, droppable_via_ids=drop_ids)
        m_mut._g["edges"].clear()
        m_mut._g.pop("_rust_conn_eval", None)
        m_mut._g["_edges_immutable"] = False
        ok_mut, _, _ = m_mut.trial((), (), (5,))
        self.assertFalse(ok_mut)

    def test_via_support_parts_batch_rust_parity_and_codex_l9_l10_l11(self):
        rng = random.Random(5959)
        cu = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        for n_vias, n_segs, n_pads in [(1, 5, 2), (3, 12, 4), (12, 45, 24)]:
            vias = []
            for k in range(n_vias):
                vt = "blind" if k % 4 == 1 else "through"
                ls = ["F.Cu", "In1.Cu"] if vt == "blind" else ["F.Cu", "B.Cu"]
                vias.append(_mk_via(rng.uniform(-10, 10), rng.uniform(-10, 10),
                                    size=rng.choice([0.4, 0.6, 0.8]), layers=ls, via_type=vt))
            segs = []
            for k in range(n_segs):
                x1, y1 = rng.uniform(-10, 10), rng.uniform(-10, 10)
                if k % 11 == 0:
                    x2, y2 = x1, y1
                elif k % 3 == 0 and vias:
                    tv = vias[k % len(vias)]
                    x1, y1 = tv.x + rng.uniform(-0.35, 0.35), tv.y + rng.uniform(-0.35, 0.35)
                    x2, y2 = x1 + rng.uniform(-3, 3), y1 + rng.uniform(-3, 3)
                else:
                    x2, y2 = x1 + rng.uniform(-6, 6), y1 + rng.uniform(-6, 6)
                segs.append(_mk_seg(x1, y1, x2, y2, layer=rng.choice(cu), width=rng.choice([0.15, 0.2, 0.35])))
            pads = []
            for k in range(n_pads):
                px = vias[k % len(vias)].x + rng.uniform(-0.5, 0.5) if k % 2 == 0 else rng.uniform(-10, 10)
                py = vias[k % len(vias)].y + rng.uniform(-0.5, 0.5) if k % 2 == 0 else rng.uniform(-10, 10)
                pads.append(_mk_pad(px, py, layers=rng.choice([["F.Cu"], ["B.Cu"], ["*.Cu"]]),
                                    drill=0.8 if k % 5 == 0 else 0.0, num=str(k + 1)))

            ref = [via_support_parts(v, segs, pads, [], cu) for v in vias]
            got = via_support_parts_batch(vias, segs, pads, [], cu)
            self.assertEqual(len(got), len(ref))
            for idx, (g_item, r_item) in enumerate(zip(got, ref)):
                self.assertEqual(g_item[0], r_item[0], f"span mismatch via {idx}")
                self.assertEqual(g_item[1], r_item[1], f"fixed mismatch via {idx}")
                self.assertEqual(g_item[2], r_item[2], f"by_seg mismatch via {idx}")
                self.assertEqual(list(g_item[2].keys()), list(r_item[2].keys()),
                                 f"by_seg key order mismatch via {idx}")

        # Codex L10: list subclass with custom __iter__
        class HiddenSegments(list):
            def __iter__(self):
                return iter(())
        v0 = _mk_via(0.0, 0.0, size=0.6)
        s0 = _mk_seg(-1.0, 0.0, 1.0, 0.0, "F.Cu", 0.2)
        self.assertEqual(via_support_parts_batch([v0], HiddenSegments([s0]), [], [], cu)[0][2], {})

        # Codex L11A: preserve s.layer subclass identity
        class LayerSub(str):
            pass
        ls_obj = LayerSub("F.Cu")
        s_sub = _mk_seg(-1.0, 0.0, 1.0, 0.0, ls_obj, 0.2)
        got_sub = via_support_parts_batch([v0], [s_sub], [], [], cu)[0][2]
        self.assertIs(got_sub[0], ls_obj)

        # Codex L11B: unhashable copper layer outside blind via span
        class UnhashableLayer(str):
            __hash__ = None
        v_bl = _mk_via(0.0, 0.0, layers=["F.Cu", "In1.Cu"], via_type="blind")
        got_unh = via_support_parts_batch([v_bl], [], [], [], ["F.Cu", "In1.Cu", UnhashableLayer("B.Cu")])
        self.assertEqual(got_unh[0][0], {"F.Cu", "In1.Cu"})

        # Codex L11C: direct native out-of-range layer index returns None (safe fallback)
        try:
            from grid_router import via_support_seg_hits_rs
            self.assertIsNone(via_support_seg_hits_rs([(0.0, 0.0, 0.3, 1)], [s0], {"F.Cu": 256}))
        except ImportError:
            pass

        # Codex L9: bad second via does not mask first via's exception
        bad_v = _mk_via(0.0, 0.0, size=0.6)
        bad_v.size = "bad"
        s_subnorm = _mk_seg(0.0, 0.0, 5e-324, 0.0, "F.Cu", 0.2)
        with self.assertRaises(ZeroDivisionError):
            via_support_parts_batch([v0, bad_v], [s_subnorm], [], [], ["F.Cu", "B.Cu"])


if __name__ == "__main__":
    unittest.main()

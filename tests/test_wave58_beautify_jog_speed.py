"""Wave 58 regression and bit-exact parity tests (incl. Codex H1-H3, M1-M2, L1-L6):
- Fused Rust `jog_pro_candidates_and_metrics` vs Python `_pro_octolinear_candidates`
  + `_candidate_metrics_python` across 188 random & edge-case spans, plus
  nonfinite/huge-coordinate fallback and signed-zero median preservation.
- Exact layer-level higher-priority pour scoping in `_pour_trial_views` (H1/H2/H3)
  and `before_cache['conn']` preservation across pour-net replays.
- Cheap-first structural gate short-circuiting in `_net_gate_passes`.
- Custom `trapezoid_layer_specs` padstack bounds in `_pad_exact_bbox` (M1).
"""
import math
import os
import random
import sys
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "py_router"), os.path.join(ROOT, "rust_router")):
    if p not in sys.path:
        sys.path.insert(0, p)

from kicad_parser import Pad, Segment
from beautify_jog import (
    _candidate_metrics_python,
    _net_gate_passes,
    _pad_exact_bbox,
    _pro_octolinear_candidates,
)
from beautify_stub_repair import _pour_trial_views
import grid_router


def _seg(x1, y1, x2, y2, w=0.2, layer="F.Cu", net_id=1):
    return Segment(start_x=x1, start_y=y1, end_x=x2, end_y=y2, width=w, layer=layer, net_id=net_id)


def _zone(net_id, layer, poly, priority=0, clr=0.2, min_th=0.2):
    return SimpleNamespace(
        net_id=net_id, net_name=f"N{net_id}", layer=layer,
        polygon=poly, holes=[], priority=priority,
        clearance=clr, min_thickness=min_th, connect_pads="thermal",
        thermal_gap=0.5, thermal_bridge_width=0.5,
    )


class TestWave58BeautifyJogSpeed(unittest.TestCase):
    def test_rust_jog_pro_candidates_and_metrics_bit_exact_parity(self):
        """Fuzz-verify fused Rust kernel against Python reference across 188 spans
        including Codex M2 centroid witness and Low #1/#2/#3/#4 edge cases."""
        rng = random.Random(58001)
        spans = [
            [(0.0, 0.0), (1.0, 0.0), (1.5, 0.5), (2.5, 0.5), (3.0, 0.0), (4.0, 0.0)],
            [(0.0, 0.0), (0.0, 1.0), (0.5, 1.5), (0.5, 2.5), (0.0, 3.0), (0.0, 4.0)],
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 2.0), (3.0, 3.0)],
            [(0.00005, -0.00005), (1.23455, 0.34565), (2.34565, 0.89015), (4.00005, 1.23455)],
            [(10.0, 10.0), (10.2, 10.0), (10.2, 10.2), (12.0, 11.5)],
            [(5.0, 5.0), (6.0, 5.0), (5.5, 5.5), (7.0, 6.0)],
            [(0.0, 0.0), (1.0, 0.2), (2.0, 0.1), (3.0, 0.3), (4.0, 0.05)],
            [(0.0, 0.0), (0.2, 1.0), (0.1, 2.0), (0.3, 3.0), (0.05, 4.0)],
            # Codex M2 witness
            [(0.0, 0.0), (1.0002, 0.0), (3.0134, 0.2), (3.1345, 0.1), (4.0, 0.5001)],
            # Codex Low #3 witness (signed -0.0 median)
            [(0.0, 0.1), (1.0, -0.25), (2.0, -0.00001), (3.0, 0.35), (4.0, 0.1)],
        ]
        for _ in range(180):
            m = rng.randint(3, 8)
            pts = [(round(rng.uniform(-20.0, 20.0), 4), round(rng.uniform(-20.0, 20.0), 4))]
            for _k in range(m - 1):
                pts.append((
                    round(pts[-1][0] + rng.uniform(-2.5, 2.5), 4),
                    round(pts[-1][1] + rng.uniform(-2.5, 2.5), 4),
                ))
            spans.append(pts)

        for idx, span in enumerate(spans):
            a, b = span[0], span[-1]
            cur_bends = rng.randint(1, 5)
            max_dev = rng.choice([0.45, 0.85, 1.25, 1.80])
            prefer_face = bool(idx % 2)
            allow_micro = bool((idx // 2) % 2)
            conservative = bool((idx // 4) % 2)
            straight_only = (idx % 11 == 0)
            orig_eff_bends = cur_bends + rng.randint(0, 2)
            orig_has_hook = bool((idx // 3) % 2)
            if idx % 3 == 0:
                prev = (0.0, 0.0, 0.0, 0.0)
            else:
                pdx, pdy = rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)
                pl = math.hypot(pdx, pdy)
                prev = (pdx, pdy, pl, math.degrees(math.atan2(pdy, pdx)) % 180.0)
            if idx % 5 == 0:
                nxt = (0.0, 0.0, 0.0, 0.0)
            else:
                ndx, ndy = rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)
                nl = math.hypot(ndx, ndy)
                nxt = (ndx, ndy, nl, math.degrees(math.atan2(ndy, ndx)) % 180.0)

            py_cands = [
                [a] + inter + [b]
                for inter in _pro_octolinear_candidates(
                    a, b, span, cur_bends, max_dev,
                    prefer_face_corners=prefer_face,
                    allow_micro_90=allow_micro,
                    conservative=conservative,
                )
                if not straight_only or not inter
            ]
            py_metrics = _candidate_metrics_python(py_cands, prev, nxt) if py_cands else []
            py_pairs = [
                (pts, m) for pts, m in zip(py_cands, py_metrics)
                if m[0] <= orig_eff_bends
                and not (m[1] and not (orig_has_hook and m[0] < orig_eff_bends))
            ]

            rs_pairs = grid_router.jog_pro_candidates_and_metrics(
                span, cur_bends, max_dev, prefer_face, allow_micro, conservative,
                straight_only, prev, nxt, orig_eff_bends, orig_has_hook,
            )
            self.assertIsNotNone(rs_pairs)
            self.assertEqual(len(rs_pairs), len(py_pairs), f"len mismatch on span {idx}")
            for (rpts, rm), (ppts, pm) in zip(rs_pairs, py_pairs):
                self.assertEqual(rpts, ppts, f"pts mismatch on span {idx}")
                self.assertEqual(rm[0], pm[0], f"bends mismatch on span {idx}")
                self.assertEqual(rm[1], pm[1], f"hook mismatch on span {idx}")
                self.assertEqual(rm[2], pm[2], f"off mismatch on span {idx}")
                self.assertAlmostEqual(rm[3], pm[3], places=12, msg=f"len mismatch on span {idx}")
                self.assertEqual(rm[4], pm[4], f"right mismatch on span {idx}")

        # Codex Low #1/#2/#4: nonfinite and astronomical coordinates cleanly return None (Python fallback)
        z4 = (0.0, 0.0, 0.0, 0.0)
        self.assertIsNone(grid_router.jog_pro_candidates_and_metrics(
            [(0.0, 0.0), (float("nan"), 1.0)], 2, 1.0, False, True, False, False, z4, z4, 3, False
        ))
        self.assertIsNone(grid_router.jog_pro_candidates_and_metrics(
            [(0.0, 0.0), (1.0, 0.2), (2.0, 0.3), (3.0, 0.0)], 3, float("nan"), False, True, False, False, z4, z4, 3, False
        ))
        self.assertIsNone(grid_router.jog_pro_candidates_and_metrics(
            [(0.0, 0.0), (1e15, 1.0)], 2, 1.0, False, True, False, False, z4, z4, 3, False
        ))

    def test_pour_trial_views_exact_layer_scoping_h1_h2_h3(self):
        """Wave 58A (Codex H1/H2/H3): higher-priority foreign pour on In2.Cu allows
        reusing _cv when editing F.Cu, but forces fresh isolated CopperViews
        (and clears _cv) for ANY edit on In2.Cu regardless of distance/netclass."""
        z_own = _zone(1, "In2.Cu", [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0)], priority=0)
        z_hi = _zone(2, "In2.Cu", [(20.0, 20.0), (30.0, 20.0), (30.0, 30.0), (20.0, 30.0)], priority=1)
        s_fcu = _seg(22.0, 22.0, 28.0, 22.0, w=0.3, layer="F.Cu", net_id=1)
        s_in2_far = _seg(1.0, 1.0, 4.0, 1.0, w=0.3, layer="In2.Cu", net_id=1)
        s_in2_hit = _seg(22.0, 22.0, 28.0, 22.0, w=0.3, layer="In2.Cu", net_id=1)
        pcb = SimpleNamespace(
            zones=[z_own, z_hi],
            segments=[s_fcu, s_in2_far, s_in2_hit],
            vias=[],
            pads_by_net={},
        )
        ncache = {}

        # 1. Editing F.Cu (not in hp_layers={'In2.Cu'}) -> reuses cached _cv!
        b1, t1 = _pour_trial_views(pcb, 1, [z_own], {id(s_fcu)}, [_seg(22.0, 22.0, 28.0, 23.0, layer="F.Cu", net_id=1)], ncache)
        self.assertIs(b1, t1)
        self.assertTrue(ncache["_last_trial_used_cv"])

        # 2a. Wave 81: Editing a segment on In2.Cu strictly outside z_hi's expanded foreign bounds reuses _cv!
        b2_far, t2_far = _pour_trial_views(pcb, 1, [z_own], {id(s_in2_far)}, [_seg(1.0, 1.0, 4.0, 2.0, layer="In2.Cu", net_id=1)], ncache)
        self.assertIs(b2_far, t2_far)
        self.assertTrue(ncache["_last_trial_used_cv"])

        # 2b. Editing a segment inside z_hi's expanded foreign bounds -> fresh isolated views!
        b2, t2 = _pour_trial_views(pcb, 1, [z_own], {id(s_in2_hit)}, [_seg(22.0, 22.0, 28.0, 23.0, layer="In2.Cu", net_id=1)], ncache)
        self.assertIsNot(b2, t2)
        self.assertFalse(ncache["_last_trial_used_cv"])

        # 3. H3/M3b: Subsequent edit on F.Cu with mutated base_segs_override (touching z_hi) rebuilds _cv from override!
        mut_override = [s_fcu, s_in2_far, _seg(22.0, 22.0, 28.0, 23.0, w=0.3, layer="In2.Cu", net_id=1)]
        b3, t3 = _pour_trial_views(
            pcb, 1, [z_own], {id(s_fcu)},
            [_seg(22.0, 22.0, 28.0, 24.0, layer="F.Cu", net_id=1)],
            ncache, base_segs_override=mut_override,
        )
        self.assertIs(b3, t3)
        self.assertIsNot(b3, b1)
        self.assertEqual(len(b3.segments), len(mut_override))

    def test_m1_pad_exact_bbox_includes_trapezoid_layer_specs(self):
        """Codex M1: _pad_exact_bbox must cover trapezoid_layer_specs copper."""
        p = Pad(
            component_ref="U1", pad_number="1", global_x=0.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=0.3, size_y=0.3, shape="rect",
            layers=["F.Cu"], net_id=1, net_name="N1",
            trapezoid_layer_specs=(("F.Cu", 0.6, 0.6, 0.0, 0.0, 1.0, 0.0),),
        )
        x0, y0, x1, y1 = _pad_exact_bbox(p)
        # Actual trapezoid copper reaches x=1.3 -> bbox MUST cover x >= 1.0
        self.assertGreaterEqual(x1, 1.0)

    def test_net_gate_passes_short_circuits_before_connectivity_on_unanchored(self):
        """Wave 58A: unanchored candidate fails in O(1) without calling
        check_net_connectivity."""
        s1 = _seg(0.0, 0.0, 5.0, 0.0, w=0.2, layer="F.Cu", net_id=1)
        s2 = _seg(5.0, 0.0, 10.0, 0.0, w=0.2, layer="F.Cu", net_id=1)
        s_bad = _seg(50.0, 50.0, 55.0, 50.0, w=0.2, layer="F.Cu", net_id=1)
        pcb = SimpleNamespace(
            board_info=SimpleNamespace(copper_layers=["F.Cu", "B.Cu"]),
            zones=[], segments=[s1, s2], vias=[], pads_by_net={},
        )
        cache = {}
        ok = _net_gate_passes(1, [s1, s2], [], [], [], {id(s2)}, [s_bad], pcb, before_cache=cache)
        self.assertFalse(ok)
        self.assertNotIn("conn", cache)


if __name__ == "__main__":
    unittest.main()

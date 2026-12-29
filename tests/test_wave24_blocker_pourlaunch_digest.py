"""Wave 24 unit & parity tests:
- find_route_blocker_from_frontier_rs vs pure-Python fallback
- vectorized _pour_launch_region_cells vs scalar loop (incl. tie-preserving _NBEST cutoff)
- fast_domain_pad_digest structural hashing & in-place mutation invalidation
- trusted-scope O(1) fast paths in _get_pfm_copper_grid & _get_domain_moat_copper_grid
"""
import math
import os
import random
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "py_router"))
sys.path.insert(0, os.path.join(_ROOT, "rust_router"))

import grid_router
import plane_blocker_detection as pbd
import pairwise_clearances as pc
import clearance_core as cc
import plane_fill_model as pfm
from routing_config import GridRouteConfig


def _make_seg(nid, sx, sy, ex, ey, width=0.14, layer="F.Cu"):
    return SimpleNamespace(
        net_id=nid, start_x=sx, start_y=sy, end_x=ex, end_y=ey,
        width=width, layer=layer,
    )


def _make_via(nid, x, y, size=0.36, drill=0.20):
    return SimpleNamespace(net_id=nid, x=x, y=y, size=size, drill=drill)


def _make_pad(gx, gy, sx=0.5, sy=0.5, drill=0.0, pad_type="smd", layers=None):
    return SimpleNamespace(
        global_x=gx, global_y=gy, size_x=sx, size_y=sy,
        drill=drill, pad_type=pad_type,
        layers=["F.Cu"] if layers is None else layers,
    )


def _call_py_blocker(pcb_data, blocked_cells, exclude_net_id, config, protected=None):
    with patch.object(grid_router, "find_route_blocker_from_frontier_rs", side_effect=ImportError):
        # Force fallback by patching module attribute via sys.modules
        orig = getattr(grid_router, "find_route_blocker_from_frontier_rs")
        try:
            delattr(grid_router, "find_route_blocker_from_frontier_rs")
            return pbd.find_route_blocker_from_frontier(
                blocked_cells, pcb_data, config, exclude_net_id, protected_net_ids=protected
            )
        finally:
            setattr(grid_router, "find_route_blocker_from_frontier_rs", orig)


class TestWave24BlockerFrontierRs(unittest.TestCase):
    def test_random_parity_segments_vias_ties_and_protected(self):
        rng = random.Random(2401)
        for trial in range(40):
            step = rng.choice([0.05, 0.1, 0.125])
            cfg = GridRouteConfig(
                grid_step=step,
                track_width=rng.choice([0.14, 0.2]),
                clearance=rng.choice([0.1, 0.15]),
                via_size=rng.choice([0.36, 0.5]),
            )
            segs = []
            for _ in range(rng.randint(1, 25)):
                nid = rng.randint(1, 6)
                sx = round(rng.uniform(0.0, 10.0), 3)
                sy = round(rng.uniform(0.0, 10.0), 3)
                ex = round(rng.uniform(0.0, 10.0), 3)
                ey = round(rng.uniform(0.0, 10.0), 3)
                w = rng.choice([0.0, None, 0.12, 0.25, 0.5])
                layer = rng.choice(["F.Cu", "B.Cu", "In1.Cu"])
                segs.append(_make_seg(nid, sx, sy, ex, ey, width=w, layer=layer))
            vias = []
            for _ in range(rng.randint(0, 15)):
                nid = rng.randint(1, 6)
                vx = round(rng.uniform(0.0, 10.0), 3)
                vy = round(rng.uniform(0.0, 10.0), 3)
                sz = rng.choice([0.0, None, 0.3, 0.6])
                vias.append(_make_via(nid, vx, vy, size=sz))
            blocked = []
            for _ in range(rng.randint(5, 60)):
                gx = rng.randint(0, int(10.0 / step))
                gy = rng.randint(0, int(10.0 / step))
                lay = rng.choice([0, 0, 0, 1, 2])
                blocked.append((gx, gy, lay))
            # Add intentional duplicate entries
            if blocked:
                blocked.append(blocked[0])

            nets = {i: SimpleNamespace(name=f"N{i}") for i in range(1, 7)}
            pcb = SimpleNamespace(segments=segs, vias=vias, nets=nets)
            excl = rng.randint(1, 6)
            prot = {rng.randint(1, 6)} if rng.random() < 0.4 else set()

            got_rs = pbd.find_route_blocker_from_frontier(
                blocked, pcb, cfg, excl, protected_net_ids=prot
            )
            got_py = _call_py_blocker(pcb, blocked, excl, cfg, protected=prot)
            self.assertEqual(got_rs, got_py, f"mismatch on trial {trial}")

    def test_exact_tie_breaking_kind_and_index(self):
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.1, clearance=0.1, via_size=0.2)
        # Net 2 via at (5,5), Net 3 seg at (5,5)-(5,5), Net 4 seg at (5,5)-(5,5)
        # Segment beats via on equal count; earlier segment index beats later.
        segs = [
            _make_seg(4, 5.0, 5.0, 5.0, 5.0, width=0.1),
            _make_seg(3, 5.0, 5.0, 5.0, 5.0, width=0.1),
        ]
        vias = [_make_via(2, 5.0, 5.0, size=0.2)]
        blocked = [(50, 50, 0)]
        pcb = SimpleNamespace(segments=segs, vias=vias, nets={})
        self.assertEqual(pbd.find_route_blocker_from_frontier(blocked, pcb, cfg, 99), 4)
        self.assertEqual(
            pbd.find_route_blocker_from_frontier(blocked, pcb, cfg, 99, protected_net_ids={4}),
            3,
        )
        self.assertEqual(
            pbd.find_route_blocker_from_frontier(blocked, pcb, cfg, 99, protected_net_ids={4, 3}),
            2,
        )
        self.assertIsNone(
            pbd.find_route_blocker_from_frontier(blocked, pcb, cfg, 99, protected_net_ids={4, 3, 2})
        )

    def test_huge_bbox_hashset_fallback_and_non_zero_layer_only(self):
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.1, clearance=0.1, via_size=0.2)
        pcb = SimpleNamespace(
            segments=[_make_seg(7, 100.0, 100.0, 100.2, 100.0, width=0.1)],
            vias=[],
            nets={},
        )
        # Span 2000 x 2000 = 4,000,000 > 262,144 -> triggers FxHashSet path
        blocked = [(0, 0, 0), (2000, 2000, 0), (1001, 1000, 0)]
        self.assertEqual(pbd.find_route_blocker_from_frontier(blocked, pcb, cfg, 1), 7)
        self.assertEqual(_call_py_blocker(pcb, blocked, 1, cfg), 7)
        # Non-zero layers only -> None
        self.assertIsNone(pbd.find_route_blocker_from_frontier([(1001, 1000, 1)], pcb, cfg, 1))

    def test_non_finite_bad_attr_i64min_float_exclude_and_generator_fallback(self):
        bad_seg = _make_seg(2, float("nan"), 0.0, 1.0, 1.0)
        res = grid_router.find_route_blocker_from_frontier_rs(
            [(0, 0, 0)], [bad_seg], [], 1, 0.1, 0.14, 0.1, 0.36
        )
        self.assertIsNone(res)
        bad_nid = _make_seg("not_an_int", 0.0, 0.0, 1.0, 1.0)
        res2 = grid_router.find_route_blocker_from_frontier_rs(
            [(0, 0, 0)], [bad_nid], [], 1, 0.1, 0.14, 0.1, 0.36
        )
        self.assertIsNone(res2)
        # L8: i64::MIN coordinate must return None cleanly (no panic/wrap)
        res3 = grid_router.find_route_blocker_from_frontier_rs(
            [(-(1 << 63), 0, 0)], [], [], 1, 0.1, 0.14, 0.1, 0.36
        )
        self.assertIsNone(res3)
        # L5: float exclude_net_id=1.5 must NOT truncate to 1 and exclude net 1
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.1, clearance=0.1, via_size=0.2)
        pcb = SimpleNamespace(
            segments=[_make_seg(1, 5.0, 5.0, 5.0, 5.0, width=0.1)], vias=[], nets={}
        )
        self.assertEqual(pbd.find_route_blocker_from_frontier([(50, 50, 0)], pcb, cfg, 1.5), 1)
        # L6: one-shot generator blocked_cells must not be consumed before fallback
        gen = (c for c in [(50, 50, 0)])
        self.assertEqual(pbd.find_route_blocker_from_frontier(gen, pcb, cfg, 99), 1)


class TestWave24PourLaunchVectorized(unittest.TestCase):
    def test_tie_preserving_argpartition_matches_scalar_reference(self):
        rng = random.Random(2402)
        _DEEP_MM = 0.6
        _FRAG_MM = 1.5
        _NBEST = 12
        for trial in range(25):
            nx, ny = 45, 45
            cell = 0.1
            x0, y0 = -2.0, 3.0
            i0, j0 = rng.randint(0, 5), rng.randint(0, 5)
            win = np.zeros((nx, ny), dtype=np.int32)
            # Create symmetric patches so many cells have exact tied distances/scores
            for x in range(nx):
                for y in range(ny):
                    if (x - 22) ** 2 + (y - 22) ** 2 <= 18 ** 2:
                        win[x, y] = 1
            dep = np.minimum(
                np.minimum(np.arange(nx)[:, None], np.arange(nx - 1, -1, -1)[:, None]),
                np.minimum(np.arange(ny)[None, :], np.arange(ny - 1, -1, -1)[None, :]),
            ).astype(np.int32)
            sx = x0 + (22 + i0) * cell
            sy = y0 + (22 + j0) * cell
            r = rng.choice([0.5, 1.2, 2.5])
            li = 2

            # Reference scalar loop
            xi, yi = np.nonzero(win == 1)
            ref = []
            for a, b in zip(xi, yi):
                fx = x0 + float(a + i0) * cell
                fy = y0 + float(b + j0) * cell
                d2 = (fx - sx) ** 2 + (fy - sy) ** 2
                if d2 > r * r:
                    continue
                dmm = float(dep[a, b]) * cell
                frag = max(0.0, 1.0 - dmm / _DEEP_MM)
                ref.append((d2 ** 0.5 + _FRAG_MM * frag, fx, fy, li))
            ref.sort()
            ref_top = ref[:_NBEST]

            # Vectorized implementation (same code as single_ended_routing.py)
            got = []
            if len(xi):
                fx_a = x0 + (xi + i0).astype(np.float64) * cell
                fy_a = y0 + (yi + j0).astype(np.float64) * cell
                d2_a = (fx_a - sx) ** 2 + (fy_a - sy) ** 2
                keep = d2_a <= (r * r)
                if keep.any():
                    kidx = np.flatnonzero(keep)
                    d2_k = d2_a[kidx]
                    dmm_k = dep[xi[kidx], yi[kidx]].astype(np.float64) * cell
                    frag_k = np.maximum(0.0, 1.0 - dmm_k / _DEEP_MM)
                    sc_k = np.sqrt(d2_k) + _FRAG_MM * frag_k
                    if len(sc_k) > _NBEST:
                        part = np.argpartition(sc_k, _NBEST - 1)
                        cut = float(sc_k[part[_NBEST - 1]])
                        sel = np.flatnonzero(sc_k <= cut)
                        sc_k = sc_k[sel]
                        fx_k = fx_a[kidx[sel]]
                        fy_k = fy_a[kidx[sel]]
                    else:
                        fx_k = fx_a[kidx]
                        fy_k = fy_a[kidx]
                    got.extend(zip(sc_k.tolist(), fx_k.tolist(), fy_k.tolist(), [li] * len(sc_k)))
            got.sort()
            got_top = got[:_NBEST]
            self.assertEqual(got_top, ref_top, f"mismatch on trial {trial}")


class TestWave24PadDigestAndTrustedCaches(unittest.TestCase):
    def test_fast_domain_pad_digest_detects_all_mutations(self):
        p1 = _make_pad(1.0, 2.0, 0.5, 0.6, drill=0.0, pad_type="smd", layers=["F.Cu"])
        p2 = _make_pad(3.0, 4.0, 0.8, 0.8, drill=0.3, pad_type="thru_hole", layers=["*.Cu"])
        p3 = _make_pad(9.0, 9.0)
        pads_by_net = {1: [p1], 2: [p2], 3: [p3], 4: []}

        d0 = grid_router.fast_domain_pad_digest(pads_by_net, frozenset({1, 2, 4}))
        self.assertIsNotNone(d0)
        # Order/duplicates of net_ids don't change digest
        d0_b = grid_router.fast_domain_pad_digest(pads_by_net, [2, 1, 2, 4])
        self.assertEqual(d0, d0_b)

        # Unrelated net 3 mutation does NOT change digest
        p3.global_x = 99.0
        self.assertEqual(grid_router.fast_domain_pad_digest(pads_by_net, frozenset({1, 2})), d0)

        # Every field mutation on included pad DOES change digest
        p1.drill = 0.25
        d1 = grid_router.fast_domain_pad_digest(pads_by_net, frozenset({1, 2}))
        self.assertNotEqual(d1, d0)

        p1.global_x = 1.001
        d2 = grid_router.fast_domain_pad_digest(pads_by_net, frozenset({1, 2}))
        self.assertNotEqual(d2, d1)

        p1.pad_type = "thru_hole"
        d3 = grid_router.fast_domain_pad_digest(pads_by_net, frozenset({1, 2}))
        self.assertNotEqual(d3, d2)

        p1.layers.append("B.Cu")
        d4 = grid_router.fast_domain_pad_digest(pads_by_net, frozenset({1, 2}))
        self.assertNotEqual(d4, d3)

        # Non-list pad container returns None cleanly for Python fallback
        self.assertIsNone(grid_router.fast_domain_pad_digest({1: (p1,)}, frozenset({1})))

        # M4: missing drill/pad_type hashes identically to default 0.0 / "";
        # missing layers returns None so Python raises AttributeError identically.
        p_explicit = _make_pad(1.0, 2.0, 0.5, 0.6, drill=0.0, pad_type="", layers=["F.Cu"])
        p_missing_defaults = SimpleNamespace(
            global_x=1.0, global_y=2.0, size_x=0.5, size_y=0.6, layers=["F.Cu"]
        )
        self.assertEqual(
            grid_router.fast_domain_pad_digest({1: [p_explicit]}, frozenset({1})),
            grid_router.fast_domain_pad_digest({1: [p_missing_defaults]}, frozenset({1})),
        )
        p_missing_layers = SimpleNamespace(
            global_x=1.0, global_y=2.0, size_x=0.5, size_y=0.6, drill=0.0, pad_type=""
        )
        self.assertIsNone(
            grid_router.fast_domain_pad_digest({1: [p_missing_layers]}, frozenset({1}))
        )

    def test_in_place_non_tail_mutation_invalidates_pfm_and_domain_moat_even_when_trust_set(self):
        # H1 regression: in-place mutation of non-tail segment inside _foreign_seg_arr_trust=True
        # without bumping _copper_epoch MUST still invalidate PFM and domain moat caches.
        s0 = _make_seg(1, 0.0, 0.0, 2.0, 0.0, width=0.2, layer="F.Cu")
        s1 = _make_seg(2, 5.0, 5.0, 6.0, 5.0, width=0.2, layer="F.Cu")
        v0 = _make_via(1, 1.0, 1.0, size=0.4)
        pcb = SimpleNamespace(segments=[s0, s1], vias=[v0], _copper_epoch=1, _foreign_seg_arr_trust=True)

        g1 = pfm._get_pfm_copper_grid(pcb)
        dm1 = cc._get_domain_moat_copper_grid(pcb, frozenset({1}), frozenset({"F.Cu"}))

        s0.start_x = 10.0
        s0.end_x = 12.0
        g2 = pfm._get_pfm_copper_grid(pcb)
        dm2 = cc._get_domain_moat_copper_grid(pcb, frozenset({1}), frozenset({"F.Cu"}))
        self.assertIsNot(g1, g2)
        self.assertIsNot(dm1, dm2)


if __name__ == "__main__":
    unittest.main()

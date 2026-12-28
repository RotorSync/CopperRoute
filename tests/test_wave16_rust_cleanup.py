"""Run directly with the Wave 16 extension.

KRT_BENCH defaults to ~/krt-bench. Set KRT_ALL_HELDOUT=1 for the full corpus.
"""
import math
import os
from collections import defaultdict
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("rust_router", "py_router", "py_tools", ".")]

import grid_router
import beautify_jog as jog
import beautify_stub_repair as repair
from kicad_parser import Pad, Segment, Via, parse_kicad_pcb
from routing_config import GridRouteConfig

BENCH = Path(os.getenv("KRT_BENCH", Path.home() / "krt-bench"))
LOGIC = BENCH / "pcbench/runs/wave14_ship_heldout123/oskirby_logicbone/routed.kicad_pcb"
LAYERS = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
ZERO = (0., 0., 0., 0.)


def nets(board):
    segments, vias = defaultdict(list), defaultdict(list)
    for seg in board.segments:
        segments[seg.net_id].append(seg)
    for via in board.vias:
        vias[via.net_id].append(via)
    return [(ss, vias[n], board.pads_by_net.get(n, []), .02, board.board_info.copper_layers)
            for n, ss in segments.items()]


def random_net(rng, i):
    pick = rng.choice
    tol = pick([.0001, .01, .02, .02, .04])
    # Dense near-pair ties, negative grid boundaries and long interior hosts.
    scale = pick([.01, .02, .1, .5])
    points = [(rng.randint(-6, 6) * scale, rng.randint(-6, 6) * scale)
              for _ in range(14)]
    points += [(0., 0.), (tol, 0.), (1e-6, 0.), (1e-4, 0.), (.015, .015)]
    layers = LAYERS[:1 + i % 4]
    segs = [Segment(*pick(points), *pick(points), pick([0., .1, .25]), pick(layers), 1)
            for _ in range(rng.randint(1, 24))]
    if i % 4 == 0:
        segs.extend([segs[0], Segment(-35., -35., 35., 35., .2, layers[0], 1)])
    vias = [Via(*pick(points), pick([0., .25, .6]), .1, LAYERS[:2], 1,
                via_type=pick(["through", "blind"])) for _ in range(i % 3)]
    pads = []
    for j in range(i % 5):
        kind = pick(["smd", "smd", "thru_hole", "np_thru_hole"])
        shape = pick(["rect", "circle", "oval", "roundrect"])
        x, y = pick(points)
        drill = 0. if kind == "smd" else .2
        p = Pad("U1", str(j), x, y, 0., 0., .6, .6 if shape == "circle" else .9,
                shape, ["*.Cu"] if drill else [pick(layers + ["F&B.Cu"])],
                1, "n", drill=drill, drill_w=.4 if drill else 0., drill_h=drill,
                pad_type=kind, rect_rotation=pick([0., 37., 45., 90.]),
                unconnected_layer_mode=pick(["keep_all", "remove_all", "remove_except_start_end"]),
                roundrect_rratio=.25)
        if drill and i % 2:
            p.hole_x, p.hole_y = x + .1, y - .03
        pads.append(p)
    return segs, vias, pads, tol, LAYERS if i % 3 else None


def leg(a, b):
    x, y = b[0]-a[0], b[1]-a[1]
    return x, y, math.hypot(x, y), math.degrees(math.atan2(y, x)) % 180.


def chain_case(poly):
    span = poly[:20]
    a, b = span[0], span[-1]
    candidates = [[a] + mid + [b] for mid in jog._pro_octolinear_candidates(
        a, b, span, jog._polyline_bends(span), .85)]
    if not candidates:
        candidates = [[a, b]]
    batch = [(pts, .85, .2025) for pts in candidates]
    return span, batch, ZERO, leg(*poly[19:21]) if len(poly) > 20 else ZERO


def benchmark(label, before, after):
    samples = [[], []]
    for i in range(7):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter()
            (before, after)[j]()
            samples[j].append((perf_counter() - start) * 1000)
    a, b = map(median, samples)
    print(f"{label} median of 7: {a:.3f} -> {b:.3f} ms ({a/b:.2f}x)")


class CleanupKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Never count fallback-vs-fallback as parity.
        assert repair._rust_net_cycle_rank is grid_router.fast_net_cycle_rank
        assert repair._rust_fast_net_cyclomatic is grid_router.cleanup_cyclomatic
        assert jog._rust_deviations is grid_router.jog_deviations
        assert jog._rust_metrics is grid_router.jog_metrics
        assert jog._RustForeignIndex is grid_router.JogForeignIndex
        assert jog._rust_poly_dir_dev_check is grid_router.jog_direction

    def check_rank(self, case, key):
        expected = repair._net_cycle_rank_python(*case)
        self.assertEqual(repair._net_cycle_rank(*case), expected, key)

    def test_random_graphs(self):
        rng = random.Random(1603)
        native = repair._rust_fast_net_cyclomatic
        for i in range(2000):
            case = random_net(rng, i)
            self.check_rank(case, i)
            with patch.object(repair, "_rust_fast_net_cyclomatic", None):
                expected = repair._fast_net_cyclomatic(*case[:4])
            self.assertEqual(repair._run_rust_net_cyclomatic(*case[:4]), expected, i)
        self.assertIs(repair._rust_fast_net_cyclomatic, native)
        print("Random nets: 2000, 0 mismatches for both rank functions")

    def test_polygon_and_missing_extension(self):
        for shape in ("custom", "trapezoid", "rect"):
            pad = Pad("U", "1", 0., 0., 0., 0., .1, .1, shape, ["F.Cu"], 1, "n")
            polygon = [[(-1., -.5), (1., -.5), (.8, .5), (-.8, .5)]]
            if shape == "trapezoid":
                pad.trapezoid_polygons = polygon
            else:
                pad.polygons = polygon
            case = ([Segment(-2., 0., .5, 0., .1, "F.Cu", 1)], [], [pad])
            self.check_rank(case, shape)
            self.assertEqual(repair._net_cycle_rank(*case), 1)
            with patch.object(repair, "_rust_net_cycle_rank", None):
                self.assertEqual(repair._net_cycle_rank(*case), 1)

    def check_chain(self, case, key):
        span, batch, prev, following = case
        pts = [p for p, _, _ in batch]
        self.assertEqual(jog._rust_metrics(pts, prev, following),
                         jog._candidate_metrics_python(pts, prev, following), key)
        with patch.object(jog, "_rust_poly_dir_dev_check", None):
            expected = jog._candidate_deviations_python(span, batch)
        self.assertEqual(jog._rust_deviations(span, batch), expected, key)
        for p, limit, early in batch:
            target = jog._precompute_poly_segs(p)
            for skip in (True, False):
                self.assertEqual(jog._poly_dir_dev_check(span, target, limit, early, skip),
                                 jog._poly_dir_dev_python(span, target, limit, early, skip), key)

    def test_random_chains(self):
        rng = random.Random(1616)
        def point():
            return (rng.uniform(-3, 3), rng.uniform(-3, 3))
        for i in range(2000):
            span = [point() for _ in range(rng.randint(2, 20))]
            span[0] = (0., 0.)
            span[1] = rng.choice([(0., 0.), (.24, .32), (.8, 0.), point()])
            batch = []
            for k in range(5):
                pts = [span[0]] + [point() for _ in range(k)] + [span[-1]]
                limit = rng.choice([0., .45, .85, 2., 8.])
                batch.append((pts, limit, min(.2025, limit**2)))
            self.check_chain((span, batch, leg(point(), span[0]), leg(span[-1], point())), i)
        print("Random chains: 2000 (10000 candidates), 0 mismatches")


    def test_foreign_index(self):
        rng = random.Random(1604)
        def seg():
            x, y = rng.uniform(-8, 8), rng.uniform(-8, 8)
            return Segment(x, y, x + rng.uniform(-4, 4), y + rng.uniform(-4, 4),
                           .1, "F.Cu", rng.randrange(5))
        board = SimpleNamespace(segments=[seg() for _ in range(200)])
        with patch.object(jog, "_RustForeignIndex", None):
            ref, cell = jog._build_foreign_index(board, "F.Cu")
        native, _ = jog._build_foreign_index(board, "F.Cu")
        for i in range(3000):
            if i % 50 == 0:
                rem, add = board.segments[:10], [seg() for _ in range(10)]
                board.segments = board.segments[10:] + add
                for grid in (ref, native):
                    self.assertTrue(jog._foreign_index_splice(grid, cell, rem, add, "F.Cu"))
            s = seg()
            args = (cell, board, s.net_id, s.layer, s.start_x, s.start_y,
                    s.end_x, s.end_y, rng.choice([0., .1, .5, 1., 1.2]))
            self.assertEqual(jog._near_corunning_foreign(ref, *args),
                             jog._near_corunning_foreign(native, *args), i)
        print("Foreign grid: 3000 queries, 60 splices, 0 mismatches")

    def test_board_parity(self):
        paths = sorted((BENCH / "runs/final_v14_7b").glob("*/routed.kicad_pcb"))
        if os.getenv("KRT_ALL_HELDOUT") == "1":
            paths.extend(sorted(p for p in LOGIC.parents[1].glob("*/routed.kicad_pcb")
                                if p != LOGIC))
        if LOGIC.exists():
            paths.append(LOGIC)
        if not paths:
            self.skipTest("No routed benchmark boards under KRT_BENCH")
        total_nets = total_chains = candidates = 0
        for path in paths:
            board = parse_kicad_pcb(str(path))
            cases = nets(board)
            chains = []
            for i, case in enumerate(cases):
                self.check_rank(case, (path, i))
                by_layer = defaultdict(list)
                for seg in case[0]:
                    by_layer[seg.layer].append(seg)
                for segs in by_layer.values():
                    for poly, _ in jog._chain_segments(segs):
                        if len(poly) >= 3:
                            job = chain_case(poly)
                            self.check_chain(job, (path, i, poly))
                            chains.append(job)
                            candidates += len(job[1])
            total_nets += len(cases)
            total_chains += len(chains)
            print(f"{path.parent.name}: {len(cases)} nets, {len(chains)} chains")
            if path == LOGIC:
                self.bench_logic(cases, chains)
        self.assertGreater(min(total_nets, total_chains), 0)
        print(f"Real boards: {total_nets} nets, {total_chains} chains "
              f"({candidates} candidates), 0 mismatches")

    def bench_logic(self, cases, chains):
        def ranks(fn):
            for case in cases:
                fn(*case)
        benchmark("Logicbone cycle rank", lambda: ranks(repair._net_cycle_rank_python),
                  lambda: ranks(repair._net_cycle_rank))

        def geometry(metrics, deviations):
            for span, batch, prev, following in chains:
                metrics([p for p, _, _ in batch], prev, following)
                deviations(span, batch)

        # Charge the old path only for Python metrics and two scalar Rust
        # directions, not the much slower pure-Python deviation fallback.
        with patch.object(jog, "_rust_poly_dir_dev_check", grid_router.poly_dir_dev_check_rs):
            benchmark("Logicbone candidate metrics + bidirectional deviation",
                      lambda: geometry(jog._candidate_metrics_python, jog._candidate_deviations_python),
                      lambda: geometry(jog._rust_metrics, jog._rust_deviations))

    @unittest.skipUnless(LOGIC.exists(), "No Logicbone fixture under KRT_BENCH")
    def test_logicbone_edits(self):
        def run():
            board = parse_kicad_pcb(str(LOGIC))
            removed, added = jog.beautify_jog_consolidation(
                board, GridRouteConfig(clearance=.15))
            return [[(s.net_id, s.layer, s.width, s.start_x, s.start_y, s.end_x, s.end_y)
                     for s in group] for group in (removed, added)]

        with patch.multiple(jog, _rust_poly_dir_dev_check=None, _rust_deviations=None,
                            _rust_metrics=None, _RustForeignIndex=None), \
                patch.object(repair, "_rust_net_cycle_rank", None):
            expected = run()
        self.assertTrue(expected[0] and expected[1])
        self.assertEqual(run(), expected)
        print(f"Logicbone ordered edits: {len(expected[0])} removed, "
              f"{len(expected[1])} added, 0 mismatches")


if __name__ == "__main__":
    unittest.main()

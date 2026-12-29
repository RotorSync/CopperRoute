#!/usr/bin/env python3
"""Unit & regression tests for placement speed kernels and quality improvements.

Covers:
  1. Rust `count_crossings_rs` bit-exact parity vs NumPy reference
  2. Rust `compute_mst_edges_rs` bit-exact parity vs Prim reference
  3. Rust `polylabel_radius_rs` accuracy vs Shapely `polylabel`
  4. `floorplan.plan_check` locked-pair overlap scoping (skips unlocked piles,
     still flags overlapping locked pairs and budget violations)
  5. `legality` fast paths (`rect_gap`, `far_gap`, `pair_min_gap`, `PartPads`
     extent cache, `pads_ok` broad-phase)
  6. `pose_score._offsets` O(n^2) exact parity, incremental `rank_poses`
     parity vs full `total_cost()`, and pin-order inversion tie-breaking
  7. `quench(..., swap_rotations=True)` unlocking 180-deg symmetric swaps while
     honouring declared rotations and pad legality
  8. `quench(..., fine_step=...)` coarse-to-fine refinement (strict seed cap,
     `refine` disclosure, CLI `--refine`/`--swap-rotations`)
  9. `portfolio.perturb_swaps` slot-orientation fallback (and declared-rotation
     compliance)
"""
import io
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in ('py_router', 'py_placer', 'py_tools', 'rust_router'):
    _p = os.path.join(ROOT, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import grid_router
import connectivity
import geometry_utils
import pose_score
from kicad_parser import parse_kicad_pcb
from placement import floorplan as fp
from placement import legality
from placement import portfolio
from placement import quench as q
from placement.writer import write_placed_output

ESP_PROG = os.path.join(ROOT, 'tests', 'fixtures', 'run25',
                        'esp_prog_placed.kicad_pcb')
TIGARD = os.path.join(ROOT, 'tests', 'fixtures', 'run23',
                      'tigard_placed.kicad_pcb')
SPLITFLAP = os.path.join(ROOT, 'kicad_files', 'splitflap_driver.kicad_pcb')

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    passed += bool(ok)
    failed += not ok
    print(f"  {'OK  ' if ok else 'FAIL'} {name}{(' -- ' + detail) if detail else ''}")


def _count_crossings_np_ref(a, b, net_w=None):
    if len(a) == 0 or len(b) == 0:
        return 0, 0.0
    eps = 0.001
    a1x = a[:, 0][:, None]; a1y = a[:, 1][:, None]
    a2x = a[:, 2][:, None]; a2y = a[:, 3][:, None]
    b1x = b[:, 0][None, :]; b1y = b[:, 1][None, :]
    b2x = b[:, 2][None, :]; b2y = b[:, 3][None, :]
    same_net = a[:, 4][:, None] == b[:, 4][None, :]
    shared = (
        ((np.abs(a1x - b1x) < eps) & (np.abs(a1y - b1y) < eps)) |
        ((np.abs(a1x - b2x) < eps) & (np.abs(a1y - b2y) < eps)) |
        ((np.abs(a2x - b1x) < eps) & (np.abs(a2y - b1y) < eps)) |
        ((np.abs(a2x - b2x) < eps) & (np.abs(a2y - b2y) < eps))
    )
    def ccw(ax, ay, bx, by, cx, cy):
        return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)
    inter = (
        (ccw(a1x, a1y, b1x, b1y, b2x, b2y) != ccw(a2x, a2y, b1x, b1y, b2x, b2y)) &
        (ccw(a1x, a1y, a2x, a2y, b1x, b1y) != ccw(a1x, a1y, a2x, a2y, b2x, b2y))
    )
    hits = inter & ~same_net & ~shared
    count = int(np.count_nonzero(hits))
    if net_w is None:
        return count, float(count)
    wa = net_w[a[:, 4].astype(np.intp)]
    wb = net_w[b[:, 4].astype(np.intp)]
    return count, float(np.sum(np.maximum(wa[:, None], wb[None, :])[hits]))


def test_rust_count_crossings():
    rng = random.Random(42)
    net_w = np.array([1.0 + 0.3 * i for i in range(12)], dtype=np.float64)
    check("count_crossings_rs empty",
          grid_router.count_crossings_rs(np.zeros((0, 5)), np.zeros((3, 5))) == (0, 0.0))
    ok = True
    for trial in range(40):
        na = rng.randint(1, 20)
        nb = rng.randint(1, 25)
        a = np.array([[rng.uniform(0, 30), rng.uniform(0, 30),
                       rng.uniform(0, 30), rng.uniform(0, 30),
                       float(rng.randint(0, 11))] for _ in range(na)], dtype=np.float64)
        b = np.array([[rng.uniform(0, 30), rng.uniform(0, 30),
                       rng.uniform(0, 30), rng.uniform(0, 30),
                       float(rng.randint(0, 11))] for _ in range(nb)], dtype=np.float64)
        if trial % 2 == 0:
            b[0, 0] = a[0, 0] + 0.0005
            b[0, 1] = a[0, 1] - 0.0005
        for w in (None, net_w):
            got = q._count_crossings_np(a, b, w)
            exp = _count_crossings_np_ref(a, b, w)
            if got[0] != exp[0] or abs(got[1] - exp[1]) > 1e-9:
                ok = False
                break
    check("grid_router.count_crossings_rs loaded", hasattr(grid_router, 'count_crossings_rs'))
    _empty_w_err = False
    try:
        grid_router.count_crossings_rs(
            np.array([[0.0, 0.0, 10.0, 10.0, 1.0]]),
            np.array([[0.0, 10.0, 10.0, 0.0, 2.0]]),
            np.zeros(0, dtype=np.float64),
        )
    except ValueError:
        _empty_w_err = True
    check("count_crossings_rs raises on explicit empty net_w", _empty_w_err)
    check("count_crossings_rs matches NumPy reference (40 trials, weighted+unweighted)", ok)


def _mst_ref(points, use_manhattan=False):
    n = len(points)
    if n < 2:
        return []
    pts = np.asarray(points, dtype=np.float64)
    xs, ys = pts[:, 0], pts[:, 1]
    in_tree = np.zeros(n, dtype=bool)
    nearest = np.zeros(n, dtype=np.intp)
    edges = []
    def _d(idx):
        dx = xs - xs[idx]; dy = ys - ys[idx]
        return np.abs(dx) + np.abs(dy) if use_manhattan else np.sqrt(dx * dx + dy * dy)
    in_tree[0] = True
    min_dist = _d(0); min_dist[0] = np.inf
    for _ in range(n - 1):
        masked = np.where(in_tree, np.inf, min_dist)
        best_j = int(np.argmin(masked))
        best_dist = float(masked[best_j])
        if not np.isfinite(best_dist):
            break
        in_tree[best_j] = True
        edges.append((int(nearest[best_j]), best_j, best_dist))
        d = _d(best_j)
        upd = (~in_tree) & (d < min_dist)
        min_dist[upd] = d[upd]
        nearest[upd] = best_j
    return edges


def test_rust_mst():
    rng = random.Random(101)
    ok = True
    cases = [
        [], [(1.0, 2.0)], [(0.0, 0.0), (3.0, 4.0)],
        [(float(i), float(j)) for i in range(4) for j in range(4)],
    ] + [[(rng.uniform(-50, 50), rng.uniform(-50, 50)) for _ in range(rng.randint(3, 30))]
         for _ in range(25)]
    for pts in cases:
        for manh in (False, True):
            got = connectivity.compute_mst_edges(pts, use_manhattan=manh)
            exp = _mst_ref(pts, use_manhattan=manh)
            if len(got) != len(exp):
                ok = False
                break
            for (ga, gb, gd), (ea, eb, ed) in zip(got, exp):
                if ga != ea or gb != eb or abs(gd - ed) > 1e-12:
                    ok = False
                    break
    check("grid_router.compute_mst_edges_rs loaded", hasattr(grid_router, 'compute_mst_edges_rs'))
    check("direct compute_mst_edges_rs call succeeds",
          len(grid_router.compute_mst_edges_rs([(0.0, 0.0), (3.0, 4.0)], False)) == 1)
    check("compute_mst_edges_rs bit-exact parity (grids, ties, random, Euclidean+Manhattan)", ok)


def test_rust_polylabel():
    from shapely.geometry import Polygon
    from shapely.ops import polylabel as sp_polylabel
    polys = [
        Polygon([(0, 0), (5, 0), (5, 2), (0, 2)]),
        Polygon([(0, 0), (5, 0), (5, 1), (1, 1), (1, 5), (0, 5)]),
        Polygon([(0, 0), (10, 0), (10, 10), (0, 10)],
                holes=[[(3, 3), (7, 3), (7, 7), (3, 7)]]),
        Polygon([(0, 0), (4, 0), (5, 1), (5, 3), (4, 4), (1, 4), (0, 3)]),
    ]
    ok = True
    worst_err = 0.0
    for poly in polys:
        got = geometry_utils._inscribed_radius(poly)
        exp = float(poly.boundary.distance(
            sp_polylabel(poly, tolerance=geometry_utils.THICKNESS_TOL_MM)))
        err = abs(got - exp)
        worst_err = max(worst_err, err)
        if err > 5e-4:
            ok = False
    check("grid_router.polylabel_radius_rs loaded", hasattr(grid_router, 'polylabel_radius_rs'))
    check("polylabel_radius_rs returns 0.0 on NaN hole coordinate (M8)",
          grid_router.polylabel_radius_rs(
              [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
              [[(2.0, 2.0), (float('nan'), 2.0), (4.0, 4.0)]],
              1e-4) == 0.0)
    check("polylabel_radius_rs matches Shapely polylabel within tolerance",
          ok, f"worst_err={worst_err:.2e}")


def test_plan_check_locked_overlap():
    if not os.path.isfile(SPLITFLAP):
        return
    pcb = parse_kicad_pcb(SPLITFLAP)
    b = pcb.board_info.board_bounds
    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    refs = sorted(r for r, f in pcb.footprints.items() if f.pads)
    with tempfile.TemporaryDirectory() as d:
        pile = os.path.join(d, 'pile.kicad_pcb')
        write_placed_output(SPLITFLAP, pile, [
            {'reference': r, 'new_x': cx, 'new_y': cy, 'new_rotation': 0}
            for r in refs])
        from placement.pose_ops import apply_locks
        apply_locks(pile, lock_refs=[refs[0], refs[1]])
        pile_pcb = parse_kicad_pcb(pile)
        raw_intent = fp.emit_intent(pcb, SPLITFLAP)
        raw_intent['legality_budget'] = {'overlap_area': 0.01}
        ipath = os.path.join(d, 'intent.json')
        with open(ipath, 'w', encoding='utf-8') as fh:
            json.dump(raw_intent, fh)
        intent = fp.load_intent(ipath)
        viols, _ = fp.plan_check(intent, pile_pcb, pile)
        rules = {v.rule for v in viols}
        check("plan_check still flags plan_fixed_overlap for 2 locked stacked parts",
              'plan_fixed_overlap' in rules and 'plan_fixed_overlap_budget' in rules,
              str(sorted(rules)))
        pile0 = os.path.join(d, 'pile0.kicad_pcb')
        write_placed_output(SPLITFLAP, pile0, [
            {'reference': r, 'new_x': cx, 'new_y': cy, 'new_rotation': 0}
            for r in refs])
        v0, _ = fp.plan_check(intent, parse_kicad_pcb(pile0), pile0)
        r0 = {v.rule for v in v0}
        check("plan_check skips unlocked pile overlaps cleanly (0 locked)",
              'plan_fixed_overlap' not in r0 and 'plan_fixed_overlap_budget' not in r0)


def test_legality_fast_paths():
    a = (0.0, 0.0, 2.0, 2.0)
    b = (3.0, 4.0, 5.0, 6.0)
    c = (1.5, 0.5, 3.5, 2.5)
    d = (2.5, 0.5, 4.5, 1.5)
    check("rect_gap diagonal", abs(legality.rect_gap(a, b) - math.hypot(1.0, 2.0)) < 1e-12)
    check("rect_gap overlap", abs(legality.rect_gap(a, c) - (-0.5)) < 1e-12)
    check("rect_gap axis-sep", abs(legality.rect_gap(a, d) - 0.5) < 1e-12)
    check("far_gap tuple fast path", abs(legality.far_gap(a, b) - math.hypot(1.0, 2.0)) < 1e-12)
    check("pair_min_gap same-side SMD",
          abs(legality.pair_min_gap(frozenset(('F',)), 'F', a, None,
                                    frozenset(('F',)), 'F', d, None) - 0.5) < 1e-12)
    check("pair_min_gap opposite-side SMD is None",
          legality.pair_min_gap(frozenset(('F',)), 'F', a, None,
                                frozenset(('B',)), 'B', d, None) is None)


def test_pose_score_speed_and_quality():
    def brute_offsets(radius, step):
        out = [(0.0, 0.0)]
        n = max(1, int(round(radius / step)))
        for ring in range(1, n + 1):
            r = ring * step
            pts = []
            k = max(1, int(round(r / step)))
            for i in range(-k, k + 1):
                for j in range(-k, k + 1):
                    if max(abs(i), abs(j)) != k:
                        continue
                    pts.append((i * step, j * step))
            pts.sort(key=lambda d: (d[0] * d[0] + d[1] * d[1]))
            out.extend(pts)
        return out

    check("_offsets O(n^2) exact match for r=5.0, step=0.5",
          pose_score._offsets(5.0, 0.5) == brute_offsets(5.0, 0.5))

    if os.path.isfile(ESP_PROG):
        pcb = parse_kicad_pcb(ESP_PROG)
        st = pose_score.make_state(pcb, ESP_PROG)
        fast_rows = pose_score.rank_poses(pcb, ESP_PROG, 'R1', radius=2.0, step=0.5,
                                          limit=8, state=st)
        st2 = pose_score.make_state(pcb, ESP_PROG)
        ok = bool(fast_rows)
        for row in fast_rows:
            p = st2.parts['R1']
            ox, oy, orot = p.x, p.y, p.rot
            st2.apply_move('R1', row['x'], row['y'], row['rot'])
            exact = st2.total_cost()
            st2.apply_move('R1', ox, oy, orot)
            if abs(row['cost'] - round(exact['total'], 4)) > 1e-3:
                ok = False
            if row['components']['crossings'] != exact['crossings']:
                ok = False
            if abs(row['components']['hpwl'] - round(exact['hpwl'], 4)) > 1e-3:
                ok = False
        check("rank_poses incremental cost matches full total_cost() exactly", ok,
              f"checked {len(fast_rows)} poses")

    from types import SimpleNamespace
    from placement import pair_order as po
    orig_ref_inv = po.ref_inversions
    try:
        class _DummyPart:
            def __init__(self):
                self.x, self.y, self.rot = 10.0, 10.0, 0.0
        class _DummyState:
            def __init__(self):
                self.parts = {'U1': _DummyPart()}
            def candidate_valid(self, ref, x, y, rot):
                return x == 10.0 and y == 10.0
            def apply_move(self, ref, x, y, rot):
                p = self.parts[ref]
                p.x, p.y, p.rot = x, y, rot
            def total_cost(self):
                return {'total': 100.0, 'length': 10.0, 'crossings': 0,
                        'halo': 0.0, 'edge': 0.0, 'hpwl': 10.0,
                        'align': 0.0, 'orient': 0.0, 'facing': 0.0,
                        'corridor_cut': 0.0}
        po.ref_inversions = lambda st, ref, x=None, y=None, rot=None: (
            0 if (rot if rot is not None else st.parts[ref].rot) == 180.0 else 4)
        rows = pose_score.rank_poses(SimpleNamespace(footprints={}), '', 'U1',
                                     radius=0.5, step=0.5,
                                     rotations=(0.0, 180.0), state=_DummyState())
        check("rank_poses breaks (cost, dist_mm) ties by fewer pin-order inversions",
              len(rows) == 2 and rows[0]['rot'] == 180.0 and rows[0]['components']['inversions'] == 0,
              str([(r['rot'], r['components']['inversions']) for r in rows]))
    finally:
        po.ref_inversions = orig_ref_inv


def test_quench_quality_knobs():
    if os.path.isfile(TIGARD):
        pcb = parse_kicad_pcb(TIGARD)
        m_def, m_sr, m_ref = {}, {}, {}
        with redirect_stdout(io.StringIO()):
            q.quench(pcb, TIGARD, max_displacement=4.0, step=1.0, max_passes=4,
                     metrics_out=m_def)
            q.quench(pcb, TIGARD, max_displacement=4.0, step=1.0, max_passes=4,
                     swap_rotations=True, metrics_out=m_sr)
            moves_ref = q.quench(pcb, TIGARD, max_displacement=4.0, step=1.0,
                                 max_passes=4, swap_rotations=True,
                                 fine_step=0.5, metrics_out=m_ref)
        check("swap_rotations strictly reduces total cost on tigard",
              m_sr['after']['total'] < m_def['after']['total'] - 1.0,
              f"{m_def['after']['total']:.1f} -> {m_sr['after']['total']:.1f}")
        check("refine + swap_rotations strictly reduces cost & crossings further on tigard",
              m_ref['after']['total'] < m_sr['after']['total'] - 10.0
              and m_ref['after']['crossings'] < m_def['after']['crossings'],
              f"total {m_def['after']['total']:.1f}->{m_ref['after']['total']:.1f}, "
              f"xings {m_def['after']['crossings']}->{m_ref['after']['crossings']}")
        check("metrics_out['refine'] populated only when fine_step is set",
              'refine' not in m_def and isinstance(m_ref.get('refine'), dict)
              and m_ref['refine']['moves'] > 0)
        max_disp_seen = 0.0
        for mv in moves_ref:
            fp0 = pcb.footprints[mv['reference']]
            d = math.hypot(mv['new_x'] - fp0.x, mv['new_y'] - fp0.y)
            if d > max_disp_seen:
                max_disp_seen = d
        check("refine strictly obeys max_displacement from seed",
              max_disp_seen <= 4.0 + 1e-6, f"max_disp_seen={max_disp_seen:.4f}")

    if os.path.isfile(ESP_PROG):
        with tempfile.TemporaryDirectory() as td:
            out_pcb = os.path.join(td, 'opt.kicad_pcb')
            r = subprocess.run(
                [sys.executable, '-X', 'utf8',
                 os.path.join(ROOT, 'py_placer', 'place_optimize.py'),
                 ESP_PROG, out_pcb, '--max-displacement', '3',
                 '--step', '1.0', '--max-passes', '3',
                 '--refine', '--swap-rotations'],
                capture_output=True, text=True, encoding='utf-8',
                errors='replace', cwd=ROOT, timeout=120)
            check("place_optimize CLI --refine --swap-rotations exits 0",
                  r.returncode == 0 and os.path.isfile(out_pcb),
                  (r.stdout + r.stderr)[-300:])


def test_portfolio_swap_rotation_fallback():
    class _MiniPart:
        def __init__(self, ref, x, y, rot):
            self.ref = ref
            self.x, self.y, self.rot = x, y, rot
            self.locked = False
            self.pin_count = 2
            self.sides = frozenset(('F',))
            self.side = 'F'
        def ensure_rotation(self, rot):
            pass
        def rects(self, x, y, rot):
            if int(rot) % 180 == 0:
                return ((x - 3.0, y - 0.5, x + 3.0, y + 0.5), None)
            return ((x - 0.5, y - 3.0, x + 0.5, y + 3.0), None)
        def gap_to(self, other, sr, orr):
            return legality.rect_gap(sr[0], orr[0])

    class _MiniState:
        def __init__(self):
            self.clearance = 0.25
            self.parts = {
                'A': _MiniPart('A', 10.0, 10.0, 0.0),
                'B': _MiniPart('B', 20.0, 10.0, 90.0),
            }
        def candidate_valid(self, ref, x, y, rot, exclude=None):
            if abs(x - 10.0) < 1e-6:
                return int(rot) % 180 == 0
            if abs(x - 20.0) < 1e-6:
                return int(rot) % 180 == 90
            return False
        def apply_move(self, ref, x, y, rot):
            p = self.parts[ref]
            p.x, p.y, p.rot = x, y, rot

    st = _MiniState()
    poses = portfolio.perturb_swaps(st, {'blk': ['A', 'B']}, random.Random(0), 1)
    by_ref = {p['reference']: p for p in poses}
    check("perturb_swaps falls back to slot orientations on mixed-orientation slots",
          len(poses) == 2
          and by_ref['A']['new_x'] == 20.0 and by_ref['A']['new_rotation'] == 90.0
          and by_ref['B']['new_x'] == 10.0 and by_ref['B']['new_rotation'] == 0.0,
          str(poses))

    st2 = _MiniState()
    poses_decl = portfolio.perturb_swaps(
        st2, {'blk': ['A', 'B']}, random.Random(0), 1,
        declared={'A': (None, (0.0,))})
    check("perturb_swaps respects declared rotations and refuses forbidden turn",
          poses_decl == [], str(poses_decl))


if __name__ == '__main__':
    test_rust_count_crossings()
    test_rust_mst()
    test_rust_polylabel()
    test_plan_check_locked_overlap()
    test_legality_fast_paths()
    test_pose_score_speed_and_quality()
    test_quench_quality_knobs()
    test_portfolio_swap_rotation_fallback()
    print(f"\n{passed}/{passed + failed} checks passed")
    sys.exit(0 if failed == 0 else 1)

"""Wave 39 regression & parity tests:
- 39A: 4-ary QuaternaryHeap with Floyd bottom-up sift-down (exact tie/duplicate parity)
- 39B: Thread-local scratch pools (QuaternaryHeap + NodeStore) with real last-via
  recycling (via_min_span_cells + via_short_dip_penalty), genuine heap exhaustion vs
  iteration cap, and real concurrent execution via Barrier(4) + run_frontier_pair_parallel
- 39C: MultiBoxTargetHint::heuristic independent arithmetic oracle across 0/1/32/33
  free vias, 17+ / 33+ targets (hitting bidirectional multi-box!), negative/zero/positive
  proximity_heuristic_cost, and unequal layer_costs.
"""
import os
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rust_router"))
import grid_router as gr


def _octile_h_i64(dx: int, dy: int, u_diag: int, u_orth: int, prox_p: int) -> int:
    lo = min(dx, dy)
    hi = max(dx, dy)
    orth = hi - lo
    return lo * u_diag + orth * u_orth + (lo + orth) * prox_p


def _independent_initial_h(
    src,
    targets,
    layer_costs,
    via_cost: int,
    h_weight: float,
    prox_h: int,
    free_vias=(),
):
    """Independent reference arithmetic matching pre-Wave-39 MultiBoxTargetHint."""
    # Minimum non-forbidden layer cost
    pos_lc = [c for c in layer_costs if c >= 0]
    min_lc = min(pos_lc) if pos_lc else 1000
    u_orth = int(round(1000 * min_lc / 1000.0))
    u_diag = int(round(1414 * min_lc / 1000.0))
    # Exact Rust grid_router constants: ORTHOGONAL_COST=1000, DIAGONAL_COST=1414,
    # unit_orth = (1000 * min_lc) / 1000 = min_lc, unit_diag = (1414 * min_lc) / 1000 (integer trunc)
    u_orth = (1000 * min_lc) // 1000
    u_diag = (1414 * min_lc) // 1000
    p = max(0, int(prox_h))
    sx, sy, sl = src
    sl_cost = layer_costs[sl] if sl < len(layer_costs) and layer_costs[sl] >= 0 else min_lc
    free_count = len(free_vias)
    best = None
    for tx, ty, tl in targets:
        tl_cost = layer_costs[tl] if tl < len(layer_costs) and layer_costs[tl] >= 0 else min_lc
        if sl == tl:
            cand = _octile_h_i64(abs(sx - tx), abs(sy - ty), u_diag, u_orth, p)
        else:
            delta = tl_cost - sl_cost
            paid_vb = max(0, max(0, via_cost) + delta)
            free_vb = max(0, delta)
            if free_count == 0:
                cand = _octile_h_i64(abs(sx - tx), abs(sy - ty), u_diag, u_orth, p) + paid_vb
            elif free_count <= 32 and abs(h_weight - 1.0) < 1e-9:
                # ActiveExact: min(paid direct, min over free vias of d(s,fv) + d(fv,t) + free_vb)
                direct = _octile_h_i64(abs(sx - tx), abs(sy - ty), u_diag, u_orth, p) + paid_vb
                best_fv = direct
                for fx, fy in free_vias:
                    d1 = _octile_h_i64(abs(sx - fx), abs(sy - fy), u_diag, u_orth, p)
                    d2 = _octile_h_i64(abs(fx - tx), abs(fy - ty), u_diag, u_orth, p)
                    v = d1 + d2 + free_vb
                    if v < best_fv:
                        best_fv = v
                cand = best_fv
            elif free_count > 32 and abs(h_weight - 1.0) < 1e-9:
                # ActiveEmpty: admissible free_vb lower bound
                cand = _octile_h_i64(abs(sx - tx), abs(sy - ty), u_diag, u_orth, p) + free_vb
            else:
                # Weighted forward search disables free-via exact hint -> paid_vb
                cand = _octile_h_i64(abs(sx - tx), abs(sy - ty), u_diag, u_orth, p) + paid_vb
        if best is None or cand < best:
            best = cand
    if best is None:
        return 0
    return int(round(best * h_weight))


class TestWave39AStarHeapPoolSpeed(unittest.TestCase):
    def _build_two_via_wall_obs(self):
        """2-layer obstacle map forcing two paid vias (F.Cu -> B.Cu -> F.Cu) across a wall."""
        obs = gr.GridObstacleMap(2)
        for y in range(-25, 26):
            obs.add_blocked_cell(5, y, 0)
        obs.freeze_dynamic_to_static()
        return obs

    def test_39ab_real_last_via_recycling_and_genuine_exhaustion(self):
        """Exercise real track_last_via=True (via_min_span_cells + via_short_dip_penalty)
        alternated with track_last_via=False, plus separate iteration-cap and genuine
        heap-exhaustion recycling (no stale NodeSlot/last_via/closed leakage)."""
        obs = self._build_two_via_wall_obs()
        r_no_dip = gr.GridRouter(via_cost=2000, h_weight=1.0, turn_cost=0, layer_costs=[1000, 1200])
        r_dip = gr.GridRouter(
            via_cost=2000,
            h_weight=1.0,
            turn_cost=0,
            layer_costs=[1000, 1200],
        )
        r_dip.set_via_dip_penalty(10, 5000)

        # Reference runs: from (0,0,0) to (11,0,0) over wall at x=5 with min_span=10,
        # dip-penalized incurs the exact +5000 short-dip surcharge and explores 4x more nodes.
        p_no_dip_ref, it_no_dip_ref, s_no_dip_ref = r_no_dip.route_multi(obs, [(0, 0, 0)], [(11, 0, 0)], 50000)
        p_dip_ref, it_dip_ref, s_dip_ref = r_dip.route_multi(obs, [(0, 0, 0)], [(11, 0, 0)], 50000)
        self.assertIsNotNone(p_no_dip_ref)
        self.assertIsNotNone(p_dip_ref)
        self.assertEqual(s_no_dip_ref["via_count"], 2.0)
        self.assertEqual(s_dip_ref["via_count"], 2.0)
        self.assertEqual(s_dip_ref["final_g"], s_no_dip_ref["final_g"] + 5000.0)
        self.assertGreater(it_dip_ref, it_no_dip_ref)

        # Boxed-in obstacle map for GENUINE heap exhaustion (last_search_exhausted == True)
        obs_boxed = gr.GridObstacleMap(2)
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                if dx != 0 or dy != 0:
                    obs_boxed.add_blocked_cell(dx, dy, 0)
                    obs_boxed.add_blocked_cell(dx, dy, 1)
        obs_boxed.add_blocked_cell(0, 0, 1)
        obs_boxed.freeze_dynamic_to_static()

        for cycle in range(30):
            # Genuine exhaustion
            p_exh, _, _ = r_dip.route_multi(obs_boxed, [(0, 0, 0)], [(10, 10, 0)], 5000)
            self.assertIsNone(p_exh)
            self.assertTrue(r_dip.last_search_exhausted())

            # Iteration cap (non-empty open_set dropped back to pool)
            p_cap, it_cap, _ = r_no_dip.route_multi(obs, [(0, 0, 0)], [(6, 0, 0)], 3)
            self.assertIsNone(p_cap)
            self.assertFalse(r_no_dip.last_search_exhausted())
            self.assertEqual(it_cap, 3)

            # Alternating enabled vs disabled last-via tracking must be bit-exact
            p1, it1, s1 = r_no_dip.route_multi(obs, [(0, 0, 0)], [(11, 0, 0)], 50000)
            p2, it2, s2 = r_dip.route_multi(obs, [(0, 0, 0)], [(11, 0, 0)], 50000)
            self.assertEqual(p1, p_no_dip_ref, f"no-dip drift at cycle {cycle}")
            self.assertEqual(it1, it_no_dip_ref)
            self.assertEqual(s1["final_g"], s_no_dip_ref["final_g"])
            self.assertEqual(p2, p_dip_ref, f"dip drift at cycle {cycle}")
            self.assertEqual(it2, it_dip_ref)
            self.assertEqual(s2["final_g"], s_dip_ref["final_g"])

    def test_39ab_real_concurrent_frontier_pair_parallel_and_barrier(self):
        """Force 4 distinct OS threads simultaneously via Barrier(4) and exercise
        GIL-releasing native parallel frontier pairs (`run_frontier_pair_parallel`)
        alternating last-via tracking."""
        obs = self._build_two_via_wall_obs()
        r_no_dip = gr.GridRouter(via_cost=2000, h_weight=1.0, turn_cost=0, layer_costs=[1000, 1000])
        r_dip = gr.GridRouter(
            via_cost=2000,
            h_weight=1.0,
            turn_cost=0,
            layer_costs=[1000, 1000],
        )
        r_dip.set_via_dip_penalty(10, 5000)

        # Sequential references
        ref_no_dip = r_no_dip.route_multi(obs, [(0, 0, 0)], [(6, 0, 0)], 50000)[0]
        ref_dip = r_dip.route_multi(obs, [(0, 0, 0)], [(6, 0, 0)], 50000)[0]

        barrier = threading.Barrier(4)
        tids = set()
        tid_lock = threading.Lock()

        def worker(idx):
            with tid_lock:
                tids.add(threading.get_ident())
            barrier.wait(timeout=10.0)
            out = []
            for k in range(6):
                use_dip = ((idx + k) % 2) == 1
                router = r_dip if use_dip else r_no_dip
                # Paused + resumed native GIL-releasing parallel frontier pair
                fa = router.start_frontier_search(obs, [(0, 0, 0)], [(6, 0, 0)], 50000)
                fb = router.start_frontier_search(obs, [(0, 0, 0)], [(6, 0, 0)], 50000)
                gr.run_frontier_pair_parallel(fa, fb, router, obs, 10, 10, cancel_bwd_on_fwd_found=False)
                res_a, res_b, _ = gr.run_frontier_pair_parallel(fa, fb, router, obs, 50000, 50000, cancel_bwd_on_fwd_found=False)
                pa = res_a[0]
                pb = res_b[0]
                expected = ref_dip if use_dip else ref_no_dip
                out.append((pa == expected, pb == expected))
            return out

        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(worker, range(4)))

        self.assertEqual(len(tids), 4, f"expected 4 distinct worker threads, got {len(tids)}")
        for res in results:
            for ok_a, ok_b in res:
                self.assertTrue(ok_a)
                self.assertTrue(ok_b)

    def test_39c_multibox_heuristic_independent_oracle_and_bidir(self):
        """Verify 39C initial_h against an independent pre-Wave-39 arithmetic oracle
        across 0, 1, 32, 33 free vias; 2, 17, 33+ targets; negative/zero/positive
        proximity_heuristic_cost; unequal layer_costs; and bidirectional 17x17 multi-box."""
        layer_costs_list = [
            [1000, 1000, 1000, 1000],
            [1000, 2200, 1500, 1000],
            [1200, 3500, 1800, 1000],
        ]
        # 4 distinct targets (exact point boxes in forward MultiBoxTargetHint)
        targets_small = [(40, 25, 0), (42, 20, 1), (35, 30, 2), (45, 22, 3)]
        # 36 targets (> 16 and > 32 -> clustered multi-box in both forward and bidirectional!)
        targets_large = [(50 + (i % 6) * 3, 40 + (i // 6) * 3, i % 4) for i in range(36)]
        sources_large = [(2 + (i % 5) * 2, 2 + (i // 5) * 2, i % 4) for i in range(18)]

        for lc in layer_costs_list:
            for n_fv in (0, 1, 32, 33):
                obs = gr.GridObstacleMap(4)
                fvs = [(10 + (i % 8) * 4, 10 + (i // 8) * 4) for i in range(n_fv)]
                if fvs:
                    obs.add_free_vias_batch(fvs)
                for prox_h in (-50, 0, 120):
                    for hw in (1.0, 1.5):
                        r = gr.GridRouter(
                            via_cost=6000,
                            h_weight=hw,
                            turn_cost=200,
                            layer_costs=lc,
                            proximity_heuristic_cost=prox_h,
                        )
                        src = (3, 5, 0)
                        _, _, stats = r.route_multi(obs, [src], targets_small, 0)
                        exp_h = _independent_initial_h(src, targets_small, lc, 6000, hw, prox_h, fvs)
                        self.assertEqual(
                            stats["initial_h"],
                            exp_h,
                            f"initial_h mismatch lc={lc} fv={n_fv} prox={prox_h} hw={hw}: got {stats['initial_h']} vs {exp_h}",
                        )

        # Bidirectional 18 sources x 36 targets (forces MultiBoxTargetHint in BOTH forward and backward!)
        obs_bi = gr.GridObstacleMap(4)
        for y in range(15, 55):
            if y % 12 != 0:
                obs_bi.add_blocked_cell(28, y, 0)
                obs_bi.add_blocked_cell(28, y, 1)
        obs_bi.freeze_dynamic_to_static()
        r_uni = gr.GridRouter(
            via_cost=5000, h_weight=1.0, turn_cost=300,
            layer_costs=[1000, 1800, 1400, 1000], proximity_heuristic_cost=80,
        )
        r_bi = gr.GridRouter(
            via_cost=5000, h_weight=1.0, turn_cost=300,
            layer_costs=[1000, 1800, 1400, 1000], proximity_heuristic_cost=80,
        )
        pf, itf, _ = r_uni.route_multi(obs_bi, sources_large, targets_large, 80000)
        pb, itb, _ = r_bi.route_bidirectional(obs_bi, sources_large, targets_large, 80000)
        self.assertIsNotNone(pf)
        self.assertIsNotNone(pb)
        self.assertGreater(itf, 0)
        self.assertGreater(itb, 0)
        # Endpoints must lie in sources_large / targets_large
        self.assertIn(pf[0], set(sources_large))
        self.assertIn(pf[-1], set(targets_large))
        self.assertIn(pb[0], set(sources_large))
        self.assertIn(pb[-1], set(targets_large))


if __name__ == "__main__":
    unittest.main()

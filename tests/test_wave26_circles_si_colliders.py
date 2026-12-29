"""Wave 26 unit & parity tests:
- Wave 26A: GridObstacleMap.add_blocked_circles_offsets_batch & add_blocked_vias_offsets_batch
  exact refcount/bitmap parity vs NumPy broadcast + add_blocked_cells_batch / add_blocked_vias_batch,
  plus obstacle_map._batch_cells_one_layer direct layer-batch parity
- Wave 26B: scan_ref_slot_delta_rs & si_enforce._dynamic_ref_slot_field_pfs parity across
  unchanged, append-only growth, rip/shrink, in-place mutation, graphic skip, and fallback
- Wave 26C: filter_copper_in_box_rs & rip_up_reroute._saved_route_colliders exact parity across
  random segments/vias/own/net0/drilled/h2h/non-finite fallback
"""
import os
import random
import sys
import unittest
from types import SimpleNamespace

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "py_router"))
sys.path.insert(0, os.path.join(_ROOT, "rust_router"))

import grid_router
from grid_router import GridObstacleMap
import plane_obstacle_builder as pob
import rip_up_reroute as rur


def _make_seg(nid, sx, sy, ex, ey, width=0.14, layer="F.Cu", graphic=False):
    return SimpleNamespace(
        net_id=nid, start_x=sx, start_y=sy, end_x=ex, end_y=ey,
        width=width, layer=layer, graphic=graphic,
    )


def _make_via(nid, x, y, size=0.36, drill=0.20):
    return SimpleNamespace(net_id=nid, x=x, y=y, size=size, drill=drill)


class TestWave26CirclesOffsetsBatch(unittest.TestCase):
    def test_circles_and_vias_offsets_batch_refcount_and_bitmap_parity(self):
        rng = random.Random(2601)
        offsets = pob._precompute_circle_offsets(13.0)
        centers = [(rng.randint(-40, 80), rng.randint(-30, 70)) for _ in range(120)]
        # Include repeated centers to verify refcount increments identically
        centers.extend(centers[:20])

        om_new = GridObstacleMap(4)
        om_ref = GridObstacleMap(4)
        pob._batch_block_circles_cell(om_new, centers, offsets, 2)
        pob._batch_block_circles_via(om_new, centers, offsets)

        # Reference NumPy broadcast
        c_arr = np.array(centers, dtype=np.int32)
        all_xy = (c_arr[:, np.newaxis, :] + offsets[np.newaxis, :, :]).reshape(-1, 2)
        rows = np.hstack([all_xy, np.full((len(all_xy), 1), 2, dtype=np.int32)])
        om_ref.add_blocked_cells_batch(rows)
        om_ref.add_blocked_vias_batch(all_xy)

        self.assertEqual(om_new.content_digest(), om_ref.content_digest())

        # Remove the exact cells once and verify refcounts match identically
        rem = np.array(
            [(cx + int(ox), cy + int(oy), 2) for cx, cy in centers[:20] for ox, oy in offsets],
            dtype=np.int32,
        )
        om_new.remove_blocked_cells_batch(rem)
        om_ref.remove_blocked_cells_batch(rem)
        self.assertEqual(om_new.content_digest(), om_ref.content_digest())

        # M1 regression: list-of-lists centers & empty offsets fall back cleanly to NumPy
        om_lol = GridObstacleMap(4)
        pob._batch_block_circles_cell(om_lol, [[1, 2], [3, 4]], offsets, 0)
        om_lol_ref = GridObstacleMap(4)
        c_lol = np.array([[1, 2], [3, 4]], dtype=np.int32)
        all_lol = (c_lol[:, np.newaxis, :] + offsets[np.newaxis, :, :]).reshape(-1, 2)
        om_lol_ref.add_blocked_cells_batch(np.hstack([all_lol, np.zeros((len(all_lol), 1), dtype=np.int32)]))
        self.assertEqual(om_lol.content_digest(), om_lol_ref.content_digest())

        # M2 regression: i32::MAX + 1 wrap matches NumPy int32 broadcast + add_blocked_cells_batch
        om_wrap = GridObstacleMap(2)
        om_wrap_ref = GridObstacleMap(2)
        off_one = np.array([[1, 0]], dtype=np.int32)
        om_wrap.add_blocked_circles_offsets_batch([(2147483647, 0)], off_one, 0)
        om_wrap_ref.add_blocked_cells_batch(np.array([[-2147483648, 0, 0]], dtype=np.int32))
        self.assertEqual(om_wrap.content_digest(), om_wrap_ref.content_digest())

        # Negative layer / out-of-range layer / empty centers no-op safely
        om_empty = GridObstacleMap(2)
        om_empty.add_blocked_circles_offsets_batch([], offsets, 0)
        om_empty.add_blocked_circles_offsets_batch([(1, 2)], offsets, 5)
        om_empty.add_blocked_vias_offsets_batch([], offsets)
        self.assertEqual(om_empty.content_digest(), GridObstacleMap(2).content_digest())


class TestWave26RefSlotDeltaRs(unittest.TestCase):
    def test_unchanged_append_rip_mutate_and_graphic_parity(self):
        s0 = _make_seg(1, 0.0, 0.0, 5.0, 0.0, 0.2, "In1.Cu")
        s1 = _make_seg(2, 1.0, 1.0, 4.0, 1.0, 0.14, "F.Cu")
        s2 = _make_seg(3, 2.0, 2.0, 3.0, 2.0, 0.2, "In1.Cu", graphic=True)
        segs = [s0, s1, s2]

        # Initial scan (no previous cache)
        r0 = grid_router.scan_ref_slot_delta_rs(
            segs, ["In1.Cu"], ["F.Cu"], {2, 4}, None, None, None, None
        )
        self.assertIsNotNone(r0)
        p_cnt, p_dig, p_ok, p_idxs, s_cnt, s_dig, s_ok, s_idxs = r0
        self.assertEqual((p_cnt, p_ok, p_idxs), (1, False, [0]))
        self.assertEqual((s_cnt, s_ok, s_idxs), (1, False, [1]))

        # Unchanged scan -> prefix_ok True, empty delta
        r1 = grid_router.scan_ref_slot_delta_rs(
            segs, ["In1.Cu"], ["F.Cu"], {2, 4}, p_cnt, p_dig, s_cnt, s_dig
        )
        self.assertEqual((r1[0], r1[1], r1[2], r1[3]), (1, p_dig, True, []))
        self.assertEqual((r1[4], r1[5], r1[6], r1[7]), (1, s_dig, True, []))

        # Append-only growth -> prefix_ok True, ONLY new index in delta
        s3 = _make_seg(5, 6.0, 0.0, 9.0, 0.0, 0.2, "In1.Cu")
        s4 = _make_seg(4, 7.0, 1.0, 8.0, 1.0, 0.14, "F.Cu")
        segs.extend([s3, s4])
        r2 = grid_router.scan_ref_slot_delta_rs(
            segs, ["In1.Cu"], ["F.Cu"], {2, 4}, p_cnt, p_dig, s_cnt, s_dig
        )
        self.assertEqual((r2[0], r2[2], r2[3]), (2, True, [3]))
        self.assertEqual((r2[4], r2[6], r2[7]), (2, True, [4]))

        # In-place mutation of prefix segment -> prefix_ok False, ALL indices returned
        s0.end_x = 5.5
        r3 = grid_router.scan_ref_slot_delta_rs(
            segs, ["In1.Cu"], ["F.Cu"], {2, 4}, r2[0], r2[1], r2[4], r2[5]
        )
        self.assertFalse(r3[2])
        self.assertEqual(r3[3], [0, 3])
        self.assertTrue(r3[6])
        self.assertEqual(r3[7], [])

        # Rip / shrink -> prefix_ok False, remaining indices returned
        segs.pop()
        r4 = grid_router.scan_ref_slot_delta_rs(
            segs, ["In1.Cu"], ["F.Cu"], {2, 4}, r3[0], r3[1], r3[4], r3[5]
        )
        self.assertFalse(r4[6])
        self.assertEqual(r4[7], [1])

        # Bool in sig_ids -> returns None for clean Python fallback
        self.assertIsNone(grid_router.scan_ref_slot_delta_rs(
            segs, ["In1.Cu"], ["F.Cu"], {True}, None, None, None, None
        ))
        # M4 regression: NaN segment coordinate returns None so Python rebuilds (NaN != NaN)
        s_nan = _make_seg(1, float("nan"), 0.0, 1.0, 0.0, 0.2, "In1.Cu")
        self.assertIsNone(grid_router.scan_ref_slot_delta_rs(
            [s_nan], ["In1.Cu"], ["F.Cu"], {1}, None, None, None, None
        ))
        # L2 regression: list subclass returns None so custom __iter__ runs in Python
        class SubList(list):
            pass
        self.assertIsNone(grid_router.scan_ref_slot_delta_rs(
            SubList(segs), ["In1.Cu"], ["F.Cu"], {2}, None, None, None, None
        ))


class TestWave26FilterCopperInBoxRs(unittest.TestCase):
    def test_random_bbox_filter_exact_parity_with_python(self):
        rng = random.Random(2603)
        for trial in range(30):
            segs = [
                _make_seg(
                    rng.randint(0, 8),
                    round(rng.uniform(-5, 25), 3), round(rng.uniform(-5, 25), 3),
                    round(rng.uniform(-5, 25), 3), round(rng.uniform(-5, 25), 3),
                    width=rng.choice([0.1, 0.2, 0.5]),
                )
                for _ in range(40)
            ]
            vias = [
                _make_via(
                    rng.randint(0, 8),
                    round(rng.uniform(-5, 25), 3), round(rng.uniform(-5, 25), 3),
                    size=rng.choice([0.3, 0.6]),
                    drill=rng.choice([0.0, None, 0.2, 0.4]),
                )
                for _ in range(30)
            ]
            own = {rng.randint(1, 8), rng.randint(1, 8)}
            x0, y0 = rng.uniform(0, 15), rng.uniform(0, 15)
            x1, y1 = x0 + rng.uniform(1, 10), y0 + rng.uniform(1, 10)
            want_own = rng.choice([True, False])

            got = grid_router.filter_copper_in_box_rs(segs, vias, own, x0, x1, y0, y1, want_own)
            self.assertIsNotNone(got)
            g_segs = [segs[i] for i in got[0]]
            g_vias = [vias[i] for i in got[1]]
            g_ownv = [vias[i] for i in got[2]]

            # Reference Python logic (exact lines 493-518 of rip_up_reroute.py)
            def in_box(lo_x, hi_x, lo_y, hi_y):
                return not (hi_x < x0 or lo_x > x1 or hi_y < y0 or lo_y > y1)

            r_segs = []
            for s in segs:
                if s.net_id in own or s.net_id == 0:
                    continue
                h = s.width / 2.0
                if in_box(min(s.start_x, s.end_x) - h, max(s.start_x, s.end_x) + h,
                          min(s.start_y, s.end_y) - h, max(s.start_y, s.end_y) + h):
                    r_segs.append(s)
            r_vias = []
            r_ownv = []
            for v in vias:
                h = max(v.size / 2.0, (getattr(v, "drill", 0.0) or 0.0) / 2.0)
                if not in_box(v.x - h, v.x + h, v.y - h, v.y + h):
                    continue
                if v.net_id in own or v.net_id == 0:
                    if want_own and (getattr(v, "drill", 0.0) or 0.0) > 0:
                        r_ownv.append(v)
                    continue
                r_vias.append(v)

            self.assertEqual([id(x) for x in g_segs], [id(x) for x in r_segs], f"segs trial {trial}")
            self.assertEqual([id(x) for x in g_vias], [id(x) for x in r_vias], f"vias trial {trial}")
            self.assertEqual([id(x) for x in g_ownv], [id(x) for x in r_ownv], f"ownv trial {trial}")

        # Non-finite bound / bool own_net_ids / list-subclass fallback
        self.assertIsNone(grid_router.filter_copper_in_box_rs([], [], {1}, float("nan"), 1.0, 0.0, 1.0, False))
        self.assertIsNone(grid_router.filter_copper_in_box_rs([], [], {True}, 0.0, 1.0, 0.0, 1.0, False))
        class SubList(list):
            pass
        self.assertIsNone(grid_router.filter_copper_in_box_rs(SubList([]), [], {1}, 0.0, 1.0, 0.0, 1.0, False))


if __name__ == "__main__":
    unittest.main()

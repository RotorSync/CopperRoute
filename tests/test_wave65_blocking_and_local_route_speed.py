"""Wave 65 regression & Codex witness tests:
- pack_blocking_copper_rs (VerifiedDictSchema, re-entrancy, i64::MIN, descriptors, exact types)
- identify_blocking_obstacles_split_rs (unaligned/strided/Fortran/negative views, L3 shape validation,
  deterministic fallback with guaranteed hits vs independent pure-Python reference, M3 extremes, L4 64L bit-63)
- _local_single_layer_route / eliminate_redundant_layer_hops (L1 non-numeric unused copper,
  tuple-index rebuild, shared GridRouter reuse, iteration-cap recovery, varied obstacle-map dimensions)
"""

import os
import sys
import unittest
from types import SimpleNamespace
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_ROUTER = os.path.join(ROOT, "py_router")
RUST_ROUTER = os.path.join(ROOT, "rust_router")
for _p in (PY_ROUTER, RUST_ROUTER):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import grid_router
from kicad_parser import PCBData, Footprint, Pad, Segment, Via, BoardInfo
from routing_config import GridRouteConfig, GridCoord
from single_ended_routing import _identify_blocking_obstacles
from pcb_modification import eliminate_redundant_layer_hops


def _py_bresenham_hits(gx1, gy1, gx2, gy2, e, bx, by):
    if e < 0:
        return False
    dx = abs(gx2 - gx1)
    dy = abs(gy2 - gy1)
    sx = 1 if gx1 < gx2 else -1
    sy = 1 if gy1 < gy2 else -1
    err = dx - dy
    gx, gy = gx1, gy1
    while True:
        if abs(gx - bx) <= e and abs(gy - by) <= e:
            return True
        if gx == gx2 and gy == gy2:
            return False
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            gx += sx
        if e2 < dx:
            err += dx
            gy += sy


def _independent_py_reference(blocked, segments, vias, pads, exclude_net_id, e, ve, num_layers):
    b_list = [(int(r[0]), int(r[1]), int(r[2])) for r in blocked]
    if not b_list:
        return {}, {}
    cu = {}
    pd = {}
    for seg in segments:
        gx1, gy1, gx2, gy2, layer, net = [int(x) for x in seg]
        if net == exclude_net_id:
            continue
        if any(bl == layer and _py_bresenham_hits(gx1, gy1, gx2, gy2, e, bx, by)
               for bx, by, bl in b_list):
            cu[net] = cu.get(net, 0) + 1
    if ve >= 0 and num_layers > 0:
        for v in vias:
            gx, gy, net = [int(x) for x in v]
            if net == exclude_net_id:
                continue
            if any(0 <= bl < num_layers and abs(gx - bx) <= ve and abs(gy - by) <= ve
                   for bx, by, bl in b_list):
                cu[net] = cu.get(net, 0) + 1
    pad_nl = min(num_layers, 64)
    if pad_nl > 0:
        for p in pads:
            gx, gy, ex_x, ex_y, net, mask = [int(x) for x in p]
            if net == exclude_net_id or ex_x < 0 or ex_y < 0:
                continue
            umask = mask & ((1 << 64) - 1)
            if any(0 <= bl < pad_nl and ((umask >> bl) & 1)
                   and abs(gx - bx) <= ex_x and abs(gy - by) <= ex_y
                   for bx, by, bl in b_list):
                pd[net] = pd.get(net, 0) + 1
    return cu, pd


def _make_unaligned_int64(arr2d, byte_offset=1):
    """Create a C-contiguous int64 view shifted by byte_offset bytes (Codex H1)."""
    c = np.ascontiguousarray(arr2d, dtype=np.int64)
    raw = np.zeros(c.nbytes + byte_offset + 16, dtype=np.uint8)
    view = np.ndarray(shape=c.shape, dtype=np.int64, buffer=raw[byte_offset:byte_offset + c.nbytes])
    view[...] = c
    assert (view.ctypes.data % 8) == (byte_offset % 8)
    return view


def _make_nonintegral_stride_int64(arr2d, pad_bytes=1):
    """Create an int64 view with row byte-stride = ncols*8 + pad_bytes (e.g. (25, 8) for ncols=3)."""
    c = np.ascontiguousarray(arr2d, dtype=np.int64)
    nrows, ncols = c.shape
    row_stride = ncols * 8 + pad_bytes
    raw = np.zeros(max(1, nrows) * row_stride + 16, dtype=np.uint8)
    view = np.lib.stride_tricks.as_strided(raw, shape=(nrows, ncols), strides=(row_stride, 8))
    view_i64 = np.ndarray(shape=(nrows, ncols), dtype=np.int64, buffer=raw, strides=(row_stride, 8))
    view_i64[...] = c
    assert view_i64.strides == (row_stride, 8)
    return view_i64


class TestWave65BlockingAndLocalRoute(unittest.TestCase):
    def test_pack_blocking_copper_rs_native_and_boundaries(self):
        lmap = {"F.Cu": 0, "B.Cu": 1, "In1.Cu": 2}
        segs = [
            Segment(start_x=1.05, start_y=-0.0, end_x=2.55, end_y=1e-320, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=0.5, start_y=1.5, end_x=3.5, end_y=2.5, width=0.25, layer="Unknown.Cu", net_id=2),
            Segment(start_x=10, start_y=-10, end_x=10**13, end_y=-(10**13), width=0.25, layer="B.Cu", net_id=3),
        ]
        vias = [
            Via(x=0.25, y=-0.25, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=4),
            Via(x=0, y=-0.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=5),
        ]
        # Exact standard inputs must return non-None native arrays matching GridCoord.to_grid
        for inv_step in (10.0, 20.0, 10, 1):
            res = grid_router.pack_blocking_copper_rs(segs, vias, Segment, Via, lmap, inv_step)
            self.assertIsNotNone(res)
            s_arr, v_arr = res
            self.assertEqual(s_arr.shape, (2, 6))
            self.assertEqual(v_arr.shape, (2, 3))
            # Check tie-to-even and exact int/float conversion
            for row, s in zip(s_arr, [segs[0], segs[2]]):
                self.assertEqual(
                    tuple(int(x) for x in row),
                    (round(s.start_x * inv_step), round(s.start_y * inv_step),
                     round(s.end_x * inv_step), round(s.end_y * inv_step),
                     lmap[s.layer], s.net_id),
                )

        # Codex M2: i64::MIN in coordinate or inv_step must cleanly bail out to None (never panic/wrap)
        i64_min = -(1 << 63)
        seg_min = Segment(start_x=i64_min, start_y=0.0, end_x=1.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1)
        self.assertIsNone(grid_router.pack_blocking_copper_rs([seg_min], [], Segment, Via, lmap, 1e-10))
        self.assertIsNone(grid_router.pack_blocking_copper_rs(segs[:1], [], Segment, Via, lmap, i64_min))

        # Exact ±10^15 accepted at inv_step=1.0, bails out at inv_step=10.0 (prod >= 2^52)
        s_1e15 = Segment(start_x=10**15, start_y=-(10**15), end_x=0, end_y=0, width=0.25, layer="F.Cu", net_id=1)
        res_1e15 = grid_router.pack_blocking_copper_rs([s_1e15], [], Segment, Via, lmap, 1.0)
        self.assertIsNotNone(res_1e15)
        self.assertEqual(int(res_1e15[0][0, 0]), 10**15)
        self.assertEqual(int(res_1e15[0][0, 1]), -(10**15))
        self.assertIsNone(grid_router.pack_blocking_copper_rs([s_1e15], [], Segment, Via, lmap, 10.0))

        # Threshold boundaries: ±(10^15 + 1) must bail out to None
        for bad_int in (10**15 + 1, -(10**15 + 1)):
            s_big = Segment(start_x=bad_int, start_y=0.0, end_x=1.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1)
            self.assertIsNone(grid_router.pack_blocking_copper_rs([s_big], [], Segment, Via, lmap, 1.0))
            self.assertIsNone(grid_router.pack_blocking_copper_rs(segs[:1], [], Segment, Via, lmap, bad_int))

        # Non-finite / bool / str subclass / surrogate layer names
        for bad_inv in (float("nan"), float("inf"), float("-inf"), True, "10.0"):
            self.assertIsNone(grid_router.pack_blocking_copper_rs(segs[:1], [], Segment, Via, lmap, bad_inv))

        class StrSub(str):
            pass

        seg_sub = Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=1.0, width=0.25, layer=StrSub("F.Cu"), net_id=1)
        self.assertIsNone(grid_router.pack_blocking_copper_rs([seg_sub], [], Segment, Via, lmap, 10.0))

        # Surrogate layer key in exact str: valid exact str -> works or misses cleanly without crashing
        surr_lmap = {"\ud800": 0}
        seg_surr = Segment(start_x=1.0, start_y=2.0, end_x=3.0, end_y=4.0, width=0.25, layer="\ud800", net_id=7)
        res_surr = grid_router.pack_blocking_copper_rs([seg_surr], [], Segment, Via, surr_lmap, 10.0)
        self.assertIsNotNone(res_surr)
        self.assertEqual(res_surr[0].shape, (1, 6))
        self.assertEqual(int(res_surr[0][0, 4]), 0)

    def test_pack_blocking_copper_rs_codex_h2_m1_descriptors_and_reentrancy(self):
        lmap = {"F.Cu": 0}

        # M1: Descriptor overriding start_x must force Python fallback (return None)
        class PropSeg:
            def __init__(self):
                self.__dict__["start_x"] = 0.0
                self.start_y = 0.0
                self.end_x = 1.0
                self.end_y = 0.0
                self.layer = "F.Cu"
                self.net_id = 1

            @property
            def start_x(self):
                return 99.0

        self.assertIsNone(
            grid_router.pack_blocking_copper_rs([PropSeg()], [], PropSeg, Via, lmap, 10.0)
        )

        # M1: Custom __getattribute__ must return None
        class CustomGetAttrSeg:
            def __init__(self):
                object.__setattr__(self, "start_x", 0.0)
                object.__setattr__(self, "start_y", 0.0)
                object.__setattr__(self, "end_x", 1.0)
                object.__setattr__(self, "end_y", 0.0)
                object.__setattr__(self, "layer", "F.Cu")
                object.__setattr__(self, "net_id", 1)

            def __getattribute__(self, name):
                if name == "start_x":
                    return 42.0
                return object.__getattribute__(self, name)

        self.assertIsNone(
            grid_router.pack_blocking_copper_rs([CustomGetAttrSeg()], [], CustomGetAttrSeg, Via, lmap, 10.0)
        )

        # H2: Re-entrant malicious key in instance __dict__ that mutates segments list & clears dict
        segs_mut = []

        class EvilKey:
            def __hash__(self):
                return hash("start_x")

            def __eq__(self, other):
                segs_mut.clear()
                return False

        s0 = Segment(start_x=1.0, start_y=2.0, end_x=3.0, end_y=4.0, width=0.25, layer="F.Cu", net_id=1)
        saved_d = dict(s0.__dict__)
        s0.__dict__.clear()
        s0.__dict__[EvilKey()] = 123
        s0.__dict__.update(saved_d)
        s1 = Segment(start_x=2.0, start_y=2.0, end_x=3.0, end_y=4.0, width=0.25, layer="F.Cu", net_id=2)
        segs_mut.extend([s0, s1])
        # Must not crash / UAF; must detect list mutation and bail out to None
        res_mut = grid_router.pack_blocking_copper_rs(segs_mut, [], Segment, Via, lmap, 10.0)
        self.assertIsNone(res_mut)

    def test_split_rs_codex_h1_unaligned_strided_fortran_reversed_and_l3_validation(self):
        blocked = np.array([[10, 10, 0], [12, 10, 0], [20, 20, 1]], dtype=np.int64)
        segs = np.array([
            [8, 10, 14, 10, 0, 2],
            [8, 10, 14, 10, 0, 1],  # excluded
            [100, 100, 105, 100, 0, 3],
        ], dtype=np.int64)
        vias = np.array([[20, 20, 4], [20, 20, 1]], dtype=np.int64)
        pads = np.array([[12, 10, 1, 1, 5, 1], [12, 10, 1, 1, 1, 1]], dtype=np.int64)

        want_cu, want_pd = _independent_py_reference(blocked, segs, vias, pads, 1, 1, 1, 2)
        self.assertEqual(want_cu, {2: 1, 4: 1})
        self.assertEqual(want_pd, {5: 1})

        # Unaligned (+1 byte), non-integral byte strides ((25, 8) / (49, 8)), Fortran, reversed
        variants = [
            ("unaligned", _make_unaligned_int64(blocked, 1), _make_unaligned_int64(segs, 3),
             _make_unaligned_int64(vias, 5), _make_unaligned_int64(pads, 7)),
            ("nonintegral_stride", _make_nonintegral_stride_int64(blocked, 1),
             _make_nonintegral_stride_int64(segs, 1), _make_nonintegral_stride_int64(vias, 1),
             _make_nonintegral_stride_int64(pads, 1)),
            ("fortran", np.asfortranarray(blocked), np.asfortranarray(segs),
             np.asfortranarray(vias), np.asfortranarray(pads)),
            ("reversed", blocked[::-1], segs[::-1], vias[::-1], pads[::-1]),
        ]
        for label, b_v, s_v, v_v, p_v in variants:
            cu, pd = grid_router.identify_blocking_obstacles_split_rs(b_v, s_v, v_v, p_v, 1, 1, 1, 2)
            self.assertEqual(cu, want_cu, f"copper mismatch on {label}")
            self.assertEqual(pd, want_pd, f"pad mismatch on {label}")
            # Legacy API must also handle unaligned / non-integral strides safely
            comb = grid_router.identify_blocking_obstacles(b_v, s_v, v_v, p_v, 1, 1, 2)
            want_all_cu, want_all_pd = _independent_py_reference(blocked, segs, vias, pads, -999, 1, 1, 2)
            want_comb = dict(want_all_cu)
            for k, val in want_all_pd.items():
                want_comb[k] = want_comb.get(k, 0) + val
            self.assertEqual(comb, want_comb, f"legacy mismatch on {label}")

        # Codex L3: empty blocked array must STILL validate column counts of remaining arrays
        empty_b = np.empty((0, 3), dtype=np.int64)
        bad_s = np.empty((0, 5), dtype=np.int64)
        with self.assertRaises(ValueError):
            grid_router.identify_blocking_obstacles_split_rs(empty_b, bad_s, vias, pads, 1, 1, 1, 2)
        with self.assertRaises(ValueError):
            grid_router.identify_blocking_obstacles(empty_b, bad_s, vias, pads, 1, 1, 2)

    def test_split_rs_deterministic_fallback_hits_and_m3_extremes(self):
        # Guaranteed non-zero copper + pad hits on fallback path (span > 4096),
        # verified against independent pure-Python reference (not just legacy Rust!).
        blocked = np.array([
            [0, 0, 0],
            [0, 0, 0],          # duplicate
            [5000, 0, 0],       # forces fallback (span 5000 > 4096)
            [5000, 10, 63],     # bit 63 layer
            [2500, 5, -1],      # invalid negative layer
        ], dtype=np.int64)
        segs = np.array([
            [0, 0, 6, 2, 0, 2],
            [0, 0, 6, 2, 0, 1],         # excluded
            [2500, 5, 2500, 5, -1, 3],  # matches negative layer in fallback
        ], dtype=np.int64)
        vias = np.array([
            [5000, 0, 4],
            [5000, 0, 1],               # excluded
        ], dtype=np.int64)
        pads = np.array([
            [5000, 10, 1, 1, 5, np.int64(-(1 << 63))],  # bit 63 only
            [5000, 10, 1, 1, 1, np.int64(-(1 << 63))],  # excluded
            [5000, 10, -1, 1, 6, np.int64(-(1 << 63))], # negative expansion
        ], dtype=np.int64)

        want_cu, want_pd = _independent_py_reference(blocked, segs, vias, pads, 1, 1, 1, 64)
        got_cu, got_pd = grid_router.identify_blocking_obstacles_split_rs(
            blocked, segs, vias, pads, 1, 1, 1, 64
        )
        self.assertGreater(len(got_cu), 0)
        self.assertGreater(len(got_pd), 0)
        self.assertEqual(got_cu, want_cu)
        self.assertEqual(got_pd, want_pd)

        # Codex M3: i64::MIN..0 segment terminates cleanly & i64::MAX never wraps to i64::MIN
        i64_min = np.int64(-(1 << 63))
        i64_max = np.int64((1 << 63) - 1)
        b_ext = np.array([[i64_min, 0, 0], [0, 0, 0]], dtype=np.int64)
        s_ext = np.array([[i64_min, 0, 0, 0, 0, 7], [i64_max, 0, i64_max, 0, 0, 8]], dtype=np.int64)
        v_ext = np.array([[i64_max, 0, 9]], dtype=np.int64)
        p_ext = np.array([[i64_max, 0, 2, 2, 10, 1]], dtype=np.int64)
        cu_ext, pd_ext = grid_router.identify_blocking_obstacles_split_rs(
            b_ext, s_ext, v_ext, p_ext, 99, 2, 2, 2
        )
        self.assertEqual(cu_ext, {7: 1})
        self.assertEqual(pd_ext, {})

    def test_identify_blocking_obstacles_native_pack_and_64_layer_pad_mask(self):
        # Verify pack_blocking_copper_rs returns native arrays on standard PCBData,
        # AND Codex L4: 64-layer TH pad produces valid signed int64 mask (-1) without OverflowError.
        layers64 = [f"L{i}.Cu" for i in range(64)]
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.1, layers=layers64)
        pad_th = Pad(
            component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
            global_x=5.0, global_y=5.0, size_x=0.8, size_y=0.8,
            drill=0.4, shape="circle", pad_type="thru_hole",
            layers=["*.Cu"], net_id=2, net_name="N2",
        )
        fp = Footprint(reference="U1", footprint_name="FP", x=5.0, y=5.0, rotation=0.0, layer="F.Cu", pads=[pad_th])
        pcb = PCBData(
            board_info=BoardInfo(layers={i: L for i, L in enumerate(layers64)}, copper_layers=layers64),
            nets={},
            footprints={"U1": fp},
            vias=[Via(x=2.0, y=2.0, size=0.5, drill=0.3, layers=layers64, net_id=4)],
            segments=[Segment(start_x=1.0, start_y=1.0, end_x=3.0, end_y=1.0, width=0.2, layer="L63.Cu", net_id=3)],
            pads_by_net={2: [pad_th]},
        )
        coord = GridCoord(cfg.grid_step)
        lmap = {L: i for i, L in enumerate(layers64)}
        native_pack = grid_router.pack_blocking_copper_rs(
            pcb.segments, pcb.vias, Segment, Via, lmap, 1.0 / cfg.grid_step
        )
        self.assertIsNotNone(native_pack)
        self.assertEqual(native_pack[0].shape, (1, 6))
        self.assertEqual(native_pack[1].shape, (1, 3))

        # Blocked cell on layer 63 right at TH pad (5.0, 5.0) and segment (2.0, 1.0)
        gx_p, gy_p = coord.to_grid(5.0, 5.0)
        gx_s, gy_s = coord.to_grid(2.0, 1.0)
        blocked_cells = [(gx_p, gy_p, 63), (gx_s, gy_s, 63)]
        blockers = _identify_blocking_obstacles(blocked_cells, pcb, cfg, current_net_id=1)
        self.assertIn(2, blockers)
        self.assertGreaterEqual(blockers[2][3], 1)
        self.assertIn(3, blockers)
        self.assertGreaterEqual(blockers[3][2], 1)

    def test_eliminate_redundant_layer_hops_l1_unused_malformed_and_shared_router_recovery(self):
        # Codex L1 + integration: unused segment with width=None on another layer/far away
        # must NOT raise TypeError when _get_loc_copper_idx builds its tuple index, and
        # eliminate_redundant_layer_hops must successfully collapse a 2-via hop while
        # reusing its shared GridRouter across attempts.
        p1 = Pad(component_ref="R1", pad_number="1", local_x=0.0, local_y=0.0, global_x=0.0, global_y=0.0,
                 size_x=0.8, size_y=0.8, drill=0.0, shape="rect", pad_type="smd",
                 layers=["F.Cu"], net_id=1, net_name="N1")
        p2 = Pad(component_ref="R2", pad_number="1", local_x=0.0, local_y=0.0, global_x=10.0, global_y=0.0,
                 size_x=0.8, size_y=0.8, drill=0.0, shape="rect", pad_type="smd",
                 layers=["F.Cu"], net_id=1, net_name="N1")
        pcb = PCBData(
            board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"]),
            nets={},
            footprints={},
            vias=[],
            segments=[],
            pads_by_net={1: [p1, p2]},
        )
        # Net 1 hops F.Cu -> via(2,0) -> B.Cu -> via(8,0) -> F.Cu, with a blocker at (5,0) on F.Cu
        # forcing local A* detour on F.Cu around (5,0)!
        s_a = Segment(start_x=0.0, start_y=0.0, end_x=2.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1)
        s_hop = Segment(start_x=2.0, start_y=0.0, end_x=8.0, end_y=0.0, width=0.25, layer="B.Cu", net_id=1)
        s_b = Segment(start_x=8.0, start_y=0.0, end_x=10.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1)
        v1 = Via(x=2.0, y=0.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
        v2 = Via(x=8.0, y=0.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
        # Foreign blocker on F.Cu at x=5, y=-0.4..0.4 (forces local A* detour around it)
        s_blk = Segment(start_x=5.0, start_y=-0.4, end_x=5.0, end_y=0.4, width=0.25, layer="F.Cu", net_id=2)
        # Unused far-away segment with width=None and via with size=None (Codex L1)
        s_unused_bad = Segment(start_x=200.0, start_y=200.0, end_x=201.0, end_y=200.0,
                               width=None, layer="B.Cu", net_id=99)
        v_unused_bad = Via(x=200.0, y=200.0, size=None, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=99)
        pcb.segments = [s_a, s_hop, s_b, s_blk, s_unused_bad]
        pcb.vias = [v1, v2, v_unused_bad]

        cfg = GridRouteConfig(grid_step=0.1, track_width=0.25, clearance=0.15,
                              layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 1.5], via_cost=225)
        hops, vias_rm, _, _, added, _ = eliminate_redundant_layer_hops(
            [], pcb, clearance=0.15, config=cfg, max_rounds=2
        )
        self.assertGreaterEqual(hops, 1)
        self.assertGreaterEqual(vias_rm, 2)
        self.assertGreater(len(added), 0)

        # Shared GridRouter exhaustion recovery & varied obstacle-map dimensions
        r_shared = grid_router.GridRouter(
            via_cost=100000, h_weight=1.0, turn_cost=50,
            via_proximity_cost=0, layer_costs=[1000], direction_preference_cost=0,
        )
        # First call hits tight iteration cap (not exhausted)
        om_small = grid_router.GridObstacleMap(1)
        om_small.add_blocked_cell(5, 5, 0)
        res_cap = r_shared.route_path_only(om_small, [(0, 0, 0)], [(11, 11, 0)], 2)
        self.assertIsNone(res_cap[0])
        self.assertFalse(r_shared.last_search_exhausted())
        # Second call hits walled-in exhaustion (open set empties -> last_search_exhausted=True)
        om_wall = grid_router.GridObstacleMap(1)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx != 0 or dy != 0:
                    om_wall.add_blocked_cell(dx, dy, 0)
        res_exh = r_shared.route_path_only(om_wall, [(0, 0, 0)], [(11, 11, 0)], 500)
        self.assertIsNone(res_exh[0])
        self.assertTrue(r_shared.last_search_exhausted())
        # Third call on a larger 40x30 map must recover cleanly and clear last_search_exhausted
        om_large = grid_router.GridObstacleMap(1)
        om_large.add_blocked_cell(20, 15, 0)
        res_ok = r_shared.route_path_only(om_large, [(1, 1, 0)], [(35, 25, 0)], 10000)
        self.assertIsNotNone(res_ok[0])
        self.assertFalse(r_shared.last_search_exhausted())


if __name__ == "__main__":
    unittest.main()

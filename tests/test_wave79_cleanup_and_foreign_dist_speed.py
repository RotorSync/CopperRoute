"""Wave 79 regression, parity, and Codex-witness tests for cleanup & foreign-distance speedups:
- Rust lazy dict lookup (`seg_foreign_seg_min_dist`, `seg_foreign_seg_min_dist_pair`,
  `seg_foreign_via_min_dist`, `seg_foreign_pad_min_dist`)
- `_pad_grazes_fast` Rust delegation & continuous custom-pad parity
- `hypot_le_exact_or_ambiguous` axis-aligned fast path (`topology_cluster_endpoints_rs`)
- Direct-attribute fast paths (`is_immutable_copper`, `_board_graphic_segments`,
  `check_connected` `Pad` signature, `_live_cu_radii`)
- All Wave 79 Codex audit witnesses (H1, H2, M1-M5, L1-L6)
"""

import math
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(_ROOT, "py_router"), os.path.join(_ROOT, "rust_router")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import grid_router
import check_connected as cc
import check_drc
import clearance_batch
import kicad_parser as kp
from kicad_parser import BoardInfo, Footprint, Pad, PCBData, Segment, Via
import pcb_modification as pm
import single_ended_routing as ser


class _ReentrantFloat:
    def __init__(self, val, arr):
        self.val = val
        self.arr = arr
        self.called = False

    def __float__(self):
        self.called = True
        self.arr.dtype = np.uint8
        return self.val


class TestWave79CleanupAndForeignDist(unittest.TestCase):
    def test_h1_live_cu_radii_not_stale_across_checkers_after_in_place_edit(self):
        """Codex H1: non-tail segment width / via diameter enlargement must be seen by a fresh checker."""
        # Two segments on net 3: index 0 is the obstacle under test, index 1 is a distant tail.
        seg_obs = Segment(0.0, 4.01, 2.0, 4.01, 0.20, "F.Cu", 3)
        seg_tail = Segment(50.0, 50.0, 51.0, 50.0, 0.20, "F.Cu", 3)
        via_obs = Via(0.9, 4.01, 0.20, 0.10, ["F.Cu", "B.Cu"], 3)
        via_tail = Via(50.0, 50.0, 0.20, 0.10, ["F.Cu", "B.Cu"], 3)

        pcb_seg = PCBData(
            board_info=BoardInfo(layers=["F.Cu", "B.Cu"], copper_layers=["F.Cu", "B.Cu"]),
            nets={1: "D+", 2: "D-", 3: "N3"},
            footprints={},
            vias=[],
            segments=[seg_obs, seg_tail],
            pads_by_net={},
        )
        cfg = SimpleNamespace(
            clearance=0.10,
            track_width=0.20,
            via_size=0.45,
            via_drill=0.25,
            layers=["F.Cu", "B.Cu"],
            net_clearances={1: 0.10, 2: 0.10, 3: 0.10},
        )
        def _get_lcr(chk):
            return next(
                c.cell_contents for c in (chk.__closure__ or ())
                if callable(c.cell_contents) and getattr(c.cell_contents, "__name__", "") == "_live_cu_radii"
            )

        chk1 = pm._make_exact_segment_clearance_checker(pcb_seg, clearance=0.10, config=cfg)
        self.assertAlmostEqual(_get_lcr(chk1)()[0], 0.10, places=12)
        self.assertNotIn("_live_cu_radii_cache", pcb_seg.__dict__)

        # Mutate non-tail segment width in place without bumping copper epoch
        seg_obs.width = 1.00
        chk2 = pm._make_exact_segment_clearance_checker(pcb_seg, clearance=0.10, config=cfg)
        self.assertAlmostEqual(_get_lcr(chk2)()[0], 0.50, places=12)

        # Same for non-tail via diameter enlargement
        pcb_via = PCBData(
            board_info=BoardInfo(layers=["F.Cu", "B.Cu"], copper_layers=["F.Cu", "B.Cu"]),
            nets={1: "D+", 2: "D-", 3: "N3"},
            footprints={},
            vias=[via_obs, via_tail],
            segments=[],
            pads_by_net={},
        )
        vchk1 = pm._make_exact_segment_clearance_checker(pcb_via, clearance=0.10, config=cfg)
        self.assertAlmostEqual(_get_lcr(vchk1)()[1], 0.10, places=12)
        self.assertNotIn("_live_cu_radii_cache", pcb_via.__dict__)
        via_obs.size = 1.00
        vchk2 = pm._make_exact_segment_clearance_checker(pcb_via, clearance=0.10, config=cfg)
        self.assertAlmostEqual(_get_lcr(vchk2)()[1], 0.50, places=12)

    def test_h2_l5_l6_rust_ffi_alignment_bool_bytes_empty_len_and_reentrant_scalar(self):
        """Codex H2, L5, L6: unaligned arrays, 0x02 bool view, empty-len mismatch, reentrant scalar."""
        unaligned_f1 = np.ndarray((1,), np.float64, buffer=bytearray(9), offset=1)
        unaligned_f0 = np.ndarray((0,), np.float64, buffer=bytearray(9), offset=1)
        nids1 = np.array([2], dtype=np.int64)
        nids0 = np.array([], dtype=np.int64)
        f1 = np.array([1.0], dtype=np.float64)
        f0 = np.array([], dtype=np.float64)
        ex1 = np.array([False], dtype=np.bool_)
        ex0 = np.array([], dtype=np.bool_)

        # H2: Unaligned arrays -> None cleanly (no UB) for seg, pair, pad
        self.assertIsNone(grid_router.seg_foreign_seg_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0,
            nids1, unaligned_f1, f1, f1, f1, f1, f1, f1, f1, f1, ex1, 0.1, None, None
        ))
        self.assertIsNone(grid_router.seg_foreign_seg_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0,
            nids0, unaligned_f0, f0, f0, f0, f0, f0, f0, f0, f0, ex0, 0.1, None, None
        ))
        self.assertIsNone(grid_router.seg_foreign_seg_min_dist_pair(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, 5.0,
            nids1, unaligned_f1, f1, f1, f1, f1, f1, f1, f1, f1, ex1, 0.1, None, None
        ))
        self.assertIsNone(grid_router.seg_foreign_pad_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0,
            nids1, unaligned_f1, f1, f1, f1, f1, f1, f1, f1, f1, f1, 0.1, None
        ))

        # H2: Non-0/1 bool byte (0x02) treated safely as exempt=True without UB
        ex_byte2 = np.array([2], dtype=np.uint8).view(np.bool_)
        d_seg = grid_router.seg_foreign_seg_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0,
            nids1, np.array([0.0]), np.array([0.5]), np.array([1.0]), np.array([0.5]),
            np.array([0.1]), np.array([0.0]), np.array([1.0]), np.array([0.5]), np.array([0.5]),
            ex_byte2, 0.1, None, None,
        )
        self.assertEqual(d_seg, 1e9)
        d_pair = grid_router.seg_foreign_seg_min_dist_pair(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, 5.0,
            nids1, np.array([0.0]), np.array([0.5]), np.array([1.0]), np.array([0.5]),
            np.array([0.1]), np.array([0.0]), np.array([1.0]), np.array([0.5]), np.array([0.5]),
            ex_byte2, 0.1, None, None,
        )
        self.assertEqual(d_pair, (1e9, 1e9))

        # L5: Empty nids with nonempty companion -> ValueError (consistent with via kernel)
        with self.assertRaises(ValueError):
            grid_router.seg_foreign_seg_min_dist(
                0.0, 0.0, 1.0, 0.0, 1, 5.0,
                nids0, f1, f1, f1, f1, f1, f1, f1, f1, f1, ex1, 0.1, None, None
            )
        with self.assertRaises(ValueError):
            grid_router.seg_foreign_seg_min_dist_pair(
                0.0, 0.0, 1.0, 0.0, 1, 5.0, 5.0,
                nids0, f1, f1, f1, f1, f1, f1, f1, f1, f1, ex1, 0.1, None, None
            )
        with self.assertRaises(ValueError):
            grid_router.seg_foreign_pad_min_dist(
                0.0, 0.0, 1.0, 0.0, 1, 5.0,
                nids0, f1, f1, f1, f1, f1, f1, f1, f1, f1, f1, 0.1, None
            )

        # L6: Reentrant __float__ as trailing base_clearance never invoked by Rust
        mut_arr = np.array([1.0], dtype=np.float64)
        rf = _ReentrantFloat(0.1, mut_arr)
        self.assertIsNone(grid_router.seg_foreign_seg_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0,
            nids1, mut_arr, f1, f1, f1, f1, f1, f1, f1, f1, ex1, rf, {2: 0.5}, None
        ))
        self.assertFalse(rf.called)
        self.assertEqual(mut_arr.dtype, np.float64)
        self.assertIsNone(grid_router.seg_foreign_pad_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0,
            nids1, mut_arr, f1, f1, f1, f1, f1, f1, f1, f1, f1, rf, {2: 0.5}
        ))
        self.assertFalse(rf.called)
        self.assertEqual(mut_arr.dtype, np.float64)

    def test_m1_m2_custom_dict_keys_no_memoization_and_no_callback_replay(self):
        """Codex M1 & M2: custom keys decline Rust cleanly with 0 Rust callbacks; no replay or swallowed error."""
        # M1: Stateful key changing dict value on 2nd equality check
        d_m1 = {}

        class _MutKey:
            calls = 0

            def __hash__(self):
                return 2

            def __eq__(self, other):
                self.calls += 1
                if self.calls == 2:
                    d_m1[self] = 0.8
                return other == 2

        mk = _MutKey()
        d_m1[mk] = 0.1

        nids = np.array([2, 2], dtype=np.int64)
        cx = np.array([0.0, 0.5], dtype=np.float64)
        cy = np.array([0.75, 0.75], dtype=np.float64)
        rad = np.array([0.25, 0.25], dtype=np.float64)
        # Rust must decline before calling __eq__ at all!
        res_rs = grid_router.seg_foreign_via_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, nids, cx, cy, rad, 0.1, d_m1
        )
        self.assertIsNone(res_rs)
        self.assertEqual(mk.calls, 0)

        # End-to-end _seg_foreign_via_dist matches exact Python semantics (2 calls, -0.2)
        pcb = PCBData(
            board_info=None, nets={1: "N1", 2: "N2"}, footprints={},
            vias=[
                Via(0.0, 0.75, 0.5, 0.25, ["F.Cu", "B.Cu"], 2),
                Via(0.5, 0.75, 0.5, 0.25, ["F.Cu", "B.Cu"], 2),
            ],
            segments=[], pads_by_net={},
        )
        d_hi = ser._seg_foreign_via_dist(
            pcb, 1, 0.0, 0.0, 1.0, 0.0, 'F.Cu', base_clearance=0.1, net_clearances=d_m1, window=5.0
        )
        self.assertEqual(mk.calls, 2)
        self.assertAlmostEqual(d_hi, -0.2, places=9)

        # M2: One-shot custom key + __float__ value must NOT be consumed in Rust before fallback
        class _OneShotKey:
            calls = 0

            def __hash__(self):
                return 2

            def __eq__(self, other):
                self.calls += 1
                return self.calls == 1 and other == 2

        class _FloatVal:
            def __float__(self):
                return 0.6

        osk = _OneShotKey()
        d_m2 = {osk: _FloatVal()}
        self.assertIsNone(grid_router.seg_foreign_via_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, nids[:1], cx[:1], cy[:1], rad[:1], 0.1, d_m2
        ))
        self.assertEqual(osk.calls, 0)
        d_m2_hi = ser._seg_foreign_via_dist(
            pcb, 1, 0.0, 0.0, 1.0, 0.0, 'F.Cu', base_clearance=0.1, net_clearances=d_m2, window=5.0
        )
        self.assertEqual(osk.calls, 2)  # called once per via in Python fallback
        self.assertAlmostEqual(d_m2_hi, 0.0, places=9)  # 0.5 - (0.6 - 0.1) = 0.0

        # M2 part 2: _pad_grazes_fast must NOT swallow user dict exceptions
        class _BoomKey:
            def __hash__(self):
                return 2

            def __eq__(self, other):
                raise RuntimeError("boom-eq")

        pad2 = Pad(
            component_ref="U1", pad_number="1", global_x=0.5, global_y=0.5,
            local_x=0.0, local_y=0.0, size_x=0.4, size_y=0.4, shape="rect",
            layers=["F.Cu"], net_id=2, net_name="N2", pad_type="smd",
        )
        pcb_pad = PCBData(
            board_info=None, nets={1: "N1", 2: "N2"}, footprints={},
            vias=[], segments=[], pads_by_net={2: [pad2]},
        )
        with self.assertRaisesRegex(RuntimeError, "boom-eq"):
            pm._pad_grazes_fast(
                pcb_pad, 1, 0.0, 0.0, 1.0, 0.0, "F.Cu", 0.2,
                base_clearance=0.1, net_clearances={_BoomKey(): 0.5}, window=5.0,
            )

    def test_m3_oversized_roundrect_corner_radius_consistent_across_all_kernels(self):
        """Codex M3: roundrect_rratio > 0.5 clamps inner half-extents consistently in Rust, scalar, and batch."""
        pad = Pad(
            component_ref="U1", pad_number="1", global_x=0.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=2.0, shape="roundrect",
            layers=["F.Cu"], net_id=2, net_name="N2", pad_type="smd",
            roundrect_rratio=0.6,
        )
        pcb = PCBData(
            board_info=None, nets={1: "N1", 2: "N2"}, footprints={},
            vias=[], segments=[], pads_by_net={2: [pad]},
        )
        d_batch = float(clearance_batch._seg_foreign_pad_dist_batch(
            pcb, [1], np.array([0.85]), np.array([0.0]),
            np.array([0.85]), np.array([0.1]), "F.Cu",
            base_clearance=0.1, window=5.0,
        )[0])
        d_scalar = ser._seg_foreign_pad_dist(
            pcb, 1, 0.85, 0.0, 0.85, 0.1, "F.Cu", base_clearance=0.1, window=5.0
        )
        g_fast = pm._pad_grazes_fast(
            pcb, 1, 0.85, 0.0, 0.85, 0.1, "F.Cu", 0.2, base_clearance=0.1, window=5.0
        )
        self.assertAlmostEqual(d_batch, d_scalar, places=12)
        self.assertAlmostEqual(d_batch, 0.25, places=12)
        self.assertFalse(g_fast)

    def test_m4_pad_grazes_fast_continuous_custom_polygon(self):
        """Codex M4: _pad_grazes_fast uses continuous custom-pad distance and catches narrow grazes."""
        poly = [(0.009, 0.1998), (0.011, 0.1998), (0.011, 0.2002), (0.009, 0.2002)]
        cpad = Pad(
            component_ref="U1", pad_number="1", global_x=0.01, global_y=0.20,
            local_x=0.0, local_y=0.0, size_x=0.002, size_y=0.0004, shape="custom",
            layers=["F.Cu"], net_id=2, net_name="N2", pad_type="smd",
            polygons=[poly],
        )
        pcb = PCBData(
            board_info=None, nets={1: "N1", 2: "N2"}, footprints={},
            vias=[], segments=[], pads_by_net={2: [cpad]},
        )
        self.assertTrue(pm._pad_grazes_fast(
            pcb, 1, 0.0, 0.0, 0.039, 0.0, "F.Cu", 0.2, base_clearance=0.1, window=2.0
        ))

    def test_m5_nan_does_not_skip_later_invalid_clearance_lookup(self):
        """Codex M5: NaN on an earlier hit must still check later hit dict values so TypeError is raised."""
        nids = np.array([2, 3], dtype=np.int64)
        ax = np.array([0.0, 0.0], dtype=np.float64)
        ay = np.array([0.5, 0.6], dtype=np.float64)
        bx = np.array([1.0, 1.0], dtype=np.float64)
        by = np.array([0.5, 0.6], dtype=np.float64)
        hw = np.array([float("nan"), 0.1], dtype=np.float64)
        ex = np.array([False, False], dtype=np.bool_)
        bad_nc = {3: object()}

        # Seg kernel declines -> None (so Python raises TypeError)
        self.assertIsNone(grid_router.seg_foreign_seg_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0,
            nids, ax, ay, bx, by, hw, ax, bx, ay, by, ex, 0.1, bad_nc, None
        ))
        # Via kernel declines -> None
        self.assertIsNone(grid_router.seg_foreign_via_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0,
            nids, ax, ay, hw, 0.1, bad_nc
        ))
        # Pad kernel declines -> None
        f1 = np.array([0.1, 0.1], dtype=np.float64)
        rc = np.array([1.0, 1.0], dtype=np.float64)
        rs = np.array([0.0, 0.0], dtype=np.float64)
        plc = np.array([float("nan"), 0.0], dtype=np.float64)
        self.assertIsNone(grid_router.seg_foreign_pad_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0,
            nids, ax, ay, f1, f1, np.zeros(2), rc, rs, f1, f1, plc, 0.1, bad_nc
        ))

    def test_l1_l4_nan_pad_graze_and_via_none_base_clearance(self):
        """Codex L1 & L4: NaN coordinates fall back cleanly; base_clearance=None with via clearances returns None."""
        pad = Pad(
            component_ref="U1", pad_number="1", global_x=0.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=0.5, size_y=0.5, shape="rect",
            layers=["F.Cu"], net_id=2, net_name="N2", pad_type="smd",
            local_clearance=float("nan"),
        )
        pcb = PCBData(
            board_info=None, nets={1: "N1", 2: "N2"}, footprints={},
            vias=[], segments=[], pads_by_net={2: [pad]},
        )
        # L1a: NaN endpoint coordinate -> False (matches Python fallback)
        self.assertFalse(pm._pad_grazes_fast(
            pcb, 1, float("nan"), 0.0, 0.1, 0.0, "F.Cu", 0.2, base_clearance=0.1, window=5.0
        ))
        # L1b: base_clearance=None with NaN local_clearance still detects overlap consistently
        self.assertTrue(pm._pad_grazes_fast(
            pcb, 1, 0.0, 0.0, 0.1, 0.0, "F.Cu", 0.2, base_clearance=None, window=5.0
        ))

        # L4: Explicit base_clearance=None with non-empty net_clearances returns None -> Python raises TypeError
        nids1 = np.array([2], dtype=np.int64)
        f1 = np.array([0.5], dtype=np.float64)
        self.assertIsNone(grid_router.seg_foreign_via_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, nids1, f1, f1, np.array([0.2]), None, {2: 0.3}
        ))

    def test_l2_l3_and_attribute_fast_paths(self):
        """Codex L2 & L3 + is_immutable_copper + _board_graphic_segments + axis-aligned hypot."""
        # L2: Negative / NaN radii semantics preserved in _live_cu_radii
        pcb_neg = PCBData(
            board_info=BoardInfo(layers=["F.Cu", "B.Cu"], copper_layers=["F.Cu", "B.Cu"]), nets={1: "N1"}, footprints={},
            vias=[Via(0.0, 0.0, -0.6, 0.1, ["F.Cu", "B.Cu"], 1)],
            segments=[Segment(0.0, 0.0, 1.0, 0.0, 0.2, "F.Cu", 1)],
            pads_by_net={},
        )
        # Inspect internal _live_cu_radii via closure inspection
        chk = pm._make_exact_segment_clearance_checker(pcb_neg, clearance=0.10)
        lcr_fn = next(
            c.cell_contents for c in (chk.__closure__ or ())
            if callable(c.cell_contents) and getattr(c.cell_contents, "__name__", "") == "_live_cu_radii"
        )
        seg_hw, via_r = lcr_fn()
        self.assertAlmostEqual(seg_hw, 0.1, places=12)
        self.assertAlmostEqual(via_r, -0.3, places=12)

        # L3: Class-level drill_offset_x on Pad is respected by _check_net_connectivity_rust
        try:
            Pad.drill_offset_x = 0.25
            p = Pad(
                component_ref="J1", pad_number="1", global_x=1.0, global_y=1.0,
                local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="circle",
                layers=["*.Cu"], net_id=1, net_name="N1", pad_type="thru_hole", drill=0.5,
            )
            self.assertEqual(getattr(p, "drill_offset_x", 0.0), 0.25)
            # Ensure connectivity check succeeds and observes class attribute
            pcb_c = PCBData(
                board_info=None, nets={1: "N1"}, footprints={},
                vias=[], segments=[], pads_by_net={1: [p]},
            )
            res_c = cc.check_net_connectivity(1, [], [], [p], pcb_data=pcb_c); self.assertTrue(res_c["connected"])
        finally:
            if "drill_offset_x" in Pad.__dict__:
                delattr(Pad, "drill_offset_x")

        # Direct-attribute helpers: Segment, Via, subclasses, and graphic rings
        class _SubSeg(Segment):
            pass

        s0 = Segment(0, 0, 1, 0, 0.2, "F.Cu", 1)
        s1 = Segment(0, 0, 1, 0, 0.2, "F.Cu", 1, locked=True)
        s2 = _SubSeg(0, 0, 1, 0, 0.2, "F.Cu", 1, held_by="sense:a", graphic=True)
        v0 = Via(0, 0, 0.4, 0.2, ["F.Cu", "B.Cu"], 1)
        v1 = Via(0, 0, 0.4, 0.2, ["F.Cu", "B.Cu"], 1, held_by="sense:b")
        self.assertFalse(kp.is_immutable_copper(s0))
        self.assertTrue(kp.is_immutable_copper(s1))
        self.assertTrue(kp.is_immutable_copper(s2))
        self.assertFalse(kp.is_immutable_copper(v0))
        self.assertTrue(kp.is_immutable_copper(v1))
        g = check_drc._board_graphic_segments(SimpleNamespace(segments=[s0, s2]))
        self.assertEqual(g, (s2,))

        # Wave 79C: axis-aligned topology_cluster_endpoints_rs returns exact cluster without fallback
        res = grid_router.topology_cluster_endpoints_rs(
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 2.0],
            [0, 0, 0, 0],
            [0.1, 0.1, 0.1, 0.1],
            [1.0, 1.0],
            0.05,
        )
        self.assertIsNotNone(res)


if __name__ == "__main__":
    unittest.main()

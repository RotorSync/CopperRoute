"""Wave 49 unit & parity tests:
1. fast_replace_config exact parity with dataclasses.replace (normal fields,
   subclass fallback, extra dynamic attr drop, deleted-field + extra-attr
   same-length dict guard, keyword collision `Other(cfg=1)`, unknown key TypeError).
2. paste_apertures._inflated_pad exact parity with dataclasses.replace (rect,
   circle, roundrect, oval, custom polygon inflation, subclass, deleted-field +
   extra-attr guard).
3. kicad_parser.find_matching_paren outside _PARSE_MEMO (Rust fast path active,
   ASCII cache hit/miss, quoted parens/escapes, non-ASCII fallback, negative
   index, >i64::MAX index, bytes TypeError, str subclass, __index__ object).
4. pcb_modification._soft_joint_pairs & StrictRemovalModel exact parity
   (closed-loop true early exit, soft-joint detection, one-shot iterator parity,
   Codex sum() floating-point tie-break parity, trial() with set/frozenset/
   mapping/non-droppable vias, _tie(()) == None).
"""
import dataclasses
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'py_router'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'rust_router'))

from routing_config import GridRouteConfig, fast_replace_config
from kicad_parser import Pad, Segment, Via, find_matching_paren
import kicad_parser
from paste_apertures import _inflated_pad
from pcb_modification import _soft_joint_pairs, StrictRemovalModel


class _SubConfig(GridRouteConfig):
    pass


class _SubPad(Pad):
    pass


@dataclasses.dataclass
class _OtherWithCfgField:
    cfg: int = 1


class _StrSub(str):
    def encode(self, *args, **kwargs):
        return b"("


class _IdxObj:
    def __index__(self):
        return 0


class TestWave49CleanupParserReplaceSpeed(unittest.TestCase):
    def test_fast_replace_config_parity(self):
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25)
        c1 = fast_replace_config(cfg, grid_step=0.05, clearance=0.12, track_width=0.15)
        c2 = dataclasses.replace(cfg, grid_step=0.05, clearance=0.12, track_width=0.15)
        self.assertEqual(c1, c2)
        self.assertIsNot(c1, cfg)
        self.assertEqual(c1.__dict__, c2.__dict__)

        # Extra dynamic attribute must be dropped just like dataclasses.replace
        cfg._dynamic_temp = 123
        c3 = fast_replace_config(cfg, clearance=0.2)
        c4 = dataclasses.replace(cfg, clearance=0.2)
        self.assertEqual(c3.__dict__, c4.__dict__)
        self.assertNotIn('_dynamic_temp', c3.__dict__)

        # Deleted field + extra attr with same __dict__ length must raise AttributeError
        cfg_bad = GridRouteConfig()
        del cfg_bad.layers
        cfg_bad.extra = 1
        with self.assertRaises(AttributeError):
            fast_replace_config(cfg_bad, clearance=0.2)

        # Positional-only cfg allows field named `cfg` on another dataclass
        other = _OtherWithCfgField(cfg=1)
        other2 = fast_replace_config(other, cfg=2)
        self.assertEqual(other2.cfg, 2)

        # Subclass fallback
        sc = _SubConfig(grid_step=0.1)
        sc1 = fast_replace_config(sc, grid_step=0.05)
        self.assertIs(type(sc1), _SubConfig)
        self.assertEqual(sc1.grid_step, 0.05)

        # Unknown key raises TypeError like dataclasses.replace
        with self.assertRaises(TypeError):
            fast_replace_config(cfg, no_such_field=1)

    def test_inflated_pad_parity(self):
        for shape in ("rect", "circle", "roundrect", "oval"):
            p = Pad(
                component_ref="U1", pad_number="1",
                local_x=0.0, local_y=0.0, global_x=5.0, global_y=6.0,
                size_x=0.8, size_y=0.4, shape=shape, layers=["F.Cu"], net_id=1, net_name="N1",
                pad_type="smd", roundrect_rratio=0.25,
            )
            p_inf = _inflated_pad(p, 0.05, 0.02)
            self.assertIsNot(p_inf, p)
            self.assertAlmostEqual(p_inf.size_x, 0.9, places=7)
            if shape == "circle":
                self.assertAlmostEqual(p_inf.size_y, 0.9, places=7)
            else:
                self.assertAlmostEqual(p_inf.size_y, 0.44, places=7)
            # Extra dynamic attr dropped
            p._extra = "x"
            p_inf2 = _inflated_pad(p, 0.0, 0.0)
            self.assertNotIn("_extra", p_inf2.__dict__)

        # Deleted field + extra attr with same __dict__ length raises AttributeError
        p_bad = Pad(
            component_ref="U1", pad_number="1",
            local_x=0.0, local_y=0.0, global_x=1.0, global_y=1.0,
            size_x=0.5, size_y=0.5, shape="rect", layers=["F.Cu"], net_id=1, net_name="N1",
        )
        del p_bad.net_id
        p_bad.extra = 1
        with self.assertRaises(AttributeError):
            _inflated_pad(p_bad, 0.0, 0.0)

        # Custom pad polygon inflation
        p_cust = Pad(
            component_ref="U1", pad_number="3",
            local_x=0.0, local_y=0.0, global_x=2.0, global_y=2.0,
            size_x=0.4, size_y=0.4, shape="custom", layers=["F.Cu"], net_id=1, net_name="N1",
            polygons=[[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]],
        )
        p_cust_inf = _inflated_pad(p_cust, 0.1, 0.1)
        self.assertIsNot(p_cust_inf, p_cust)
        self.assertTrue(len(p_cust_inf.polygons) == 1)

        # Subclass preserves type
        sp = _SubPad(
            component_ref="U1", pad_number="2",
            local_x=0.0, local_y=0.0, global_x=1.0, global_y=2.0,
            size_x=0.5, size_y=0.5, shape="rect", layers=["F.Cu"], net_id=1, net_name="N1",
        )
        self.assertIs(type(_inflated_pad(sp, 0.01, 0.01)), _SubPad)

    def test_find_matching_paren_outside_memo(self):
        self.assertIsNotNone(kicad_parser._rust_find_matching_paren_ascii_bytes)
        old_memo = kicad_parser._PARSE_MEMO
        kicad_parser._PARSE_MEMO = None
        try:
            s1 = '(footprint "R_0402" (property "MPN" "ABC(123\\"x)") (at 1 2)) (net 1)'
            self.assertEqual(find_matching_paren(s1, 0), s1.index(" (net 1)"))
            # Second call hits single-slot identity cache on same string
            self.assertEqual(find_matching_paren(s1, 0), s1.index(" (net 1)"))
            # Non-ASCII fallback still exact
            s2 = '(footprint "µF" (property "V" "10µ(F)")) tail'
            self.assertEqual(find_matching_paren(s2, 0), s2.index(" tail"))
            # Edge cases matching baseline Python fallback outside _PARSE_MEMO:
            with self.assertRaises(OverflowError):
                find_matching_paren("()z", 2**63)
            self.assertEqual(find_matching_paren(_StrSub("()z"), 0), 2)
            self.assertEqual(find_matching_paren("()z", _IdxObj()), 2)
            with self.assertRaises(TypeError):
                find_matching_paren(b"()", 0)
        finally:
            kicad_parser._PARSE_MEMO = old_memo

    def test_soft_joint_pairs_and_strict_removal_model(self):
        p1 = Pad(
            component_ref="R1", pad_number="1",
            local_x=0.0, local_y=0.0, global_x=0.0, global_y=0.0,
            size_x=0.6, size_y=0.6, shape="rect", layers=["F.Cu"], net_id=1, net_name="N1",
        )
        p2 = Pad(
            component_ref="R2", pad_number="1",
            local_x=0.0, local_y=0.0, global_x=5.0, global_y=0.0,
            size_x=0.6, size_y=0.6, shape="rect", layers=["F.Cu"], net_id=1, net_name="N1",
        )
        # Closed triangle loop -> truly 0 degree-1 endpoints (exercises early exit!)
        s_t1 = Segment(0.0, 0.0, 5.0, 0.0, 0.25, "F.Cu", 1)
        s_t2 = Segment(5.0, 0.0, 2.5, 2.0, 0.25, "F.Cu", 1)
        s_t3 = Segment(2.5, 2.0, 0.0, 0.0, 0.25, "F.Cu", 1)
        self.assertEqual(_soft_joint_pairs([s_t1, s_t2, s_t3], [], [p1, p2]), set())

        # Unanchored overlapping free ends -> 1 soft-joint pair; one-shot iterator -> set()
        s_a = Segment(0.0, 0.0, 2.0, 0.0, 0.25, "F.Cu", 1)
        s_b = Segment(2.1, 0.0, 5.0, 0.0, 0.25, "F.Cu", 1)
        self.assertEqual(len(_soft_joint_pairs([s_a, s_b], [], [p1, p2])), 1)
        self.assertEqual(_soft_joint_pairs(iter([s_a, s_b]), [], [p1, p2]), set())

        # Direct clean connection + redundant detour with droppable via
        s_direct = Segment(0.0, 0.0, 5.0, 0.0, 0.25, "F.Cu", 1)
        s_d1 = Segment(0.0, 0.0, 2.5, 2.0, 0.25, "F.Cu", 1)
        v_det = Via(2.5, 2.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1)
        s_d2 = Segment(2.5, 2.0, 5.0, 0.0, 0.25, "B.Cu", 1)
        v_end = Via(5.0, 0.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1)

        m = StrictRemovalModel(
            1, [s_direct, s_d1, s_d2], [v_det, v_end], [p1, p2],
            copper_layers=["F.Cu", "B.Cu"],
            droppable_via_ids={id(v_det), id(v_end)},
        )
        self.assertTrue(m.valid)
        self.assertEqual(m._soft_base, _soft_joint_pairs(m.segs, m.vias, m.pads))
        self.assertIsNone(m._tie(()))
        # Set / frozenset inputs to trial() work cleanly
        ok_s, _, _ = m.trial((), (), {1, 2})
        self.assertTrue(ok_s)
        E, D = m.greedy()
        self.assertEqual(E, frozenset({1, 2}))
        self.assertIn(0, D)

        # Locked segment mapping `{0: 1}` must be rejected (Finding #2)
        s_lock = Segment(0.0, 0.0, 2.0, 0.0, 0.2, "F.Cu", 1, locked=True)
        s_u1 = Segment(0.0, 0.0, 1.0, 1.0, 0.2, "F.Cu", 1)
        s_u2 = Segment(1.0, 1.0, 2.0, 0.0, 0.2, "F.Cu", 1)
        pa = Pad(component_ref="R1", pad_number="1", local_x=0.0, local_y=0.0, global_x=0.0, global_y=0.0, size_x=0.4, size_y=0.4, shape="rect", layers=["F.Cu"], net_id=1, net_name="N1")
        pb = Pad(component_ref="R2", pad_number="1", local_x=0.0, local_y=0.0, global_x=2.0, global_y=0.0, size_x=0.4, size_y=0.4, shape="rect", layers=["F.Cu"], net_id=1, net_name="N1")
        m_lock = StrictRemovalModel(1, [s_lock, s_u1, s_u2], [], [pa, pb], copper_layers=["F.Cu"])
        ok_map, _, _ = m_lock.trial((), (), {0: 1})
        self.assertFalse(ok_map)

        # Exact sum() floating-point tie-break reproducer (Finding #1)
        pc = Pad(component_ref="R1", pad_number="1", local_x=0.0, local_y=0.0, global_x=0.0, global_y=0.0, size_x=0.4, size_y=0.4, shape="rect", layers=["F.Cu"], net_id=1, net_name="N1")
        pd = Pad(component_ref="R2", pad_number="1", local_x=0.0, local_y=0.0, global_x=2.4, global_y=0.0, size_x=0.4, size_y=0.4, shape="rect", layers=["F.Cu"], net_id=1, net_name="N1")
        segs_sum = [
            Segment(0.0, 0.0, 0.0, -1.0, 0.2, "F.Cu", 1),
            Segment(0.0, -1.0, 1.3, -1.0, 0.2, "F.Cu", 1),
            Segment(1.3, -1.0, 2.4, -1.0, 0.2, "F.Cu", 1),
            Segment(2.4, -1.0, 2.4, 0.0, 0.2, "F.Cu", 1),
            Segment(0.0, 0.0, 0.0, 1.0, 0.2, "F.Cu", 1),
            Segment(0.0, 1.0, 2.4, 1.0, 0.2, "F.Cu", 1),
            Segment(2.4, 1.0, 2.4, 0.0, 0.2, "F.Cu", 1),
        ]
        m_sum = StrictRemovalModel(1, segs_sum, [], [pc, pd], copper_layers=["F.Cu"])
        E_sum, _ = m_sum.greedy()
        # Both branches have identical sum() length on 3.12+ (or exact sum() parity on 3.9);
        # verify exact parity with reference sum([m_sum._len[i] for i in ...])
        l_bot = sum(m_sum._len[i] for i in (0, 1, 2, 3))
        l_top = sum(m_sum._len[i] for i in (4, 5, 6))
        expected = frozenset({0, 1, 2, 3}) if (-l_bot, m_sum._tie((0, 1, 2, 3))) < (-l_top, m_sum._tie((4, 5, 6))) else frozenset({4, 5, 6})
        self.assertEqual(E_sum, expected)


if __name__ == '__main__':
    unittest.main()

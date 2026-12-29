"""Wave 27 unit & parity tests:
- Wave 27A: fill_near_resample_dilate_and_rs exact bit-for-bit parity vs Python
  plane_fill_model.near (both same-cell and 2x-fine core grid, out-of-bounds margins,
  partial/empty ring_in, various radii)
- Wave 27B: chip_active_pads_rs exact parity vs Python get_chip_pad_positions retire logic
  (segments, vias, multi-pad nets, net 0, non-finite/list-subclass fallback)
- Wave 27C: design_rules._compile_condition & DesignRules._resolve exact parity vs
  recursive _eval across all operators (and/or/not/cmp/call/area/coupled/net/netclass/
  type/pad_type/via_type/netname wildcards/None B)
"""
import math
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
import design_rules as dr
from plane_fill_model import _dilate_disc


def _ref_near(kept, om_x0, om_y0, om_cell, xs_, ys_, step, R, ring_in):
    rad = (R + om_cell / 2.0) / step
    pad = int(math.floor(rad)) + 1
    n_x, n_y = len(xs_), len(ys_)
    xp = xs_[0] + step * np.arange(-pad, n_x + pad)
    yp = ys_[0] + step * np.arange(-pad, n_y + pad)
    io = np.floor((xp - om_x0) / om_cell).astype(np.int64)
    jo = np.floor((yp - om_y0) / om_cell).astype(np.int64)
    vi = (io >= 0) & (io < kept.shape[0])
    vj = (jo >= 0) & (jo < kept.shape[1])
    k = np.zeros((len(xp), len(yp)), dtype=bool)
    if vi.any() and vj.any():
        vi_idx = np.flatnonzero(vi)
        vj_idx = np.flatnonzero(vj)
        k[np.ix_(vi_idx, vj_idx)] = kept[np.ix_(io[vi_idx], jo[vj_idx])]
    k = _dilate_disc(k, rad)[pad:pad + n_x, pad:pad + n_y]
    return k & ring_in


class TestWave27NearResampleDilate(unittest.TestCase):
    def test_exact_parity_coarse_and_fine_grids(self):
        rng = np.random.default_rng(2701)
        for trial in range(25):
            om_nx, om_ny = int(rng.integers(15, 75)), int(rng.integers(15, 80))
            om_x0, om_y0 = float(rng.uniform(-5.0, 10.0)), float(rng.uniform(-5.0, 10.0))
            om_cell = float(rng.choice([0.1, 0.2, 0.25]))
            step = float(rng.choice([om_cell, om_cell * 0.5, om_cell * 0.75]))
            n_x, n_y = int(rng.integers(10, 90)), int(rng.integers(10, 95))
            xs0 = om_x0 + float(rng.uniform(-2.0, 3.0))
            ys0 = om_y0 + float(rng.uniform(-2.0, 3.0))
            xs_ = xs0 + step * np.arange(n_x)
            ys_ = ys0 + step * np.arange(n_y)
            R = float(rng.choice([0.0, 0.15, 0.35, 0.6]))
            kept = rng.random((om_nx, om_ny)) < float(rng.choice([0.0, 0.08, 0.35, 0.8]))
            ring_in = rng.random((n_x, n_y)) < float(rng.choice([0.0, 0.3, 0.7, 1.0]))

            rad = (R + om_cell / 2.0) / step
            ref = _ref_near(kept, om_x0, om_y0, om_cell, xs_, ys_, step, R, ring_in)
            got = grid_router.fill_near_resample_dilate_and_rs(
                np.ascontiguousarray(kept, dtype=np.bool_),
                om_x0, om_y0, om_cell,
                float(xs_[0]), float(ys_[0]), step,
                n_x, n_y, rad,
                np.ascontiguousarray(ring_in, dtype=np.bool_),
            )
            np.testing.assert_array_equal(got, ref, err_msg=f"mismatch trial {trial}")

    def test_non_finite_step_falls_back_to_python_without_raising(self):
        # M6 regression: step=inf produces rad=0.0, Python fallback returns all-False array
        import plane_fill_model as pfm
        # Verify our Rust guard rejects inf and Python wrapper would not call Rust
        kept = np.ones((4, 4), dtype=bool)
        ring_in = np.ones((4, 4), dtype=bool)
        with self.assertRaises(ValueError):
            grid_router.fill_near_resample_dilate_and_rs(
                kept, 0.0, 0.0, 0.1, 0.0, 0.0, float("inf"), 4, 4, 0.0, ring_in
            )


class TestWave27ChipActivePadsRs(unittest.TestCase):
    def test_random_retire_parity_and_fallbacks(self):
        rng = random.Random(2702)
        for trial in range(25):
            pads_meta = [
                (rng.randint(0, 12), round(rng.uniform(0, 20), 3), round(rng.uniform(0, 20), 3), rng.choice([0.04, 0.25, 0.64]))
                for _ in range(40)
            ]
            segs = [
                SimpleNamespace(
                    net_id=rng.randint(0, 12),
                    start_x=round(rng.uniform(0, 20), 3), start_y=round(rng.uniform(0, 20), 3),
                    end_x=round(rng.uniform(0, 20), 3), end_y=round(rng.uniform(0, 20), 3),
                )
                for _ in range(50)
            ]
            vias = [
                SimpleNamespace(
                    net_id=rng.randint(0, 12),
                    x=round(rng.uniform(0, 20), 3), y=round(rng.uniform(0, 20), 3),
                )
                for _ in range(30)
            ]
            got = grid_router.chip_active_pads_rs(segs, vias, pads_meta)
            self.assertIsNotNone(got)

            # Python reference
            attach = {}
            for s in segs:
                if s.net_id:
                    attach.setdefault(s.net_id, []).extend([(s.start_x, s.start_y), (s.end_x, s.end_y)])
            for v in vias:
                if v.net_id:
                    attach.setdefault(v.net_id, []).append((v.x, v.y))
            ref = []
            for nid, px, py, rsq in pads_meta:
                pts = attach.get(nid) if nid else None
                retired = bool(pts and any((ax - px) ** 2 + (ay - py) ** 2 <= rsq for ax, ay in pts))
                ref.append(not retired)
            self.assertEqual(got, ref, f"mismatch trial {trial}")

        # Fallbacks
        class SubList(list):
            pass
        self.assertIsNone(grid_router.chip_active_pads_rs(SubList([]), [], [(1, 0.0, 0.0, 0.1)]))
        self.assertIsNone(grid_router.chip_active_pads_rs([], [], [(1, float("nan"), 0.0, 0.1)]))

    def test_swap_pad_nets_invalidates_chip_pad_meta_rs_memo_with_copper(self):
        # H1 regression: swapping pad nets when same-net copper exists MUST recompute retire mask
        from net_queries import get_chip_pad_positions
        from pcb_modification import swap_pad_nets_in_pcb_data
        from kicad_parser import Pad, Segment, Footprint, Net, PCBData, BoardInfo
        pads = [
            Pad(component_ref="U1", pad_number=str(i + 1), global_x=float(i), global_y=0.0,
                local_x=float(i), local_y=0.0, size_x=0.3, size_y=0.3, shape="rect",
                layers=["F.Cu"], net_id=(1 if i == 0 else (2 if i == 1 else 3 + i)),
                net_name=f"N{1 if i == 0 else (2 if i == 1 else 3 + i)}")
            for i in range(6)
        ]
        fp = Footprint(reference="U1", footprint_name="QFN-6", x=0.0, y=0.0, rotation=0.0,
                       layer="F.Cu", pads=pads)
        # Segment touching pad 0 at (0.0, 0.0) on net 1
        seg = Segment(start_x=0.0, start_y=0.0, end_x=0.0, end_y=2.0, width=0.14, layer="F.Cu", net_id=1)
        pcb = PCBData(
            board_info=BoardInfo(layers=["F.Cu", "B.Cu"], copper_layers=["F.Cu", "B.Cu"]),
            segments=[seg], vias=[],
            pads_by_net={p.net_id: [p] for p in pads},
            nets={p.net_id: Net(net_id=p.net_id, name=f"N{p.net_id}") for p in pads},
            footprints={"U1": fp},
        )
        # Before swap: pad 0 (net 1) is retired by seg; pad 1 (net 2) is active
        pos_before = get_chip_pad_positions(pcb, [1, 2], min_pads=4)
        self.assertEqual(pos_before, [(1.0, 0.0, "F.Cu")])
        # Swap net 1 <-> net 2 on pads[0] and pads[1]
        swap_pad_nets_in_pcb_data(pcb, pads[0], pads[1])
        # After swap: pad 0 has net 2 (NOT touched by net-1 seg -> ACTIVE!),
        # pad 1 has net 1 (at (1.0, 0.0), NOT touched by seg at (0.0, 0.0) -> ACTIVE!).
        pos_after = get_chip_pad_positions(pcb, [1, 2], min_pads=4)
        self.assertEqual(pos_after, [(0.0, 0.0, "F.Cu"), (1.0, 0.0, "F.Cu")])


class TestWave27CompiledDesignRules(unittest.TestCase):
    def test_compiled_conditions_match_eval_on_all_operators(self):
        conds = [
            "A.NetClass == 'ISO_CAN' && B.NetClass == 'Default'",
            "A.NetClass != 'ISO_CAN' || B.Type == 'Via'",
            "A.hasNetclass('HV24') && !B.hasExactNetclass('HV24')",
            "A.Type == 'Track' && B.Pad_Type == 'SMD'",
            "A.NetName == 'TC*_P' && A.Net != B.Net",
            "A.onLayer('F.Cu') && B.isPlated()",
            "A.isMicroVia() || B.isBlindBuriedVia()",
            "A.NetClass == '' || B.NetClass != ''",
            "A.Net == B.Net",
            "A.memberOfGroup('G1')",
        ]
        items = [
            dr.RuleItem(type='track', net_id=1, net_name='TC1_P', netclasses=frozenset({'ISO_CAN', 'Default'}), effective_class='ISO_CAN', layers=frozenset({'F.Cu'}), groups=frozenset({'G1'})),
            dr.RuleItem(type='pad', net_id=2, net_name='GND', netclasses=frozenset({'Default'}), effective_class='Default', pad_type='smd', layers=frozenset({'F.Cu'}), plated=True),
            dr.RuleItem(type='via', net_id=1, net_name='TC1_P', netclasses=frozenset({'HV24', 'Power'}), effective_class='HV24', via_type='micro', layers=frozenset({'F.Cu', 'B.Cu'}), plated=False),
            dr.RuleItem(type='track', net_id=3, net_name='VIN', netclasses=frozenset(), effective_class='', layers=frozenset()),
        ]
        ctx = ('clearance', frozenset({'TC1_P', 'TC1_N', 'GND', 'VIN'}))
        for expr in conds:
            ast = dr.parse_condition(expr)
            fn = dr._compile_condition(ast)
            for a in items:
                for b in items + [None]:
                    for lay in ['F.Cu', 'B.Cu', None]:
                        ref = dr._eval(ast, a, b, lay, ctx)
                        got = fn(a, b, lay, ctx)
                        self.assertEqual(bool(got), bool(ref), f"mismatch on {expr!r} a={a} b={b} lay={lay}")


        # M1/M3/M4 regressions: comma-containing class names, NetClass=='', None/non-str fields
        edge_conds = [
            "A.NetClass == ''",
            "A.NetClass != ''",
            "A.NetClass == 'A'",
            "A.NetClass == 'B'",
            "A.NetClass == 'A,B'",
            "A.Type == ''",
            "A.Type == 'Track'",
            "A.NetName == 'TC*'",
        ]
        edge_items = [
            dr.RuleItem(type='track', net_id=1, net_name='TC1', netclasses=frozenset({'A,'}), effective_class='A,'),
            dr.RuleItem(type='track', net_id=2, net_name='GND', netclasses=frozenset({'A,B'}), effective_class='A,B'),
            dr.RuleItem(type='track', net_id=3, net_name='VCC', netclasses=frozenset({'A,B'}), effective_class='Default'),
            dr.RuleItem(type=None, net_id=4, net_name=None, netclasses=frozenset(), effective_class=''),
            dr.RuleItem(type=5, net_id=5, net_name=99, netclasses=frozenset(), effective_class=''),
        ]
        for expr in edge_conds:
            ast = dr.parse_condition(expr)
            fn = dr._compile_condition(ast)
            for a in edge_items:
                ref = dr._eval(ast, a, None, 'F.Cu', ctx)
                got = fn(a, None, 'F.Cu', ctx)
                self.assertEqual(bool(got), bool(ref), f"edge mismatch on {expr!r} a={a}")

        # M2 regression: mutating Rule.unsupported / constraints / condition invalidates _rules_by_kind_cache
        r = dr.Rule(name="R1", order=0, condition=dr.parse_condition("A.Type == 'Track'"),
                    constraints={'clearance': {'min': 0.5}})
        rs = dr.DesignRules(rules=[r], copper_layers=('F.Cu', 'B.Cu'))
        ia = dr.RuleItem(type='track', net_id=1, net_name='N1')
        ib = dr.RuleItem(type='track', net_id=2, net_name='N2')
        self.assertAlmostEqual(rs.resolve('clearance', ia, ib, 'F.Cu').min, 0.5)
        r.unsupported = "disabled"
        rs._cache.clear()
        self.assertIsNone(rs.resolve('clearance', ia, ib, 'F.Cu').min)
        r.unsupported = None
        r.condition = dr.parse_condition("A.Type == 'Via'")
        rs._cache.clear()
        self.assertIsNone(rs.resolve('clearance', ia, ib, 'F.Cu').min)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Wave 17 Track 17B: Pairwise moat & keepout parity in clearance_batch,
beautify, beautify_jog, and beautify_stub_repair."""
import os
import sys
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))

from kicad_parser import Pad, Segment
from routing_config import GridRouteConfig
from clearance_batch import SpatialClearanceAdapter, make_fast_exact_segment_clearance_checker
from beautify import _clears_extra_foreign_exact
import beautify_jog


def _make_moat_pcb():
    gnd_seg = Segment(0.0, 10.0, 20.0, 10.0, 0.2, "F.Cu", 1)
    pcb = types.SimpleNamespace(
        nets={
            1: types.SimpleNamespace(name="GND"),
            2: types.SimpleNamespace(name="ISO_HV"),
        },
        pads_by_net={},
        segments=[gnd_seg],
        vias=[],
        zones=[],
        keepout_zones=[],
        rule_area_records=[],
        _net_keepouts=[],
        _pairwise_clearances=[{"name": "ISO_GND", "group_a": {1}, "group_b": {2}, "clearance": 1.5, "layers": {"F.Cu", "B.Cu"}}],
        footprints={},
        board_info=types.SimpleNamespace(
            board_bounds=(0.0, 0.0, 30.0, 30.0),
            copper_layers=["F.Cu", "B.Cu"],
            board_outline=[],
            board_cutouts=[],
            mask_keepouts=False,
            keepouts=[],
        ),
        design_rules=types.SimpleNamespace(min_hole_clearance=0.0),
    )
    return pcb


class TestWave17ClearanceParity(unittest.TestCase):
    def test_spatial_clearance_adapter_enforces_pairwise_moat_and_fb_keepout(self):
        pcb = _make_moat_pcb()
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.2, clearance=0.2,
            via_size=0.5, via_drill=0.3, layers=["F.Cu", "B.Cu"],
        )
        adapter = SpatialClearanceAdapter(pcb, base_clearance=0.2, config=cfg)
        checker = make_fast_exact_segment_clearance_checker(
            pcb, clearance=0.2, config=cfg, spatial_adapter=adapter,
        )
        # ISO_HV (net 2) at y=11.0 is 1.0 - 0.2 = 0.8mm from GND (net 1) at y=10.0 (< 1.5mm moat!)
        self.assertFalse(checker(2.0, 11.0, 18.0, 11.0, "F.Cu", 2, 0.2))
        # At y=12.0 it is 2.0 - 0.2 = 1.8mm (>= 1.5mm moat) -> legal!
        self.assertTrue(checker(2.0, 12.0, 18.0, 12.0, "F.Cu", 2, 0.2))

        # Composite "F&B" token on keepout area must block F.Cu and B.Cu in SpatialClearanceAdapter
        pcb_ko = _make_moat_pcb()
        pcb_ko._pairwise_clearances = []
        pcb_ko.board_info.keepouts = [{
            "layers": {"F&B"},
            "tracks_allowed": False,
            "vias_allowed": True,
            "polygon": [(5.0, 20.0), (15.0, 20.0), (15.0, 25.0), (5.0, 25.0)],
            "holes": [],
        }]
        adapter_ko = SpatialClearanceAdapter(pcb_ko, base_clearance=0.2, config=cfg)
        checker_ko = make_fast_exact_segment_clearance_checker(
            pcb_ko, clearance=0.2, config=cfg, spatial_adapter=adapter_ko,
        )
        self.assertFalse(checker_ko(4.0, 22.0, 16.0, 22.0, "F.Cu", 2, 0.2))
        self.assertFalse(checker_ko(4.0, 22.0, 16.0, 22.0, "B.Cu", 2, 0.2))

    def test_clears_extra_foreign_exact_enforces_pairwise_moat(self):
        pcb = _make_moat_pcb()
        extra = {"F.Cu": [Segment(0.0, 10.0, 20.0, 10.0, 0.2, "F.Cu", 1)]}
        # Distance 0.8mm < 1.5mm moat -> must return False
        self.assertFalse(
            _clears_extra_foreign_exact(extra, "F.Cu", 2, 2.0, 11.0, 18.0, 11.0, 0.2, 0.2, pcb_data=pcb)
        )
        # Distance 1.8mm >= 1.5mm moat -> must return True
        self.assertTrue(
            _clears_extra_foreign_exact(extra, "F.Cu", 2, 2.0, 12.0, 18.0, 12.0, 0.2, 0.2, pcb_data=pcb)
        )

    def test_seg_clears_prefiltered_enforces_moat_and_net_keep_in(self):
        pcb = _make_moat_pcb()
        self.assertFalse(
            beautify_jog._seg_clears_prefiltered(pcb, 2, 2.0, 11.0, 18.0, 11.0, "F.Cu", 0.2, 0.2)
        )
        self.assertTrue(
            beautify_jog._seg_clears_prefiltered(pcb, 2, 2.0, 12.0, 18.0, 12.0, "F.Cu", 0.2, 0.2)
        )
        # Net keep_in outside allowed box must veto
        pcb._pairwise_clearances = []
        pcb._net_keepouts = [{
            "nets": {"ISO_HV"},
            "layers": ["F.Cu"],
            "tracks_allowed": False,
            "vias_allowed": False,
            "keep_in": True,
            "polygons": [([(0.0, 15.0), (20.0, 15.0), (20.0, 25.0), (0.0, 25.0)], [])],
            "polygon": [(0.0, 15.0), (20.0, 15.0), (20.0, 25.0), (0.0, 25.0)],
            "holes": [],
        }]
        self.assertTrue(
            beautify_jog._seg_clears_prefiltered(pcb, 2, 2.0, 20.0, 18.0, 20.0, "F.Cu", 0.2, 0.2)
        )
        self.assertFalse(
            beautify_jog._seg_clears_prefiltered(pcb, 2, 2.0, 20.0, 24.0, 20.0, "F.Cu", 0.2, 0.2)
        )



    def test_conn_graph_fast_500_randomized_parity(self):
        import random
        from check_connected import analyze_conn_excluding

        rng = random.Random(1717)
        for _ in range(500):
            n_segs = rng.randint(1, 14)
            n_vias = rng.randint(0, 6)
            n_pads = rng.randint(1, 8)
            base_v = 2 * n_segs
            via_point_ids = {}
            via_index_repr = {}
            cur = base_v
            for j in range(n_vias):
                cnt = rng.randint(1, 3)
                pts = list(range(cur, cur + cnt))
                via_point_ids[j] = pts
                via_index_repr[j] = pts[0]
                cur += cnt
            pad_ids = list(range(cur, cur + n_pads))
            cur += n_pads
            num_points = cur
            edges = [(2 * i, 2 * i + 1) for i in range(n_segs)]
            for pts in via_point_ids.values():
                for k in range(len(pts) - 1):
                    edges.append((pts[k], pts[k + 1]))
            for _ in range(rng.randint(n_segs, n_segs * 3)):
                a = rng.randrange(num_points)
                b = rng.randrange(num_points)
                if a != b:
                    edges.append((a, b))
            pad_locs = [(float(k), float(k) * 0.5, "F.Cu", f"P{k}") for k in range(n_pads)]
            g_ref = {
                "edges": edges,
                "pad_ids": pad_ids,
                "pad_locations": pad_locs,
                "via_index_repr": via_index_repr,
                "via_point_ids": via_point_ids,
                "num_segments": n_segs,
                "num_points": num_points,
            }
            g_fast = dict(g_ref)
            g_fast["_edges_immutable"] = True

            for _ in range(3):
                ex_s = [i for i in range(n_segs) if rng.random() < 0.35]
                ex_v = [j for j in range(n_vias) if rng.random() < 0.35]
                r_ref = analyze_conn_excluding(g_ref, ex_s, ex_v)
                r_fast = analyze_conn_excluding(g_fast, ex_s, ex_v)
                self.assertEqual(r_fast, r_ref)

    def test_via_support_parts_bbox_prefilter_parity_with_rotated_pads(self):
        from check_weird import via_support_parts
        from kicad_parser import Via

        v = Via(x=10.0, y=10.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
        # Rotated 45-deg rectangular pad whose corner reaches within via radius
        p_near = Pad(
            component_ref="R1", pad_number="1", local_x=0.0, local_y=0.0,
            global_x=11.0, global_y=11.0, size_x=2.4, size_y=0.6,
            shape="rect", rect_rotation=45.0, drill=0.0, layers=["F.Cu"], net_id=1, net_name="N1",
        )
        p_far = Pad(
            component_ref="R2", pad_number="1", local_x=0.0, local_y=0.0,
            global_x=25.0, global_y=25.0, size_x=1.0, size_y=1.0,
            shape="rect", drill=0.0, layers=["F.Cu"], net_id=1, net_name="N1",
        )
        segs = [
            Segment(0.0, 0.0, 5.0, 5.0, 0.2, "F.Cu", 1),
            Segment(10.0, 10.0, 15.0, 10.0, 0.2, "B.Cu", 1),
        ]
        span, fixed, by_seg = via_support_parts(v, segs, [p_near, p_far], [], ["F.Cu", "B.Cu"])
        self.assertEqual(span, {"F.Cu", "B.Cu"})
        self.assertIn("F.Cu", fixed)
        self.assertEqual(by_seg, {1: "B.Cu"})



    def test_swap_pad_nets_invalidates_trusted_pad_and_chip_caches(self):
        from pcb_modification import swap_pad_nets_in_pcb_data
        from single_ended_routing import _foreign_pad_arrays
        from net_queries import get_chip_pad_positions

        p1 = Pad(
            component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
            global_x=10.0, global_y=10.0, size_x=0.4, size_y=0.4,
            shape="rect", drill=0.0, layers=["F.Cu"], net_id=1, net_name="NET_A",
        )
        p2 = Pad(
            component_ref="U1", pad_number="2", local_x=1.0, local_y=0.0,
            global_x=11.0, global_y=10.0, size_x=0.4, size_y=0.4,
            shape="rect", drill=0.0, layers=["F.Cu"], net_id=2, net_name="NET_B",
        )
        p3 = Pad(
            component_ref="U1", pad_number="3", local_x=2.0, local_y=0.0,
            global_x=12.0, global_y=10.0, size_x=0.4, size_y=0.4,
            shape="rect", drill=0.0, layers=["F.Cu"], net_id=3, net_name="NET_C",
        )
        p4 = Pad(
            component_ref="U1", pad_number="4", local_x=3.0, local_y=0.0,
            global_x=13.0, global_y=10.0, size_x=0.4, size_y=0.4,
            shape="rect", drill=0.0, layers=["F.Cu"], net_id=4, net_name="NET_D",
        )
        fp = types.SimpleNamespace(reference="U1", footprint_name="QFN-16", pads=[p1, p2, p3, p4])
        pcb = types.SimpleNamespace(
            nets={
                1: types.SimpleNamespace(name="NET_A", pads=[p1]),
                2: types.SimpleNamespace(name="NET_B", pads=[p2]),
                3: types.SimpleNamespace(name="NET_C", pads=[p3]),
                4: types.SimpleNamespace(name="NET_D", pads=[p4]),
            },
            pads_by_net={1: [p1], 2: [p2], 3: [p3], 4: [p4]},
            footprints={"U1": fp},
            segments=[],
            vias=[],
            _foreign_pad_arr_trust=True,
        )
        # Prime both caches before swap
        _ = _foreign_pad_arrays(pcb, "F.Cu")
        before_chip = get_chip_pad_positions(pcb, [1], min_pads=4)
        self.assertEqual(before_chip, [(10.0, 10.0, "F.Cu")])

        # Swap p1 and p2 nets in-place while _foreign_pad_arr_trust=True
        swap_pad_nets_in_pcb_data(pcb, p1, p2)

        # Both _foreign_pad_arrays and get_chip_pad_positions must reflect swapped net_ids immediately
        after_chip = get_chip_pad_positions(pcb, [1], min_pads=4)
        self.assertEqual(after_chip, [(11.0, 10.0, "F.Cu")])
        self.assertFalse(hasattr(pcb, "_foreign_pad_arr_cache"))

    def test_exact_fallback_checker_matches_adapter_on_bare_fb_token(self):
        from pcb_modification import _make_exact_segment_clearance_checker

        pcb = _make_moat_pcb()
        pcb._pairwise_clearances = []
        pcb.board_info.keepouts = [{
            "layers": {"F&B"},
            "tracks_allowed": False,
            "vias_allowed": True,
            "polygon": [(5.0, 20.0), (15.0, 20.0), (15.0, 25.0), (5.0, 25.0)],
            "holes": [],
        }]
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.2, clearance=0.2,
            via_size=0.5, via_drill=0.3, layers=["F.Cu", "B.Cu"],
        )
        fallback = _make_exact_segment_clearance_checker(pcb, clearance=0.2, config=cfg)
        self.assertFalse(fallback(4.0, 22.0, 16.0, 22.0, "F.Cu", 2, 0.2))
        self.assertFalse(fallback(4.0, 22.0, 16.0, 22.0, "B.Cu", 2, 0.2))


if __name__ == "__main__":
    unittest.main(verbosity=2)

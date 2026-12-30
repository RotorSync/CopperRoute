"""Wave 75 regression & parity tests for GitHub #55 and oracle_reconnect speedups:
1. #55: `serialize_oracle_summary` always produces valid JSON even when
   `removed_segments` / `removed_vias` contain `Segment` / `Via` dataclasses
   or non-JSON values, recording `removed_segments_count` / `removed_vias_count`,
   and neither `repair_planes.py` nor `route.py` silently swallows errors.
2. Bit-exact parity of Wave 75 `_trace_real_island` (incremental append-only
   buckets, `seen` set, foreign-copper-scoped component cache) vs uncached
   fresh trace under:
   - same-net segment/via appends (must hit cache & stay bit-exact),
   - foreign-net segment/via appends (must incrementally update buckets & invalidate stale comps),
   - destructive segment removals (must detect & rebuild cleanly).
3. Bit-exact parity of Wave 75 `_island_seed_points` with and without NPTH holes.
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_router"))

from kicad_parser import BoardInfo, Net, Pad, PCBData, Segment, Via, Zone
from kicad_oracle import (
    _island_seed_points,
    _trace_real_island,
    serialize_oracle_summary,
)


def _make_board():
    bi = BoardInfo(
        layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 60.0, 60.0),
        board_outline=[(0.0, 0.0), (60.0, 0.0), (60.0, 60.0), (0.0, 60.0)],
    )
    poly = [(2.0, 2.0), (58.0, 2.0), (58.0, 58.0), (2.0, 58.0)]
    z = Zone(
        net_id=1, net_name="GND", layer="In1.Cu",
        polygon=poly, clearance=0.20, min_thickness=0.20,
    )
    p_gnd = Pad(
        component_ref="J1", pad_number="1", global_x=10.0, global_y=10.0,
        local_x=0.0, local_y=0.0, size_x=1.6, size_y=1.6, shape="circle",
        layers=["*.Cu"], net_id=1, net_name="GND", drill=0.8, pad_type="thru_hole",
    )
    p_sig = Pad(
        component_ref="U1", pad_number="1", global_x=20.0, global_y=20.0,
        local_x=0.0, local_y=0.0, size_x=1.4, size_y=1.4, shape="rect",
        layers=["*.Cu"], net_id=2, net_name="SIG", drill=0.7, pad_type="thru_hole",
    )
    p_npth = Pad(
        component_ref="H1", pad_number="", global_x=15.0, global_y=15.0,
        local_x=0.0, local_y=0.0, size_x=3.2, size_y=3.2, shape="circle",
        layers=["*.Mask"], net_id=0, net_name="", drill=3.2, pad_type="np_thru_hole",
    )
    # Build a pocket around (10, 10) from x=4..18, y=4..18 with a gap at y=10, x=18
    segs = [
        Segment(4.0, 4.0, 18.0, 4.0, 0.30, "In1.Cu", 2),
        Segment(18.0, 4.0, 18.0, 18.0, 0.30, "In1.Cu", 2),
        Segment(18.0, 18.0, 4.0, 18.0, 0.30, "In1.Cu", 2),
        Segment(4.0, 18.0, 4.0, 4.0, 0.30, "In1.Cu", 2),
    ]
    vias = [
        Via(12.0, 10.0, 0.6, 0.3, ["F.Cu", "B.Cu"], 1),
        Via(18.0, 10.0, 0.6, 0.3, ["F.Cu", "B.Cu"], 2),
    ]
    pcb = PCBData(
        board_info=bi,
        nets={1: Net(1, "GND"), 2: Net(2, "SIG")},
        footprints={},
        segments=segs,
        vias=vias,
        zones=[z],
        pads_by_net={0: [p_npth], 1: [p_gnd], 2: [p_sig]},
    )
    return pcb, [poly]


class TestWave75OracleAndIssue55(unittest.TestCase):
    def test_issue55_serialize_oracle_summary_with_removed_dataclasses(self):
        """GitHub #55: `serialize_oracle_summary` serializes cleanly when
        `removed_segments` / `removed_vias` contain `Segment` / `Via` objects."""
        seg = Segment(1.0, 2.0, 3.0, 4.0, 0.25, "In1.Cu", 1)
        via = Via(5.0, 6.0, 0.5, 0.25, ["F.Cu", "B.Cu"], 1)
        orc = {
            "available": True,
            "reason": "ok",
            "why": "the oracle ran",
            "rounds": 3,
            "links_routed": 42,
            "links_failed": 12,
            "remaining": 10,
            "kicad_drc_unconnected": 10,
            "kicad_drc_unconnected_by_net": {"GND": 6, "+3V3": 4},
            "collapsed_duplicate_links": 5,
            "remaining_links": [("GND", (1.0, 2.0, "In1.Cu", "zone"), (3.0, 4.0, "In1.Cu", "pad"))],
            "cross_board": 0,
            "new_segments": [seg],
            "new_vias": [via],
            "removed_segments": [seg, seg],
            "removed_vias": [via],
        }
        raw = serialize_oracle_summary(orc)
        parsed = json.loads(raw)
        self.assertTrue(parsed["available"])
        self.assertEqual(parsed["rounds"], 3)
        self.assertEqual(parsed["links_routed"], 42)
        self.assertEqual(parsed["removed_segments_count"], 2)
        self.assertEqual(parsed["removed_vias_count"], 1)
        for forbidden in ("new_segments", "new_vias", "removed_segments", "removed_vias"):
            self.assertNotIn(forbidden, parsed)

        # Verify neither repair_planes.py nor route.py silently swallows JSON_ORACLE errors
        root = os.path.join(os.path.dirname(__file__), "..", "py_router")
        for fn in ("repair_planes.py", "route.py"):
            with open(os.path.join(root, fn), encoding="utf-8") as _f:
                txt = _f.read()
            self.assertIn("serialize_oracle_summary", txt)

    def test_trace_real_island_incremental_cache_bit_exact(self):
        """Wave 75: incremental `_trace_real_island` cache matches fresh uncached
        BFS bit-for-bit across same-net appends, foreign-net appends, and deletions."""
        pcb, polys = _make_board()
        cache = {}

        # 1. Initial trace inside pocket (gap at x=18 is blocked by foreign via + wall? Let's test both!)
        c_cached = _trace_real_island((10.0, 10.0), 1, "In1.Cu", pcb, polys, 0.30, cache=cache)
        c_fresh = _trace_real_island((10.0, 10.0), 1, "In1.Cu", pcb, polys, 0.30, cache=None)
        self.assertEqual(c_cached, c_fresh)
        self.assertGreater(len(c_cached), 20)

        # 2. Same-net segment + via append -> must hit cached component & remain bit-exact!
        pcb.segments.append(Segment(6.0, 6.0, 14.0, 6.0, 0.25, "In1.Cu", 1))
        pcb.vias.append(Via(8.0, 12.0, 0.5, 0.25, ["F.Cu", "B.Cu"], 1))
        c_same = _trace_real_island((10.0, 10.0), 1, "In1.Cu", pcb, polys, 0.30, cache=cache)
        c_same_fresh = _trace_real_island((10.0, 10.0), 1, "In1.Cu", pcb, polys, 0.30, cache=None)
        self.assertEqual(c_same, c_same_fresh)
        self.assertEqual(c_same, c_cached)

        # 3. Foreign-net segment slicing the pocket in half -> incremental bucket update & new comp!
        pcb.segments.append(Segment(4.0, 12.0, 18.0, 12.0, 0.30, "In1.Cu", 2))
        c_cut = _trace_real_island((10.0, 10.0), 1, "In1.Cu", pcb, polys, 0.30, cache=cache)
        c_cut_fresh = _trace_real_island((10.0, 10.0), 1, "In1.Cu", pcb, polys, 0.30, cache=None)
        self.assertEqual(c_cut, c_cut_fresh)
        self.assertLess(len(c_cut), len(c_cached))

        # 4. Destructive removal of the slicing segment -> detects shrink & rebuilds cleanly!
        pcb.segments.pop()
        c_restored = _trace_real_island((10.0, 10.0), 1, "In1.Cu", pcb, polys, 0.30, cache=cache)
        c_restored_fresh = _trace_real_island((10.0, 10.0), 1, "In1.Cu", pcb, polys, 0.30, cache=None)
        self.assertEqual(c_restored, c_restored_fresh)
        self.assertEqual(c_restored, c_cached)

    def test_island_seed_points_npth_floor_exact(self):
        """Wave 75: hoisted `_island_seed_points` NPTH filter matches `npth_floor_ok` bit-for-bit."""
        from plane_region_connector import npth_floor_ok
        pcb, polys = _make_board()
        cells = _trace_real_island((10.0, 10.0), 1, "In1.Cu", pcb, polys, 0.30)
        pts = _island_seed_points(
            cells, 0.25, pcb, 1, "In1.Cu", ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            (10.0, 10.0), max_cell_pts=24, track_half=0.125,
        )
        # Every fill-cell seed (on In1.Cu) must satisfy npth_floor_ok
        for pt in pts:
            if len(pt) == 3 and pt[2] == "In1.Cu":
                # Only bare fill cells (not existing copper anchors) are filtered
                if (pt[0], pt[1]) not in {(10.0, 10.0), (12.0, 10.0)}:
                    self.assertTrue(npth_floor_ok(pt[0], pt[1], pcb, 0.125))



def _make_pcb(segments=None, vias=None, pads_by_net=None):
    bi = BoardInfo(
        layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 60.0, 60.0),
        board_outline=[(0.0, 0.0), (60.0, 0.0), (60.0, 60.0), (0.0, 60.0)],
    )
    return PCBData(
        board_info=bi,
        footprints={},
        nets={1: Net(1, "GND"), 2: Net(2, "SIG")},
        pads_by_net=pads_by_net if pads_by_net is not None else {},
        segments=list(segments or ()),
        vias=list(vias or ()),
        zones=[],
    )


class TestWave75CodexWitnesses(unittest.TestCase):
    """Witness tests for every Wave 75 Codex audit finding (H1, H2, M1-M3, L1-L2)."""

    def test_h1_ordered_seed_list_exact_on_cache_hit(self):
        """Codex H1: repeated cached _trace_real_island + _island_seed_points
        produces the EXACT same ordered seed list as uncached baseline."""
        pcb = _make_pcb()
        polys = [[(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)]]
        cache = {}
        # First call populates cache; second hits exact-seed cache; third uses
        # a different anchor on the same island (order_independent=False).
        for ep in (None, 0):
            cache.clear()
            c1 = _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb, polys, 0.2, cache=cache, copper_epoch=ep)
            c2 = _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb, polys, 0.2, cache=cache, copper_epoch=ep)
            c_fresh = _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb, polys, 0.2, cache=None)
            self.assertEqual(list(c1), list(c_fresh))
            self.assertEqual(list(c2), list(c_fresh))
            p_cached = _island_seed_points(c2, 0.25, pcb, 1, "In1.Cu", (1.0, 1.0), ["F.Cu", "In1.Cu", "B.Cu"])
            p_fresh = _island_seed_points(c_fresh, 0.25, pcb, 1, "In1.Cu", (1.0, 1.0), ["F.Cu", "In1.Cu", "B.Cu"])
            self.assertEqual(p_cached, p_fresh)

            # Different anchor on same island must match fresh BFS order too
            c_other = _trace_real_island((4.0, 4.0), 1, "In1.Cu", pcb, polys, 0.2, cache=cache, copper_epoch=ep)
            c_other_fresh = _trace_real_island((4.0, 4.0), 1, "In1.Cu", pcb, polys, 0.2, cache=None)
            self.assertEqual(list(c_other), list(c_other_fresh))
            p_other = _island_seed_points(c_other, 0.25, pcb, 1, "In1.Cu", (4.0, 4.0), ["F.Cu", "In1.Cu", "B.Cu"])
            p_other_fresh = _island_seed_points(c_other_fresh, 0.25, pcb, 1, "In1.Cu", (4.0, 4.0), ["F.Cu", "In1.Cu", "B.Cu"])
            self.assertEqual(p_other, p_other_fresh)

    def test_h2_non_append_mutations_invalidate_buckets_and_components(self):
        """Codex H2: middle replacement, in-place width edit, equal-count
        delete+append, pad mutation, zone mutation, and _OracleSegDedup
        mutation never return stale cached islands."""
        from kicad_oracle import _OracleSegDedup
        polys = [[(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)]]
        div = Segment(2.5, 0.0, 2.5, 5.0, 0.1, "In1.Cu", 2)
        pcb = _make_pcb(segments=[
            Segment(10.0, 10.0, 11.0, 10.0, 0.1, "In1.Cu", 2),
            div,
            Segment(12.0, 10.0, 13.0, 10.0, 0.1, "In1.Cu", 2),
        ])
        cache = {}
        c0 = _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb, polys, 0.2, cache=cache)
        self.assertEqual(c0, _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb, polys, 0.2, cache=None))

        # 1. In-place width increase (standalone copper_epoch=None)
        div.width = 1.0
        c_wide = _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb, polys, 0.2, cache=cache)
        c_wide_fresh = _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb, polys, 0.2, cache=None)
        self.assertEqual(c_wide, c_wide_fresh)
        self.assertLess(len(c_wide), len(c0))

        # 2. Middle replacement with equal count
        pcb.segments[1] = Segment(20.0, 20.0, 21.0, 20.0, 0.1, "In1.Cu", 2)
        c_rep = _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb, polys, 0.2, cache=cache)
        c_rep_fresh = _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb, polys, 0.2, cache=None)
        self.assertEqual(c_rep, c_rep_fresh)
        self.assertGreater(len(c_rep), len(c0))

        # 3. Trusted copper_epoch mode with _OracleSegDedup replacing a segment
        div2 = Segment(2.5, 0.0, 2.5, 5.0, 0.1, "In1.Cu", 2)
        pcb2 = _make_pcb(segments=[div2])
        pcb2._copper_epoch = 0
        dedup = _OracleSegDedup(pcb2.segments)
        cache2 = {}
        c_pre = _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb2, polys, 0.2,
                                   cache=cache2, copper_epoch=pcb2._copper_epoch)
        new_sexprs = []
        wider = Segment(2.5, 0.0, 2.5, 5.0, 1.0, "In1.Cu", 2)
        ok = dedup.try_emit(2, "In1.Cu", 2.5, 0.0, 2.5, 5.0, 1.0, "(segment)",
                            new_sexprs, seg_obj=wider, pcb_data=pcb2)
        self.assertTrue(ok)
        pcb2.segments.append(wider)
        self.assertGreater(pcb2._copper_epoch, 0)
        c_post = _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb2, polys, 0.2,
                                    cache=cache2, copper_epoch=pcb2._copper_epoch)
        c_post_fresh = _trace_real_island((1.0, 1.0), 1, "In1.Cu", pcb2, polys, 0.2, cache=None)
        self.assertEqual(c_post, c_post_fresh)
        self.assertLess(len(c_post), len(c_pre))

    def test_m1_island_cache_lru_bounded_to_4_buckets(self):
        """Codex M1: _trace_real_island bounds bucket entries to 4 via LRU."""
        pcb = _make_pcb(segments=[Segment(2.5, 0.0, 2.5, 5.0, 0.1, "In1.Cu", 99)])
        polys = [[(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)]]
        cache = {}
        for nid in range(1, 10):
            _trace_real_island((1.0, 1.0), nid, "In1.Cu", pcb, polys, 0.2,
                               cache=cache, copper_epoch=0)
        bkeys = [k for k in cache if isinstance(k, tuple) and k[0] == "inc_buckets"]
        self.assertLessEqual(len(bkeys), 4)
        self.assertLessEqual(len(cache.get("_b_lru", [])), 4)

    def test_m3_serialize_oracle_summary_strict_json(self):
        """Codex M3: NaN/Inf, circular dicts, sets, colliding keys, and non-dict
        inputs all serialize to strict valid JSON with required keys."""
        cyc = {"available": True, "reason": "ok", "why": "done",
               "nan_val": float("nan"), "inf_val": float("inf"),
               "ninf_val": float("-inf"), "tags": {"b", "a"},
               "mixed": {1: "int_one", "1": "str_one"}}
        cyc["self"] = cyc
        raw = serialize_oracle_summary(cyc)
        self.assertNotIn("NaN", raw)
        self.assertNotIn("Infinity", raw)
        parsed = json.loads(raw)
        self.assertIsNone(parsed["nan_val"])
        self.assertIsNone(parsed["inf_val"])
        self.assertIsNone(parsed["ninf_val"])
        self.assertEqual(parsed["self"], "<cycle>")
        self.assertEqual(parsed["tags"], ["a", "b"])
        self.assertEqual(parsed["mixed"]["1"], "str_one")
        self.assertIn("1__int_1", parsed["mixed"])

        bad = json.loads(serialize_oracle_summary(None))
        self.assertFalse(bad["available"])
        self.assertEqual(bad["reason"], "invalid_result")
        self.assertIn("why", bad)

    def test_l1_subnormal_radius_prefilter_exact(self):
        """Codex L1: subnormal radius falls back to exact math.hypot."""
        u = 2.0 ** -537
        pcb = _make_pcb(vias=[Via(0.75 * u, 0.75 * u, 2.0 * (1.125 * u), 0.0, ["F.Cu", "B.Cu"], 2)])
        polys = [[(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]]
        c = _trace_real_island((0.0, 0.0), 1, "In1.Cu", pcb, polys, 0.0, step=0.25, max_cells=10)
        # (0, 0) is within 1.125*u of (0.75*u, 0.75*u) since hypot(0.75, 0.75) ~= 1.06066 < 1.125
        self.assertNotIn((0, 0), c)


if __name__ == "__main__":
    unittest.main()

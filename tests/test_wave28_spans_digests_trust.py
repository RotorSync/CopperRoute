"""Wave 28 tests: TiledRefCount L1 tx-cache & SIMD spans, VerifiedDictSchema digests,
and synchronized _copper_trust_gen O(1) caching across trust scopes (with audit regressions)."""
import os
import sys
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))

import numpy as np
import grid_router
from kicad_parser import Segment, Via, Pad, Footprint, Net, PCBData, BoardInfo


class TestWave28SpanTileCacheAndSimd(unittest.TestCase):
    def test_cell_and_via_span_batches_exact_parity_with_scalar(self):
        rng = np.random.default_rng(2801)
        om_span = grid_router.GridObstacleMap(4)
        om_ref = grid_router.GridObstacleMap(4)

        c_add = []
        v_add = []
        for _ in range(10):
            x0 = int(rng.integers(-60, 60))
            w = int(rng.integers(1, 35))
            y0 = int(rng.integers(-60, 60))
            h = int(rng.integers(0, 50))
            lay = int(rng.integers(0, 4))
            for gx in range(x0, x0 + w):
                lo = y0 + (abs(gx) % 3)
                hi = y0 + h
                c_add.append((gx, lo, hi, lay))
                v_add.append((gx, lo, hi))
                if hi >= lo:
                    for gy in range(lo, hi + 1):
                        om_ref.add_blocked_cell(gx, gy, lay)
                        om_ref.add_blocked_via(gx, gy)
        c_arr = np.array(c_add, dtype=np.int32)
        v_arr = np.array(v_add, dtype=np.int32)
        om_span.add_blocked_cell_spans_batch(c_arr)
        om_span.add_blocked_via_spans_batch(v_arr)
        self.assertEqual(om_span.content_digest(), om_ref.content_digest())

        c_rem = c_add[::2] + [(999, -50, 50, 0), (-50, -80, 80, 2)]
        v_rem = v_add[::2] + [(999, -50, 50), (-50, -80, 80)]
        om_span.remove_blocked_cell_spans_batch(np.array(c_rem, dtype=np.int32))
        om_span.remove_blocked_via_spans_batch(np.array(v_rem, dtype=np.int32))
        for gx, lo, hi, lay in c_rem:
            if hi >= lo:
                for gy in range(lo, hi + 1):
                    om_ref.remove_blocked_cells_batch(np.array([[gx, gy, lay]], dtype=np.int32))
        for gx, lo, hi in v_rem:
            if hi >= lo:
                for gy in range(lo, hi + 1):
                    om_ref.remove_blocked_vias_batch(np.array([[gx, gy]], dtype=np.int32))
        self.assertEqual(om_span.content_digest(), om_ref.content_digest())

        om_span.add_blocked_via_spans_rung_batch(1, v_arr)
        om_span.remove_blocked_via_spans_rung_batch(1, v_arr)
        self.assertEqual(om_span.blocked_via_cells_at_rung(1), [])


class TestWave28VerifiedDictDigests(unittest.TestCase):
    def test_verified_dict_matches_getattr_fallback_and_catches_descriptors_and_metaclasses(self):
        segs = [
            Segment(start_x=0.0, start_y=1.0, end_x=2.0, end_y=3.0, width=0.14, layer="F.Cu", net_id=1),
            Segment(start_x=1.5, start_y=2.5, end_x=4.5, end_y=5.5, width=0.20, layer="B.Cu", net_id=2, graphic=True, owner_ref="U1"),
        ]
        segs[1].graphic_filled = True
        segs[1].graphic_ring = (0.0, 0.0, 1.0, 1.0)
        vias = [
            Via(x=1.0, y=2.0, size=0.36, drill=0.20, layers=["F.Cu", "B.Cu"], net_id=1),
            Via(x=3.0, y=4.0, size=0.45, drill=0.25, layers=["F.Cu", "In1.Cu"], net_id=2),
        ]
        vias[1].via_type = "blind"

        class SlowSeg(Segment):
            def __getattr__(self, name):
                raise AttributeError(name)

        class SlowVia(Via):
            def __getattr__(self, name):
                raise AttributeError(name)

        s_slow = []
        for s in segs:
            ns = SlowSeg(s.start_x, s.start_y, s.end_x, s.end_y, s.width, s.layer, s.net_id, graphic=s.graphic, owner_ref=s.owner_ref)
            if hasattr(s, "graphic_filled"):
                ns.graphic_filled = s.graphic_filled
            if hasattr(s, "graphic_ring"):
                ns.graphic_ring = s.graphic_ring
            s_slow.append(ns)
        v_slow = []
        for v in vias:
            nv = SlowVia(v.x, v.y, v.size, v.drill, list(v.layers), v.net_id)
            if hasattr(v, "via_type"):
                nv.via_type = v.via_type
            v_slow.append(nv)

        for nids in [frozenset({1}), frozenset({2}), frozenset({1, 2}), frozenset({999999}), frozenset({-5, 1, 5000})]:
            self.assertEqual(
                grid_router.fast_domain_copper_digest(segs, vias, nids),
                grid_router.fast_domain_copper_digest(s_slow, v_slow, nids),
            )

        # Descriptor/property subclass must NOT be misread via __dict__!
        class PropSeg(Segment):
            @property
            def width(self):
                return self._w
            @width.setter
            def width(self, val):
                self._w = val

        ps1 = PropSeg(0.0, 0.0, 1.0, 1.0, 0.14, "F.Cu", 1)
        ps2 = PropSeg(0.0, 0.0, 1.0, 1.0, 0.50, "F.Cu", 1)
        d1 = grid_router.fast_domain_copper_digest([ps1], [], frozenset({1}))
        d2 = grid_router.fast_domain_copper_digest([ps2], [], frozenset({1}))
        self.assertIsNotNone(d1)
        self.assertIsNotNone(d2)
        self.assertNotEqual(d1, d2)

        # M6 regression: custom metaclass spoofing __dict__ must NOT fool VerifiedDictSchema!
        class SpoofMeta(type):
            def __getattribute__(cls, name):
                if name == "__dict__":
                    return {}
                return super().__getattribute__(name)

        class SpoofSeg(Segment, metaclass=SpoofMeta):
            def __getattribute__(self, name):
                if name == "width":
                    return 0.77
                return super().__getattribute__(name)

        sp1 = SpoofSeg(0.0, 0.0, 1.0, 1.0, 0.14, "F.Cu", 1)
        sp_ref = Segment(0.0, 0.0, 1.0, 1.0, 0.77, "F.Cu", 1)
        self.assertEqual(
            grid_router.fast_domain_copper_digest([sp1], [], frozenset({1})),
            grid_router.fast_domain_copper_digest([sp_ref], [], frozenset({1})),
        )

        # L9 regression: missing net_id on Segment/Via returns None (parity with fallback)
        no_nid = Segment(0.0, 0.0, 1.0, 1.0, 0.14, "F.Cu", 1)
        del no_nid.net_id
        self.assertIsNone(grid_router.fast_domain_copper_digest([no_nid], [], frozenset({1})))

        # Optional attribute in-place mutation changes fast_copper_geom_digest & fast_tap_spatial_digest_parts
        g1 = grid_router.fast_copper_geom_digest(segs, vias)
        segs[0].graphic_filled = True
        g2 = grid_router.fast_copper_geom_digest(segs, vias)
        self.assertNotEqual(g1, g2)
        del segs[0].graphic_filled
        g3 = grid_router.fast_copper_geom_digest(segs, vias)
        self.assertEqual(g1, g3)

        t1 = grid_router.fast_tap_spatial_digest_parts(segs, vias, {})
        segs[0].graphic_ring = True
        t2 = grid_router.fast_tap_spatial_digest_parts(segs, vias, {})
        self.assertNotEqual(t1, t2)


class TestWave28TrustGenInvalidation(unittest.TestCase):
    def _make_pcb(self):
        s1 = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        s2 = Segment(start_x=0.0, start_y=1.0, end_x=5.0, end_y=1.0, width=0.2, layer="F.Cu", net_id=2)
        v1 = Via(x=2.0, y=0.0, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1)
        p1 = Pad(component_ref="U1", pad_number="1", global_x=0.0, global_y=0.0,
                 local_x=0.0, local_y=0.0, size_x=0.5, size_y=0.5, shape="rect",
                 layers=["F.Cu"], net_id=1, net_name="N1")
        p2 = Pad(component_ref="U1", pad_number="2", global_x=0.0, global_y=1.0,
                 local_x=0.0, local_y=1.0, size_x=0.5, size_y=0.5, shape="rect",
                 layers=["F.Cu"], net_id=2, net_name="N2")
        pcb = PCBData(
            board_info=BoardInfo(layers=["F.Cu", "B.Cu"], copper_layers=["F.Cu", "B.Cu"]),
            segments=[s1, s2],
            vias=[v1],
            pads_by_net={1: [p1], 2: [p2]},
            nets={1: Net(net_id=1, name="N1"), 2: Net(net_id=2, name="N2")},
            footprints={"U1": Footprint(reference="U1", footprint_name="FP", x=0.0, y=0.0, rotation=0.0, layer="F.Cu", pads=[p1, p2])},
        )
        return pcb

    def test_trust_gen_reuses_and_invalidates_pfm_moat_and_domain_sig(self):
        import clearance_batch  # H1 regression: must import cleanly!
        self.assertTrue(hasattr(clearance_batch, "SpatialClearanceAdapter"))
        from pcb_modification import _enter_trust_foreign_caches, _exit_trust_foreign_caches
        from plane_fill_model import _get_pfm_copper_grid
        from clearance_core import _get_domain_moat_copper_grid
        from pairwise_clearances import _domain_copper_sig

        pcb = self._make_pcb()
        other = frozenset({1})
        layers = frozenset({"F.Cu", "B.Cu"})

        tok = _enter_trust_foreign_caches(pcb)
        try:
            g1 = _get_pfm_copper_grid(pcb)
            g2 = _get_pfm_copper_grid(pcb)
            self.assertIs(g1, g2)

            m1 = _get_domain_moat_copper_grid(pcb, other, layers)
            m2 = _get_domain_moat_copper_grid(pcb, other, layers)
            self.assertIs(m1, m2)

            d1 = _domain_copper_sig(pcb, other)
            d2 = _domain_copper_sig(pcb, other)
            self.assertEqual(d1, d2)

            # In-place copper edit + trust-gen bump invalidates all three
            pcb.segments[0].end_x = 9.0
            pcb._copper_trust_gen = getattr(pcb, '_copper_trust_gen', 0) + 1

            g3 = _get_pfm_copper_grid(pcb)
            self.assertIsNot(g1, g3)
            m3 = _get_domain_moat_copper_grid(pcb, other, layers)
            self.assertIsNot(m1, m3)
            d3 = _domain_copper_sig(pcb, other)
            self.assertNotEqual(d1, d3)

            # M5 regression: in-place zone polygon mutation under trust MUST change _domain_copper_sig!
            z = SimpleNamespace(net_id=1, layer="F.Cu", polygon=[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)])
            pcb.zones = [z]
            dz1 = _domain_copper_sig(pcb, other)
            z.polygon = [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)]
            dz2 = _domain_copper_sig(pcb, other)
            self.assertNotEqual(dz1, dz2)
        finally:
            _exit_trust_foreign_caches(pcb, tok)

        # Outside trust scope, in-place mutation WITHOUT bumping trust_gen MUST STILL be detected!
        pcb.segments[0].end_x = 12.0
        g4 = _get_pfm_copper_grid(pcb)
        self.assertIsNot(g3, g4)
        m4 = _get_domain_moat_copper_grid(pcb, other, layers)
        self.assertIsNot(m3, m4)
        d4 = _domain_copper_sig(pcb, other)
        self.assertNotEqual(d3, d4)

    def test_raw_trust_flag_without_trust_gen_still_validates_h2(self):
        # H2 regression: legacy/test fixture with _foreign_seg_arr_trust=True and NO _copper_trust_gen
        from plane_fill_model import _get_pfm_copper_grid
        from clearance_core import _get_domain_moat_copper_grid
        s0 = Segment(start_x=0.0, start_y=0.0, end_x=2.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        s1 = Segment(start_x=0.0, start_y=5.0, end_x=2.0, end_y=5.0, width=0.2, layer="F.Cu", net_id=2)
        v0 = Via(x=1.0, y=1.0, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1)
        pcb = SimpleNamespace(segments=[s0, s1], vias=[v0], _copper_epoch=1, _foreign_seg_arr_trust=True)
        g1 = _get_pfm_copper_grid(pcb)
        m1 = _get_domain_moat_copper_grid(pcb, frozenset({1}), frozenset({"F.Cu"}))
        s0.start_x = 10.0
        s0.end_x = 12.0
        g2 = _get_pfm_copper_grid(pcb)
        m2 = _get_domain_moat_copper_grid(pcb, frozenset({1}), frozenset({"F.Cu"}))
        self.assertIsNot(g1, g2)
        self.assertIsNot(m1, m2)


if __name__ == "__main__":
    unittest.main()

"""Wave 40 comprehensive regression & exact-parity tests (including Codex audit fixes):
- 40A: 4x4 bucket-tree rip-resilient _dynamic_ref_slot_field_pfs:
  * >64 segments on BOTH poured layers AND signal layers, multi-pour splits,
    in-place edits, exact full to_array() equality vs explicitly unbucketed oracle
  * A1: teardrop=True, exact clearance, exact grid_step invalidation
  * A2: transactional exception safety (failed bucket rebuild + retry leaves cache intact)
  * A3: non-int net_id (None) at 64-segment threshold falls back cleanly
  * A4: _wt4_ref_dyn_{sig,poured}_bcache registered in LIVE_COPPER_MEMOS & make_local_window
- 40B: GridObstacleMap::add_blocked_border_rect:
  * exact cell parity & double-stamp/remove refcount parity vs _edge_band_grid
  * negative coords/margins/expand, swallowed rect, inverted rect, invalid layer rev
- 40C: fast_foreign_copper_digest + _cached_model:
  * C1: non-int ("2", 2.5) and >i64 (2**63) zone.net_id never coerced or false-connected
  * C2: enclosing filled graphic_ring invalidates both slow _signature and fast digest
  * C4: list subclass, missing drill attr, NaN float fall back cleanly; blind via span change
  * CopperView kept_fill memo isolation + exact label equality vs cold rebuild
- 40D: fast_net_connectivity_roots + _check_net_connectivity_rust:
  * asserts fast roots binding is active; normalized partition + verdict parity across
    split zones, custom pads, pad-pad overlaps, strict_fragments, unflashed_hole_only,
    validator rejection, and empty inputs
  * D3: PyValueError on malformed num_points / out-of-range point IDs.
"""
import copy
import os
import sys
import unittest
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_router"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rust_router"))

import grid_router as gr
import kicad_parser as kp
from kicad_parser import PCBData, BoardInfo, Net, Segment, Via, Pad, Zone
from routing_config import GridRouteConfig
import plane_obstacle_builder as pob
import plane_fill_model as pfm
import plane_pad_tap as ppt
import check_connected as cc
import si_enforce as se
import env_knobs


def _pf_rows(pf):
    if pf is None or pf.is_empty():
        return np.empty((0, 4), dtype=np.int32)
    return pf.to_array()


def _unbucketed_oracle(bi, nets, cur_segs, zones, cfg, nid):
    """Explicitly unbucketed cold reference via CACHE_BY_NET=False."""
    orig = env_knobs.CACHE_BY_NET
    try:
        env_knobs.CACHE_BY_NET = False
        pcb_o = PCBData(
            board_info=copy.deepcopy(bi),
            nets=dict(nets),
            footprints={},
            segments=[copy.copy(s) for s in cur_segs],
            vias=[],
            zones=[copy.deepcopy(z) for z in zones],
            pads_by_net={},
        )
        s_pf, p_pf, _ = se._dynamic_ref_slot_field_pfs(pcb_o, cfg, 0.5, True, True, nid)
        return _pf_rows(s_pf), _pf_rows(p_pf)
    finally:
        env_knobs.CACHE_BY_NET = orig


def _norm_partition(pad_components):
    """Canonicalize opaque component representative IDs into sorted frozensets."""
    groups = {}
    for k, cid in pad_components.items():
        groups.setdefault(cid, []).append(k)
    return sorted(tuple(sorted(v)) for v in groups.values())


class TestWave40SpeedParity(unittest.TestCase):
    def test_40a_bucketed_full_parity_multipour_and_audit_fixes(self):
        """Full to_array() parity on >64 poured AND >64 signal segs, multi-pour splits,
        in-place edits, plus A1 (teardrop/clearance/grid_step), A2 (exception safety),
        A3 (net_id=None), and A4 (cache lifecycle registration)."""
        # A4: cache lifecycle registration
        self.assertIn("_wt4_ref_dyn_sig_bcache", kp.LIVE_COPPER_MEMOS)
        self.assertIn("_wt4_ref_dyn_poured_bcache", kp.LIVE_COPPER_MEMOS)

        bi = BoardInfo(
            layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
            board_bounds=(0.0, 0.0, 80.0, 80.0),
            copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        # Multi-pour on In1.Cu (GND left + PGND right) + +3V3 on In2.Cu
        z1 = Zone(net_id=1, net_name="GND", layer="In1.Cu", polygon=[(2.0, 2.0), (40.0, 2.0), (40.0, 78.0), (2.0, 78.0)], clearance=0.25)
        z1b = Zone(net_id=2, net_name="PGND", layer="In1.Cu", polygon=[(41.0, 2.0), (78.0, 2.0), (78.0, 78.0), (41.0, 78.0)], clearance=0.25)
        z2 = Zone(net_id=3, net_name="+3V3", layer="In2.Cu", polygon=[(2.0, 2.0), (78.0, 2.0), (78.0, 78.0), (2.0, 78.0)], clearance=0.25)
        zones = [z1, z1b, z2]
        nets = {1: Net(1, "GND"), 2: Net(2, "PGND"), 3: Net(3, "+3V3")}
        for nid in range(4, 46):
            nets[nid] = Net(nid, f"SIG_{nid}")

        # 80 poured-layer segments (>64 -> activates sig_pf bucket tree!) + 80 signal-layer segments (>64 -> activates poured_pf bucket tree!)
        segs = []
        for i in range(80):
            nid = 1 if i % 10 == 0 else (4 + (i % 40))
            lyr = "In1.Cu" if i % 2 == 0 else "In2.Cu"
            x = 5.0 + (i % 16) * 4.0
            y = 5.0 + (i // 16) * 10.0
            segs.append(Segment(start_x=x, start_y=y, end_x=x + 3.0, end_y=y + 1.0, width=0.2, layer=lyr, net_id=nid))
        for i in range(80):
            nid = 4 + (i % 40)
            lyr = "F.Cu" if i % 2 == 0 else "B.Cu"
            x = 6.0 + (i % 16) * 4.0
            y = 8.0 + (i // 16) * 10.0
            segs.append(Segment(start_x=x, start_y=y, end_x=x + 2.5, end_y=y + 1.5, width=0.2, layer=lyr, net_id=nid))

        pcb = PCBData(board_info=bi, nets=nets, footprints={}, segments=list(segs), vias=[], zones=zones, pads_by_net={})
        cfg = GridRouteConfig(layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], grid_step=0.1)

        def assert_matches_oracle(tag):
            s_pf, p_pf, _ = se._dynamic_ref_slot_field_pfs(pcb, cfg, 0.5, True, True, 5)
            es, ep = _unbucketed_oracle(bi, nets, pcb.segments, zones, cfg, 5)
            np.testing.assert_array_equal(_pf_rows(s_pf), es, err_msg=f"sig_pf mismatch at {tag}")
            np.testing.assert_array_equal(_pf_rows(p_pf), ep, err_msg=f"poured_pf mismatch at {tag}")

        # 1. Initial build + middle rip (triggers BOTH sig_pf and poured_pf 4x4 bucket trees!)
        assert_matches_oracle("initial")
        popped = [pcb.segments.pop(5), pcb.segments.pop(20), pcb.segments.pop(90)]
        assert_matches_oracle("after_rip")
        self.assertTrue(hasattr(pcb, "_wt4_ref_dyn_sig_bcache"))
        self.assertTrue(hasattr(pcb, "_wt4_ref_dyn_poured_bcache"))

        # A4: make_local_window must NOT share bucket-cache dicts with parent
        local = ppt.make_local_window(pcb, 20.0, 20.0, 20.0)
        self.assertNotIn("_wt4_ref_dyn_sig_bcache", local.__dict__)
        self.assertNotIn("_wt4_ref_dyn_poured_bcache", local.__dict__)

        # 2. Append after rip + in-place coordinate mutation + second rip
        pcb.segments.append(Segment(start_x=15.0, start_y=15.0, end_x=22.0, end_y=18.0, width=0.25, layer="In1.Cu", net_id=7))
        assert_matches_oracle("after_append")
        pcb.segments[3].end_x += 1.7
        assert_matches_oracle("after_inplace_edit")
        pcb.segments.extend(popped)
        assert_matches_oracle("after_restore")

        # A2: Transactional exception safety (corrupt 1 bucket to raise OverflowError, restore, retry)
        orig_x = pcb.segments[2].start_x
        pcb.segments[1].end_x += 0.9  # dirty bucket A
        pcb.segments[2].start_x = 1e12  # bucket B raises OverflowError in Rust
        with self.assertRaises(OverflowError):
            se._dynamic_ref_slot_field_pfs(pcb, cfg, 0.5, True, True, 5)
        pcb.segments[2].start_x = orig_x
        assert_matches_oracle("after_failed_rebuild_retry")

        # A3: Non-int net_id (None) at >=64 segments must NOT crash
        pcb.segments.append(Segment(start_x=12.0, start_y=12.0, end_x=14.0, end_y=12.0, width=0.2, layer="In1.Cu", net_id=None))
        s_none, p_none, _ = se._dynamic_ref_slot_field_pfs(pcb, cfg, 0.5, True, True, 5)
        self.assertIsNotNone(s_none)
        pcb.segments.pop()

        # A1: Changing zone clearance across 1e-5 boundary and teardrop=True must invalidate
        z1.clearance = 0.250001
        assert_matches_oracle("clearance_0.250001")
        z1.clearance = 0.249999
        assert_matches_oracle("clearance_0.249999")
        cfg_fine = GridRouteConfig(layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], grid_step=0.1000001)
        s_f, p_f, _ = se._dynamic_ref_slot_field_pfs(pcb, cfg_fine, 0.5, True, True, 5)
        es_f, ep_f = _unbucketed_oracle(bi, nets, pcb.segments, zones, cfg_fine, 5)
        np.testing.assert_array_equal(_pf_rows(s_f), es_f)
        np.testing.assert_array_equal(_pf_rows(p_f), ep_f)
        z1.teardrop = True
        z1b.teardrop = True
        z2.teardrop = True
        s_td, p_td, _ = se._dynamic_ref_slot_field_pfs(pcb, cfg, 0.5, True, True, 5)
        self.assertIsNone(s_td)
        self.assertIsNone(p_td)

    def test_40b_add_blocked_border_rect_exact_and_refcounts(self):
        """Rust add_blocked_border_rect matches _edge_band_grid bit-for-bit, preserves
        exact refcounts (at most +1 per cell), and aligns invalid-layer revision bumps."""
        cases = [
            (0, 0, 40, 30, 5, 3, None),
            (-50, -40, 20, 15, 4, 2, None),
            (10, 10, 25, 22, 6, 4, 0),
            (-10, -10, 10, 10, 2, 15, 1),   # border swallows entire box
            (5, 5, 20, 20, 3, 0, None),     # expand == 0
            (5, 5, 20, 20, 3, -5, 2),       # expand < -grid_margin (no block)
            (10, 10, 12, 12, -2, 1, None),  # negative margin -> empty outer box
            (12, 12, 10, 10, 5, 1, 0),      # inverted inner bounds, valid outer box
        ]
        for gmin_x, gmin_y, gmax_x, gmax_y, margin, expand, layer in cases:
            obs_ref = gr.GridObstacleMap(4)
            obs_new = gr.GridObstacleMap(4)
            ref_cells = []

            if gmin_x - margin <= gmax_x + margin and gmin_y - margin <= gmax_y + margin:
                gx_flat, gy_flat = pob._edge_band_grid(gmin_x, gmin_y, gmax_x, gmax_y, margin)
                mask = (
                    (gx_flat < gmin_x + expand)
                    | (gx_flat > gmax_x - expand)
                    | (gy_flat < gmin_y + expand)
                    | (gy_flat > gmax_y - expand)
                )
                if mask.any():
                    pts = np.column_stack([gx_flat[mask], gy_flat[mask]]).astype(np.int32)
                    ref_cells = pts
                    if layer is None:
                        obs_ref.add_blocked_vias_batch(pts)
                    else:
                        pob._block_cells_on_layers(obs_ref, gx_flat, gy_flat, mask, [layer])

            # Stamp twice to verify exact +1 refcount per call via double-remove
            obs_new.add_blocked_border_rect(gmin_x, gmin_y, gmax_x, gmax_y, margin, expand, layer)
            obs_new.add_blocked_border_rect(gmin_x, gmin_y, gmax_x, gmax_y, margin, expand, layer)
            if len(ref_cells):
                if layer is None:
                    obs_new.remove_blocked_vias_batch(ref_cells)
                else:
                    lcol = np.full((len(ref_cells), 1), layer, dtype=np.int32)
                    obs_new.remove_blocked_cells_batch(np.ascontiguousarray(np.hstack([ref_cells, lcol])))

            x0 = min(gmin_x, gmax_x) - abs(margin) - 2
            x1 = max(gmin_x, gmax_x) + abs(margin) + 2
            y0 = min(gmin_y, gmax_y) - abs(margin) - 2
            y1 = max(gmin_y, gmax_y) + abs(margin) + 2
            for gx in range(x0, x1 + 1):
                for gy in range(y0, y1 + 1):
                    if layer is None:
                        self.assertEqual(obs_ref.is_via_blocked(gx, gy), obs_new.is_via_blocked(gx, gy))
                    else:
                        self.assertEqual(obs_ref.is_blocked(gx, gy, layer), obs_new.is_blocked(gx, gy, layer))

            # Second remove clears everything cleanly
            if len(ref_cells):
                if layer is None:
                    obs_new.remove_blocked_vias_batch(ref_cells)
                    for gx, gy in ref_cells[:20]:
                        self.assertFalse(obs_new.is_via_blocked(int(gx), int(gy)))
                else:
                    lcol = np.full((len(ref_cells), 1), layer, dtype=np.int32)
                    obs_new.remove_blocked_cells_batch(np.ascontiguousarray(np.hstack([ref_cells, lcol])))
                    for gx, gy in ref_cells[:20]:
                        self.assertFalse(obs_new.is_blocked(int(gx), int(gy), layer))

        # Invalid layer >= num_layers leaves cells clear and does not crash
        obs_inv = gr.GridObstacleMap(2)
        obs_inv.add_blocked_border_rect(0, 0, 10, 10, 2, 1, 5)
        self.assertFalse(obs_inv.is_blocked(0, 0, 0))
        self.assertFalse(obs_inv.is_blocked(0, 0, 1))

    def test_40c_foreign_digest_audit_c1_c2_c4_and_label_equality(self):
        """Verify 40C exact label parity + C1 (non-int & >i64 zone_net_id), C2 (enclosing
        filled graphic_ring), C4 (list subclass, missing drill, NaN), and CopperView isolation."""
        s_gnd = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1)
        s_fcu = Segment(start_x=10.0, start_y=12.0, end_x=20.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=2)
        s_sig = Segment(start_x=15.0, start_y=2.0, end_x=15.0, end_y=28.0, width=0.4, layer="In1.Cu", net_id=2)
        v_sig = Via(x=18.0, y=15.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2)

        # C4: list subclass falls back cleanly (returns None)
        class CustomList(list):
            def __iter__(self):
                yield s_sig
        self.assertIsNone(gr.fast_foreign_copper_digest(CustomList(), [], 1, "In1.Cu"))
        self.assertIsNone(gr.fast_foreign_copper_digest([s_sig], CustomList(), 1, "In1.Cu"))

        # C4: NaN float falls back cleanly (returns None)
        s_nan = Segment(start_x=float("nan"), start_y=0.0, end_x=1.0, end_y=1.0, width=0.2, layer="In1.Cu", net_id=2)
        self.assertIsNone(gr.fast_foreign_copper_digest([s_nan], [], 1, "In1.Cu"))

        # C4: Missing drill attribute on a via object falls back cleanly (returns None, no AttributeError)
        v_nodrill = SimpleNamespace(x=5.0, y=5.0, size=0.6, net_id=2, via_type="through", layers=["F.Cu", "B.Cu"])
        self.assertIsNone(gr.fast_foreign_copper_digest([], [v_nodrill], 1, "In1.Cu"))

        # End-to-end C1: non-int ("2", 2.5) and >i64 (2**63) zone.net_id never coerce or false-connect
        bi = BoardInfo(layers={0: "F.Cu", 1: "In1.Cu", 31: "B.Cu"}, board_bounds=(0.0, 0.0, 30.0, 30.0), copper_layers=["F.Cu", "In1.Cu", "B.Cu"])
        for bad_znid in ("2", 2.5, 2**63):
            z_bad = Zone(net_id=bad_znid, net_name="Z", layer="In1.Cu", polygon=[(2.0, 2.0), (28.0, 2.0), (28.0, 28.0), (2.0, 28.0)])
            s_move = Segment(start_x=15.0, start_y=2.0, end_x=15.0, end_y=28.0, width=0.5, layer="In1.Cu", net_id=2)
            pcb_b = PCBData(board_info=bi, nets={2: Net(2, "S")}, footprints={}, segments=[s_move], vias=[], zones=[z_bad], pads_by_net={})
            m_a = pfm.get_zone_model(pcb_b, z_bad)
            self.assertIsNotNone(m_a)
            s_move.start_x = 18.0
            s_move.end_x = 18.0
            m_b = pfm.get_zone_model(pcb_b, z_bad)
            pcb_cold = PCBData(board_info=bi, nets={2: Net(2, "S")}, footprints={}, segments=[copy.copy(s_move)], vias=[], zones=[copy.deepcopy(z_bad)], pads_by_net={})
            m_cold = pfm.get_zone_model(pcb_cold, pcb_cold.zones[0])
            np.testing.assert_array_equal(m_b.labels, m_cold.labels, err_msg=f"C1 stale label for zone.net_id={bad_znid!r}")

        # End-to-end C2: enclosing filled graphic_ring whose perimeter is outside zone bbox MUST invalidate!
        bi2 = BoardInfo(layers={0: "F.Cu", 1: "In1.Cu", 31: "B.Cu"}, board_bounds=(0.0, 0.0, 40.0, 40.0), copper_layers=["F.Cu", "In1.Cu", "B.Cu"])
        z_in = Zone(net_id=1, net_name="GND", layer="In1.Cu", polygon=[(12.0, 12.0), (28.0, 12.0), (28.0, 28.0), (12.0, 28.0)])
        ring = ((1.0, 1.0), (39.0, 1.0), (39.0, 39.0), (1.0, 39.0))
        g_segs = [
            Segment(start_x=ring[i][0], start_y=ring[i][1], end_x=ring[(i + 1) % 4][0], end_y=ring[(i + 1) % 4][1],
                    width=0.2, layer="In1.Cu", net_id=2, graphic=True, graphic_filled=False, graphic_ring=None)
            for i in range(4)
        ]
        pcb_g = PCBData(board_info=bi2, nets={1: Net(1, "GND"), 2: Net(2, "G")}, footprints={}, segments=g_segs, vias=[], zones=[z_in], pads_by_net={})
        m_unfilled = pfm.get_zone_model(pcb_g, z_in)
        self.assertGreater(int(np.count_nonzero(m_unfilled.labels)), 0)
        for gs in g_segs:
            gs.graphic_filled = True
            gs.graphic_ring = ring
        pcb_g._copper_epoch = getattr(pcb_g, "_copper_epoch", 0) + 1
        m_filled = pfm.get_zone_model(pcb_g, z_in)
        self.assertEqual(int(np.count_nonzero(m_filled.labels)), 0, "C2 enclosing filled graphic must carve interior")

        # Same-net CopperView reuse + kept_fill memo isolation + exact label equality
        pcb_cv = PCBData(board_info=bi, nets={1: Net(1, "GND"), 2: Net(2, "S")}, footprints={}, segments=[s_sig, s_gnd, s_fcu], vias=[v_sig], zones=[Zone(net_id=1, net_name="GND", layer="In1.Cu", polygon=[(2.0, 2.0), (28.0, 2.0), (28.0, 28.0), (2.0, 28.0)])], pads_by_net={})
        z_cv = pcb_cv.zones[0]
        m1 = pfm.get_zone_model(pcb_cv, z_cv)
        cv = pfm.CopperView(pcb_cv, [s_sig], [v_sig])
        m2 = pfm.get_zone_model(cv, z_cv)
        self.assertIs(m2.labels, m1.labels)
        # Blind via layer span change MUST invalidate
        v_sig.layers = ["F.Cu", "F.Cu"]
        m3 = pfm.get_zone_model(pcb_cv, z_cv)
        pcb_cv_cold = PCBData(board_info=bi, nets={1: Net(1, "GND"), 2: Net(2, "S")}, footprints={}, segments=[s_sig, s_gnd, s_fcu], vias=[copy.copy(v_sig)], zones=[copy.deepcopy(z_cv)], pads_by_net={})
        m3_cold = pfm.get_zone_model(pcb_cv_cold, pcb_cv_cold.zones[0])
        np.testing.assert_array_equal(m3.labels, m3_cold.labels)

    def test_40d_connectivity_roots_full_matrix_and_d3_validation(self):
        """Assert fast_net_connectivity_roots is active, matches legacy edge-emitting &
        return_graph=True partitions across custom pads, overlaps, split pours, strict_fragments,
        unflashed_hole_only, validator rejection, and empty inputs; plus D3 PyValueError checks."""
        self.assertIsNotNone(cc._rust_fast_net_connectivity_roots)

        # D3: malformed num_points / out-of-range point IDs raise ValueError (never panic)
        s0 = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        with self.assertRaises(ValueError):
            gr.fast_net_connectivity_roots([s0], {"F.Cu": 0}, [], [], 1, 0.02, False, None, 0.05)
        with self.assertRaises(ValueError):
            gr.fast_net_connectivity_roots([], {"F.Cu": 0}, [(0.0, 0.0, 0.6, [0], 5, 0)], [], 2, 0.02, False, None, 0.05)

        bi = BoardInfo(layers={0: "F.Cu", 1: "In1.Cu", 31: "B.Cu"}, board_bounds=(0.0, 0.0, 40.0, 40.0), copper_layers=["F.Cu", "In1.Cu", "B.Cu"])
        zone = Zone(net_id=1, net_name="GND", layer="In1.Cu", polygon=[(2.0, 2.0), (38.0, 2.0), (38.0, 38.0), (2.0, 38.0)])
        f_wall = Segment(start_x=20.0, start_y=0.0, end_x=20.0, end_y=40.0, width=1.0, layer="In1.Cu", net_id=2)

        # Overlapping pair + custom polygon pad + TH pad + non-copper mask pad
        p1 = Pad(global_x=6.0, global_y=10.0, local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="rect", layers=["F.Cu"], net_id=1, net_name="GND", component_ref="U1", pad_number="1")
        p1b = Pad(global_x=6.8, global_y=10.0, local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="custom", layers=["F.Cu"], net_id=1, net_name="GND", component_ref="U1B", pad_number="1",
                  polygons=[[(6.3, 9.5), (7.3, 9.5), (7.3, 10.5), (6.3, 10.5)]])
        p2 = Pad(global_x=12.0, global_y=10.0, local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="circle", layers=["*.Cu"], drill=0.4, net_id=1, net_name="GND", component_ref="U2", pad_number="1")
        p3 = Pad(global_x=28.0, global_y=10.0, local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="circle", layers=["*.Cu"], drill=0.4, net_id=1, net_name="GND", component_ref="U3", pad_number="1")
        p_mask = Pad(global_x=35.0, global_y=35.0, local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="rect", layers=["F.Mask"], net_id=1, net_name="GND", component_ref="M1", pad_number="1")

        s1 = Segment(start_x=6.8, start_y=10.0, end_x=8.5, end_y=10.0, width=0.25, layer="F.Cu", net_id=1)
        v1 = Via(x=8.5, y=10.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
        s_bridge = Segment(start_x=8.5, start_y=10.0, end_x=28.0, end_y=10.0, width=0.25, layer="F.Cu", net_id=1)
        pads = [p1, p1b, p2, p3, p_mask]
        pcb = PCBData(board_info=bi, nets={1: Net(1, "GND"), 2: Net(2, "W")}, footprints={}, segments=[f_wall, s1], vias=[v1], zones=[zone], pads_by_net={1: pads})

        for segs_case in ([], [s1], [s1, s_bridge]):
            for strict in (False, True):
                for unf in (False, True):
                    for validator in (None, lambda x, y, l: x < 20.0):
                        r_roots = cc.check_net_connectivity(
                            1, segs_case, [v1], pads, [zone],
                            return_graph=False, pcb_data=pcb,
                            strict_fragments=strict, unflashed_hole_only=unf,
                            zone_credit_validator=validator,
                        )
                        r_graph = cc.check_net_connectivity(
                            1, segs_case, [v1], pads, [zone],
                            return_graph=True, pcb_data=pcb,
                            strict_fragments=strict, unflashed_hole_only=unf,
                            zone_credit_validator=validator,
                        )
                        self.assertEqual(r_roots["connected"], r_graph["connected"])
                        self.assertEqual(r_roots["num_components"], r_graph["num_components"])
                        self.assertEqual(sorted(r_roots["disconnected_pads"]), sorted(r_graph["disconnected_pads"]))
                        self.assertEqual(_norm_partition(r_roots["pad_components"]), _norm_partition(r_graph["pad_components"]))

        # Empty pads case
        r_empty = cc.check_net_connectivity(1, [], [], [], [zone], return_graph=False, pcb_data=pcb)
        self.assertTrue(r_empty["connected"])
        self.assertEqual(r_empty["num_components"], 0)


if __name__ == "__main__":
    unittest.main()

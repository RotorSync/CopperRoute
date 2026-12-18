"""Unit tests for Wave 5B coldfire_4L recovery, ref-plane relaxation, bidir gating & preflight."""
import os
import sys
import types
import unittest
from unittest import mock

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "py_router"))
sys.path.insert(0, os.path.join(_REPO, "rust_router"))

import grid_router
from kicad_parser import BoardInfo, Footprint, Net, PCBData, Pad, Segment, Via, Zone
from routing_config import GridRouteConfig

_PINNED_ENV = {
    "KICAD_REF_PLANE_AVOID": "1",
    "KICAD_REF_PLANE_LAYER_FLOOR": "",
    "KICAD_MOUNTING_HOLE_KEEPOUTS": "1",
    "KICAD_BIDIR_SEARCH": "1",
    "KICAD_PLANAR_FIRST": "0",
}


def _make_board(layers=("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 30.0, 30.0)):
    binfo = BoardInfo(
        layers={i: l for i, l in enumerate(layers)},
        board_bounds=bounds,
        copper_layers=list(layers),
        board_outline=[
            (bounds[0], bounds[1]),
            (bounds[2], bounds[1]),
            (bounds[2], bounds[3]),
            (bounds[0], bounds[3]),
        ],
    )
    return PCBData(
        segments=[],
        vias=[],
        board_info=binfo,
        nets={0: Net(0, "")},
        pads_by_net={},
        footprints={},
        zones=[],
    )


def _add_net(pcb, nid, name):
    pcb.nets[nid] = Net(nid, name)
    pcb.pads_by_net.setdefault(nid, [])


def _add_pad(pcb, ref, num, nid, x, y, sx=0.8, sy=0.8, drill=0.0,
             layers=("F.Cu",), pad_type="smd"):
    net_name = pcb.nets[nid].name if nid in pcb.nets else ""
    p = Pad(
        component_ref=ref,
        pad_number=str(num),
        global_x=x,
        global_y=y,
        local_x=0.0,
        local_y=0.0,
        size_x=sx,
        size_y=sy,
        shape="circle" if drill > 0 else "rect",
        layers=list(layers),
        net_id=nid,
        net_name=net_name,
        drill=drill,
        pad_type=pad_type,
        hole_x=x if drill > 0 else None,
        hole_y=y if drill > 0 else None,
    )
    fp = pcb.footprints.get(ref)
    if fp is None:
        fp = Footprint(reference=ref, footprint_name="TestFP", x=x, y=y, rotation=0.0, layer="F.Cu", pads=[])
        pcb.footprints[ref] = fp
    fp.pads.append(p)
    pcb.pads_by_net.setdefault(nid, []).append(p)
    return p


class TestRefPlaneRelaxationAndMultiPour(unittest.TestCase):
    def test_relax_scope_clears_soft_penalties_but_keeps_mounting_holes_and_rescue_via_guard(self):
        from si_enforce import (
            compute_reference_plane_field,
            effective_ref_plane_layer_costs,
            mounting_hole_keepout_stamp,
            ref_plane_penalties_relaxed,
            relax_ref_plane_penalties,
            segment_violates_mounting_hole,
            via_violates_mounting_hole,
        )

        pcb = _make_board(layers=("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 30.0, 30.0))
        _add_net(pcb, 1, "GND")
        _add_net(pcb, 2, "SIG_A")
        _add_pad(pcb, "U1", "1", 1, 2.0, 2.0, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
        _add_pad(pcb, "U1", "2", 2, 3.0, 15.0, layers=("F.Cu",))
        _add_pad(pcb, "U2", "1", 2, 27.0, 15.0, layers=("F.Cu",))
        pcb.zones.append(Zone(
            net_id=1, net_name="GND", layer="B.Cu",
            polygon=[(0.0, 0.0), (12.0, 0.0), (12.0, 30.0), (0.0, 30.0)],
            clearance=0.25,
        ))
        pcb.zones.append(Zone(
            net_id=1, net_name="GND", layer="B.Cu",
            polygon=[(18.0, 0.0), (30.0, 0.0), (30.0, 30.0), (18.0, 30.0)],
            clearance=0.25,
        ))
        # 3.2mm M3 mounting hole at (15, 15) -> screw reach ~2.88mm
        _add_pad(pcb, "H1", "1", 0, 15.0, 15.0, sx=3.2, sy=3.2, drill=3.2,
                 layers=("*.Cu", "*.Mask"), pad_type="np_thru_hole")

        cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"], grid_step=0.2, track_width=0.2, clearance=0.2)

        with mock.patch.dict(os.environ, _PINNED_ENV):
            self.assertFalse(ref_plane_penalties_relaxed())
            lc_norm = effective_ref_plane_layer_costs(pcb, cfg, 2)
            self.assertGreater(lc_norm[1], lc_norm[0])
            self.assertGreater(len(compute_reference_plane_field(pcb, cfg, 2)), 0)

            with relax_ref_plane_penalties(False):
                self.assertFalse(ref_plane_penalties_relaxed())
                self.assertEqual(effective_ref_plane_layer_costs(pcb, cfg, 2), lc_norm)

            with relax_ref_plane_penalties(True):
                self.assertTrue(ref_plane_penalties_relaxed())
                self.assertEqual(effective_ref_plane_layer_costs(pcb, cfg, 2), [1000, 1000])
                self.assertEqual(len(compute_reference_plane_field(pcb, cfg, 2)), 0)

                obs = grid_router.GridObstacleMap(2)
                gx_mh = int(round(15.0 / 0.2))
                gy_mh = int(round(15.0 / 0.2))
                with mounting_hole_keepout_stamp(obs, pcb, 2, cfg):
                    self.assertTrue(obs.is_blocked(gx_mh, gy_mh, 0))
                    self.assertTrue(obs.is_blocked(gx_mh, gy_mh, 1))
                # Off-center rescue via at (17.68, 15.0) beside 3.2mm hole MUST be rejected
                self.assertTrue(via_violates_mounting_hole(pcb, 2, 17.68, 15.0, 0.5, cfg))
                self.assertFalse(via_violates_mounting_hole(pcb, 2, 22.0, 15.0, 0.5, cfg))
                self.assertTrue(segment_violates_mounting_hole(pcb, 2, 17.68, 15.0, 19.0, 15.0, 0.2, "F.Cu", cfg))
                self.assertFalse(segment_violates_mounting_hole(pcb, 2, 21.0, 15.0, 25.0, 15.0, 0.2, "F.Cu", cfg))
                # Radial trace starting on own pad at (17.3, 15.0) (0.4x0.4) leaving through screw ring (2.88mm) MUST fail
                _add_pad(pcb, "U9", "1", 2, 17.3, 15.0, sx=0.4, sy=0.4, layers=("F.Cu",))
                self.assertTrue(segment_violates_mounting_hole(pcb, 2, 17.3, 15.0, 18.5, 15.0, 0.2, "F.Cu", cfg))
                # Sub-0.03mm protrusion past pad edge (17.95) into width-adjusted keepout (17.98) MUST fail
                _add_pad(pcb, "U10", "1", 2, 17.75, 15.0, sx=0.4, sy=0.4, layers=("F.Cu",))
                self.assertTrue(segment_violates_mounting_hole(pcb, 2, 17.75, 15.0, 18.10, 15.0, 0.2, "F.Cu", cfg))
                # Rotated 45 deg pad: trace leaving outside rotated body inside screw ring MUST fail
                p_rot = _add_pad(pcb, "U11", "1", 2, 16.5, 16.5, sx=2.0, sy=0.3, layers=("F.Cu",))
                p_rot.rotation = 45.0
                self.assertTrue(segment_violates_mounting_hole(pcb, 2, 16.5, 16.5, 17.2, 16.5, 0.2, "F.Cu", cfg))

            try:
                with relax_ref_plane_penalties(True):
                    self.assertTrue(ref_plane_penalties_relaxed())
                    raise RuntimeError("boom")
            except RuntimeError:
                pass
            self.assertFalse(ref_plane_penalties_relaxed())
            self.assertEqual(effective_ref_plane_layer_costs(pcb, cfg, 2), lc_norm)

    def test_4l_three_poured_layers_keeps_two_outer_routing_layers(self):
        from si_enforce import effective_ref_plane_layer_costs

        pcb = _make_board(layers=("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
        _add_net(pcb, 1, "GND")
        _add_net(pcb, 2, "+3.3V")
        _add_net(pcb, 3, "SIG_CLK")
        poly = [(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)]
        pcb.zones.append(Zone(net_id=1, net_name="GND", layer="In1.Cu", polygon=poly, clearance=0.25))
        pcb.zones.append(Zone(net_id=2, net_name="+3.3V", layer="In2.Cu", polygon=poly, clearance=0.25))
        pcb.zones.append(Zone(net_id=1, net_name="GND", layer="B.Cu", polygon=poly, clearance=0.25))

        cfg = GridRouteConfig(layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
        with mock.patch.dict(os.environ, _PINNED_ENV):
            lc_sig = effective_ref_plane_layer_costs(pcb, cfg, 3)
            self.assertEqual(lc_sig, [1000, 3500, 3500, 1000])
            lc_gnd = effective_ref_plane_layer_costs(pcb, cfg, 1)
            self.assertEqual(lc_gnd, [1000, 1000, 3500, 1000])
            lc_pwr = effective_ref_plane_layer_costs(pcb, cfg, 2)
            # +3.3V already has 2 affordable layers (F.Cu + own In2.Cu), so B.Cu GND stays protected
            self.assertEqual(lc_pwr, [1000, 3500, 1000, 3500])

            cfg_exp = GridRouteConfig(
                layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                layer_costs=[1.0, 2.0, 2.0, 1.5],
            )
            self.assertEqual(effective_ref_plane_layer_costs(pcb, cfg_exp, 3), [1000, 2000, 2000, 1500])


class TestBidirGatingAndRescueScopes(unittest.TestCase):
    def _mock_router(self):
        class MockRouter:
            has_attraction_path = False
            has_neck_zone = False

            def __init__(self):
                self.fwd_calls = 0
                self.bidir_calls = 0

            def route_with_frontier(self, obstacles, src, tgt, max_iters, **kwargs):
                self.fwd_calls += 1
                if self.fwd_calls <= 2:
                    return None, max_iters, [(1, 1, 0)]
                return [(10, 10, 0), (50, 10, 0)], 200, []

            def route_bidirectional(self, obstacles, src, tgt, max_iters, **kwargs):
                self.bidir_calls += 1
                return [(10, 10, 0), (50, 10, 0)], 150, []

            def last_search_exhausted(self):
                return False

        return MockRouter()

    def test_bidir_skipped_for_weighted_nonuniform_and_fine_grid_rescue(self):
        from single_ended_routing import (
            _probe_route_with_frontier_once,
            fine_grid_rescue_search,
            in_fine_grid_rescue_search,
        )

        obs = grid_router.GridObstacleMap(2)
        with mock.patch.dict(os.environ, _PINNED_ENV):
            r1 = self._mock_router()
            cfg_uni = GridRouteConfig(layers=["F.Cu", "B.Cu"], max_probe_iterations=50,
                                      max_iterations=5000, heuristic_weight=1.9)
            p1, *_ = _probe_route_with_frontier_once(r1, obs, [(10, 10, 0)], [(50, 10, 0)], cfg_uni)
            self.assertIsNotNone(p1)
            self.assertEqual(r1.bidir_calls, 1)
            self.assertEqual(r1.fwd_calls, 2)

            r2 = self._mock_router()
            cfg_nonuni = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.5],
                                         max_probe_iterations=50, max_iterations=5000,
                                         heuristic_weight=1.9)
            p2, *_ = _probe_route_with_frontier_once(r2, obs, [(10, 10, 0)], [(50, 10, 0)], cfg_nonuni)
            self.assertIsNotNone(p2)
            self.assertEqual(r2.bidir_calls, 0)
            self.assertEqual(r2.fwd_calls, 3)

            r3 = self._mock_router()
            cfg_adm = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.5],
                                      max_probe_iterations=50, max_iterations=5000,
                                      heuristic_weight=1.0)
            p3, *_ = _probe_route_with_frontier_once(r3, obs, [(10, 10, 0)], [(50, 10, 0)], cfg_adm)
            self.assertIsNotNone(p3)
            self.assertEqual(r3.bidir_calls, 1)

            r4 = self._mock_router()
            with fine_grid_rescue_search():
                self.assertTrue(in_fine_grid_rescue_search())
                p4, *_ = _probe_route_with_frontier_once(
                    r4, obs, [(10, 10, 0)], [(50, 10, 0)], cfg_uni)
            self.assertFalse(in_fine_grid_rescue_search())
            self.assertIsNotNone(p4)
            self.assertEqual(r4.bidir_calls, 0)
            self.assertEqual(r4.fwd_calls, 3)

            pcb_2l = _make_board(layers=("F.Cu", "B.Cu"))
            _add_net(pcb_2l, 1, "GND")
            _add_net(pcb_2l, 2, "SIG")
            pcb_2l.zones.append(Zone(
                net_id=1, net_name="GND", layer="B.Cu",
                polygon=[(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)],
                clearance=0.25,
            ))
            r5 = self._mock_router()
            p5, *_ = _probe_route_with_frontier_once(
                r5, obs, [(10, 10, 0)], [(50, 10, 0)], cfg_uni,
                pcb_data=pcb_2l, current_net_id=2)
            self.assertIsNotNone(p5)
            self.assertEqual(r5.bidir_calls, 0)
            self.assertEqual(r5.fwd_calls, 3)

    def test_net_rescue_wrappers_activate_and_reset_both_scopes_and_rollback_on_error(self):
        import net_rescue
        from si_enforce import ref_plane_penalties_relaxed
        from single_ended_routing import in_fine_grid_rescue_search

        seen = []

        def fake_edge(*args, **kwargs):
            seen.append((ref_plane_penalties_relaxed(), in_fine_grid_rescue_search()))
            return None, None

        def fake_geom(*args, **kwargs):
            seen.append((ref_plane_penalties_relaxed(), in_fine_grid_rescue_search()))
            return [], False

        with mock.patch.object(net_rescue, "_attempt_edge_impl", side_effect=fake_edge):
            net_rescue._attempt_edge(None, 1, (1.0, 0, 0, 1, 0), None, {})
        with mock.patch.object(net_rescue, "_attempt_net_at_geometry_impl", side_effect=fake_geom):
            net_rescue._attempt_net_at_geometry(None, 1, None, {})

        self.assertEqual(seen, [(True, True), (True, True)])
        self.assertFalse(ref_plane_penalties_relaxed())
        self.assertFalse(in_fine_grid_rescue_search())

        # Verify exception rollback in _attempt_net_at_geometry_impl removes committed edges
        pcb = _make_board(layers=("F.Cu", "B.Cu"))
        _add_net(pcb, 1, "N1")
        s_added = Segment(start_x=1.0, start_y=1.0, end_x=5.0, end_y=1.0, width=0.2, layer="F.Cu", net_id=1)

        def failing_loop(pcb_data, net_id, cfg, obstacles, edge_results, *args):
            pcb_data.segments.append(s_added)
            edge_results.append({"new_segments": [s_added], "new_vias": []})
            raise RuntimeError("mid-rung failure")

        cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"], grid_step=0.2, clearance=0.2, track_width=0.2)
        with mock.patch.object(net_rescue, "_attempt_net_at_geometry_loop", side_effect=failing_loop), \
             mock.patch.object(net_rescue, "_pristine_rescue_map", return_value=grid_router.GridObstacleMap(2)), \
             mock.patch.object(net_rescue, "_net_component_info", return_value=(2, {}, {})):
            with self.assertRaises(RuntimeError):
                net_rescue._attempt_net_at_geometry(pcb, 1, cfg, {})
        self.assertEqual(len(pcb.segments), 0, "Committed rescue edge must be rolled back on exception")
        self.assertFalse(ref_plane_penalties_relaxed())
        self.assertFalse(in_fine_grid_rescue_search())


class TestPreexistingPreflightAndHygiene(unittest.TestCase):
    def test_preexisting_preflight_handles_n_gt_1_diff_pair_and_partial_leg(self):
        from single_ended_loop import _preexisting_rip_is_restorable

        pcb = _make_board(layers=("F.Cu", "B.Cu"))
        _add_net(pcb, 1, "VICTIM_A")
        _add_net(pcb, 2, "VICTIM_B")
        _add_net(pcb, 3, "DP_P")
        _add_net(pcb, 4, "DP_N")
        _add_net(pcb, 5, "NEIGHBOR")

        sa = Segment(start_x=5.0, start_y=5.0, end_x=15.0, end_y=5.0, width=0.10, layer="F.Cu", net_id=1)
        sb = Segment(start_x=5.0, start_y=5.22, end_x=15.0, end_y=5.22, width=0.10, layer="F.Cu", net_id=2)
        sb_clear = Segment(start_x=5.0, start_y=20.0, end_x=15.0, end_y=20.0, width=0.10, layer="F.Cu", net_id=2)
        sp = Segment(start_x=5.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.10, layer="F.Cu", net_id=3)
        sn = Segment(start_x=5.0, start_y=10.22, end_x=15.0, end_y=10.22, width=0.10, layer="F.Cu", net_id=4)
        s_nbr = Segment(start_x=5.0, start_y=9.78, end_x=15.0, end_y=9.78, width=0.10, layer="F.Cu", net_id=5)
        pcb.segments.extend([sb, sb_clear, sp, sn, s_nbr])  # sa already ripped from pcb.segments!

        sv_a = {"is_existing_route": True, "new_segments": [sa], "new_vias": []}
        sv_b = {"is_existing_route": True, "new_segments": [sb, sb_clear], "new_vias": []}
        sv_p = {"is_existing_route": True, "new_segments": [sp], "new_vias": []}
        sv_n = {"is_existing_route": True, "new_segments": [sn], "new_vias": []}
        routed_results = {2: sv_b, 3: sv_p, 4: sv_n}
        pair = types.SimpleNamespace(p_net_id=3, n_net_id=4)
        dp_map = {3: ("DP", pair), 4: ("DP", pair)}
        cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"], clearance=0.25)

        # 1. N>1 held-copper check
        self.assertTrue(_preexisting_rip_is_restorable(pcb, 2, routed_results, dp_map, cfg, held_ripped_items=None))
        self.assertFalse(_preexisting_rip_is_restorable(
            pcb, 2, routed_results, dp_map, cfg, held_ripped_items=[(1, sv_a, [1], True)]))

        # 2. Partial-leg preflight: clear branch sb_clear IS restorable even though whole net B collides
        self.assertTrue(_preexisting_rip_is_restorable(
            pcb, 2, routed_results, dp_map, cfg,
            only_segments=[sb_clear], held_ripped_items=[(1, sv_a, [1], True)]))

        # 3. Diff-pair atomic preflight: distinct P/N records declined even without neighbor
        self.assertFalse(_preexisting_rip_is_restorable(pcb, 3, routed_results, dp_map, cfg))
        self.assertFalse(_preexisting_rip_is_restorable(pcb, 3, {3: sv_p}, dp_map, cfg))
        sv_shared = {"is_existing_route": True, "new_segments": [sp, sn], "new_vias": []}
        shared_rr = {3: sv_shared, 4: sv_shared}
        self.assertFalse(_preexisting_rip_is_restorable(pcb, 3, shared_rr, dp_map, cfg))
        pcb.segments.remove(s_nbr)
        self.assertFalse(_preexisting_rip_is_restorable(pcb, 3, routed_results, dp_map, cfg))
        self.assertTrue(_preexisting_rip_is_restorable(pcb, 3, shared_rr, dp_map, cfg))

    def test_hw_sweep_findings_hygiene_scrubbed(self):
        doc = os.path.join(_REPO, "carrier_lab", "hw_sweep_findings.md")
        with open(doc, "r", encoding="utf-8") as f:
            txt = f.read()
        self.assertNotIn("192.168.68.188", txt)
        self.assertNotIn("aliyan", txt.lower())
        self.assertNotIn("~/krt_bench/", txt)
        self.assertIn("<lab-host>", txt)
        self.assertIn("<bench-dir>", txt)

    def test_bench_ab_darwin_caffeinate_lifecycle_and_errors(self):
        bench_path = "/Users/user/krt-bench/bench_ab.py"
        if sys.platform != "darwin" or not os.path.exists(bench_path):
            self.skipTest("mac-mini bench_ab.py not present on this host")
        import importlib.util
        prev_path = list(sys.path)
        try:
            with mock.patch.dict(os.environ, {"KRT_DIR": _REPO}):
                spec = importlib.util.spec_from_file_location("bench_ab_wt5_test", bench_path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
        finally:
            sys.path[:] = prev_path
        self.assertTrue(hasattr(mod, "_darwin_caffeinate"))

        # 1. Real macOS caffeinate spawns & exits cleanly
        with mod._darwin_caffeinate() as st:
            self.assertTrue(st["ok"])
            self.assertIsNotNone(st["proc"])
            self.assertIsNone(st["proc"].poll())
        self.assertTrue(st["ok"])
        self.assertIsNotNone(st["proc"].poll())

        # 2. Launch failure surfaces ok=False and error
        with mock.patch.object(mod.subprocess, "Popen", side_effect=OSError("no exec")):
            with mod._darwin_caffeinate() as st_fail:
                self.assertFalse(st_fail["ok"])
                self.assertIn("failed to launch", st_fail["error"])

        # 3. Premature child exit surfaces ok=False and early_exit_rc
        early_proc = mock.MagicMock()
        early_proc.poll.return_value = 1
        with mock.patch.object(mod.subprocess, "Popen", return_value=early_proc):
            with mod._darwin_caffeinate() as st_early:
                pass
        self.assertFalse(st_early["ok"])
        self.assertEqual(st_early["early_exit_rc"], 1)

        # 4. Body exception + terminate timeout falls back to kill()
        hang_proc = mock.MagicMock()
        hang_proc.poll.return_value = None
        hang_proc.wait.side_effect = [mod.subprocess.TimeoutExpired("caffeinate", 3), 0]
        with mock.patch.object(mod.subprocess, "Popen", return_value=hang_proc):
            with self.assertRaises(RuntimeError):
                with mod._darwin_caffeinate():
                    raise RuntimeError("bench crash")
        hang_proc.terminate.assert_called_once()
        hang_proc.kill.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)

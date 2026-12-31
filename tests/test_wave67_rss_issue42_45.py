"""Regression tests for GitHub #42 and #45 peak RSS reductions (Wave 67).

Covers:
1. Rust clear_thread_local_caches() + mi_collect(true) idempotency & post-clear integrity.
2. memory_debug.trim_process_memory() (including Linux malloc_trim fallback) and
   release_ephemeral_caches() clearing module/board derived caches while preserving
   functional PCBData attributes (incl. M6: _POLY_TRACK_MORE, _INTERIOR_RUNS,
   _CIRCLE_OFFSETS_CACHE, _SQUARE_OFFSETS_CACHE).
3. Adaptive large-board caps on _IncrementalRescueTemplate (_inc_rescue_tpl_cap),
   _BASE_MAP_TEMPLATE_CACHE, net_rescue._rescue_map_cache (L1 + L2 epoch-mismatch
   pre-build free), SharedViaMaps (L1 mixed-resolution hit trim & eff_max<=0),
   and plane_pad_tap._tap_map_cache.
4. Byte-bounded _PAD_SPANS_CACHE and plane_fill_model._MODELS_BY_ZONE_ID:
   - H2: split-zone connectivity (check_net_connectivity(..., pcb_data=None))
     stays bit-exact even after forced byte eviction or clear_fill_model_caches().
   - M4: dead weakrefs pruned before live eviction; kept_fill() re-enforces cap.
   - M5: concurrent thread register/lookup/clear safety.
5. M3: route._release_cli_reconcile_caches drops state.routed_net_paths in-place
   and frees FragilityField (_ff / _ff.states) BEFORE trim_process_memory().
6. repair_planes.py:
   - H1: --overwrite + --power-nets + --strict-sizes uses pre-repair snapshot
     and preserves shortfall exit code 3.
   - M1: starved-thermal clearance provenance preserved by net name across net-ID
     renumbering after _in_pcb_pre is dropped.
   - M7: nested batch_route exception & forced-via sweep cleanup in finally.
   - M8: via-snapshot failure under --overwrite does NOT fall back to parsing
     the overwritten output file as the input baseline.
"""
import ctypes
import gc
import os
import sys
import tempfile
import threading
import types
import unittest
import weakref
from collections import OrderedDict
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "py_router"))
sys.path.insert(0, str(REPO / "rust_router"))

import rust_alloc  # noqa: F401
import grid_router
import memory_debug
import obstacle_map
import plane_fill_model
import plane_obstacle_builder
import plane_pad_tap
import routing_utils
import kicad_parser
import net_rescue
from routing_config import GridRouteConfig
from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Zone


def _make_split_zone_board():
    """Minimal board with a GND pour split by a foreign signal trace barrier."""
    zone = Zone(
        net_id=1,
        net_name="GND",
        layer="In1.Cu",
        polygon=[(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0)],
        clearance=0.25,
        min_thickness=0.2,
    )
    p1 = Pad(
        component_ref="J1",
        pad_number="1",
        global_x=3.0,
        global_y=5.0,
        local_x=0.0,
        local_y=0.0,
        size_x=1.5,
        size_y=1.5,
        shape="circle",
        layers=["*.Cu"],
        net_id=1,
        net_name="GND",
        drill=0.8,
        pad_type="thru_hole",
    )
    p2 = Pad(
        component_ref="J2",
        pad_number="1",
        global_x=17.0,
        global_y=5.0,
        local_x=0.0,
        local_y=0.0,
        size_x=1.5,
        size_y=1.5,
        shape="circle",
        layers=["*.Cu"],
        net_id=1,
        net_name="GND",
        drill=0.8,
        pad_type="thru_hole",
    )
    # Foreign copper completely bisects the 20x10mm zone at x=10 on In1.Cu
    barrier = Segment(
        start_x=10.0,
        start_y=-1.0,
        end_x=10.0,
        end_y=11.0,
        width=1.0,
        layer="In1.Cu",
        net_id=2,
    )
    pcb = PCBData(
        board_info=BoardInfo(
            layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
            copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            board_bounds=(0.0, 0.0, 20.0, 10.0),
        ),
        footprints={},
        nets={1: Net(1, "GND"), 2: Net(2, "SIG")},
        segments=[barrier],
        vias=[],
        zones=[zone],
        pads_by_net={1: [p1, p2], 2: []},
    )
    return pcb, zone, p1, p2


class _WeakableObj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class TestWave67RssFixes(unittest.TestCase):
    def test_rust_clear_thread_local_caches_idempotent_and_safe(self):
        self.assertTrue(hasattr(grid_router, "clear_thread_local_caches"))
        obs = grid_router.GridObstacleMap(2)
        obs.add_blocked_cell(10, 10, 0)
        router = grid_router.GridRouter(100, 1000, 100)
        res = router.route_multi(obs, [(0, 0, 0)], [(5, 0, 0)], 10000)
        self.assertIsNotNone(res[0])
        grid_router.clear_thread_local_caches()
        grid_router.clear_thread_local_caches()
        res2 = router.route_multi(obs, [(0, 0, 0)], [(5, 0, 0)], 10000)
        self.assertEqual(res, res2)

    def test_adaptive_inc_rescue_tpl_cap(self):
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(100_000), obstacle_map._INC_RESCUE_TPL_CAP)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(850_000), obstacle_map._INC_RESCUE_TPL_CAP)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(1_200_000), obstacle_map._INC_RESCUE_TPL_CAP)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(1_200_001), 6)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(2_000_000), 6)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(2_000_001), 2)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(4_375_000), 2)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(float("nan")), 2)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(float("inf")), 2)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap("bad"), 2)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(2_500_000, board_area_mm2=1_540.0), obstacle_map._INC_RESCUE_TPL_CAP)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(1_700_000, board_area_mm2=17_072.0), 4)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(4_375_000, board_area_mm2=43_750.0), 2)
        self.assertEqual(obstacle_map._inc_rescue_tpl_cap(1_000_000, board_area_mm2=float("nan")), 2)

    def test_pad_spans_cache_byte_cap_and_clear(self):
        orig_cap = obstacle_map._PAD_SPANS_CACHE_BYTE_CAP
        try:
            obstacle_map.clear_obstacle_map_caches(clear_templates=False, clear_pad_caches=True)
            self.assertEqual(len(obstacle_map._PAD_SPANS_CACHE), 0)
            self.assertEqual(obstacle_map._PAD_SPANS_CACHE_BYTES, 0)
            sp = obstacle_map._pad_blocked_spans_rel_cached(
                0.3, 0.3, 0.15, 0.1, 0.0, 0.05, 0.0, 0.0, 0.0
            )
            self.assertGreater(sp.nbytes, 0)
            self.assertEqual(len(obstacle_map._PAD_SPANS_CACHE), 1)
            self.assertEqual(obstacle_map._PAD_SPANS_CACHE_BYTES, sp.nbytes)
            obstacle_map._PAD_SPANS_CACHE_BYTE_CAP = max(1, sp.nbytes - 1)
            sp2 = obstacle_map._pad_blocked_spans_rel_cached(
                0.5, 0.5, 0.15, 0.1, 0.0, 0.05, 0.0, 0.0, 0.0
            )
            self.assertGreater(sp2.nbytes, obstacle_map._PAD_SPANS_CACHE_BYTE_CAP)
            self.assertEqual(len(obstacle_map._PAD_SPANS_CACHE), 1)
            self.assertEqual(obstacle_map._PAD_SPANS_CACHE_BYTES, sp.nbytes)
            obstacle_map.clear_obstacle_map_caches(clear_templates=False, clear_pad_caches=True)
            self.assertEqual(len(obstacle_map._PAD_SPANS_CACHE), 0)
            self.assertEqual(obstacle_map._PAD_SPANS_CACHE_BYTES, 0)
        finally:
            obstacle_map._PAD_SPANS_CACHE_BYTE_CAP = orig_cap

    def test_m6_raster_and_offset_caches_cleared_with_counters_reset(self):
        obstacle_map._POLY_TRACK_MORE[("k",)] = (np.zeros((2, 3), dtype=np.int32),)
        obstacle_map._POLY_TRACK_MORE_BYTES = 24
        obstacle_map._INTERIOR_RUNS[("r",)] = np.zeros((3, 3), dtype=np.int32)
        obstacle_map._INTERIOR_RUNS_ROWS = 3
        routing_utils._CIRCLE_OFFSETS_CACHE[(1, 2)] = [(0, 0)]
        routing_utils._SQUARE_OFFSETS_CACHE[(1, 2)] = [(0, 0)]
        try:
            memory_debug.release_ephemeral_caches(
                clear_templates=True,
                clear_raster_caches=True,
                clear_fill_models=False,
                clear_rust_tls=False,
                trim=False,
            )
            self.assertEqual(len(obstacle_map._POLY_TRACK_MORE), 0)
            self.assertEqual(obstacle_map._POLY_TRACK_MORE_BYTES, 0)
            self.assertEqual(len(obstacle_map._INTERIOR_RUNS), 0)
            self.assertEqual(obstacle_map._INTERIOR_RUNS_ROWS, 0)
            self.assertEqual(len(routing_utils._CIRCLE_OFFSETS_CACHE), 0)
            self.assertEqual(len(routing_utils._SQUARE_OFFSETS_CACHE), 0)
        finally:
            obstacle_map.clear_obstacle_map_caches(clear_templates=True, clear_pad_caches=True)
            routing_utils.clear_raster_caches()

    def test_h2_split_zone_connectivity_preserved_after_eviction_and_clear(self):
        """Codex H2: check_net_connectivity(..., pcb_data=None) must NOT degrade
        to permissive polygon-outline credit after registry eviction or clear."""
        from check_connected import check_net_connectivity

        pcb, zone, p1, p2 = _make_split_zone_board()
        orig_max = plane_fill_model._MODEL_REGISTRY_MAX_BYTES
        try:
            fm = plane_fill_model.get_zone_model(pcb, zone)
            self.assertIsNotNone(fm)
            self.assertTrue(fm.ok)
            r_before = check_net_connectivity(1, [], [], [p1, p2], [zone], pcb_data=None)
            self.assertFalse(r_before["connected"])

            # Force byte-cap eviction of `zone` from _MODELS_BY_ZONE_ID by registering a
            # newer zone under a tiny byte budget while keeping _ZONE_OWNER_BY_ID intact.
            class _OtherZone:
                net_id = 99
                layer = "In2.Cu"

            class _OtherModel:
                ok = True
                labels = np.zeros(2048, dtype=np.int32)

            other_z = _OtherZone()
            plane_fill_model._MODEL_REGISTRY_MAX_BYTES = 1
            plane_fill_model._register_model(pcb, other_z, _OtherModel())
            self.assertNotIn(id(zone), plane_fill_model._MODELS_BY_ZONE_ID)
            self.assertIn(id(zone), plane_fill_model._ZONE_OWNER_BY_ID)
            r_after_evict = check_net_connectivity(1, [], [], [p1, p2], [zone], pcb_data=None)
            self.assertEqual(r_after_evict["connected"], r_before["connected"])
            self.assertFalse(r_after_evict["connected"])

            # Full cache clear (e.g. between reconcile laps) must still preserve split verdict.
            plane_fill_model.clear_fill_model_caches(clear_static_base=True)
            r_after_clear = check_net_connectivity(1, [], [], [p1, p2], [zone], pcb_data=None)
            self.assertEqual(r_after_clear["connected"], r_before["connected"])
            self.assertFalse(r_after_clear["connected"])
        finally:
            plane_fill_model._MODEL_REGISTRY_MAX_BYTES = orig_max
            plane_fill_model.clear_fill_model_caches(clear_static_base=True)

    def test_m4_dead_weakref_pruned_before_live_eviction_and_kept_memo_enforced(self):
        orig_max = plane_fill_model._MODEL_REGISTRY_MAX_BYTES
        try:
            plane_fill_model.clear_fill_model_caches(clear_static_base=True)

            class _ZoneObj:
                pass

            class _FakeModel:
                def __init__(self, nbytes):
                    self.labels = np.zeros(nbytes, dtype=np.uint8)
                    self._kept_memo = None

            dummy_pcb = _WeakableObj(zones=[])
            z_dead = _ZoneObj()
            z_live = _ZoneObj()
            z_new = _ZoneObj()
            plane_fill_model._MODEL_REGISTRY_MAX_BYTES = 1500
            plane_fill_model._register_model(dummy_pcb, z_dead, _FakeModel(600))
            plane_fill_model._register_model(dummy_pcb, z_live, _FakeModel(600))
            del z_dead
            gc.collect()
            # Adding 600B should prune dead z_dead first and KEEP live z_live (600+600 <= 1500).
            plane_fill_model._register_model(dummy_pcb, z_new, _FakeModel(600))
            self.assertIn(id(z_live), plane_fill_model._MODELS_BY_ZONE_ID)
            self.assertIn(id(z_new), plane_fill_model._MODELS_BY_ZONE_ID)

            # Verify kept_fill re-enforces budget when _kept_memo pushes total over budget.
            pcb, zone, p1, p2 = _make_split_zone_board()
            plane_fill_model._MODEL_REGISTRY_MAX_BYTES = 10_000_000
            plane_fill_model.clear_fill_model_caches(clear_static_base=True)
            z_other = _ZoneObj()
            plane_fill_model._register_model(dummy_pcb, z_other, _FakeModel(2048))
            fm = plane_fill_model.get_zone_model(pcb, zone)
            base_bytes = plane_fill_model._model_entry_bytes(fm)
            plane_fill_model._MODEL_REGISTRY_MAX_BYTES = base_bytes + 1024
            plane_fill_model.kept_fill(pcb, zone, fm)
            total_now = sum(
                plane_fill_model._model_entry_bytes(_m)
                for _, _m in plane_fill_model._MODELS_BY_ZONE_ID.values()
            )
            self.assertLessEqual(
                total_now,
                max(plane_fill_model._MODEL_REGISTRY_MAX_BYTES, plane_fill_model._model_entry_bytes(fm)),
            )
            self.assertNotIn(id(z_other), plane_fill_model._MODELS_BY_ZONE_ID)
        finally:
            plane_fill_model._MODEL_REGISTRY_MAX_BYTES = orig_max
            plane_fill_model.clear_fill_model_caches(clear_static_base=True)

    def test_m5_plane_fill_model_registry_thread_safety(self):
        orig_max = plane_fill_model._MODEL_REGISTRY_MAX_BYTES
        errors = []
        try:
            plane_fill_model._MODEL_REGISTRY_MAX_BYTES = 4096

            pcb, zone, _p1, _p2 = _make_split_zone_board()

            class _FakeModel:
                ok = True
                def __init__(self):
                    self.labels = np.zeros(512, dtype=np.uint8)

            zones = [zone] + [
                Zone(1, "GND", "In1.Cu", [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)], 0.2, 0.2)
                for _ in range(7)
            ]

            def worker(tid):
                try:
                    for i in range(25):
                        z = zones[(tid + i) % len(zones)]
                        plane_fill_model._register_model(pcb, z, _FakeModel())
                        plane_fill_model.lookup_zone_model(z)
                        if i % 8 == 0:
                            plane_fill_model.clear_fill_model_caches(clear_static_base=False)
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
        finally:
            plane_fill_model._MODEL_REGISTRY_MAX_BYTES = orig_max
            plane_fill_model.clear_fill_model_caches(clear_static_base=True)

    def test_l1_shared_via_maps_hit_trims_mixed_resolution_and_zero_cap(self):
        big_pcb = types.SimpleNamespace(
            board_info=types.SimpleNamespace(board_bounds=(0.0, 0.0, 250.0, 175.0)),
            segments=[],
            vias=[],
        )
        cfg_coarse = GridRouteConfig(grid_step=0.1)
        sm = plane_pad_tap.SharedViaMaps(big_pcb, 1)
        self.assertEqual(sm._effective_max_maps(cfg_coarse), 2)
        # Pre-seed 3 entries including the exact key for cfg_coarse; a hit must
        # trim excess entries to eff_max=2 WITHOUT evicting the hit key.
        key = sm._key(cfg_coarse, -1.0)
        sentinel = object()
        sm._maps["old1"] = [cfg_coarse, -1.0, object(), 1]
        sm._maps["old2"] = [cfg_coarse, -1.0, object(), 1]
        sm._maps[key] = [cfg_coarse, -1.0, sentinel, 1]
        with mock.patch.object(sm, "_effective_max_maps", return_value=2):
            got = sm.get(cfg_coarse, -1.0)
            self.assertIs(got, sentinel)
            self.assertEqual(len(sm._maps), 2)
            self.assertIn(key, sm._maps)
        # Miss trims to eff_max - 1 before inserting (once reuse threshold met).
        sm._maps.clear()
        sm._maps["old1"] = [cfg_coarse, -1.0, object(), 1]
        sm._maps["old2"] = [cfg_coarse, -1.0, object(), 1]
        sm._maps["old3"] = [cfg_coarse, -1.0, object(), 1]
        sm._use_counts[key] = sm._REUSE_THRESHOLD
        with mock.patch.object(sm, "_effective_max_maps", return_value=2), \
             mock.patch.object(plane_pad_tap, "build_via_obstacle_map", return_value=object()):
            got2 = sm.get(cfg_coarse, -1.0)
            self.assertIsNotNone(got2)
            self.assertLessEqual(len(sm._maps), 2)
            self.assertIn(key, sm._maps)
        # eff_max <= 0 must not crash and must not cache.
        sm._maps.clear()
        sm._use_counts[key] = sm._REUSE_THRESHOLD
        with mock.patch.object(sm, "_effective_max_maps", return_value=0), \
             mock.patch.object(plane_pad_tap, "build_via_obstacle_map", return_value=object()):
            got0 = sm.get(cfg_coarse, -1.0)
            self.assertIsNotNone(got0)
            self.assertEqual(len(sm._maps), 0)

    def test_l1_l2_net_rescue_trim_and_epoch_mismatch_frees_old_before_rebuild(self):
        class _DummyMap:
            def clone_fresh(self):
                return self

        pcb = types.SimpleNamespace(
            board_info=types.SimpleNamespace(board_bounds=(0.0, 0.0, 250.0, 175.0)),
            segments=[],
            vias=[],
            pads_by_net={},
            zones=[],
            _copper_epoch=1,
        )
        cfg = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"])
        old_pristine = _DummyMap()
        old_wr = weakref.ref(old_pristine)
        # Construct exact key/entry matching net_rescue._pristine_rescue_map
        cfg_scoped = net_rescue._scope_config_net_vias(cfg, 1)
        cache_key = (
            1,
            ("full",),
            cfg_scoped.grid_step,
            cfg_scoped.clearance,
            cfg_scoped.track_width,
            cfg_scoped.via_size,
            cfg_scoped.via_drill,
        )
        pcb._rescue_map_cache = OrderedDict([
            ((99, ("full",), 0.1, 0.2, 0.2, 0.5, 0.3), (_DummyMap(), None, None, 0, None, None)),
            ((98, ("full",), 0.1, 0.2, 0.2, 0.5, 0.3), (_DummyMap(), None, None, 0, None, None)),
            ((97, ("full",), 0.1, 0.2, 0.2, 0.5, 0.3), (_DummyMap(), None, None, 0, None, None)),
            (cache_key, (old_pristine, None, None, 0, None, None)),
        ])
        del old_pristine

        # Epoch is 1, cached entry has epoch 0 (with None copper maps -> full rebuild):
        # MUST free old_pristine BEFORE build_base_obstacle_map runs!
        alive_during_build = []

        def fake_build(*args, **kwargs):
            gc.collect()
            alive_during_build.append(old_wr() is not None)
            return _DummyMap()

        with mock.patch.object(obstacle_map, "build_base_obstacle_map", side_effect=fake_build):
            net_rescue._pristine_rescue_map(pcb, pcb, cfg, 1, None, ("full",))

        self.assertEqual(alive_during_build, [False])
        # Adaptive full-map cap on 250x175mm @ 0.1mm (>2M cells) is 2
        self.assertLessEqual(len(pcb._rescue_map_cache), 2)

    def test_m3_route_release_clears_state_paths_and_ff_before_trim(self):
        import route

        path_obj = _WeakableObj()
        ff_state_obj = _WeakableObj()
        path_wr = weakref.ref(path_obj)
        ff_state_wr = weakref.ref(ff_state_obj)

        st = _WeakableObj(
            base_obstacles=object(),
            working_obstacles=object(),
            net_obstacles_cache={1: object()},
            track_proximity_cache={1: object()},
            ripped_route_layer_costs={1: object()},
            routed_net_paths={1: path_obj},
        )
        alias_paths = st.routed_net_paths
        ff = _WeakableObj(
            cache={"k": 1},
            states={1: ff_state_obj},
            _static_rows_by_net={2: _WeakableObj()},
            _state_fields={1: _WeakableObj()},
            _static_fields_by_net={2: _WeakableObj()},
        )
        ff_wr = weakref.ref(ff)
        cfg = _WeakableObj(_fragility_field=ff)
        del path_obj, ff_state_obj, ff

        alive_at_trim = {}

        def spy_trim(**kwargs):
            gc.collect()
            alive_at_trim["path"] = path_wr() is not None
            alive_at_trim["ff"] = ff_wr() is not None
            alive_at_trim["ff_state"] = ff_state_wr() is not None
            return False

        with mock.patch.object(memory_debug, "trim_process_memory", side_effect=spy_trim):
            route._release_cli_reconcile_caches(
                state=st, config=cfg, pcb_data=None, clear_state_paths=True
            )

        self.assertEqual(alias_paths, {})
        self.assertEqual(st.routed_net_paths, {})
        self.assertIsNone(cfg._fragility_field)
        self.assertEqual(alive_at_trim, {"path": False, "ff": False, "ff_state": False})

    def test_l3_trim_process_memory_linux_fallback_and_error_safety(self):
        orig_cached = memory_debug._LIBC_MALLOC_TRIM
        try:
            memory_debug._LIBC_MALLOC_TRIM = None
            with mock.patch.object(sys, "platform", "linux"), \
                 mock.patch.object(ctypes, "CDLL", side_effect=OSError("no libc")):
                memory_debug.trim_process_memory(clear_rust_tls=False)
                self.assertIs(memory_debug._LIBC_MALLOC_TRIM, False)

            called = []
            fake_libc = types.SimpleNamespace(malloc_trim=lambda n: called.append(n) or 1)
            memory_debug._LIBC_MALLOC_TRIM = None
            with mock.patch.object(sys, "platform", "linux"), \
                 mock.patch.object(ctypes, "CDLL", return_value=fake_libc):
                res = memory_debug.trim_process_memory(clear_rust_tls=False)
                self.assertTrue(res)
                self.assertEqual(called, [0])
        finally:
            memory_debug._LIBC_MALLOC_TRIM = orig_cached

    def test_release_ephemeral_caches_preserves_functional_board_attrs(self):
        pcb = types.SimpleNamespace(
            segments=[],
            vias=[],
            _copper_epoch=7,
            _pending_cap_moves=[{"ref": "C1"}],
            _pairwise_clearances={(1, 2): 0.2},
            _net_keepouts=["nk"],
            _plane_fill_net_clearances={1: 0.2},
            _tap_map_cache=OrderedDict([("a", 1)]),
            _rescue_map_cache=OrderedDict([("b", 2)]),
            _inc_rescue_templates=OrderedDict([("c", 3)]),
            _edge_grid_cache={"e": 4},
            _si_net_pf_cache={"s": 5},
            _plane_fill_models={"m": 6},
        )
        kicad_parser._FMP_OUTSIDE_CACHE = ("(kicad_pcb)", 1, b"(kicad_pcb)")
        plane_obstacle_builder._GLOBAL_EDGE_SPANS_LRU["x"] = (np.zeros((1, 3), dtype=np.int32),)
        routing_utils._SEG_SPAN_CACHE[(0.0, 0.0, 1.0, 0.0, 0.1, 0.1)] = np.zeros((1, 3), dtype=np.int32)
        routing_utils._SEG_SPAN_ROWS = 1

        memory_debug.release_ephemeral_caches(
            pcb_data=pcb,
            clear_templates=True,
            clear_prox_caches=True,
            clear_fill_models=True,
            clear_fill_static_base=True,
            clear_raster_caches=True,
            clear_pob_caches=True,
            clear_fmp_cache=True,
            clear_pcb_caches=True,
            clear_rust_tls=True,
            trim=True,
        )
        self.assertEqual(pcb._copper_epoch, 7)
        self.assertEqual(pcb._pending_cap_moves, [{"ref": "C1"}])
        self.assertEqual(pcb._pairwise_clearances, {(1, 2): 0.2})
        self.assertEqual(pcb._net_keepouts, ["nk"])
        self.assertEqual(pcb._plane_fill_net_clearances, {1: 0.2})
        for k in (
            "_tap_map_cache", "_rescue_map_cache", "_inc_rescue_templates",
            "_edge_grid_cache", "_si_net_pf_cache", "_plane_fill_models",
        ):
            self.assertFalse(hasattr(pcb, k), f"expected {k} cleared")
        self.assertEqual(kicad_parser._FMP_OUTSIDE_CACHE, (None, 0, False))
        self.assertEqual(len(plane_obstacle_builder._GLOBAL_EDGE_SPANS_LRU), 0)
        self.assertEqual(len(routing_utils._SEG_SPAN_CACHE), 0)
        self.assertEqual(routing_utils._SEG_SPAN_ROWS, 0)

    def test_h1_m1_m8_repair_planes_main_overwrite_snapshots(self):
        """Codex H1, M1, M8: --overwrite mode preserves pre-repair power-width
        shortfall (--strict-sizes exit 3), starved-thermal clearance provenance
        across net-ID renumbering, and never reparses overwritten output as input
        when via_snapshot fails."""
        import repair_planes
        import fab_notes
        import fab_tiers
        import plane_fragility
        import pcb_modification
        import plane_region_connector

        with tempfile.TemporaryDirectory() as td:
            board_path = os.path.join(td, "board.kicad_pcb")
            with open(board_path, "w") as f:
                f.write("(kicad_pcb)\n")

            in_seg = Segment(0.0, 0.0, 5.0, 0.0, 0.5, "F.Cu", 1)
            out_seg_old = Segment(0.0, 0.0, 5.0, 0.0, 0.5, "F.Cu", 9)
            out_seg_new = Segment(5.0, 0.0, 8.0, 0.0, 0.2, "F.Cu", 9)
            binfo = BoardInfo(
                layers={0: "F.Cu", 31: "B.Cu"},
                copper_layers=["F.Cu", "B.Cu"],
                board_bounds=(0.0, 0.0, 20.0, 20.0),
            )
            in_pcb = PCBData(
                board_info=binfo,
                footprints={},
                nets={1: Net(1, "+5V")},
                segments=[in_seg],
                vias=[],
                zones=[Zone(1, "+5V", "F.Cu", [(0, 0), (10, 0), (10, 10), (0, 10)], 0.2, 0.2)],
                pads_by_net={1: []},
            )
            out_pcb = PCBData(
                board_info=binfo,
                footprints={},
                nets={9: Net(9, "+5V")},
                segments=[out_seg_old, out_seg_new],
                vias=[],
                zones=[Zone(9, "+5V", "F.Cu", [(0, 0), (10, 0), (10, 10), (0, 10)], 0.2, 0.2)],
                pads_by_net={9: []},
            )

            stage = {"repaired": False}
            seen_audit_kwargs = []
            ship_via_called = []

            def fake_parse(path):
                return out_pcb if stage["repaired"] else in_pcb

            def fake_repair(**kwargs):
                repair_planes._set_last_unanchored_zone_anchor(None)
                repair_planes._set_last_net_clearances_by_name({})
                stage["repaired"] = True
                return (0, 0)

            def fake_audit(pcb, net_clearances=None, hole_clearance=None):
                seen_audit_kwargs.append((pcb is out_pcb, net_clearances, hole_clearance))
                return []

            argv = [
                "repair_planes.py",
                board_path,
                "--overwrite",
                "--nets", "+5V",
                "--plane-layers", "F.Cu",
                "--power-nets", "+5V",
                "--power-nets-widths", "0.5",
                "--strict-sizes",
                "--no-fix-drc-settings",
                "--no-kicad-recheck",
            ]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(repair_planes, "parse_kicad_pcb", side_effect=fake_parse), \
                 mock.patch.object(kicad_parser, "parse_kicad_pcb", side_effect=fake_parse), \
                 mock.patch.object(repair_planes, "repair_planes", side_effect=fake_repair), \
                 mock.patch.object(pcb_modification, "clean_plane_copper", return_value=(0, 0)), \
                 mock.patch.object(
                     plane_region_connector, "anchor_unanchored_plane_zones_file",
                     return_value={"vias": [], "segments": [], "anchored_zones": [], "unresolved_zones": [], "ungradable_zones": []},
                 ), \
                 mock.patch.object(fab_notes, "via_snapshot", side_effect=RuntimeError("snap fail")), \
                 mock.patch.object(fab_notes, "ship_via_protection_file",
                                   side_effect=lambda *a, **k: ship_via_called.append(a)), \
                 mock.patch.object(plane_fragility, "_resolve_audit_clearances",
                                   return_value=({1: 0.35}, 0.25)), \
                 mock.patch.object(plane_fragility, "audit_starved_thermals",
                                   side_effect=fake_audit):
                fab_tiers.reset_ledger()
                rc = repair_planes.main()
                self.assertEqual(rc, 3)

            self.assertEqual(ship_via_called, [])
            post_audits = [x for x in seen_audit_kwargs if x[0]]
            self.assertEqual(len(post_audits), 1)
            self.assertEqual(post_audits[0][1], {9: 0.35})
            self.assertEqual(post_audits[0][2], 0.25)

    def test_m7_repair_planes_nested_batch_route_exception_still_releases(self):
        """Codex M7: verify finally blocks guard all 3 nested batch_route sites
        and forced-via sweep in repair_planes.py."""
        src = (REPO / "py_router" / "repair_planes.py").read_text()
        self.assertIn("finally:\n            # The reconnect may have allocated", src)
        self.assertIn("finally:\n                # Always release nested batch_route caches", src)
        self.assertIn("finally:\n                if not _gate_rel_done:", src)
        self.assertIn("finally:\n                if shared_maps is not None:", src)


if __name__ == "__main__":
    unittest.main()

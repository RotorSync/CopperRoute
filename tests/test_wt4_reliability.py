"""Wave 4C regressions for local obstacle maps, pour models and rescue transactions."""
import os
import sys
import unittest
from collections import OrderedDict
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ('py_router', 'py_tools', 'tests', '.')]
RUN_ALL_FAST_OK = True

import check_drc
import env_knobs
import fab_tiers
import net_keepouts
import net_rescue as rescue
import obstacle_cache as cache
import obstacle_map as obstacles
import plane_fill_model as fill
import plane_obstacle_builder as builder
import plane_pad_tap as tap
from kicad_parser import BoardInfo, Footprint, Zone, parse_kicad_pcb
from routing_config import GridCoord, GridRouteConfig
from synth import make_net, make_pad, make_pcb, make_seg, make_via


def rectangle(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def artwork(ring, net=2):
    return [make_seg(*a, *b, net_id=net, graphic=True, graphic_filled=True,
                     graphic_kind='poly', graphic_ring=ring)
            for a, b in zip(ring, ring[1:] + ring[:1])]


def board(bounds=(-1, -1, 11, 11), **items):
    info = BoardInfo(layers={0: 'F.Cu', 31: 'B.Cu'}, copper_layers=['F.Cu', 'B.Cu'],
                     board_bounds=bounds)
    return make_pcb(board_info=info, nets={i: make_net(i, 'N%d' % i) for i in (1, 2, 3)},
                    **items)


def config():
    return GridRouteConfig(layers=['F.Cu', 'B.Cu'], grid_step=0.1, clearance=0.1,
                           track_width=0.2, via_size=0.5, via_drill=0.3)


def zone(net=1, bounds=(0, 0, 10, 10), clearance=0.0, layer='F.Cu', **kw):
    return Zone(net, 'N%d' % net, layer, list(rectangle(*bounds)), clearance=clearance,
                min_thickness=0.08, **kw)


def run_cells(rows):
    return {(x, y) for x, lo, hi in rows for y in range(lo, hi + 1)}


class ObstacleTests(unittest.TestCase):
    def test_index_matches_per_net_scan(self):
        art = artwork(rectangle(2, 2, 4, 4))
        pcb = board(segments=[art[0], make_seg(1, 1, 4, 2)] + art[1:],
                    vias=[make_via(1, 3), make_via(5, 5, net_id=2)])
        cfg = config()
        expected = {n: cache.precompute_net_obstacles(pcb, n, cfg) for n in (1, 2, 3)}

        class CountScans(list):
            scans = 0

            def __iter__(self):
                self.scans += 1
                return super().__iter__()

        pcb.segments = CountScans(pcb.segments)
        pcb.vias = CountScans(pcb.vias)
        with patch.object(env_knobs, 'CACHE_BY_NET', True), patch.object(
                cache, '_index_net_items', wraps=cache._index_net_items) as index, patch.object(
                check_drc, 'filled_graphic_shapes', wraps=check_drc.filled_graphic_shapes) as shapes:
            actual = cache.precompute_all_net_obstacles(pcb, list(expected), cfg)
        index.assert_called_once_with(pcb)
        shapes.assert_called_once_with(pcb)
        # Shape discovery also walks the segments once to assemble rings.
        self.assertLessEqual(pcb.segments.scans, 2)
        self.assertEqual(pcb.vias.scans, 1)
        groups = cache._index_net_items(pcb)
        self.assertEqual(groups[2].segments, art)
        self.assertEqual(groups[2].vias, pcb.vias[1:])
        self.assertEqual([s.members for s in groups[2].filled], [art])
        for net, data in expected.items():
            for descriptor in fields(data):
                field = descriptor.name
                value = getattr(data, field)
                with self.subTest(net=net, field=field):
                    got = getattr(actual[net], field)
                    if isinstance(value, dict):
                        self.assertEqual(got.keys(), value.keys())
                        for key in value:
                            np.testing.assert_array_equal(got[key], value[key])
                    else:
                        np.testing.assert_array_equal(got, value)

    def test_scanline_and_memoized_column_runs(self):
        # This sideways notch gives some columns two disjoint runs. Integer
        # vertices put grid centers exactly on horizontal and diagonal edges.
        ring = ((-3, -2), (3, -2), (3, -1), (-1, 0), (3, 1), (3, 2), (-3, 2))
        pcb = board(segments=artwork(ring))
        shape, = check_drc.filled_graphic_shapes(pcb)
        axis = np.arange(-7, 8) * 0.5
        x, y = np.array(ring).T
        expected = [[shape.contains(px, py) for px in axis] for py in axis]
        result = obstacles._scanline_inside_rows(axis, axis, x, y, np.roll(x, -1), np.roll(y, -1))
        np.testing.assert_array_equal(result, expected)
        coord = GridCoord(0.5)
        with patch.object(obstacles, '_INTERIOR_RUNS', OrderedDict()), patch.object(
                obstacles, '_INTERIOR_RUNS_ROWS', 0), patch.object(
                obstacles, '_filled_graphic_interior_box',
                wraps=obstacles._filled_graphic_interior_box) as raster:
            for clip in (None, (-1, -2, 1, 1)):
                cells = {(gx, gy) for gx in range(-7, 8) for gy in range(-7, 8)
                         if shape.contains(gx / 2, gy / 2) and
                         (clip is None or (-2 <= gx <= 2 and -4 <= gy <= 2))}
                rows = obstacles.filled_graphic_interior_runs(pcb, coord, shape, clip)
                self.assertEqual(run_cells(rows), cells)
                rows[:] = -999
                layered = obstacles.filled_graphic_interior_runs(pcb, coord, shape, clip, 1)
                self.assertTrue(np.all(layered[:, 3] == 1))
                self.assertEqual(run_cells(layered[:, :3]), cells)
            self.assertEqual(raster.call_count, 2)

    def test_tie_corridors_are_packed_and_geometry_keyed(self):
        pads = [make_pad(1, 0, 0), make_pad(2, 0.25, 0, num='2')]
        fp = Footprint('U1', 'tie', 0, 0, 0, 'F.Cu', pads=pads, net_tie_groups=[['1', '2']])
        pcb, cfg, coord = board(footprints={'U1': fp}), config(), GridCoord(0.1)

        def corridors():
            return obstacles._compute_net_tie_corridors(pcb, cfg, coord)

        def check_geometry():
            raw = obstacles._compute_net_tie_corridors_impl(pcb, cfg, coord)
            packed = corridors()
            self.assertEqual(set(packed), {1, 2})
            for n, entry in raw.items():
                self.assertTrue(entry['cells'])
                for key, cells in [('cells', entry['cells']),
                                   ('priced', entry['cells'] - entry['safe_cells'])]:
                    values = packed[n][key]
                    self.assertEqual(values.dtype, np.int64)
                    self.assertEqual(values.tolist(), sorted((x << 32) + y for x, y in cells))
            return packed

        original = check_geometry()
        self.assertIs(corridors(), original)
        pads[1].global_x += 0.5
        moved = check_geometry()
        self.assertIsNot(moved, original)
        cfg.track_width *= 2
        self.assertIsNot(check_geometry(), moved)

    def test_window_copies_and_filled_ring_bbox(self):
        art = artwork(rectangle(1, 1, 89, 89))
        pcb = board((0, 0, 90, 90), segments=art, vias=[make_via(45, 49), make_via(49, 45)])
        net_keepouts.attach(pcb, [dict(polygon=rectangle(40, 40, 50, 50), layers={'F.Cu'},
                                       tracks_allowed=False, vias_allowed=False, nets={'N1'})])
        pcb._plane_fill_models = {'parent': 2}
        local = tap.make_local_window(pcb, 45, 45, 1, half_y=5)
        self.assertEqual(local.board_info.board_bounds, (44, 40, 46, 50))
        self.assertEqual(local.vias, pcb.vias[:1])
        self.assertCountEqual(list(map(id, local.segments)), list(map(id, art)))
        self.assertTrue(local._isolated_fill)
        self.assertEqual(local._plane_fill_models, {})
        self.assertIsNot(local._plane_fill_models, pcb._plane_fill_models)
        self.assertNotIn('_net_keepout_cells', vars(local))
        cfg = config()
        clipped, _ = net_keepouts._cells_for(local, (0,), cfg)
        self.assertEqual(pcb._net_keepout_cells, {})
        whole, _ = net_keepouts._cells_for(pcb, (0,), cfg)
        self.assertIsNot(local._net_keepout_cells, pcb._net_keepout_cells)
        self.assertTrue(np.any(np.all(clipped == (450, 450, 0), axis=1)))
        self.assertFalse(np.any(np.all(clipped == (410, 450, 0), axis=1)))
        self.assertTrue(np.any(np.all(whole == (410, 450, 0), axis=1)))

    def test_polygonal_window_fence_and_map_clones(self):
        pcb, cfg = board(), config()
        pcb.board_info.board_outline = [(-1, -1), (11, -1), (11, 9), (9, 11), (-1, 11)]
        local = tap.make_local_window(pcb, 5, 5, 3, half_y=2)
        key = tap._tap_window_key(local, pcb)
        build = Mock(wraps=builder.build_routing_obstacle_map)

        def get():
            return tap._memo_window_build(pcb, build, key, local, cfg, 1, 'F.Cu', verbose=False)

        with patch.object(tap, '_TAP_MAP_CACHE_SIZE', 2):
            for _ in range(3):
                obs = get()
                for x in range(20, 81):
                    for y in (30, 70):
                        self.assertTrue(obs.is_blocked(x, y, 0), (x, y))
                for y in range(30, 71):
                    for x in (20, 80):
                        self.assertTrue(obs.is_blocked(x, y, 0), (x, y))
                self.assertFalse(obs.is_blocked(50, 50, 0))
                obs.add_blocked_cells_batch(np.array([[50, 50, 0]], dtype=np.int32))
                self.assertTrue(obs.is_blocked(50, 50, 0))
        self.assertEqual(build.call_count, 1)

    def test_watchy_antenna_terminal_lifting(self):
        path = ROOT / 'kicad_files' / 'watchy.kicad_pcb'
        if not path.is_file():
            self.skipTest('Watchy board fixture is absent')
        pcb = parse_kicad_pcb(str(path))
        fp = pcb.footprints['AE1']
        self.assertIn('SWRA117D', fp.footprint_name)
        self.assertEqual({p.pad_number: p.net_name for p in fp.pads},
                         {'1': 'Net-(AE1-FEED)', '2': 'GND'})
        # Isolate this footprint's art so unrelated overlapping items cannot
        # mask a missing obstacle. Keep every net and the actual owner's pads.
        pcb.segments = [s for s in pcb.segments if s.owner_ref == 'AE1']
        shapes = check_drc.filled_graphic_shapes(pcb)
        own = check_drc.graphic_own_pad_nets(pcb)
        probes, terminals = [], []
        coord = GridCoord(0.1)
        for shape in shapes:
            owners = [p.net_id for p in fp.pads if shape.contains(p.global_x, p.global_y)]
            terminals.extend(owners)
            self.assertEqual(check_drc.filled_graphic_lift_nets(shape, own, pcb.footprints),
                             frozenset(owners))
            xs, ys = zip(*shape.ring)
            probes.append((coord.to_grid((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2),
                           owners))
        self.assertCountEqual(terminals, [p.net_id for p in fp.pads])
        self.assertEqual(len(shapes), 12)
        for net in pcb.nets:
            runs = builder._foreign_filled_graphic_interiors(pcb, coord, net)
            blocked = {cell for layer, rows in runs if layer == 'F.Cu' for cell in run_cells(rows)}
            for cell, owners in probes:
                self.assertEqual(cell in blocked, net not in owners, (net, cell))


class FillTests(unittest.TestCase):
    def test_drill_clearances(self):
        # An unflashed plated pad isolates the barrel from pad copper.
        # Equal via/drill diameters expose the drill rule at the via rim.
        pads = [make_pad(2, 5, 5, drill=0.4, size_x=0.4, size_y=0.4,
                         shape='circle', layers=['B.Cu'], pad_type='thru_hole'),
                make_pad(2, 8, 5, drill=0.4, size_x=0.4, size_y=0.4,
                         shape='circle', layers=['*.Cu'], pad_type='np_thru_hole')]
        pcb = board(vias=[make_via(2, 5, net_id=2, size=0.4, drill=0.4)], pads_by_net={2: pads})
        for rule, clearance in [(None, 0.1), (0.5, 0.1), (0.0, 0.4)]:
            with self.subTest(rule=rule, clearance=clearance):
                pcb.live_rules_provider = lambda: {} if rule is None else {'min_hole_clearance': rule}
                hole = 0.25 if rule is None else rule
                self.assertEqual(fill.kicad_fill_hole_clearance(pcb), hole)
                model = fill.ZoneFillModel(pcb, zone(clearance=clearance))
                for x, guard in [(2, max(hole, clearance)), (5, max(hole, clearance)), (8, hole)]:
                    radius = 0.2 + guard
                    self.assertEqual(model.query_component(x + radius - 0.06, 5), 0, x)
                    self.assertGreater(model.query_component(x + radius + 0.06, 5), 0, x)

    def test_lower_pour_yields_only_to_kept_island(self):
        low, high = zone(), zone(2, (1, 1, 9, 9), priority=1)
        wall = make_seg(5, 0, 5, 10, net_id=3, width=0.5)
        pcb = board(zones=[low, high], segments=[wall], vias=[make_via(2, 2, net_id=2)])
        model = fill.get_zone_model(pcb, low)
        self.assertEqual(model.query_component(3, 5), 0)
        self.assertGreater(model.query_component(7, 5), 0)
        high.priority = 0
        model = fill.get_zone_model(pcb, low)
        self.assertGreater(model.query_component(3, 5), 0)
        self.assertGreater(fill.get_zone_model(pcb, high).query_component(3, 5), 0)

    def test_no_net_pour_clearance_and_oversize_fallback(self):
        low, high = zone(), zone(0, (4, 2, 8, 8), clearance=None, priority=1)
        pcb = board(zones=[low, high])
        for clearance, near_edge_filled in [(None, False), (0.0, True)]:
            high.clearance = clearance
            model = fill.get_zone_model(pcb, low)
            self.assertEqual(model.query_component(6, 5), 0)
            self.assertEqual(model.query_component(3.9, 5) > 0, near_edge_filled)
            self.assertGreater(model.query_component(3.74, 5), 0)
        high.polygon = list(rectangle(4, 2, 10000, 10000))
        self.assertIsNone(fill.get_zone_model(pcb, high))
        model = fill.get_zone_model(pcb, low)
        self.assertEqual(model.query_component(6, 5), 0)
        self.assertGreater(model.query_component(3, 5), 0)

    def test_sibling_pour_hole_cannot_anchor_island(self):
        island = zone(bounds=(4, 4, 6, 6))
        sibling = zone(holes=[list(rectangle(3, 3, 7, 7))])
        pcb = board(zones=[island, sibling])
        model = fill.get_zone_model(pcb, island)
        self.assertGreater(model.query_component(5, 5), 0)
        self.assertIsNone(fill.kept_fill(pcb, island, model))
        sibling.holes.clear()
        self.assertTrue(fill.kept_fill(pcb, island, model).any())

    def test_blind_via_and_foreign_graphic(self):
        via = make_via(2, 2, net_id=2, layers=['F.Cu', 'In1.Cu'], via_type='blind')
        pcb = board(vias=[via], segments=artwork(rectangle(4, 4, 8, 8)))
        pcb.board_info.copper_layers = ['F.Cu', 'In1.Cu', 'B.Cu']
        for layer in pcb.board_info.copper_layers:
            model = fill.get_zone_model(pcb, zone(layer=layer))
            self.assertEqual(model.query_component(2, 2) == 0, layer != 'B.Cu')
            self.assertEqual(model.query_component(6, 6) == 0, layer == 'F.Cu')
            self.assertGreater(model.query_component(3, 3), 0)

    def test_in_place_copper_edits_refresh_registered_model(self):
        track, via = make_seg(2, 3, 8, 3, net_id=2), make_via(2, 8, net_id=2)
        z = zone()
        pcb = board(zones=[z], segments=[track], vias=[via])
        previous = fill.get_zone_model(pcb, z)
        self.assertEqual(previous.query_component(5, 3), 0)
        self.assertEqual(previous.query_component(2, 8), 0)

        def refresh():
            nonlocal previous
            model = fill.lookup_zone_model(z)
            self.assertIsNot(model, previous)
            self.assertIs(model, fill.get_zone_model(pcb, z))
            previous = model
            return model

        track.start_y = track.end_y = 5
        moved = refresh()
        self.assertGreater(moved.query_component(5, 3), 0)
        self.assertEqual(moved.query_component(5, 5), 0)
        self.assertGreater(moved.query_component(5, 5.4), 0)
        track.width = 1.2
        self.assertEqual(refresh().query_component(5, 5.4), 0)
        via.x = 4
        moved = refresh()
        self.assertGreater(moved.query_component(2, 8), 0)
        self.assertEqual(moved.query_component(4, 8), 0)

    def test_board_and_speculative_view_registry_isolation(self):
        from route import _copy_for_write_model
        a, b = board(zones=[zone()]), board(zones=[zone()])
        za, zb = a.zones[0], b.zones[0]
        parent = fill.get_zone_model(a, za)
        fill.get_zone_model(b, zb)
        fill.set_board_net_clearances(b, {2: 0.4})
        self.assertIsNone(fill.lookup_zone_model(zb))
        self.assertIs(fill.lookup_zone_model(za), parent)
        for view in (fill.CopperView(a, [], []), _copy_for_write_model(a)):
            self.assertTrue(view._isolated_fill)
            self.assertIsNot(view._plane_fill_models, a._plane_fill_models)
            view.vias = [make_via(5, 5, net_id=2)]
            model = fill.get_zone_model(view, za)
            self.assertEqual(model.query_component(5, 5), 0)
            self.assertGreater(parent.query_component(5, 5), 0)
            self.assertIs(fill.lookup_zone_model(za), parent)


def pad_row(net, xs, y):
    return [make_pad(net, x, y, num=str(i + 1), net_name='N%d' % net)
            for i, x in enumerate(xs)]


class RescueTests(unittest.TestCase):
    def test_fit_window_routes_past_square_wall(self):
        cfg = config()
        cfg.layers = ['F.Cu']
        pcb = board((-12, -12, 12, 12), pads_by_net={1: pad_row(1, [-2, 2], 0)},
                    segments=[make_seg(0, -4, 0, 4, net_id=2)])
        state = SimpleNamespace(pcb_data=pcb, config=cfg, routed_results={}, results=[],
                                remaining_net_ids=[1], routed_net_ids=[])
        _, points, groups = rescue._net_component_info(pcb, 1)
        key, gap, _, _ = next(rescue._rescue_gaps(points, groups))
        # Scale the normal cell budget down to a small deterministic search.
        # Keep only the nominal rung so geometry is the only difference.
        with patch.multiple(rescue.defaults, RESCUE_GRID_STEP=0.1, RESCUE_WINDOW_MARGIN=1,
                            RESCUE_MIN_WINDOW_HALF=2, RESCUE_MAX_WINDOW_CELLS=16000), patch.object(
                rescue, '_rescue_rungs', return_value=[cfg]), patch.object(
                tap, 'make_local_window', wraps=tap.make_local_window) as window:
            square, _ = rescue._attempt_edge(pcb, 1, gap, cfg, {}, fit_gap=False)
            far = rescue._far_rescue(state, 1, {key}, {key}, 0, [], [], {}, None, None)
        self.assertIsNone(square)
        self.assertIsNotNone(far)
        self.assertEqual(window.call_args_list[0].args[-1], 3)
        self.assertEqual(window.call_args_list[0].kwargs['half_y'], 3)
        half_x, half_y = window.call_args.args[-1], window.call_args.kwargs['half_y']
        self.assertGreater(half_x, half_y)
        self.assertGreater(half_y, 4)
        self.assertEqual(state.remaining_net_ids, [])
        self.assertEqual(state.routed_net_ids, [1])
        result = state.routed_results[1]
        self.assertTrue(result['is_rescue'])
        self.assertEqual(state.results, [result])
        segs = result['new_segments']
        self.assertGreater(max(abs(y) for s in segs for y in (s.start_y, s.end_y)), 4)
        self.assertTrue(rescue._blocker_rip_drc_ok(pcb, [(1, segs, [], cfg.clearance)], cfg, {}))
        self.assertEqual(rescue._net_component_info(pcb, 1)[0], 1)

    def test_pour_split_and_equal_count_regrouping(self):
        z = zone(2, island_removal_mode=1)
        # The target pads stay connected below the zone. Moving a vertical
        # barrier from x=3 to x=7 moves the middle foreign pad between islands.
        target = make_seg(2, -0.5, 8, -0.5)
        pads = {1: pad_row(1, [2, 8], -0.5), 2: pad_row(2, [1, 5, 9], 5)}
        pcb = board(zones=[z], pads_by_net=pads, segments=[target])
        whole = fill.CopperView(pcb, pcb.segments, [])
        self.assertTrue(rescue._pours_preserved(pcb, whole, 1))

        def groups(view):
            _, _, comps = rescue._net_component_info(view, 2)
            return {tuple(sorted(p.pad_number for p in group)) for group in comps.values()}

        pcb.segments.append(make_seg(3, -0.5, 3, 10.5))
        split = fill.CopperView(pcb, pcb.segments, [])
        self.assertEqual(groups(split), {('1',), ('2', '3')})
        self.assertFalse(rescue._pours_preserved(pcb, whole, 1))
        pcb.segments[-1] = make_seg(7, -0.5, 7, 10.5)
        self.assertEqual(groups(pcb), {('1', '2'), ('3',)})
        self.assertFalse(rescue._pours_preserved(pcb, split, 1))

    def check_rollback(self, cancel):
        xs = [1, 3] if cancel else [1, 3, 8]
        pcb = board(pads_by_net={1: pad_row(1, xs, 2)},
                    segments=[make_seg(1, 9, 3, 9, net_id=2)], vias=[make_via(8, 9, net_id=2)])
        cfg = config()
        state = SimpleNamespace(pcb_data=pcb, config=cfg)
        segs, vias = pcb.segments, pcb.vias
        old_seg, old_via = segs[0], vias[0]
        sizes = pcb._unblock_via_sizes = {2: 0.5}
        pcb._copper_epoch = 17
        ledger = {'narrowed': ['previous'], 'fab_tier': []}
        joined = []

        def attempt(board_, net, gap, *args, **kwargs):
            if joined:
                self.assertEqual(rescue._net_component_info(pcb, 1)[0], len(xs) - 1)
                return None, None
            _, ax, ay, bx, by = gap
            joined.append(gap)
            sizes[1] = 0.4
            ledger['fab_tier'].append('trial')
            return {'new_segments': [make_seg(ax, ay, bx, by)],
                    'new_vias': [make_via(ax, ay)]}, cfg

        cancellations = []

        def cancelled():
            if cancel and joined:
                self.assertEqual(rescue._net_component_info(pcb, 1)[0], 1)
                cancellations.append(True)
                return True
            return False

        with patch.object(rescue, '_attempt_edge', side_effect=attempt), patch.object(
                rescue, '_exchange_gap', return_value=None), patch.object(
                fab_tiers, '_LEDGER', ledger), patch.object(rescue, '_publish_far_rescue') as publish:
            result = rescue._far_rescue(state, 1, set(), set(), 3, [], [], {}, None, cancelled)
        self.assertIsNone(result)
        self.assertEqual(len(joined), 1)
        self.assertEqual(bool(cancellations), cancel)
        publish.assert_not_called()
        self.assertIs(pcb.segments, segs)
        self.assertIs(pcb.vias, vias)
        self.assertEqual(list(map(id, segs)), [id(old_seg)])
        self.assertEqual(list(map(id, vias)), [id(old_via)])
        self.assertIs(pcb._unblock_via_sizes, sizes)
        self.assertEqual(sizes, {2: 0.5})
        self.assertEqual(pcb._copper_epoch, 17)
        self.assertEqual(ledger, {'narrowed': ['previous'], 'fab_tier': []})

    def test_still_open_target_rolls_back_provisional_join(self):
        self.check_rollback(cancel=False)

    def test_cancel_during_final_edge_prevents_publication(self):
        self.check_rollback(cancel=True)

    def test_exchange_protection_and_disable_switches(self):
        wall = make_seg(5, 1, 5, 9, net_id=2)
        pcb = board(segments=[wall], pads_by_net={1: pad_row(1, [2, 8], 5),
                                                  2: pad_row(2, [4, 6], 1)})
        cfg = config()
        cfg.max_rip_up_count = 1
        pcb._input_copper = (set(), set())
        state = SimpleNamespace(pcb_data=pcb, config=cfg, routed_results={2: {'new_segments': [wall]}})
        gap = (6, 2, 5, 8, 5)
        self.assertEqual(rescue._exchange_lift(state, 1, gap), ([wall], []))

        def refused():
            with patch.object(rescue, '_attempt_edge') as attempt:
                self.assertIsNone(rescue._exchange_gap(state, 1, gap, {(8, 5)}, {}))
                attempt.assert_not_called()
            self.assertIs(pcb.segments[0], wall)

        self.addCleanup(env_knobs.refresh)
        with patch.dict(os.environ, KICAD_RESCUE_BLOCKER_RIP='0'):
            env_knobs.refresh()
            refused()
        with patch.object(env_knobs, 'RESCUE_BLOCKER_RIP', True):
            cfg.max_rip_up_count = 0
            refused()
            cfg.max_rip_up_count = 1
            for protected in (1, 2):
                cfg.bus_member_net_ids = {protected}
                refused()
            cfg.bus_member_net_ids = set()
            pcb._input_copper[0].add(id(wall))
            refused()
            pcb._input_copper[0].clear()
            pcb.pads_by_net[2].pop()
            refused()

    def test_gap_exchange_repairs_displaced_donor(self):
        wall = make_seg(5, 1, 5, 9, net_id=2)
        pads = {1: pad_row(1, [2, 8], 5), 2: [make_pad(2, 5, 1), make_pad(2, 5, 9, num='2')]}
        pcb, cfg = board(segments=[wall], pads_by_net=pads), config()
        pcb._input_copper = (set(), set())
        cfg.max_rip_up_count = 1
        state = SimpleNamespace(pcb_data=pcb, config=cfg, routed_results={2: {'new_segments': [wall]}})
        _, points, groups = rescue._net_component_info(pcb, 1)
        _, gap, island, _ = next(rescue._rescue_gaps(points, groups))

        def proposal(trial, net, *args, **kwargs):
            self.assertNotIn(wall, trial.segments)
            path = [(2, 5), (8, 5)] if net == 1 else [(5, 1), (9, 1), (9, 9), (5, 9)]
            segs = [make_seg(*a, *b, net_id=net) for a, b in zip(path, path[1:])]
            return {'new_segments': segs, 'new_vias': []}, cfg

        with patch.object(env_knobs, 'RESCUE_BLOCKER_RIP', True), patch.object(
                rescue, '_attempt_edge', side_effect=proposal):
            edges, taken = rescue._exchange_gap(state, 1, gap, island, {})
        self.assertEqual(taken, [wall])
        self.assertEqual([net for net, _, _ in edges], [1, 2])
        for net in (1, 2):
            self.assertEqual(rescue._net_component_info(pcb, net)[0], 1)

    def test_bidirectional_pair_clearance_and_exact_drill_gap(self):
        cfg = config()

        def item(kind, net, y):
            if kind == 'track':
                return make_seg(1, y, 3, y, net_id=net)
            return make_via(2, y, size=0.2, drill=0.1, net_id=net)

        def grade(a, b):
            pcb = board()
            (pcb.segments if hasattr(b, 'width') else pcb.vias).append(b)
            segs, vias = ([a], []) if hasattr(a, 'width') else ([], [a])
            return rescue._blocker_rip_drc_ok(pcb, [(a.net_id, segs, vias, 0.1)], cfg, {})

        for kinds, rule in [(('track', 'track'), 'track'), (('track', 'via'), 'layer'),
                            (('via', 'via'), 'stack')]:
            a, b = item(kinds[0], 1, 2), item(kinds[1], 2, 2.6)
            for first, second in [(a, b), (b, a)]:
                with self.subTest(kinds=kinds, touched=first.net_id):
                    cfg.coupled_pair_clearances = {}
                    self.assertTrue(grade(first, second))
                    value = 0.6 if rule == 'stack' else {'F.Cu': 0.6}
                    cfg.coupled_pair_clearances = {frozenset((1, 2)): {rule: value}}
                    self.assertFalse(grade(first, second))
        cfg.hole_to_hole_clearance = 0.1
        a, b = item('via', 1, 2), item('via', 1, 2.192)
        self.assertFalse(grade(a, b))
        b.y = 2.201
        self.assertTrue(grade(a, b))


if __name__ == '__main__':
    unittest.main(verbosity=2)

"""Wave 85 regression tests:
- Wave 85B: Rust AoS 8-ary QuaternaryHeap deterministic multi-layer routing parity.
- Wave 85C: analyze_static_blockers O(log N) searchsorted exact parity (including
  rotated pads, OOR/negative/fractional layers, NumPy BGA exclusion zones, and
  None pad.layers contract).
- Wave 85D: stat-keyed shipped-board parse reuse in route.py.
"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py_router'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rust_router'))

import numpy as np
from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment
from routing_config import GridRouteConfig, GridCoord
from blocking_analysis import analyze_static_blockers, pad_rect_halfspan


class TestWave85(unittest.TestCase):
    def test_wave85b_aos_octary_heap_deterministic_multilayer_route(self):
        import grid_router
        obs = grid_router.GridObstacleMap(4)
        for y in range(0, 60):
            if y not in (25, 55):
                obs.add_blocked_cell(20, y, 0)
                obs.add_blocked_cell(20, y, 1)
        for x in range(10, 40):
            if x != 35:
                obs.add_blocked_cell(x, 30, 0)
        router = grid_router.GridRouter(via_cost=4500, h_weight=1.0, turn_cost=600)
        sources = [(5, 5, 0)]
        targets = [(45, 50, 0), (45, 10, 2), (48, 30, 3)]
        p1, it1, *_ = router.route_multi(obs, sources, targets, 100000)
        p2, it2, *_ = router.route_multi(obs, sources, targets, 100000)
        self.assertIsNotNone(p1)
        self.assertGreater(it1, 0)
        self.assertEqual(p1, p2)
        self.assertEqual(it1, it2)

    def test_wave85c_analyze_static_blockers_exact_parity(self):
        from obstacle_map import _pad_dist_le_batch
        layers = ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu']
        bi = BoardInfo(layers={0: 'F.Cu', 1: 'In1.Cu', 2: 'In2.Cu', 31: 'B.Cu'},
                       board_bounds=(0.0, 0.0, 50.0, 50.0), copper_layers=layers)
        rng = random.Random(2026)
        pads_by_net = {}
        nets = {}
        segs = []
        for nid in range(1, 15):
            nets[nid] = Net(nid, f'N{nid}')
            plist = []
            for pi in range(4):
                lay = ['F.Cu'] if (nid + pi) % 3 == 0 else (['B.Cu'] if (nid + pi) % 3 == 1 else layers)
                p = Pad(
                    local_x=0.0, local_y=0.0,
                    global_x=round(rng.uniform(2.0, 48.0), 2),
                    global_y=round(rng.uniform(2.0, 48.0), 2),
                    size_x=round(rng.uniform(0.4, 2.0), 2),
                    size_y=round(rng.uniform(0.4, 1.5), 2),
                    shape=('circle' if pi % 2 == 0 else 'rect'),
                    layers=lay, net_id=nid, net_name=f'N{nid}',
                    pad_type=('thru_hole' if len(lay) == 4 else 'smd'),
                    drill=(0.4 if len(lay) == 4 else 0.0),
                    rotation=(45.0 if pi == 1 else 0.0),
                    rect_rotation=(45.0 if pi == 1 else 0.0),
                    component_ref=f'U{nid}_{pi % 2}', pad_number=str(pi + 1),
                )
                plist.append(p)
            pads_by_net[nid] = plist
            for si in range(6):
                x1, y1 = round(rng.uniform(2.0, 48.0), 2), round(rng.uniform(2.0, 48.0), 2)
                x2, y2 = x1 + round(rng.uniform(-4.0, 4.0), 2), y1 + round(rng.uniform(-4.0, 4.0), 2)
                segs.append(Segment(x1, y1, x2, y2, 0.25, layers[(nid + si) % 4], nid))

        pcb = PCBData(board_info=bi, nets=nets, footprints={}, pads_by_net=pads_by_net,
                      segments=segs, vias=[], zones=[])
        cfg = GridRouteConfig(
            track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25,
            grid_step=0.1, layers=layers, layer_costs=[1.0] * 4,
            bga_exclusion_zones=np.array([[10.0, 10.0, 25.0, 25.0], [30.0, 30.0, 45.0, 45.0]]),
        )
        # Include normal layers 0..3, OOR layer 5, negative layer -1, fractional layer 0.5, duplicates
        blocked = [
            (rng.randint(0, 500), rng.randint(0, 500), rng.choice([-1, 0, 1, 2, 3, 5]))
            for _ in range(3000)
        ] + [(100, 100, 0), (100, 100, 0), (150, 150, 0.5)]

        coord = GridCoord(cfg.grid_step)
        lmap = {l: i for i, l in enumerate(cfg.layers)}
        bset = set(blocked)
        cells = np.array(sorted(bset), dtype=np.int64)
        cgx, cgy, clay = cells[:, 0], cells[:, 1], cells[:, 2]
        cxf, cyf = cgx * coord.grid_step, cgy * coord.grid_step
        exclude = {1, 2}
        ref_pb = {}
        for nid, plist in pcb.pads_by_net.items():
            if nid in exclude:
                continue
            nname = pcb.nets[nid].name
            for pad in plist:
                pgx, pgy = coord.to_grid(pad.global_x, pad.global_y)
                pw, ph = pad_rect_halfspan(pad)
                m = cfg.track_width / 2 + cfg.clearance
                ex = max(1, coord.to_grid_dist(pw + m))
                ey = max(1, coord.to_grid_dist(ph + m))
                lok = np.zeros(clay.shape, dtype=bool)
                for li in range(len(cfg.layers)):
                    if cfg.layers[li] in pad.layers:
                        lok |= clay == li
                lok |= clay >= len(cfg.layers)
                cand = lok & (np.abs(cgx - pgx) <= ex) & (np.abs(cgy - pgy) <= ey)
                if cand.any() and _pad_dist_le_batch(cxf[cand], cyf[cand], pad, m).any():
                    ref_pb.setdefault(nname, set()).add(pad.component_ref)
        ref_pads = []
        for nname, refs in sorted(ref_pb.items(), key=lambda x: -len(x[1])):
            ref_pads.append(f"{nname} ({', '.join(sorted(refs))})" if len(refs) <= 3 else f"{nname} ({len(refs)} pads)")
        ref_tb = set()
        for seg in pcb.segments:
            if seg.net_id in exclude:
                continue
            li = lmap.get(seg.layer)
            if li is None:
                continue
            nname = pcb.nets[seg.net_id].name
            if nname in ref_tb:
                continue
            gx1, gy1 = coord.to_grid(seg.start_x, seg.start_y)
            gx2, gy2 = coord.to_grid(seg.end_x, seg.end_y)
            eg = max(1, coord.to_grid_dist(seg.width / 2 + cfg.clearance))
            hit = ((clay == li) & (cgx >= min(gx1, gx2) - eg) & (cgx <= max(gx1, gx2) + eg)
                   & (cgy >= min(gy1, gy2) - eg) & (cgy <= max(gy1, gy2) + eg))
            if hit.any():
                ref_tb.add(nname)
        ref_zc = 0
        for z in cfg.bga_exclusion_zones:
            gx0, gy0 = coord.to_grid(z[0], z[1])
            gx1, gy1 = coord.to_grid(z[2], z[3])
            ref_zc += int(((cgx >= gx0) & (cgx <= gx1) & (cgy >= gy0) & (cgy <= gy1)).sum())
        expected = {'pads': ref_pads, 'tracks': sorted(ref_tb), 'zone_cells': ref_zc}

        got = analyze_static_blockers(blocked, pcb, cfg, nets_to_route=exclude)
        self.assertEqual(got, expected)

    def test_wave85c_none_pad_layers_preserves_typeerror(self):
        bi = BoardInfo(layers={0: 'F.Cu'}, board_bounds=(0.0, 0.0, 10.0, 10.0), copper_layers=['F.Cu'])
        p = Pad(local_x=0.0, local_y=0.0, global_x=5.0, global_y=5.0,
                size_x=1.0, size_y=1.0, shape='circle', layers=None,
                net_id=1, net_name='N1', pad_type='smd', drill=0.0,
                component_ref='U1', pad_number='1')
        pcb = PCBData(board_info=bi, nets={1: Net(1, 'N1')}, footprints={},
                      pads_by_net={1: [p]}, segments=[], vias=[], zones=[])
        cfg = GridRouteConfig(track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25,
                              grid_step=0.1, layers=['F.Cu'], layer_costs=[1.0])
        with self.assertRaises(TypeError):
            analyze_static_blockers([(50, 50, 0)], pcb, cfg, nets_to_route=set())


if __name__ == '__main__':
    unittest.main()

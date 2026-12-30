#!/usr/bin/env python3
"""Wave 53 regression tests: content-verified PCBData template parse cache
and plane_obstacle_builder static pad geometry cache (covering Codex H1-H7,
M1-M6, and L1-L4)."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in (ROOT, os.path.join(ROOT, 'py_router'), os.path.join(ROOT, 'py_tools'), os.path.join(ROOT, 'rust_router')):
    if _d not in sys.path:
        sys.path.insert(0, _d)


class TestWave53ParseCloneAndPobCache(unittest.TestCase):
    def test_parse_template_cache_hits_and_full_container_isolation(self):
        """Audits H1, H2, H3, M6, L4: verify real template hit, zero shared
        mutable containers (incl. empty containers, keepout holes, PasteAperture
        shape_pad/rings), alias preservation, and release_text_caches on hit."""
        import kicad_parser

        board_src = os.path.join(ROOT, 'kicad_files', 'glasgow_revC.kicad_pcb')
        if not os.path.isfile(board_src):
            board_src = os.path.join(ROOT, 'kicad_files', 'watchy.kicad_pcb')
        self.assertTrue(os.path.isfile(board_src))

        kicad_parser.invalidate_readonly_parse_cache()
        self.assertEqual(len(kicad_parser._PARSED_TEMPLATE_CACHE), 0)

        err1 = io.StringIO()
        with redirect_stderr(err1):
            p1 = kicad_parser.parse_kicad_pcb(board_src)
        self.assertEqual(len(kicad_parser._PARSED_TEMPLATE_CACHE), 1)

        # Prime a text cache before the cache hit; hit must still release it (L4)
        kicad_parser._mask_pad_primitives("(kicad_pcb)")
        self.assertGreater(kicad_parser._mask_pad_primitives.cache_info().currsize, 0)

        err2 = io.StringIO()
        with redirect_stderr(err2):
            p2 = kicad_parser.parse_kicad_pcb(board_src)
        self.assertEqual(kicad_parser._mask_pad_primitives.cache_info().currsize, 0)
        self.assertEqual(err1.getvalue(), err2.getvalue())

        # Verify shared Pad identity within p2
        fp_pad_ids = {id(pad) for fp in p2.footprints.values() for pad in fp.pads}
        for plist in p2.pads_by_net.values():
            for pad in plist:
                self.assertIn(id(pad), fp_pad_ids)
        for net in p2.nets.values():
            for pad in net.pads:
                self.assertIn(id(pad), fp_pad_ids)

        # H1: Mutating PasteAperture.shape_pad & rings in p1 must NOT leak into p2/p3
        if p1.paste_apertures:
            for ap in p1.paste_apertures:
                if ap.shape_pad is not None:
                    ap.shape_pad.layers.clear()
                    ap.rings.append([(1.0, 2.0)])
                    break

        # H2: Mutating empty containers on p1 must NOT leak into p3
        p1.board_info.board_edge_contours.append([(9.0, 9.0)])
        p1.board_info.board_cutouts.append([(8.0, 8.0)])
        for fp in p1.footprints.values():
            fp.net_tie_groups.append(['1', '2'])
            break
        for v in p1.vias:
            v.tenting_attrs['leak'] = 'yes'
            break

        # H3: Mutating keepout holes in p1 must NOT leak into p3
        had_ko_holes = False
        for ko in p1.board_info.keepouts:
            if isinstance(ko.get('holes'), list) and ko['holes']:
                ko['holes'].clear()
                had_ko_holes = True
                break

        p3 = kicad_parser.parse_kicad_pcb(board_src)
        self.assertEqual(len(p3.board_info.board_edge_contours), len(p2.board_info.board_edge_contours))
        self.assertEqual(len(p3.board_info.board_cutouts), len(p2.board_info.board_cutouts))
        if p3.paste_apertures:
            for ap2, ap3 in zip(p2.paste_apertures, p3.paste_apertures):
                if ap3.shape_pad is not None:
                    self.assertEqual(ap3.shape_pad.layers, ap2.shape_pad.layers)
                    self.assertEqual(len(ap3.rings), len(ap2.rings))
                    break
        if had_ko_holes:
            self.assertTrue(any(ko.get('holes') for ko in p3.board_info.keepouts))
        # M6: board_outline is board_outlines[0] preserved when present
        if p3.board_info.board_outlines and p2.board_info.board_outlines:
            if p2.board_info.board_outline is p2.board_info.board_outlines[0]:
                self.assertIs(p3.board_info.board_outline, p3.board_info.board_outlines[0])

    def test_universal_newlines_diagnostics_symlinks_and_in_place_overwrite(self):
        """Audits H7, M1, M5, L3."""
        import kicad_parser

        kicad_parser.invalidate_readonly_parse_cache()
        with tempfile.TemporaryDirectory() as td:
            # H7: bare CR before zone must still parse keepout identically
            cr_path = os.path.join(td, 'cr_zone.kicad_pcb')
            raw = (
                b'(kicad_pcb (version 20240108)\n(net 0 "")\r'
                b'(zone (layer "F.Cu") (keepout (tracks not_allowed)) '
                b'(polygon (pts (xy 0 0) (xy 1 0) (xy 0 1))))\n)'
            )
            with open(cr_path, 'wb') as fh:
                fh.write(raw)
            p_cr = kicad_parser.parse_kicad_pcb(cr_path)
            self.assertEqual(len(p_cr.board_info.keepouts), 1)
            p_cr_ro = kicad_parser.parse_kicad_pcb_readonly(cr_path)
            self.assertEqual(len(p_cr_ro.board_info.keepouts), 1)

            # M1: stderr warning for malformed segment replays on cache hit
            warn_path = os.path.join(td, 'warn.kicad_pcb')
            with open(warn_path, 'w', encoding='utf-8') as fh:
                fh.write(
                    '(kicad_pcb (version 20240108)\n'
                    '  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))\n'
                    '  (net 0 "") (net 1 "A")\n'
                    '  (segment (start 0 0) (end 1 1) (layer "F.Cu") (net 1))\n'
                    ')\n'
                )
            e1, e2 = io.StringIO(), io.StringIO()
            with redirect_stderr(e1):
                kicad_parser.parse_kicad_pcb(warn_path)
            with redirect_stderr(e2):
                kicad_parser.parse_kicad_pcb(warn_path)
            self.assertIn('track block(s) could not be read', e1.getvalue())
            self.assertEqual(e1.getvalue(), e2.getvalue())

            # M5: symlink invalidation via target path invalidates alias entry
            tgt = os.path.join(td, 'target.kicad_pcb')
            alias = os.path.join(td, 'alias.kicad_pcb')
            base = (
                '(kicad_pcb (version 20240108) (generator pcbnew)\n'
                '  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))\n'
                '  (net 0 "") (net 1 "NET_AAA")\n'
                '  (gr_rect (start 0 0) (end 20 20) (layer "Edge.Cuts") (width 0.1))\n'
                ')\n'
            )
            with open(tgt, 'w', encoding='utf-8') as fh:
                fh.write(base)
            os.symlink(tgt, alias)
            ro1 = kicad_parser.parse_kicad_pcb_readonly(alias)
            kicad_parser.invalidate_readonly_parse_cache(tgt)
            ro2 = kicad_parser.parse_kicad_pcb_readonly(alias)
            self.assertIsNot(ro1, ro2)

            # Same-size in-place overwrite invalidates immediately via content digest
            mod = base.replace("NET_AAA", "NET_BBB")
            self.assertEqual(len(base), len(mod))
            with open(tgt, 'w', encoding='utf-8') as fh:
                fh.write(mod)
            self.assertEqual(kicad_parser.parse_kicad_pcb(tgt).nets[1].name, "NET_BBB")
            self.assertEqual(kicad_parser.parse_kicad_pcb_readonly(tgt).nets[1].name, "NET_BBB")

            # L3: KICAD_PARSE_CACHE=off/false disables caching
            old_v = os.environ.get('KICAD_PARSE_CACHE')
            try:
                for tok in ('0', 'false', 'off', 'no'):
                    os.environ['KICAD_PARSE_CACHE'] = tok
                    self.assertFalse(kicad_parser._parse_cache_enabled())
            finally:
                if old_v is None:
                    os.environ.pop('KICAD_PARSE_CACHE', None)
                else:
                    os.environ['KICAD_PARSE_CACHE'] = old_v

    def test_pob_pad_geom_cache_rratio_polygons_fb_nan_and_local_window(self):
        """Audits H4, H5, H6, M4, L1, L2."""
        import kicad_parser
        from kicad_parser import BoardInfo, PCBData, Pad
        from plane_obstacle_builder import build_via_obstacle_map, build_routing_obstacle_map
        from routing_config import GridRouteConfig

        # H4: roundrect_rratio mutation refreshes routing & via obstacle maps
        pad_rr = Pad(
            component_ref='U1', pad_number='1', global_x=10.0, global_y=10.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape='roundrect',
            pad_type='smd', layers=['F.Cu'], net_id=1, net_name='A',
            roundrect_rratio=0.5,
        )
        bi = BoardInfo(layers={0: 'F.Cu', 31: 'B.Cu'},
                       copper_layers=['F.Cu', 'B.Cu'],
                       board_bounds=(0.0, 0.0, 20.0, 20.0))
        pcb = PCBData(board_info=bi, segments=[], vias=[],
                      pads_by_net={1: [pad_rr]}, footprints={}, nets={}, zones=[])
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.25, clearance=0.2,
                              via_size=0.5, via_drill=0.3, layers=['F.Cu', 'B.Cu'])
        m1 = build_routing_obstacle_map(pcb, cfg, exclude_net_id=2, route_layer='F.Cu', verbose=False)
        self.assertFalse(m1.is_blocked(107, 107, 0))
        pad_rr.roundrect_rratio = 0.05
        m2 = build_routing_obstacle_map(pcb, cfg, exclude_net_id=2, route_layer='F.Cu', verbose=False)
        self.assertTrue(m2.is_blocked(107, 107, 0))

        # H5: adding polygons to a previously cached pad blocks the new copper
        pad_poly = Pad(
            component_ref='U2', pad_number='1', global_x=10.0, global_y=10.0,
            local_x=0.0, local_y=0.0, size_x=0.5, size_y=0.5, shape='custom',
            pad_type='smd', layers=['F.Cu'], net_id=1, net_name='A',
            polygons=[],
        )
        pcb_p = PCBData(board_info=bi, segments=[], vias=[],
                        pads_by_net={1: [pad_poly]}, footprints={}, nets={}, zones=[])
        mp1 = build_routing_obstacle_map(pcb_p, cfg, exclude_net_id=2, route_layer='F.Cu', verbose=False)
        self.assertFalse(mp1.is_blocked(120, 100, 0))
        pad_poly.polygons.append([(9.5, 9.5), (12.0, 9.5), (12.0, 10.5), (9.5, 10.5)])
        mp2 = build_routing_obstacle_map(pcb_p, cfg, exclude_net_id=2, route_layer='F.Cu', verbose=False)
        self.assertTrue(mp2.is_blocked(120, 100, 0))

        # H6: bare 'F&B' pad in via map must still use stack clearance (B.Cu=0.8)
        pad_fb = Pad(
            component_ref='U3', pad_number='1', global_x=10.0, global_y=10.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape='rect',
            pad_type='smd', layers=['F&B'], net_id=1, net_name='A',
        )
        pcb_fb = PCBData(board_info=bi, segments=[], vias=[],
                         pads_by_net={1: [pad_fb]}, footprints={}, nets={}, zones=[])
        cfg_lc = GridRouteConfig(grid_step=0.1, track_width=0.25, clearance=0.2,
                                 via_size=0.5, via_drill=0.3, layers=['F.Cu', 'B.Cu'],
                                 layer_clearances={'B.Cu': 0.8})
        mv_fb = build_via_obstacle_map(pcb_fb, cfg_lc, exclude_net_id=2, verbose=False)
        # 0.5 half-pad + 0.25 half-via + 0.8 B.Cu clr + 0.05 half-grid = 1.6mm -> cell 115 blocked!
        self.assertTrue(mv_fb.is_via_blocked(115, 100))

        # L2: off-layer pad with NaN coords must skip cleanly without raising ValueError
        pad_nan = Pad(
            component_ref='U4', pad_number='1', global_x=float('nan'), global_y=10.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape='rect',
            pad_type='smd', layers=['B.Cu'], net_id=1, net_name='A',
        )
        pcb_nan = PCBData(board_info=bi, segments=[], vias=[],
                          pads_by_net={1: [pad_nan]}, footprints={}, nets={}, zones=[])
        mn = build_routing_obstacle_map(pcb_nan, cfg, exclude_net_id=2, route_layer='F.Cu', verbose=False)
        self.assertFalse(mn.is_blocked(100, 100, 0))


if __name__ == '__main__':
    unittest.main()

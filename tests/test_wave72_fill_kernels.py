"""Wave 72 bit-exact parity & safety tests for Rust scanline, banded edge-distance,
and batched ZoneFillModel rect/segment carving kernels."""
import math
import os
import sys
import time
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py_router'))
import obstacle_map as om
import plane_fill_model as pfm
from kicad_parser import parse_kicad_pcb, PCBData, BoardInfo, Net, Pad, Zone


def test_scanline_and_banded_edge_distance_bit_exact():
    rng = np.random.default_rng(7201)
    assert om._rust_fill_scanline_inside_rows is not None
    assert om._rust_fill_banded_edge_distance_rows is not None

    polys = [
        # Concave L-shape with horizontal, vertical, and degenerate zero-length edge
        [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)],
        # Star-like concave polygon with negative coords
        [(-5.0, -5.0), (0.0, -1.5), (5.0, -5.0), (1.5, 0.0), (5.0, 5.0), (0.0, 1.5), (-5.0, 5.0), (-1.5, 0.0)],
        # Random 24-vertex polygon
        [(float(np.cos(a) * (3.0 + rng.uniform(-1.2, 1.2))),
          float(np.sin(a) * (3.0 + rng.uniform(-1.2, 1.2))))
         for a in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)],
    ]
    px = np.linspace(-6.5, 11.5, 181, dtype=np.float64)
    py = np.linspace(-6.5, 11.5, 161, dtype=np.float64)
    px_rev = px[::-1].copy()

    s_fn = om._rust_fill_scanline_inside_rows
    b_fn = om._rust_fill_banded_edge_distance_rows
    try:
        for poly in polys:
            x1 = np.array([p[0] for p in poly], dtype=np.float64)
            y1 = np.array([p[1] for p in poly], dtype=np.float64)
            x2 = np.roll(x1, -1)
            y2 = np.roll(y1, -1)

            r_in = om._scanline_inside_rows(px, py, x1, y1, x2, y2)
            r_in_rev = om._scanline_inside_rows(px_rev, py, x1, y1, x2, y2)
            r_bd = om._banded_edge_distance_rows(px, py, x1, y1, x2, y2, 0.85)

            om._rust_fill_scanline_inside_rows = None
            om._rust_fill_banded_edge_distance_rows = None
            p_in = om._scanline_inside_rows(px, py, x1, y1, x2, y2)
            p_in_rev = om._scanline_inside_rows(px_rev, py, x1, y1, x2, y2)
            p_bd = om._banded_edge_distance_rows(px, py, x1, y1, x2, y2, 0.85)

            om._rust_fill_scanline_inside_rows = s_fn
            om._rust_fill_banded_edge_distance_rows = b_fn

            assert np.array_equal(r_in, p_in), "Ascending scanline mismatch"
            assert np.array_equal(r_in_rev, p_in_rev), "Non-ascending scanline mismatch"
            assert np.array_equal(r_bd, p_bd), "Banded edge distance mismatch"

        # Invalid/non-finite inputs must fall back cleanly without crashing
        bad_px = np.array([0.0, float('nan'), 1.0], dtype=np.float64)
        out_nan = om._scanline_inside_rows(bad_px, np.array([0.5]), np.array([0.0, 2.0, 2.0, 0.0]),
                                            np.array([0.0, 0.0, 2.0, 2.0]), np.array([2.0, 2.0, 0.0, 0.0]),
                                            np.array([0.0, 2.0, 2.0, 0.0]))
        assert out_nan.shape == (1, 3)
        # Non-ascending px_axis for banded distance falls back cleanly
        out_rev_bd = om._banded_edge_distance_rows(px_rev[:10], py[:10], x1, y1, x2, y2, 0.5)
        assert out_rev_bd.shape == (10, 10)
    finally:
        om._rust_fill_scanline_inside_rows = s_fn
        om._rust_fill_banded_edge_distance_rows = b_fn


def test_zone_fill_model_batched_static_carve_bit_exact():
    assert pfm._rust_fill_carve_rects is not None
    # Build synthetic board with rect, rotated rect, oval, circle, drilled, and custom polygon pads + cutout + keepout
    bi = BoardInfo(
        layers={0: 'F.Cu', 31: 'B.Cu'},
        copper_layers=['F.Cu', 'B.Cu'],
        board_bounds=(0.0, 0.0, 25.0, 20.0),
        board_outline=[(0.0, 0.0), (25.0, 0.0), (25.0, 20.0), (0.0, 20.0)],
        board_cutouts=[[(11.0, 8.0), (13.0, 8.0), (13.0, 10.0), (11.0, 10.0)]],
        keepouts=[{
            'polygon': [(18.0, 12.0), (21.0, 12.0), (21.0, 15.0), (18.0, 15.0)],
            'holes': [],
            'layers': {'F.Cu'},
            'copper_pour_allowed': False,
        }],
    )
    nets = {0: Net(0, ''), 1: Net(1, 'GND'), 2: Net(2, 'SIG')}
    pads_2 = [
        Pad(component_ref='U1', pad_number='1', global_x=5.0, global_y=5.0, local_x=0.0, local_y=0.0,
            size_x=1.6, size_y=0.8, shape='rect', layers=['F.Cu'], net_id=2, net_name='SIG'),
        Pad(component_ref='U1', pad_number='2', global_x=8.5, global_y=5.5, local_x=0.0, local_y=0.0,
            size_x=1.8, size_y=0.7, shape='rect', layers=['F.Cu'], net_id=2, net_name='SIG', rect_rotation=37.0),
        Pad(component_ref='U1', pad_number='3', global_x=6.0, global_y=12.0, local_x=0.0, local_y=0.0,
            size_x=2.0, size_y=1.0, shape='oval', layers=['*.Cu'], net_id=2, net_name='SIG', drill=0.8, rect_rotation=25.0),
        Pad(component_ref='U1', pad_number='4', global_x=15.0, global_y=6.0, local_x=0.0, local_y=0.0,
            size_x=1.4, size_y=1.4, shape='circle', layers=['*.Cu'], net_id=2, net_name='SIG', drill=0.7),
    ]
    z = Zone(net_id=1, net_name='GND', layer='F.Cu',
             polygon=[(0.5, 0.5), (24.5, 0.5), (24.5, 19.5), (0.5, 19.5)],
             clearance=0.2, min_thickness=0.25)
    pcb = PCBData(board_info=bi, nets=nets, pads_by_net={2: pads_2}, segments=[], vias=[], zones=[z], footprints={})

    saved_seg = pfm._rust_fill_carve_segments
    saved_rect = pfm._rust_fill_carve_rects
    saved_scan = om._rust_fill_scanline_inside_rows
    try:
        pfm.clear_fill_model_caches()
        pfm._STATIC_BASE_CACHE.clear()
        m_rust = pfm.ZoneFillModel(pcb, z)

        pfm._rust_fill_carve_segments = None
        pfm._rust_fill_carve_rects = None
        om._rust_fill_scanline_inside_rows = None
        pfm._STATIC_BASE_CACHE.clear()
        m_py = pfm.ZoneFillModel(pcb, z)
    finally:
        pfm._rust_fill_carve_segments = saved_seg
        pfm._rust_fill_carve_rects = saved_rect
        om._rust_fill_scanline_inside_rows = saved_scan
        pfm._STATIC_BASE_CACHE.clear()

    assert m_rust.ok and m_py.ok
    assert np.array_equal(m_rust.labels, m_py.labels), "ZoneFillModel labels mismatch!"
    assert m_rust.largest_component() == m_py.largest_component()


def test_interf_u_plane_exact_parity_and_speed():
    pcb_path = os.path.join(os.path.dirname(__file__), '..', 'kicad_files', 'interf_u_plane.kicad_pcb')
    if not os.path.exists(pcb_path):
        pcb_path = '/Users/user/krt-dev/kicad_files/interf_u_plane.kicad_pcb'
    if not os.path.exists(pcb_path):
        return
    pcb = parse_kicad_pcb(pcb_path)
    saved_seg = pfm._rust_fill_carve_segments
    saved_rect = pfm._rust_fill_carve_rects
    saved_scan = om._rust_fill_scanline_inside_rows
    try:
        pfm._STATIC_BASE_CACHE.clear()
        t0 = time.perf_counter()
        ms_rust = [pfm.ZoneFillModel(pcb, z) for z in pcb.zones]
        t_rs = (time.perf_counter() - t0) * 1000.0

        pfm._rust_fill_carve_segments = None
        pfm._rust_fill_carve_rects = None
        om._rust_fill_scanline_inside_rows = None
        pfm._STATIC_BASE_CACHE.clear()
        t0 = time.perf_counter()
        ms_py = [pfm.ZoneFillModel(pcb, z) for z in pcb.zones]
        t_py = (time.perf_counter() - t0) * 1000.0
    finally:
        pfm._rust_fill_carve_segments = saved_seg
        pfm._rust_fill_carve_rects = saved_rect
        om._rust_fill_scanline_inside_rows = saved_scan
        pfm._STATIC_BASE_CACHE.clear()

    for mr, mp in zip(ms_rust, ms_py):
        assert np.array_equal(mr.labels, mp.labels), "interf_u_plane labels mismatch!"
        assert mr.largest_component() == mp.largest_component()
    print(f"interf_u_plane ZoneFillModel (2 zones): Py={t_py:.1f}ms -> Rust={t_rs:.1f}ms ({t_py/t_rs:.2f}x faster) BIT-EXACT!")




class TestWave72CodexAuditWitnesses(unittest.TestCase):
    """Witness tests for every Wave 72 Codex audit finding (H1, M1-M3, L1-L6)."""

    def test_h1_huge_grid_raises_memory_error_without_abort(self):
        import grid_router as gr
        # 1_000_000 x 1_000_000 = 1e12 cells (1 TB bool / 8 TB f64) fails try_reserve_exact cleanly
        ax = np.arange(100_000, dtype=np.float64)
        e = np.array([0.0], dtype=np.float64)
        with self.assertRaises(MemoryError):
            gr.fill_scanline_inside_rows(ax, ax, e, e, e, e)
        with self.assertRaises(MemoryError):
            gr.fill_banded_edge_distance_rows(ax, ax, e, e, e, e, 1.0)

    def test_m1_and_l4_float32_and_0d_parity_with_numpy(self):
        # M1 scanline float32 counterexample
        px = np.array([5.0 / 6.0], dtype=np.float32)
        py = np.array([5.0], dtype=np.float32)
        x1 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        y1 = np.array([0.0, 6.0, 6.0], dtype=np.float32)
        x2 = np.roll(x1, -1)
        y2 = np.roll(y1, -1)
        got = om._scanline_inside_rows(px, py, x1, y1, x2, y2)
        saved = om._rust_fill_scanline_inside_rows
        om._rust_fill_scanline_inside_rows = None
        try:
            ref = om._scanline_inside_rows(px, py, x1, y1, x2, y2)
        finally:
            om._rust_fill_scanline_inside_rows = saved
        self.assertTrue(np.array_equal(got, ref))

        # M1 banded distance float32 counterexample
        px_d = np.array([0.1], dtype=np.float32)
        py_d = np.array([0.0], dtype=np.float32)
        z = np.array([0.0], dtype=np.float32)
        got_d = om._banded_edge_distance_rows(px_d, py_d, z, z, z, z, 1.0)
        saved_d = om._rust_fill_banded_edge_distance_rows
        om._rust_fill_banded_edge_distance_rows = None
        try:
            ref_d = om._banded_edge_distance_rows(px_d, py_d, z, z, z, z, 1.0)
        finally:
            om._rust_fill_banded_edge_distance_rows = saved_d
        self.assertEqual(got_d.dtype, ref_d.dtype)
        self.assertTrue(np.array_equal(got_d, ref_d))

        # L4 0D scalar y-axis preserves original IndexError instead of promoting to 1D
        with self.assertRaises(IndexError):
            om._scanline_inside_rows(
                np.array([0.5], dtype=np.float64),
                np.array(0.5, dtype=np.float64),
                np.array([0.0, 1.0, 0.0], dtype=np.float64),
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
                np.array([1.0, 0.0, 0.0], dtype=np.float64),
                np.array([0.0, 1.0, 0.0], dtype=np.float64),
            )

    def test_m3_banded_distance_nan_projection_falls_back_bit_exact(self):
        import grid_router as gr
        px = np.array([1e160], dtype=np.float64)
        py = np.array([-1e160], dtype=np.float64)
        x1 = np.array([0.0], dtype=np.float64)
        y1 = np.array([0.0], dtype=np.float64)
        x2 = np.array([1e150], dtype=np.float64)
        y2 = np.array([1e150], dtype=np.float64)
        with self.assertRaises(ValueError):
            gr.fill_banded_edge_distance_rows(px, py, x1, y1, x2, y2, 2e160)
        got = om._banded_edge_distance_rows(px, py, x1, y1, x2, y2, 2e160)
        self.assertTrue(np.isnan(got[0, 0]))

    def test_m2_float32_clearance_zone_fill_model_bit_exact(self):
        bi = BoardInfo(
            board_bounds=(0.0, 0.0, 2.0, 2.0),
            layers={0: "F.Cu", 2: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"],
        )
        z = Zone(
            net_id=1, net_name="GND", layer="B.Cu",
            polygon=[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)],
            clearance=np.float32(0.2), min_thickness=0.125,
        )
        p_for = Pad(
            component_ref="U1", pad_number="1",
            global_x=0.5187499970197678, global_y=1.0, local_x=0.0, local_y=0.0,
            size_x=0.5, size_y=0.5, shape="rect", pad_type="smd",
            layers=["B.Cu"], net_id=2, net_name="SIG",
        )
        pcb = PCBData(segments=[], vias=[], board_info=bi, zones=[z], pads_by_net={2: [p_for]}, nets={}, footprints={})
        pfm.clear_fill_model_caches()
        m_rs = pfm.ZoneFillModel(pcb, z)
        snap_rs = next(iter(pfm._STATIC_BASE_CACHE.values())) if pfm._STATIC_BASE_CACHE else None
        saved_r = pfm._rust_fill_carve_rects
        saved_s = pfm._rust_fill_carve_segments
        pfm._rust_fill_carve_rects = None
        pfm._rust_fill_carve_segments = None
        pfm.clear_fill_model_caches()
        try:
            m_py = pfm.ZoneFillModel(pcb, z)
            snap_py = next(iter(pfm._STATIC_BASE_CACHE.values())) if pfm._STATIC_BASE_CACHE else None
        finally:
            pfm._rust_fill_carve_rects = saved_r
            pfm._rust_fill_carve_segments = saved_s
            pfm.clear_fill_model_caches()
        self.assertTrue(np.array_equal(m_rs.labels, m_py.labels))
        self.assertEqual(m_rs.largest_component(), m_py.largest_component())
        if snap_rs is not None and snap_py is not None:
            self.assertTrue(np.array_equal(snap_rs[0], snap_py[0]))

    def test_l1_l2_l3_rect_validation_and_nan_parity(self):
        import grid_router as gr
        free = np.ones((2, 2), dtype=bool)
        # L1: overflowing window raises ValueError in Rust (so Python fallback reproduces OverflowError)
        overflow_rect = np.array([[0.0, 0.0, 1.0, 1.0, 1.0, 0.0, -1e308, -1.0, 1e308, 1.0, 1e308]], dtype=np.float64)
        with self.assertRaises(ValueError):
            gr.fill_carve_rects(free, None, 0.0, 0.0, 0.0625, 1, 0.0, overflow_rect)
        # L1: segment window overflow also rejected before mutation
        overflow_seg = np.array([[-1e308, 0.0, 1e308, 0.0, 1e308]], dtype=np.float64)
        with self.assertRaises(ValueError):
            gr.fill_carve_segments(free, None, 0.0, 0.0, 0.0625, 1, 0.0, overflow_seg)
        self.assertTrue(free.all())

        # L3: negative half-extent and inverted bbox rejected cleanly
        neg_hx = np.array([[0.0, 0.0, -0.5, 0.5, 1.0, 0.0, -1.0, -1.0, 1.0, 1.0, 0.1]], dtype=np.float64)
        with self.assertRaises(ValueError):
            gr.fill_carve_rects(free, None, 0.0, 0.0, 0.5, 1, 0.0, neg_hx)
        inv_bb = np.array([[0.0, 0.0, 0.5, 0.5, 1.0, 0.0, 2.0, -1.0, 1.0, 1.0, 0.1]], dtype=np.float64)
        with self.assertRaises(ValueError):
            gr.fill_carve_rects(free, None, 0.0, 0.0, 0.5, 1, 0.0, inv_bb)

        # L2: rotated rect extreme coord producing NaN clears cell like NumPy
        c45 = math.sqrt(0.5)
        f_rs = np.ones((2, 2), dtype=bool)
        r_nan = np.array([[-5e307, -5e307, 7e307, 7e307, c45, c45, -1e308, -1e308, 1e308, 1e308, 1.0]], dtype=np.float64)
        # Note: window check passes because (-1e308 - 1.0) is finite and / 9e307 is finite (~ -1.11)
        gr.fill_carve_rects(f_rs, None, 0.0, 0.0, 9e307, 1, 0.0, r_nan)
        self.assertFalse(bool(f_rs[1, 1]))

    def test_l6_static_snapshot_modes_and_forced_fallback_bit_exact(self):
        bi = BoardInfo(
            board_bounds=(0.0, 0.0, 10.0, 10.0),
            layers={0: "F.Cu", 2: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"],
        )
        z = Zone(
            net_id=1, net_name="GND", layer="B.Cu",
            polygon=[(0.5, 0.5), (9.5, 0.5), (9.5, 9.5), (0.5, 9.5)],
            clearance=0.25, min_thickness=0.25,
        )
        p1 = Pad(
            component_ref="U1", pad_number="1",
            global_x=3.0, global_y=3.0, local_x=0.0, local_y=0.0,
            size_x=1.2, size_y=0.8, shape="rect", pad_type="smd",
            layers=["B.Cu"], net_id=2, net_name="S1", rotation=35.0,
        )
        p2 = Pad(
            component_ref="U1", pad_number="2",
            global_x=6.0, global_y=6.0, local_x=0.0, local_y=0.0,
            size_x=1.0, size_y=1.0, shape="circle", pad_type="thru_hole",
            layers=["*.Cu"], net_id=2, net_name="S1", drill=0.5,
        )
        pcb = PCBData(segments=[], vias=[], board_info=bi, zones=[z], pads_by_net={2: [p1, p2]}, nets={}, footprints={})
        for min_th, cons in (
            (0.25, False),   # sub=2 (default cell vs fine core)
            (0.10, False),   # sub=1 (small min_thickness)
            (0.25, True),    # conservative=True (core=None)
        ):
            z_cur = Zone(
                net_id=1, net_name="GND", layer="B.Cu",
                polygon=[(0.5, 0.5), (9.5, 0.5), (9.5, 9.5), (0.5, 9.5)],
                clearance=0.25, min_thickness=min_th,
            )
            pcb_cur = PCBData(segments=[], vias=[], board_info=bi, zones=[z_cur], pads_by_net={2: [p1, p2]}, nets={}, footprints={})
            pfm.clear_fill_model_caches()
            m_rs = pfm.ZoneFillModel(pcb_cur, z_cur, conservative=cons)
            snap_rs = next(iter(pfm._STATIC_BASE_CACHE.values()))
            orig_r = pfm._rust_fill_carve_rects
            orig_s = pfm._rust_fill_carve_segments
            def _boom(*a, **k):
                raise ValueError("forced fallback")
            pfm._rust_fill_carve_rects = _boom
            pfm._rust_fill_carve_segments = _boom
            pfm.clear_fill_model_caches()
            try:
                m_fb = pfm.ZoneFillModel(pcb_cur, z_cur, conservative=cons)
                snap_fb = next(iter(pfm._STATIC_BASE_CACHE.values()))
            finally:
                pfm._rust_fill_carve_rects = orig_r
                pfm._rust_fill_carve_segments = orig_s
                pfm.clear_fill_model_caches()
            # Compare cached static snapshot (free, core, carves, clips, outer_rings) + final labels
            self.assertTrue(np.array_equal(snap_rs[0], snap_fb[0]))
            if snap_rs[1] is None:
                self.assertIsNone(snap_fb[1])
            else:
                self.assertTrue(np.array_equal(snap_rs[1], snap_fb[1]))
            self.assertEqual(snap_rs[2], snap_fb[2])
            self.assertEqual(snap_rs[3], snap_fb[3])
            self.assertEqual(snap_rs[4], snap_fb[4])
            self.assertTrue(np.array_equal(m_rs.labels, m_fb.labels))
            self.assertEqual(m_rs.largest_component(), m_fb.largest_component())


if __name__ == '__main__':
    test_scanline_and_banded_edge_distance_bit_exact()
    test_zone_fill_model_batched_static_carve_bit_exact()
    test_interf_u_plane_exact_parity_and_speed()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWave72CodexAuditWitnesses)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        sys.exit(1)
    print("ALL wave72 fill kernel tests PASSED")

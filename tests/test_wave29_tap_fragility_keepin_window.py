"""Wave 29 parity, edge-case, and regression tests:
- 29A: _tap_spatial_index incremental _SplitSegBuckets copy-on-write update
- 29B: erode_depth_rs & carve_fragility_window_rs bit-exact parity + strided/fallback cases
- 29C: net_keepouts._spans_for keep-in parent-span slicing (overlap, straddle, disjoint, multi-poly)
- 29D: fast_window_value_digest deep DRU ASTs (depth ~100..200) & >256/cycle safety
- 29E: si_enforce._dynamic_ref_slot_field_pfs direct rasterization + gruns_cache parity
"""

import os
import sys
from types import SimpleNamespace
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(_ROOT, "py_router"), os.path.join(_ROOT, "rust_router")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import grid_router
from kicad_parser import BoardInfo, Net, PCBData, Segment, Via, Zone
from routing_config import GridCoord, GridRouteConfig


# ---------------------------------------------------------------------------
# 29A: _tap_spatial_index incremental _SplitSegBuckets
# ---------------------------------------------------------------------------

def _make_seg(sx, sy, ex, ey, w=0.2, layer="F.Cu", net_id=1, graphic=False, graphic_ring=None):
    s = Segment(start_x=sx, start_y=sy, end_x=ex, end_y=ey, width=w, layer=layer, net_id=net_id)
    if graphic:
        s.graphic = True
    if graphic_ring is not None:
        s.graphic_ring = graphic_ring
    return s


def test_wave29a_incremental_split_seg_buckets_parity_and_cow():
    import plane_pad_tap as ppt

    art1 = _make_seg(0.0, 0.0, 2.0, 0.0, w=0.2, net_id=0, graphic=True)
    art2 = _make_seg(2.0, 0.0, 2.0, 2.0, w=0.2, net_id=0, graphic=True)
    s1 = _make_seg(0.5, 0.5, 1.5, 0.5, net_id=1)
    s2 = _make_seg(5.0, 5.0, 6.0, 5.0, net_id=2)

    pcb = PCBData(
        segments=[art1, s1, art2, s2],
        vias=[],
        pads_by_net={}, footprints={},
        nets={1: Net(1, "N1"), 2: Net(2, "N2")},
        board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 20.0, 20.0)),
    )

    seg_b0, _, _ = ppt._tap_spatial_index(pcb)
    assert isinstance(seg_b0, ppt._SplitSegBuckets)
    # Snapshot bucket before append to verify copy-on-write safety
    cell_00 = (0, 0)
    snap_before = list(seg_b0.get(cell_00))
    assert art1 in snap_before and s1 in snap_before

    # Append non-graphic segments -> must take incremental _SplitSegBuckets fast path
    s3 = _make_seg(0.2, 0.2, 0.8, 0.8, net_id=1)
    s4 = _make_seg(1.0, 1.0, 3.0, 1.0, net_id=2)
    pcb.segments.extend([s3, s4])
    seg_b1, _, _ = ppt._tap_spatial_index(pcb)
    assert isinstance(seg_b1, ppt._SplitSegBuckets)
    assert seg_b1.art is seg_b0.art  # art buckets reused without rebuild!
    # Old bucket snapshot was NOT mutated in place
    assert list(seg_b0.get(cell_00)) == snap_before

    # Compare every cell against a clean full build
    ref_seg_b, _, _ = ppt._build_tap_spatial_index(pcb)
    all_keys = set(seg_b1.art.keys()) | set(seg_b1.rest.keys()) | set(ref_seg_b.art.keys()) | set(ref_seg_b.rest.keys())
    for k in all_keys:
        assert seg_b1.get(k) == ref_seg_b.get(k), f"mismatch at cell {k}"

    # Appending a new graphic segment -> triggers full rebuild, still exact
    art3 = _make_seg(0.1, 0.1, 0.9, 0.1, net_id=0, graphic=True)
    pcb.segments.append(art3)
    seg_b2, _, _ = ppt._tap_spatial_index(pcb)
    ref_seg_b2, _, _ = ppt._build_tap_spatial_index(pcb)
    for k in set(seg_b2.art.keys()) | set(seg_b2.rest.keys()):
        assert seg_b2.get(k) == ref_seg_b2.get(k)

    # Ripping a segment from the middle -> triggers full rebuild, still exact
    pcb.segments.pop(1)
    seg_b3, _, _ = ppt._tap_spatial_index(pcb)
    ref_seg_b3, _, _ = ppt._build_tap_spatial_index(pcb)
    for k in set(seg_b3.art.keys()) | set(seg_b3.rest.keys()) | set(ref_seg_b3.art.keys()) | set(ref_seg_b3.rest.keys()):
        assert seg_b3.get(k) == ref_seg_b3.get(k)


# ---------------------------------------------------------------------------
# 29B: erode_depth_rs & carve_fragility_window_rs
# ---------------------------------------------------------------------------

def _erode_depth_py_ref(mask: np.ndarray, depth: int) -> np.ndarray:
    dist = np.zeros(mask.shape, dtype=np.int16)
    cur = mask.copy()
    for d in range(1, depth + 1):
        inner = cur.copy()
        inner[1:, :] &= cur[:-1, :]
        inner[:-1, :] &= cur[1:, :]
        inner[:, 1:] &= cur[:, :-1]
        inner[:, :-1] &= cur[:, 1:]
        band = cur & ~inner
        dist[band] = d
        cur = inner
        if not cur.any():
            break
    return dist


def test_wave29b_erode_depth_rs_parity_and_strided():
    import plane_fragility as pf

    rng = np.random.default_rng(2901)
    for shape in [(0, 0), (1, 1), (1, 65), (65, 1), (17, 63), (19, 64), (21, 65), (27, 129)]:
        mask = rng.random(shape) < 0.80
        for depth in (-1, 0, 1, 5, 20):
            got = pf._erode_depth(mask, depth)
            exp = _erode_depth_py_ref(mask, depth)
            assert got.dtype == np.int16
            np.testing.assert_array_equal(got, exp)

    # Non-contiguous 2D slice & negative-stride view
    big = rng.random((90, 160)) < 0.82
    for view in (big[5:73, 11:145], big[5:73:2, 11:145:3], big[::-1, ::-1], np.asfortranarray(big[:40, :70])):
        got = pf._erode_depth(view, 12)
        exp = _erode_depth_py_ref(view, 12)
        np.testing.assert_array_equal(got, exp)


def test_wave29b_carve_fragility_window_rs_parity():
    import plane_fragility as pf

    rng = np.random.default_rng(2902)
    H, W = 120, 150
    orig = rng.random((H, W)) < 0.90
    coord = GridCoord(0.1)
    gx0, gy0 = 100, 200
    segs = [
        _make_seg(10.5, 20.5, 18.7, 27.3, w=0.25, layer="In1.Cu", net_id=2),
        _make_seg(12.0, 22.0, 12.0, 22.0, w=0.15, layer="In1.Cu", net_id=3),  # zero-len
        _make_seg(9.0, 24.0, 26.0, 24.0, w=0.50, layer="In1.Cu", net_id=4),   # border clip
        _make_seg(11.0, 21.0, 15.0, 25.0, w=0.30, layer="In1.Cu", net_id=1),  # same net -> skip
        _make_seg(11.0, 21.0, 15.0, 25.0, w=0.30, layer="F.Cu", net_id=5),    # wrong layer -> skip if layer_segs=None
        _make_seg(50.0, 50.0, 60.0, 60.0, w=0.30, layer="In1.Cu", net_id=6),  # outside bbox
    ]
    vias = [
        Via(x=13.25, y=23.75, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=2),
        Via(x=14.0, y=25.0, size=0.60, drill=0.30, layers=["F.Cu", "B.Cu"], net_id=1),  # same net
        Via(x=10.0, y=20.0, size=0.80, drill=0.40, layers=["F.Cu", "B.Cu"], net_id=7),  # corner clip
        Via(x=99.0, y=99.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=8),  # outside
    ]
    pcb = PCBData(board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "In1.Cu", "B.Cu"]), segments=segs, vias=vias, pads_by_net={}, footprints={}, nets={})

    for layer_segs_mode in (None, [s for s in segs if s.layer == "In1.Cu"]):
        for (wj0, wj1, wi0, wi1) in [(0, H, 0, W), (10, 95, 15, 130), (0, 0, 0, 10)]:
            st_rs = pf._PourState(1, "In1.Cu", 1, gx0, gy0, orig.copy(), np.zeros((H, W), dtype=np.int16), None)
            st_py = pf._PourState(1, "In1.Cu", 1, gx0, gy0, orig.copy(), np.zeros((H, W), dtype=np.int16), None)
            ff_rs = pf.FragilityField([st_rs], coord, 10, 1000, 0.25, {})
            ff_py = pf.FragilityField([st_py], coord, 10, 1000, 0.25, {})

            ff_rs._carve_window(st_rs, pcb, wj0, wj1, wi0, wi1, layer_segs=layer_segs_mode, cand_vias=vias)

            saved = pf._carve_fragility_window_rs
            try:
                pf._carve_fragility_window_rs = None
                ff_py._carve_window(st_py, pcb, wj0, wj1, wi0, wi1, layer_segs=layer_segs_mode, cand_vias=vias)
            finally:
                pf._carve_fragility_window_rs = saved

            np.testing.assert_array_equal(st_rs.mask, st_py.mask)


# ---------------------------------------------------------------------------
# 29C: net_keepouts._spans_for keep-in parent-span slicing
# ---------------------------------------------------------------------------

def test_wave29c_keepin_parent_span_slicing_parity():
    import net_keepouts as nk

    cfg = GridRouteConfig(
        grid_step=0.2,
        track_width=0.2,
        clearance=0.2,
        via_size=0.45,
        via_drill=0.25,
        layers=["F.Cu", "B.Cu"],
    )
    ko_ki = {
        "polygon": [(10.0, 10.0), (20.0, 10.0), (20.0, 20.0), (10.0, 20.0)],
        "holes": [[(13.0, 13.0), (16.0, 13.0), (16.0, 16.0), (13.0, 16.0)]],
        "keep_in": True,
        "tracks_allowed": False,
        "vias_allowed": False,
        "layers": {"F.Cu", "B.Cu"},
        "rule": "test_ki",
    }
    ko_reg = {
        "polygon": [(11.0, 11.0), (12.5, 11.0), (12.5, 12.5), (11.0, 12.5)],
        "keep_in": False,
        "tracks_allowed": False,
        "vias_allowed": False,
        "layers": {"F.Cu"},
        "rule": "test_reg",
    }

    parent = PCBData(
        segments=[], vias=[], pads_by_net={}, footprints={}, nets={},
        board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 40.0, 40.0)),
    )
    parent._net_keepouts = [ko_ki, ko_reg]

    # Populate parent span cache for both keep-in-only and combined keep-in + keep-out
    for idx in ((0,), (0, 1)):
        nk._spans_for(parent, idx, cfg)

    test_clips = [
        (11.0, 11.0, 19.0, 19.0),   # wholly inside keep-in
        (8.0, 8.0, 15.0, 15.0),     # straddles keep-in & wall
        (5.0, 5.0, 12.0, 12.0),     # partially outside KI_BOX
        (0.0, 0.0, 4.0, 4.0),       # COMPLETELY DISJOINT from KI_BOX (must full-block!)
        (30.0, 30.0, 35.0, 35.0),   # COMPLETELY DISJOINT on far side
    ]
    for idx in ((0,), (0, 1)):
        for clip in test_clips:
            child_warm = PCBData(
                segments=[], vias=[], pads_by_net={}, footprints={}, nets={},
                board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "B.Cu"], board_bounds=clip),
            )
            child_warm._net_keepouts = parent._net_keepouts
            child_warm._parent_pcb_data = parent

            child_cold = PCBData(
                segments=[], vias=[], pads_by_net={}, footprints={}, nets={},
                board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "B.Cu"], board_bounds=clip),
            )
            child_cold._net_keepouts = parent._net_keepouts

            cs_w, vs_w = nk._spans_for(child_warm, idx, cfg)
            cs_c, vs_c = nk._spans_for(child_cold, idx, cfg)
            np.testing.assert_array_equal(cs_w, cs_c, err_msg=f"cell spans mismatch idx={idx} clip={clip}")
            np.testing.assert_array_equal(vs_w, vs_c, err_msg=f"via spans mismatch idx={idx} clip={clip}")

    # Disjoint parent -> disjoint child MUST safely slice and match cold
    disj_parent = PCBData(
        segments=[], vias=[], pads_by_net={}, footprints={}, nets={},
        board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 5.0, 5.0)),
    )
    disj_parent._net_keepouts = [ko_ki]
    nk._spans_for(disj_parent, (0,), cfg)
    assert nk._keep_in_slice_safe(disj_parent, (0,), cfg, (0.0, 0.0, 5.0, 5.0), (1.0, 1.0, 3.0, 3.0))
    assert not nk._keep_in_slice_safe(parent, (0,), cfg, (0.0, 0.0, 40.0, 40.0), (1.0, 1.0, 3.0, 3.0))
    assert not nk._keep_in_slice_safe(parent, (0,), cfg, None, (1.0, 1.0, 3.0, 3.0))

    disj_child = PCBData(
        segments=[], vias=[], pads_by_net={}, footprints={}, nets={},
        board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "B.Cu"], board_bounds=(1.0, 1.0, 3.0, 3.0)),
    )
    disj_child._net_keepouts = disj_parent._net_keepouts
    disj_child._parent_pcb_data = disj_parent
    disj_cold = PCBData(
        segments=[], vias=[], pads_by_net={}, footprints={}, nets={},
        board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "B.Cu"], board_bounds=(1.0, 1.0, 3.0, 3.0)),
    )
    disj_cold._net_keepouts = disj_parent._net_keepouts
    cs_w, vs_w = nk._spans_for(disj_child, (0,), cfg)
    cs_c, vs_c = nk._spans_for(disj_cold, (0,), cfg)
    np.testing.assert_array_equal(cs_w, cs_c)
    np.testing.assert_array_equal(vs_w, vs_c)


# ---------------------------------------------------------------------------
# 29D: fast_window_value_digest deep DRU ASTs
# ---------------------------------------------------------------------------

def test_wave29d_deep_dru_ast_window_digest():
    def build_chain(depth: int, leaf: str):
        node = ("net", leaf)
        for i in range(depth):
            node = ("or", node, ("net", f"N{i}"))
        return node

    t120_a = build_chain(120, "LEAF_A")
    t120_b = build_chain(120, "LEAF_B")
    d_a = grid_router.fast_window_value_digest(t120_a)
    d_b = grid_router.fast_window_value_digest(t120_b)
    assert d_a is not None
    assert d_b is not None
    assert d_a[0] != d_b[0]

    # Depth > 256 cleanly falls back (returns None) without stack overflow
    t270 = build_chain(270, "DEEP")
    assert grid_router.fast_window_value_digest(t270) is None

    # Cyclic container cleanly returns None
    cyc = []
    cyc.append(cyc)
    assert grid_router.fast_window_value_digest(cyc) is None


# ---------------------------------------------------------------------------
# 29E: si_enforce._dynamic_ref_slot_field_pfs parity
# ---------------------------------------------------------------------------

def test_wave29e_dynamic_ref_slot_field_pfs_parity():
    import si_enforce as se

    cfg = GridRouteConfig(
        grid_step=0.2,
        track_width=0.2,
        clearance=0.2,
        via_size=0.45,
        via_drill=0.25,
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
    )
    # Multi-pour In1.Cu (GND left, 3V3 right) + single-pour In2.Cu (GND full)
    z1 = Zone(
        net_id=1, net_name="GND", layer="In1.Cu", priority=1,
        polygon=[(0.0, 0.0), (10.0, 0.0), (10.0, 20.0), (0.0, 20.0)],
        clearance=0.25,
    )
    z2 = Zone(
        net_id=2, net_name="3V3", layer="In1.Cu", priority=1,
        polygon=[(10.0, 0.0), (20.0, 0.0), (20.0, 20.0), (10.0, 20.0)],
        clearance=0.25,
    )
    z3 = Zone(
        net_id=1, net_name="GND", layer="In2.Cu", priority=0,
        polygon=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)],
        clearance=0.25,
    )
    segs = [
        # Signal net cutting across In1.Cu
        _make_seg(2.0, 2.0, 8.0, 2.0, w=0.2, layer="In1.Cu", net_id=10),
        # GND segment crossing from GND pour into 3V3 pour on In1.Cu (triggers multi-pour sub_runs)
        _make_seg(5.0, 5.0, 15.0, 5.0, w=0.3, layer="In1.Cu", net_id=1),
        # Signal trace on F.Cu
        _make_seg(3.0, 3.0, 12.0, 8.0, w=0.2, layer="F.Cu", net_id=10),
        # Signal trace on B.Cu
        _make_seg(4.0, 10.0, 14.0, 10.0, w=0.25, layer="B.Cu", net_id=11),
    ]
    pcb = PCBData(
        segments=list(segs),
        vias=[],
        pads_by_net={}, footprints={},
        nets={1: Net(1, "GND"), 2: Net(2, "3V3"), 10: Net(10, "SIG1"), 11: Net(11, "SIG2")},
        zones=[z1, z2, z3],
        board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 20.0, 20.0)),
    )

    def assert_matches_ref():
        sig_pf, poured_pf, _ = se._dynamic_ref_slot_field_pfs(pcb, cfg, 1.5, True, True, 10)
        ref_arr = se._dynamic_ref_slot_field(pcb, cfg, 1.5, True, True, 10)
        parts = []
        if sig_pf is not None:
            parts.append(sig_pf.to_array())
        if poured_pf is not None:
            parts.append(poured_pf.to_array())
        got = grid_router.dedup_max_lxyc_rs(parts) if parts else np.empty((0, 4), dtype=np.int32)
        np.testing.assert_array_equal(got, ref_arr)

    # 1. Initial build
    assert_matches_ref()
    # 2. Append-only delta
    pcb.segments.append(_make_seg(6.0, 12.0, 16.0, 12.0, w=0.25, layer="In1.Cu", net_id=2))
    pcb.segments.append(_make_seg(1.0, 14.0, 9.0, 14.0, w=0.2, layer="F.Cu", net_id=11))
    assert_matches_ref()
    # 3. Rip from middle -> full rebuild
    pcb.segments.pop(0)
    assert_matches_ref()



def test_wave29_audit_m1_hypot_parity_witness():
    """M1: exact CPython math.hypot witness where libm.hypot differs by 1 ULP."""
    import plane_fragility as pf

    a = -54.40678010651623
    b = 26.503043664461075
    step = float.fromhex("0x1.e4263ad6c6c12p+4")
    carve_r = 0.9 * step
    coord = GridCoord(step)
    H, W = 12, 12
    orig = np.ones((H, W), dtype=bool)
    seg = _make_seg(0.0, 0.0, a, b, w=0.0, layer="In1.Cu", net_id=2)
    pcb = PCBData(
        board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "In1.Cu", "B.Cu"]),
        segments=[seg], vias=[], pads_by_net={}, footprints={}, nets={},
    )
    st_rs = pf._PourState(1, "In1.Cu", 1, -6, -6, orig.copy(), np.zeros((H, W), dtype=np.int16), None)
    st_py = pf._PourState(1, "In1.Cu", 1, -6, -6, orig.copy(), np.zeros((H, W), dtype=np.int16), None)
    ff_rs = pf.FragilityField([st_rs], coord, 5, 1000, carve_r, {})
    ff_py = pf.FragilityField([st_py], coord, 5, 1000, carve_r, {})
    ff_rs._carve_window(st_rs, pcb, 0, H, 0, W, layer_segs=[seg], cand_vias=[])
    saved = pf._carve_fragility_window_rs
    try:
        pf._carve_fragility_window_rs = None
        ff_py._carve_window(st_py, pcb, 0, H, 0, W, layer_segs=[seg], cand_vias=[])
    finally:
        pf._carve_fragility_window_rs = saved
    np.testing.assert_array_equal(st_rs.mask, st_py.mask)


def test_wave29_audit_m3_huge_radius_no_oom_and_l1_overflow_fallback():
    """M3: huge via/seg radius uses zero-alloc clipped path (no 8GB Vec OOM).
    L1: out-of-range i32/i64/isize args catch OverflowError and fall back cleanly."""
    import plane_fragility as pf

    # M3: huge via size -> r ~ 1e8, must finish instantly and clear window without OOM
    H, W = 16, 16
    orig = np.ones((H, W), dtype=bool)
    via_huge = Via(x=1.0, y=1.0, size=2.0e7, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=2)
    pcb = PCBData(
        board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "In1.Cu", "B.Cu"]),
        segments=[], vias=[via_huge], pads_by_net={}, footprints={}, nets={},
    )
    st = pf._PourState(1, "In1.Cu", 1, 0, 0, orig.copy(), np.zeros((H, W), dtype=np.int16), None)
    ff = pf.FragilityField([st], GridCoord(0.1), 5, 1000, 0.25, {})
    ff._carve_window(st, pcb, 0, H, 0, W, layer_segs=[], cand_vias=[via_huge])
    assert not st.mask.any()

    # L1: gx_off > i32::MAX triggers OverflowError in PyO3 -> must fall back to Python, not raise
    big_off = (1 << 33)
    st_ov = pf._PourState(1, "In1.Cu", 1, big_off, 0, orig.copy(), np.zeros((H, W), dtype=np.int16), None)
    ff_ov = pf.FragilityField([st_ov], GridCoord(0.1), 5, 1000, 0.25, {})
    ff_ov._carve_window(st_ov, pcb, 0, H, 0, W, layer_segs=[], cand_vias=[])
    assert st_ov.mask.all()

    # L1: depth > isize::MAX triggers OverflowError -> must fall back cleanly
    small_mask = np.zeros((4, 4), dtype=bool)
    res = pf._erode_depth(small_mask, 1 << 70)
    assert res.shape == (4, 4) and res.dtype == np.int16 and not res.any()


def test_wave29_audit_m2_gruns_cache_exact_grid_step_key():
    """M2: two grid_steps that round to the same 6-decimal gs_key do not share gruns_cache."""
    import si_enforce as se

    z1 = Zone(net_id=1, net_name="GND", layer="In1.Cu", priority=1,
              polygon=[(0.0, 0.0), (1.0, 0.0), (1.0, 2.0), (0.0, 2.0)], clearance=0.25)
    z2 = Zone(net_id=2, net_name="3V3", layer="In1.Cu", priority=1,
              polygon=[(1.0, 0.0), (2.0, 0.0), (2.0, 2.0), (1.0, 2.0)], clearance=0.25)
    s_cross = _make_seg(0.05000005, 0.5, 1.5, 0.5, w=0.2, layer="In1.Cu", net_id=1)
    pcb = PCBData(
        board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "In1.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 2.0, 2.0)),
        segments=[s_cross], vias=[], pads_by_net={}, footprints={},
        nets={1: Net(1, "GND"), 2: Net(2, "3V3"), 10: Net(10, "SIG")},
        zones=[z1, z2],
    )
    cfg_a = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2, via_size=0.45, via_drill=0.25,
                            layers=["F.Cu", "In1.Cu", "B.Cu"])
    cfg_b = GridRouteConfig(grid_step=0.1000004, track_width=0.2, clearance=0.2, via_size=0.45, via_drill=0.25,
                            layers=["F.Cu", "In1.Cu", "B.Cu"])
    # Populate under cfg_a, then query under cfg_b (different cost_mm so PF rebuilds)
    se._dynamic_ref_slot_field_pfs(pcb, cfg_a, 1.5, True, False, 10)
    sig_b, _, _ = se._dynamic_ref_slot_field_pfs(pcb, cfg_b, 2.0, True, False, 10)
    ref_b = se._dynamic_ref_slot_field(pcb, cfg_b, 2.0, True, False, 10)
    got_b = sig_b.to_array() if sig_b is not None else np.empty((0, 4), dtype=np.int32)
    np.testing.assert_array_equal(got_b, ref_b)


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"PASS {_name}")
    print("ALL WAVE 29 TESTS PASSED")

#!/usr/bin/env python3
"""Wave 18 regression tests: Rust keepout dedup & halo rasterizer parity,
spatial moat grid coherence, paste_apertures segment-list memo reuse, and
plane_fill_model bbox filtering + byte-budgeted caches."""
import os
import sys
import random
from types import SimpleNamespace
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))


def test_concat_dedup_i32_rows_rs_parity():
    from grid_router import concat_dedup_i32_rows_rs
    rng = np.random.default_rng(1801)
    for cols in (2, 3):
        # Empty list
        out_empty = concat_dedup_i32_rows_rs([], cols)
        assert out_empty.shape == (0, cols) and out_empty.dtype == np.int32
        for _ in range(25):
            k = int(rng.integers(1, 5))
            arrs = [
                rng.integers(-5000, 5000, size=(int(rng.integers(0, 200)), cols), dtype=np.int32)
                for _ in range(k)
            ]
            got = concat_dedup_i32_rows_rs(arrs, cols)
            nonempty = [a for a in arrs if len(a)]
            exp = np.unique(np.concatenate(nonempty), axis=0) if nonempty else np.empty((0, cols), dtype=np.int32)
            assert got.shape == exp.shape and np.array_equal(got, exp)
    print("  PASS: concat_dedup_i32_rows_rs parity")


def test_paint_domain_halo_rs_parity():
    from grid_router import paint_domain_halo_rs
    from routing_config import GridCoord
    from pairwise_clearances import _disk_offsets

    py_rng = random.Random(1802)
    for _ in range(30):
        step = py_rng.choice([0.05, 0.1, 0.127, 0.25])
        coord = GridCoord(step)
        bx0, by0 = py_rng.uniform(-5, 5), py_rng.uniform(-5, 5)
        bx1, by1 = bx0 + py_rng.uniform(2, 8), by0 + py_rng.uniform(2, 8)
        gx0, gy0 = coord.to_grid(bx0, by0)
        gx1, gy1 = coord.to_grid(bx1, by1)
        nx, ny = gx1 - gx0 + 1, gy1 - gy0 + 1
        circles = [
            (py_rng.uniform(bx0 - 1, bx1 + 1), py_rng.uniform(by0 - 1, by1 + 1), py_rng.uniform(0.0, 1.2))
            for _ in range(py_rng.randint(0, 10))
        ]
        capsules = [
            (py_rng.uniform(bx0 - 1, bx1 + 1), py_rng.uniform(by0 - 1, by1 + 1),
             py_rng.uniform(bx0 - 1, bx1 + 1), py_rng.uniform(by0 - 1, by1 + 1),
             py_rng.uniform(0.05, 1.0))
            for _ in range(py_rng.randint(0, 10))
        ]
        # Include a degenerate zero-length capsule
        capsules.append((bx0 + 1.0, by0 + 1.0, bx0 + 1.0, by0 + 1.0, 0.4))
        got = paint_domain_halo_rs(ny, nx, gx0, gy0, bx0, by0, bx1, by1, step, circles, capsules)
        ref = np.zeros((ny, nx), dtype=bool)
        for cx, cy, r_mm in circles:
            gx, gy = coord.to_grid(cx, cy)
            rc = int(np.ceil(r_mm / step))
            if gx + rc < gx0 or gx - rc > gx1 or gy + rc < gy0 or gy - rc > gy1:
                continue
            dx, dy = _disk_offsets(rc)
            lx, ly = (gx - gx0) + dx, (gy - gy0) + dy
            sel = (lx >= 0) & (lx < nx) & (ly >= 0) & (ly < ny)
            if sel.any():
                ref[ly[sel], lx[sel]] = True
        for x1, y1, x2, y2, r_mm in capsules:
            sx0 = max(bx0, min(x1, x2) - r_mm); sx1 = min(bx1, max(x1, x2) + r_mm)
            sy0 = max(by0, min(y1, y2) - r_mm); sy1 = min(by1, max(y1, y2) + r_mm)
            if sx0 > sx1 or sy0 > sy1:
                continue
            cg0, rg0 = coord.to_grid(sx0, sy0); cg1, rg1 = coord.to_grid(sx1, sy1)
            cg0 = max(cg0, gx0); cg1 = min(cg1, gx1)
            rg0 = max(rg0, gy0); rg1 = min(rg1, gy1)
            if cg1 < cg0 or rg1 < rg0:
                continue
            xs1d = np.arange(cg0, cg1 + 1, dtype=np.int32)
            ys1d = np.arange(rg0, rg1 + 1, dtype=np.int32)
            gxx, gyy = np.meshgrid(xs1d, ys1d, indexing="xy")
            fx = gxx.astype(np.float64) * step; fy = gyy.astype(np.float64) * step
            vx, vy = x2 - x1, y2 - y1; len2 = vx * vx + vy * vy
            if len2 > 1e-12:
                tt = np.clip(((fx - x1) * vx + (fy - y1) * vy) / len2, 0.0, 1.0)
                px, py_ = x1 + tt * vx, y1 + tt * vy
            else:
                px, py_ = x1, y1
            m = ((fx - px) ** 2 + (fy - py_) ** 2) <= (r_mm + 1e-6) ** 2
            if m.any():
                ref[rg0 - gy0:rg1 - gy0 + 1, cg0 - gx0:cg1 - gx0 + 1] |= m
        assert got.shape == ref.shape and np.array_equal(got, ref)
    print("  PASS: paint_domain_halo_rs parity")


def test_moat_spatial_grid_and_invalidation():
    from clearance_core import segment_violates_pairwise_moats
    from kicad_parser import Segment, Via, Pad, Net
    from pcb_modification import swap_pad_nets_in_pcb_data

    s_iso = Segment(start_x=10.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=2)
    v_iso = Via(x=30.0, y=30.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2)
    p1 = Pad(local_x=0.0, local_y=0.0, global_x=50.0, global_y=50.0, size_x=1.0, size_y=1.0, shape="rect",
             layers=["F.Cu"], net_id=1, net_name="NET1", pad_number="1", component_ref="U1")
    p2 = Pad(local_x=0.0, local_y=0.0, global_x=70.0, global_y=50.0, size_x=1.0, size_y=1.0, shape="rect",
             layers=["F.Cu"], net_id=2, net_name="NET2", pad_number="2", component_ref="U1")
    pcb = SimpleNamespace(
        segments=[s_iso],
        vias=[v_iso],
        pads_by_net={1: [p1], 2: [p2]},
        nets={1: Net(net_id=1, name="NET1", pads=[p1]), 2: Net(net_id=2, name="NET2", pads=[p2])},
        _pairwise_clearances=[{"group_a": frozenset({1}), "group_b": frozenset({2}),
                               "layers": frozenset({"F.Cu"}), "clearance": 2.0}],
        _foreign_pad_arr_trust=True,
    )
    # Near segment -> violates; far -> clean
    assert segment_violates_pairwise_moats(pcb, 1, 10.0, 11.5, 15.0, 11.5, "F.Cu", 0.2) is True
    assert segment_violates_pairwise_moats(pcb, 1, 10.0, 15.0, 15.0, 15.0, "F.Cu", 0.2) is False
    # Near via -> violates
    assert segment_violates_pairwise_moats(pcb, 1, 30.0, 31.5, 32.0, 31.5, "F.Cu", 0.2) is True
    # In-place mutation of s_iso without bumping _copper_epoch (untrusted segs) MUST be seen!
    s_iso.start_y = 14.5
    s_iso.end_y = 14.5
    assert segment_violates_pairwise_moats(pcb, 1, 10.0, 15.0, 15.0, 15.0, "F.Cu", 0.2) is True
    # Pad swap must invalidate trusted _moat_pad_grid_cache
    assert segment_violates_pairwise_moats(pcb, 1, 69.0, 50.0, 71.0, 50.0, "F.Cu", 0.2) is True
    assert segment_violates_pairwise_moats(pcb, 1, 49.0, 50.0, 51.0, 50.0, "F.Cu", 0.2) is False
    swap_pad_nets_in_pcb_data(pcb, p1, p2)
    assert segment_violates_pairwise_moats(pcb, 1, 49.0, 50.0, 51.0, 50.0, "F.Cu", 0.2) is True
    assert segment_violates_pairwise_moats(pcb, 1, 69.0, 50.0, 71.0, 50.0, "F.Cu", 0.2) is False
    print("  PASS: segment_violates_pairwise_moats spatial grid & invalidation")


def test_paste_apertures_memo_reuses_across_segment_list_rebind():
    import paste_apertures as pa
    g1 = SimpleNamespace(graphic=True)
    r1 = SimpleNamespace(graphic=False)
    r2 = SimpleNamespace(graphic=False)
    pcb = SimpleNamespace(paste_apertures=[], segments=[g1, r1], footprints={})
    objs1 = pa._memo_objs(pcb)
    pa._memo_put(pcb, "_test_pa_memo", objs1, {"ok": 1})
    # Replace segments with a NEW list containing same graphic seg + extra routed seg
    pcb.segments = [g1, r1, r2]
    ok, val = pa._memo_get(pcb, "_test_pa_memo", pa._memo_objs(pcb))
    assert ok and val == {"ok": 1}, "memo should hit when only non-graphic segments changed"
    # Adding a graphic segment must invalidate
    g2 = SimpleNamespace(graphic=True)
    pcb.segments = [g1, g2, r1]
    ok2, _ = pa._memo_get(pcb, "_test_pa_memo", pa._memo_objs(pcb))
    assert not ok2, "memo must miss when graphic segments change"
    print("  PASS: paste_apertures._memo_get segment-list rebind coherence")


def test_plane_fill_bbox_filters():
    import plane_fill_model as pfm
    from kicad_parser import Segment, Via

    z_low = SimpleNamespace(
        net_id=1, layer="F.Cu", clearance=0.2, min_thickness=0.2, priority=0,
        polygon=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)], holes=[],
    )
    z_far_high = SimpleNamespace(
        net_id=2, layer="F.Cu", clearance=0.2, min_thickness=0.2, priority=5,
        polygon=[(50.0, 50.0), (60.0, 50.0), (60.0, 60.0), (50.0, 60.0)], holes=[],
    )
    z_near_high = SimpleNamespace(
        net_id=3, layer="F.Cu", clearance=0.2, min_thickness=0.2, priority=5,
        polygon=[(9.0, 0.0), (15.0, 0.0), (15.0, 10.0), (9.0, 10.0)], holes=[],
    )
    s_near = Segment(start_x=5.0, start_y=5.0, end_x=6.0, end_y=5.0, width=0.2, layer="F.Cu", net_id=4)
    s_far = Segment(start_x=90.0, start_y=90.0, end_x=95.0, end_y=90.0, width=0.2, layer="F.Cu", net_id=4)
    v_near = Via(x=2.0, y=2.0, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=4)
    v_far = Via(x=80.0, y=80.0, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=4)
    pcb = SimpleNamespace(zones=[z_low, z_far_high, z_near_high], segments=[s_near, s_far], vias=[v_near, v_far])

    hp = pfm._higher_pours(pcb, z_low)
    assert hp == [z_near_high], f"expected only near higher pour, got {hp}"
    vs, ss = pfm._foreign_copper(pcb, 1, "F.Cu", bbox=(0.0, 0.0, 10.0, 10.0), margin=1.0)
    assert vs == [v_near] and ss == [s_near], f"expected only near copper, got {vs}, {ss}"
    print("  PASS: plane_fill_model bbox filtering")




def test_audit_regressions_non_tail_and_keepout_and_explicit_nc():
    from clearance_core import segment_violates_pairwise_moats
    import plane_fill_model as pfm
    from kicad_parser import Segment

    # Audit MEDIUM #1: non-tail segment in-place mutation without bumping _copper_epoch
    s0 = Segment(start_x=10.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=2)
    s1 = Segment(start_x=80.0, start_y=80.0, end_x=85.0, end_y=80.0, width=0.2, layer="F.Cu", net_id=2)
    pcb = SimpleNamespace(
        segments=[s0, s1], vias=[], pads_by_net={},
        _pairwise_clearances=[{"group_a": frozenset({1}), "group_b": frozenset({2}),
                               "layers": frozenset({"F.Cu"}), "clearance": 2.0}],
    )
    assert segment_violates_pairwise_moats(pcb, 1, 10.0, 15.0, 15.0, 15.0, "F.Cu", 0.2) is False
    # Mutate s0 (NOT tail s1!) in place without bumping _copper_epoch
    s0.start_y = 14.5
    s0.end_y = 14.5
    assert segment_violates_pairwise_moats(pcb, 1, 10.0, 15.0, 15.0, 15.0, "F.Cu", 0.2) is True

    # Audit MEDIUM #2: _higher_pours honors explicit net_clearances override
    z_low = SimpleNamespace(
        net_id=1, layer="F.Cu", clearance=0.2, min_thickness=0.2, priority=0,
        polygon=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)], holes=[],
    )
    z_mid = SimpleNamespace(
        net_id=2, layer="F.Cu", clearance=0.2, min_thickness=0.2, priority=5,
        polygon=[(12.0, 0.0), (20.0, 0.0), (20.0, 10.0), (12.0, 10.0)], holes=[],
    )
    pcb2 = SimpleNamespace(zones=[z_low, z_mid], segments=[], vias=[])
    assert pfm._higher_pours(pcb2, z_low) == []
    assert pfm._higher_pours(pcb2, z_low, net_clearances={2: 3.0}) == [z_mid]
    print("  PASS: audit regressions (non-tail mutation + explicit net_clearances)")


if __name__ == "__main__":
    test_concat_dedup_i32_rows_rs_parity()
    test_paint_domain_halo_rs_parity()
    test_moat_spatial_grid_and_invalidation()
    test_paste_apertures_memo_reuses_across_segment_list_rebind()
    test_plane_fill_bbox_filters()
    test_audit_regressions_non_tail_and_keepout_and_explicit_nc()
    print("ALL WAVE 18 TESTS PASSED")

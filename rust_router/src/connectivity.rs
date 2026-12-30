//! Fast, exact net-connectivity spatial-index & union-find kernel for
//! `py_router/check_connected.py::check_net_connectivity`.
//!
//! Mirrors every geometric rule of `check_net_connectivity`:
//! - Point ID layout: segment `i` owns `2*i` (start) and `2*i + 1` (end);
//!   graphic segments reserve their two IDs but emit no points/edges.
//!   Vias and pads follow sequentially in the exact layer order passed by Python.
//! - Same-layer point-to-point proximity (`points_match` Chebyshev `< tol`).
//! - Pad-to-pad candidate detection (returned to Python for exact `_pads_join`).
//! - Via-in-pad & segment-endpoint-in-pad (exact rotated rounded-rect SDF in
//!   Rust; plated THT `unflashed_hole_only` drill-capsule overlap in Rust;
//!   custom/trapezoid pads returned as candidate pairs for Python fallback).
//! - Segment spatial index + track-through-pad (`segment_pad_gap` in Rust for
//!   standard pads, drill-capsule segment distance for `unflashed_hole_only`,
//!   candidate pairs for custom/trapezoid pads).
//! - T-junctions (`point_on_segment` with exact `strict_fragments` / `_cap_margin`
//!   rules for `segment_start/end`, `via`, `pad`).
//! - Mid-span X-crossings (`segments_intersect` via exact `ccw` test).

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySequence};
use rustc_hash::FxHashMap;

// Point types matching Python `point_info[pid][0]`
const PTYPE_SEG_END: u8 = 0; // segment_start or segment_end
const PTYPE_VIA: u8 = 1;
const PTYPE_PAD: u8 = 2;

#[derive(Clone, Copy)]
struct SegRec {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    width: f64,
    layer: u8,
    start_id: u32,
}

#[derive(Clone, Copy)]
struct PtRec {
    x: f64,
    y: f64,
    layer: u8,
    pid: u32,
    size: f64,
    ptype: u8,
}

#[derive(Clone, Copy)]
struct ViaRec {
    x: f64,
    y: f64,
    size: f64,
    layer_mask: u64,
    repr_id: u32,
    via_idx: u32,
}

#[derive(Clone, Copy)]
struct PadRec {
    gx: f64,
    gy: f64,
    hx: f64,
    hy: f64,
    corner_r: f64,
    cos_r: f64,
    sin_r: f64,
    layer_mask: u64,
    hole_only_mask: u64,
    has_custom: bool,
    is_drilled: bool,
    drill_ax: f64,
    drill_ay: f64,
    drill_bx: f64,
    drill_by: f64,
    drill_r: f64,
    repr_id: u32,
    pad_idx: u32,
    bound_r: f64,
}

#[derive(Clone)]
struct PadTemplate {
    gx: f64,
    gy: f64,
    hx: f64,
    hy: f64,
    corner_r: f64,
    cos_r: f64,
    sin_r: f64,
    layers: Vec<u8>,
    layer_mask: u64,
    hole_only_mask: u64,
    has_custom: bool,
    is_drilled: bool,
    first_rel: u32,
    pad_idx: u32,
    drill_ax: f64,
    drill_ay: f64,
    drill_bx: f64,
    drill_by: f64,
    drill_r: f64,
    bound_r: f64,
}

type LegacyPadTuple = (
    (f64, f64, f64, f64, f64, f64, f64),
    (Vec<u8>, u64, bool, bool, u32, u32),
    (f64, f64, f64, f64, f64),
);

/// Wave 66: Pre-packed immutable Rust pad template table cached across repeated
/// `fast_net_connectivity` calls for the same net/pad geometry (zero per-call
/// Python tuple rebuild or PyO3 deserialization).
#[pyclass(frozen)]
pub struct ConnPadPack {
    templates: Vec<PadTemplate>,
}

#[pymethods]
impl ConnPadPack {
    #[new]
    fn new(pads_data: Vec<LegacyPadTuple>) -> PyResult<Self> {
        let mut templates = Vec::with_capacity(pads_data.len());
        for (
            (gx, gy, hx, hy, corner_r, cos_r, sin_r),
            (layers, hole_only_mask, has_custom, is_drilled, first_rel, pad_idx),
            (drill_ax, drill_ay, drill_bx, drill_by, drill_r),
        ) in pads_data
        {
            let mut layer_mask: u64 = 0;
            for &l in &layers {
                if l >= 64 {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "pad layer index {} out of supported range 0..64",
                        l
                    )));
                }
                layer_mask |= 1u64 << l;
            }
            templates.push(PadTemplate {
                gx,
                gy,
                hx,
                hy,
                corner_r,
                cos_r,
                sin_r,
                layers,
                layer_mask,
                hole_only_mask,
                has_custom,
                is_drilled,
                first_rel,
                pad_idx,
                drill_ax,
                drill_ay,
                drill_bx,
                drill_by,
                drill_r,
                bound_r: hx.hypot(hy),
            });
        }
        Ok(Self { templates })
    }

    fn __len__(&self) -> usize {
        self.templates.len()
    }

    fn __copy__(&self) -> Self {
        Self {
            templates: self.templates.clone(),
        }
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        Self {
            templates: self.templates.clone(),
        }
    }
}

struct UnionFind {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        let mut parent = Vec::with_capacity(n);
        for i in 0..n {
            parent.push(i as u32);
        }
        Self {
            parent,
            rank: vec![0; n],
        }
    }

    #[inline]
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            let gp = self.parent[p as usize];
            self.parent[x as usize] = gp;
            x = gp;
        }
        x
    }

    #[inline]
    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        let rka = self.rank[ra as usize];
        let rkb = self.rank[rb as usize];
        if rka < rkb {
            self.parent[ra as usize] = rb;
        } else if rka > rkb {
            self.parent[rb as usize] = ra;
        } else {
            self.parent[rb as usize] = ra;
            self.rank[ra as usize] = rka.saturating_add(1);
        }
    }
}

#[inline]
fn cell_coord(v: f64, inv_cell: f64, cell_size: f64) -> i32 {
    // Match Python `int(v // cell_size)` (floor division toward -inf).
    let _ = inv_cell;
    (v / cell_size).floor() as i32
}

#[inline]
fn pack_cell(gx: i32, gy: i32, layer: u8) -> u64 {
    let lx = (gx as i64 & 0x0FFF_FFFF) as u64;
    let ly = (gy as i64 & 0x0FFF_FFFF) as u64;
    ((layer as u64) << 56) | (lx << 28) | ly
}

#[inline]
fn points_match(x1: f64, y1: f64, x2: f64, y2: f64, tol: f64) -> bool {
    (x1 - x2).abs() < tol && (y1 - y2).abs() < tol
}

#[inline]
fn point_to_seg_dist_sq(px: f64, py: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let l2 = dx * dx + dy * dy;
    if l2 < 1e-10 {
        let ddx = px - x1;
        let ddy = py - y1;
        return ddx * ddx + ddy * ddy;
    }
    let t = (((px - x1) * dx + (py - y1) * dy) / l2).clamp(0.0, 1.0);
    let cx = x1 + t * dx;
    let cy = y1 + t * dy;
    let ddx = px - cx;
    let ddy = py - cy;
    ddx * ddx + ddy * ddy
}

#[inline]
fn point_on_segment(px: f64, py: f64, x1: f64, y1: f64, x2: f64, y2: f64, tol: f64) -> bool {
    let min_x = x1.min(x2) - tol;
    let max_x = x1.max(x2) + tol;
    if px < min_x || px > max_x {
        return false;
    }
    let min_y = y1.min(y2) - tol;
    let max_y = y1.max(y2) + tol;
    if py < min_y || py > max_y {
        return false;
    }
    let dx = x2 - x1;
    let dy = y2 - y1;
    let l2 = dx * dx + dy * dy;
    if l2 < 1e-10 {
        return points_match(px, py, x1, y1, tol);
    }
    let t = (((px - x1) * dx + (py - y1) * dy) / l2).clamp(0.0, 1.0);
    let cx = x1 + t * dx;
    let cy = y1 + t * dy;
    let ddx = px - cx;
    let ddy = py - cy;
    ddx * ddx + ddy * ddy <= tol * tol
}

#[inline]
fn ccw(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> bool {
    (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)
}

#[inline]
fn segments_intersect(
    x1: f64, y1: f64, x2: f64, y2: f64,
    x3: f64, y3: f64, x4: f64, y4: f64,
) -> bool {
    ccw(x1, y1, x3, y3, x4, y4) != ccw(x2, y2, x3, y3, x4, y4)
        && ccw(x1, y1, x2, y2, x3, y3) != ccw(x1, y1, x2, y2, x4, y4)
}

#[inline]
fn seg_seg_dist(
    ax1: f64, ay1: f64, ax2: f64, ay2: f64,
    bx1: f64, by1: f64, bx2: f64, by2: f64,
) -> f64 {
    if segments_intersect(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2) {
        return 0.0;
    }
    let d1 = point_to_seg_dist_sq(ax1, ay1, bx1, by1, bx2, by2);
    let d2 = point_to_seg_dist_sq(ax2, ay2, bx1, by1, bx2, by2);
    let d3 = point_to_seg_dist_sq(bx1, by1, ax1, ay1, ax2, ay2);
    let d4 = point_to_seg_dist_sq(bx2, by2, ax1, ay1, ax2, ay2);
    d1.min(d2).min(d3).min(d4).sqrt()
}

#[inline]
fn point_to_standard_pad_dist(px: f64, py: f64, pad: &PadRec) -> f64 {
    let dx = px - pad.gx;
    let dy = py - pad.gy;
    let (rx, ry) = if pad.sin_r != 0.0 || pad.cos_r != 1.0 {
        ((dx * pad.cos_r + dy * pad.sin_r).abs(), (-dx * pad.sin_r + dy * pad.cos_r).abs())
    } else {
        (dx.abs(), dy.abs())
    };
    let r = pad.corner_r.min(pad.hx).min(pad.hy);
    let ix = (pad.hx - r).max(0.0);
    let iy = (pad.hy - r).max(0.0);
    if rx > ix && ry > iy {
        ((rx - ix).hypot(ry - iy) - r).max(0.0)
    } else {
        (rx - pad.hx).max(ry - pad.hy).max(0.0)
    }
}

#[inline]
fn point_in_standard_pad(px: f64, py: f64, pad: &PadRec, margin: f64) -> bool {
    let dx = px - pad.gx;
    let dy = py - pad.gy;
    let reach = pad.hx.max(pad.hy) + margin;
    if dx * dx + dy * dy > reach * reach * 2.0 {
        return false;
    }
    point_to_standard_pad_dist(px, py, pad) <= margin
}

#[inline]
fn copper_reaches_pad_hole(px: f64, py: f64, margin: f64, pad: &PadRec) -> bool {
    let dx = pad.drill_bx - pad.drill_ax;
    let dy = pad.drill_by - pad.drill_ay;
    let l2 = dx * dx + dy * dy;
    let t = if l2 < 1e-12 {
        0.0
    } else {
        (((px - pad.drill_ax) * dx + (py - pad.drill_ay) * dy) / l2).clamp(0.0, 1.0)
    };
    (px - (pad.drill_ax + t * dx)).hypot(py - (pad.drill_ay + t * dy)) <= pad.drill_r + margin
}

#[inline]
fn track_reaches_standard_pad(seg: &SegRec, pad: &PadRec, tolerance: f64) -> bool {
    let reach = (seg.width * 0.5 - 1e-6).max(tolerance);
    let d2 = point_to_seg_dist_sq(pad.gx, pad.gy, seg.x1, seg.y1, seg.x2, seg.y2);
    let pre = pad.bound_r + reach;
    if d2 > pre * pre {
        return false;
    }
    // Transform segment into pad local frame (centered at 0,0)
    let dx1 = seg.x1 - pad.gx;
    let dy1 = seg.y1 - pad.gy;
    let dx2 = seg.x2 - pad.gx;
    let dy2 = seg.y2 - pad.gy;
    let (lx1, ly1, lx2, ly2) = if pad.sin_r != 0.0 || pad.cos_r != 1.0 {
        (
            dx1 * pad.cos_r + dy1 * pad.sin_r,
            -dx1 * pad.sin_r + dy1 * pad.cos_r,
            dx2 * pad.cos_r + dy2 * pad.sin_r,
            -dx2 * pad.sin_r + dy2 * pad.cos_r,
        )
    } else {
        (dx1, dy1, dx2, dy2)
    };
    let r = pad.corner_r.min(pad.hx).min(pad.hy);
    let ix = (pad.hx - r).max(0.0);
    let iy = (pad.hy - r).max(0.0);
    if (lx1.abs() <= ix && ly1.abs() <= iy) || (lx2.abs() <= ix && ly2.abs() <= iy) {
        return true; // gap == 0.0 <= reach
    }
    let best = if ix == 0.0 && iy == 0.0 {
        point_to_seg_dist_sq(0.0, 0.0, lx1, ly1, lx2, ly2).sqrt()
    } else if ix == 0.0 {
        seg_seg_dist(lx1, ly1, lx2, ly2, 0.0, -iy, 0.0, iy)
    } else if iy == 0.0 {
        seg_seg_dist(lx1, ly1, lx2, ly2, -ix, 0.0, ix, 0.0)
    } else {
        let d_b = seg_seg_dist(lx1, ly1, lx2, ly2, -ix, -iy, ix, -iy);
        let d_r = seg_seg_dist(lx1, ly1, lx2, ly2, ix, -iy, ix, iy);
        let d_t = seg_seg_dist(lx1, ly1, lx2, ly2, ix, iy, -ix, iy);
        let d_l = seg_seg_dist(lx1, ly1, lx2, ly2, -ix, iy, -ix, -iy);
        d_b.min(d_r).min(d_t).min(d_l)
    };
    (best - r).max(0.0) <= reach
}

/// Insert a segment into a grid cell map covering every cell the segment
/// touches (exact grid-box walk for short segments, supercover DDA for long
/// diagonal segments so every crossing cell is guaranteed populated).
fn insert_seg_cells(
    seg_grid: &mut FxHashMap<u64, Vec<u32>>,
    seg_idx_in_vec: u32,
    seg: &SegRec,
    cell_size: f64,
) {
    let inv = 1.0 / cell_size;
    let gx0 = cell_coord(seg.x1, inv, cell_size);
    let gy0 = cell_coord(seg.y1, inv, cell_size);
    let gx1 = cell_coord(seg.x2, inv, cell_size);
    let gy1 = cell_coord(seg.y2, inv, cell_size);
    let min_gx = gx0.min(gx1);
    let max_gx = gx0.max(gx1);
    let min_gy = gy0.min(gy1);
    let max_gy = gy0.max(gy1);
    let span_x = (max_gx - min_gx) as i64;
    let span_y = (max_gy - min_gy) as i64;
    if (span_x + 1) * (span_y + 1) <= 36 {
        for gx in min_gx..=max_gx {
            for gy in min_gy..=max_gy {
                seg_grid
                    .entry(pack_cell(gx, gy, seg.layer))
                    .or_default()
                    .push(seg_idx_in_vec);
            }
        }
        return;
    }
    // Supercover grid traversal along segment (matches Python _cells_for_segment:
    // steps along major axis, adding both neighbor cells across minor axis).
    let steps = span_x.max(span_y).max(1);
    let dx = (seg.x2 - seg.x1) / (steps as f64);
    let dy = (seg.y2 - seg.y1) / (steps as f64);
    let mut prev_x = gx0;
    let mut prev_y = gy0;
    seg_grid
        .entry(pack_cell(prev_x, prev_y, seg.layer))
        .or_default()
        .push(seg_idx_in_vec);
    for s in 1..=steps {
        let sx = if s == steps { seg.x2 } else { seg.x1 + dx * (s as f64) };
        let sy = if s == steps { seg.y2 } else { seg.y1 + dy * (s as f64) };
        let cx = cell_coord(sx, inv, cell_size);
        let cy = cell_coord(sy, inv, cell_size);
        if cx != prev_x || cy != prev_y {
            if cx != prev_x && cy != prev_y {
                // Diagonal step between grid cells: include both corner-adjacent cells
                // so no crossing or near-boundary query can slip between them.
                seg_grid
                    .entry(pack_cell(cx, prev_y, seg.layer))
                    .or_default()
                    .push(seg_idx_in_vec);
                seg_grid
                    .entry(pack_cell(prev_x, cy, seg.layer))
                    .or_default()
                    .push(seg_idx_in_vec);
            }
            seg_grid
                .entry(pack_cell(cx, cy, seg.layer))
                .or_default()
                .push(seg_idx_in_vec);
            prev_x = cx;
            prev_y = cy;
        }
    }
}

/// Core pure-Rust connectivity join engine (testable directly via `cargo test`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_connectivity_core(
    num_points: usize,
    all_points: &[PtRec],
    segs: &[SegRec],
    vias: &[ViaRec],
    pads: &[PadRec],
    initial_edges: &[(u32, u32)],
    tolerance: f64,
    strict_fragments: bool,
    via_in_pad_margin: Option<f64>,
    strict_joint_overlap: f64,
    emit_edges: bool,
    return_point_roots: bool,
) -> (
    Vec<u32>,
    Vec<(u32, u32)>,
    Vec<(u32, u32)>,
    Vec<(u32, u32, f64)>,
    Vec<(u32, u32, f64)>,
    Vec<(u32, u32)>,
    Vec<u32>,
) {
    let mut uf = UnionFind::new(num_points);
    let mut edges: Vec<(u32, u32)> = if emit_edges {
        Vec::with_capacity(initial_edges.len() + all_points.len() * 2)
    } else {
        Vec::new()
    };

    macro_rules! do_union {
        ($a:expr, $b:expr) => {{
            let a_u = $a;
            let b_u = $b;
            uf.union(a_u, b_u);
            if emit_edges {
                edges.push((a_u, b_u));
            }
        }};
    }

    for &(a, b) in initial_edges {
        do_union!(a, b);
    }

    // 1. Same-layer point-to-point proximity
    let mut max_point_size: f64 = 0.0;
    for p in all_points {
        if p.size > max_point_size {
            max_point_size = p.size;
        }
    }
    let max_tol = (max_point_size * 0.25).max(tolerance);
    let pt_cell_size = (max_tol * 1.01).max(0.05);
    let pt_inv = 1.0 / pt_cell_size;
    let mut pt_grid: FxHashMap<u64, Vec<u32>> =
        FxHashMap::with_capacity_and_hasher(all_points.len(), Default::default());
    for (idx, p) in all_points.iter().enumerate() {
        let gx = cell_coord(p.x, pt_inv, pt_cell_size);
        let gy = cell_coord(p.y, pt_inv, pt_cell_size);
        pt_grid
            .entry(pack_cell(gx, gy, p.layer))
            .or_default()
            .push(idx as u32);
    }
    let pt_r = (max_tol / pt_cell_size).floor() as i32 + 1;
    for p1 in all_points {
        let gx = cell_coord(p1.x, pt_inv, pt_cell_size);
        let gy = cell_coord(p1.y, pt_inv, pt_cell_size);
        for dx in -pt_r..=pt_r {
            for dy in -pt_r..=pt_r {
                if let Some(bucket) = pt_grid.get(&pack_cell(gx + dx, gy + dy, p1.layer)) {
                    for &idx2 in bucket {
                        let p2 = &all_points[idx2 as usize];
                        if p2.pid <= p1.pid {
                            continue;
                        }
                        let pt_tol = (p1.size.max(p2.size) * 0.25).max(tolerance);
                        if points_match(p1.x, p1.y, p2.x, p2.y, pt_tol) {
                            do_union!(p1.pid, p2.pid);
                        }
                    }
                }
            }
        }
    }

    // 2. Pad-to-pad candidate detection (exact `_pads_join` run in Python on these few pairs)
    let mut pad_pad_cands: Vec<(u32, u32)> = Vec::new();
    if pads.len() > 1 {
        let mut max_pad_reach: f64 = 0.0;
        let mut pad_grid: FxHashMap<u64, Vec<u32>> =
            FxHashMap::with_capacity_and_hasher(pads.len(), Default::default());
        for (i, pad) in pads.iter().enumerate() {
            if pad.bound_r > max_pad_reach {
                max_pad_reach = pad.bound_r;
            }
            let gx = cell_coord(pad.gx, 1.0, 1.0);
            let gy = cell_coord(pad.gy, 1.0, 1.0);
            pad_grid.entry(pack_cell(gx, gy, 0)).or_default().push(i as u32);
        }
        for (i, pad) in pads.iter().enumerate() {
            let qrad = pad.bound_r + max_pad_reach + tolerance;
            let r = qrad.floor() as i32 + 1;
            let gx = cell_coord(pad.gx, 1.0, 1.0);
            let gy = cell_coord(pad.gy, 1.0, 1.0);
            for dx in -r..=r {
                for dy in -r..=r {
                    if let Some(bucket) = pad_grid.get(&pack_cell(gx + dx, gy + dy, 0)) {
                        for &j_u in bucket {
                            let j = j_u as usize;
                            if j <= i {
                                continue;
                            }
                            let other = &pads[j];
                            if !other.is_drilled && !pad.is_drilled {
                                if (pad.layer_mask & other.layer_mask) == 0 {
                                    continue;
                                }
                            }
                            let reach = pad.bound_r + other.bound_r + tolerance;
                            let ddx = pad.gx - other.gx;
                            let ddy = pad.gy - other.gy;
                            if ddx * ddx + ddy * ddy <= reach * reach {
                                pad_pad_cands.push((pad.pad_idx, other.pad_idx));
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Via-in-pad
    let mut custom_pad_via_cands: Vec<(u32, u32, f64)> = Vec::new();
    if !vias.is_empty() && !pads.is_empty() {
        let mut via_grid: FxHashMap<u64, Vec<u32>> =
            FxHashMap::with_capacity_and_hasher(vias.len(), Default::default());
        let mut max_via_r: f64 = 0.0;
        for (vi, v) in vias.iter().enumerate() {
            let vr = v.size * 0.5;
            if vr > max_via_r {
                max_via_r = vr;
            }
            let gx = cell_coord(v.x, 1.0, 1.0);
            let gy = cell_coord(v.y, 1.0, 1.0);
            via_grid.entry(pack_cell(gx, gy, 0)).or_default().push(vi as u32);
        }
        for pad in pads {
            let reach = pad.hx.max(pad.hy) + tolerance + max_via_r;
            let r = reach.floor() as i32 + 1;
            let gx = cell_coord(pad.gx, 1.0, 1.0);
            let gy = cell_coord(pad.gy, 1.0, 1.0);
            for dx in -r..=r {
                for dy in -r..=r {
                    if let Some(bucket) = via_grid.get(&pack_cell(gx + dx, gy + dy, 0)) {
                        for &vi_u in bucket {
                            let v = &vias[vi_u as usize];
                            let shared = v.layer_mask & pad.layer_mask;
                            if shared == 0 {
                                continue;
                            }
                            let m = match via_in_pad_margin {
                                None => (v.size * 0.5 - 1e-6).max(tolerance),
                                Some(vm) => vm.max(tolerance),
                            };
                            if (shared & !pad.hole_only_mask) == 0 {
                                if copper_reaches_pad_hole(v.x, v.y, m, pad) {
                                    do_union!(pad.repr_id, v.repr_id);
                                }
                            } else if pad.has_custom {
                                custom_pad_via_cands.push((pad.pad_idx, v.via_idx, m));
                            } else if point_in_standard_pad(v.x, v.y, pad, m) {
                                do_union!(pad.repr_id, v.repr_id);
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Segment-endpoint-in-pad
    let mut custom_pad_ep_cands: Vec<(u32, u32, f64)> = Vec::new();
    if !pads.is_empty() && !segs.is_empty() {
        let mut ep_grid: FxHashMap<u64, Vec<(f64, f64, u32, f64)>> =
            FxHashMap::with_capacity_and_hasher(segs.len() * 2, Default::default());
        for s in segs {
            let gx1 = cell_coord(s.x1, 1.0, 1.0);
            let gy1 = cell_coord(s.y1, 1.0, 1.0);
            ep_grid
                .entry(pack_cell(gx1, gy1, s.layer))
                .or_default()
                .push((s.x1, s.y1, s.start_id, s.width));
            let gx2 = cell_coord(s.x2, 1.0, 1.0);
            let gy2 = cell_coord(s.y2, 1.0, 1.0);
            ep_grid
                .entry(pack_cell(gx2, gy2, s.layer))
                .or_default()
                .push((s.x2, s.y2, s.start_id + 1, s.width));
        }
        for pad in pads {
            let reach = pad.hx.max(pad.hy) + tolerance;
            let r = reach.floor() as i32 + 1;
            let gx = cell_coord(pad.gx, 1.0, 1.0);
            let gy = cell_coord(pad.gy, 1.0, 1.0);
            let mut lmask = pad.layer_mask;
            while lmask != 0 {
                let l = lmask.trailing_zeros() as u8;
                lmask &= lmask - 1;
                let hole_only = ((pad.hole_only_mask >> l) & 1) != 0;
                for dx in -r..=r {
                    for dy in -r..=r {
                        if let Some(bucket) = ep_grid.get(&pack_cell(gx + dx, gy + dy, l)) {
                            for &(ex, ey, eid, ew) in bucket {
                                let m = (ew * 0.5 - 1e-6).max(tolerance);
                                if hole_only {
                                    if copper_reaches_pad_hole(ex, ey, m, pad) {
                                        do_union!(pad.repr_id, eid);
                                    }
                                } else if pad.has_custom {
                                    custom_pad_ep_cands.push((pad.pad_idx, eid, m));
                                } else if point_in_standard_pad(ex, ey, pad, m) {
                                    do_union!(pad.repr_id, eid);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Build SegmentIndex
    let mut max_seg_width: f64 = 0.0;
    for s in segs {
        if s.width > max_seg_width {
            max_seg_width = s.width;
        }
    }
    let max_reach = ((max_point_size + max_seg_width) * 0.5).max(tolerance);
    let seg_cell_size = (max_reach * 1.01).max(0.05);
    let seg_inv = 1.0 / seg_cell_size;
    let mut seg_grid: FxHashMap<u64, Vec<u32>> =
        FxHashMap::with_capacity_and_hasher(segs.len() * 2, Default::default());
    for (si, s) in segs.iter().enumerate() {
        insert_seg_cells(&mut seg_grid, si as u32, s, seg_cell_size);
    }

    // Generation stamp for O(1) dedup during segment queries (zero HashSet allocs!)
    let mut seg_seen: Vec<u32> = vec![0; segs.len()];
    let mut stamp: u32 = 0;

    // 6. Track-through-pad
    let mut custom_pad_seg_cands: Vec<(u32, u32)> = Vec::new();
    if !pads.is_empty() && !segs.is_empty() {
        for pad in pads {
            let mut lmask = pad.layer_mask;
            while lmask != 0 {
                let l = lmask.trailing_zeros() as u8;
                lmask &= lmask - 1;
                let hole_only = ((pad.hole_only_mask >> l) & 1) != 0;
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    seg_seen.fill(0);
                    stamp = 1;
                }
                if hole_only {
                    let hmx = (pad.drill_ax + pad.drill_bx) * 0.5;
                    let hmy = (pad.drill_ay + pad.drill_by) * 0.5;
                    let half_slot =
                        (pad.drill_bx - pad.drill_ax).hypot(pad.drill_by - pad.drill_ay) * 0.5;
                    let qrad = max_seg_width * 0.5 + pad.drill_r + half_slot;
                    let r = (qrad / seg_cell_size).floor() as i32 + 1;
                    let gx = cell_coord(hmx, seg_inv, seg_cell_size);
                    let gy = cell_coord(hmy, seg_inv, seg_cell_size);
                    for dx in -r..=r {
                        for dy in -r..=r {
                            if let Some(bucket) = seg_grid.get(&pack_cell(gx + dx, gy + dy, l)) {
                                for &si_u in bucket {
                                    if seg_seen[si_u as usize] == stamp {
                                        continue;
                                    }
                                    seg_seen[si_u as usize] = stamp;
                                    let s = &segs[si_u as usize];
                                    if seg_seg_dist(
                                        s.x1, s.y1, s.x2, s.y2,
                                        pad.drill_ax, pad.drill_ay, pad.drill_bx, pad.drill_by,
                                    ) <= s.width * 0.5 + pad.drill_r
                                    {
                                        do_union!(pad.repr_id, s.start_id);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    let qrad = max_seg_width * 0.5 + pad.bound_r;
                    let r = (qrad / seg_cell_size).floor() as i32 + 1;
                    let gx = cell_coord(pad.gx, seg_inv, seg_cell_size);
                    let gy = cell_coord(pad.gy, seg_inv, seg_cell_size);
                    for dx in -r..=r {
                        for dy in -r..=r {
                            if let Some(bucket) = seg_grid.get(&pack_cell(gx + dx, gy + dy, l)) {
                                for &si_u in bucket {
                                    if seg_seen[si_u as usize] == stamp {
                                        continue;
                                    }
                                    seg_seen[si_u as usize] = stamp;
                                    let s = &segs[si_u as usize];
                                    if pad.has_custom {
                                        custom_pad_seg_cands.push((pad.pad_idx, s.start_id / 2));
                                    } else if track_reaches_standard_pad(s, pad, tolerance) {
                                        do_union!(pad.repr_id, s.start_id);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 7. T-junctions: points lying on a segment mid-span
    let cap_margin = if strict_fragments {
        strict_joint_overlap
    } else {
        1e-6
    };
    if !segs.is_empty() {
        for p in all_points {
            let qrad = ((p.size + max_seg_width) * 0.5).max(tolerance);
            let r = (qrad / seg_cell_size).floor() as i32 + 1;
            let gx = cell_coord(p.x, seg_inv, seg_cell_size);
            let gy = cell_coord(p.y, seg_inv, seg_cell_size);
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seg_seen.fill(0);
                stamp = 1;
            }
            for dx in -r..=r {
                for dy in -r..=r {
                    if let Some(bucket) = seg_grid.get(&pack_cell(gx + dx, gy + dy, p.layer)) {
                        for &si_u in bucket {
                            if seg_seen[si_u as usize] == stamp {
                                continue;
                            }
                            seg_seen[si_u as usize] = stamp;
                            let s = &segs[si_u as usize];
                            if p.pid == s.start_id || p.pid == s.start_id + 1 {
                                continue;
                            }
                            let seg_tol = match p.ptype {
                                PTYPE_SEG_END => ((p.size + s.width) * 0.5 - cap_margin).max(tolerance),
                                PTYPE_VIA => ((p.size + s.width) * 0.5 - cap_margin)
                                    .max(p.size * 0.5)
                                    .max(tolerance),
                                _ => (s.width * 0.5).max(tolerance),
                            };
                            if point_on_segment(p.x, p.y, s.x1, s.y1, s.x2, s.y2, seg_tol) {
                                do_union!(p.pid, s.start_id);
                            }
                        }
                    }
                }
            }
        }
    }

    // 8. Crossing segments (X-crossings within shared SegmentIndex cells)
    if emit_edges {
        // Deterministic full physical crossing enumeration: emit every
        // intersecting same-layer segment pair regardless of UF root or
        // FxHashMap bucket order so `analyze_conn_excluding` never drops
        // a load-bearing crossing edge when another shared track is excluded.
        let mut crossing_pairs: Vec<(u32, u32)> = Vec::new();
        for bucket in seg_grid.values() {
            let len = bucket.len();
            if len < 2 {
                continue;
            }
            for i in 0..(len - 1) {
                let sa = &segs[bucket[i] as usize];
                for j in (i + 1)..len {
                    let sb = &segs[bucket[j] as usize];
                    if segments_intersect(sa.x1, sa.y1, sa.x2, sa.y2, sb.x1, sb.y1, sb.x2, sb.y2) {
                        let (a, b) = if sa.start_id <= sb.start_id {
                            (sa.start_id, sb.start_id)
                        } else {
                            (sb.start_id, sa.start_id)
                        };
                        crossing_pairs.push((a, b));
                    }
                }
            }
        }
        if !crossing_pairs.is_empty() {
            crossing_pairs.sort_unstable();
            crossing_pairs.dedup();
            for (a, b) in crossing_pairs {
                do_union!(a, b);
            }
        }
    } else {
        for bucket in seg_grid.values() {
            let len = bucket.len();
            if len < 2 {
                continue;
            }
            let first_root = uf.find(segs[bucket[0] as usize].start_id);
            let mut all_same = true;
            for &si_u in &bucket[1..] {
                if uf.find(segs[si_u as usize].start_id) != first_root {
                    all_same = false;
                    break;
                }
            }
            if all_same {
                continue;
            }
            for i in 0..(len - 1) {
                let sa = &segs[bucket[i] as usize];
                for j in (i + 1)..len {
                    let sb = &segs[bucket[j] as usize];
                    if uf.find(sa.start_id) == uf.find(sb.start_id) {
                        continue;
                    }
                    if segments_intersect(sa.x1, sa.y1, sa.x2, sa.y2, sb.x1, sb.y1, sb.x2, sb.y2) {
                        do_union!(sa.start_id, sb.start_id);
                    }
                }
            }
        }
    }

    let mut pad_roots = Vec::with_capacity(pads.len());
    for pad in pads {
        pad_roots.push(uf.find(pad.repr_id));
    }

    let point_roots = if return_point_roots {
        let mut pr = Vec::with_capacity(num_points);
        for i in 0..num_points {
            pr.push(uf.find(i as u32));
        }
        pr
    } else {
        Vec::new()
    };

    (
        pad_roots,
        edges,
        pad_pad_cands,
        custom_pad_via_cands,
        custom_pad_ep_cands,
        custom_pad_seg_cands,
        point_roots,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_connectivity_impl(
    num_points: usize,
    all_points: &[PtRec],
    segs: &[SegRec],
    vias: &[ViaRec],
    pads: &[PadRec],
    initial_edges: &[(u32, u32)],
    tolerance: f64,
    strict_fragments: bool,
    via_in_pad_margin: Option<f64>,
    strict_joint_overlap: f64,
    emit_edges: bool,
) -> (
    Vec<u32>,
    Vec<(u32, u32)>,
    Vec<(u32, u32)>,
    Vec<(u32, u32, f64)>,
    Vec<(u32, u32, f64)>,
    Vec<(u32, u32)>,
) {
    let (pr, edges, pp, cpv, cpe, cps, _) = run_connectivity_core(
        num_points,
        all_points,
        segs,
        vias,
        pads,
        initial_edges,
        tolerance,
        strict_fragments,
        via_in_pad_margin,
        strict_joint_overlap,
        emit_edges,
        false,
    );
    (pr, edges, pp, cpv, cpe, cps)
}

#[inline]
unsafe fn get_f64_attr(obj: *mut ffi::PyObject, name: *mut ffi::PyObject) -> PyResult<f64> {
    let val = ffi::PyObject_GetAttr(obj, name);
    if val.is_null() {
        return Err(PyErr::fetch(Python::assume_gil_acquired()));
    }
    let f = ffi::PyFloat_AsDouble(val);
    ffi::Py_DECREF(val);
    if f == -1.0 && !ffi::PyErr_Occurred().is_null() {
        return Err(PyErr::fetch(Python::assume_gil_acquired()));
    }
    Ok(f)
}

#[inline]
unsafe fn get_bool_attr_default(
    py: Python<'_>,
    obj: *mut ffi::PyObject,
    name: *mut ffi::PyObject,
) -> PyResult<bool> {
    let val = ffi::PyObject_GetAttr(obj, name);
    if val.is_null() {
        if ffi::PyErr_ExceptionMatches(ffi::PyExc_AttributeError) != 0 {
            ffi::PyErr_Clear();
            return Ok(false);
        }
        return Err(PyErr::fetch(py));
    }
    let _val_guard = crate::OwnedPyRef(val);
    let rc = ffi::PyObject_IsTrue(_val_guard.as_ptr());
    if rc < 0 {
        return Err(PyErr::fetch(py));
    }
    Ok(rc != 0)
}

/// Fast Rust connectivity kernel called from `check_connected.py::check_net_connectivity`.
///
/// Reads `segments` directly via PyO3 FFI (zero Python tuple construction per segment),
/// combines with pre-resolved `vias_data` and `pads_data`, runs all 8 spatial-index
/// connectivity stages in native Rust, and returns:
/// `(pad_roots, edges, pad_pad_cands, custom_pad_via_cands, custom_pad_ep_cands, custom_pad_seg_cands)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn fast_net_connectivity_inner(
    py: Python<'_>,
    segments: &Bound<'_, PyAny>,
    layer_to_idx: &Bound<'_, PyDict>,
    vias_data: Vec<(f64, f64, f64, Vec<u8>, u32, u32)>,
    pads_obj: &Bound<'_, PyAny>,
    num_points: usize,
    tolerance: f64,
    strict_fragments: bool,
    via_in_pad_margin: Option<f64>,
    strict_joint_overlap: f64,
    emit_edges: bool,
    return_point_roots: bool,
    max_seg_width: Option<f64>,
    pad_base_pid: u32,
) -> PyResult<(
    Vec<u32>,
    Vec<(u32, u32)>,
    Vec<(u32, u32)>,
    Vec<(u32, u32, f64)>,
    Vec<(u32, u32, f64)>,
    Vec<(u32, u32)>,
    Vec<u32>,
)> {
    let seg_list_owned;
    let seg_list: &Bound<'_, PyList> = if let Ok(lst) = segments.downcast::<PyList>() {
        lst
    } else {
        let seq = segments.downcast::<PySequence>()?;
        seg_list_owned = seq.to_list()?;
        &seg_list_owned
    };
    let n_segs = seg_list.len();
    if num_points > u32::MAX as usize {
        return Err(pyo3::exceptions::PyValueError::new_err("num_points exceeds u32::MAX"));
    }
    if n_segs.saturating_mul(2) > num_points {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "num_points is smaller than 2 * len(segments)",
        ));
    }
    let mut segs: Vec<SegRec> = Vec::with_capacity(n_segs);
    let mut all_points: Vec<PtRec> = Vec::with_capacity(num_points);
    let mut initial_edges: Vec<(u32, u32)> = Vec::with_capacity(num_points);

    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_l = pyo3::intern!(py, "layer").as_ptr();
    let k_g = pyo3::intern!(py, "graphic").as_ptr();

    unsafe {
        let list_ptr = seg_list.as_ptr();
        let dict_ptr = layer_to_idx.as_ptr();

        // Snapshot layer_to_idx into a private exact-str -> exact-u8 (0..64) dict
        // when all entries are standard, and use ONE consistent mapping across
        // both fast and fallback paths (Codex M1 + M3).
        let mut priv_lmap: Option<crate::OwnedPyRef> = None;
        if ffi::PyDict_CheckExact(dict_ptr) != 0 {
            let raw_pm = ffi::PyDict_New();
            if raw_pm.is_null() {
                return Err(PyErr::fetch(py));
            }
            let pm_guard = crate::OwnedPyRef(raw_pm);
            let mut pos: ffi::Py_ssize_t = 0;
            let mut kp: *mut ffi::PyObject = std::ptr::null_mut();
            let mut vp: *mut ffi::PyObject = std::ptr::null_mut();
            let mut all_clean = true;
            while ffi::PyDict_Next(dict_ptr, &mut pos, &mut kp, &mut vp) != 0 {
                if ffi::PyUnicode_CheckExact(kp) == 0
                    || ffi::PyLong_CheckExact(vp) == 0
                    || ffi::PyBool_Check(vp) != 0
                {
                    all_clean = false;
                    break;
                }
                let mut ov: std::os::raw::c_int = 0;
                let lv = ffi::PyLong_AsLongLongAndOverflow(vp, &mut ov);
                if ov != 0 || !(0..64).contains(&lv) {
                    all_clean = false;
                    break;
                }
                if ffi::PyDict_SetItem(pm_guard.as_ptr(), kp, vp) != 0 {
                    ffi::PyErr_Clear();
                    all_clean = false;
                    break;
                }
            }
            if all_clean {
                priv_lmap = Some(pm_guard);
            }
        }

        let mut seg_schema = if n_segs > 0 && priv_lmap.is_some() {
            if let Some(first_item) = crate::OwnedPyRef::borrow_from_list(list_ptr, 0) {
                crate::VerifiedDictSchema::try_for_item(
                    py,
                    first_item.as_ptr(),
                    [k_g, k_l, k_sx, k_sy, k_ex, k_ey, k_w],
                )?
            } else {
                None
            }
        } else {
            None
        };

        #[inline]
        unsafe fn exact_f64_or_none(obj: *mut ffi::PyObject) -> Option<f64> {
            if obj.is_null() {
                return None;
            }
            if ffi::PyFloat_CheckExact(obj) != 0
                || (ffi::PyLong_CheckExact(obj) != 0 && ffi::PyBool_Check(obj) == 0)
            {
                let f = ffi::PyFloat_AsDouble(obj);
                if f == -1.0 && !ffi::PyErr_Occurred().is_null() {
                    ffi::PyErr_Clear();
                    return None;
                }
                return Some(f);
            }
            None
        }

        #[inline]
        unsafe fn extract_layer_u8_0_64(py: Python<'_>, val_obj: *mut ffi::PyObject) -> PyResult<u8> {
            let mut ov: std::os::raw::c_int = 0;
            let lv = ffi::PyLong_AsLongLongAndOverflow(val_obj, &mut ov);
            if lv == -1 && !ffi::PyErr_Occurred().is_null() {
                return Err(PyErr::fetch(py));
            }
            if ov != 0 || !(0..64).contains(&lv) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "segment layer index {} out of supported range 0..64",
                    lv
                )));
            }
            Ok(lv as u8)
        }

        // Pin initial segment object pointers so any list shrink, grow, or
        // in-place replacement during re-entrant Python callbacks is caught (Codex L2).
        let mut pinned_ptrs: Vec<*mut ffi::PyObject> = Vec::with_capacity(n_segs);
        let mut extract_err: Option<PyErr> = None;

        for i in 0..n_segs {
            if ffi::PyList_Size(list_ptr) != n_segs as ffi::Py_ssize_t {
                extract_err = Some(pyo3::exceptions::PyRuntimeError::new_err(
                    "segments list mutated during connectivity extraction",
                ));
                break;
            }
            let Some(item_guard) = crate::OwnedPyRef::borrow_from_list(list_ptr, i as ffi::Py_ssize_t) else {
                extract_err = Some(PyErr::fetch(py));
                break;
            };
            let item = item_guard.as_ptr();
            pinned_ptrs.push(item);

            // Fast verified-dict path for homogeneous Segment instances
            let mut used_fast = false;
            if let (Some(schema), Some(pm)) = (&seg_schema, &priv_lmap) {
                if let Some(d_guard) = schema.get_instance_dict(py, item)? {
                    let d = d_guard.as_ptr();
                    let o_g = schema.lookup(py, d, 0)?;
                    let g_fast = if o_g.is_null() || o_g == ffi::Py_False() {
                        Some(false)
                    } else if o_g == ffi::Py_True() {
                        Some(true)
                    } else {
                        None
                    };
                    if let Some(is_graphic) = g_fast {
                        if is_graphic {
                            used_fast = true;
                        } else {
                            let o_l = schema.lookup(py, d, 1)?;
                            if !o_l.is_null() && ffi::PyUnicode_CheckExact(o_l) != 0 {
                                let l_val = ffi::PyDict_GetItem(pm.as_ptr(), o_l);
                                if l_val.is_null() {
                                    extract_err = Some(pyo3::exceptions::PyKeyError::new_err(
                                        "segment layer absent from layer_to_idx",
                                    ));
                                    break;
                                }
                                let layer = ffi::PyLong_AsLong(l_val) as u8;
                                let o_sx = schema.lookup(py, d, 2)?;
                                if let Some(sx) = exact_f64_or_none(o_sx) {
                                    let o_sy = schema.lookup(py, d, 3)?;
                                    if let Some(sy) = exact_f64_or_none(o_sy) {
                                        let o_ex = schema.lookup(py, d, 4)?;
                                        if let Some(ex) = exact_f64_or_none(o_ex) {
                                            let o_ey = schema.lookup(py, d, 5)?;
                                            if let Some(ey) = exact_f64_or_none(o_ey) {
                                                let o_w = schema.lookup(py, d, 6)?;
                                                if let Some(mut w) = exact_f64_or_none(o_w) {
                                                    if let Some(mw) = max_seg_width {
                                                        if mw < w {
                                                            w = mw;
                                                        }
                                                    }
                                                    let start_id = (i * 2) as u32;
                                                    all_points.push(PtRec { x: sx, y: sy, layer, pid: start_id, size: w, ptype: PTYPE_SEG_END });
                                                    all_points.push(PtRec { x: ex, y: ey, layer, pid: start_id + 1, size: w, ptype: PTYPE_SEG_END });
                                                    initial_edges.push((start_id, start_id + 1));
                                                    segs.push(SegRec { x1: sx, y1: sy, x2: ex, y2: ey, width: w, layer, start_id });
                                                    used_fast = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if !used_fast {
                // Once we enter legacy fallback, abandon the cached VerifiedDictSchema
                // so any re-entrant class/descriptor mutation cannot go stale (Codex M2).
                seg_schema = None;

                let is_graphic = match get_bool_attr_default(py, item, k_g) {
                    Ok(v) => v,
                    Err(e) => { extract_err = Some(e); break; }
                };
                if !is_graphic {
                    let l_obj_raw = ffi::PyObject_GetAttr(item, k_l);
                    if l_obj_raw.is_null() {
                        extract_err = Some(PyErr::fetch(py));
                        break;
                    }
                    let l_obj_guard = crate::OwnedPyRef(l_obj_raw);
                    // Codex M1: use the same mapping consistently (priv_lmap if snapshotted, else dict_ptr).
                    let lookup_dict = match &priv_lmap {
                        Some(pm) => pm.as_ptr(),
                        None => dict_ptr,
                    };
                    let l_val_borrowed = ffi::PyDict_GetItemWithError(lookup_dict, l_obj_guard.as_ptr());
                    if l_val_borrowed.is_null() {
                        if !ffi::PyErr_Occurred().is_null() {
                            extract_err = Some(PyErr::fetch(py));
                        } else {
                            extract_err = Some(pyo3::exceptions::PyKeyError::new_err(
                                "segment layer absent from layer_to_idx",
                            ));
                        }
                        break;
                    }
                    // Codex H1: INCREF borrowed l_val BEFORE releasing l_obj_guard!
                    ffi::Py_INCREF(l_val_borrowed);
                    let l_val_guard = crate::OwnedPyRef(l_val_borrowed);
                    drop(l_obj_guard);
                    let layer = match extract_layer_u8_0_64(py, l_val_guard.as_ptr()) {
                        Ok(v) => v,
                        Err(e) => { extract_err = Some(e); break; }
                    };
                    drop(l_val_guard);
                    let sx = match get_f64_attr(item, k_sx) { Ok(v) => v, Err(e) => { extract_err = Some(e); break; } };
                    let sy = match get_f64_attr(item, k_sy) { Ok(v) => v, Err(e) => { extract_err = Some(e); break; } };
                    let ex = match get_f64_attr(item, k_ex) { Ok(v) => v, Err(e) => { extract_err = Some(e); break; } };
                    let ey = match get_f64_attr(item, k_ey) { Ok(v) => v, Err(e) => { extract_err = Some(e); break; } };
                    let mut w = match get_f64_attr(item, k_w) { Ok(v) => v, Err(e) => { extract_err = Some(e); break; } };
                    if let Some(mw) = max_seg_width {
                        if mw < w {
                            w = mw;
                        }
                    }
                    let start_id = (i * 2) as u32;
                    all_points.push(PtRec { x: sx, y: sy, layer, pid: start_id, size: w, ptype: PTYPE_SEG_END });
                    all_points.push(PtRec { x: ex, y: ey, layer, pid: start_id + 1, size: w, ptype: PTYPE_SEG_END });
                    initial_edges.push((start_id, start_id + 1));
                    segs.push(SegRec { x1: sx, y1: sy, x2: ex, y2: ey, width: w, layer, start_id });
                }
            }

            // Codex L2: check mutation after each item (catches final-item removal, append, or replacement).
            if ffi::PyList_Size(list_ptr) != n_segs as ffi::Py_ssize_t
                || ffi::PyList_GetItem(list_ptr, i as ffi::Py_ssize_t) != item
            {
                extract_err = Some(pyo3::exceptions::PyRuntimeError::new_err(
                    "segments list mutated during connectivity extraction",
                ));
                break;
            }
        }

        if extract_err.is_none() {
            if ffi::PyList_Size(list_ptr) != n_segs as ffi::Py_ssize_t {
                extract_err = Some(pyo3::exceptions::PyRuntimeError::new_err(
                    "segments list mutated during connectivity extraction",
                ));
            } else {
                for (idx, &orig_ptr) in pinned_ptrs.iter().enumerate() {
                    if ffi::PyList_GetItem(list_ptr, idx as ffi::Py_ssize_t) != orig_ptr {
                        extract_err = Some(pyo3::exceptions::PyRuntimeError::new_err(
                            "segments list mutated during connectivity extraction",
                        ));
                        break;
                    }
                }
            }
        }

        if let Some(e) = extract_err {
            return Err(e);
        }
    }

    // Add via points and intra-via edges
    let mut vias: Vec<ViaRec> = Vec::with_capacity(vias_data.len());
    for (x, y, size, layers, first_pid, via_idx) in vias_data {
        if (first_pid as usize).saturating_add(layers.len()) > num_points {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "via point IDs exceed num_points",
            ));
        }
        let mut mask: u64 = 0;
        let mut pid = first_pid;
        for (k, l) in layers.iter().copied().enumerate() {
            if l >= 64 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "via layer index {} out of supported range 0..64",
                    l
                )));
            }
            mask |= 1u64 << l;
            all_points.push(PtRec {
                x,
                y,
                layer: l,
                pid,
                size,
                ptype: PTYPE_VIA,
            });
            if k > 0 {
                initial_edges.push((first_pid, pid));
            }
            pid += 1;
        }
        if !layers.is_empty() {
            vias.push(ViaRec {
                x,
                y,
                size,
                layer_mask: mask,
                repr_id: first_pid,
                via_idx,
            });
        }
    }

    // Add pad points and intra-pad edges (fast zero-copy ConnPadPack or legacy list)
    let pad_pt_size = if strict_fragments { 0.0 } else { 0.4 };
    let mut pads: Vec<PadRec>;
    if let Ok(pack) = pads_obj.extract::<PyRef<'_, ConnPadPack>>() {
        pads = Vec::with_capacity(pack.templates.len());
        for tpl in &pack.templates {
            let first_pid = pad_base_pid.checked_add(tpl.first_rel).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("pad point ID overflow")
            })?;
            if (first_pid as usize).saturating_add(tpl.layers.len()) > num_points {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "pad point IDs exceed num_points",
                ));
            }
            let mut pid = first_pid;
            for (k, &l) in tpl.layers.iter().enumerate() {
                all_points.push(PtRec {
                    x: tpl.gx,
                    y: tpl.gy,
                    layer: l,
                    pid,
                    size: pad_pt_size,
                    ptype: PTYPE_PAD,
                });
                if k > 0 {
                    initial_edges.push((first_pid, pid));
                }
                pid += 1;
            }
            if !tpl.layers.is_empty() {
                pads.push(PadRec {
                    gx: tpl.gx,
                    gy: tpl.gy,
                    hx: tpl.hx,
                    hy: tpl.hy,
                    corner_r: tpl.corner_r,
                    cos_r: tpl.cos_r,
                    sin_r: tpl.sin_r,
                    layer_mask: tpl.layer_mask,
                    hole_only_mask: tpl.hole_only_mask,
                    has_custom: tpl.has_custom,
                    is_drilled: tpl.is_drilled,
                    drill_ax: tpl.drill_ax,
                    drill_ay: tpl.drill_ay,
                    drill_bx: tpl.drill_bx,
                    drill_by: tpl.drill_by,
                    drill_r: tpl.drill_r,
                    repr_id: first_pid,
                    pad_idx: tpl.pad_idx,
                    bound_r: tpl.bound_r,
                });
            }
        }
    } else {
        let pads_data: Vec<LegacyPadTuple> = pads_obj.extract()?;
        pads = Vec::with_capacity(pads_data.len());
        for (
            (gx, gy, hx, hy, corner_r, cos_r, sin_r),
            (layers, hole_only_mask, has_custom, is_drilled, first_rel, pad_idx),
            (drill_ax, drill_ay, drill_bx, drill_by, drill_r),
        ) in pads_data
        {
            let first_pid = pad_base_pid.checked_add(first_rel).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("pad point ID overflow")
            })?;
            if (first_pid as usize).saturating_add(layers.len()) > num_points {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "pad point IDs exceed num_points",
                ));
            }
            let mut mask: u64 = 0;
            let mut pid = first_pid;
            for (k, l) in layers.iter().copied().enumerate() {
                if l >= 64 {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "pad layer index {} out of supported range 0..64",
                        l
                    )));
                }
                mask |= 1u64 << l;
                all_points.push(PtRec {
                    x: gx,
                    y: gy,
                    layer: l,
                    pid,
                    size: pad_pt_size,
                    ptype: PTYPE_PAD,
                });
                if k > 0 {
                    initial_edges.push((first_pid, pid));
                }
                pid += 1;
            }
            if !layers.is_empty() {
                pads.push(PadRec {
                    gx,
                    gy,
                    hx,
                    hy,
                    corner_r,
                    cos_r,
                    sin_r,
                    layer_mask: mask,
                    hole_only_mask,
                    has_custom,
                    is_drilled,
                    drill_ax,
                    drill_ay,
                    drill_bx,
                    drill_by,
                    drill_r,
                    repr_id: first_pid,
                    pad_idx,
                    bound_r: hx.hypot(hy),
                });
            }
        }
    }

    Ok(run_connectivity_core(
        num_points,
        &all_points,
        &segs,
        &vias,
        &pads,
        &initial_edges,
        tolerance,
        strict_fragments,
        via_in_pad_margin,
        strict_joint_overlap,
        emit_edges,
        return_point_roots,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    segments,
    layer_to_idx,
    vias_data,
    pads_data,
    num_points,
    tolerance,
    strict_fragments,
    via_in_pad_margin,
    strict_joint_overlap,
    emit_edges,
    max_seg_width = None,
    pad_base_pid = 0
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn fast_net_connectivity(
    py: Python<'_>,
    segments: &Bound<'_, PyAny>,
    layer_to_idx: &Bound<'_, PyDict>,
    vias_data: Vec<(f64, f64, f64, Vec<u8>, u32, u32)>,
    pads_data: &Bound<'_, PyAny>,
    num_points: usize,
    tolerance: f64,
    strict_fragments: bool,
    via_in_pad_margin: Option<f64>,
    strict_joint_overlap: f64,
    emit_edges: bool,
    max_seg_width: Option<f64>,
    pad_base_pid: u32,
) -> PyResult<(
    Vec<u32>,
    Vec<(u32, u32)>,
    Vec<(u32, u32)>,
    Vec<(u32, u32, f64)>,
    Vec<(u32, u32, f64)>,
    Vec<(u32, u32)>,
)> {
    let (pr, edges, pp, cpv, cpe, cps, _) = fast_net_connectivity_inner(
        py,
        segments,
        layer_to_idx,
        vias_data,
        pads_data,
        num_points,
        tolerance,
        strict_fragments,
        via_in_pad_margin,
        strict_joint_overlap,
        emit_edges,
        false,
        max_seg_width,
        pad_base_pid,
    )?;
    Ok((pr, edges, pp, cpv, cpe, cps))
}

/// Wave 40D: Companion to `fast_net_connectivity` for zoned/custom-pad nets when
/// `return_graph=False`: skips emitting tens of thousands of Python `(u, v)` edge
/// tuples and returns a zero-copy 1D `uint32` NumPy array of `point_roots[0..num_points]`.
#[pyfunction]
#[pyo3(signature = (
    segments,
    layer_to_idx,
    vias_data,
    pads_data,
    num_points,
    tolerance,
    strict_fragments,
    via_in_pad_margin,
    strict_joint_overlap,
    max_seg_width = None,
    pad_base_pid = 0
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn fast_net_connectivity_roots<'py>(
    py: Python<'py>,
    segments: &Bound<'py, PyAny>,
    layer_to_idx: &Bound<'py, PyDict>,
    vias_data: Vec<(f64, f64, f64, Vec<u8>, u32, u32)>,
    pads_data: &Bound<'py, PyAny>,
    num_points: usize,
    tolerance: f64,
    strict_fragments: bool,
    via_in_pad_margin: Option<f64>,
    strict_joint_overlap: f64,
    max_seg_width: Option<f64>,
    pad_base_pid: u32,
) -> PyResult<(
    Vec<u32>,
    Vec<(u32, u32)>,
    Vec<(u32, u32, f64)>,
    Vec<(u32, u32, f64)>,
    Vec<(u32, u32)>,
    Bound<'py, numpy::PyArray1<u32>>,
)> {
    let (pr, _edges, pp, cpv, cpe, cps, point_roots) = fast_net_connectivity_inner(
        py,
        segments,
        layer_to_idx,
        vias_data,
        pads_data,
        num_points,
        tolerance,
        strict_fragments,
        via_in_pad_margin,
        strict_joint_overlap,
        false,
        true,
        max_seg_width,
        pad_base_pid,
    )?;
    let pr_arr = numpy::PyArray1::from_vec(py, point_roots);
    Ok((pr, pp, cpv, cpe, cps, pr_arr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_standard_pad_sdf_and_track_reaches() {
        // Rotated 45-deg rectangular pad 2.0 x 1.0 at (10, 20)
        let ang = 45.0_f64.to_radians();
        let pad = PadRec {
            gx: 10.0,
            gy: 20.0,
            hx: 1.0,
            hy: 0.5,
            corner_r: 0.0,
            cos_r: ang.cos(),
            sin_r: ang.sin(),
            layer_mask: 1,
            hole_only_mask: 0,
            has_custom: false,
            is_drilled: false,
            drill_ax: 10.0,
            drill_ay: 20.0,
            drill_bx: 10.0,
            drill_by: 20.0,
            drill_r: 0.0,
            repr_id: 2,
            pad_idx: 0,
            bound_r: 1.0_f64.hypot(0.5),
        };
        // Point along local +x axis (0.9mm from center) is inside!
        let px = 10.0 + 0.9 * ang.cos();
        let py = 20.0 + 0.9 * ang.sin();
        assert!(point_to_standard_pad_dist(px, py, &pad) == 0.0);
        // Point along local +y axis (0.9mm from center) is 0.4mm outside!
        let qx = 10.0 - 0.9 * ang.sin();
        let qy = 20.0 + 0.9 * ang.cos();
        assert!((point_to_standard_pad_dist(qx, qy, &pad) - 0.4).abs() < 1e-12);

        // Segment crossing the pad mid-span with both endpoints far outside
        let seg_hit = SegRec {
            x1: 5.0,
            y1: 20.0,
            x2: 15.0,
            y2: 20.0,
            width: 0.2,
            layer: 0,
            start_id: 0,
        };
        assert!(track_reaches_standard_pad(&seg_hit, &pad, 0.02));
        let seg_miss = SegRec {
            x1: 5.0,
            y1: 23.0,
            x2: 15.0,
            y2: 23.0,
            width: 0.2,
            layer: 0,
            start_id: 0,
        };
        assert!(!track_reaches_standard_pad(&seg_miss, &pad, 0.02));
    }

    #[test]
    fn test_unflashed_hole_only_and_crossing_segments() {
        // Two crossing tracks with no shared endpoint should union via X-crossing!
        let segs = vec![
            SegRec { x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0, width: 0.2, layer: 0, start_id: 0 },
            SegRec { x1: 0.0, y1: 10.0, x2: 10.0, y2: 0.0, width: 0.2, layer: 0, start_id: 2 },
        ];
        let all_points = vec![
            PtRec { x: 0.0, y: 0.0, layer: 0, pid: 0, size: 0.2, ptype: PTYPE_SEG_END },
            PtRec { x: 10.0, y: 10.0, layer: 0, pid: 1, size: 0.2, ptype: PTYPE_SEG_END },
            PtRec { x: 0.0, y: 10.0, layer: 0, pid: 2, size: 0.2, ptype: PTYPE_SEG_END },
            PtRec { x: 10.0, y: 0.0, layer: 0, pid: 3, size: 0.2, ptype: PTYPE_SEG_END },
            // Pad 0 at (0,0), Pad 1 at (10,0) with unflashed_hole_only on layer 0
            PtRec { x: 0.0, y: 0.0, layer: 0, pid: 4, size: 0.0, ptype: PTYPE_PAD },
            PtRec { x: 10.0, y: 0.0, layer: 0, pid: 5, size: 0.0, ptype: PTYPE_PAD },
        ];
        let pads = vec![
            PadRec {
                gx: 0.0, gy: 0.0, hx: 0.5, hy: 0.5, corner_r: 0.5, cos_r: 1.0, sin_r: 0.0,
                layer_mask: 1, hole_only_mask: 0, has_custom: false, is_drilled: false,
                drill_ax: 0.0, drill_ay: 0.0, drill_bx: 0.0, drill_by: 0.0, drill_r: 0.0,
                repr_id: 4, pad_idx: 0, bound_r: 0.5_f64.hypot(0.5),
            },
            PadRec {
                gx: 10.0, gy: 0.0, hx: 0.5, hy: 0.5, corner_r: 0.5, cos_r: 1.0, sin_r: 0.0,
                layer_mask: 1, hole_only_mask: 1, has_custom: false, is_drilled: true,
                drill_ax: 10.0, drill_ay: 0.0, drill_bx: 10.0, drill_by: 0.0, drill_r: 0.2,
                repr_id: 5, pad_idx: 1, bound_r: 0.5_f64.hypot(0.5),
            },
        ];
        let init_edges = vec![(0, 1), (2, 3)];
        let (roots, edges, _, _, _, _) = run_connectivity_impl(
            6, &all_points, &segs, &[], &pads, &init_edges, 0.02, true, None, 0.05, true,
        );
        assert_eq!(roots[0], roots[1], "X-crossing + drill-hole pad should connect");
        assert!(!edges.is_empty());

        // Now move seg1's endpoint to (9.65, 0.0): touches pad annulus (0.5mm radius)
        // but MISSES drill hole (0.2mm radius + 0.1mm track half-width = 0.3mm < 0.35mm)!
        let segs_miss = vec![
            SegRec { x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0, width: 0.2, layer: 0, start_id: 0 },
            SegRec { x1: 0.0, y1: 10.0, x2: 9.65, y2: 0.0, width: 0.2, layer: 0, start_id: 2 },
        ];
        let mut pts_miss = all_points.clone();
        pts_miss[3].x = 9.65;
        let (roots_miss, _, _, _, _, _) = run_connectivity_impl(
            6, &pts_miss, &segs_miss, &[], &pads, &init_edges, 0.02, true, None, 0.05, false,
        );
        assert_ne!(
            roots_miss[0], roots_miss[1],
            "unflashed_hole_only must NOT credit annulus-only contact"
        );
    }
}


/// Exact Rust twin of `beautify_stub_repair._fast_net_cyclomatic` / `_net_cycle_rank`:
/// computes the cyclomatic number `E - V + C` over one net's `(segs, vias, th_pads)`
/// with exact endpoint clustering (`tol`), via/TH-pad joining, and interior T-junction splits.
///
/// `segs`: list of `(sx, sy, ex, ey, layer_idx)`
/// `vias_and_th`: list of `(cx, cy, reach_mm)` (pre-filtered vias & TH pads)
#[pyfunction]
pub fn fast_net_cyclomatic(
    segs: Vec<(f64, f64, f64, f64, i32)>,
    vias_and_th: Vec<(f64, f64, f64)>,
    tol: f64,
) -> i64 {
    let n_segs = segs.len();
    if n_segs == 0 {
        return 0;
    }
    let n = 2 * n_segs;
    let mut px = vec![0.0f64; n];
    let mut py = vec![0.0f64; n];
    let mut pl = vec![0i32; n];
    let mut seg_lens = vec![0.0f64; n_segs];
    let mut seg_dx = vec![0.0f64; n_segs];
    let mut seg_dy = vec![0.0f64; n_segs];
    let mut seg_l2 = vec![0.0f64; n_segs];

    let ep_cell = if 2.0 * tol < 0.04 { 0.04 } else { 2.0 * tol };
    let inv_ep_cell = 1.0 / ep_cell;
    let mut ep_grid: FxHashMap<(i32, i32, i32), Vec<(usize, f64, f64)>> = FxHashMap::default();

    for (si, &(sx, sy, ex, ey, ly)) in segs.iter().enumerate() {
        let i = si << 1;
        let j = i | 1;
        px[i] = sx; py[i] = sy; pl[i] = ly;
        px[j] = ex; py[j] = ey; pl[j] = ly;
        let dx = ex - sx;
        let dy = ey - sy;
        seg_dx[si] = dx;
        seg_dy[si] = dy;
        let l2 = dx * dx + dy * dy;
        seg_l2[si] = l2;
        seg_lens[si] = if l2 > 0.0 { l2.sqrt() } else { 0.0 };
        let k1 = (ly, (sx * inv_ep_cell).floor() as i32, (sy * inv_ep_cell).floor() as i32);
        ep_grid.entry(k1).or_default().push((i, sx, sy));
        let k2 = (ly, (ex * inv_ep_cell).floor() as i32, (ey * inv_ep_cell).floor() as i32);
        ep_grid.entry(k2).or_default().push((j, ex, ey));
    }

    let mut parent: Vec<usize> = (0..n).collect();
    fn uf_find(par: &mut [usize], mut x: usize) -> usize {
        while par[x] != x {
            par[x] = par[par[x]];
            x = par[x];
        }
        x
    }

    let mut near_pairs: Vec<(f64, usize, usize)> = Vec::new();
    let keys: Vec<(i32, i32, i32)> = ep_grid.keys().copied().collect();
    for &(la, gx, gy) in &keys {
        let bkt = &ep_grid[&(la, gx, gy)];
        let blen = bkt.len();
        if blen > 1 {
            for idx1 in 0..(blen - 1) {
                let (a, xa, ya) = bkt[idx1];
                for idx2 in (idx1 + 1)..blen {
                    let (b, xb, yb) = bkt[idx2];
                    let dx = (xb - xa).abs();
                    if dx >= tol { continue; }
                    let dy = (yb - ya).abs();
                    if dy >= tol { continue; }
                    let d = dx.hypot(dy);
                    if d <= 1e-4 {
                        if (a ^ 1) != b || seg_lens[a >> 1] <= 1e-6 {
                            let ra = uf_find(&mut parent, a);
                            let rb = uf_find(&mut parent, b);
                            if ra != rb { parent[ra] = rb; }
                        }
                    } else if a < b {
                        near_pairs.push((d, a, b));
                    } else {
                        near_pairs.push((d, b, a));
                    }
                }
            }
        }
        for (dgx, dgy) in [(1, 0), (-1, 1), (0, 1), (1, 1)] {
            if let Some(nbkt) = ep_grid.get(&(la, gx + dgx, gy + dgy)) {
                for &(a, xa, ya) in bkt {
                    for &(b, xb, yb) in nbkt {
                        let dx = (xb - xa).abs();
                        if dx >= tol { continue; }
                        let dy = (yb - ya).abs();
                        if dy >= tol { continue; }
                        let d = dx.hypot(dy);
                        if d <= 1e-4 {
                            if (a ^ 1) != b || seg_lens[a >> 1] <= 1e-6 {
                                let ra = uf_find(&mut parent, a);
                                let rb = uf_find(&mut parent, b);
                                if ra != rb { parent[ra] = rb; }
                            }
                        } else if a < b {
                            near_pairs.push((d, a, b));
                        } else {
                            near_pairs.push((d, b, a));
                        }
                    }
                }
            }
        }
    }

    if !near_pairs.is_empty() {
        near_pairs.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        let mut comp_adj: FxHashMap<usize, rustc_hash::FxHashSet<usize>> = FxHashMap::default();
        for (si, &l) in seg_lens.iter().enumerate() {
            if l <= 1e-6 { continue; }
            let ru = uf_find(&mut parent, si << 1);
            let rv = uf_find(&mut parent, (si << 1) | 1);
            if ru != rv {
                comp_adj.entry(ru).or_default().insert(rv);
                comp_adj.entry(rv).or_default().insert(ru);
            }
        }
        for &(_d, a, b) in &near_pairs {
            let ra = uf_find(&mut parent, a);
            let rb = uf_find(&mut parent, b);
            if ra == rb { continue; }
            if comp_adj.get(&ra).map_or(false, |s| s.contains(&rb)) {
                continue;
            }
            let len_a = comp_adj.get(&ra).map_or(0, |s| s.len());
            let len_b = comp_adj.get(&rb).map_or(0, |s| s.len());
            let (small, big) = if len_a < len_b { (ra, rb) } else { (rb, ra) };
            parent[small] = big;
            if let Some(s_nbrs) = comp_adj.remove(&small) {
                for &nb in &s_nbrs {
                    if nb == big { continue; }
                    if let Some(nb_set) = comp_adj.get_mut(&nb) {
                        nb_set.remove(&small);
                        nb_set.insert(big);
                    }
                }
                let b_nbrs = comp_adj.entry(big).or_default();
                for nb in s_nbrs {
                    if nb != big && nb != small {
                        b_nbrs.insert(nb);
                    }
                }
                b_nbrs.remove(&small);
                b_nbrs.remove(&big);
            }
        }
    }

    if !vias_and_th.is_empty() {
        let inv_pcell = 0.5f64;
        let mut pt_grid: FxHashMap<(i32, i32), Vec<usize>> = FxHashMap::default();
        for i in 0..n {
            let k = ((px[i] * inv_pcell).floor() as i32, (py[i] * inv_pcell).floor() as i32);
            pt_grid.entry(k).or_default().push(i);
        }
        for &(cx, cy, reach) in &vias_and_th {
            let reach_sq = reach * reach;
            let gx0 = ((cx - reach) * inv_pcell).floor() as i32;
            let gx1 = ((cx + reach) * inv_pcell).floor() as i32;
            let gy0 = ((cy - reach) * inv_pcell).floor() as i32;
            let gy1 = ((cy + reach) * inv_pcell).floor() as i32;
            let mut r0: Option<usize> = None;
            for gx in gx0..=gx1 {
                for gy in gy0..=gy1 {
                    if let Some(bkt) = pt_grid.get(&(gx, gy)) {
                        for &idx_p in bkt {
                            let dx = px[idx_p] - cx;
                            let dy = py[idx_p] - cy;
                            if dx * dx + dy * dy < reach_sq {
                                if let Some(root0) = r0 {
                                    let rk = uf_find(&mut parent, idx_p);
                                    if rk != root0 {
                                        parent[rk] = root0;
                                    }
                                } else {
                                    r0 = Some(uf_find(&mut parent, idx_p));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Collect distinct endpoint cluster representatives
    let mut ep_roots = vec![0usize; n];
    let mut rep_idx_map: FxHashMap<usize, usize> = FxHashMap::default();
    let mut rep_xy: Vec<(f64, f64)> = Vec::new();
    let mut rep_layers: Vec<u64> = Vec::new();
    let mut rep_extra_layers: FxHashMap<usize, Vec<i32>> = FxHashMap::default();
    for i in 0..n {
        let r = uf_find(&mut parent, i);
        ep_roots[i] = r;
        let ly = pl[i];
        let ridx = *rep_idx_map.entry(r).or_insert_with(|| {
            let k = rep_xy.len();
            rep_xy.push((px[i], py[i]));
            rep_layers.push(0u64);
            k
        });
        if (0..64).contains(&ly) {
            rep_layers[ridx] |= 1u64 << (ly as u32);
        } else {
            let v = rep_extra_layers.entry(ridx).or_default();
            if !v.contains(&ly) { v.push(ly); }
        }
    }

    let v_count = rep_xy.len();
    let mut rep_grid: FxHashMap<(i32, i32, i32), Vec<(usize, f64, f64)>> = FxHashMap::default();
    let mut rep_by_layer: FxHashMap<i32, Vec<(usize, f64, f64)>> = FxHashMap::default();
    for k in 0..v_count {
        let (cx, cy) = rep_xy[k];
        let rgx = cx.floor() as i32;
        let rgy = cy.floor() as i32;
        let mut mask = rep_layers[k];
        while mask != 0 {
            let ly = mask.trailing_zeros() as i32;
            mask &= mask - 1;
            rep_grid.entry((ly, rgx, rgy)).or_default().push((k, cx, cy));
            rep_by_layer.entry(ly).or_default().push((k, cx, cy));
        }
        if let Some(exl) = rep_extra_layers.get(&k) {
            for &ly in exl {
                rep_grid.entry((ly, rgx, rgy)).or_default().push((k, cx, cy));
                rep_by_layer.entry(ly).or_default().push((k, cx, cy));
            }
        }
    }

    // Match check_connected.point_on_segment + points_match (Chebyshev < end_tol)
    #[inline]
    fn point_on_seg(cx: f64, cy: f64, sx: f64, sy: f64, ex: f64, ey: f64, seg_tol: f64) -> bool {
        let dx = ex - sx;
        let dy = ey - sy;
        let l2 = dx * dx + dy * dy;
        let d = if l2 < 1e-12 {
            (cx - sx).hypot(cy - sy)
        } else {
            let t = (((cx - sx) * dx + (cy - sy) * dy) / l2).clamp(0.0, 1.0);
            let px = sx + t * dx;
            let py = sy + t * dy;
            (cx - px).hypot(cy - py)
        };
        d <= seg_tol
    }
    #[inline]
    fn pts_match(ax: f64, ay: f64, bx: f64, by: f64, t: f64) -> bool {
        (ax - bx).abs() < t && (ay - by).abs() < t
    }

    let mut cpar: Vec<usize> = (0..v_count).collect();
    let mut extra_e: i64 = 0;
    let mut seen_splits: Vec<usize> = Vec::new();

    for (si, &(sx, sy, ex, ey, ly)) in segs.iter().enumerate() {
        let i2 = si << 1;
        let ra_idx = rep_idx_map[&ep_roots[i2]];
        let rb_idx = rep_idx_map[&ep_roots[i2 | 1]];
        let mut u = uf_find(&mut cpar, ra_idx);
        let v = uf_find(&mut cpar, rb_idx);
        if u != v {
            cpar[u] = v;
            u = v;
        }
        let l = seg_lens[si];
        if l <= 1e-6 {
            continue;
        }
        let Some(layer_reps) = rep_by_layer.get(&ly) else {
            continue;
        };
        let seg_tol = if tol < 0.45 * l { tol } else { 0.45 * l };
        let end_tol = if seg_tol > 1e-4 { seg_tol } else { 1e-4 };
        let sminx = sx.min(ex) - seg_tol;
        let smaxx = sx.max(ex) + seg_tol;
        let sminy = sy.min(ey) - seg_tol;
        let smaxy = sy.max(ey) + seg_tol;
        let gx0 = sminx.floor() as i32;
        let gx1 = smaxx.floor() as i32;
        let gy0 = sminy.floor() as i32;
        let gy1 = smaxy.floor() as i32;
        let n_cells = ((gx1 as i64 - gx0 as i64 + 1) * (gy1 as i64 - gy0 as i64 + 1)) as usize;
        seen_splits.clear();
        if n_cells > layer_reps.len() {
            for &(rk, cx, cy) in layer_reps {
                if rk == ra_idx || rk == rb_idx { continue; }
                if cx < sminx || cx > smaxx || cy < sminy || cy > smaxy { continue; }
                if point_on_seg(cx, cy, sx, sy, ex, ey, seg_tol)
                    && !pts_match(cx, cy, sx, sy, end_tol)
                    && !pts_match(cx, cy, ex, ey, end_tol)
                {
                    if !seen_splits.contains(&rk) {
                        seen_splits.push(rk);
                    }
                }
            }
        } else {
            for gx in gx0..=gx1 {
                for gy in gy0..=gy1 {
                    if let Some(bkt) = rep_grid.get(&(ly, gx, gy)) {
                        for &(rk, cx, cy) in bkt {
                            if rk == ra_idx || rk == rb_idx { continue; }
                            if cx < sminx || cx > smaxx || cy < sminy || cy > smaxy { continue; }
                            if point_on_seg(cx, cy, sx, sy, ex, ey, seg_tol)
                                && !pts_match(cx, cy, sx, sy, end_tol)
                                && !pts_match(cx, cy, ex, ey, end_tol)
                            {
                                if !seen_splits.contains(&rk) {
                                    seen_splits.push(rk);
                                }
                            }
                        }
                    }
                }
            }
        }
        if !seen_splits.is_empty() {
            extra_e += seen_splits.len() as i64;
            for &rk in &seen_splits {
                let wr = uf_find(&mut cpar, rk);
                if u != wr {
                    cpar[wr] = u;
                }
            }
        }
    }

    let mut comp_roots = rustc_hash::FxHashSet::default();
    for k in 0..v_count {
        comp_roots.insert(uf_find(&mut cpar, k));
    }
    let e_total = (n_segs as i64) + extra_e;
    let c_total = comp_roots.len() as i64;
    e_total - (v_count as i64) + c_total
}

/// Exact Rust twin of `via_reduce.py:_fast_net_components` for analytic pads.
/// Inputs:
/// - `segs`: `(x1, y1, x2, y2, hw, layer_idx)`
/// - `vias`: `(x, y, vr, layer_mask)`
/// - `pads`: `(gx, gy, sx, sy, shape_code, rratio, rot_deg, flashed_mask, is_th, drill_ax, drill_ay, drill_bx, drill_by, drill_r, cons_r)`
/// - `tol`: tolerance mm
/// Returns `(pad_roots, seg_roots, via_roots)` where roots are canonical indices in `0..(np+ns+nv)`.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn fast_net_components_rs(
    segs: Vec<(f64, f64, f64, f64, f64, u32)>,
    vias: Vec<(f64, f64, f64, u64)>,
    pads: Vec<((f64, f64, f64, f64, u8, f64, f64, f64), (u64, bool, f64, f64, f64, f64, f64))>,
    tol: f64,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let np = pads.len();
    let ns = segs.len();
    let nv = vias.len();
    let tot = np + ns + nv;
    if tot == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut par: Vec<usize> = (0..tot).collect();
    #[inline]
    fn uf_find(par: &mut [usize], mut x: usize) -> usize {
        while par[x] != x {
            par[x] = par[par[x]];
            x = par[x];
        }
        x
    }
    #[inline]
    fn uf_union(par: &mut [usize], a: usize, b: usize) {
        let ra = uf_find(par, a);
        let rb = uf_find(par, b);
        if ra != rb {
            par[ra] = rb;
        }
    }
    let inv_cell = 0.5f64;
    let mut seg_grid: rustc_hash::FxHashMap<(u32, i32, i32), Vec<usize>> = rustc_hash::FxHashMap::default();
    let mut seg_boxes: Vec<(f64, f64, f64, f64, f64)> = Vec::with_capacity(ns);
    for (i, &(x1, y1, x2, y2, hw_s, sl)) in segs.iter().enumerate() {
        let hw = hw_s + tol + 0.05;
        let sx0 = x1.min(x2);
        let sx1 = x1.max(x2);
        let sy0 = y1.min(y2);
        let sy1 = y1.max(y2);
        seg_boxes.push((sx0, sx1, sy0, sy1, hw_s));
        let gx0 = ((sx0 - hw) * inv_cell).floor() as i32;
        let gx1 = ((sx1 + hw) * inv_cell).floor() as i32;
        let gy0 = ((sy0 - hw) * inv_cell).floor() as i32;
        let gy1 = ((sy1 + hw) * inv_cell).floor() as i32;
        for gx in gx0..=gx1 {
            for gy in gy0..=gy1 {
                seg_grid.entry((sl, gx, gy)).or_default().push(i);
            }
        }
    }
    // 1. Segment-segment contacts on same layer
    for (i, &(x1, y1, x2, y2, hwi, sl)) in segs.iter().enumerate() {
        for &(px, py) in &[(x1, y1), (x2, y2)] {
            let bx = (px * inv_cell).floor() as i32;
            let by = (py * inv_cell).floor() as i32;
            if let Some(bucket) = seg_grid.get(&(sl, bx, by)) {
                for &j in bucket {
                    if j == i || uf_find(&mut par, np + i) == uf_find(&mut par, np + j) {
                        continue;
                    }
                    let (bx0, bx1, by0, by1, hwj) = seg_boxes[j];
                    let r = hwi + hwj + tol;
                    if px < bx0 - r || px > bx1 + r || py < by0 - r || py > by1 + r {
                        continue;
                    }
                    let (jx1, jy1, jx2, jy2, _, _) = segs[j];
                    if crate::obstacle_map::pt_seg_dist_f64(px, py, jx1, jy1, jx2, jy2) <= r {
                        uf_union(&mut par, np + i, np + j);
                    }
                }
            }
        }
    }
    // Pad spatial grid if np > 16
    let use_pgrid = np > 16;
    let mut pgrid: rustc_hash::FxHashMap<(i32, i32), Vec<usize>> = rustc_hash::FxHashMap::default();
    if use_pgrid {
        for (pi, p) in pads.iter().enumerate() {
            let (pdx, pdy, pr) = ((p.0).0, (p.0).1, (p.0).7);
            let gx0 = ((pdx - pr) * inv_cell).floor() as i32;
            let gx1 = ((pdx + pr) * inv_cell).floor() as i32;
            let gy0 = ((pdy - pr) * inv_cell).floor() as i32;
            let gy1 = ((pdy + pr) * inv_cell).floor() as i32;
            for gx in gx0..=gx1 {
                for gy in gy0..=gy1 {
                    pgrid.entry((gx, gy)).or_default().push(pi);
                }
            }
        }
    }
    // 2. Via-segment and via-pad contacts
    let mut seen_vp: Vec<usize> = Vec::new();
    let mut seen_mark: Vec<u32> = if use_pgrid { vec![0u32; np] } else { Vec::new() };
    let mut mark_gen: u32 = 0;
    for (k, &(vx, vy, vr, v_mask)) in vias.iter().enumerate() {
        let vk_idx = np + ns + k;
        let bx = (vx * inv_cell).floor() as i32;
        let by = (vy * inv_cell).floor() as i32;
        let mut m = v_mask;
        while m != 0 {
            let lyr = m.trailing_zeros();
            m &= m - 1;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(bucket) = seg_grid.get(&(lyr, bx + dx, by + dy)) {
                        for &i in bucket {
                            if uf_find(&mut par, vk_idx) == uf_find(&mut par, np + i) {
                                continue;
                            }
                            let (bx0, bx1, by0, by1, hw_s) = seg_boxes[i];
                            let r = vr + hw_s + tol;
                            if vx < bx0 - r || vx > bx1 + r || vy < by0 - r || vy > by1 + r {
                                continue;
                            }
                            let (sx1, sy1, sx2, sy2, _, _) = segs[i];
                            if crate::obstacle_map::pt_seg_dist_f64(vx, vy, sx1, sy1, sx2, sy2) <= r {
                                uf_union(&mut par, vk_idx, np + i);
                            }
                        }
                    }
                }
            }
        }
        let check_pad = |pi: usize, par: &mut [usize]| {
            let ((pdx, pdy, sx, sy, sh, rr, rot, pr), (fl_mask, is_th, dax, day, dbx, dby, dr)) = pads[pi];
            if (vx - pdx).abs() > pr + vr || (vy - pdy).abs() > pr + vr {
                return;
            }
            if (v_mask & fl_mask) != 0 {
                let d = crate::obstacle_map::seg_pad_edge_dist_analytic(vx, vy, vx, vy, pdx, pdy, sx, sy, sh, rr, rot);
                if d <= vr + 1e-4 {
                    uf_union(par, vk_idx, pi);
                }
            } else if is_th && dr > 0.0 {
                let d = crate::obstacle_map::pt_seg_dist_f64(vx, vy, dax, day, dbx, dby) - dr;
                if d <= vr + 1e-4 {
                    uf_union(par, vk_idx, pi);
                }
            }
        };
        if use_pgrid {
            mark_gen = mark_gen.wrapping_add(1);
            seen_vp.clear();
            let gx0 = ((vx - vr) * inv_cell).floor() as i32;
            let gx1 = ((vx + vr) * inv_cell).floor() as i32;
            let gy0 = ((vy - vr) * inv_cell).floor() as i32;
            let gy1 = ((vy + vr) * inv_cell).floor() as i32;
            for gx in gx0..=gx1 {
                for gy in gy0..=gy1 {
                    if let Some(pb) = pgrid.get(&(gx, gy)) {
                        for &pi in pb {
                            if seen_mark[pi] != mark_gen {
                                seen_mark[pi] = mark_gen;
                                seen_vp.push(pi);
                            }
                        }
                    }
                }
            }
            for &pi in &seen_vp {
                check_pad(pi, &mut par);
            }
        } else {
            for pi in 0..np {
                check_pad(pi, &mut par);
            }
        }
    }
    // 3. Pad-segment contacts
    // Collect active segment layers mask so TH pads only scan layers that actually have segments
    let mut all_seg_layers: u64 = 0;
    for &(_, _, _, _, _, sl) in &segs {
        if sl < 64 {
            all_seg_layers |= 1u64 << sl;
        }
    }
    for (pi, &((pdx, pdy, sx, sy, sh, rr, rot, pr), (fl_mask, is_th, dax, day, dbx, dby, dr))) in pads.iter().enumerate() {
        let scan_mask = if is_th && dr > 0.0 { all_seg_layers } else { fl_mask & all_seg_layers };
        if scan_mask == 0 {
            continue;
        }
        let gx0 = ((pdx - pr) * inv_cell).floor() as i32;
        let gx1 = ((pdx + pr) * inv_cell).floor() as i32;
        let gy0 = ((pdy - pr) * inv_cell).floor() as i32;
        let gy1 = ((pdy + pr) * inv_cell).floor() as i32;
        let mut m = scan_mask;
        while m != 0 {
            let lyr = m.trailing_zeros();
            m &= m - 1;
            let is_fl = ((fl_mask >> lyr) & 1) != 0;
            for gx in gx0..=gx1 {
                for gy in gy0..=gy1 {
                    if let Some(bucket) = seg_grid.get(&(lyr, gx, gy)) {
                        for &i in bucket {
                            if uf_find(&mut par, pi) == uf_find(&mut par, np + i) {
                                continue;
                            }
                            let (bx0, bx1, by0, by1, hw) = seg_boxes[i];
                            if pdx < bx0 - pr - hw || pdx > bx1 + pr + hw || pdy < by0 - pr - hw || pdy > by1 + pr + hw {
                                continue;
                            }
                            let (sx1, sy1, sx2, sy2, _, _) = segs[i];
                            if is_fl {
                                if crate::obstacle_map::seg_pad_edge_dist_analytic(sx1, sy1, sx2, sy2, pdx, pdy, sx, sy, sh, rr, rot) <= hw + 1e-4 {
                                    uf_union(&mut par, pi, np + i);
                                }
                            } else if crate::obstacle_map::seg_seg_dist_f64(sx1, sy1, sx2, sy2, dax, day, dbx, dby) <= dr + hw + 1e-4 {
                                uf_union(&mut par, pi, np + i);
                            }
                        }
                    }
                }
            }
        }
    }
    let pad_roots = (0..np).map(|i| uf_find(&mut par, i)).collect();
    let seg_roots = (0..ns).map(|i| uf_find(&mut par, np + i)).collect();
    let via_roots = (0..nv).map(|i| uf_find(&mut par, np + ns + i)).collect();
    (pad_roots, seg_roots, via_roots)
}

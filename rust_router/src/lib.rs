//! Grid-based A* PCB Router - Rust implementation for speed.
//!
//! This is a high-performance implementation of the grid router algorithm.
//! It's designed to be called from Python via PyO3 bindings.

use pyo3::prelude::*;
use numpy::PyReadonlyArray2;
use rustc_hash::FxHashSet;
use std::collections::HashMap;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;  // v0.17.3: return freed pages to OS

mod types;
mod geometry_kernels;
mod clearance_index;
mod sexpr_fast;
mod obstacle_map;
mod router;
mod dubins;
mod pose_router;
mod lane_search;
mod pair_search;
mod plan_search;
mod lattice_route;
mod ends_kernel;
mod ends_nbhd;
mod cage;

pub use clearance_index::SpatialClearanceIndex;
pub use obstacle_map::{GridObstacleMap, ProximityField};
pub use router::GridRouter;
pub use pose_router::PoseRouter;

/// Word-level rectangle occupancy test on a row-padded bitset covering
/// `[bmin_x..=bmax_x, bmin_y..=bmax_y]`. Bit-for-bit identical to testing
/// every `(x, y)` in `[qx0..=qx1] x [qy0..=qy1]`.
#[inline]
fn bitset_rect_hits(
    bits: &[u64],
    layer_base: usize,
    row_words: usize,
    bmin_x: i64,
    bmax_x: i64,
    bmin_y: i64,
    bmax_y: i64,
    qx0: i64,
    qx1: i64,
    qy0: i64,
    qy1: i64,
) -> bool {
    let x0 = qx0.max(bmin_x);
    let x1 = qx1.min(bmax_x);
    let y0 = qy0.max(bmin_y);
    let y1 = qy1.min(bmax_y);
    if x0 > x1 || y0 > y1 {
        return false;
    }
    let dx0 = (x0 - bmin_x) as usize;
    let dx1 = (x1 - bmin_x) as usize;
    let w0 = dx0 >> 6;
    let w1 = dx1 >> 6;
    let lo_mask = !0u64 << (dx0 & 63);
    let hi_mask = !0u64 >> (63 - (dx1 & 63));
    let ry0 = (y0 - bmin_y) as usize;
    let ry1 = (y1 - bmin_y) as usize;
    if w0 == w1 {
        let mask = lo_mask & hi_mask;
        for ry in ry0..=ry1 {
            if bits[layer_base + ry * row_words + w0] & mask != 0 {
                return true;
            }
        }
        return false;
    }
    for ry in ry0..=ry1 {
        let rb = layer_base + ry * row_words;
        if bits[rb + w0] & lo_mask != 0 {
            return true;
        }
        for wi in (w0 + 1)..w1 {
            if bits[rb + wi] != 0 {
                return true;
            }
        }
        if bits[rb + w1] & hi_mask != 0 {
            return true;
        }
    }
    false
}

/// Core pure-Rust implementation of `identify_blocking_obstacles` so it can be
/// unit-tested and fuzzed directly under `cargo test`.
fn identify_blocking_obstacles_impl(
    blocked: &[[i64; 3]],
    segments: &[[i64; 6]],
    vias: &[[i64; 3]],
    pads: &[[i64; 6]],
    expansion_grid: i64,
    via_expansion_grid: i64,
    num_layers: i64,
) -> HashMap<i64, i64> {
    let mut counts: HashMap<i64, i64> = HashMap::new();
    if blocked.is_empty() {
        return counts;
    }

    // Compute global bounding box and check whether fast bitset path applies.
    let mut gmin_x = i64::MAX;
    let mut gmax_x = i64::MIN;
    let mut gmin_y = i64::MAX;
    let mut gmax_y = i64::MIN;
    let mut all_layers_valid = num_layers > 0 && num_layers <= 64;
    for b in blocked {
        let (x, y, l) = (b[0], b[1], b[2]);
        if x < gmin_x { gmin_x = x; }
        if x > gmax_x { gmax_x = x; }
        if y < gmin_y { gmin_y = y; }
        if y > gmax_y { gmax_y = y; }
        if l < 0 || l >= num_layers {
            all_layers_valid = false;
        }
    }

    let gw = gmax_x.saturating_sub(gmin_x).saturating_add(1);
    let gh = gmax_y.saturating_sub(gmin_y).saturating_add(1);
    let use_fast = all_layers_valid
        && gw > 0 && gh > 0
        && gw <= 4096 && gh <= 4096
        && expansion_grid >= 0
        && via_expansion_grid >= 0;

    if use_fast {
        let nl = num_layers as usize;
        let row_words = ((gw as usize) + 63) >> 6;
        let words_per_layer = (gh as usize) * row_words;
        // Layers 0..nl are per-layer bitsets; index `nl` is the union across all layers (for vias).
        let mut bits = vec![0u64; (nl + 1) * words_per_layer];
        let mut lbox = vec![(i64::MAX, i64::MIN, i64::MAX, i64::MIN); nl];
        let any_base = nl * words_per_layer;

        for b in blocked {
            let (x, y, l) = (b[0], b[1], b[2] as usize);
            let lb = &mut lbox[l];
            if x < lb.0 { lb.0 = x; }
            if x > lb.1 { lb.1 = x; }
            if y < lb.2 { lb.2 = y; }
            if y > lb.3 { lb.3 = y; }
            let dx = (x - gmin_x) as usize;
            let dy = (y - gmin_y) as usize;
            let w_off = dy * row_words + (dx >> 6);
            let bit = 1u64 << (dx & 63);
            bits[l * words_per_layer + w_off] |= bit;
            bits[any_base + w_off] |= bit;
        }

        // Segments: per-layer bbox prefilter + Bresenham + word-level rect_hits.
        let e = expansion_grid;
        for seg in segments {
            let (gx1, gy1, gx2, gy2, layer, net) =
                (seg[0], seg[1], seg[2], seg[3], seg[4], seg[5]);
            if layer < 0 || layer >= num_layers {
                continue;
            }
            let l = layer as usize;
            let (lmin_x, lmax_x, lmin_y, lmax_y) = lbox[l];
            if lmin_x > lmax_x {
                continue;
            }
            if gx1.max(gx2).saturating_add(e) < lmin_x
                || gx1.min(gx2).saturating_sub(e) > lmax_x
                || gy1.max(gy2).saturating_add(e) < lmin_y
                || gy1.min(gy2).saturating_sub(e) > lmax_y
            {
                continue;
            }
            let layer_base = l * words_per_layer;
            let dx = (gx2 - gx1).abs();
            let dy = (gy2 - gy1).abs();
            let sx = if gx1 < gx2 { 1 } else { -1 };
            let sy = if gy1 < gy2 { 1 } else { -1 };
            let mut err = dx - dy;
            let (mut gx, mut gy) = (gx1, gy1);
            let mut hit = false;
            loop {
                if bitset_rect_hits(
                    &bits, layer_base, row_words, gmin_x, gmax_x, gmin_y, gmax_y,
                    gx.saturating_sub(e), gx.saturating_add(e),
                    gy.saturating_sub(e), gy.saturating_add(e),
                ) {
                    hit = true;
                    break;
                }
                if gx == gx2 && gy == gy2 {
                    break;
                }
                let e2 = 2 * err;
                if e2 > -dy {
                    err -= dy;
                    gx += sx;
                }
                if e2 < dx {
                    err += dx;
                    gy += sy;
                }
            }
            if hit {
                *counts.entry(net).or_insert(0) += 1;
            }
        }

        // Vias span all layers: single word-level rect check on `any_base`!
        let ve = via_expansion_grid;
        for v in vias {
            let (gx, gy, net) = (v[0], v[1], v[2]);
            if bitset_rect_hits(
                &bits, any_base, row_words, gmin_x, gmax_x, gmin_y, gmax_y,
                gx.saturating_sub(ve), gx.saturating_add(ve),
                gy.saturating_sub(ve), gy.saturating_add(ve),
            ) {
                *counts.entry(net).or_insert(0) += 1;
            }
        }

        // Pads: per-pad expansion rect on layers in layer_mask.
        for p in pads {
            let (gx, gy, ex_x, ex_y, net, mask) =
                (p[0], p[1], p[2], p[3], p[4], p[5]);
            if ex_x < 0 || ex_y < 0 {
                continue;
            }
            let qx0 = gx.saturating_sub(ex_x);
            let qx1 = gx.saturating_add(ex_x);
            let qy0 = gy.saturating_sub(ex_y);
            let qy1 = gy.saturating_add(ex_y);
            if qx1 < gmin_x || qx0 > gmax_x || qy1 < gmin_y || qy0 > gmax_y {
                continue;
            }
            let mut hit = false;
            for l in 0..nl {
                if (mask >> l) & 1 == 0 {
                    continue;
                }
                if lbox[l].0 > lbox[l].1 {
                    continue;
                }
                if bitset_rect_hits(
                    &bits, l * words_per_layer, row_words, gmin_x, gmax_x, gmin_y, gmax_y,
                    qx0, qx1, qy0, qy1,
                ) {
                    hit = true;
                    break;
                }
            }
            if hit {
                *counts.entry(net).or_insert(0) += 1;
            }
        }

        return counts;
    }

    // Exact general fallback (extreme spans >4096 or unusual layers).
    let mut blocked_set: FxHashSet<(i64, i64, i64)> =
        FxHashSet::with_capacity_and_hasher(blocked.len(), Default::default());
    for b in blocked {
        blocked_set.insert((b[0], b[1], b[2]));
    }

    let e = expansion_grid;
    for seg in segments {
        let (gx1, gy1, gx2, gy2, layer, net) =
            (seg[0], seg[1], seg[2], seg[3], seg[4], seg[5]);
        if e < 0
            || gx1.max(gx2).saturating_add(e) < gmin_x
            || gx1.min(gx2).saturating_sub(e) > gmax_x
            || gy1.max(gy2).saturating_add(e) < gmin_y
            || gy1.min(gy2).saturating_sub(e) > gmax_y
        {
            continue;
        }
        let dx = (gx2 - gx1).abs();
        let dy = (gy2 - gy1).abs();
        let sx = if gx1 < gx2 { 1 } else { -1 };
        let sy = if gy1 < gy2 { 1 } else { -1 };
        let mut err = dx - dy;
        let (mut gx, mut gy) = (gx1, gy1);
        let mut hit = false;
        loop {
            'nb: for ex in -e..=e {
                for ey in -e..=e {
                    if blocked_set.contains(&(gx + ex, gy + ey, layer)) {
                        hit = true;
                        break 'nb;
                    }
                }
            }
            if hit || (gx == gx2 && gy == gy2) {
                break;
            }
            let e2 = 2 * err;
            if e2 > -dy {
                err -= dy;
                gx += sx;
            }
            if e2 < dx {
                err += dx;
                gy += sy;
            }
        }
        if hit {
            *counts.entry(net).or_insert(0) += 1;
        }
    }

    let ve = via_expansion_grid;
    if ve >= 0 {
        for v in vias {
            let (gx, gy, net) = (v[0], v[1], v[2]);
            if gx.saturating_add(ve) < gmin_x
                || gx.saturating_sub(ve) > gmax_x
                || gy.saturating_add(ve) < gmin_y
                || gy.saturating_sub(ve) > gmax_y
            {
                continue;
            }
            let mut hit = false;
            'via: for layer in 0..num_layers {
                for ex in -ve..=ve {
                    for ey in -ve..=ve {
                        if blocked_set.contains(&(gx + ex, gy + ey, layer)) {
                            hit = true;
                            break 'via;
                        }
                    }
                }
            }
            if hit {
                *counts.entry(net).or_insert(0) += 1;
            }
        }
    }

    for p in pads {
        let (gx, gy, ex_x, ex_y, net, mask) =
            (p[0], p[1], p[2], p[3], p[4], p[5]);
        if ex_x < 0 || ex_y < 0
            || gx.saturating_add(ex_x) < gmin_x
            || gx.saturating_sub(ex_x) > gmax_x
            || gy.saturating_add(ex_y) < gmin_y
            || gy.saturating_sub(ex_y) > gmax_y
        {
            continue;
        }
        let mut hit = false;
        'pad: for layer in 0..num_layers.min(64) {
            if (mask >> layer) & 1 == 0 {
                continue;
            }
            for ex in -ex_x..=ex_x {
                for ey in -ex_y..=ex_y {
                    if blocked_set.contains(&(gx + ex, gy + ey, layer)) {
                        hit = true;
                        break 'pad;
                    }
                }
            }
        }
        if hit {
            *counts.entry(net).or_insert(0) += 1;
        }
    }

    counts
}

/// Convert a 2D numpy i64 array with `K` columns into a `Vec<[i64; K]>` using a
/// contiguous slice copy when possible.
#[inline]
fn to_fixed_rows<const K: usize>(arr: &numpy::ndarray::ArrayView2<'_, i64>) -> Vec<[i64; K]> {
    let n = arr.nrows();
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    if let Some(sl) = arr.as_slice() {
        if arr.ncols() == K {
            for c in sl.chunks_exact(K) {
                let mut row = [0i64; K];
                row.copy_from_slice(c);
                out.push(row);
            }
            return out;
        }
    }
    for r in arr.rows() {
        let mut row = [0i64; K];
        for i in 0..K {
            row[i] = r[i];
        }
        out.push(row);
    }
    out
}

/// Identify which nets' copper overlaps a set of blocked grid cells, returning
/// net_id -> count (how many of the net's segments/vias/pads touch the blocked
/// frontier). Rust port of single_ended_routing._identify_blocking_obstacles
/// (the rip-up blocking analysis), which was a hot Python loop.
///
/// Inputs (all grid-integer; Python pre-computes grid coords / expansions):
///   blocked:  N x 3  (gx, gy, layer)
///   segments: M x 6  (gx1, gy1, gx2, gy2, layer, net_id)   foreign only
///   vias:     V x 3  (gx, gy, net_id)                       foreign only
///   pads:     P x 6  (gx, gy, exp_x, exp_y, net_id, layer_mask)  foreign, net!=0
/// Each segment/via/pad contributes at most 1 to its net (first overlapping
/// cell), matching the Python break-on-first-hit semantics exactly.
#[pyfunction]
fn identify_blocking_obstacles(
    blocked: PyReadonlyArray2<i64>,
    segments: PyReadonlyArray2<i64>,
    vias: PyReadonlyArray2<i64>,
    pads: PyReadonlyArray2<i64>,
    expansion_grid: i64,
    via_expansion_grid: i64,
    num_layers: i64,
) -> HashMap<i64, i64> {
    let b_rows = to_fixed_rows::<3>(&blocked.as_array());
    if b_rows.is_empty() {
        return HashMap::new();
    }
    let s_rows = to_fixed_rows::<6>(&segments.as_array());
    let v_rows = to_fixed_rows::<3>(&vias.as_array());
    let p_rows = to_fixed_rows::<6>(&pads.as_array());
    identify_blocking_obstacles_impl(
        &b_rows,
        &s_rows,
        &v_rows,
        &p_rows,
        expansion_grid,
        via_expansion_grid,
        num_layers,
    )
}

/// Python module
#[pymodule]
fn grid_router(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<GridObstacleMap>()?;
    m.add_class::<ProximityField>()?;
    m.add_class::<SpatialClearanceIndex>()?;
    m.add_class::<GridRouter>()?;
    m.add_class::<PoseRouter>()?;
    m.add_function(wrap_pyfunction!(sexpr_fast::assert_balanced_sexpr_fast, m)?)?;
    m.add_function(wrap_pyfunction!(sexpr_fast::strip_segments_fast, m)?)?;
    m.add_function(wrap_pyfunction!(sexpr_fast::strip_vias_fast, m)?)?;
    m.add_function(wrap_pyfunction!(identify_blocking_obstacles, m)?)?;
    m.add_function(wrap_pyfunction!(lane_search::lane_search, m)?)?;
    m.add_function(wrap_pyfunction!(pair_search::pair_search, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::capsule_spans, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::capsule_cells, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::point_segment_distances, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::poly_keepout_cells, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::component_labels, m)?)?;
    m.add_function(wrap_pyfunction!(plan_search::plan_search, m)?)?;
    m.add_function(wrap_pyfunction!(lattice_route::lattice_route, m)?)?;
    m.add_function(wrap_pyfunction!(cage::cage_test, m)?)?;
    m.add_function(wrap_pyfunction!(cage::far_cage_test, m)?)?;
    m.add_class::<lattice_route::LatticeState>()?;
    m.add_class::<ends_kernel::EndsKernel>()?;
    m.add_class::<ends_nbhd::EndsNbhd>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_identify(
        blocked: &[[i64; 3]],
        segments: &[[i64; 6]],
        vias: &[[i64; 3]],
        pads: &[[i64; 6]],
        expansion_grid: i64,
        via_expansion_grid: i64,
        num_layers: i64,
    ) -> HashMap<i64, i64> {
        let mut blocked_set: FxHashSet<(i64, i64, i64)> = FxHashSet::default();
        for b in blocked {
            blocked_set.insert((b[0], b[1], b[2]));
        }
        let mut counts: HashMap<i64, i64> = HashMap::new();
        let e = expansion_grid;
        for row in segments {
            let (gx1, gy1, gx2, gy2, layer, net) =
                (row[0], row[1], row[2], row[3], row[4], row[5]);
            let dx = (gx2 - gx1).abs();
            let dy = (gy2 - gy1).abs();
            let sx = if gx1 < gx2 { 1 } else { -1 };
            let sy = if gy1 < gy2 { 1 } else { -1 };
            let mut err = dx - dy;
            let (mut gx, mut gy) = (gx1, gy1);
            let mut hit = false;
            loop {
                'nb: for ex in -e..=e {
                    for ey in -e..=e {
                        if blocked_set.contains(&(gx + ex, gy + ey, layer)) {
                            hit = true;
                            break 'nb;
                        }
                    }
                }
                if hit || (gx == gx2 && gy == gy2) {
                    break;
                }
                let e2 = 2 * err;
                if e2 > -dy { err -= dy; gx += sx; }
                if e2 < dx { err += dx; gy += sy; }
            }
            if hit { *counts.entry(net).or_insert(0) += 1; }
        }
        let ve = via_expansion_grid;
        for row in vias {
            let (gx, gy, net) = (row[0], row[1], row[2]);
            let mut hit = false;
            'via: for layer in 0..num_layers {
                for ex in -ve..=ve {
                    for ey in -ve..=ve {
                        if blocked_set.contains(&(gx + ex, gy + ey, layer)) {
                            hit = true;
                            break 'via;
                        }
                    }
                }
            }
            if hit { *counts.entry(net).or_insert(0) += 1; }
        }
        for row in pads {
            let (gx, gy, ex_x, ex_y, net, mask) =
                (row[0], row[1], row[2], row[3], row[4], row[5]);
            let mut hit = false;
            'pad: for layer in 0..num_layers {
                if (mask >> layer) & 1 == 0 { continue; }
                for ex in -ex_x..=ex_x {
                    for ey in -ex_y..=ex_y {
                        if blocked_set.contains(&(gx + ex, gy + ey, layer)) {
                            hit = true;
                            break 'pad;
                        }
                    }
                }
            }
            if hit { *counts.entry(net).or_insert(0) += 1; }
        }
        counts
    }

    #[test]
    fn identify_blocking_obstacles_fuzz_parity() {
        let mut s: u64 = 0x1D34_5678_9ABC_DEF0;
        let mut range = |lo: i64, hi: i64| -> i64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            lo + (s % (hi - lo + 1) as u64) as i64
        };

        for trial in 0..500 {
            let nl = range(1, 6);
            let nb = range(0, 79) as usize;
            let mut blocked = Vec::with_capacity(nb);
            for _ in 0..nb {
                blocked.push([range(-150, 150), range(-150, 150), range(0, nl - 1)]);
            }
            let ns = range(0, 39) as usize;
            let mut segs = Vec::with_capacity(ns);
            for _ in 0..ns {
                segs.push([
                    range(-170, 170), range(-170, 170),
                    range(-170, 170), range(-170, 170),
                    range(0, nl - 1), range(1, 15),
                ]);
            }
            let nv = range(0, 29) as usize;
            let mut vias = Vec::with_capacity(nv);
            for _ in 0..nv {
                vias.push([range(-170, 170), range(-170, 170), range(1, 15)]);
            }
            let np = range(0, 29) as usize;
            let mut pads = Vec::with_capacity(np);
            for _ in 0..np {
                pads.push([
                    range(-170, 170), range(-170, 170),
                    range(0, 8), range(0, 8),
                    range(1, 15), range(1, (1i64 << nl) - 1),
                ]);
            }
            let e = range(0, 6);
            let ve = range(0, 8);
            let fast = identify_blocking_obstacles_impl(&blocked, &segs, &vias, &pads, e, ve, nl);
            let slow = reference_identify(&blocked, &segs, &vias, &pads, e, ve, nl);
            assert_eq!(fast, slow, "mismatch on trial {}", trial);
        }
    }
}

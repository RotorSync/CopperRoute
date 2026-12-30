//! Grid-based A* PCB Router - Rust implementation for speed.
//!
//! This is a high-performance implementation of the grid router algorithm.
//! It's designed to be called from Python via PyO3 bindings.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use rustc_hash::FxHashSet;
use std::collections::HashMap;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;  // v0.17.3: return freed pages to OS

mod types;
mod fill_kernels;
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
mod connectivity;
mod cleanup_kernels;
mod underpad;

pub use clearance_index::SpatialClearanceIndex;
pub use obstacle_map::{GridObstacleMap, ProximityField};
pub use router::{FrontierSearch, GridRouter};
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

/// Core pure-Rust split implementation of `identify_blocking_obstacles`
/// (Wave 65): builds the blocked-cell bitset (or HashSet fallback) ONCE,
/// skips any obstacle with `Some(net) == exclude_net_id`, and returns
/// `(counts_copper, counts_pads)` in a single pass with zero NumPy boolean
/// mask copies.
fn identify_blocking_obstacles_split_impl(
    blocked: &[[i64; 3]],
    segments: &[[i64; 6]],
    vias: &[[i64; 3]],
    pads: &[[i64; 6]],
    exclude_net_id: Option<i64>,
    expansion_grid: i64,
    via_expansion_grid: i64,
    num_layers: i64,
) -> (HashMap<i64, i64>, HashMap<i64, i64>) {
    let mut counts_copper: HashMap<i64, i64> = HashMap::new();
    let mut counts_pads: HashMap<i64, i64> = HashMap::new();
    if blocked.is_empty() {
        return (counts_copper, counts_pads);
    }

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

        let e = expansion_grid;
        for seg in segments {
            let (gx1, gy1, gx2, gy2, layer, net) =
                (seg[0], seg[1], seg[2], seg[3], seg[4], seg[5]);
            if exclude_net_id == Some(net) {
                continue;
            }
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
            let dx_u = (gx2 as i128 - gx1 as i128).unsigned_abs();
            let dy_u = (gy2 as i128 - gy1 as i128).unsigned_abs();
            let mut hit = false;
            if dx_u.max(dy_u) <= 16_384 {
                let dx = dx_u as i64;
                let dy = dy_u as i64;
                let sx: i64 = if gx1 < gx2 { 1 } else { -1 };
                let sy: i64 = if gy1 < gy2 { 1 } else { -1 };
                let mut err = dx - dy;
                let (mut gx, mut gy) = (gx1, gy1);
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
            } else {
                // Extreme segment length (> 16,384 cells, e.g. i64::MIN..0):
                // fast-forward exact Bresenham to the layer bbox window in O(1)
                // using overflow-free i128/u128 arithmetic, or scan blocked cells
                // directly if the expansion e itself is huge.
                let x1 = gx1 as i128;
                let y1 = gy1 as i128;
                let ei = e as i128;
                let sx: i128 = if gx1 < gx2 { 1 } else { -1 };
                let sy: i128 = if gy1 < gy2 { 1 } else { -1 };
                let (k_lo, k_hi) = if dx_u >= dy_u {
                    let a = (lmin_x as i128 - ei - x1) * sx;
                    let b = (lmax_x as i128 + ei - x1) * sx;
                    (a.min(b).max(0), a.max(b).min(dx_u as i128))
                } else {
                    let a = (lmin_y as i128 - ei - y1) * sy;
                    let b = (lmax_y as i128 + ei - y1) * sy;
                    (a.min(b).max(0), a.max(b).min(dy_u as i128))
                };
                if k_lo <= k_hi {
                    if k_hi - k_lo <= 16_384 {
                        for k in k_lo..=k_hi {
                            let (gx_i, gy_i) = if dx_u >= dy_u {
                                let m = bresenham_minor_at_step(dx_u, dy_u, k as u128) as i128;
                                (x1 + k * sx, y1 + m * sy)
                            } else {
                                let m = bresenham_minor_at_step(dy_u, dx_u, k as u128) as i128;
                                (x1 + m * sx, y1 + k * sy)
                            };
                            let qx0 = (gx_i - ei).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                            let qx1 = (gx_i + ei).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                            let qy0 = (gy_i - ei).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                            let qy1 = (gy_i + ei).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                            if bitset_rect_hits(
                                &bits, layer_base, row_words, gmin_x, gmax_x, gmin_y, gmax_y,
                                qx0, qx1, qy0, qy1,
                            ) {
                                hit = true;
                                break;
                            }
                        }
                    } else {
                        for b in blocked {
                            if b[2] == layer
                                && bresenham_segment_hits_point(gx1, gy1, gx2, gy2, e, b[0], b[1])
                            {
                                hit = true;
                                break;
                            }
                        }
                    }
                }
            }
            if hit {
                *counts_copper.entry(net).or_insert(0) += 1;
            }
        }

        let ve = via_expansion_grid;
        for v in vias {
            let (gx, gy, net) = (v[0], v[1], v[2]);
            if exclude_net_id == Some(net) {
                continue;
            }
            if bitset_rect_hits(
                &bits, any_base, row_words, gmin_x, gmax_x, gmin_y, gmax_y,
                gx.saturating_sub(ve), gx.saturating_add(ve),
                gy.saturating_sub(ve), gy.saturating_add(ve),
            ) {
                *counts_copper.entry(net).or_insert(0) += 1;
            }
        }

        for p in pads {
            let (gx, gy, ex_x, ex_y, net, mask) =
                (p[0], p[1], p[2], p[3], p[4], p[5]);
            if exclude_net_id == Some(net) {
                continue;
            }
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
            let mut m = (mask as u64) & (if nl == 64 { u64::MAX } else { (1u64 << nl) - 1 });
            let mut hit = false;
            while m != 0 {
                let l = m.trailing_zeros() as usize;
                m &= m - 1;
                let (lmin_x, lmax_x, lmin_y, lmax_y) = lbox[l];
                if lmin_x > lmax_x || qx1 < lmin_x || qx0 > lmax_x || qy1 < lmin_y || qy0 > lmax_y {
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
                *counts_pads.entry(net).or_insert(0) += 1;
            }
        }
        return (counts_copper, counts_pads);
    }

    // Fallback for huge spans (>4096 cells), >64 layers, or out-of-range layer ids.
    let mut blocked_set: FxHashSet<(i64, i64, i64)> =
        FxHashSet::with_capacity_and_hasher(blocked.len(), Default::default());
    for b in blocked {
        blocked_set.insert((b[0], b[1], b[2]));
    }
    let gmin_xi = gmin_x as i128;
    let gmax_xi = gmax_x as i128;
    let gmin_yi = gmin_y as i128;
    let gmax_yi = gmax_y as i128;
    let n_blocked_i128 = blocked.len() as i128;

    let e = expansion_grid;
    for seg in segments {
        let (gx1, gy1, gx2, gy2, layer, net) =
            (seg[0], seg[1], seg[2], seg[3], seg[4], seg[5]);
        if exclude_net_id == Some(net) {
            continue;
        }
        if e < 0
            || gx1.max(gx2).saturating_add(e) < gmin_x
            || gx1.min(gx2).saturating_sub(e) > gmax_x
            || gy1.max(gy2).saturating_add(e) < gmin_y
            || gy1.min(gy2).saturating_sub(e) > gmax_y
        {
            continue;
        }
        let dx_u = (gx2 as i128 - gx1 as i128).unsigned_abs();
        let dy_u = (gy2 as i128 - gy1 as i128).unsigned_abs();
        let mut hit = false;
        if dx_u.max(dy_u) <= 4_096 && e <= 8 {
            let dx = dx_u as i64;
            let dy = dy_u as i64;
            let sx: i64 = if gx1 < gx2 { 1 } else { -1 };
            let sy: i64 = if gy1 < gy2 { 1 } else { -1 };
            let mut err = dx - dy;
            let (mut gx, mut gy) = (gx1, gy1);
            let ei = e as i128;
            loop {
                let x0 = (gx as i128 - ei).max(gmin_xi);
                let x1 = (gx as i128 + ei).min(gmax_xi);
                let y0 = (gy as i128 - ei).max(gmin_yi);
                let y1 = (gy as i128 + ei).min(gmax_yi);
                if x0 <= x1 && y0 <= y1 {
                    'nb: for cx in (x0 as i64)..=(x1 as i64) {
                        for cy in (y0 as i64)..=(y1 as i64) {
                            if blocked_set.contains(&(cx, cy, layer)) {
                                hit = true;
                                break 'nb;
                            }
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
        } else {
            for b in blocked {
                if b[2] == layer
                    && bresenham_segment_hits_point(gx1, gy1, gx2, gy2, e, b[0], b[1])
                {
                    hit = true;
                    break;
                }
            }
        }
        if hit {
            *counts_copper.entry(net).or_insert(0) += 1;
        }
    }

    let ve = via_expansion_grid;
    if ve >= 0 && num_layers > 0 {
        let vei = ve as i128;
        let nl_i128 = num_layers as i128;
        for v in vias {
            let (gx, gy, net) = (v[0], v[1], v[2]);
            if exclude_net_id == Some(net) {
                continue;
            }
            let x0 = (gx as i128 - vei).max(gmin_xi);
            let x1 = (gx as i128 + vei).min(gmax_xi);
            let y0 = (gy as i128 - vei).max(gmin_yi);
            let y1 = (gy as i128 + vei).min(gmax_yi);
            if x0 > x1 || y0 > y1 {
                continue;
            }
            let mut hit = false;
            let probes = (x1 - x0 + 1)
                .saturating_mul(y1 - y0 + 1)
                .saturating_mul(nl_i128);
            if probes <= n_blocked_i128 {
                'via: for layer in 0..num_layers {
                    for cx in (x0 as i64)..=(x1 as i64) {
                        for cy in (y0 as i64)..=(y1 as i64) {
                            if blocked_set.contains(&(cx, cy, layer)) {
                                hit = true;
                                break 'via;
                            }
                        }
                    }
                }
            } else {
                for b in blocked {
                    if b[2] >= 0
                        && b[2] < num_layers
                        && (b[0] as i128) >= x0
                        && (b[0] as i128) <= x1
                        && (b[1] as i128) >= y0
                        && (b[1] as i128) <= y1
                    {
                        hit = true;
                        break;
                    }
                }
            }
            if hit {
                *counts_copper.entry(net).or_insert(0) += 1;
            }
        }
    }

    let pad_nl = num_layers.min(64);
    if pad_nl > 0 {
        for p in pads {
            let (gx, gy, ex_x, ex_y, net, mask) =
                (p[0], p[1], p[2], p[3], p[4], p[5]);
            if exclude_net_id == Some(net) {
                continue;
            }
            if ex_x < 0 || ex_y < 0 {
                continue;
            }
            let x0 = (gx as i128 - ex_x as i128).max(gmin_xi);
            let x1 = (gx as i128 + ex_x as i128).min(gmax_xi);
            let y0 = (gy as i128 - ex_y as i128).max(gmin_yi);
            let y1 = (gy as i128 + ex_y as i128).min(gmax_yi);
            if x0 > x1 || y0 > y1 {
                continue;
            }
            let umask = (mask as u64)
                & (if pad_nl == 64 { u64::MAX } else { (1u64 << (pad_nl as u32)) - 1 });
            if umask == 0 {
                continue;
            }
            let mut hit = false;
            let probes = (x1 - x0 + 1)
                .saturating_mul(y1 - y0 + 1)
                .saturating_mul(umask.count_ones() as i128);
            if probes <= n_blocked_i128 {
                let mut m = umask;
                'pad: while m != 0 {
                    let layer = m.trailing_zeros() as i64;
                    m &= m - 1;
                    for cx in (x0 as i64)..=(x1 as i64) {
                        for cy in (y0 as i64)..=(y1 as i64) {
                            if blocked_set.contains(&(cx, cy, layer)) {
                                hit = true;
                                break 'pad;
                            }
                        }
                    }
                }
            } else {
                for b in blocked {
                    if b[2] >= 0
                        && b[2] < pad_nl
                        && ((umask >> (b[2] as u32)) & 1 != 0)
                        && (b[0] as i128) >= x0
                        && (b[0] as i128) <= x1
                        && (b[1] as i128) >= y0
                        && (b[1] as i128) <= y1
                    {
                        hit = true;
                        break;
                    }
                }
            }
            if hit {
                *counts_pads.entry(net).or_insert(0) += 1;
            }
        }
    }

    (counts_copper, counts_pads)
}

/// Exact overflow-free Bresenham minor-axis step count at major-axis step `k`.
/// Matches the canonical integer Bresenham recurrence (`err = dx - dy`;
/// `if 2*err > -dy { err -= dy; gx += sx }`; `if 2*err < dx { err += dx; gy += sy }`)
/// identically for both `dx >= dy` and `dy > dx` across all `i64` endpoints.
#[inline]
fn bresenham_minor_at_step(d_maj: u128, d_min: u128, k: u128) -> u128 {
    if d_maj == 0 || k == 0 {
        return 0;
    }
    let p = k * d_min;
    let q = p / d_maj;
    let rem = p % d_maj;
    q + u128::from(2 * rem >= d_maj + 1)
}

/// Exact O(1) overflow-free hit test: does the integer Bresenham segment from
/// `(gx1, gy1)` to `(gx2, gy2)` expanded by Chebyshev radius `e` cover `(bx, by)`?
#[inline]
fn bresenham_segment_hits_point(
    gx1: i64,
    gy1: i64,
    gx2: i64,
    gy2: i64,
    e: i64,
    bx: i64,
    by: i64,
) -> bool {
    if e < 0 {
        return false;
    }
    let x1 = gx1 as i128;
    let y1 = gy1 as i128;
    let x2 = gx2 as i128;
    let y2 = gy2 as i128;
    let ei = e as i128;
    let bxi = bx as i128;
    let byi = by as i128;
    let dx = (x2 - x1).unsigned_abs();
    let dy = (y2 - y1).unsigned_abs();
    if dx == 0 && dy == 0 {
        return (x1 - bxi).abs() <= ei && (y1 - byi).abs() <= ei;
    }
    let sx: i128 = if x1 < x2 { 1 } else { -1 };
    let sy: i128 = if y1 < y2 { 1 } else { -1 };
    if dx >= dy {
        let center = (bxi - x1) * sx;
        let k_lo = (center - ei).max(0);
        let k_hi = (center + ei).min(dx as i128);
        if k_lo > k_hi {
            return false;
        }
        let m_lo = bresenham_minor_at_step(dx, dy, k_lo as u128) as i128;
        let m_hi = bresenham_minor_at_step(dx, dy, k_hi as u128) as i128;
        let ya = y1 + m_lo * sy;
        let yb = y1 + m_hi * sy;
        ya.max(yb) >= byi - ei && ya.min(yb) <= byi + ei
    } else {
        let center = (byi - y1) * sy;
        let k_lo = (center - ei).max(0);
        let k_hi = (center + ei).min(dy as i128);
        if k_lo > k_hi {
            return false;
        }
        let m_lo = bresenham_minor_at_step(dy, dx, k_lo as u128) as i128;
        let m_hi = bresenham_minor_at_step(dy, dx, k_hi as u128) as i128;
        let xa = x1 + m_lo * sx;
        let xb = x1 + m_hi * sx;
        xa.max(xb) >= bxi - ei && xa.min(xb) <= bxi + ei
    }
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
    let (mut copper, pads_c) = identify_blocking_obstacles_split_impl(
        blocked, segments, vias, pads, None, expansion_grid, via_expansion_grid, num_layers,
    );
    for (k, v) in pads_c {
        *copper.entry(k).or_insert(0) += v;
    }
    copper
}

#[inline]
fn validate_2d_cols(arr: &PyReadonlyArray2<i64>, expected: usize, name: &str) -> PyResult<()> {
    use numpy::PyUntypedArrayMethods;
    let shape = arr.shape();
    if shape.len() != 2 || shape[1] != expected {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{} must have {} columns, got {}",
            name,
            expected,
            shape.get(1).copied().unwrap_or(0)
        )));
    }
    Ok(())
}

/// Zero-copy slice borrow for aligned C-contiguous `(N, K)` i64 NumPy arrays,
/// with a byte-stride `ptr::read_unaligned` copy fallback that safely handles
/// unaligned buffers, non-integral byte strides (e.g. `(25, 8)`), Fortran-order
/// layouts, and reversed/negative strides without ever calling `.as_array()`.
enum FixedRowsView<'a, const K: usize> {
    Borrowed(&'a [[i64; K]]),
    Owned(Vec<[i64; K]>),
}

impl<'a, const K: usize> FixedRowsView<'a, K> {
    #[inline]
    fn from_pyarray(arr: &'a PyReadonlyArray2<'a, i64>, name: &str) -> PyResult<Self> {
        use numpy::PyUntypedArrayMethods;
        validate_2d_cols(arr, K, name)?;
        let n = arr.shape()[0];
        if n == 0 {
            return Ok(Self::Borrowed(&[]));
        }
        let arr_ptr = arr.as_array_ptr();
        let raw_ptr = unsafe { (*arr_ptr).data as *const u8 };
        if raw_ptr.is_null() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{} has null data pointer",
                name
            )));
        }
        let strides = arr.strides();
        let item_sz = std::mem::size_of::<i64>() as isize;
        let item_align = std::mem::align_of::<i64>();
        let row_bytes = (K as isize) * item_sz;
        if (raw_ptr as usize) % item_align == 0
            && strides[1] == item_sz
            && (n == 1 || strides[0] == row_bytes)
        {
            let total_bytes = n
                .checked_mul(K)
                .and_then(|v| v.checked_mul(std::mem::size_of::<i64>()));
            if total_bytes.map_or(false, |b| b <= isize::MAX as usize) {
                // SAFETY: `raw_ptr` is non-null, aligned to `align_of::<i64>()` (== `align_of::<[i64; K]>()`,
                // C-contiguous across all `n * K` elements), and borrowed for `'a` under `PyReadonlyArray2`.
                let slice = unsafe { std::slice::from_raw_parts(raw_ptr as *const [i64; K], n) };
                return Ok(Self::Borrowed(slice));
            }
        }
        let mut out: Vec<[i64; K]> = Vec::new();
        out.try_reserve_exact(n).map_err(|_| {
            pyo3::exceptions::PyMemoryError::new_err(format!(
                "failed to allocate {} rows for {}",
                n, name
            ))
        })?;
        let s0 = strides[0];
        let s1 = strides[1];
        for r in 0..n {
            let r_off = (r as isize).checked_mul(s0).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("{} row stride overflow", name))
            })?;
            let mut row = [0i64; K];
            for c in 0..K {
                let c_off = (c as isize).checked_mul(s1).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!("{} col stride overflow", name))
                })?;
                let off = r_off.checked_add(c_off).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!("{} byte offset overflow", name))
                })?;
                row[c] = unsafe { std::ptr::read_unaligned(raw_ptr.offset(off) as *const i64) };
            }
            out.push(row);
        }
        Ok(Self::Owned(out))
    }

    #[inline]
    fn as_slice(&self) -> &[[i64; K]] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Fast Rust implementation of `identify_blocking_obstacles`.
///
/// Accepts pre-packed int64 numpy arrays:
/// - `blocked`:  (B, 3) of [gx, gy, layer]
/// - `segments`: (S, 6) of [gx1, gy1, gx2, gy2, layer, net_id]
/// - `vias`:     (V, 3) of [gx, gy, net_id]
/// - `pads`:     (P, 6) of [gx, gy, ex_x, ex_y, net_id, layer_mask]
///
/// Returns `{net_id: hit_count}` matching the Python loop semantics.
#[pyfunction]
fn identify_blocking_obstacles(
    blocked: PyReadonlyArray2<i64>,
    segments: PyReadonlyArray2<i64>,
    vias: PyReadonlyArray2<i64>,
    pads: PyReadonlyArray2<i64>,
    expansion_grid: i64,
    via_expansion_grid: i64,
    num_layers: i64,
) -> PyResult<HashMap<i64, i64>> {
    validate_2d_cols(&blocked, 3, "blocked")?;
    validate_2d_cols(&segments, 6, "segments")?;
    validate_2d_cols(&vias, 3, "vias")?;
    validate_2d_cols(&pads, 6, "pads")?;
    let b_view = FixedRowsView::<3>::from_pyarray(&blocked, "blocked")?;
    if b_view.as_slice().is_empty() {
        return Ok(HashMap::new());
    }
    let s_view = FixedRowsView::<6>::from_pyarray(&segments, "segments")?;
    let v_view = FixedRowsView::<3>::from_pyarray(&vias, "vias")?;
    let p_view = FixedRowsView::<6>::from_pyarray(&pads, "pads")?;
    Ok(identify_blocking_obstacles_impl(
        b_view.as_slice(),
        s_view.as_slice(),
        v_view.as_slice(),
        p_view.as_slice(),
        expansion_grid,
        via_expansion_grid,
        num_layers,
    ))
}

/// Single-pass split blocking obstacle analysis (Wave 65):
/// accepts full-board `(segments, vias, pads)` arrays plus `exclude_net_id`,
/// builds the blocked-cell bitset ONCE, skips `exclude_net_id` in Rust (zero
/// NumPy boolean mask copies), and returns `(counts_copper, counts_pads)`.
#[pyfunction]
fn identify_blocking_obstacles_split_rs(
    blocked: PyReadonlyArray2<i64>,
    segments: PyReadonlyArray2<i64>,
    vias: PyReadonlyArray2<i64>,
    pads: PyReadonlyArray2<i64>,
    exclude_net_id: i64,
    expansion_grid: i64,
    via_expansion_grid: i64,
    num_layers: i64,
) -> PyResult<(HashMap<i64, i64>, HashMap<i64, i64>)> {
    validate_2d_cols(&blocked, 3, "blocked")?;
    validate_2d_cols(&segments, 6, "segments")?;
    validate_2d_cols(&vias, 3, "vias")?;
    validate_2d_cols(&pads, 6, "pads")?;
    let b_view = FixedRowsView::<3>::from_pyarray(&blocked, "blocked")?;
    if b_view.as_slice().is_empty() {
        return Ok((HashMap::new(), HashMap::new()));
    }
    let s_view = FixedRowsView::<6>::from_pyarray(&segments, "segments")?;
    let v_view = FixedRowsView::<3>::from_pyarray(&vias, "vias")?;
    let p_view = FixedRowsView::<6>::from_pyarray(&pads, "pads")?;
    Ok(identify_blocking_obstacles_split_impl(
        b_view.as_slice(),
        s_view.as_slice(),
        v_view.as_slice(),
        p_view.as_slice(),
        Some(exclude_net_id),
        expansion_grid,
        via_expansion_grid,
        num_layers,
    ))
}

#[inline]
unsafe fn py_exact_real_to_grid(obj: *mut pyo3::ffi::PyObject, inv_step: f64) -> Option<i64> {
    let val: f64 = if pyo3::ffi::PyFloat_CheckExact(obj) != 0 {
        let f = pyo3::ffi::PyFloat_AsDouble(obj);
        if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
            pyo3::ffi::PyErr_Clear();
            return None;
        }
        f
    } else if pyo3::ffi::PyLong_CheckExact(obj) != 0 && pyo3::ffi::PyBool_Check(obj) == 0 {
        let mut overflow: std::os::raw::c_int = 0;
        let iv = pyo3::ffi::PyLong_AsLongLongAndOverflow(obj, &mut overflow);
        if overflow != 0 || (iv == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
            pyo3::ffi::PyErr_Clear();
            return None;
        }
        if iv.unsigned_abs() > 1_000_000_000_000_000u64 {
            return None;
        }
        iv as f64
    } else {
        return None;
    };
    if !val.is_finite() {
        return None;
    }
    let prod = val * inv_step;
    if !prod.is_finite() || prod.abs() >= 4_503_599_627_370_496.0 {
        return None;
    }
    Some(prod.round_ties_even() as i64)
}

#[inline]
unsafe fn py_exact_i64(obj: *mut pyo3::ffi::PyObject) -> Option<i64> {
    if pyo3::ffi::PyLong_CheckExact(obj) == 0 || pyo3::ffi::PyBool_Check(obj) != 0 {
        return None;
    }
    let mut overflow: std::os::raw::c_int = 0;
    let iv = pyo3::ffi::PyLong_AsLongLongAndOverflow(obj, &mut overflow);
    if overflow != 0 || (iv == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
        pyo3::ffi::PyErr_Clear();
        return None;
    }
    Some(iv)
}

/// Fast C-speed abi3 packer for `_identify_blocking_obstacles`'s `(segs_all, vias_all)`
/// int64 grid arrays (Wave 65). Reuses `VerifiedDictSchema` (rejecting custom
/// metaclasses, `__getattribute__`/`__getattr__`, descriptors, and custom `__dict__`),
/// pins list items with `OwnedPyRef::borrow_from_list`, snapshots `layer_map` into a
/// private exact-str/exact-i64 dict, and converts each field immediately after lookup
/// so no borrowed pointer ever spans a re-entrant operation. Returns `None` on any
/// non-standard input so Python falls back seamlessly.
#[pyfunction]
fn pack_blocking_copper_rs<'py>(
    py: Python<'py>,
    segments: &Bound<'py, PyAny>,
    vias: &Bound<'py, PyAny>,
    seg_cls: &Bound<'py, PyAny>,
    via_cls: &Bound<'py, PyAny>,
    layer_map: &Bound<'py, PyAny>,
    inv_step: &Bound<'py, PyAny>,
) -> PyResult<Option<(Py<numpy::PyArray2<i64>>, Py<numpy::PyArray2<i64>>)>> {
    use numpy::ndarray::Array2;
    use numpy::IntoPyArray;

    unsafe {
        let segs_ptr = segments.as_ptr();
        let vias_ptr = vias.as_ptr();
        let seg_cls_ptr = seg_cls.as_ptr() as *mut pyo3::ffi::PyTypeObject;
        let via_cls_ptr = via_cls.as_ptr() as *mut pyo3::ffi::PyTypeObject;
        let lmap_ptr = layer_map.as_ptr();
        let inv_ptr = inv_step.as_ptr();

        if pyo3::ffi::PyList_CheckExact(segs_ptr) == 0
            || pyo3::ffi::PyList_CheckExact(vias_ptr) == 0
            || pyo3::ffi::PyType_Check(seg_cls.as_ptr()) == 0
            || pyo3::ffi::PyType_Check(via_cls.as_ptr()) == 0
            || pyo3::ffi::PyDict_CheckExact(lmap_ptr) == 0
        {
            return Ok(None);
        }

        let inv_f: f64 = if pyo3::ffi::PyFloat_CheckExact(inv_ptr) != 0 {
            let f = pyo3::ffi::PyFloat_AsDouble(inv_ptr);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            f
        } else if pyo3::ffi::PyLong_CheckExact(inv_ptr) != 0 && pyo3::ffi::PyBool_Check(inv_ptr) == 0 {
            let Some(iv) = py_exact_i64(inv_ptr) else { return Ok(None); };
            if iv.unsigned_abs() > 1_000_000_000_000_000u64 {
                return Ok(None);
            }
            iv as f64
        } else {
            return Ok(None);
        };
        if !inv_f.is_finite() {
            return Ok(None);
        }

        // Snapshot layer_map into a private Rust-owned dict containing ONLY exact
        // str keys and exact i64 values so subsequent lookups cannot be mutated or
        // trigger arbitrary Python __eq__/__hash__ callbacks.
        let priv_lmap_raw = pyo3::ffi::PyDict_New();
        if priv_lmap_raw.is_null() {
            return Err(PyErr::fetch(py));
        }
        let priv_lmap = OwnedPyRef(priv_lmap_raw);
        let mut pos: pyo3::ffi::Py_ssize_t = 0;
        let mut k_ptr: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        let mut v_ptr: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        while pyo3::ffi::PyDict_Next(lmap_ptr, &mut pos, &mut k_ptr, &mut v_ptr) != 0 {
            if pyo3::ffi::PyUnicode_CheckExact(k_ptr) == 0 || py_exact_i64(v_ptr).is_none() {
                return Ok(None);
            }
            if pyo3::ffi::PyDict_SetItem(priv_lmap.as_ptr(), k_ptr, v_ptr) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
        }

        let k_layer = pyo3::intern!(py, "layer").as_ptr();
        let k_sx = pyo3::intern!(py, "start_x").as_ptr();
        let k_sy = pyo3::intern!(py, "start_y").as_ptr();
        let k_ex = pyo3::intern!(py, "end_x").as_ptr();
        let k_ey = pyo3::intern!(py, "end_y").as_ptr();
        let k_nid = pyo3::intern!(py, "net_id").as_ptr();
        let k_vx = pyo3::intern!(py, "x").as_ptr();
        let k_vy = pyo3::intern!(py, "y").as_ptr();

        let n_segs_in = pyo3::ffi::PyList_Size(segs_ptr);
        if n_segs_in < 0 {
            pyo3::ffi::PyErr_Clear();
            return Ok(None);
        }
        let n_segs_u = n_segs_in as usize;
        let Some(seg_cap) = n_segs_u.checked_mul(6) else {
            return Ok(None);
        };
        let mut seg_buf: Vec<i64> = Vec::new();
        if seg_buf.try_reserve_exact(seg_cap).is_err() {
            return Ok(None);
        }

        if n_segs_u > 0 {
            let Some(first_seg) = OwnedPyRef::borrow_from_list(segs_ptr, 0) else {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            };
            if pyo3::ffi::Py_TYPE(first_seg.as_ptr()) != seg_cls_ptr {
                return Ok(None);
            }
            let Ok(Some(seg_schema)) = VerifiedDictSchema::try_for_item(
                py,
                first_seg.as_ptr(),
                [k_layer, k_sx, k_sy, k_ex, k_ey, k_nid],
            ) else {
                return Ok(None);
            };
            drop(first_seg);

            for i in 0..n_segs_u {
                if pyo3::ffi::PyList_Size(segs_ptr) != n_segs_in {
                    return Ok(None);
                }
                let Some(item) = OwnedPyRef::borrow_from_list(segs_ptr, i as pyo3::ffi::Py_ssize_t)
                else {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                };
                let Ok(Some(d_guard)) = seg_schema.get_instance_dict(py, item.as_ptr()) else {
                    return Ok(None);
                };
                let d = d_guard.as_ptr();
                // Convert each field immediately after its own lookup so no borrowed
                // value pointer can ever be invalidated by a later dict lookup.
                let Ok(o_layer) = seg_schema.lookup(py, d, 0) else {
                    return Ok(None);
                };
                if o_layer.is_null() || pyo3::ffi::PyUnicode_CheckExact(o_layer) == 0 {
                    return Ok(None);
                }
                let o_li = pyo3::ffi::PyDict_GetItem(priv_lmap.as_ptr(), o_layer);
                if o_li.is_null() {
                    continue;
                }
                let Some(li) = py_exact_i64(o_li) else {
                    return Ok(None);
                };
                let Ok(o_sx) = seg_schema.lookup(py, d, 1) else { return Ok(None); };
                if o_sx.is_null() { return Ok(None); }
                let Some(gx1) = py_exact_real_to_grid(o_sx, inv_f) else { return Ok(None); };

                let Ok(o_sy) = seg_schema.lookup(py, d, 2) else { return Ok(None); };
                if o_sy.is_null() { return Ok(None); }
                let Some(gy1) = py_exact_real_to_grid(o_sy, inv_f) else { return Ok(None); };

                let Ok(o_ex) = seg_schema.lookup(py, d, 3) else { return Ok(None); };
                if o_ex.is_null() { return Ok(None); }
                let Some(gx2) = py_exact_real_to_grid(o_ex, inv_f) else { return Ok(None); };

                let Ok(o_ey) = seg_schema.lookup(py, d, 4) else { return Ok(None); };
                if o_ey.is_null() { return Ok(None); }
                let Some(gy2) = py_exact_real_to_grid(o_ey, inv_f) else { return Ok(None); };

                let Ok(o_nid) = seg_schema.lookup(py, d, 5) else { return Ok(None); };
                if o_nid.is_null() { return Ok(None); }
                let Some(nid) = py_exact_i64(o_nid) else { return Ok(None); };

                seg_buf.push(gx1);
                seg_buf.push(gy1);
                seg_buf.push(gx2);
                seg_buf.push(gy2);
                seg_buf.push(li);
                seg_buf.push(nid);
            }
            if pyo3::ffi::PyList_Size(segs_ptr) != n_segs_in {
                return Ok(None);
            }
        }

        let n_vias_in = pyo3::ffi::PyList_Size(vias_ptr);
        if n_vias_in < 0 {
            pyo3::ffi::PyErr_Clear();
            return Ok(None);
        }
        let n_vias_u = n_vias_in as usize;
        let Some(via_cap) = n_vias_u.checked_mul(3) else {
            return Ok(None);
        };
        let mut via_buf: Vec<i64> = Vec::new();
        if via_buf.try_reserve_exact(via_cap).is_err() {
            return Ok(None);
        }

        if n_vias_u > 0 {
            let Some(first_via) = OwnedPyRef::borrow_from_list(vias_ptr, 0) else {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            };
            if pyo3::ffi::Py_TYPE(first_via.as_ptr()) != via_cls_ptr {
                return Ok(None);
            }
            let Ok(Some(via_schema)) =
                VerifiedDictSchema::try_for_item(py, first_via.as_ptr(), [k_vx, k_vy, k_nid])
            else {
                return Ok(None);
            };
            drop(first_via);

            for i in 0..n_vias_u {
                if pyo3::ffi::PyList_Size(vias_ptr) != n_vias_in {
                    return Ok(None);
                }
                let Some(item) = OwnedPyRef::borrow_from_list(vias_ptr, i as pyo3::ffi::Py_ssize_t)
                else {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                };
                let Ok(Some(d_guard)) = via_schema.get_instance_dict(py, item.as_ptr()) else {
                    return Ok(None);
                };
                let d = d_guard.as_ptr();
                let Ok(o_x) = via_schema.lookup(py, d, 0) else { return Ok(None); };
                if o_x.is_null() { return Ok(None); }
                let Some(gx) = py_exact_real_to_grid(o_x, inv_f) else { return Ok(None); };

                let Ok(o_y) = via_schema.lookup(py, d, 1) else { return Ok(None); };
                if o_y.is_null() { return Ok(None); }
                let Some(gy) = py_exact_real_to_grid(o_y, inv_f) else { return Ok(None); };

                let Ok(o_nid) = via_schema.lookup(py, d, 2) else { return Ok(None); };
                if o_nid.is_null() { return Ok(None); }
                let Some(nid) = py_exact_i64(o_nid) else { return Ok(None); };

                via_buf.push(gx);
                via_buf.push(gy);
                via_buf.push(nid);
            }
            if pyo3::ffi::PyList_Size(vias_ptr) != n_vias_in {
                return Ok(None);
            }
        }

        let n_segs_out = seg_buf.len() / 6;
        let n_vias_out = via_buf.len() / 3;
        let segs_arr = Array2::from_shape_vec((n_segs_out, 6), seg_buf)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let vias_arr = Array2::from_shape_vec((n_vias_out, 3), via_buf)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Some((
            segs_arr.into_pyarray(py).unbind(),
            vias_arr.into_pyarray(py).unbind(),
        )))
    }
}

/// Fast single-pass C-speed digest of `(pcb_data.segments, pcb_data.vias)` for
/// `_foreign_seg_arrays` cache validation (#803). Computes order-sensitive
/// digests of segment object pointers, segment `.layer` string hashes, and via
/// object pointers with zero Python tuple/iterator allocations (~25x faster than
/// `sum(map(id, segs)) + hash(tuple(map(attrgetter('layer'), segs)))`).
pub(crate) struct OwnedPyRef(*mut pyo3::ffi::PyObject);

impl OwnedPyRef {
    #[inline]
    pub(crate) unsafe fn borrow_from_list(list: *mut pyo3::ffi::PyObject, idx: pyo3::ffi::Py_ssize_t) -> Option<Self> {
        let ptr = pyo3::ffi::PyList_GetItem(list, idx);
        if ptr.is_null() {
            None
        } else {
            pyo3::ffi::Py_INCREF(ptr);
            Some(Self(ptr))
        }
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *mut pyo3::ffi::PyObject {
        self.0
    }
}

impl Drop for OwnedPyRef {
    #[inline]
    fn drop(&mut self) {
        unsafe {
            pyo3::ffi::Py_DECREF(self.0);
        }
    }
}

#[inline]
fn canon_f64_bits(f: f64) -> u64 {
    if f == 0.0 {
        0u64
    } else if f.is_nan() {
        0x7FF8_0000_0000_0000u64
    } else {
        f.to_bits()
    }
}

/// Exact structural 128-bit encoding of a Python scalar or nested tuple of
/// scalars (None, bool, int, float, str, tuple). Avoids CPython's
/// `hash(-1.0) == hash(-2.0) == hash(-1) == hash(-2) == -2` collision by
/// encoding IEEE-754 float bits and exact 64-bit integer bytes directly.
/// Structurally mix exact Python UTF-8 string bytes into `(h1, h2)` (no `PyObject_Hash`).
#[inline]
unsafe fn mix_exact_unicode_bytes(
    v: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
) -> bool {
    let utf8_obj = pyo3::ffi::PyUnicode_AsUTF8String(v);
    if utf8_obj.is_null() {
        pyo3::ffi::PyErr_Clear();
        return false;
    }
    let mut ptr: *mut std::os::raw::c_char = std::ptr::null_mut();
    let mut sz: pyo3::ffi::Py_ssize_t = 0;
    if pyo3::ffi::PyBytes_AsStringAndSize(utf8_obj, &mut ptr, &mut sz) != 0 || ptr.is_null() {
        pyo3::ffi::PyErr_Clear();
        pyo3::ffi::Py_DECREF(utf8_obj);
        return false;
    }
    let len = sz as usize;
    mix128(h1, h2, 0x7001_0006);
    mix128(h1, h2, len as u64);
    let bytes = std::slice::from_raw_parts(ptr as *const u8, len);
    let mut chunks = bytes.chunks_exact(8);
    for ch in &mut chunks {
        let word = u64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
        mix128(h1, h2, word);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut buf = [0u8; 8];
        buf[..rem.len()].copy_from_slice(rem);
        mix128(h1, h2, u64::from_le_bytes(buf));
    }
    pyo3::ffi::Py_DECREF(utf8_obj);
    true
}

/// Structurally mix exact Python bytes into `(h1, h2)` (no `PyObject_Hash`).
#[inline]
unsafe fn mix_exact_bytes(
    v: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
) -> bool {
    let mut ptr: *mut std::os::raw::c_char = std::ptr::null_mut();
    let mut sz: pyo3::ffi::Py_ssize_t = 0;
    if pyo3::ffi::PyBytes_AsStringAndSize(v, &mut ptr, &mut sz) != 0 || ptr.is_null() {
        pyo3::ffi::PyErr_Clear();
        return false;
    }
    let len = sz as usize;
    mix128(h1, h2, 0x7001_0009);
    mix128(h1, h2, len as u64);
    let bytes = std::slice::from_raw_parts(ptr as *const u8, len);
    let mut chunks = bytes.chunks_exact(8);
    for ch in &mut chunks {
        let word = u64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
        mix128(h1, h2, word);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut buf = [0u8; 8];
        buf[..rem.len()].copy_from_slice(rem);
        mix128(h1, h2, u64::from_le_bytes(buf));
    }
    true
}

/// Pure structural exact-type mixer: NEVER calls `PyObject_Hash`, declines
/// subclasses and oversized ints (> i64) so Python fallback handles them safely.
unsafe fn mix_pyobj_exact(
    v: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
    depth: u8,
) -> bool {
    if v == pyo3::ffi::Py_None() {
        mix128(h1, h2, 0x7001_0001);
        return true;
    }
    if pyo3::ffi::PyBool_Check(v) != 0 {
        mix128(h1, h2, 0x7001_0002);
        mix128(h1, h2, (v == pyo3::ffi::Py_True()) as u64);
        return true;
    }
    if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
        let f = pyo3::ffi::PyFloat_AsDouble(v);
        if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
            pyo3::ffi::PyErr_Clear();
            return false;
        }
        mix128(h1, h2, 0x7001_0003);
        mix128(h1, h2, canon_f64_bits(f));
        return true;
    }
    if pyo3::ffi::PyLong_CheckExact(v) != 0 {
        let mut overflow: std::os::raw::c_int = 0;
        let iv = pyo3::ffi::PyLong_AsLongLongAndOverflow(v, &mut overflow);
        if overflow == 0 && !(iv == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
            mix128(h1, h2, 0x7001_0004);
            mix128(h1, h2, iv as u64);
            return true;
        }
        pyo3::ffi::PyErr_Clear();
        return false;
    }
    if pyo3::ffi::PyUnicode_CheckExact(v) != 0 {
        return mix_exact_unicode_bytes(v, h1, h2);
    }
    if pyo3::ffi::PyBytes_CheckExact(v) != 0 {
        return mix_exact_bytes(v, h1, h2);
    }
    if pyo3::ffi::PyTuple_CheckExact(v) != 0 && depth < 6 {
        let n = pyo3::ffi::PyTuple_Size(v);
        mix128(h1, h2, 0x7001_0007);
        mix128(h1, h2, n as u64);
        for i in 0..n {
            let el = pyo3::ffi::PyTuple_GetItem(v, i);
            if el.is_null() || !mix_pyobj_exact(el, h1, h2, depth + 1) {
                return false;
            }
        }
        return true;
    }
    if pyo3::ffi::PyList_CheckExact(v) != 0 && depth < 6 {
        let n = pyo3::ffi::PyList_Size(v);
        mix128(h1, h2, 0x7001_0008);
        mix128(h1, h2, n as u64);
        for i in 0..n {
            let Some(el) = OwnedPyRef::borrow_from_list(v, i) else {
                pyo3::ffi::PyErr_Clear();
                return false;
            };
            if !mix_pyobj_exact(el.as_ptr(), h1, h2, depth + 1) {
                return false;
            }
        }
        return true;
    }
    false
}

#[inline]
unsafe fn mix_via_layers_attr_exact(
    py: Python<'_>,
    obj: *mut pyo3::ffi::PyObject,
    k_ls: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
) -> PyResult<bool> {
    let ls_obj = pyo3::ffi::PyObject_GetAttr(obj, k_ls);
    if ls_obj.is_null() {
        if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
            pyo3::ffi::PyErr_Clear();
            mix128(h1, h2, 0x7400_0001);
            return Ok(true);
        }
        return Err(PyErr::fetch(py));
    }
    let ok = mix_pyobj_exact(ls_obj, h1, h2, 0);
    pyo3::ffi::Py_DECREF(ls_obj);
    Ok(ok)
}

#[pyfunction]
fn fast_copper_list_digest(
    py: Python<'_>,
    segs: &Bound<'_, PyAny>,
    vias: &Bound<'_, PyAny>,
) -> PyResult<Option<(u64, u64, u64)>> {
    const MUL: u64 = 0x9E37_79B9_7F4A_7C15;
    let layer_attr = pyo3::intern!(py, "layer");
    let layer_attr_ptr = layer_attr.as_ptr();

    let mut seg_ptr_hash: u64 = 0;
    let mut seg_layer_hash: u64 = 0;
    let mut via_ptr_hash: u64 = 0;

    let mut layer_hash_cache: Vec<(OwnedPyRef, u64)> = Vec::with_capacity(16);
    let mut last_lobj: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
    let mut last_lh: u64 = 0;
    let hash_layer_obj = |lobj: *mut pyo3::ffi::PyObject| -> Option<u64> {
        unsafe {
            let mut h1: u64 = 0x243F_6A88_85A3_08D3;
            let mut h2: u64 = 0x1319_8A2E_0370_7344;
            if mix_pyobj_exact(lobj, &mut h1, &mut h2, 0) {
                Some(h1 ^ h2.rotate_left(31))
            } else {
                None
            }
        }
    };
    if let Ok(seg_list) = segs.downcast::<PyList>() {
        let lp = seg_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            let schema = if n > 0 {
                if let Some(first_ref) = OwnedPyRef::borrow_from_list(lp, 0) {
                    VerifiedDictSchema::try_for_item(py, first_ref.as_ptr(), [layer_attr_ptr])?
                } else {
                    None
                }
            } else {
                None
            };
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                seg_ptr_hash = seg_ptr_hash.wrapping_mul(MUL).wrapping_add(item as usize as u64);
                let mut lobj_owned = false;
                let mut _dref: Option<OwnedPyRef> = None;
                let lobj = if let Some(ref sc) = schema {
                    if let Some(d) = sc.get_instance_dict(py, item)? {
                        let o = sc.lookup(py, d.as_ptr(), 0)?;
                        if !o.is_null() {
                            _dref = Some(d);
                            o
                        } else {
                            lobj_owned = true;
                            let o2 = pyo3::ffi::PyObject_GetAttr(item, layer_attr_ptr);
                            if o2.is_null() {
                                return Err(PyErr::fetch(py));
                            }
                            o2
                        }
                    } else {
                        lobj_owned = true;
                        let o2 = pyo3::ffi::PyObject_GetAttr(item, layer_attr_ptr);
                        if o2.is_null() {
                            return Err(PyErr::fetch(py));
                        }
                        o2
                    }
                } else {
                    lobj_owned = true;
                    let o2 = pyo3::ffi::PyObject_GetAttr(item, layer_attr_ptr);
                    if o2.is_null() {
                        return Err(PyErr::fetch(py));
                    }
                    o2
                };
                let lh_u64 = if lobj == last_lobj {
                    if lobj_owned { pyo3::ffi::Py_DECREF(lobj); }
                    last_lh
                } else {
                    let mut found_lh: Option<u64> = None;
                    for (pinned, ph) in &layer_hash_cache {
                        if pinned.as_ptr() == lobj {
                            found_lh = Some(*ph);
                            break;
                        }
                    }
                    if let Some(h) = found_lh {
                        if lobj_owned { pyo3::ffi::Py_DECREF(lobj); }
                        last_lobj = lobj;
                        last_lh = h;
                        h
                    } else {
                        let Some(h) = hash_layer_obj(lobj) else {
                            if lobj_owned { pyo3::ffi::Py_DECREF(lobj); }
                            return Ok(None);
                        };
                        if layer_hash_cache.len() < 24 && pyo3::ffi::PyUnicode_CheckExact(lobj) != 0 {
                            if !lobj_owned { pyo3::ffi::Py_INCREF(lobj); }
                            last_lobj = lobj;
                            last_lh = h;
                            layer_hash_cache.push((OwnedPyRef(lobj), h));
                        } else if lobj_owned {
                            pyo3::ffi::Py_DECREF(lobj);
                        }
                        h
                    }
                };
                seg_layer_hash = seg_layer_hash.wrapping_mul(MUL).wrapping_add(lh_u64);
            }
        }
    } else {
        for item_res in segs.try_iter()? {
            let item = item_res?;
            seg_ptr_hash = seg_ptr_hash.wrapping_mul(MUL).wrapping_add(item.as_ptr() as usize as u64);
            let lobj = item.getattr(layer_attr)?;
            let Some(h) = hash_layer_obj(lobj.as_ptr()) else {
                return Ok(None);
            };
            seg_layer_hash = seg_layer_hash.wrapping_mul(MUL).wrapping_add(h);
        }
    }

    if let Ok(via_list) = vias.downcast::<PyList>() {
        let lp = via_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            for i in 0..n {
                let item = pyo3::ffi::PyList_GetItem(lp, i);
                via_ptr_hash = via_ptr_hash.wrapping_mul(MUL).wrapping_add(item as usize as u64);
            }
        }
    } else {
        for item_res in vias.try_iter()? {
            let item = item_res?;
            via_ptr_hash = via_ptr_hash.wrapping_mul(MUL).wrapping_add(item.as_ptr() as usize as u64);
        }
    }

    Ok(Some((seg_ptr_hash, via_ptr_hash, seg_layer_hash)))
}

#[inline]
fn mix128(h1: &mut u64, h2: &mut u64, v: u64) {
    const M1: u64 = 0x9E37_79B9_7F4A_7C15;
    const M2: u64 = 0xBF58_476D_1CE4_E5B9;
    *h1 = h1.wrapping_mul(M1).wrapping_add(v ^ (*h2 >> 17));
    *h2 = h2.wrapping_mul(M2).wrapping_add(v.rotate_left(23) ^ (*h1 >> 13));
}

/// Structurally mix an exact `float` or exact `i64` `int` attribute (no lossy
/// int->f64 conversion and no custom `__float__` callbacks). Returns `Ok(false)`
/// on oversized ints (`> i64`) or non-exact subclasses so callers fall back cleanly.
#[inline]
unsafe fn mix_f64_attr(
    py: Python<'_>,
    obj: *mut pyo3::ffi::PyObject,
    attr: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
) -> PyResult<bool> {
    let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
    if v.is_null() {
        return Err(PyErr::fetch(py));
    }
    if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
        let f = pyo3::ffi::PyFloat_AsDouble(v);
        pyo3::ffi::Py_DECREF(v);
        if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
            return Err(PyErr::fetch(py));
        }
        mix128(h1, h2, 0x7002_0001);
        mix128(h1, h2, canon_f64_bits(f));
        return Ok(true);
    }
    if pyo3::ffi::PyLong_CheckExact(v) != 0 {
        let mut overflow: std::os::raw::c_int = 0;
        let iv = pyo3::ffi::PyLong_AsLongLongAndOverflow(v, &mut overflow);
        pyo3::ffi::Py_DECREF(v);
        if overflow == 0 && !(iv == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
            mix128(h1, h2, 0x7002_0002);
            mix128(h1, h2, iv as u64);
            return Ok(true);
        }
        pyo3::ffi::PyErr_Clear();
        return Ok(false);
    }
    pyo3::ffi::Py_DECREF(v);
    Ok(false)
}

/// Structurally mix an optional attribute using `mix_pyobj_exact` ONLY (no `PyObject_Hash`).
/// Returns `Ok(false)` if the attribute value is an unsupported custom/oversized type so
/// callers can fall back cleanly to Python structural keys.
#[inline]
unsafe fn mix_opt_exact_attr(
    py: Python<'_>,
    obj: *mut pyo3::ffi::PyObject,
    attr: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
) -> PyResult<bool> {
    let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
    if v.is_null() {
        if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
            pyo3::ffi::PyErr_Clear();
            mix128(h1, h2, 0xDEAD_BEEF_0000_0001);
            return Ok(true);
        }
        return Err(PyErr::fetch(py));
    }
    let ok = mix_pyobj_exact(v, h1, h2, 0);
    pyo3::ffi::Py_DECREF(v);
    Ok(ok)
}

/// Check if a class-level default value is an immutable scalar (safe to reuse
/// across instances without descriptor/aliasing hazards).
#[inline]
unsafe fn is_safe_class_default(v: *mut pyo3::ffi::PyObject) -> bool {
    if pyo3::ffi::Py_IsNone(v) != 0
        || pyo3::ffi::PyBool_Check(v) != 0
        || pyo3::ffi::PyLong_CheckExact(v) != 0
        || pyo3::ffi::PyFloat_CheckExact(v) != 0
        || pyo3::ffi::PyUnicode_CheckExact(v) != 0
        || pyo3::ffi::PyBytes_CheckExact(v) != 0
    {
        return true;
    }
    if pyo3::ffi::PyTuple_CheckExact(v) != 0 && pyo3::ffi::PyTuple_Size(v) == 0 {
        return true;
    }
    false
}

/// Mix an already-borrowed exact `float` or exact `i64` `int` object using the
/// exact same tags as `mix_f64_attr`. Falls back to `mix_f64_attr` if `v.is_null()`
/// so missing required attributes raise the exact same `AttributeError`.
#[inline]
unsafe fn mix_f64_borrowed(
    py: Python<'_>,
    item: *mut pyo3::ffi::PyObject,
    attr: *mut pyo3::ffi::PyObject,
    v: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
) -> PyResult<bool> {
    if v.is_null() {
        return mix_f64_attr(py, item, attr, h1, h2);
    }
    if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
        let f = pyo3::ffi::PyFloat_AsDouble(v);
        if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
            return Err(PyErr::fetch(py));
        }
        mix128(h1, h2, 0x7002_0001);
        mix128(h1, h2, canon_f64_bits(f));
        return Ok(true);
    }
    if pyo3::ffi::PyLong_CheckExact(v) != 0 {
        let mut overflow: std::os::raw::c_int = 0;
        let iv = pyo3::ffi::PyLong_AsLongLongAndOverflow(v, &mut overflow);
        if overflow == 0 && !(iv == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
            mix128(h1, h2, 0x7002_0002);
            mix128(h1, h2, iv as u64);
            return Ok(true);
        }
        pyo3::ffi::PyErr_Clear();
        return Ok(false);
    }
    Ok(false)
}

#[inline]
unsafe fn mix_opt_borrowed(
    v: *mut pyo3::ffi::PyObject,
    missing_tag: u64,
    h1: &mut u64,
    h2: &mut u64,
) -> bool {
    if v.is_null() {
        mix128(h1, h2, missing_tag);
        return true;
    }
    mix_pyobj_exact(v, h1, h2, 0)
}

/// Verified direct `__dict__` lookup schema for a single Python class (checked ONCE
/// per call; GC-pinned for the duration of the call). Eliminates per-attribute
/// `PyObject_GetAttr` MRO walks, refcount churn, and thousands of `AttributeError`
/// exception allocations on optional dataclass fields like `graphic_filled`,
/// `graphic_ring`, and `via_type`.
#[inline]
unsafe fn cached_types_ptrs(
    py: Python<'_>,
) -> PyResult<(*mut pyo3::ffi::PyObject, *mut pyo3::ffi::PyObject)> {
    static TYPES_PTRS: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    if let Some(&(gs, mp)) = TYPES_PTRS.get() {
        return Ok((gs as *mut pyo3::ffi::PyObject, mp as *mut pyo3::ffi::PyObject));
    }
    let types_mod = py.import("types")?;
    let getset_obj = types_mod.getattr("GetSetDescriptorType")?;
    let mapproxy_obj = types_mod.getattr("MappingProxyType")?;
    let gs = getset_obj.as_ptr();
    let mp = mapproxy_obj.as_ptr();
    pyo3::ffi::Py_INCREF(gs);
    pyo3::ffi::Py_INCREF(mp);
    if TYPES_PTRS.set((gs as usize, mp as usize)).is_err() {
        pyo3::ffi::Py_DECREF(gs);
        pyo3::ffi::Py_DECREF(mp);
        if let Some(&(egs, emp)) = TYPES_PTRS.get() {
            return Ok((egs as *mut pyo3::ffi::PyObject, emp as *mut pyo3::ffi::PyObject));
        }
    }
    Ok((gs, mp))
}

#[inline]
unsafe fn tuple_set_checked(
    py: Python<'_>,
    tup: *mut pyo3::ffi::PyObject,
    pos: pyo3::ffi::Py_ssize_t,
    val: *mut pyo3::ffi::PyObject,
) -> PyResult<()> {
    if val.is_null() {
        pyo3::ffi::Py_DECREF(tup);
        return Err(PyErr::fetch(py));
    }
    pyo3::ffi::PyTuple_SetItem(tup, pos, val);
    Ok(())
}

pub(crate) struct VerifiedDictSchema<const N: usize> {
    _tp_pin: OwnedPyRef,
    tp: *mut pyo3::ffi::PyTypeObject,
    k_dict: *mut pyo3::ffi::PyObject,
    dict_offset: Option<usize>,
    keys: [*mut pyo3::ffi::PyObject; N],
    defaults: [Option<OwnedPyRef>; N],
}

impl<const N: usize> VerifiedDictSchema<N> {
    pub(crate) unsafe fn try_for_item(
        py: Python<'_>,
        item: *mut pyo3::ffi::PyObject,
        keys: [*mut pyo3::ffi::PyObject; N],
    ) -> PyResult<Option<Self>> {
        let tp = pyo3::ffi::Py_TYPE(item);
        if tp.is_null() || pyo3::ffi::PyType_Check(tp as *mut pyo3::ffi::PyObject) == 0 {
            return Ok(None);
        }
        // Reject custom metaclasses (exact `type` only -> immune to metaclass
        // __getattribute__/__mro__/__dict__ spoofing) and non-heap C types (whose
        // C-level `tp_getattro` slot may not be `PyObject_GenericGetAttr`).
        let py_type_ptr = (&raw mut pyo3::ffi::PyType_Type) as *mut pyo3::ffi::PyTypeObject;
        if pyo3::ffi::Py_TYPE(tp as *mut pyo3::ffi::PyObject) != py_type_ptr {
            return Ok(None);
        }
        if (pyo3::ffi::PyType_GetFlags(tp) & pyo3::ffi::Py_TPFLAGS_HEAPTYPE) == 0 {
            return Ok(None);
        }
        let (getset_tp, mapproxy_tp) = cached_types_ptrs(py)?;

        let tp_bound = Bound::from_borrowed_ptr(py, tp as *mut pyo3::ffi::PyObject);
        let mro_obj = tp_bound.getattr("__mro__")?;
        let Ok(mro_tup) = mro_obj.downcast::<pyo3::types::PyTuple>() else {
            return Ok(None);
        };
        let mro_len = mro_tup.len();
        if mro_len < 2 {
            return Ok(None);
        }
        let last_cls = mro_tup.get_item(mro_len - 1)?;
        if last_cls.as_ptr() != (&raw mut pyo3::ffi::PyBaseObject_Type) as *mut pyo3::ffi::PyObject {
            return Ok(None);
        }

        let mut defaults: [Option<OwnedPyRef>; N] = std::array::from_fn(|_| None);
        for i in 0..(mro_len - 1) {
            let cls = mro_tup.get_item(i)?;
            let cls_ptr = cls.as_ptr();
            if pyo3::ffi::Py_TYPE(cls_ptr) != py_type_ptr {
                return Ok(None);
            }
            if (pyo3::ffi::PyType_GetFlags(cls_ptr as *mut pyo3::ffi::PyTypeObject)
                & pyo3::ffi::Py_TPFLAGS_HEAPTYPE)
                == 0
            {
                return Ok(None);
            }
            let cdict = cls.getattr("__dict__")?;
            let cdict_tp = pyo3::ffi::Py_TYPE(cdict.as_ptr()) as *mut pyo3::ffi::PyObject;
            if cdict_tp != mapproxy_tp {
                return Ok(None);
            }
            if cdict.contains("__getattribute__")? || cdict.contains("__getattr__")? {
                return Ok(None);
            }
            if cdict.contains("__dict__")? {
                let dd = cdict.get_item("__dict__")?;
                let dd_tp = pyo3::ffi::Py_TYPE(dd.as_ptr()) as *mut pyo3::ffi::PyObject;
                if dd_tp != getset_tp {
                    return Ok(None);
                }
            }
            for j in 0..N {
                let k_bound = Bound::from_borrowed_ptr(py, keys[j]);
                if cdict.contains(&k_bound)? {
                    let cv = cdict.get_item(&k_bound)?;
                    // Check exact safe built-in immutable scalar FIRST (never invokes
                    // Python __getattribute__/hasattr on arbitrary user objects, Codex M2).
                    if !is_safe_class_default(cv.as_ptr()) {
                        return Ok(None);
                    }
                    if defaults[j].is_none() {
                        pyo3::ffi::Py_INCREF(cv.as_ptr());
                        defaults[j] = Some(OwnedPyRef(cv.as_ptr()));
                    }
                }
            }
        }

        let k_dict = pyo3::intern!(py, "__dict__").as_ptr();
        let test_d = pyo3::ffi::PyObject_GetAttr(item, k_dict);
        if test_d.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            return Err(PyErr::fetch(py));
        }
        let is_exact_dict = pyo3::ffi::PyDict_CheckExact(test_d) != 0;
        // Wave 33C: runtime-verified direct tp_dictoffset slot load.
        // Only enabled when tp_dictoffset > 0 (fixed offset from instance start)
        // AND the pointer stored at item + off matches test_d from PyObject_GetAttr
        // on the exact CPython ABI we are running on.
        let dict_offset = if is_exact_dict {
            let raw_off: isize = tp_bound
                .getattr("__dictoffset__")
                .and_then(|v| v.extract::<isize>())
                .unwrap_or(0);
            let basic_sz: usize = tp_bound
                .getattr("__basicsize__")
                .and_then(|v| v.extract::<usize>())
                .unwrap_or(0);
            let ptr_sz = std::mem::size_of::<*mut pyo3::ffi::PyObject>();
            let ptr_al = std::mem::align_of::<*mut pyo3::ffi::PyObject>();
            if raw_off > 0 {
                let off = raw_off as usize;
                if off >= std::mem::size_of::<pyo3::ffi::PyObject>()
                    && off % ptr_al == 0
                    && off.saturating_add(ptr_sz) <= basic_sz
                {
                    let slot_ptr = *((item as *const u8).add(off) as *const *mut pyo3::ffi::PyObject);
                    if slot_ptr == test_d {
                        Some(off)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        pyo3::ffi::Py_DECREF(test_d);
        if !is_exact_dict {
            return Ok(None);
        }

        pyo3::ffi::Py_INCREF(tp as *mut pyo3::ffi::PyObject);
        Ok(Some(Self {
            _tp_pin: OwnedPyRef(tp as *mut pyo3::ffi::PyObject),
            tp,
            k_dict,
            dict_offset,
            keys,
            defaults,
        }))
    }

    #[inline]
    pub(crate) unsafe fn get_instance_dict(
        &self,
        py: Python<'_>,
        item: *mut pyo3::ffi::PyObject,
    ) -> PyResult<Option<OwnedPyRef>> {
        if pyo3::ffi::Py_TYPE(item) != self.tp {
            return Ok(None);
        }
        if let Some(off) = self.dict_offset {
            let d = *((item as *const u8).add(off) as *const *mut pyo3::ffi::PyObject);
            if !d.is_null() {
                if pyo3::ffi::PyDict_CheckExact(d) != 0 {
                    pyo3::ffi::Py_INCREF(d);
                    return Ok(Some(OwnedPyRef(d)));
                }
                return Ok(None);
            }
            // Lazy unallocated __dict__ (NULL slot): fall through to PyObject_GetAttr
        }
        let d = pyo3::ffi::PyObject_GetAttr(item, self.k_dict);
        if d.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            return Err(PyErr::fetch(py));
        }
        if pyo3::ffi::PyDict_CheckExact(d) == 0 {
            pyo3::ffi::Py_DECREF(d);
            return Ok(None);
        }
        Ok(Some(OwnedPyRef(d)))
    }

    #[inline]
    pub(crate) unsafe fn lookup(
        &self,
        py: Python<'_>,
        d: *mut pyo3::ffi::PyObject,
        idx: usize,
    ) -> PyResult<*mut pyo3::ffi::PyObject> {
        let v = pyo3::ffi::PyDict_GetItemWithError(d, self.keys[idx]);
        if !v.is_null() {
            return Ok(v);
        }
        if !pyo3::ffi::PyErr_Occurred().is_null() {
            return Err(PyErr::fetch(py));
        }
        Ok(match &self.defaults[idx] {
            Some(r) => r.as_ptr(),
            None => std::ptr::null_mut(),
        })
    }
}

/// Fast 128-bit single-pass spatial-index digest for `plane_pad_tap._tap_spatial_index`.
///
/// Captures the exact same fields as `_seg_index_key` + via/pad location tuples
/// (`id`, coords, widths/sizes, `graphic`, `graphic_ring`) structurally (never
/// `PyObject_Hash`). Returns `None` if an unsupported custom/oversized value appears.

/// Wave 30D-1: Single-pass Rust extraction for `single_ended_routing._foreign_seg_arrays`.
///
/// Uses `VerifiedDictSchema` to extract all segments (bucketed by exact `str` layer)
/// and vias in one C-API pass, building contiguous numpy arrays + per-item bounding boxes
/// + graphic row/object-id lists. Returns `None` on non-standard types/subclasses so
/// Python falls back transparently.

/// Exact-scalar f64 reader with ZERO arbitrary Python callbacks:
/// accepts exact `float` (`PyFloat_AS_DOUBLE`) or exact `int` (`PyLong_AsDouble`),
/// returning `None` for any custom subclass/type so caller falls back cleanly.
#[inline]
unsafe fn exact_py_f64(o: *mut pyo3::ffi::PyObject) -> Option<f64> {
    if o.is_null() {
        return None;
    }
    if pyo3::ffi::PyFloat_CheckExact(o) != 0 {
        return Some(pyo3::ffi::PyFloat_AsDouble(o));
    }
    if pyo3::ffi::PyLong_CheckExact(o) != 0 {
        let v = pyo3::ffi::PyLong_AsDouble(o);
        if v == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
            pyo3::ffi::PyErr_Clear();
            return None;
        }
        return Some(v);
    }
    None
}

/// Exact-scalar bool/None reader with ZERO arbitrary Python callbacks.
#[inline]
unsafe fn exact_py_opt_bool(o: *mut pyo3::ffi::PyObject) -> Option<bool> {
    if o.is_null() || o == pyo3::ffi::Py_None() {
        return Some(false);
    }
    if pyo3::ffi::PyBool_Check(o) != 0 {
        return Some(o == pyo3::ffi::Py_True());
    }
    if pyo3::ffi::PyLong_CheckExact(o) != 0 {
        let v = pyo3::ffi::PyLong_AsLongLong(o);
        if v == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
            pyo3::ffi::PyErr_Clear();
            return None;
        }
        return Some(v != 0);
    }
    None
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn extract_foreign_seg_arrays_rs<'py>(
    py: Python<'py>,
    segs: &Bound<'py, PyAny>,
    vias: &Bound<'py, PyAny>,
) -> PyResult<Option<PyObject>> {
    let Ok(seg_list) = segs.downcast::<pyo3::types::PyList>() else {
        return Ok(None);
    };
    let Ok(via_list) = vias.downcast::<pyo3::types::PyList>() else {
        return Ok(None);
    };
    let sp = seg_list.as_ptr();
    let vp = via_list.as_ptr();
    let ns = unsafe { pyo3::ffi::PyList_Size(sp) } as usize;
    let nv = unsafe { pyo3::ffi::PyList_Size(vp) } as usize;

    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_layer = pyo3::intern!(py, "layer").as_ptr();
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_g = pyo3::intern!(py, "graphic").as_ptr();
    let k_vx = pyo3::intern!(py, "x").as_ptr();
    let k_vy = pyo3::intern!(py, "y").as_ptr();
    let k_vs = pyo3::intern!(py, "size").as_ptr();

    let mut v_nid: Vec<i64> = Vec::with_capacity(nv);
    let mut v_x: Vec<f64> = Vec::with_capacity(nv);
    let mut v_y: Vec<f64> = Vec::with_capacity(nv);
    let mut v_hw: Vec<f64> = Vec::with_capacity(nv);

    unsafe {
        let mut via_schema: Option<VerifiedDictSchema<4>> = None;
        if nv > 0 {
            if let Some(first_v) = OwnedPyRef::borrow_from_list(vp, 0) {
                via_schema = VerifiedDictSchema::try_for_item(
                    py,
                    first_v.as_ptr(),
                    [k_nid, k_vx, k_vy, k_vs],
                )?;
            }
        }
        for i in 0..nv {
            let Some(item_ref) = OwnedPyRef::borrow_from_list(vp, i as pyo3::ffi::Py_ssize_t) else {
                return Err(PyErr::fetch(py));
            };
            let item = item_ref.as_ptr();
            let Some(ref sc) = via_schema else {
                return Ok(None);
            };
            let Some(dref) = sc.get_instance_dict(py, item)? else {
                return Ok(None);
            };
            let dp = dref.as_ptr();
            let o_nid = sc.lookup(py, dp, 0)?;
            let o_x = sc.lookup(py, dp, 1)?;
            let o_y = sc.lookup(py, dp, 2)?;
            let o_s = sc.lookup(py, dp, 3)?;
            if o_nid.is_null() || o_x.is_null() || o_y.is_null() {
                return Ok(None);
            }
            if pyo3::ffi::PyLong_CheckExact(o_nid) == 0 {
                return Ok(None);
            }
            let nid = pyo3::ffi::PyLong_AsLongLong(o_nid);
            if nid == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            let Some(vx) = exact_py_f64(o_x) else { return Ok(None); };
            let Some(vy) = exact_py_f64(o_y) else { return Ok(None); };
            let r = if o_s.is_null() || o_s == pyo3::ffi::Py_None() {
                0.0
            } else {
                let Some(s_val) = exact_py_f64(o_s) else { return Ok(None); };
                if s_val > 0.0 { s_val * 0.5 } else { 0.0 }
            };
            v_nid.push(nid);
            v_x.push(vx);
            v_y.push(vy);
            v_hw.push(r);
        }
    }

    struct LayerBuf {
        name_obj: OwnedPyRef,
        name_str: String,
        nid: Vec<i64>,
        ax: Vec<f64>,
        ay: Vec<f64>,
        bx: Vec<f64>,
        by: Vec<f64>,
        hw: Vec<f64>,
        g_rows: Vec<usize>,
        g_ids: Vec<usize>,
    }
    let mut layer_bufs: Vec<LayerBuf> = Vec::with_capacity(8);
    let mut layer_ptr_map: Vec<(*mut pyo3::ffi::PyObject, usize)> = Vec::with_capacity(16);
    let mut last_lptr: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
    let mut last_lidx: usize = 0;

    unsafe {
        let mut seg_schema: Option<VerifiedDictSchema<8>> = None;
        if ns > 0 {
            if let Some(first_s) = OwnedPyRef::borrow_from_list(sp, 0) {
                seg_schema = VerifiedDictSchema::try_for_item(
                    py,
                    first_s.as_ptr(),
                    [k_nid, k_layer, k_sx, k_sy, k_ex, k_ey, k_w, k_g],
                )?;
            }
        }
        for i in 0..ns {
            let Some(item_ref) = OwnedPyRef::borrow_from_list(sp, i as pyo3::ffi::Py_ssize_t) else {
                return Err(PyErr::fetch(py));
            };
            let item = item_ref.as_ptr();
            let Some(ref sc) = seg_schema else {
                return Ok(None);
            };
            let Some(dref) = sc.get_instance_dict(py, item)? else {
                return Ok(None);
            };
            let dp = dref.as_ptr();
            let o_nid = sc.lookup(py, dp, 0)?;
            let o_l = sc.lookup(py, dp, 1)?;
            let o_sx = sc.lookup(py, dp, 2)?;
            let o_sy = sc.lookup(py, dp, 3)?;
            let o_ex = sc.lookup(py, dp, 4)?;
            let o_ey = sc.lookup(py, dp, 5)?;
            let o_w = sc.lookup(py, dp, 6)?;
            let o_g = sc.lookup(py, dp, 7)?;
            if o_nid.is_null() || o_l.is_null() || o_sx.is_null() || o_sy.is_null()
                || o_ex.is_null() || o_ey.is_null() || o_w.is_null()
            {
                return Ok(None);
            }
            if pyo3::ffi::PyLong_CheckExact(o_nid) == 0 || pyo3::ffi::PyUnicode_CheckExact(o_l) == 0 {
                return Ok(None);
            }
            let nid = pyo3::ffi::PyLong_AsLongLong(o_nid);
            if nid == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            let Some(sx) = exact_py_f64(o_sx) else { return Ok(None); };
            let Some(sy) = exact_py_f64(o_sy) else { return Ok(None); };
            let Some(ex) = exact_py_f64(o_ex) else { return Ok(None); };
            let Some(ey) = exact_py_f64(o_ey) else { return Ok(None); };
            let Some(wv) = exact_py_f64(o_w) else { return Ok(None); };
            let Some(is_g) = exact_py_opt_bool(o_g) else { return Ok(None); };

            let lidx = if o_l == last_lptr {
                last_lidx
            } else if let Some(&(_, idx)) = layer_ptr_map.iter().find(|&&(p, _)| p == o_l) {
                last_lptr = o_l;
                last_lidx = idx;
                idx
            } else {
                let b_str = Bound::from_borrowed_ptr(py, o_l);
                let Ok(py_str) = b_str.downcast::<pyo3::types::PyString>() else {
                    return Ok(None);
                };
                let s_cow = py_str.to_cow()?;
                let s_ref: &str = s_cow.as_ref();
                let found = layer_bufs.iter().position(|lb| lb.name_str == s_ref);
                let idx = if let Some(existing) = found {
                    existing
                } else {
                    pyo3::ffi::Py_INCREF(o_l);
                    let idx = layer_bufs.len();
                    layer_bufs.push(LayerBuf {
                        name_obj: OwnedPyRef(o_l),
                        name_str: s_ref.to_owned(),
                        nid: Vec::new(),
                        ax: Vec::new(),
                        ay: Vec::new(),
                        bx: Vec::new(),
                        by: Vec::new(),
                        hw: Vec::new(),
                        g_rows: Vec::new(),
                        g_ids: Vec::new(),
                    });
                    idx
                };
                if layer_ptr_map.len() < 64 {
                    layer_ptr_map.push((o_l, idx));
                }
                last_lptr = o_l;
                last_lidx = idx;
                idx
            };

            let lb = &mut layer_bufs[lidx];
            let row_idx = lb.nid.len();
            lb.nid.push(nid);
            lb.ax.push(sx);
            lb.ay.push(sy);
            lb.bx.push(ex);
            lb.by.push(ey);
            lb.hw.push(if wv > 0.0 { wv * 0.5 } else { 0.0 });
            if is_g {
                lb.g_rows.push(row_idx);
                lb.g_ids.push(item as usize);
            }
        }
    }

    let make_layer_entry = |py: Python<'py>,
                            mut nid: Vec<i64>,
                            mut ax: Vec<f64>,
                            mut ay: Vec<f64>,
                            mut bx: Vec<f64>,
                            mut by: Vec<f64>,
                            mut hw: Vec<f64>,
                            g_rows: Vec<usize>,
                            g_ids: Vec<usize>|
     -> PyResult<PyObject> {
        if !v_nid.is_empty() {
            nid.extend_from_slice(&v_nid);
            ax.extend_from_slice(&v_x);
            ay.extend_from_slice(&v_y);
            bx.extend_from_slice(&v_x);
            by.extend_from_slice(&v_y);
            hw.extend_from_slice(&v_hw);
        }
        let m = nid.len();
        let mut bmin_x = Vec::with_capacity(m);
        let mut bmax_x = Vec::with_capacity(m);
        let mut bmin_y = Vec::with_capacity(m);
        let mut bmax_y = Vec::with_capacity(m);
        for j in 0..m {
            let x1 = ax[j];
            let x2 = bx[j];
            let y1 = ay[j];
            let y2 = by[j];
            let r = hw[j];
            // Match numpy np.minimum / np.maximum NaN propagation
            let xlo = if x1.is_nan() || x2.is_nan() { f64::NAN } else if x1 <= x2 { x1 } else { x2 };
            let xhi = if x1.is_nan() || x2.is_nan() { f64::NAN } else if x1 >= x2 { x1 } else { x2 };
            let ylo = if y1.is_nan() || y2.is_nan() { f64::NAN } else if y1 <= y2 { y1 } else { y2 };
            let yhi = if y1.is_nan() || y2.is_nan() { f64::NAN } else if y1 >= y2 { y1 } else { y2 };
            bmin_x.push(xlo - r);
            bmax_x.push(xhi + r);
            bmin_y.push(ylo - r);
            bmax_y.push(yhi + r);
        }
        let arr_tup = (
            numpy::PyArray1::from_vec(py, nid),
            numpy::PyArray1::from_vec(py, ax),
            numpy::PyArray1::from_vec(py, ay),
            numpy::PyArray1::from_vec(py, bx),
            numpy::PyArray1::from_vec(py, by),
            numpy::PyArray1::from_vec(py, hw),
        );
        let bbox_tup = (
            numpy::PyArray1::from_vec(py, bmin_x),
            numpy::PyArray1::from_vec(py, bmax_x),
            numpy::PyArray1::from_vec(py, bmin_y),
            numpy::PyArray1::from_vec(py, bmax_y),
        );
        Ok((arr_tup, bbox_tup, g_rows, g_ids).into_pyobject(py)?.into_any().unbind())
    };

    let out_dict = pyo3::types::PyDict::new(py);
    for lb in layer_bufs {
        let entry = make_layer_entry(
            py, lb.nid, lb.ax, lb.ay, lb.bx, lb.by, lb.hw, lb.g_rows, lb.g_ids,
        )?;
        let key_bound = unsafe { Bound::from_borrowed_ptr(py, lb.name_obj.as_ptr()) };
        out_dict.set_item(key_bound, entry)?;
    }
    let via_only = make_layer_entry(
        py, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(),
        Vec::new(), Vec::new(),
    )?;
    Ok(Some((out_dict, via_only).into_pyobject(py)?.into_any().unbind()))
}

/// Wave 30D-2: Fast Rust segment spatial-bucket builder for `plane_pad_tap._tap_spatial_index`.
///
/// Partitions `segs` into `(art_list, rest_dict)` where `rest_dict[(cx, cy)]` holds the
/// exact Python `Segment` references in original board order, matching `_seg_index_cells`
/// bit-for-bit. Returns `None` if any non-graphic segment has a `graphic_ring` or custom type
/// so Python falls back transparently.
#[pyfunction]
fn build_tap_seg_buckets_rs<'py>(
    py: Python<'py>,
    segs: &Bound<'py, PyAny>,
    cell_size: f64,
) -> PyResult<Option<(Bound<'py, pyo3::types::PyList>, Bound<'py, pyo3::types::PyDict>)>> {
    if !(cell_size.is_finite() && cell_size > 0.0) {
        return Ok(None);
    }
    let Ok(seg_list) = segs.downcast::<pyo3::types::PyList>() else {
        return Ok(None);
    };
    let sp = seg_list.as_ptr();
    let ns = unsafe { pyo3::ffi::PyList_Size(sp) } as usize;
    if ns == 0 {
        return Ok(Some((
            pyo3::types::PyList::empty(py),
            pyo3::types::PyDict::new(py),
        )));
    }

    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_g = pyo3::intern!(py, "graphic").as_ptr();
    let k_gr = pyo3::intern!(py, "graphic_ring").as_ptr();

    let mut art_indices: Vec<usize> = Vec::new();
    let mut buckets: rustc_hash::FxHashMap<(i32, i32), Vec<usize>> =
        rustc_hash::FxHashMap::default();
    let mut total_entries: usize = 0;

    unsafe {
        let Some(first_s) = OwnedPyRef::borrow_from_list(sp, 0) else {
            return Err(PyErr::fetch(py));
        };
        let Some(sc) = VerifiedDictSchema::try_for_item(
            py,
            first_s.as_ptr(),
            [k_sx, k_sy, k_ex, k_ey, k_w, k_g, k_gr],
        )? else {
            return Ok(None);
        };
        for i in 0..ns {
            let Some(item_ref) = OwnedPyRef::borrow_from_list(sp, i as pyo3::ffi::Py_ssize_t) else {
                return Err(PyErr::fetch(py));
            };
            let item = item_ref.as_ptr();
            let Some(dref) = sc.get_instance_dict(py, item)? else {
                return Ok(None);
            };
            let dp = dref.as_ptr();
            let o_g = sc.lookup(py, dp, 5)?;
            let Some(is_g) = exact_py_opt_bool(o_g) else { return Ok(None); };
            if is_g {
                art_indices.push(i);
                continue;
            }
            let o_gr = sc.lookup(py, dp, 6)?;
            if !o_gr.is_null() && o_gr != pyo3::ffi::Py_None() {
                // Non-graphic segment with graphic_ring -> fall back to Python
                return Ok(None);
            }
            let Some(sx) = exact_py_f64(sc.lookup(py, dp, 0)?) else { return Ok(None); };
            let Some(sy) = exact_py_f64(sc.lookup(py, dp, 1)?) else { return Ok(None); };
            let Some(ex) = exact_py_f64(sc.lookup(py, dp, 2)?) else { return Ok(None); };
            let Some(ey) = exact_py_f64(sc.lookup(py, dp, 3)?) else { return Ok(None); };
            let Some(wv) = exact_py_f64(sc.lookup(py, dp, 4)?) else { return Ok(None); };
            if !(sx.is_finite() && sy.is_finite() && ex.is_finite() && ey.is_finite() && wv.is_finite()) {
                return Ok(None);
            }
            let r = wv / 2.0;
            let min_x = sx.min(ex) - r;
            let min_y = sy.min(ey) - r;
            let max_x = sx.max(ex) + r;
            let max_y = sy.max(ey) + r;
            let cx0_f = (min_x / cell_size).floor();
            let cy0_f = (min_y / cell_size).floor();
            let cx1_f = (max_x / cell_size).floor();
            let cy1_f = (max_y / cell_size).floor();
            if !(cx0_f.is_finite() && cy0_f.is_finite() && cx1_f.is_finite() && cy1_f.is_finite())
                || cx0_f < (i32::MIN / 2) as f64 || cx1_f > (i32::MAX / 2) as f64
                || cy0_f < (i32::MIN / 2) as f64 || cy1_f > (i32::MAX / 2) as f64
            {
                return Ok(None);
            }
            let cx0 = cx0_f as i32;
            let cy0 = cy0_f as i32;
            let cx1 = cx1_f as i32;
            let cy1 = cy1_f as i32;
            let span_x = (cx1 as i64) - (cx0 as i64) + 1;
            let span_y = (cy1 as i64) - (cy0 as i64) + 1;
            if span_x <= 0 || span_y <= 0 || span_x.saturating_mul(span_y) > 65_536 {
                return Ok(None);
            }
            total_entries = total_entries.saturating_add((span_x * span_y) as usize);
            if total_entries > 20_000_000 {
                return Ok(None);
            }
            for cx in cx0..=cx1 {
                for cy in cy0..=cy1 {
                    buckets.entry((cx, cy)).or_default().push(i);
                }
            }
        }
    }

    // Materialize exact Python objects in one pass per distinct bucket
    let art_list = unsafe {
        let lp = pyo3::ffi::PyList_New(art_indices.len() as pyo3::ffi::Py_ssize_t);
        if lp.is_null() {
            return Err(PyErr::fetch(py));
        }
        for (pos, &seg_i) in art_indices.iter().enumerate() {
            let item = pyo3::ffi::PyList_GetItem(sp, seg_i as pyo3::ffi::Py_ssize_t);
            pyo3::ffi::Py_INCREF(item);
            pyo3::ffi::PyList_SetItem(lp, pos as pyo3::ffi::Py_ssize_t, item);
        }
        Bound::from_owned_ptr(py, lp).downcast_into_unchecked::<pyo3::types::PyList>()
    };
    let rest_dict = pyo3::types::PyDict::new(py);
    for ((cx, cy), indices) in buckets {
        let blist = unsafe {
            let lp = pyo3::ffi::PyList_New(indices.len() as pyo3::ffi::Py_ssize_t);
            if lp.is_null() {
                return Err(PyErr::fetch(py));
            }
            for (pos, &seg_i) in indices.iter().enumerate() {
                let item = pyo3::ffi::PyList_GetItem(sp, seg_i as pyo3::ffi::Py_ssize_t);
                pyo3::ffi::Py_INCREF(item);
                pyo3::ffi::PyList_SetItem(lp, pos as pyo3::ffi::Py_ssize_t, item);
            }
            Bound::from_owned_ptr(py, lp)
        };
        rest_dict.set_item((cx, cy), blist)?;
    }
    Ok(Some((art_list, rest_dict)))
}


/// Wave 31C-1: Fast Rust implementation of `obstacle_map.snapshot_window_copper_maps`.
///
/// Uses `VerifiedDictSchema` + zero-callback exact scalar checks.
/// Returns:
/// - `Ok(None)` to fall back to Python on non-standard types/subclasses
/// - `Ok(Some((None, None)))` when a non-excluded graphic segment is encountered
/// - `Ok(Some((Some(seg_map), Some(via_map))))` matching the exact Python structure.
#[pyfunction]
#[pyo3(signature = (segs, vias, excluded_nid=None))]
#[allow(clippy::type_complexity)]
fn snapshot_window_copper_maps_rs<'py>(
    py: Python<'py>,
    segs: &Bound<'py, PyAny>,
    vias: &Bound<'py, PyAny>,
    excluded_nid: Option<i64>,
) -> PyResult<Option<(Option<Bound<'py, pyo3::types::PyDict>>, Option<Bound<'py, pyo3::types::PyDict>>)>> {
    let Ok(seg_list) = segs.downcast::<pyo3::types::PyList>() else {
        return Ok(None);
    };
    let Ok(via_list) = vias.downcast::<pyo3::types::PyList>() else {
        return Ok(None);
    };
    let sp = seg_list.as_ptr();
    let vp = via_list.as_ptr();
    let ns = unsafe { pyo3::ffi::PyList_Size(sp) } as usize;
    let nv = unsafe { pyo3::ffi::PyList_Size(vp) } as usize;

    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_g = pyo3::intern!(py, "graphic").as_ptr();
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_l = pyo3::intern!(py, "layer").as_ptr();

    let k_vx = pyo3::intern!(py, "x").as_ptr();
    let k_vy = pyo3::intern!(py, "y").as_ptr();
    let k_vs = pyo3::intern!(py, "size").as_ptr();
    let k_vd = pyo3::intern!(py, "drill").as_ptr();
    let k_vl = pyo3::intern!(py, "layers").as_ptr();

    let seg_map = pyo3::types::PyDict::new(py);
    let via_map = pyo3::types::PyDict::new(py);

    unsafe {
        if ns > 0 {
            let Some(first_s) = OwnedPyRef::borrow_from_list(sp, 0) else {
                return Err(PyErr::fetch(py));
            };
            let Some(sc) = VerifiedDictSchema::try_for_item(
                py,
                first_s.as_ptr(),
                [k_nid, k_g, k_sx, k_sy, k_ex, k_ey, k_w, k_l],
            )? else {
                return Ok(None);
            };
            for i in 0..ns {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(sp, i as pyo3::ffi::Py_ssize_t) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                let Some(dref) = sc.get_instance_dict(py, item)? else {
                    return Ok(None);
                };
                let dp = dref.as_ptr();
                let o_nid = sc.lookup(py, dp, 0)?;
                if o_nid.is_null() || pyo3::ffi::PyLong_CheckExact(o_nid) == 0 {
                    return Ok(None);
                }
                let nid = pyo3::ffi::PyLong_AsLongLong(o_nid);
                if nid == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                if excluded_nid == Some(nid) {
                    continue;
                }
                let Some(is_g) = exact_py_opt_bool(sc.lookup(py, dp, 1)?) else {
                    return Ok(None);
                };
                if is_g {
                    return Ok(Some((None, None)));
                }
                let o_sx = sc.lookup(py, dp, 2)?;
                let o_sy = sc.lookup(py, dp, 3)?;
                let o_ex = sc.lookup(py, dp, 4)?;
                let o_ey = sc.lookup(py, dp, 5)?;
                let o_w = sc.lookup(py, dp, 6)?;
                let o_l = sc.lookup(py, dp, 7)?;
                if o_sx.is_null() || o_sy.is_null() || o_ex.is_null()
                    || o_ey.is_null() || o_w.is_null() || o_l.is_null()
                {
                    return Ok(None);
                }
                // Build exact Python tuples: (sg, (net_id, start_x, start_y, end_x, end_y, width, layer))
                let inner = pyo3::ffi::PyTuple_New(7);
                if inner.is_null() { return Err(PyErr::fetch(py)); }
                for (pos, ptr) in [o_nid, o_sx, o_sy, o_ex, o_ey, o_w, o_l].iter().enumerate() {
                    pyo3::ffi::Py_INCREF(*ptr);
                    pyo3::ffi::PyTuple_SetItem(inner, pos as pyo3::ffi::Py_ssize_t, *ptr);
                }
                let outer = pyo3::ffi::PyTuple_New(2);
                if outer.is_null() {
                    pyo3::ffi::Py_DECREF(inner);
                    return Err(PyErr::fetch(py));
                }
                pyo3::ffi::Py_INCREF(item);
                pyo3::ffi::PyTuple_SetItem(outer, 0, item);
                pyo3::ffi::PyTuple_SetItem(outer, 1, inner);
                let key = pyo3::ffi::PyLong_FromSize_t(item as usize);
                if key.is_null() {
                    pyo3::ffi::Py_DECREF(outer);
                    return Err(PyErr::fetch(py));
                }
                let rc = pyo3::ffi::PyDict_SetItem(seg_map.as_ptr(), key, outer);
                pyo3::ffi::Py_DECREF(key);
                pyo3::ffi::Py_DECREF(outer);
                if rc < 0 {
                    return Err(PyErr::fetch(py));
                }
            }
        }

        if nv > 0 {
            let Some(first_v) = OwnedPyRef::borrow_from_list(vp, 0) else {
                return Err(PyErr::fetch(py));
            };
            let Some(vsc) = VerifiedDictSchema::try_for_item(
                py,
                first_v.as_ptr(),
                [k_nid, k_vx, k_vy, k_vs, k_vd, k_vl],
            )? else {
                return Ok(None);
            };
            for i in 0..nv {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(vp, i as pyo3::ffi::Py_ssize_t) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                let Some(dref) = vsc.get_instance_dict(py, item)? else {
                    return Ok(None);
                };
                let dp = dref.as_ptr();
                let o_nid = vsc.lookup(py, dp, 0)?;
                let o_x = vsc.lookup(py, dp, 1)?;
                let o_y = vsc.lookup(py, dp, 2)?;
                let o_s = vsc.lookup(py, dp, 3)?;
                let o_d = vsc.lookup(py, dp, 4)?;
                let o_l = vsc.lookup(py, dp, 5)?;
                if o_nid.is_null() || o_x.is_null() || o_y.is_null()
                    || o_s.is_null() || o_d.is_null()
                {
                    return Ok(None);
                }
                // Match `tuple(v.layers) if getattr(v, 'layers', None) else None`
                let layers_tup: *mut pyo3::ffi::PyObject = if o_l.is_null() || o_l == pyo3::ffi::Py_None() {
                    let none = pyo3::ffi::Py_None();
                    pyo3::ffi::Py_INCREF(none);
                    none
                } else if pyo3::ffi::PyList_CheckExact(o_l) != 0 {
                    let ln = pyo3::ffi::PyList_Size(o_l);
                    if ln == 0 {
                        let none = pyo3::ffi::Py_None();
                        pyo3::ffi::Py_INCREF(none);
                        none
                    } else {
                        let t = pyo3::ffi::PyTuple_New(ln);
                        if t.is_null() { return Err(PyErr::fetch(py)); }
                        for j in 0..ln {
                            let el = pyo3::ffi::PyList_GetItem(o_l, j);
                            pyo3::ffi::Py_INCREF(el);
                            pyo3::ffi::PyTuple_SetItem(t, j, el);
                        }
                        t
                    }
                } else if pyo3::ffi::PyTuple_CheckExact(o_l) != 0 {
                    let ln = pyo3::ffi::PyTuple_Size(o_l);
                    if ln == 0 {
                        let none = pyo3::ffi::Py_None();
                        pyo3::ffi::Py_INCREF(none);
                        none
                    } else {
                        pyo3::ffi::Py_INCREF(o_l);
                        o_l
                    }
                } else {
                    return Ok(None);
                };

                let inner = pyo3::ffi::PyTuple_New(6);
                if inner.is_null() {
                    pyo3::ffi::Py_DECREF(layers_tup);
                    return Err(PyErr::fetch(py));
                }
                for (pos, ptr) in [o_nid, o_x, o_y, o_s, o_d].iter().enumerate() {
                    pyo3::ffi::Py_INCREF(*ptr);
                    pyo3::ffi::PyTuple_SetItem(inner, pos as pyo3::ffi::Py_ssize_t, *ptr);
                }
                pyo3::ffi::PyTuple_SetItem(inner, 5, layers_tup); // steals ref

                let outer = pyo3::ffi::PyTuple_New(2);
                if outer.is_null() {
                    pyo3::ffi::Py_DECREF(inner);
                    return Err(PyErr::fetch(py));
                }
                pyo3::ffi::Py_INCREF(item);
                pyo3::ffi::PyTuple_SetItem(outer, 0, item);
                pyo3::ffi::PyTuple_SetItem(outer, 1, inner);
                let key = pyo3::ffi::PyLong_FromSize_t(item as usize);
                if key.is_null() {
                    pyo3::ffi::Py_DECREF(outer);
                    return Err(PyErr::fetch(py));
                }
                let rc = pyo3::ffi::PyDict_SetItem(via_map.as_ptr(), key, outer);
                pyo3::ffi::Py_DECREF(key);
                pyo3::ffi::Py_DECREF(outer);
                if rc < 0 {
                    return Err(PyErr::fetch(py));
                }
            }
        }
    }
    Ok(Some((Some(seg_map), Some(via_map))))
}

/// Wave 31C-2: Fast Rust spatial-grid builder for `plane_fill_model._get_pfm_copper_grid`.
///
/// Builds `(seg_grid, via_grid, max_sr, max_vr)` using `VerifiedDictSchema` + zero-callback
/// exact scalar checks, matching the exact tuple schemas and cell ordering of Python.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn build_pfm_copper_grid_rs<'py>(
    py: Python<'py>,
    segs: &Bound<'py, PyAny>,
    vias: &Bound<'py, PyAny>,
    cell_size: f64,
) -> PyResult<Option<(Bound<'py, pyo3::types::PyDict>, Bound<'py, pyo3::types::PyDict>, f64, f64)>> {
    if !(cell_size.is_finite() && cell_size > 0.0) {
        return Ok(None);
    }
    let inv = 1.0 / cell_size;
    if !inv.is_finite() {
        return Ok(None);
    }
    let Ok(seg_list) = segs.downcast::<pyo3::types::PyList>() else {
        return Ok(None);
    };
    let Ok(via_list) = vias.downcast::<pyo3::types::PyList>() else {
        return Ok(None);
    };
    let sp = seg_list.as_ptr();
    let vp = via_list.as_ptr();
    let ns = unsafe { pyo3::ffi::PyList_Size(sp) } as usize;
    let nv = unsafe { pyo3::ffi::PyList_Size(vp) } as usize;

    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_l = pyo3::intern!(py, "layer").as_ptr();
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_vx = pyo3::intern!(py, "x").as_ptr();
    let k_vy = pyo3::intern!(py, "y").as_ptr();
    let k_vs = pyo3::intern!(py, "size").as_ptr();
    let k_vd = pyo3::intern!(py, "drill").as_ptr();

    struct SegRecMeta {
        idx: usize,
        o_nid: OwnedPyRef,
        o_sx0: OwnedPyRef,
        o_sx1: OwnedPyRef,
        o_sy0: OwnedPyRef,
        o_sy1: OwnedPyRef,
        sr: f64,
    }
    let mut layer_objs: Vec<(OwnedPyRef, String)> = Vec::with_capacity(8);
    let mut layer_ptr_map: Vec<(*mut pyo3::ffi::PyObject, usize)> = Vec::with_capacity(16);
    let mut last_lptr: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
    let mut last_lidx: usize = 0;

    let mut seg_metas: Vec<SegRecMeta> = Vec::with_capacity(ns);
    let mut seg_buckets: rustc_hash::FxHashMap<(usize, i32, i32), Vec<usize>> =
        rustc_hash::FxHashMap::default();
    let mut seg_order: Vec<(usize, i32, i32)> = Vec::new();
    let mut max_sr: f64 = 0.0;
    let mut total_seg_entries: usize = 0;

    unsafe {
        if ns > 0 {
            let Some(first_s) = OwnedPyRef::borrow_from_list(sp, 0) else {
                return Err(PyErr::fetch(py));
            };
            let Some(sc) = VerifiedDictSchema::try_for_item(
                py,
                first_s.as_ptr(),
                [k_nid, k_l, k_sx, k_sy, k_ex, k_ey, k_w],
            )? else {
                return Ok(None);
            };
            for i in 0..ns {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(sp, i as pyo3::ffi::Py_ssize_t) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                let Some(dref) = sc.get_instance_dict(py, item)? else {
                    return Ok(None);
                };
                let dp = dref.as_ptr();
                let o_nid = sc.lookup(py, dp, 0)?;
                let o_l = sc.lookup(py, dp, 1)?;
                if o_nid.is_null() || o_l.is_null()
                    || pyo3::ffi::PyLong_CheckExact(o_nid) == 0
                    || pyo3::ffi::PyUnicode_CheckExact(o_l) == 0
                {
                    return Ok(None);
                }
                let o_x1 = sc.lookup(py, dp, 2)?;
                let o_y1 = sc.lookup(py, dp, 3)?;
                let o_x2 = sc.lookup(py, dp, 4)?;
                let o_y2 = sc.lookup(py, dp, 5)?;
                let Some(x1) = exact_py_f64(o_x1) else { return Ok(None); };
                let Some(y1) = exact_py_f64(o_y1) else { return Ok(None); };
                let Some(x2) = exact_py_f64(o_x2) else { return Ok(None); };
                let Some(y2) = exact_py_f64(o_y2) else { return Ok(None); };
                let o_w = sc.lookup(py, dp, 6)?;
                if o_w.is_null() {
                    // Missing attribute: fall back so Python raises AttributeError.
                    return Ok(None);
                }
                let wv = if o_w == pyo3::ffi::Py_None() {
                    0.0
                } else {
                    let Some(v) = exact_py_f64(o_w) else { return Ok(None); };
                    if v == 0.0 { 0.0 } else { v }
                };
                if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite() && wv.is_finite()) {
                    return Ok(None);
                }
                let sr = (wv * 0.5).max(0.0);
                if sr > max_sr { max_sr = sr; }
                let (sx0, sx1, p_sx0, p_sx1) = if x1 <= x2 { (x1, x2, o_x1, o_x2) } else { (x2, x1, o_x2, o_x1) };
                let (sy0, sy1, p_sy0, p_sy1) = if y1 <= y2 { (y1, y2, o_y1, o_y2) } else { (y2, y1, o_y2, o_y1) };
                let cx0_f = ((sx0 - sr) * inv).floor();
                let cx1_f = ((sx1 + sr) * inv).floor();
                let cy0_f = ((sy0 - sr) * inv).floor();
                let cy1_f = ((sy1 + sr) * inv).floor();
                if !(cx0_f.is_finite() && cx1_f.is_finite() && cy0_f.is_finite() && cy1_f.is_finite())
                    || cx0_f < (i32::MIN / 2) as f64 || cx1_f > (i32::MAX / 2) as f64
                    || cy0_f < (i32::MIN / 2) as f64 || cy1_f > (i32::MAX / 2) as f64
                {
                    return Ok(None);
                }
                let cx0 = cx0_f as i32;
                let cx1 = cx1_f as i32;
                let cy0 = cy0_f as i32;
                let cy1 = cy1_f as i32;
                if cx1 >= cx0 && cy1 >= cy0 {
                    let span = ((cx1 as i64) - (cx0 as i64) + 1).saturating_mul((cy1 as i64) - (cy0 as i64) + 1);
                    if span > 65_536 {
                        return Ok(None);
                    }
                    total_seg_entries = total_seg_entries.saturating_add(span as usize);
                    if total_seg_entries > 20_000_000 {
                        return Ok(None);
                    }
                }
                let lidx = if o_l == last_lptr {
                    last_lidx
                } else if let Some(&(_, idx)) = layer_ptr_map.iter().find(|&&(p, _)| p == o_l) {
                    last_lptr = o_l;
                    last_lidx = idx;
                    idx
                } else {
                    let b_str = Bound::from_borrowed_ptr(py, o_l);
                    let Ok(py_str) = b_str.downcast::<pyo3::types::PyString>() else {
                        return Ok(None);
                    };
                    let s_cow = py_str.to_cow()?;
                    let s_ref: &str = s_cow.as_ref();
                    let idx = if let Some(ex) = layer_objs.iter().position(|(_, s)| s == s_ref) {
                        ex
                    } else {
                        pyo3::ffi::Py_INCREF(o_l);
                        let ni = layer_objs.len();
                        layer_objs.push((OwnedPyRef(o_l), s_ref.to_owned()));
                        ni
                    };
                    if layer_ptr_map.len() < 64 {
                        layer_ptr_map.push((o_l, idx));
                    }
                    last_lptr = o_l;
                    last_lidx = idx;
                    idx
                };
                let rec_i = seg_metas.len();
                pyo3::ffi::Py_INCREF(o_nid);
                pyo3::ffi::Py_INCREF(p_sx0);
                pyo3::ffi::Py_INCREF(p_sx1);
                pyo3::ffi::Py_INCREF(p_sy0);
                pyo3::ffi::Py_INCREF(p_sy1);
                seg_metas.push(SegRecMeta {
                    idx: i,
                    o_nid: OwnedPyRef(o_nid),
                    o_sx0: OwnedPyRef(p_sx0),
                    o_sx1: OwnedPyRef(p_sx1),
                    o_sy0: OwnedPyRef(p_sy0),
                    o_sy1: OwnedPyRef(p_sy1),
                    sr,
                });
                for cx in cx0..=cx1 {
                    for cy in cy0..=cy1 {
                        let k = (lidx, cx, cy);
                        match seg_buckets.entry(k) {
                            std::collections::hash_map::Entry::Occupied(mut e) => {
                                e.get_mut().push(rec_i);
                            }
                            std::collections::hash_map::Entry::Vacant(e) => {
                                seg_order.push(k);
                                e.insert(vec![rec_i]);
                            }
                        }
                    }
                }
            }
        }
    }

    struct ViaRecMeta {
        idx: usize,
        o_nid: OwnedPyRef,
        o_vx: OwnedPyRef,
        o_vy: OwnedPyRef,
        vr: f64,
    }
    let mut via_metas: Vec<ViaRecMeta> = Vec::with_capacity(nv);
    let mut via_buckets: rustc_hash::FxHashMap<(i32, i32), Vec<usize>> =
        rustc_hash::FxHashMap::default();
    let mut via_order: Vec<(i32, i32)> = Vec::new();
    let mut max_vr: f64 = 0.0;
    let mut total_via_entries: usize = 0;

    unsafe {
        if nv > 0 {
            let Some(first_v) = OwnedPyRef::borrow_from_list(vp, 0) else {
                return Err(PyErr::fetch(py));
            };
            let Some(vsc) = VerifiedDictSchema::try_for_item(
                py,
                first_v.as_ptr(),
                [k_nid, k_vx, k_vy, k_vs, k_vd],
            )? else {
                return Ok(None);
            };
            for i in 0..nv {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(vp, i as pyo3::ffi::Py_ssize_t) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                let Some(dref) = vsc.get_instance_dict(py, item)? else {
                    return Ok(None);
                };
                let dp = dref.as_ptr();
                let o_nid = vsc.lookup(py, dp, 0)?;
                if o_nid.is_null() || pyo3::ffi::PyLong_CheckExact(o_nid) == 0 {
                    return Ok(None);
                }
                let o_vx = vsc.lookup(py, dp, 1)?;
                let o_vy = vsc.lookup(py, dp, 2)?;
                let Some(vx) = exact_py_f64(o_vx) else { return Ok(None); };
                let Some(vy) = exact_py_f64(o_vy) else { return Ok(None); };
                let o_vs = vsc.lookup(py, dp, 3)?;
                if o_vs.is_null() {
                    // Missing attribute: fall back so Python raises AttributeError.
                    return Ok(None);
                }
                let vs = if o_vs == pyo3::ffi::Py_None() {
                    0.0
                } else {
                    let Some(v) = exact_py_f64(o_vs) else { return Ok(None); };
                    if v == 0.0 { 0.0 } else { v }
                };
                let o_vd = vsc.lookup(py, dp, 4)?;
                let vd = if o_vd.is_null() || o_vd == pyo3::ffi::Py_None() {
                    0.0
                } else {
                    let Some(v) = exact_py_f64(o_vd) else { return Ok(None); };
                    if v == 0.0 { 0.0 } else { v }
                };
                if !(vx.is_finite() && vy.is_finite() && vs.is_finite() && vd.is_finite()) {
                    return Ok(None);
                }
                let vr = vs.max(vd).max(0.0) * 0.5;
                if vr > max_vr { max_vr = vr; }
                let cx0_f = ((vx - vr) * inv).floor();
                let cx1_f = ((vx + vr) * inv).floor();
                let cy0_f = ((vy - vr) * inv).floor();
                let cy1_f = ((vy + vr) * inv).floor();
                if !(cx0_f.is_finite() && cx1_f.is_finite() && cy0_f.is_finite() && cy1_f.is_finite())
                    || cx0_f < (i32::MIN / 2) as f64 || cx1_f > (i32::MAX / 2) as f64
                    || cy0_f < (i32::MIN / 2) as f64 || cy1_f > (i32::MAX / 2) as f64
                {
                    return Ok(None);
                }
                let cx0 = cx0_f as i32;
                let cx1 = cx1_f as i32;
                let cy0 = cy0_f as i32;
                let cy1 = cy1_f as i32;
                if cx1 >= cx0 && cy1 >= cy0 {
                    let span = ((cx1 as i64) - (cx0 as i64) + 1).saturating_mul((cy1 as i64) - (cy0 as i64) + 1);
                    if span > 65_536 {
                        return Ok(None);
                    }
                    total_via_entries = total_via_entries.saturating_add(span as usize);
                    if total_via_entries > 20_000_000 {
                        return Ok(None);
                    }
                }
                let rec_i = via_metas.len();
                pyo3::ffi::Py_INCREF(o_nid);
                pyo3::ffi::Py_INCREF(o_vx);
                pyo3::ffi::Py_INCREF(o_vy);
                via_metas.push(ViaRecMeta {
                    idx: i,
                    o_nid: OwnedPyRef(o_nid),
                    o_vx: OwnedPyRef(o_vx),
                    o_vy: OwnedPyRef(o_vy),
                    vr,
                });
                for cx in cx0..=cx1 {
                    for cy in cy0..=cy1 {
                        let k = (cx, cy);
                        match via_buckets.entry(k) {
                            std::collections::hash_map::Entry::Occupied(mut e) => {
                                e.get_mut().push(rec_i);
                            }
                            std::collections::hash_map::Entry::Vacant(e) => {
                                via_order.push(k);
                                e.insert(vec![rec_i]);
                            }
                        }
                    }
                }
            }
        }
    }

    // Build ONE shared Python record tuple per segment / via (exact same object shared across cells!)
    let mut seg_rec_objs: Vec<OwnedPyRef> = Vec::with_capacity(seg_metas.len());
    unsafe {
        for m in &seg_metas {
            let item = pyo3::ffi::PyList_GetItem(sp, m.idx as pyo3::ffi::Py_ssize_t);
            let tup = pyo3::ffi::PyTuple_New(8);
            if tup.is_null() { return Err(PyErr::fetch(py)); }
            tuple_set_checked(py, tup, 0, pyo3::ffi::PyLong_FromSize_t(m.idx))?;
            pyo3::ffi::Py_INCREF(item);
            pyo3::ffi::PyTuple_SetItem(tup, 1, item);
            let p_nid = m.o_nid.as_ptr();
            pyo3::ffi::Py_INCREF(p_nid);
            pyo3::ffi::PyTuple_SetItem(tup, 2, p_nid);
            let p_sx0 = m.o_sx0.as_ptr();
            pyo3::ffi::Py_INCREF(p_sx0);
            pyo3::ffi::PyTuple_SetItem(tup, 3, p_sx0);
            let p_sx1 = m.o_sx1.as_ptr();
            pyo3::ffi::Py_INCREF(p_sx1);
            pyo3::ffi::PyTuple_SetItem(tup, 4, p_sx1);
            let p_sy0 = m.o_sy0.as_ptr();
            pyo3::ffi::Py_INCREF(p_sy0);
            pyo3::ffi::PyTuple_SetItem(tup, 5, p_sy0);
            let p_sy1 = m.o_sy1.as_ptr();
            pyo3::ffi::Py_INCREF(p_sy1);
            pyo3::ffi::PyTuple_SetItem(tup, 6, p_sy1);
            tuple_set_checked(py, tup, 7, pyo3::ffi::PyFloat_FromDouble(m.sr))?;
            seg_rec_objs.push(OwnedPyRef(tup));
        }
    }
    let mut via_rec_objs: Vec<OwnedPyRef> = Vec::with_capacity(via_metas.len());
    unsafe {
        for m in &via_metas {
            let item = pyo3::ffi::PyList_GetItem(vp, m.idx as pyo3::ffi::Py_ssize_t);
            let tup = pyo3::ffi::PyTuple_New(6);
            if tup.is_null() { return Err(PyErr::fetch(py)); }
            tuple_set_checked(py, tup, 0, pyo3::ffi::PyLong_FromSize_t(m.idx))?;
            pyo3::ffi::Py_INCREF(item);
            pyo3::ffi::PyTuple_SetItem(tup, 1, item);
            let p_nid = m.o_nid.as_ptr();
            pyo3::ffi::Py_INCREF(p_nid);
            pyo3::ffi::PyTuple_SetItem(tup, 2, p_nid);
            let p_vx = m.o_vx.as_ptr();
            pyo3::ffi::Py_INCREF(p_vx);
            pyo3::ffi::PyTuple_SetItem(tup, 3, p_vx);
            let p_vy = m.o_vy.as_ptr();
            pyo3::ffi::Py_INCREF(p_vy);
            pyo3::ffi::PyTuple_SetItem(tup, 4, p_vy);
            tuple_set_checked(py, tup, 5, pyo3::ffi::PyFloat_FromDouble(m.vr))?;
            via_rec_objs.push(OwnedPyRef(tup));
        }
    }

    let seg_grid = pyo3::types::PyDict::new(py);
    for k @ (lidx, cx, cy) in seg_order {
        let Some(indices) = seg_buckets.remove(&k) else { continue; };
        unsafe {
            let blist = pyo3::ffi::PyList_New(indices.len() as pyo3::ffi::Py_ssize_t);
            if blist.is_null() { return Err(PyErr::fetch(py)); }
            for (pos, &ri) in indices.iter().enumerate() {
                let rptr = seg_rec_objs[ri].as_ptr();
                pyo3::ffi::Py_INCREF(rptr);
                pyo3::ffi::PyList_SetItem(blist, pos as pyo3::ffi::Py_ssize_t, rptr);
            }
            let key = pyo3::ffi::PyTuple_New(3);
            if key.is_null() {
                pyo3::ffi::Py_DECREF(blist);
                return Err(PyErr::fetch(py));
            }
            let lptr = layer_objs[lidx].0.as_ptr();
            pyo3::ffi::Py_INCREF(lptr);
            pyo3::ffi::PyTuple_SetItem(key, 0, lptr);
            let py_cx = pyo3::ffi::PyLong_FromLong(cx as std::os::raw::c_long);
            if py_cx.is_null() {
                pyo3::ffi::Py_DECREF(key);
                pyo3::ffi::Py_DECREF(blist);
                return Err(PyErr::fetch(py));
            }
            pyo3::ffi::PyTuple_SetItem(key, 1, py_cx);
            let py_cy = pyo3::ffi::PyLong_FromLong(cy as std::os::raw::c_long);
            if py_cy.is_null() {
                pyo3::ffi::Py_DECREF(key);
                pyo3::ffi::Py_DECREF(blist);
                return Err(PyErr::fetch(py));
            }
            pyo3::ffi::PyTuple_SetItem(key, 2, py_cy);
            let rc = pyo3::ffi::PyDict_SetItem(seg_grid.as_ptr(), key, blist);
            pyo3::ffi::Py_DECREF(key);
            pyo3::ffi::Py_DECREF(blist);
            if rc < 0 {
                return Err(PyErr::fetch(py));
            }
        }
    }
    let via_grid = pyo3::types::PyDict::new(py);
    for k @ (cx, cy) in via_order {
        let Some(indices) = via_buckets.remove(&k) else { continue; };
        unsafe {
            let blist = pyo3::ffi::PyList_New(indices.len() as pyo3::ffi::Py_ssize_t);
            if blist.is_null() { return Err(PyErr::fetch(py)); }
            for (pos, &ri) in indices.iter().enumerate() {
                let rptr = via_rec_objs[ri].as_ptr();
                pyo3::ffi::Py_INCREF(rptr);
                pyo3::ffi::PyList_SetItem(blist, pos as pyo3::ffi::Py_ssize_t, rptr);
            }
            let key = pyo3::ffi::PyTuple_New(2);
            if key.is_null() {
                pyo3::ffi::Py_DECREF(blist);
                return Err(PyErr::fetch(py));
            }
            let py_cx = pyo3::ffi::PyLong_FromLong(cx as std::os::raw::c_long);
            if py_cx.is_null() {
                pyo3::ffi::Py_DECREF(key);
                pyo3::ffi::Py_DECREF(blist);
                return Err(PyErr::fetch(py));
            }
            pyo3::ffi::PyTuple_SetItem(key, 0, py_cx);
            let py_cy = pyo3::ffi::PyLong_FromLong(cy as std::os::raw::c_long);
            if py_cy.is_null() {
                pyo3::ffi::Py_DECREF(key);
                pyo3::ffi::Py_DECREF(blist);
                return Err(PyErr::fetch(py));
            }
            pyo3::ffi::PyTuple_SetItem(key, 1, py_cy);
            let rc = pyo3::ffi::PyDict_SetItem(via_grid.as_ptr(), key, blist);
            pyo3::ffi::Py_DECREF(key);
            pyo3::ffi::Py_DECREF(blist);
            if rc < 0 {
                return Err(PyErr::fetch(py));
            }
        }
    }
    Ok(Some((seg_grid, via_grid, max_sr, max_vr)))
}

#[pyfunction]
fn fast_tap_spatial_digest(
    py: Python<'_>,
    segs: &Bound<'_, PyAny>,
    vias: &Bound<'_, PyAny>,
    pads_by_net: &Bound<'_, PyAny>,
) -> PyResult<Option<(u64, u64, usize, usize, usize)>> {
    let Some(((sh1, sh2, n_segs), (vh1, vh2, n_vias), (ph1, ph2, n_pads))) =
        fast_tap_spatial_digest_parts(py, segs, vias, pads_by_net)?
    else {
        return Ok(None);
    };
    let mut h1 = sh1;
    let mut h2 = sh2;
    mix128(&mut h1, &mut h2, 0xAAAA_5555_1111_2222);
    mix128(&mut h1, &mut h2, vh1);
    mix128(&mut h1, &mut h2, vh2);
    mix128(&mut h1, &mut h2, n_vias as u64);
    mix128(&mut h1, &mut h2, 0x5555_AAAA_3333_4444);
    mix128(&mut h1, &mut h2, ph1);
    mix128(&mut h1, &mut h2, ph2);
    mix128(&mut h1, &mut h2, n_pads as u64);
    Ok(Some((h1, h2, n_segs, n_vias, n_pads)))
}

/// Single-pass 128-bit spatial digest returning `Some((seg_sig, via_sig, pad_sig))`
/// structurally (no `PyObject_Hash`, includes `graphic_ring` in both list & iterable
/// branches, and encodes pad dict keys structurally so `-1` vs `-2` never collide).
/// Returns `None` if any unsupported custom/subclass/oversized-int value is encountered.
#[pyfunction]
fn fast_tap_spatial_digest_parts(
    py: Python<'_>,
    segs: &Bound<'_, PyAny>,
    vias: &Bound<'_, PyAny>,
    pads_by_net: &Bound<'_, PyAny>,
) -> PyResult<Option<((u64, u64, usize), (u64, u64, usize), (u64, u64, usize))>> {
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_g = pyo3::intern!(py, "graphic").as_ptr();
    let k_gr = pyo3::intern!(py, "graphic_ring").as_ptr();
    let k_or = pyo3::intern!(py, "owner_ref").as_ptr();
    let k_l = pyo3::intern!(py, "layer").as_ptr();
    let k_x = pyo3::intern!(py, "x").as_ptr();
    let k_y = pyo3::intern!(py, "y").as_ptr();
    let k_sz = pyo3::intern!(py, "size").as_ptr();
    let k_gx = pyo3::intern!(py, "global_x").as_ptr();
    let k_gy = pyo3::intern!(py, "global_y").as_ptr();
    let k_psx = pyo3::intern!(py, "size_x").as_ptr();
    let k_psy = pyo3::intern!(py, "size_y").as_ptr();

    let mut sh1: u64 = 0x243F_6A88_85A3_08D3;
    let mut sh2: u64 = 0x1319_8A2E_0370_7344;
    let mut n_segs: usize = 0;

    if let Ok(seg_list) = segs.downcast::<PyList>() {
        let lp = seg_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            n_segs = n as usize;
            mix128(&mut sh1, &mut sh2, n as u64);
            let seg_schema = if n > 0 {
                let Some(first_ref) = OwnedPyRef::borrow_from_list(lp, 0) else {
                    return Err(PyErr::fetch(py));
                };
                VerifiedDictSchema::try_for_item(
                    py, first_ref.as_ptr(), [k_sx, k_sy, k_ex, k_ey, k_w, k_g, k_gr, k_or, k_l],
                )?
            } else {
                None
            };
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                mix128(&mut sh1, &mut sh2, item as usize as u64);
                if let Some(ref sc) = seg_schema {
                    if let Some(d_ref) = sc.get_instance_dict(py, item)? {
                        let d = d_ref.as_ptr();
                        if !mix_f64_borrowed(py, item, k_sx, sc.lookup(py, d, 0)?, &mut sh1, &mut sh2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_sy, sc.lookup(py, d, 1)?, &mut sh1, &mut sh2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_ex, sc.lookup(py, d, 2)?, &mut sh1, &mut sh2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_ey, sc.lookup(py, d, 3)?, &mut sh1, &mut sh2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_w, sc.lookup(py, d, 4)?, &mut sh1, &mut sh2)? { return Ok(None); }
                        if !mix_opt_borrowed(sc.lookup(py, d, 5)?, 0xDEAD_BEEF_0000_0001, &mut sh1, &mut sh2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 6)?, 0xDEAD_BEEF_0000_0001, &mut sh1, &mut sh2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 7)?, 0xDEAD_BEEF_0000_0001, &mut sh1, &mut sh2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 8)?, 0xDEAD_BEEF_0000_0001, &mut sh1, &mut sh2)
                        {
                            return Ok(None);
                        }
                        continue;
                    }
                }
                if !mix_f64_attr(py, item, k_sx, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_sy, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_ex, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_ey, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_w, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_opt_exact_attr(py, item, k_g, &mut sh1, &mut sh2)?
                    || !mix_opt_exact_attr(py, item, k_gr, &mut sh1, &mut sh2)?
                    || !mix_opt_exact_attr(py, item, k_or, &mut sh1, &mut sh2)?
                    || !mix_opt_exact_attr(py, item, k_l, &mut sh1, &mut sh2)?
                {
                    return Ok(None);
                }
            }
        }
    } else {
        for item_res in segs.try_iter()? {
            let item = item_res?;
            n_segs += 1;
            let p = item.as_ptr();
            unsafe {
                mix128(&mut sh1, &mut sh2, p as usize as u64);
                if !mix_f64_attr(py, p, k_sx, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_sy, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_ex, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_ey, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_w, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_opt_exact_attr(py, p, k_g, &mut sh1, &mut sh2)?
                    || !mix_opt_exact_attr(py, p, k_gr, &mut sh1, &mut sh2)?
                    || !mix_opt_exact_attr(py, p, k_or, &mut sh1, &mut sh2)?
                    || !mix_opt_exact_attr(py, p, k_l, &mut sh1, &mut sh2)?
                {
                    return Ok(None);
                }
            }
        }
    }

    let mut vh1: u64 = 0x517C_C1B7_2722_0A95;
    let mut vh2: u64 = 0x94D0_49BB_1331_11EB;
    let mut n_vias: usize = 0;

    if let Ok(via_list) = vias.downcast::<PyList>() {
        let lp = via_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            n_vias = n as usize;
            mix128(&mut vh1, &mut vh2, n as u64);
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                mix128(&mut vh1, &mut vh2, item as usize as u64);
                if !mix_f64_attr(py, item, k_x, &mut vh1, &mut vh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_y, &mut vh1, &mut vh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_sz, &mut vh1, &mut vh2)? { return Ok(None); }
            }
        }
    } else {
        for item_res in vias.try_iter()? {
            let item = item_res?;
            n_vias += 1;
            let p = item.as_ptr();
            unsafe {
                mix128(&mut vh1, &mut vh2, p as usize as u64);
                if !mix_f64_attr(py, p, k_x, &mut vh1, &mut vh2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_y, &mut vh1, &mut vh2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_sz, &mut vh1, &mut vh2)? { return Ok(None); }
            }
        }
    }

    let mut ph1: u64 = 0xBF58_476D_1CE4_E5B9;
    let mut ph2: u64 = 0xD6E8_FEB8_6659_FD93;
    let mut n_pads: usize = 0;

    if let Ok(pdict) = pads_by_net.downcast::<PyDict>() {
        for (nid_obj, pads_obj) in pdict.iter() {
            unsafe {
                if !mix_pyobj_exact(nid_obj.as_ptr(), &mut ph1, &mut ph2, 0) {
                    return Ok(None);
                }
            }
            if let Ok(plist) = pads_obj.downcast::<PyList>() {
                let lp = plist.as_ptr();
                unsafe {
                    let n = pyo3::ffi::PyList_Size(lp);
                    n_pads += n as usize;
                    mix128(&mut ph1, &mut ph2, n as u64);
                    for i in 0..n {
                        let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                            return Err(PyErr::fetch(py));
                        };
                        let item = item_ref.as_ptr();
                        mix128(&mut ph1, &mut ph2, item as usize as u64);
                        if !mix_f64_attr(py, item, k_gx, &mut ph1, &mut ph2)? { return Ok(None); }
                        if !mix_f64_attr(py, item, k_gy, &mut ph1, &mut ph2)? { return Ok(None); }
                        if !mix_f64_attr(py, item, k_psx, &mut ph1, &mut ph2)? { return Ok(None); }
                        if !mix_f64_attr(py, item, k_psy, &mut ph1, &mut ph2)? { return Ok(None); }
                    }
                }
            } else {
                for pad_res in pads_obj.try_iter()? {
                    let pad = pad_res?;
                    n_pads += 1;
                    let p = pad.as_ptr();
                    unsafe {
                        mix128(&mut ph1, &mut ph2, p as usize as u64);
                        if !mix_f64_attr(py, p, k_gx, &mut ph1, &mut ph2)? { return Ok(None); }
                        if !mix_f64_attr(py, p, k_gy, &mut ph1, &mut ph2)? { return Ok(None); }
                        if !mix_f64_attr(py, p, k_psx, &mut ph1, &mut ph2)? { return Ok(None); }
                        if !mix_f64_attr(py, p, k_psy, &mut ph1, &mut ph2)? { return Ok(None); }
                    }
                }
            }
        }
    } else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "pads_by_net must be a dict",
        ));
    }

    Ok(Some(((sh1, sh2, n_segs), (vh1, vh2, n_vias), (ph1, ph2, n_pads))))
}

/// Fast 128-bit single-pass structural pad-geometry digest over `pads_by_net`
/// for `single_ended_routing._foreign_pad_arrays` cache validation.
/// Captures every field read by `_foreign_pad_arrays` + `_custom_pad_*_dist`
/// (`net_id`, `global_x`, `global_y`, `size_x`, `size_y`, `shape`, `layers`,
/// `rotation`, `rect_rotation`, `drill`, `roundrect_rratio`, `local_clearance`,
/// `polygons`). Returns `None` on unsupported/custom types so Python falls back.
#[pyfunction]
fn fast_pads_by_net_geom_digest(
    py: Python<'_>,
    pads_by_net: &Bound<'_, PyAny>,
) -> PyResult<Option<(u64, u64, usize)>> {
    let pdict_ptr = pads_by_net.as_ptr();
    let is_exact_dict = unsafe { pyo3::ffi::PyDict_CheckExact(pdict_ptr) != 0 };
    let is_exact_defaultdict = if is_exact_dict {
        false
    } else {
        match py.import("collections").and_then(|c| c.getattr("defaultdict")) {
            Ok(dd_cls) => unsafe {
                pyo3::ffi::Py_TYPE(pdict_ptr) as *mut pyo3::ffi::PyObject == dd_cls.as_ptr()
            },
            Err(_) => false,
        }
    };
    if !is_exact_dict && !is_exact_defaultdict {
        return Ok(None);
    }
    let Ok(pdict) = pads_by_net.downcast::<PyDict>() else {
        return Ok(None);
    };
    let k_gx = pyo3::intern!(py, "global_x").as_ptr();
    let k_gy = pyo3::intern!(py, "global_y").as_ptr();
    let k_sx = pyo3::intern!(py, "size_x").as_ptr();
    let k_sy = pyo3::intern!(py, "size_y").as_ptr();
    let k_sh = pyo3::intern!(py, "shape").as_ptr();
    let k_ls = pyo3::intern!(py, "layers").as_ptr();
    let k_rot = pyo3::intern!(py, "rotation").as_ptr();
    let k_rrot = pyo3::intern!(py, "rect_rotation").as_ptr();
    let k_dr = pyo3::intern!(py, "drill").as_ptr();
    let k_rrr = pyo3::intern!(py, "roundrect_rratio").as_ptr();
    let k_lc = pyo3::intern!(py, "local_clearance").as_ptr();
    let k_polys = pyo3::intern!(py, "polygons").as_ptr();
    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_ptype = pyo3::intern!(py, "pad_type").as_ptr();
    let k_dw = pyo3::intern!(py, "drill_w").as_ptr();
    let k_dh = pyo3::intern!(py, "drill_h").as_ptr();
    let k_hx = pyo3::intern!(py, "hole_x").as_ptr();
    let k_hy = pyo3::intern!(py, "hole_y").as_ptr();
    let k_tls = pyo3::intern!(py, "trapezoid_layer_specs").as_ptr();
    let k_tpolys = pyo3::intern!(py, "trapezoid_polygons").as_ptr();
    let k_tub = pyo3::intern!(py, "_trapezoid_unrot_bbox").as_ptr();

    let mut h1: u64 = 0x3C6E_F372_FE94_F82B;
    let mut h2: u64 = 0xA54F_F53A_5F1D_36F1;
    let mut n_pads: usize = 0;

    let mix_one = |p: *mut pyo3::ffi::PyObject, h1: &mut u64, h2: &mut u64| -> PyResult<bool> {
        unsafe {
            mix128(h1, h2, p as usize as u64);
            if !mix_f64_attr(py, p, k_gx, h1, h2)? { return Ok(false); }
            if !mix_f64_attr(py, p, k_gy, h1, h2)? { return Ok(false); }
            if !mix_f64_attr(py, p, k_sx, h1, h2)? { return Ok(false); }
            if !mix_f64_attr(py, p, k_sy, h1, h2)? { return Ok(false); }
            if !mix_opt_exact_attr(py, p, k_sh, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_ls, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_rot, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_rrot, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_dr, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_rrr, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_lc, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_polys, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_nid, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_ptype, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_dw, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_dh, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_hx, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_hy, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_tls, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_tpolys, h1, h2)?
                || !mix_opt_exact_attr(py, p, k_tub, h1, h2)?
            {
                return Ok(false);
            }
            Ok(true)
        }
    };

    for (nid_obj, pads_obj) in pdict.iter() {
        unsafe {
            if !mix_pyobj_exact(nid_obj.as_ptr(), &mut h1, &mut h2, 0) {
                return Ok(None);
            }
        }
        let pobj_ptr = pads_obj.as_ptr();
        if unsafe { pyo3::ffi::PyList_CheckExact(pobj_ptr) != 0 } {
            unsafe {
                let n = pyo3::ffi::PyList_Size(pobj_ptr);
                n_pads += n as usize;
                mix128(&mut h1, &mut h2, n as u64);
                for i in 0..n {
                    let Some(item_ref) = OwnedPyRef::borrow_from_list(pobj_ptr, i) else {
                        return Err(PyErr::fetch(py));
                    };
                    if !mix_one(item_ref.as_ptr(), &mut h1, &mut h2)? {
                        return Ok(None);
                    }
                }
            }
        } else if unsafe { pyo3::ffi::PyTuple_CheckExact(pobj_ptr) != 0 } {
            unsafe {
                let n = pyo3::ffi::PyTuple_Size(pobj_ptr);
                n_pads += n as usize;
                mix128(&mut h1, &mut h2, n as u64);
                for i in 0..n {
                    let item_ptr = pyo3::ffi::PyTuple_GetItem(pobj_ptr, i);
                    if item_ptr.is_null() {
                        return Err(PyErr::fetch(py));
                    }
                    if !mix_one(item_ptr, &mut h1, &mut h2)? {
                        return Ok(None);
                    }
                }
            }
        } else {
            // Custom sequence/list subclass (may override __iter__): refuse digest caching.
            return Ok(None);
        }
    }
    Ok(Some((h1, h2, n_pads)))
}

/// Fast 128-bit full copper-geometry digest for `obstacle_map.py::build_base_obstacle_map`
/// template cache validation. Captures every segment & via field that affects obstacle
/// stamping structurally (no `PyObject_Hash`). Returns `None` on unsupported custom values.
#[pyfunction]
fn fast_copper_geom_digest(
    py: Python<'_>,
    segs: &Bound<'_, PyAny>,
    vias: &Bound<'_, PyAny>,
) -> PyResult<Option<(u64, u64, usize, usize)>> {
    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_l = pyo3::intern!(py, "layer").as_ptr();
    let k_g = pyo3::intern!(py, "graphic").as_ptr();
    let k_gf = pyo3::intern!(py, "graphic_filled").as_ptr();
    let k_gr = pyo3::intern!(py, "graphic_ring").as_ptr();
    let k_gk = pyo3::intern!(py, "graphic_kind").as_ptr();
    let k_gc = pyo3::intern!(py, "graphic_circle").as_ptr();
    let k_or = pyo3::intern!(py, "owner_ref").as_ptr();
    let k_x = pyo3::intern!(py, "x").as_ptr();
    let k_y = pyo3::intern!(py, "y").as_ptr();
    let k_sz = pyo3::intern!(py, "size").as_ptr();
    let k_dr = pyo3::intern!(py, "drill").as_ptr();
    let k_ls = pyo3::intern!(py, "layers").as_ptr();
    let k_vt = pyo3::intern!(py, "via_type").as_ptr();

    let mut h1: u64 = 0xA409_3822_299F_31D0;
    let mut h2: u64 = 0x082E_FA98_EC4E_6C89;
    let mut n_segs: usize = 0;
    let mut n_vias: usize = 0;

    if let Ok(seg_list) = segs.downcast::<PyList>() {
        let lp = seg_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            n_segs = n as usize;
            mix128(&mut h1, &mut h2, n as u64);
            let seg_schema = if n > 0 {
                let Some(first_ref) = OwnedPyRef::borrow_from_list(lp, 0) else {
                    return Err(PyErr::fetch(py));
                };
                VerifiedDictSchema::try_for_item(
                    py, first_ref.as_ptr(),
                    [k_sx, k_sy, k_ex, k_ey, k_w, k_nid, k_l, k_g, k_gf, k_gr, k_gk, k_gc, k_or],
                )?
            } else {
                None
            };
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                mix128(&mut h1, &mut h2, item as usize as u64);
                if let Some(ref sc) = seg_schema {
                    if let Some(d_ref) = sc.get_instance_dict(py, item)? {
                        let d = d_ref.as_ptr();
                        if !mix_f64_borrowed(py, item, k_sx, sc.lookup(py, d, 0)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_sy, sc.lookup(py, d, 1)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_ex, sc.lookup(py, d, 2)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_ey, sc.lookup(py, d, 3)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_w, sc.lookup(py, d, 4)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_opt_borrowed(sc.lookup(py, d, 5)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 6)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 7)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 8)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 9)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 10)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 11)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 12)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                        {
                            return Ok(None);
                        }
                        continue;
                    }
                }
                if !mix_f64_attr(py, item, k_sx, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_sy, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_ex, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_ey, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_w, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_opt_exact_attr(py, item, k_nid, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, item, k_l, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, item, k_g, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, item, k_gf, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, item, k_gr, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, item, k_gk, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, item, k_gc, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, item, k_or, &mut h1, &mut h2)?
                {
                    return Ok(None);
                }
            }
        }
    } else {
        for item_res in segs.try_iter()? {
            let item = item_res?;
            n_segs += 1;
            let p = item.as_ptr();
            unsafe {
                mix128(&mut h1, &mut h2, p as usize as u64);
                if !mix_f64_attr(py, p, k_sx, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_sy, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_ex, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_ey, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_w, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_opt_exact_attr(py, p, k_nid, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, p, k_l, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, p, k_g, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, p, k_gf, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, p, k_gr, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, p, k_gk, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, p, k_gc, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, p, k_or, &mut h1, &mut h2)?
                {
                    return Ok(None);
                }
            }
        }
    }

    mix128(&mut h1, &mut h2, 0x1337_C0DE_9876_5432);

    if let Ok(via_list) = vias.downcast::<PyList>() {
        let lp = via_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            n_vias = n as usize;
            mix128(&mut h1, &mut h2, n as u64);
            let via_schema = if n > 0 {
                let Some(first_ref) = OwnedPyRef::borrow_from_list(lp, 0) else {
                    return Err(PyErr::fetch(py));
                };
                VerifiedDictSchema::try_for_item(
                    py, first_ref.as_ptr(),
                    [k_x, k_y, k_sz, k_dr, k_nid, k_vt, k_ls],
                )?
            } else {
                None
            };
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                mix128(&mut h1, &mut h2, item as usize as u64);
                if let Some(ref sc) = via_schema {
                    if let Some(d_ref) = sc.get_instance_dict(py, item)? {
                        let d = d_ref.as_ptr();
                        if !mix_f64_borrowed(py, item, k_x, sc.lookup(py, d, 0)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_y, sc.lookup(py, d, 1)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_sz, sc.lookup(py, d, 2)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_dr, sc.lookup(py, d, 3)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_opt_borrowed(sc.lookup(py, d, 4)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 5)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 6)?, 0x7400_0001, &mut h1, &mut h2)
                        {
                            return Ok(None);
                        }
                        continue;
                    }
                }
                if !mix_f64_attr(py, item, k_x, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_y, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_sz, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_dr, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_opt_exact_attr(py, item, k_nid, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, item, k_vt, &mut h1, &mut h2)?
                    || !mix_via_layers_attr_exact(py, item, k_ls, &mut h1, &mut h2)?
                {
                    return Ok(None);
                }
            }
        }
    } else {
        for item_res in vias.try_iter()? {
            let item = item_res?;
            n_vias += 1;
            let p = item.as_ptr();
            unsafe {
                mix128(&mut h1, &mut h2, p as usize as u64);
                if !mix_f64_attr(py, p, k_x, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_y, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_sz, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_dr, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_opt_exact_attr(py, p, k_nid, &mut h1, &mut h2)?
                    || !mix_opt_exact_attr(py, p, k_vt, &mut h1, &mut h2)?
                    || !mix_via_layers_attr_exact(py, p, k_ls, &mut h1, &mut h2)?
                {
                    return Ok(None);
                }
            }
        }
    }

    Ok(Some((h1, h2, n_segs, n_vias)))
}

/// Wave 40C: Per-`(zone_net_id, zone_layer)` foreign-copper structural digest.
///
/// Mirrors `fast_copper_geom_digest`'s exact field coverage (all 13 segment attrs and
/// 7 via attrs, zero pointer mixing so identical-geometry CopperViews match `_base`),
/// while skipping segments not on `zone_layer`, same-net segments (`zone_net_id != 0 &&
/// seg.net_id == zone_net_id`), and same-net vias (`zone_net_id != 0 && via.net_id ==
/// zone_net_id`). Returns `None` on any unsupported/custom attribute type so Python
/// falls back cleanly to exact `_foreign_copper`.
/// Wave 78 (GitHub #56): Single-pass exact prefix + full geometry digest for
/// incremental `_thermal_copper_spatial_index` updates. Hashes every segment's
/// `(ptr, layer, [inner: start_x, start_y, end_x, end_y, width, net_id])` and
/// every via's `(ptr, x, y, size, drill, net_id, via_type, layers)`, snapshotting
/// the running 128-bit digest at `seg_prefix_len` / `via_prefix_len` so append-only
/// commits are verified tamper-free across the entire prefix in ~0.5 ms.
#[pyfunction]
fn fast_thermal_copper_prefix_digest_rs(
    py: Python<'_>,
    segs: &Bound<'_, PyAny>,
    seg_prefix_len: usize,
    vias: &Bound<'_, PyAny>,
    via_prefix_len: usize,
) -> PyResult<Option<(u64, u64, u64, u64, u64, u64, u64, u64)>> {
    // Codex L4: require exact PyList (reject list subclasses whose __getitem__ may diverge)
    if unsafe { pyo3::ffi::PyList_CheckExact(segs.as_ptr()) == 0 || pyo3::ffi::PyList_CheckExact(vias.as_ptr()) == 0 } {
        return Ok(None);
    }
    let seg_list = match segs.downcast::<PyList>() {
        Ok(l) => l,
        Err(_) => return Ok(None),
    };
    let via_list = match vias.downcast::<PyList>() {
        Ok(l) => l,
        Err(_) => return Ok(None),
    };
    let k_l = pyo3::intern!(py, "layer").as_ptr();
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_x = pyo3::intern!(py, "x").as_ptr();
    let k_y = pyo3::intern!(py, "y").as_ptr();
    let k_sz = pyo3::intern!(py, "size").as_ptr();
    let k_dr = pyo3::intern!(py, "drill").as_ptr();
    let k_vt = pyo3::intern!(py, "via_type").as_ptr();
    let k_ls = pyo3::intern!(py, "layers").as_ptr();

    let mut sh1: u64 = 0xA409_3822_299F_31D0;
    let mut sh2: u64 = 0x082E_FA98_EC4E_6C89;
    let mut sp1: u64 = 0;
    let mut sp2: u64 = 0;
    let mut sp_set = false;

    unsafe {
        let lp = seg_list.as_ptr();
        let n = pyo3::ffi::PyList_Size(lp) as usize;
        if seg_prefix_len > n {
            return Ok(None);
        }
        if seg_prefix_len == 0 {
            sp1 = sh1;
            sp2 = sh2;
            sp_set = true;
        }
        let seg_schema = if n > 0 {
            let Some(first_ref) = OwnedPyRef::borrow_from_list(lp, 0) else {
                return Err(PyErr::fetch(py));
            };
            VerifiedDictSchema::try_for_item(
                py, first_ref.as_ptr(),
                [k_l, k_sx, k_sy, k_ex, k_ey, k_w, k_nid],
            )?
        } else {
            None
        };
        let k_fcu = pyo3::intern!(py, "F.Cu").as_ptr();
        let k_bcu = pyo3::intern!(py, "B.Cu").as_ptr();
        // Codex L2: check exact Unicode and propagate any PyUnicode_Compare error cleanly
        let is_outer_layer = |lobj: *mut pyo3::ffi::PyObject| -> PyResult<bool> {
            if lobj.is_null() {
                return Ok(false);
            }
            if lobj == k_fcu || lobj == k_bcu {
                return Ok(true);
            }
            if pyo3::ffi::PyUnicode_CheckExact(lobj) == 0 {
                return Ok(false);
            }
            let c1 = pyo3::ffi::PyUnicode_Compare(lobj, k_fcu);
            if c1 == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                return Err(PyErr::fetch(py));
            }
            if c1 == 0 {
                return Ok(true);
            }
            let c2 = pyo3::ffi::PyUnicode_Compare(lobj, k_bcu);
            if c2 == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                return Err(PyErr::fetch(py));
            }
            Ok(c2 == 0)
        };

        for i in 0..n {
            let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i as pyo3::ffi::Py_ssize_t) else {
                return Err(PyErr::fetch(py));
            };
            let item = item_ref.as_ptr();
            mix128(&mut sh1, &mut sh2, item as usize as u64);
            let mut handled = false;
            if let Some(ref sc) = seg_schema {
                if let Some(d_ref) = sc.get_instance_dict(py, item)? {
                    let d = d_ref.as_ptr();
                    let lobj = sc.lookup(py, d, 0)?;
                    if !mix_opt_borrowed(lobj, 0xDEAD_BEEF_0000_0001, &mut sh1, &mut sh2) {
                        return Ok(None);
                    }
                    if !is_outer_layer(lobj)? {
                        if !mix_f64_borrowed(py, item, k_sx, sc.lookup(py, d, 1)?, &mut sh1, &mut sh2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_sy, sc.lookup(py, d, 2)?, &mut sh1, &mut sh2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_ex, sc.lookup(py, d, 3)?, &mut sh1, &mut sh2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_ey, sc.lookup(py, d, 4)?, &mut sh1, &mut sh2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_w, sc.lookup(py, d, 5)?, &mut sh1, &mut sh2)? { return Ok(None); }
                        if !mix_opt_borrowed(sc.lookup(py, d, 6)?, 0xDEAD_BEEF_0000_0001, &mut sh1, &mut sh2) {
                            return Ok(None);
                        }
                    }
                    handled = true;
                }
            }
            if !handled {
                if !mix_opt_exact_attr(py, item, k_l, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_sx, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_sy, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_ex, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_ey, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_w, &mut sh1, &mut sh2)? { return Ok(None); }
                if !mix_opt_exact_attr(py, item, k_nid, &mut sh1, &mut sh2)? { return Ok(None); }
            }
            if i + 1 == seg_prefix_len {
                sp1 = sh1;
                sp2 = sh2;
                sp_set = true;
            }
        }
        if !sp_set {
            return Ok(None);
        }

        let mut vh1: u64 = 0x1337_C0DE_9876_5432;
        let mut vh2: u64 = 0x243F_6A88_85A3_08D3;
        let mut vp1: u64 = 0;
        let mut vp2: u64 = 0;
        let mut vp_set = false;
        let vlp = via_list.as_ptr();
        let nv = pyo3::ffi::PyList_Size(vlp) as usize;
        if via_prefix_len > nv {
            return Ok(None);
        }
        if via_prefix_len == 0 {
            vp1 = vh1;
            vp2 = vh2;
            vp_set = true;
        }
        let via_schema = if nv > 0 {
            let Some(first_ref) = OwnedPyRef::borrow_from_list(vlp, 0) else {
                return Err(PyErr::fetch(py));
            };
            VerifiedDictSchema::try_for_item(
                py, first_ref.as_ptr(),
                [k_x, k_y, k_sz, k_dr, k_nid, k_vt, k_ls],
            )?
        } else {
            None
        };
        for i in 0..nv {
            let Some(item_ref) = OwnedPyRef::borrow_from_list(vlp, i as pyo3::ffi::Py_ssize_t) else {
                return Err(PyErr::fetch(py));
            };
            let item = item_ref.as_ptr();
            mix128(&mut vh1, &mut vh2, item as usize as u64);
            let mut handled = false;
            if let Some(ref sc) = via_schema {
                if let Some(d_ref) = sc.get_instance_dict(py, item)? {
                    let d = d_ref.as_ptr();
                    if !mix_f64_borrowed(py, item, k_x, sc.lookup(py, d, 0)?, &mut vh1, &mut vh2)? { return Ok(None); }
                    if !mix_f64_borrowed(py, item, k_y, sc.lookup(py, d, 1)?, &mut vh1, &mut vh2)? { return Ok(None); }
                    if !mix_f64_borrowed(py, item, k_sz, sc.lookup(py, d, 2)?, &mut vh1, &mut vh2)? { return Ok(None); }
                    if !mix_f64_borrowed(py, item, k_dr, sc.lookup(py, d, 3)?, &mut vh1, &mut vh2)? { return Ok(None); }
                    if !mix_opt_borrowed(sc.lookup(py, d, 4)?, 0xDEAD_BEEF_0000_0001, &mut vh1, &mut vh2)
                        || !mix_opt_borrowed(sc.lookup(py, d, 5)?, 0xDEAD_BEEF_0000_0001, &mut vh1, &mut vh2)
                        || !mix_opt_borrowed(sc.lookup(py, d, 6)?, 0xDEAD_BEEF_0000_0001, &mut vh1, &mut vh2)
                    {
                        return Ok(None);
                    }
                    handled = true;
                }
            }
            if !handled {
                if !mix_f64_attr(py, item, k_x, &mut vh1, &mut vh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_y, &mut vh1, &mut vh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_sz, &mut vh1, &mut vh2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_dr, &mut vh1, &mut vh2)? { return Ok(None); }
                if !mix_opt_exact_attr(py, item, k_nid, &mut vh1, &mut vh2)?
                    || !mix_opt_exact_attr(py, item, k_vt, &mut vh1, &mut vh2)?
                    || !mix_opt_exact_attr(py, item, k_ls, &mut vh1, &mut vh2)?
                {
                    return Ok(None);
                }
            }
            if i + 1 == via_prefix_len {
                vp1 = vh1;
                vp2 = vh2;
                vp_set = true;
            }
        }
        if !vp_set {
            return Ok(None);
        }
        Ok(Some((sp1, sp2, sh1, sh2, vp1, vp2, vh1, vh2)))
    }
}

#[pyfunction]
#[pyo3(signature = (segs, vias, zone_net_id, zone_layer, bbox=None))]
fn fast_foreign_copper_digest(
    py: Python<'_>,
    segs: &Bound<'_, PyAny>,
    vias: &Bound<'_, PyAny>,
    zone_net_id: i64,
    zone_layer: &Bound<'_, pyo3::types::PyString>,
    bbox: Option<(f64, f64, f64, f64, f64)>,
) -> PyResult<Option<(u64, u64, usize, usize)>> {
    let bbox_ok = match bbox {
        Some((bx0, by0, bx1, by1, margin)) => {
            if !(bx0.is_finite() && by0.is_finite() && bx1.is_finite() && by1.is_finite()
                && margin.is_finite() && margin >= 0.0)
            {
                return Ok(None);
            }
            Some((bx0, by0, bx1, by1, margin))
        }
        None => None,
    };
    let zlayer_ptr = zone_layer.as_ptr();
    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_l = pyo3::intern!(py, "layer").as_ptr();
    let k_g = pyo3::intern!(py, "graphic").as_ptr();
    let k_gf = pyo3::intern!(py, "graphic_filled").as_ptr();
    let k_gr = pyo3::intern!(py, "graphic_ring").as_ptr();
    let k_gk = pyo3::intern!(py, "graphic_kind").as_ptr();
    let k_gc = pyo3::intern!(py, "graphic_circle").as_ptr();
    let k_or = pyo3::intern!(py, "owner_ref").as_ptr();
    let k_x = pyo3::intern!(py, "x").as_ptr();
    let k_y = pyo3::intern!(py, "y").as_ptr();
    let k_sz = pyo3::intern!(py, "size").as_ptr();
    let k_dr = pyo3::intern!(py, "drill").as_ptr();
    let k_ls = pyo3::intern!(py, "layers").as_ptr();
    let k_vt = pyo3::intern!(py, "via_type").as_ptr();

    let mut h1: u64 = 0x5B3F_71C2_4E9A_8021;
    let mut h2: u64 = 0xC194_20DE_6B77_53F9;
    if let Some((bx0, by0, bx1, by1, margin)) = bbox_ok {
        mix128(&mut h1, &mut h2, 0xB0B0_1234_5678_9ABC);
        for v in [bx0, by0, bx1, by1, margin] {
            mix128(&mut h1, &mut h2, if v == 0.0 { 0u64 } else { v.to_bits() });
        }
    }
    let mut n_segs: usize = 0;
    let mut n_vias: usize = 0;

    #[inline]
    unsafe fn extract_finite_f64_ptr(val: *mut pyo3::ffi::PyObject) -> Option<f64> {
        if val.is_null() {
            return None;
        }
        if pyo3::ffi::PyFloat_CheckExact(val) != 0 {
            let f = pyo3::ffi::PyFloat_AsDouble(val);
            return if f.is_finite() { Some(f) } else { None };
        }
        if pyo3::ffi::PyLong_CheckExact(val) != 0 {
            let f = pyo3::ffi::PyLong_AsDouble(val);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                return None;
            }
            return if f.is_finite() { Some(f) } else { None };
        }
        None
    }

    #[inline]
    unsafe fn is_none_or_false(obj: *mut pyo3::ffi::PyObject) -> bool {
        obj.is_null()
            || obj == pyo3::ffi::Py_None()
            || obj == pyo3::ffi::Py_False()
    }

    #[inline]
    fn mix_f64(f: f64, h1: &mut u64, h2: &mut u64) {
        let bits = if f == 0.0 { 0u64 } else { f.to_bits() };
        mix128(h1, h2, bits);
    }

    #[inline]
    unsafe fn py_str_eq(obj: *mut pyo3::ffi::PyObject, target_ptr: *mut pyo3::ffi::PyObject) -> Option<bool> {
        if obj.is_null() || pyo3::ffi::PyUnicode_CheckExact(obj) == 0 {
            return None;
        }
        if obj == target_ptr {
            return Some(true);
        }
        let cmp = pyo3::ffi::PyUnicode_Compare(obj, target_ptr);
        if cmp == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
            pyo3::ffi::PyErr_Clear();
            return None;
        }
        Some(cmp == 0)
    }

    #[inline]
    unsafe fn py_int_i64(obj: *mut pyo3::ffi::PyObject) -> Option<i64> {
        if obj.is_null() || pyo3::ffi::PyLong_CheckExact(obj) == 0 {
            return None;
        }
        let mut overflow: std::os::raw::c_int = 0;
        let v = pyo3::ffi::PyLong_AsLongLongAndOverflow(obj, &mut overflow);
        if overflow != 0 || (v == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
            pyo3::ffi::PyErr_Clear();
            return None;
        }
        Some(v)
    }

    #[inline]
    unsafe fn py_getattr_or_missing(
        py: Python<'_>,
        obj: *mut pyo3::ffi::PyObject,
        name: *mut pyo3::ffi::PyObject,
    ) -> PyResult<Option<OwnedPyRef>> {
        let raw = pyo3::ffi::PyObject_GetAttr(obj, name);
        if raw.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            return Err(PyErr::fetch(py));
        }
        Ok(Some(OwnedPyRef(raw)))
    }

    // C4: Require exact PyList (list subclasses with custom __iter__ fall back cleanly to Python).
    if unsafe { pyo3::ffi::PyList_CheckExact(segs.as_ptr()) } == 0 {
        return Ok(None);
    }
    if let Ok(seg_list) = segs.downcast::<PyList>() {
        let lp = seg_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            let seg_schema = if n > 0 {
                let Some(first_ref) = OwnedPyRef::borrow_from_list(lp, 0) else {
                    return Err(PyErr::fetch(py));
                };
                VerifiedDictSchema::try_for_item(
                    py, first_ref.as_ptr(),
                    [k_sx, k_sy, k_ex, k_ey, k_w, k_nid, k_l, k_g, k_gf, k_gr, k_gk, k_gc, k_or],
                )?
            } else {
                None
            };
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                if let Some(ref sc) = seg_schema {
                    if let Some(d_ref) = sc.get_instance_dict(py, item)? {
                        let d = d_ref.as_ptr();
                        // Fast filter: skip off-layer segments first (eliminates ~75% immediately)
                        let l_ptr = sc.lookup(py, d, 6)?;
                        let Some(on_layer) = py_str_eq(l_ptr, zlayer_ptr) else { return Ok(None); };
                        if !on_layer {
                            continue;
                        }
                        let nid_ptr = sc.lookup(py, d, 5)?;
                        let Some(nid_v) = py_int_i64(nid_ptr) else { return Ok(None); };
                        if zone_net_id != 0 && nid_v == zone_net_id {
                            continue;
                        }
                        let Some(sx) = extract_finite_f64_ptr(sc.lookup(py, d, 0)?) else { return Ok(None); };
                        let Some(sy) = extract_finite_f64_ptr(sc.lookup(py, d, 1)?) else { return Ok(None); };
                        let Some(ex) = extract_finite_f64_ptr(sc.lookup(py, d, 2)?) else { return Ok(None); };
                        let Some(ey) = extract_finite_f64_ptr(sc.lookup(py, d, 3)?) else { return Ok(None); };
                        let Some(w) = extract_finite_f64_ptr(sc.lookup(py, d, 4)?) else { return Ok(None); };
                        let g_ptr = sc.lookup(py, d, 7)?;
                        let gf_ptr = sc.lookup(py, d, 8)?;
                        let gr_ptr = sc.lookup(py, d, 9)?;
                        let gc_ptr = sc.lookup(py, d, 11)?;
                        if let Some((bx0, by0, bx1, by1, margin)) = bbox_ok {
                            if is_none_or_false(g_ptr)
                                && is_none_or_false(gf_ptr)
                                && is_none_or_false(gr_ptr)
                                && is_none_or_false(gc_ptr)
                            {
                                let sr = (w * 0.5).max(0.0) + margin + 1e-6;
                                let (sx0, sx1) = if sx <= ex { (sx, ex) } else { (ex, sx) };
                                let (sy0, sy1) = if sy <= ey { (sy, ey) } else { (ey, sy) };
                                if sx1 + sr < bx0 || sx0 - sr > bx1 || sy1 + sr < by0 || sy0 - sr > by1 {
                                    continue;
                                }
                            }
                        }
                        n_segs += 1;
                        mix_f64(sx, &mut h1, &mut h2);
                        mix_f64(sy, &mut h1, &mut h2);
                        mix_f64(ex, &mut h1, &mut h2);
                        mix_f64(ey, &mut h1, &mut h2);
                        mix_f64(w, &mut h1, &mut h2);
                        mix128(&mut h1, &mut h2, nid_v as u64);
                        if !mix_opt_borrowed(g_ptr, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(gf_ptr, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(gr_ptr, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 10)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(gc_ptr, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 12)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                        {
                            return Ok(None);
                        }
                        continue;
                    }
                }
                // Generic fallback path for non-schema objects
                let Some(l_ref) = py_getattr_or_missing(py, item, k_l)? else { return Ok(None); };
                let Some(on_layer) = py_str_eq(l_ref.as_ptr(), zlayer_ptr) else { return Ok(None); };
                if !on_layer {
                    continue;
                }
                let Some(nid_ref) = py_getattr_or_missing(py, item, k_nid)? else { return Ok(None); };
                let Some(nid_v) = py_int_i64(nid_ref.as_ptr()) else { return Ok(None); };
                if zone_net_id != 0 && nid_v == zone_net_id {
                    continue;
                }
                let Some(sx_r) = py_getattr_or_missing(py, item, k_sx)? else { return Ok(None); };
                let Some(sy_r) = py_getattr_or_missing(py, item, k_sy)? else { return Ok(None); };
                let Some(ex_r) = py_getattr_or_missing(py, item, k_ex)? else { return Ok(None); };
                let Some(ey_r) = py_getattr_or_missing(py, item, k_ey)? else { return Ok(None); };
                let Some(w_r) = py_getattr_or_missing(py, item, k_w)? else { return Ok(None); };
                let Some(sx) = extract_finite_f64_ptr(sx_r.as_ptr()) else { return Ok(None); };
                let Some(sy) = extract_finite_f64_ptr(sy_r.as_ptr()) else { return Ok(None); };
                let Some(ex) = extract_finite_f64_ptr(ex_r.as_ptr()) else { return Ok(None); };
                let Some(ey) = extract_finite_f64_ptr(ey_r.as_ptr()) else { return Ok(None); };
                let Some(w) = extract_finite_f64_ptr(w_r.as_ptr()) else { return Ok(None); };
                let g_r = py_getattr_or_missing(py, item, k_g)?;
                let gf_r = py_getattr_or_missing(py, item, k_gf)?;
                let gr_r = py_getattr_or_missing(py, item, k_gr)?;
                let gc_r = py_getattr_or_missing(py, item, k_gc)?;
                let g_ptr = g_r.as_ref().map_or(std::ptr::null_mut(), |r| r.as_ptr());
                let gf_ptr = gf_r.as_ref().map_or(std::ptr::null_mut(), |r| r.as_ptr());
                let gr_ptr = gr_r.as_ref().map_or(std::ptr::null_mut(), |r| r.as_ptr());
                let gc_ptr = gc_r.as_ref().map_or(std::ptr::null_mut(), |r| r.as_ptr());
                if let Some((bx0, by0, bx1, by1, margin)) = bbox_ok {
                    if is_none_or_false(g_ptr)
                        && is_none_or_false(gf_ptr)
                        && is_none_or_false(gr_ptr)
                        && is_none_or_false(gc_ptr)
                    {
                        let sr = (w * 0.5).max(0.0) + margin + 1e-6;
                        let (sx0, sx1) = if sx <= ex { (sx, ex) } else { (ex, sx) };
                        let (sy0, sy1) = if sy <= ey { (sy, ey) } else { (ey, sy) };
                        if sx1 + sr < bx0 || sx0 - sr > bx1 || sy1 + sr < by0 || sy0 - sr > by1 {
                            continue;
                        }
                    }
                }
                n_segs += 1;
                mix_f64(sx, &mut h1, &mut h2);
                mix_f64(sy, &mut h1, &mut h2);
                mix_f64(ex, &mut h1, &mut h2);
                mix_f64(ey, &mut h1, &mut h2);
                mix_f64(w, &mut h1, &mut h2);
                mix128(&mut h1, &mut h2, nid_v as u64);
                if !mix_opt_borrowed(g_ptr, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                    || !mix_opt_borrowed(gf_ptr, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                    || !mix_opt_borrowed(gr_ptr, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                    || !mix_opt_exact_attr(py, item, k_gk, &mut h1, &mut h2)?
                    || !mix_opt_borrowed(gc_ptr, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                    || !mix_opt_exact_attr(py, item, k_or, &mut h1, &mut h2)?
                {
                    return Ok(None);
                }
            }
        }
    } else {
        return Ok(None);
    }

    mix128(&mut h1, &mut h2, n_segs as u64);
    mix128(&mut h1, &mut h2, 0x2468_ACE0_1357_9BDF);

    if unsafe { pyo3::ffi::PyList_CheckExact(vias.as_ptr()) } == 0 {
        return Ok(None);
    }
    if let Ok(via_list) = vias.downcast::<PyList>() {
        let lp = via_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            let via_schema = if n > 0 {
                let Some(first_ref) = OwnedPyRef::borrow_from_list(lp, 0) else {
                    return Err(PyErr::fetch(py));
                };
                VerifiedDictSchema::try_for_item(
                    py, first_ref.as_ptr(),
                    [k_x, k_y, k_sz, k_dr, k_nid, k_vt, k_ls],
                )?
            } else {
                None
            };
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                if let Some(ref sc) = via_schema {
                    if let Some(d_ref) = sc.get_instance_dict(py, item)? {
                        let d = d_ref.as_ptr();
                        let nid_ptr = sc.lookup(py, d, 4)?;
                        let Some(nid_v) = py_int_i64(nid_ptr) else { return Ok(None); };
                        if zone_net_id != 0 && nid_v == zone_net_id {
                            continue;
                        }
                        let Some(vx) = extract_finite_f64_ptr(sc.lookup(py, d, 0)?) else { return Ok(None); };
                        let Some(vy) = extract_finite_f64_ptr(sc.lookup(py, d, 1)?) else { return Ok(None); };
                        let Some(vsz) = extract_finite_f64_ptr(sc.lookup(py, d, 2)?) else { return Ok(None); };
                        let dr_ptr = sc.lookup(py, d, 3)?;
                        let Some(vdr) = extract_finite_f64_ptr(dr_ptr) else { return Ok(None); };
                        if let Some((bx0, by0, bx1, by1, margin)) = bbox_ok {
                            let vr = vsz.max(vdr).max(0.0) * 0.5 + margin + 1e-6;
                            if vx + vr < bx0 || vx - vr > bx1 || vy + vr < by0 || vy - vr > by1 {
                                continue;
                            }
                        }
                        n_vias += 1;
                        mix_f64(vx, &mut h1, &mut h2);
                        mix_f64(vy, &mut h1, &mut h2);
                        mix_f64(vsz, &mut h1, &mut h2);
                        mix_f64(vdr, &mut h1, &mut h2);
                        mix128(&mut h1, &mut h2, nid_v as u64);
                        if !mix_opt_borrowed(sc.lookup(py, d, 5)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2)
                            || !mix_opt_borrowed(sc.lookup(py, d, 6)?, 0x7400_0001, &mut h1, &mut h2)
                        {
                            return Ok(None);
                        }
                        continue;
                    }
                }
                let Some(nid_ref) = py_getattr_or_missing(py, item, k_nid)? else { return Ok(None); };
                let Some(nid_v) = py_int_i64(nid_ref.as_ptr()) else { return Ok(None); };
                if zone_net_id != 0 && nid_v == zone_net_id {
                    continue;
                }
                let Some(vx_r) = py_getattr_or_missing(py, item, k_x)? else { return Ok(None); };
                let Some(vy_r) = py_getattr_or_missing(py, item, k_y)? else { return Ok(None); };
                let Some(vsz_r) = py_getattr_or_missing(py, item, k_sz)? else { return Ok(None); };
                let Some(vdr_r) = py_getattr_or_missing(py, item, k_dr)? else { return Ok(None); };
                let Some(vx) = extract_finite_f64_ptr(vx_r.as_ptr()) else { return Ok(None); };
                let Some(vy) = extract_finite_f64_ptr(vy_r.as_ptr()) else { return Ok(None); };
                let Some(vsz) = extract_finite_f64_ptr(vsz_r.as_ptr()) else { return Ok(None); };
                let Some(vdr) = extract_finite_f64_ptr(vdr_r.as_ptr()) else { return Ok(None); };
                if let Some((bx0, by0, bx1, by1, margin)) = bbox_ok {
                    let vr = vsz.max(vdr).max(0.0) * 0.5 + margin + 1e-6;
                    if vx + vr < bx0 || vx - vr > bx1 || vy + vr < by0 || vy - vr > by1 {
                        continue;
                    }
                }
                n_vias += 1;
                mix_f64(vx, &mut h1, &mut h2);
                mix_f64(vy, &mut h1, &mut h2);
                mix_f64(vsz, &mut h1, &mut h2);
                mix_f64(vdr, &mut h1, &mut h2);
                mix128(&mut h1, &mut h2, nid_v as u64);
                if !mix_opt_exact_attr(py, item, k_vt, &mut h1, &mut h2)?
                    || !mix_via_layers_attr_exact(py, item, k_ls, &mut h1, &mut h2)?
                {
                    return Ok(None);
                }
            }
        }
    } else {
        return Ok(None);
    }

    mix128(&mut h1, &mut h2, n_vias as u64);
    Ok(Some((h1, h2, n_segs, n_vias)))
}

/// Fast 128-bit domain-filtered copper digest: reads ONLY `net_id` on every
/// segment/via and skips non-matching items in ~2ns, hashing geometry fields
/// (`start_x, start_y, end_x, end_y, width, layer, net_id` / `x, y, size, net_id`)
/// only for items whose `net_id` is in `net_ids`.
/// Immune to unrelated-net mutations AND catches every in-place mutation of `net_ids`.
#[pyfunction]
fn fast_domain_copper_digest(
    py: Python<'_>,
    segs: &Bound<'_, PyAny>,
    vias: &Bound<'_, PyAny>,
    net_ids: &Bound<'_, PyAny>,
) -> PyResult<Option<(u64, u64, usize, usize)>> {
    let mut bitset = [0u64; 64];
    let mut overflow_nset: Option<rustc_hash::FxHashSet<i64>> = None;
    for nid_res in net_ids.try_iter()? {
        let nid_obj = nid_res?;
        let nid: i64 = match nid_obj.extract::<i64>() {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        if (0..4096).contains(&nid) {
            let u = nid as usize;
            bitset[u >> 6] |= 1u64 << (u & 63);
        } else {
            overflow_nset
                .get_or_insert_with(rustc_hash::FxHashSet::default)
                .insert(nid);
        }
    }

    #[inline]
    fn contains_nid(
        bitset: &[u64; 64],
        overflow_nset: &Option<rustc_hash::FxHashSet<i64>>,
        nid: i64,
    ) -> bool {
        if (0..4096).contains(&nid) {
            let u = nid as usize;
            return ((bitset[u >> 6] >> (u & 63)) & 1) != 0;
        }
        match overflow_nset {
            Some(s) => s.contains(&nid),
            None => false,
        }
    }

    #[inline]
    unsafe fn extract_exact_i64_borrowed(v: *mut pyo3::ffi::PyObject) -> Option<i64> {
        if v.is_null() || pyo3::ffi::PyLong_CheckExact(v) == 0 {
            return None;
        }
        let mut overflow: std::os::raw::c_int = 0;
        let val = pyo3::ffi::PyLong_AsLongLongAndOverflow(v, &mut overflow);
        if overflow != 0 || (val == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
            pyo3::ffi::PyErr_Clear();
            None
        } else {
            Some(val as i64)
        }
    }

    #[inline]
    unsafe fn get_exact_i64_attr(
        py: Python<'_>,
        obj: *mut pyo3::ffi::PyObject,
        attr: *mut pyo3::ffi::PyObject,
    ) -> PyResult<Option<i64>> {
        let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
        if v.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            return Err(PyErr::fetch(py));
        }
        let out = extract_exact_i64_borrowed(v);
        pyo3::ffi::Py_DECREF(v);
        Ok(out)
    }

    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_l = pyo3::intern!(py, "layer").as_ptr();
    let k_x = pyo3::intern!(py, "x").as_ptr();
    let k_y = pyo3::intern!(py, "y").as_ptr();
    let k_sz = pyo3::intern!(py, "size").as_ptr();

    let mut h1: u64 = 0x517C_C1B7_2722_0A95;
    let mut h2: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut n_segs: usize = 0;
    let mut n_vias: usize = 0;

    if let Ok(seg_list) = segs.downcast::<PyList>() {
        let lp = seg_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            let seg_schema = if n > 0 {
                let Some(first_ref) = OwnedPyRef::borrow_from_list(lp, 0) else {
                    return Err(PyErr::fetch(py));
                };
                VerifiedDictSchema::try_for_item(
                    py, first_ref.as_ptr(), [k_nid, k_sx, k_sy, k_ex, k_ey, k_w, k_l],
                )?
            } else {
                None
            };
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                if let Some(ref sc) = seg_schema {
                    if let Some(d_ref) = sc.get_instance_dict(py, item)? {
                        let d = d_ref.as_ptr();
                        let Some(nid) = extract_exact_i64_borrowed(sc.lookup(py, d, 0)?) else {
                            return Ok(None);
                        };
                        if !contains_nid(&bitset, &overflow_nset, nid) {
                            continue;
                        }
                        n_segs += 1;
                        mix128(&mut h1, &mut h2, nid as u64);
                        if !mix_f64_borrowed(py, item, k_sx, sc.lookup(py, d, 1)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_sy, sc.lookup(py, d, 2)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_ex, sc.lookup(py, d, 3)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_ey, sc.lookup(py, d, 4)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_w, sc.lookup(py, d, 5)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_opt_borrowed(sc.lookup(py, d, 6)?, 0xDEAD_BEEF_0000_0001, &mut h1, &mut h2) { return Ok(None); }
                        continue;
                    }
                }
                let Some(nid) = get_exact_i64_attr(py, item, k_nid)? else {
                    return Ok(None);
                };
                if !contains_nid(&bitset, &overflow_nset, nid) {
                    continue;
                }
                n_segs += 1;
                mix128(&mut h1, &mut h2, nid as u64);
                if !mix_f64_attr(py, item, k_sx, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_sy, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_ex, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_ey, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_w, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_opt_exact_attr(py, item, k_l, &mut h1, &mut h2)? { return Ok(None); }
            }
        }
    } else if let Ok(seg_tup) = segs.downcast::<pyo3::types::PyTuple>() {
        for item in seg_tup.iter() {
            let p = item.as_ptr();
            unsafe {
                let Some(nid) = get_exact_i64_attr(py, p, k_nid)? else {
                    return Ok(None);
                };
                if !contains_nid(&bitset, &overflow_nset, nid) {
                    continue;
                }
                n_segs += 1;
                mix128(&mut h1, &mut h2, nid as u64);
                if !mix_f64_attr(py, p, k_sx, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_sy, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_ex, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_ey, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_w, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_opt_exact_attr(py, p, k_l, &mut h1, &mut h2)? { return Ok(None); }
            }
        }
    } else {
        return Ok(None);
    }

    mix128(&mut h1, &mut h2, 0xD1B5_4A32_D192_ED03 ^ (n_segs as u64));

    if let Ok(via_list) = vias.downcast::<PyList>() {
        let lp = via_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            let via_schema = if n > 0 {
                let Some(first_ref) = OwnedPyRef::borrow_from_list(lp, 0) else {
                    return Err(PyErr::fetch(py));
                };
                VerifiedDictSchema::try_for_item(
                    py, first_ref.as_ptr(), [k_nid, k_x, k_y, k_sz],
                )?
            } else {
                None
            };
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                if let Some(ref sc) = via_schema {
                    if let Some(d_ref) = sc.get_instance_dict(py, item)? {
                        let d = d_ref.as_ptr();
                        let Some(nid) = extract_exact_i64_borrowed(sc.lookup(py, d, 0)?) else {
                            return Ok(None);
                        };
                        if !contains_nid(&bitset, &overflow_nset, nid) {
                            continue;
                        }
                        n_vias += 1;
                        mix128(&mut h1, &mut h2, nid as u64);
                        if !mix_f64_borrowed(py, item, k_x, sc.lookup(py, d, 1)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_y, sc.lookup(py, d, 2)?, &mut h1, &mut h2)? { return Ok(None); }
                        if !mix_f64_borrowed(py, item, k_sz, sc.lookup(py, d, 3)?, &mut h1, &mut h2)? { return Ok(None); }
                        continue;
                    }
                }
                let Some(nid) = get_exact_i64_attr(py, item, k_nid)? else {
                    return Ok(None);
                };
                if !contains_nid(&bitset, &overflow_nset, nid) {
                    continue;
                }
                n_vias += 1;
                mix128(&mut h1, &mut h2, nid as u64);
                if !mix_f64_attr(py, item, k_x, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_y, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, item, k_sz, &mut h1, &mut h2)? { return Ok(None); }
            }
        }
    } else if let Ok(via_tup) = vias.downcast::<pyo3::types::PyTuple>() {
        for item in via_tup.iter() {
            let p = item.as_ptr();
            unsafe {
                let Some(nid) = get_exact_i64_attr(py, p, k_nid)? else {
                    return Ok(None);
                };
                if !contains_nid(&bitset, &overflow_nset, nid) {
                    continue;
                }
                n_vias += 1;
                mix128(&mut h1, &mut h2, nid as u64);
                if !mix_f64_attr(py, p, k_x, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_y, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_sz, &mut h1, &mut h2)? { return Ok(None); }
            }
        }
    } else {
        return Ok(None);
    }

    Ok(Some((h1, h2, n_segs, n_vias)))
}

#[inline]
unsafe fn mix_exact_attr_hash(
    obj: *mut pyo3::ffi::PyObject,
    attr: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
) -> bool {
    let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
    if v.is_null() {
        pyo3::ffi::PyErr_Clear();
        return false;
    }
    let ok = mix_pyobj_exact(v, h1, h2, 0);
    pyo3::ffi::Py_DECREF(v);
    ok
}

#[inline]
unsafe fn mix_none_or_empty_attr(
    py: Python<'_>,
    obj: *mut pyo3::ffi::PyObject,
    attr: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
    allow_nested: bool,
) -> PyResult<bool> {
    let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
    if v.is_null() {
        return Err(PyErr::fetch(py));
    }
    let tag: u64 = if v == pyo3::ffi::Py_None() {
        0x7100_0001
    } else if pyo3::ffi::PyDict_Check(v) != 0 && pyo3::ffi::PyDict_Size(v) == 0 {
        0x7100_0002
    } else if pyo3::ffi::PyTuple_Check(v) != 0 && pyo3::ffi::PyTuple_Size(v) == 0 {
        0x7100_0003
    } else if pyo3::ffi::PyList_Check(v) != 0 && pyo3::ffi::PyList_Size(v) == 0 {
        0x7100_0004
    } else {
        0
    };
    if tag != 0 {
        pyo3::ffi::Py_DECREF(v);
        mix128(h1, h2, tag);
        return Ok(true);
    }
    if !allow_nested {
        pyo3::ffi::Py_DECREF(v);
        return Ok(false);
    }
    mix128(h1, h2, 0x7100_0009);
    let ok = mix_pyobj_exact(v, h1, h2, 0);
    pyo3::ffi::Py_DECREF(v);
    Ok(ok)
}

#[inline]
unsafe fn mix_opt_f64_pair_attr(
    py: Python<'_>,
    obj: *mut pyo3::ffi::PyObject,
    attr: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
) -> PyResult<bool> {
    let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
    if v.is_null() {
        return Err(PyErr::fetch(py));
    }
    if v == pyo3::ffi::Py_None() {
        pyo3::ffi::Py_DECREF(v);
        mix128(h1, h2, 0x7200_0001);
        return Ok(true);
    }
    if pyo3::ffi::PyTuple_Check(v) != 0 && pyo3::ffi::PyTuple_Size(v) == 2 {
        let a = pyo3::ffi::PyFloat_AsDouble(pyo3::ffi::PyTuple_GetItem(v, 0));
        if a == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
            pyo3::ffi::PyErr_Clear();
            pyo3::ffi::Py_DECREF(v);
            return Ok(false);
        }
        let b = pyo3::ffi::PyFloat_AsDouble(pyo3::ffi::PyTuple_GetItem(v, 1));
        if b == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
            pyo3::ffi::PyErr_Clear();
            pyo3::ffi::Py_DECREF(v);
            return Ok(false);
        }
        pyo3::ffi::Py_DECREF(v);
        mix128(h1, h2, 0x7200_0002);
        mix128(h1, h2, canon_f64_bits(a));
        mix128(h1, h2, canon_f64_bits(b));
        return Ok(true);
    }
    pyo3::ffi::Py_DECREF(v);
    Ok(false)
}

#[inline]
unsafe fn mix_layers_seq(
    py: Python<'_>,
    obj: *mut pyo3::ffi::PyObject,
    attr: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
) -> PyResult<bool> {
    let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
    if v.is_null() {
        return Err(PyErr::fetch(py));
    }
    if v == pyo3::ffi::Py_None() {
        pyo3::ffi::Py_DECREF(v);
        mix128(h1, h2, 0x1111_0000_0000_0001);
        return Ok(true);
    }
    if pyo3::ffi::PyList_Check(v) != 0 {
        let n = pyo3::ffi::PyList_Size(v);
        mix128(h1, h2, 0x1111_0000_0000_0002);
        mix128(h1, h2, n as u64);
        for i in 0..n {
            let Some(el) = OwnedPyRef::borrow_from_list(v, i) else {
                pyo3::ffi::PyErr_Clear();
                pyo3::ffi::Py_DECREF(v);
                return Ok(false);
            };
            if !mix_pyobj_exact(el.as_ptr(), h1, h2, 0) {
                pyo3::ffi::Py_DECREF(v);
                return Ok(false);
            }
        }
        pyo3::ffi::Py_DECREF(v);
        return Ok(true);
    }
    if pyo3::ffi::PyTuple_Check(v) != 0 {
        mix128(h1, h2, 0x1111_0000_0000_0003);
        let ok = mix_pyobj_exact(v, h1, h2, 0);
        pyo3::ffi::Py_DECREF(v);
        return Ok(ok);
    }
    pyo3::ffi::Py_DECREF(v);
    Ok(false)
}

/// Fast 128-bit single-pass digest of a list of `Segment` (kind=0), `Via` (kind=1),
/// or `Pad` (kind=2) objects for `plane_pad_tap._tap_window_key`.
///
/// Captures `id(item)` + EVERY public field matched by `_window_value` (22 for Segment,
/// 13 for Via, 37 public for Pad). Returns `None` if any item has a non-standard type,
/// unexpected `__dict__` size, or a non-None complex sub-object so Python seamlessly
/// falls back to exact `_window_value`.
#[pyfunction]
#[pyo3(signature = (items, expected_type, kind, allow_nested=false))]
fn fast_tap_window_items_digest(
    py: Python<'_>,
    items: &Bound<'_, PyAny>,
    expected_type: &Bound<'_, PyAny>,
    kind: u8,
    allow_nested: bool,
) -> PyResult<Option<(u64, u64, usize)>> {
    let lst = match items.downcast::<PyList>() {
        Ok(l) => l,
        Err(_) => return Ok(None),
    };
    let lp = lst.as_ptr();
    let exp_tp = expected_type.as_ptr();
    let k_dict = pyo3::intern!(py, "__dict__").as_ptr();

    let mut h1: u64 = 0x3C6E_F372_FE94_F82B ^ (kind as u64);
    let mut h2: u64 = 0xA54F_F53A_5F1D_36F1 ^ ((kind as u64) << 32);

    unsafe {
        let n = pyo3::ffi::PyList_Size(lp);
        mix128(&mut h1, &mut h2, n as u64);

        if kind == 0 {
            // Segment (22 fields)
            let k_sx = pyo3::intern!(py, "start_x").as_ptr();
            let k_sy = pyo3::intern!(py, "start_y").as_ptr();
            let k_ex = pyo3::intern!(py, "end_x").as_ptr();
            let k_ey = pyo3::intern!(py, "end_y").as_ptr();
            let k_w = pyo3::intern!(py, "width").as_ptr();
            let k_l = pyo3::intern!(py, "layer").as_ptr();
            let k_nid = pyo3::intern!(py, "net_id").as_ptr();
            let k_uuid = pyo3::intern!(py, "uuid").as_ptr();
            let k_sxs = pyo3::intern!(py, "start_x_str").as_ptr();
            let k_sys = pyo3::intern!(py, "start_y_str").as_ptr();
            let k_exs = pyo3::intern!(py, "end_x_str").as_ptr();
            let k_eys = pyo3::intern!(py, "end_y_str").as_ptr();
            let k_g = pyo3::intern!(py, "graphic").as_ptr();
            let k_or = pyo3::intern!(py, "owner_ref").as_ptr();
            let k_lk = pyo3::intern!(py, "locked").as_ptr();
            let k_dw = pyo3::intern!(py, "drawn_width").as_ptr();
            let k_gk = pyo3::intern!(py, "graphic_kind").as_ptr();
            let k_gc = pyo3::intern!(py, "graphic_circle").as_ptr();
            let k_gf = pyo3::intern!(py, "graphic_filled").as_ptr();
            let k_gr = pyo3::intern!(py, "graphic_ring").as_ptr();
            let k_se = pyo3::intern!(py, "sense").as_ptr();
            let k_hb = pyo3::intern!(py, "held_by").as_ptr();

            for i in 0..n {
                let Some(obj_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let obj = obj_ref.as_ptr();
                if pyo3::ffi::Py_TYPE(obj) as *mut pyo3::ffi::PyObject != exp_tp {
                    return Ok(None);
                }
                let d = pyo3::ffi::PyObject_GetAttr(obj, k_dict);
                if d.is_null() {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                let dlen = pyo3::ffi::PyDict_Size(d);
                pyo3::ffi::Py_DECREF(d);
                if dlen != 22 || !mix_none_or_empty_attr(py, obj, k_gc, &mut h1, &mut h2, allow_nested)? {
                    return Ok(None);
                }
                mix128(&mut h1, &mut h2, obj as usize as u64);
                if !mix_f64_attr(py, obj, k_sx, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_sy, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_ex, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_ey, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_w, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_exact_attr_hash(obj, k_l, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_nid, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_uuid, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_sxs, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_sys, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_exs, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_eys, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_g, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_or, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_lk, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_dw, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_gk, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_gf, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_gr, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_se, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_hb, &mut h1, &mut h2)
                {
                    return Ok(None);
                }
            }
            return Ok(Some((h1, h2, n as usize)));
        } else if kind == 1 {
            // Via (13 fields)
            let k_x = pyo3::intern!(py, "x").as_ptr();
            let k_y = pyo3::intern!(py, "y").as_ptr();
            let k_sz = pyo3::intern!(py, "size").as_ptr();
            let k_dr = pyo3::intern!(py, "drill").as_ptr();
            let k_ls = pyo3::intern!(py, "layers").as_ptr();
            let k_nid = pyo3::intern!(py, "net_id").as_ptr();
            let k_uuid = pyo3::intern!(py, "uuid").as_ptr();
            let k_fr = pyo3::intern!(py, "free").as_ptr();
            let k_lk = pyo3::intern!(py, "locked").as_ptr();
            let k_ta = pyo3::intern!(py, "tenting_attrs").as_ptr();
            let k_se = pyo3::intern!(py, "sense").as_ptr();
            let k_hb = pyo3::intern!(py, "held_by").as_ptr();
            let k_vt = pyo3::intern!(py, "via_type").as_ptr();

            for i in 0..n {
                let Some(obj_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let obj = obj_ref.as_ptr();
                if pyo3::ffi::Py_TYPE(obj) as *mut pyo3::ffi::PyObject != exp_tp {
                    return Ok(None);
                }
                let d = pyo3::ffi::PyObject_GetAttr(obj, k_dict);
                if d.is_null() {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                let dlen = pyo3::ffi::PyDict_Size(d);
                pyo3::ffi::Py_DECREF(d);
                if dlen != 13 || !mix_none_or_empty_attr(py, obj, k_ta, &mut h1, &mut h2, allow_nested)? {
                    return Ok(None);
                }
                mix128(&mut h1, &mut h2, obj as usize as u64);
                if !mix_f64_attr(py, obj, k_x, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_y, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_sz, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_dr, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_layers_seq(py, obj, k_ls, &mut h1, &mut h2)? {
                    return Ok(None);
                }
                if !mix_exact_attr_hash(obj, k_nid, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_uuid, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_fr, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_lk, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_se, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_hb, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_vt, &mut h1, &mut h2)
                {
                    return Ok(None);
                }
            }
            return Ok(Some((h1, h2, n as usize)));
        } else if kind == 2 {
            // Pad (37 public fields, optionally + `_trapezoid_unrot_bbox` = 38)
            let k_priv = pyo3::intern!(py, "_trapezoid_unrot_bbox").as_ptr();
            let k_polys = pyo3::intern!(py, "polygons").as_ptr();
            let k_ga = pyo3::intern!(py, "geometry_approximations").as_ptr();
            let k_as = pyo3::intern!(py, "anchor_size").as_ptr();
            let k_rd = pyo3::intern!(py, "rect_delta").as_ptr();
            let k_tls = pyo3::intern!(py, "trapezoid_layer_specs").as_ptr();
            let k_tp = pyo3::intern!(py, "trapezoid_polygons").as_ptr();

            let k_cref = pyo3::intern!(py, "component_ref").as_ptr();
            let k_pnum = pyo3::intern!(py, "pad_number").as_ptr();
            let k_gx = pyo3::intern!(py, "global_x").as_ptr();
            let k_gy = pyo3::intern!(py, "global_y").as_ptr();
            let k_lx = pyo3::intern!(py, "local_x").as_ptr();
            let k_ly = pyo3::intern!(py, "local_y").as_ptr();
            let k_sx = pyo3::intern!(py, "size_x").as_ptr();
            let k_sy = pyo3::intern!(py, "size_y").as_ptr();
            let k_sh = pyo3::intern!(py, "shape").as_ptr();
            let k_ls = pyo3::intern!(py, "layers").as_ptr();
            let k_nid = pyo3::intern!(py, "net_id").as_ptr();
            let k_nn = pyo3::intern!(py, "net_name").as_ptr();
            let k_rot = pyo3::intern!(py, "rotation").as_ptr();
            let k_pf = pyo3::intern!(py, "pinfunction").as_ptr();
            let k_dr = pyo3::intern!(py, "drill").as_ptr();
            let k_dw = pyo3::intern!(py, "drill_w").as_ptr();
            let k_hx = pyo3::intern!(py, "hole_x").as_ptr();
            let k_hy = pyo3::intern!(py, "hole_y").as_ptr();
            let k_dh = pyo3::intern!(py, "drill_h").as_ptr();
            let k_pt = pyo3::intern!(py, "pintype").as_ptr();
            let k_pdt = pyo3::intern!(py, "pad_type").as_ptr();
            let k_rrr = pyo3::intern!(py, "roundrect_rratio").as_ptr();
            let k_rrot = pyo3::intern!(py, "rect_rotation").as_ptr();
            let k_lc = pyo3::intern!(py, "local_clearance").as_ptr();
            let k_cast = pyo3::intern!(py, "castellated").as_ptr();
            let k_pm = pyo3::intern!(py, "paste_margin").as_ptr();
            let k_pmr = pyo3::intern!(py, "paste_margin_ratio").as_ptr();
            let k_ulm = pyo3::intern!(py, "unconnected_layer_mode").as_ptr();
            let k_dl = pyo3::intern!(py, "die_length").as_ptr();
            let k_dd = pyo3::intern!(py, "die_delay").as_ptr();
            let k_se = pyo3::intern!(py, "sense").as_ptr();
            let k_tg = pyo3::intern!(py, "thermal_gap").as_ptr();
            let k_tbw = pyo3::intern!(py, "thermal_bridge_width").as_ptr();
            let k_tba = pyo3::intern!(py, "thermal_bridge_angle").as_ptr();

            for i in 0..n {
                let Some(obj_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let obj = obj_ref.as_ptr();
                if pyo3::ffi::Py_TYPE(obj) as *mut pyo3::ffi::PyObject != exp_tp {
                    return Ok(None);
                }
                let d = pyo3::ffi::PyObject_GetAttr(obj, k_dict);
                if d.is_null() {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                let dlen = pyo3::ffi::PyDict_Size(d);
                let has_priv = !pyo3::ffi::PyDict_GetItem(d, k_priv).is_null();
                pyo3::ffi::Py_DECREF(d);
                if !((dlen == 41 && has_priv) || (dlen == 40 && !has_priv)) {
                    return Ok(None);
                }
                if has_priv {
                    mix128(&mut h1, &mut h2, 0x7300_0002);
                    if !mix_none_or_empty_attr(py, obj, k_priv, &mut h1, &mut h2, allow_nested)? {
                        return Ok(None);
                    }
                } else {
                    mix128(&mut h1, &mut h2, 0x7300_0001);
                }
                if !mix_none_or_empty_attr(py, obj, k_polys, &mut h1, &mut h2, allow_nested)?
                    || !mix_none_or_empty_attr(py, obj, k_ga, &mut h1, &mut h2, allow_nested)?
                    || !mix_opt_f64_pair_attr(py, obj, k_as, &mut h1, &mut h2)?
                    || !mix_opt_f64_pair_attr(py, obj, k_rd, &mut h1, &mut h2)?
                    || !mix_none_or_empty_attr(py, obj, k_tls, &mut h1, &mut h2, allow_nested)?
                    || !mix_none_or_empty_attr(py, obj, k_tp, &mut h1, &mut h2, allow_nested)?
                {
                    return Ok(None);
                }
                mix128(&mut h1, &mut h2, obj as usize as u64);
                if !mix_exact_attr_hash(obj, k_cref, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_pnum, &mut h1, &mut h2)
                {
                    return Ok(None);
                }
                if !mix_f64_attr(py, obj, k_gx, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_gy, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_lx, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_ly, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_sx, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_sy, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_exact_attr_hash(obj, k_sh, &mut h1, &mut h2)
                    || !mix_layers_seq(py, obj, k_ls, &mut h1, &mut h2)?
                    || !mix_exact_attr_hash(obj, k_nid, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_nn, &mut h1, &mut h2)
                {
                    return Ok(None);
                }
                if !mix_f64_attr(py, obj, k_rot, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_exact_attr_hash(obj, k_pf, &mut h1, &mut h2) {
                    return Ok(None);
                }
                if !mix_f64_attr(py, obj, k_dr, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_exact_attr_hash(obj, k_dw, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_hx, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_hy, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_dh, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_pt, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_pdt, &mut h1, &mut h2)
                {
                    return Ok(None);
                }
                if !mix_f64_attr(py, obj, k_rrr, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, obj, k_rrot, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_exact_attr_hash(obj, k_lc, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_cast, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_pm, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_pmr, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_ulm, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_dl, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_dd, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_se, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_tg, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_tbw, &mut h1, &mut h2)
                    || !mix_exact_attr_hash(obj, k_tba, &mut h1, &mut h2)
                {
                    return Ok(None);
                }
            }
            return Ok(Some((h1, h2, n as usize)));
        }
    }
    Ok(None)
}

#[inline]
fn exact_seg_to_seg_axis_dist(
    x1: f64, y1: f64, x2: f64, y2: f64,
    ux: f64, uy: f64, ul2: f64,
    ax: f64, ay: f64, bx: f64, by: f64,
) -> f64 {
    let abx = bx - ax;
    let aby = by - ay;
    let l2 = abx * abx + aby * aby;
    let mut d = if l2 > 0.0 {
        let t1 = (((x1 - ax) * abx + (y1 - ay) * aby) / l2).clamp(0.0, 1.0);
        let d1 = (x1 - (ax + t1 * abx)).hypot(y1 - (ay + t1 * aby));
        let t2 = (((x2 - ax) * abx + (y2 - ay) * aby) / l2).clamp(0.0, 1.0);
        let d2 = (x2 - (ax + t2 * abx)).hypot(y2 - (ay + t2 * aby));
        d1.min(d2)
    } else {
        (x1 - ax).hypot(y1 - ay).min((x2 - ax).hypot(y2 - ay))
    };
    if ul2 > 0.0 {
        let ta = (((ax - x1) * ux + (ay - y1) * uy) / ul2).clamp(0.0, 1.0);
        let da = (ax - (x1 + ta * ux)).hypot(ay - (y1 + ta * uy));
        if da < d { d = da; }
        let tb = (((bx - x1) * ux + (by - y1) * uy) / ul2).clamp(0.0, 1.0);
        let db = (bx - (x1 + tb * ux)).hypot(by - (y1 + tb * uy));
        if db < d { d = db; }
        let c1 = ux * (ay - y1) - uy * (ax - x1);
        let c2 = ux * (by - y1) - uy * (bx - x1);
        if c1 * c2 < 0.0 {
            let c3 = abx * (y1 - ay) - aby * (x1 - ax);
            let c4 = abx * (y2 - ay) - aby * (x2 - ax);
            if c3 * c4 < 0.0 {
                return 0.0;
            }
        }
    }
    d
}

/// Zero-allocation exact minimum edge distance from segment `(x1, y1)-(x2, y2)`
/// to any foreign non-exempt segment/via in the cached per-layer numpy arrays.
/// Equivalent to `_seg_foreign_seg_dist(..., exact=True)`.
#[inline(always)]
fn py_max_f64(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Callback-free exact extraction of an optional `{net_id: float}` dict BEFORE
/// borrowing any NumPy array slices. Uses `PyDict_Next` + `Py*CheckExact` only
/// (zero Python callbacks, zero risk of re-entrant NumPy mutation).
/// Returns:
/// - `Ok(Some(None))` when dict is None or empty
/// - `Ok(Some(Some(map)))` when all entries are exact int/float
/// - `Ok(None)` when dict contains a non-exact key/value subclass or oversized int
///   so the Python caller can fall back cleanly without dropping any rule.
/// Wave 79B: Validate an optional exact `PyDict` without iterating it.
/// Returns `None` if `d` is a dict subclass (so caller falls back to Python),
/// `Some(false)` if `None` or empty, `Some(true)` if non-empty exact dict.
#[inline]
fn py_dict_check_exact_nonempty(d: Option<&Bound<'_, PyDict>>) -> Option<bool> {
    let Some(dict) = d else {
        return Some(false);
    };
    unsafe {
        let dp = dict.as_ptr();
        if pyo3::ffi::PyDict_CheckExact(dp) == 0 {
            return None;
        }
        Some(pyo3::ffi::PyDict_Size(dp) > 0)
    }
}

/// Wave 79B (Codex M1/M2 fix): Pure-C, zero-callback check that EVERY key in an exact
/// `PyDict` is a built-in `int`, `bool`, or `float`. When true, `PyDict_GetItemWithError`
/// with a `PyLong` key is mathematically guaranteed never to invoke Python `__hash__` or
/// `__eq__` callbacks — eliminating any risk of callback replay or mutation on fallback.
#[inline]
unsafe fn py_dict_all_keys_exact_num(dp: *mut pyo3::ffi::PyObject) -> bool {
    let mut pos: pyo3::ffi::Py_ssize_t = 0;
    let mut k: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
    let mut v: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
    while pyo3::ffi::PyDict_Next(dp, &mut pos, &mut k, &mut v) != 0 {
        if pyo3::ffi::PyLong_CheckExact(k) == 0
            && pyo3::ffi::PyBool_Check(k) == 0
            && pyo3::ffi::PyFloat_CheckExact(k) == 0
        {
            return false;
        }
    }
    true
}

/// Wave 79B (Codex H2 fix): Validate a 1D C-contiguous NumPy `bool_` array and return
/// its raw bytes `&[u8]` without ever constructing a Rust `&[bool]` (which would be UB
/// if a NumPy view contains a non-0/1 byte such as `0x02`).
#[inline]
fn try_aligned_c_1d_bool_bytes<'py>(obj: &Bound<'py, PyAny>) -> Option<&'py [u8]> {
    use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
    use numpy::npyffi::{NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS};
    let untyped = obj.downcast::<PyUntypedArray>().ok()?;
    if untyped.ndim() != 1 {
        return None;
    }
    let dt = untyped.dtype();
    let kind = unsafe { (*dt.as_dtype_ptr()).kind as u8 };
    if kind != b'b' || dt.itemsize() != 1 {
        return None;
    }
    let arr_ptr = untyped.as_array_ptr();
    let (flags, data) = unsafe { ((*arr_ptr).flags, (*arr_ptr).data as *const u8) };
    if (flags & NPY_ARRAY_C_CONTIGUOUS) == 0 || (flags & NPY_ARRAY_ALIGNED) == 0 {
        return None;
    }
    let len = untyped.shape()[0];
    if len == 0 {
        return Some(&[]);
    }
    if data.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(data, len) })
}

/// Wave 79B: Look up a single `i64` key in a validated exact `PyDict` strictly AFTER
/// all NumPy borrows have been dropped (100% callback/re-entrancy safe).
/// Returns `Ok(Some(v))` for exact float/int/bool (or `default` if absent),
/// `Ok(None)` if value is a non-exact type (caller falls back to Python).
#[inline]
fn py_dict_lookup_i64_f64_exact(
    py: Python<'_>,
    d: Option<&Bound<'_, PyDict>>,
    key: i64,
    default: f64,
) -> PyResult<Option<f64>> {
    let Some(dict) = d else {
        return Ok(Some(default));
    };
    unsafe {
        let dp = dict.as_ptr();
        if pyo3::ffi::PyDict_CheckExact(dp) == 0 {
            return Ok(None);
        }
        if pyo3::ffi::PyDict_Size(dp) == 0 {
            return Ok(Some(default));
        }
        let kobj = pyo3::ffi::PyLong_FromLongLong(key);
        if kobj.is_null() {
            return Err(PyErr::fetch(py));
        }
        let v = pyo3::ffi::PyDict_GetItemWithError(dp, kobj);
        pyo3::ffi::Py_DECREF(kobj);
        if v.is_null() {
            if !pyo3::ffi::PyErr_Occurred().is_null() {
                return Err(PyErr::fetch(py));
            }
            return Ok(Some(default));
        }
        if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
            let fv = pyo3::ffi::PyFloat_AsDouble(v);
            if fv == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            Ok(Some(fv))
        } else if pyo3::ffi::PyLong_CheckExact(v) != 0 || pyo3::ffi::PyBool_Check(v) != 0 {
            let fv = pyo3::ffi::PyLong_AsDouble(v);
            if fv == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            Ok(Some(fv))
        } else {
            Ok(None)
        }
    }
}

pub(crate) fn extract_i64_f64_dict_exact(
    d: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<Option<rustc_hash::FxHashMap<i64, f64>>>> {
    let Some(dict) = d else {
        return Ok(Some(None));
    };
    // Decline dict subclasses (e.g. overriding .get()) BEFORE empty check or PyDict_Next.
    if unsafe { pyo3::ffi::PyDict_CheckExact(dict.as_ptr()) } == 0 {
        return Ok(None);
    }
    let len = dict.len();
    if len == 0 {
        return Ok(Some(None));
    }
    let mut out: rustc_hash::FxHashMap<i64, f64> =
        rustc_hash::FxHashMap::with_capacity_and_hasher(len, Default::default());
    unsafe {
        let dp = dict.as_ptr();
        let mut pos: pyo3::ffi::Py_ssize_t = 0;
        let mut k: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        let mut v: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        while pyo3::ffi::PyDict_Next(dp, &mut pos, &mut k, &mut v) != 0 {
            let ki: i64 = if pyo3::ffi::PyLong_CheckExact(k) != 0 || pyo3::ffi::PyBool_Check(k) != 0 {
                let mut ov: std::os::raw::c_int = 0;
                let iv = pyo3::ffi::PyLong_AsLongLongAndOverflow(k, &mut ov);
                if ov != 0 || (iv == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                iv
            } else if pyo3::ffi::PyFloat_CheckExact(k) != 0 {
                let kf = pyo3::ffi::PyFloat_AsDouble(k);
                if kf == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                if kf.is_finite()
                    && kf.fract() == 0.0
                    && kf >= (i64::MIN as f64)
                    && kf < (i64::MAX as f64)
                {
                    kf as i64
                } else {
                    // Non-integer float cannot equal any i64 net_id.
                    continue;
                }
            } else {
                // Unknown/custom key type could equal an i64 via __eq__: fall back to Python.
                return Ok(None);
            };

            let vf: f64 = if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
                let fv = pyo3::ffi::PyFloat_AsDouble(v);
                if fv == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                fv
            } else if pyo3::ffi::PyLong_CheckExact(v) != 0 || pyo3::ffi::PyBool_Check(v) != 0 {
                let fv = pyo3::ffi::PyLong_AsDouble(v);
                if fv == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                fv
            } else {
                // Custom numeric/object value (e.g. __float__): fall back to Python.
                return Ok(None);
            };
            out.insert(ki, vf);
        }
    }
    Ok(Some(Some(out)))
}

/// Callback-free exact extraction of `{str: float}` dict (e.g. `layer_clearances`).
/// Returns `Ok(None)` if `d` is a dict subclass or has non-exact keys/values.
pub(crate) fn extract_str_f64_dict_exact(
    d: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<Option<rustc_hash::FxHashMap<String, f64>>>> {
    let Some(dict) = d else {
        return Ok(Some(None));
    };
    if unsafe { pyo3::ffi::PyDict_CheckExact(dict.as_ptr()) } == 0 {
        return Ok(None);
    }
    let len = dict.len();
    if len == 0 {
        return Ok(Some(None));
    }
    let mut out: rustc_hash::FxHashMap<String, f64> =
        rustc_hash::FxHashMap::with_capacity_and_hasher(len, Default::default());
    unsafe {
        let dp = dict.as_ptr();
        let mut pos: pyo3::ffi::Py_ssize_t = 0;
        let mut k: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        let mut v: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        while pyo3::ffi::PyDict_Next(dp, &mut pos, &mut k, &mut v) != 0 {
            if pyo3::ffi::PyUnicode_CheckExact(k) == 0 {
                return Ok(None);
            }
            let utf8_obj = pyo3::ffi::PyUnicode_AsUTF8String(k);
            if utf8_obj.is_null() {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            let mut ptr: *mut std::os::raw::c_char = std::ptr::null_mut();
            let mut sz: pyo3::ffi::Py_ssize_t = 0;
            if pyo3::ffi::PyBytes_AsStringAndSize(utf8_obj, &mut ptr, &mut sz) != 0 || ptr.is_null() {
                pyo3::ffi::PyErr_Clear();
                pyo3::ffi::Py_DECREF(utf8_obj);
                return Ok(None);
            }
            let bytes = std::slice::from_raw_parts(ptr as *const u8, sz as usize);
            let ks = match std::str::from_utf8(bytes) {
                Ok(st) => st.to_owned(),
                Err(_) => {
                    pyo3::ffi::Py_DECREF(utf8_obj);
                    return Ok(None);
                }
            };
            pyo3::ffi::Py_DECREF(utf8_obj);

            let vf: f64 = if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
                let fv = pyo3::ffi::PyFloat_AsDouble(v);
                if fv == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                fv
            } else if pyo3::ffi::PyLong_CheckExact(v) != 0 || pyo3::ffi::PyBool_Check(v) != 0 {
                let fv = pyo3::ffi::PyLong_AsDouble(v);
                if fv == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                fv
            } else {
                return Ok(None);
            };
            out.insert(ks, vf);
        }
    }
    Ok(Some(Some(out)))
}

#[pyfunction]
#[pyo3(signature = (x1, y1, x2, y2, net_id, window, nid, fax, fay, fbx, fby, fhw, fminx, fmaxx, fminy, fmaxy, exempt, base_clearance, net_clearances=None, track_clearances=None))]
#[allow(clippy::too_many_arguments)]
fn seg_foreign_seg_min_dist(
    py: Python<'_>,
    x1: &Bound<'_, PyAny>,
    y1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    y2: &Bound<'_, PyAny>,
    net_id: &Bound<'_, PyAny>,
    window: &Bound<'_, PyAny>,
    nid: &Bound<'_, PyAny>,
    fax: &Bound<'_, PyAny>,
    fay: &Bound<'_, PyAny>,
    fbx: &Bound<'_, PyAny>,
    fby: &Bound<'_, PyAny>,
    fhw: &Bound<'_, PyAny>,
    fminx: &Bound<'_, PyAny>,
    fmaxx: &Bound<'_, PyAny>,
    fminy: &Bound<'_, PyAny>,
    fmaxy: &Bound<'_, PyAny>,
    exempt: &Bound<'_, PyAny>,
    base_clearance: &Bound<'_, PyAny>,
    net_clearances: Option<&Bound<'_, PyAny>>,
    track_clearances: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<f64>> {
    // Step 1: Callback-free exact scalar & dict-type validation BEFORE any NumPy borrow.
    let Some(x1) = py_extract_exact_f64_ptr(x1.as_ptr()) else { return Ok(None); };
    let Some(y1) = py_extract_exact_f64_ptr(y1.as_ptr()) else { return Ok(None); };
    let Some(x2) = py_extract_exact_f64_ptr(x2.as_ptr()) else { return Ok(None); };
    let Some(y2) = py_extract_exact_f64_ptr(y2.as_ptr()) else { return Ok(None); };
    let Some(net_id) = py_extract_exact_i64_ptr(net_id.as_ptr()) else { return Ok(None); };
    let Some(window) = py_extract_exact_f64_ptr(window.as_ptr()) else { return Ok(None); };
    let Some(base_clearance) = py_extract_exact_f64_ptr(base_clearance.as_ptr()) else {
        return Ok(None);
    };

    let nc_dict: Option<&Bound<'_, PyDict>> = match net_clearances {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let Ok(d) = obj.downcast::<PyDict>() else { return Ok(None); };
            Some(d)
        }
    };
    let tc_dict: Option<&Bound<'_, PyDict>> = match track_clearances {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let Ok(d) = obj.downcast::<PyDict>() else { return Ok(None); };
            Some(d)
        }
    };
    let Some(has_nc) = py_dict_check_exact_nonempty(nc_dict) else {
        return Ok(None);
    };
    let Some(has_tc) = py_dict_check_exact_nonempty(tc_dict) else {
        return Ok(None);
    };
    let has_clr = has_nc || has_tc;

    let mut hits: Vec<(i64, f64)> = Vec::new();
    let mut best = f64::INFINITY;
    let mut any_hit = false;
    let mut saw_nan = false;

    // Step 2: Strict aligned/contiguous/dtype validation inside inner scope so all
    // NumPy borrows drop before Phase 2.
    {
        let Some(nid_ro) = try_aligned_c_1d::<i64>(nid, b'i') else { return Ok(None); };
        let Some(ax_ro) = try_aligned_c_1d::<f64>(fax, b'f') else { return Ok(None); };
        let Some(ay_ro) = try_aligned_c_1d::<f64>(fay, b'f') else { return Ok(None); };
        let Some(bx_ro) = try_aligned_c_1d::<f64>(fbx, b'f') else { return Ok(None); };
        let Some(by_ro) = try_aligned_c_1d::<f64>(fby, b'f') else { return Ok(None); };
        let Some(hw_ro) = try_aligned_c_1d::<f64>(fhw, b'f') else { return Ok(None); };
        let Some(minx_ro) = try_aligned_c_1d::<f64>(fminx, b'f') else { return Ok(None); };
        let Some(maxx_ro) = try_aligned_c_1d::<f64>(fmaxx, b'f') else { return Ok(None); };
        let Some(miny_ro) = try_aligned_c_1d::<f64>(fminy, b'f') else { return Ok(None); };
        let Some(maxy_ro) = try_aligned_c_1d::<f64>(fmaxy, b'f') else { return Ok(None); };
        let Some(ex_s) = try_aligned_c_1d_bool_bytes(exempt) else { return Ok(None); };

        let nid_s = nid_ro.as_slice().unwrap();
        let ax_s = ax_ro.as_slice().unwrap();
        let ay_s = ay_ro.as_slice().unwrap();
        let bx_s = bx_ro.as_slice().unwrap();
        let by_s = by_ro.as_slice().unwrap();
        let hw_s = hw_ro.as_slice().unwrap();
        let minx_s = minx_ro.as_slice().unwrap();
        let maxx_s = maxx_ro.as_slice().unwrap();
        let miny_s = miny_ro.as_slice().unwrap();
        let maxy_s = maxy_ro.as_slice().unwrap();
        let n = nid_s.len();
        if ax_s.len() != n || ay_s.len() != n || bx_s.len() != n || by_s.len() != n
            || hw_s.len() != n || minx_s.len() != n || maxx_s.len() != n
            || miny_s.len() != n || maxy_s.len() != n || ex_s.len() != n
        {
            return Err(pyo3::exceptions::PyValueError::new_err("array length mismatch"));
        }
        if n == 0 {
            return Ok(Some(1e9));
        }

        let sminx = x1.min(x2) - window;
        let smaxx = x1.max(x2) + window;
        let sminy = y1.min(y2) - window;
        let smaxy = y1.max(y2) + window;
        let ux = x2 - x1;
        let uy = y2 - y1;
        let ul2 = ux * ux + uy * uy;

        for i in 0..n {
            if !(maxx_s[i] >= sminx && minx_s[i] <= smaxx && maxy_s[i] >= sminy && miny_s[i] <= smaxy) {
                continue;
            }
            let f_nid = nid_s[i];
            if f_nid == net_id || ex_s[i] != 0 {
                continue;
            }
            any_hit = true;
            let d = exact_seg_to_seg_axis_dist(
                x1, y1, x2, y2, ux, uy, ul2,
                ax_s[i], ay_s[i], bx_s[i], by_s[i],
            );
            let dist = d - hw_s[i];
            if has_clr {
                hits.push((f_nid, dist));
            } else {
                if dist.is_nan() {
                    saw_nan = true;
                    break;
                }
                if dist < best {
                    best = dist;
                }
            }
        }
    }

    if !any_hit {
        return Ok(Some(1e9));
    }
    if !has_clr {
        return Ok(Some(if saw_nan { f64::NAN } else { best }));
    }

    // Step 3 (Phase 2): Verify all dict keys are exact built-in numerics (0 callbacks)
    // before any PyDict_GetItemWithError lookup, and validate all hit lookups before NaN return.
    if has_nc && !unsafe { py_dict_all_keys_exact_num(nc_dict.unwrap().as_ptr()) } {
        return Ok(None);
    }
    if has_tc && !unsafe { py_dict_all_keys_exact_num(tc_dict.unwrap().as_ptr()) } {
        return Ok(None);
    }

    for (f_nid, raw_dist) in hits {
        let Some(nc_val) = (if has_nc {
            py_dict_lookup_i64_f64_exact(py, nc_dict, f_nid, base_clearance)?
        } else {
            Some(base_clearance)
        }) else {
            return Ok(None);
        };
        let Some(tc_val) = (if has_tc {
            py_dict_lookup_i64_f64_exact(py, tc_dict, f_nid, 0.0)?
        } else {
            Some(0.0)
        }) else {
            return Ok(None);
        };
        let eff_clr = py_max_f64(nc_val, tc_val);
        let exc = py_max_f64(0.0, eff_clr - base_clearance);
        let dist = raw_dist - exc;
        if dist.is_nan() {
            saw_nan = true;
        } else if !saw_nan && dist < best {
            best = dist;
        }
    }
    Ok(Some(if saw_nan { f64::NAN } else { best }))
}

/// Compute BOTH adjusted (netclass/track-clearance excess subtracted) and raw
/// foreign segment/via edge distances in ONE pass over the union window.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x1, y1, x2, y2, net_id, adj_window, raw_window, nid, fax, fay, fbx, fby, fhw, fminx, fmaxx, fminy, fmaxy, exempt, base_clearance, net_clearances=None, track_clearances=None))]
fn seg_foreign_seg_min_dist_pair(
    py: Python<'_>,
    x1: &Bound<'_, PyAny>,
    y1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    y2: &Bound<'_, PyAny>,
    net_id: &Bound<'_, PyAny>,
    adj_window: &Bound<'_, PyAny>,
    raw_window: &Bound<'_, PyAny>,
    nid: &Bound<'_, PyAny>,
    fax: &Bound<'_, PyAny>,
    fay: &Bound<'_, PyAny>,
    fbx: &Bound<'_, PyAny>,
    fby: &Bound<'_, PyAny>,
    fhw: &Bound<'_, PyAny>,
    fminx: &Bound<'_, PyAny>,
    fmaxx: &Bound<'_, PyAny>,
    fminy: &Bound<'_, PyAny>,
    fmaxy: &Bound<'_, PyAny>,
    exempt: &Bound<'_, PyAny>,
    base_clearance: &Bound<'_, PyAny>,
    net_clearances: Option<&Bound<'_, PyAny>>,
    track_clearances: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<(f64, f64)>> {
    let Some(x1) = py_extract_exact_f64_ptr(x1.as_ptr()) else { return Ok(None); };
    let Some(y1) = py_extract_exact_f64_ptr(y1.as_ptr()) else { return Ok(None); };
    let Some(x2) = py_extract_exact_f64_ptr(x2.as_ptr()) else { return Ok(None); };
    let Some(y2) = py_extract_exact_f64_ptr(y2.as_ptr()) else { return Ok(None); };
    let Some(net_id) = py_extract_exact_i64_ptr(net_id.as_ptr()) else { return Ok(None); };
    let Some(adj_window) = py_extract_exact_f64_ptr(adj_window.as_ptr()) else { return Ok(None); };
    let Some(raw_window) = py_extract_exact_f64_ptr(raw_window.as_ptr()) else { return Ok(None); };
    let Some(base_clearance) = py_extract_exact_f64_ptr(base_clearance.as_ptr()) else {
        return Ok(None);
    };

    let nc_dict: Option<&Bound<'_, PyDict>> = match net_clearances {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let Ok(d) = obj.downcast::<PyDict>() else { return Ok(None); };
            Some(d)
        }
    };
    let tc_dict: Option<&Bound<'_, PyDict>> = match track_clearances {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let Ok(d) = obj.downcast::<PyDict>() else { return Ok(None); };
            Some(d)
        }
    };
    let Some(has_nc) = py_dict_check_exact_nonempty(nc_dict) else {
        return Ok(None);
    };
    let Some(has_tc) = py_dict_check_exact_nonempty(tc_dict) else {
        return Ok(None);
    };
    let has_clr = has_nc || has_tc;

    let mut adj_hits: Vec<(i64, f64)> = Vec::new();
    let mut best_adj = f64::INFINITY;
    let mut best_raw = f64::INFINITY;
    let mut hit_adj = false;
    let mut hit_raw = false;

    {
        let Some(nid_ro) = try_aligned_c_1d::<i64>(nid, b'i') else { return Ok(None); };
        let Some(ax_ro) = try_aligned_c_1d::<f64>(fax, b'f') else { return Ok(None); };
        let Some(ay_ro) = try_aligned_c_1d::<f64>(fay, b'f') else { return Ok(None); };
        let Some(bx_ro) = try_aligned_c_1d::<f64>(fbx, b'f') else { return Ok(None); };
        let Some(by_ro) = try_aligned_c_1d::<f64>(fby, b'f') else { return Ok(None); };
        let Some(hw_ro) = try_aligned_c_1d::<f64>(fhw, b'f') else { return Ok(None); };
        let Some(minx_ro) = try_aligned_c_1d::<f64>(fminx, b'f') else { return Ok(None); };
        let Some(maxx_ro) = try_aligned_c_1d::<f64>(fmaxx, b'f') else { return Ok(None); };
        let Some(miny_ro) = try_aligned_c_1d::<f64>(fminy, b'f') else { return Ok(None); };
        let Some(maxy_ro) = try_aligned_c_1d::<f64>(fmaxy, b'f') else { return Ok(None); };
        let Some(ex_s) = try_aligned_c_1d_bool_bytes(exempt) else { return Ok(None); };

        let nid_s = nid_ro.as_slice().unwrap();
        let ax_s = ax_ro.as_slice().unwrap();
        let ay_s = ay_ro.as_slice().unwrap();
        let bx_s = bx_ro.as_slice().unwrap();
        let by_s = by_ro.as_slice().unwrap();
        let hw_s = hw_ro.as_slice().unwrap();
        let minx_s = minx_ro.as_slice().unwrap();
        let maxx_s = maxx_ro.as_slice().unwrap();
        let miny_s = miny_ro.as_slice().unwrap();
        let maxy_s = maxy_ro.as_slice().unwrap();
        let n = nid_s.len();
        if ax_s.len() != n || ay_s.len() != n || bx_s.len() != n || by_s.len() != n
            || hw_s.len() != n || minx_s.len() != n || maxx_s.len() != n
            || miny_s.len() != n || maxy_s.len() != n || ex_s.len() != n
        {
            return Err(pyo3::exceptions::PyValueError::new_err("array length mismatch"));
        }
        if n == 0 {
            return Ok(Some((1e9, 1e9)));
        }

        let s_minx = x1.min(x2);
        let s_maxx = x1.max(x2);
        let s_miny = y1.min(y2);
        let s_maxy = y1.max(y2);
        let u_win = adj_window.max(raw_window);
        let umin_x = s_minx - u_win;
        let umax_x = s_maxx + u_win;
        let umin_y = s_miny - u_win;
        let umax_y = s_maxy + u_win;
        let amin_x = s_minx - adj_window;
        let amax_x = s_maxx + adj_window;
        let amin_y = s_miny - adj_window;
        let amax_y = s_maxy + adj_window;
        let rmin_x = s_minx - raw_window;
        let rmax_x = s_maxx + raw_window;
        let rmin_y = s_miny - raw_window;
        let rmax_y = s_maxy + raw_window;
        let ux = x2 - x1;
        let uy = y2 - y1;
        let ul2 = ux * ux + uy * uy;

        for i in 0..n {
            if !(maxx_s[i] >= umin_x && minx_s[i] <= umax_x && maxy_s[i] >= umin_y && miny_s[i] <= umax_y) {
                continue;
            }
            let f_nid = nid_s[i];
            if f_nid == net_id || ex_s[i] != 0 {
                continue;
            }
            let in_adj = maxx_s[i] >= amin_x && minx_s[i] <= amax_x && maxy_s[i] >= amin_y && miny_s[i] <= amax_y;
            let in_raw = maxx_s[i] >= rmin_x && minx_s[i] <= rmax_x && maxy_s[i] >= rmin_y && miny_s[i] <= rmax_y;
            if !in_adj && !in_raw {
                continue;
            }
            let d = exact_seg_to_seg_axis_dist(
                x1, y1, x2, y2, ux, uy, ul2,
                ax_s[i], ay_s[i], bx_s[i], by_s[i],
            );
            let raw_d = d - hw_s[i];
            if in_raw {
                hit_raw = true;
                if raw_d.is_nan() {
                    best_raw = f64::NAN;
                } else if !best_raw.is_nan() && raw_d < best_raw {
                    best_raw = raw_d;
                }
            }
            if in_adj {
                hit_adj = true;
                if has_clr {
                    adj_hits.push((f_nid, raw_d));
                } else if raw_d.is_nan() {
                    best_adj = f64::NAN;
                } else if !best_adj.is_nan() && raw_d < best_adj {
                    best_adj = raw_d;
                }
            }
        }
    }

    if has_clr && hit_adj {
        if has_nc && !unsafe { py_dict_all_keys_exact_num(nc_dict.unwrap().as_ptr()) } {
            return Ok(None);
        }
        if has_tc && !unsafe { py_dict_all_keys_exact_num(tc_dict.unwrap().as_ptr()) } {
            return Ok(None);
        }
        for (f_nid, raw_d) in adj_hits {
            let Some(nc_val) = (if has_nc {
                py_dict_lookup_i64_f64_exact(py, nc_dict, f_nid, base_clearance)?
            } else {
                Some(base_clearance)
            }) else {
                return Ok(None);
            };
            let Some(tc_val) = (if has_tc {
                py_dict_lookup_i64_f64_exact(py, tc_dict, f_nid, 0.0)?
            } else {
                Some(0.0)
            }) else {
                return Ok(None);
            };
            let eff_clr = py_max_f64(nc_val, tc_val);
            let exc = py_max_f64(0.0, eff_clr - base_clearance);
            let adj_d = raw_d - exc;
            if adj_d.is_nan() {
                best_adj = f64::NAN;
            } else if !best_adj.is_nan() && adj_d < best_adj {
                best_adj = adj_d;
            }
        }
    }

    Ok(Some((
        if hit_adj { best_adj } else { 1e9 },
        if hit_raw { best_raw } else { 1e9 },
    )))
}

/// Callback-free exact scalar extraction for f64 (exact `float` or exact `int`
/// with `|v| <= 2^53` so conversion to IEEE-754 f64 is lossless). Returns `None`
/// for big ints, bools, subclasses, or custom `__float__` objects so Python falls back.
#[inline(always)]
fn py_extract_exact_f64_ptr(p: *mut pyo3::ffi::PyObject) -> Option<f64> {
    unsafe {
        if pyo3::ffi::PyFloat_CheckExact(p) != 0 {
            Some(pyo3::ffi::PyFloat_AsDouble(p))
        } else if pyo3::ffi::PyLong_CheckExact(p) != 0 {
            let mut ov: std::os::raw::c_int = 0;
            let v = pyo3::ffi::PyLong_AsLongLongAndOverflow(p, &mut ov);
            if ov != 0 {
                return None;
            }
            if v == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                return None;
            }
            if v.unsigned_abs() <= (1u64 << 53) {
                Some(v as f64)
            } else {
                None
            }
        } else {
            None
        }
    }
}

/// Callback-free exact scalar extraction for i64 (`PyLong_CheckExact` fitting in i64).
/// Rejects floats (e.g. `1.9`), bools, subclasses, and oversized ints with `None`.
#[inline(always)]
fn py_extract_exact_i64_ptr(p: *mut pyo3::ffi::PyObject) -> Option<i64> {
    unsafe {
        if pyo3::ffi::PyLong_CheckExact(p) != 0 {
            let mut ov: std::os::raw::c_int = 0;
            let v = pyo3::ffi::PyLong_AsLongLongAndOverflow(p, &mut ov);
            if ov != 0 {
                return None;
            }
            if v == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                return None;
            }
            Some(v)
        } else {
            None
        }
    }
}

/// Strictly validate a 1D native-endian C-contiguous aligned NumPy array BEFORE
/// acquiring any typed `PyReadonlyArray1<T>` view or constructing a Rust slice
/// (even for 0-length arrays, preventing UB from unaligned data pointers).
fn try_aligned_c_1d<'py, T: numpy::Element>(
    obj: &Bound<'py, PyAny>,
    expected_kind: u8,
) -> Option<PyReadonlyArray1<'py, T>> {
    use numpy::{PyArray1, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
    use numpy::npyffi::{NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS};
    let untyped = obj.downcast::<PyUntypedArray>().ok()?;
    if untyped.ndim() != 1 {
        return None;
    }
    let dt = untyped.dtype();
    let kind = unsafe { (*dt.as_dtype_ptr()).kind as u8 };
    if kind != expected_kind || dt.itemsize() != std::mem::size_of::<T>() {
        return None;
    }
    let arr_ptr = untyped.as_array_ptr();
    let (flags, data) = unsafe { ((*arr_ptr).flags, (*arr_ptr).data as usize) };
    if (flags & NPY_ARRAY_C_CONTIGUOUS) == 0
        || (flags & NPY_ARRAY_ALIGNED) == 0
        || (data % std::mem::align_of::<T>()) != 0
    {
        return None;
    }
    let typed = obj.downcast::<PyArray1<T>>().ok()?;
    let ro = typed.readonly();
    if ro.as_slice().is_err() {
        return None;
    }
    Some(ro)
}

/// Platform libm `pow(x, 2.0)` matching CPython `x ** 2` bit-for-bit, including
/// raising `OverflowError` when finite `x` overflows to infinity.
/// Uses `black_box(2.0)` so LLVM cannot strength-reduce `pow(x, 2.0)` to `x * x`.
#[inline(always)]
fn py_pow2(x: f64) -> PyResult<f64> {
    let r = x.powf(std::hint::black_box(2.0_f64));
    if r.is_infinite() && x.is_finite() {
        return Err(pyo3::exceptions::PyOverflowError::new_err(
            "Numerical result out of range",
        ));
    }
    Ok(r)
}

#[inline(always)]
fn py_max_f64_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        a
    } else {
        b
    }
}

/// Exact Rust twin of `single_ended_routing._seg_foreign_via_dist` (Wave 54).
/// Eliminates per-call temporary numpy array allocations while preserving exact
/// IEEE-754 `f64::hypot`, clamp, NaN, and net-clearance excess semantics.
/// Converts all scalars and `net_clearances` BEFORE borrowing any NumPy array
/// and checks pointer alignment + contiguity before constructing any slice.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x1, y1, x2, y2, net_id, window, nids, cx, cy, rad, base_clearance=None, net_clearances=None))]
fn seg_foreign_via_min_dist(
    py: Python<'_>,
    x1: &Bound<'_, PyAny>,
    y1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    y2: &Bound<'_, PyAny>,
    net_id: &Bound<'_, PyAny>,
    window: &Bound<'_, PyAny>,
    nids: &Bound<'_, PyAny>,
    cx: &Bound<'_, PyAny>,
    cy: &Bound<'_, PyAny>,
    rad: &Bound<'_, PyAny>,
    base_clearance: Option<&Bound<'_, PyAny>>,
    net_clearances: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<f64>> {
    let Some(x1) = py_extract_exact_f64_ptr(x1.as_ptr()) else { return Ok(None); };
    let Some(y1) = py_extract_exact_f64_ptr(y1.as_ptr()) else { return Ok(None); };
    let Some(x2) = py_extract_exact_f64_ptr(x2.as_ptr()) else { return Ok(None); };
    let Some(y2) = py_extract_exact_f64_ptr(y2.as_ptr()) else { return Ok(None); };
    let Some(net_id) = py_extract_exact_i64_ptr(net_id.as_ptr()) else { return Ok(None); };
    let Some(window) = py_extract_exact_f64_ptr(window.as_ptr()) else { return Ok(None); };

    let nc_dict: Option<&Bound<'_, PyDict>> = match net_clearances {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let Ok(d) = obj.downcast::<PyDict>() else { return Ok(None); };
            Some(d)
        }
    };
    let Some(has_nc) = py_dict_check_exact_nonempty(nc_dict) else {
        return Ok(None);
    };
    let bc_val: f64 = if has_nc {
        match base_clearance {
            None => return Ok(None),
            Some(obj) if obj.is_none() => return Ok(None),
            Some(obj) => {
                let Some(v) = py_extract_exact_f64_ptr(obj.as_ptr()) else {
                    return Ok(None);
                };
                v
            }
        }
    } else {
        0.0
    };

    let mut hits: Vec<(i64, f64)> = Vec::new();
    let mut best = f64::INFINITY;
    let mut any_hit = false;
    let mut saw_nan = false;

    {
        let Some(nids_ro) = try_aligned_c_1d::<i64>(nids, b'i') else { return Ok(None); };
        let Some(cx_ro) = try_aligned_c_1d::<f64>(cx, b'f') else { return Ok(None); };
        let Some(cy_ro) = try_aligned_c_1d::<f64>(cy, b'f') else { return Ok(None); };
        let Some(rad_ro) = try_aligned_c_1d::<f64>(rad, b'f') else { return Ok(None); };

        let nid_s = nids_ro.as_slice().unwrap();
        let cx_s = cx_ro.as_slice().unwrap();
        let cy_s = cy_ro.as_slice().unwrap();
        let rad_s = rad_ro.as_slice().unwrap();
        let n = nid_s.len();
        if cx_s.len() != n || cy_s.len() != n || rad_s.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("array length mismatch"));
        }
        if n == 0 {
            return Ok(Some(1e9));
        }

        let mx = (x1 + x2) / 2.0;
        let my = (y1 + y2) / 2.0;
        let hx = window + (x2 - x1).abs() / 2.0;
        let hy = window + (y2 - y1).abs() / 2.0;
        let dx = x2 - x1;
        let dy = y2 - y1;
        let l2 = dx * dx + dy * dy;

        for i in 0..n {
            let f_nid = nid_s[i];
            if f_nid == net_id {
                continue;
            }
            let r_i = rad_s[i];
            let vcx = cx_s[i];
            let vcy = cy_s[i];
            if !((vcx - mx).abs() <= hx + r_i && (vcy - my).abs() <= hy + r_i) {
                continue;
            }
            any_hit = true;
            let d = if l2 <= 0.0 {
                (vcx - x1).hypot(vcy - y1) - r_i
            } else {
                let mut t = ((vcx - x1) * dx + (vcy - y1) * dy) / l2;
                if t < 0.0 {
                    t = 0.0;
                } else if t > 1.0 {
                    t = 1.0;
                }
                (vcx - (x1 + t * dx)).hypot(vcy - (y1 + t * dy)) - r_i
            };
            if has_nc {
                hits.push((f_nid, d));
            } else {
                if d.is_nan() {
                    saw_nan = true;
                    break;
                }
                if d < best {
                    best = d;
                }
            }
        }
    }
    if !any_hit {
        return Ok(Some(1e9));
    }
    if !has_nc {
        return Ok(Some(if saw_nan { f64::NAN } else { best }));
    }

    if !unsafe { py_dict_all_keys_exact_num(nc_dict.unwrap().as_ptr()) } {
        return Ok(None);
    }
    for (f_nid, raw_d) in hits {
        let Some(nv) = py_dict_lookup_i64_f64_exact(py, nc_dict, f_nid, bc_val)? else {
            return Ok(None);
        };
        let exc = py_max_f64(0.0, nv - bc_val);
        let d = raw_d - exc;
        if d.is_nan() {
            saw_nan = true;
        } else if !saw_nan && d < best {
            best = d;
        }
    }
    Ok(Some(if saw_nan { f64::NAN } else { best }))
}

#[inline]
fn pt_to_seg_hypot_clamp(px: f64, py: f64, qx1: f64, qy1: f64, qx2: f64, qy2: f64) -> f64 {
    let dx = qx2 - qx1;
    let dy = qy2 - qy1;
    let l2 = dx * dx + dy * dy;
    let safe = if l2 > 0.0 { l2 } else { 1.0 };
    let mut t = ((px - qx1) * dx + (py - qy1) * dy) / safe;
    if t < 0.0 {
        t = 0.0;
    } else if t > 1.0 {
        t = 1.0;
    }
    (px - (qx1 + t * dx)).hypot(py - (qy1 + t * dy))
}

#[inline]
fn py_min_f64_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a
    } else {
        b
    }
}

/// Exact Rust twin of `single_ended_routing._seg_foreign_hole_dist` (Wave 54).
/// Converts all scalars BEFORE borrowing any NumPy array, enforces pointer
/// alignment + contiguity, validates lengths before empty-input return, and
/// matches NumPy `np.maximum` NaN propagation for hole clearances.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x1, y1, x2, y2, net_id, window, nids, hax, hay, hbx, hby, hr, hlc, base_clearance=None))]
fn seg_foreign_hole_min_dist(
    x1: &Bound<'_, PyAny>,
    y1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    y2: &Bound<'_, PyAny>,
    net_id: &Bound<'_, PyAny>,
    window: &Bound<'_, PyAny>,
    nids: &Bound<'_, PyAny>,
    hax: &Bound<'_, PyAny>,
    hay: &Bound<'_, PyAny>,
    hbx: &Bound<'_, PyAny>,
    hby: &Bound<'_, PyAny>,
    hr: &Bound<'_, PyAny>,
    hlc: &Bound<'_, PyAny>,
    base_clearance: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<f64>> {
    // Step 1: Callback-free scalar extraction BEFORE borrowing any NumPy array.
    let Some(x1) = py_extract_exact_f64_ptr(x1.as_ptr()) else { return Ok(None); };
    let Some(y1) = py_extract_exact_f64_ptr(y1.as_ptr()) else { return Ok(None); };
    let Some(x2) = py_extract_exact_f64_ptr(x2.as_ptr()) else { return Ok(None); };
    let Some(y2) = py_extract_exact_f64_ptr(y2.as_ptr()) else { return Ok(None); };
    let Some(net_id) = py_extract_exact_i64_ptr(net_id.as_ptr()) else { return Ok(None); };
    let Some(window) = py_extract_exact_f64_ptr(window.as_ptr()) else { return Ok(None); };
    let bc_opt: Option<f64> = match base_clearance {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let Some(v) = py_extract_exact_f64_ptr(obj.as_ptr()) else {
                return Ok(None);
            };
            Some(v)
        }
    };

    // Step 2: Strict alignment/contiguity/dtype validation before creating any slice.
    let Some(nids_ro) = try_aligned_c_1d::<i64>(nids, b'i') else { return Ok(None); };
    let Some(ax_ro) = try_aligned_c_1d::<f64>(hax, b'f') else { return Ok(None); };
    let Some(ay_ro) = try_aligned_c_1d::<f64>(hay, b'f') else { return Ok(None); };
    let Some(bx_ro) = try_aligned_c_1d::<f64>(hbx, b'f') else { return Ok(None); };
    let Some(by_ro) = try_aligned_c_1d::<f64>(hby, b'f') else { return Ok(None); };
    let Some(hr_ro) = try_aligned_c_1d::<f64>(hr, b'f') else { return Ok(None); };
    let Some(hlc_ro) = try_aligned_c_1d::<f64>(hlc, b'f') else { return Ok(None); };

    let nid_s = nids_ro.as_slice().unwrap();
    let ax_s = ax_ro.as_slice().unwrap();
    let ay_s = ay_ro.as_slice().unwrap();
    let bx_s = bx_ro.as_slice().unwrap();
    let by_s = by_ro.as_slice().unwrap();
    let hr_s = hr_ro.as_slice().unwrap();
    let hlc_s = hlc_ro.as_slice().unwrap();
    let n = nid_s.len();
    if ax_s.len() != n || ay_s.len() != n || bx_s.len() != n
        || by_s.len() != n || hr_s.len() != n || hlc_s.len() != n
    {
        return Err(pyo3::exceptions::PyValueError::new_err("array length mismatch"));
    }
    if n == 0 {
        return Ok(Some(1e9));
    }

    let sminx = (if x2 < x1 { x2 } else { x1 }) - window;
    let smaxx = (if x2 > x1 { x2 } else { x1 }) + window;
    let sminy = (if y2 < y1 { y2 } else { y1 }) - window;
    let smaxy = (if y2 > y1 { y2 } else { y1 }) + window;
    let sdx = x2 - x1;
    let sdy = y2 - y1;

    let mut best = f64::INFINITY;
    let mut any_hit = false;

    for i in 0..n {
        if nid_s[i] == net_id {
            continue;
        }
        let ax = ax_s[i];
        let ay = ay_s[i];
        let bx = bx_s[i];
        let by = by_s[i];
        let rr = hr_s[i];
        let hminx = py_min_f64_nan(ax, bx) - rr;
        let hmaxx = py_max_f64_nan(ax, bx) + rr;
        let hminy = py_min_f64_nan(ay, by) - rr;
        let hmaxy = py_max_f64_nan(ay, by) + rr;
        if !(hmaxx >= sminx && hminx <= smaxx && hmaxy >= sminy && hminy <= smaxy) {
            continue;
        }
        any_hit = true;
        let hdx = bx - ax;
        let hdy = by - ay;
        let o1 = sdx * (ay - y1) - sdy * (ax - x1);
        let o2 = sdx * (by - y1) - sdy * (bx - x1);
        let o3 = hdx * (y1 - ay) - hdy * (x1 - ax);
        let o4 = hdx * (y2 - ay) - hdy * (x2 - ax);
        let axis_d = if o1 * o2 < 0.0 && o3 * o4 < 0.0 {
            0.0
        } else {
            let mut d0 = py_min_f64_nan(
                pt_to_seg_hypot_clamp(ax, ay, x1, y1, x2, y2),
                pt_to_seg_hypot_clamp(bx, by, x1, y1, x2, y2),
            );
            d0 = py_min_f64_nan(d0, pt_to_seg_hypot_clamp(x1, y1, ax, ay, bx, by));
            py_min_f64_nan(d0, pt_to_seg_hypot_clamp(x2, y2, ax, ay, bx, by))
        };
        let mut d = axis_d - rr;
        if let Some(bc) = bc_opt {
            let exc = py_max_f64_nan(0.0, hlc_s[i] - bc);
            d -= exc;
        }
        if d.is_nan() {
            return Ok(Some(f64::NAN));
        }
        if d < best {
            best = d;
        }
    }
    if !any_hit {
        return Ok(Some(1e9));
    }
    Ok(Some(best))
}

#[inline]
pub(crate) fn segment_to_segment_distance_impl(
    seg1_x1: f64,
    seg1_y1: f64,
    seg1_x2: f64,
    seg1_y2: f64,
    seg2_x1: f64,
    seg2_y1: f64,
    seg2_x2: f64,
    seg2_y2: f64,
) -> PyResult<f64> {
    if (((seg2_y2 - seg1_y1) * (seg2_x1 - seg1_x1) > (seg2_y1 - seg1_y1) * (seg2_x2 - seg1_x1))
        != ((seg2_y2 - seg1_y2) * (seg2_x1 - seg1_x2) > (seg2_y1 - seg1_y2) * (seg2_x2 - seg1_x2)))
        && (((seg2_y1 - seg1_y1) * (seg1_x2 - seg1_x1) > (seg1_y2 - seg1_y1) * (seg2_x1 - seg1_x1))
            != ((seg2_y2 - seg1_y1) * (seg1_x2 - seg1_x1) > (seg1_y2 - seg1_y1) * (seg2_x2 - seg1_x1)))
    {
        return Ok(0.0);
    }

    let dx2 = seg2_x2 - seg2_x1;
    let dy2 = seg2_y2 - seg2_y1;
    let l2 = dx2 * dx2 + dy2 * dy2;
    let mut best_sq: f64;
    if l2 < 1e-10 {
        best_sq = py_pow2(seg1_x1 - seg2_x1)? + py_pow2(seg1_y1 - seg2_y1)?;
        let d_sq = py_pow2(seg1_x2 - seg2_x1)? + py_pow2(seg1_y2 - seg2_y1)?;
        if d_sq < best_sq {
            best_sq = d_sq;
        }
    } else {
        let t = ((seg1_x1 - seg2_x1) * dx2 + (seg1_y1 - seg2_y1) * dy2) / l2;
        let (px, py) = if t <= 0.0 {
            (seg2_x1, seg2_y1)
        } else if t >= 1.0 || t.is_nan() {
            (seg2_x1 + dx2, seg2_y1 + dy2)
        } else {
            (seg2_x1 + t * dx2, seg2_y1 + t * dy2)
        };
        best_sq = py_pow2(seg1_x1 - px)? + py_pow2(seg1_y1 - py)?;

        let t2 = ((seg1_x2 - seg2_x1) * dx2 + (seg1_y2 - seg2_y1) * dy2) / l2;
        let (px2, py2) = if t2 <= 0.0 {
            (seg2_x1, seg2_y1)
        } else if t2 >= 1.0 || t2.is_nan() {
            (seg2_x1 + dx2, seg2_y1 + dy2)
        } else {
            (seg2_x1 + t2 * dx2, seg2_y1 + t2 * dy2)
        };
        let d_sq = py_pow2(seg1_x2 - px2)? + py_pow2(seg1_y2 - py2)?;
        if d_sq < best_sq {
            best_sq = d_sq;
        }
    }

    let dx1 = seg1_x2 - seg1_x1;
    let dy1 = seg1_y2 - seg1_y1;
    let l1 = dx1 * dx1 + dy1 * dy1;
    if l1 < 1e-10 {
        let d_sq1 = py_pow2(seg2_x1 - seg1_x1)? + py_pow2(seg2_y1 - seg1_y1)?;
        if d_sq1 < best_sq {
            best_sq = d_sq1;
        }
        let d_sq2 = py_pow2(seg2_x2 - seg1_x1)? + py_pow2(seg2_y2 - seg1_y1)?;
        if d_sq2 < best_sq {
            best_sq = d_sq2;
        }
    } else {
        let t = ((seg2_x1 - seg1_x1) * dx1 + (seg2_y1 - seg1_y1) * dy1) / l1;
        let (px, py) = if t <= 0.0 {
            (seg1_x1, seg1_y1)
        } else if t >= 1.0 || t.is_nan() {
            (seg1_x1 + dx1, seg1_y1 + dy1)
        } else {
            (seg1_x1 + t * dx1, seg1_y1 + t * dy1)
        };
        let d_sq1 = py_pow2(seg2_x1 - px)? + py_pow2(seg2_y1 - py)?;
        if d_sq1 < best_sq {
            best_sq = d_sq1;
        }

        let t2 = ((seg2_x2 - seg1_x1) * dx1 + (seg2_y2 - seg1_y1) * dy1) / l1;
        let (px2, py2) = if t2 <= 0.0 {
            (seg1_x1, seg1_y1)
        } else if t2 >= 1.0 || t2.is_nan() {
            (seg1_x1 + dx1, seg1_y1 + dy1)
        } else {
            (seg1_x1 + t2 * dx1, seg1_y1 + t2 * dy1)
        };
        let d_sq2 = py_pow2(seg2_x2 - px2)? + py_pow2(seg2_y2 - py2)?;
        if d_sq2 < best_sq {
            best_sq = d_sq2;
        }
    }

    Ok(best_sq.sqrt())
}

/// Exact bit-for-bit Rust twin of `geometry_utils.segment_to_segment_distance` (Wave 54).
/// Returns `None` for non-exact floats or integers exceeding `2^53` so Python falls back.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (seg1_x1, seg1_y1, seg1_x2, seg1_y2, seg2_x1, seg2_y1, seg2_x2, seg2_y2))]
fn segment_to_segment_distance_rs(
    seg1_x1: &Bound<'_, PyAny>,
    seg1_y1: &Bound<'_, PyAny>,
    seg1_x2: &Bound<'_, PyAny>,
    seg1_y2: &Bound<'_, PyAny>,
    seg2_x1: &Bound<'_, PyAny>,
    seg2_y1: &Bound<'_, PyAny>,
    seg2_x2: &Bound<'_, PyAny>,
    seg2_y2: &Bound<'_, PyAny>,
) -> PyResult<Option<f64>> {
    let Some(a1) = py_extract_exact_f64_ptr(seg1_x1.as_ptr()) else { return Ok(None); };
    let Some(b1) = py_extract_exact_f64_ptr(seg1_y1.as_ptr()) else { return Ok(None); };
    let Some(a2) = py_extract_exact_f64_ptr(seg1_x2.as_ptr()) else { return Ok(None); };
    let Some(b2) = py_extract_exact_f64_ptr(seg1_y2.as_ptr()) else { return Ok(None); };
    let Some(c1) = py_extract_exact_f64_ptr(seg2_x1.as_ptr()) else { return Ok(None); };
    let Some(d1) = py_extract_exact_f64_ptr(seg2_y1.as_ptr()) else { return Ok(None); };
    let Some(c2) = py_extract_exact_f64_ptr(seg2_x2.as_ptr()) else { return Ok(None); };
    let Some(d2) = py_extract_exact_f64_ptr(seg2_y2.as_ptr()) else { return Ok(None); };
    Ok(Some(segment_to_segment_distance_impl(a1, b1, a2, b2, c1, d1, c2, d2)?))
}

#[inline]
unsafe fn py_extract_xy_fast(pt: *mut pyo3::ffi::PyObject) -> Option<(f64, f64)> {
    let (ox, oy) = if pyo3::ffi::PyTuple_CheckExact(pt) != 0 {
        if pyo3::ffi::PyTuple_Size(pt) != 2 {
            return None;
        }
        (pyo3::ffi::PyTuple_GetItem(pt, 0), pyo3::ffi::PyTuple_GetItem(pt, 1))
    } else if pyo3::ffi::PyList_CheckExact(pt) != 0 {
        if pyo3::ffi::PyList_Size(pt) != 2 {
            return None;
        }
        (pyo3::ffi::PyList_GetItem(pt, 0), pyo3::ffi::PyList_GetItem(pt, 1))
    } else {
        return None;
    };
    let x = py_extract_exact_f64_ptr(ox)?;
    let y = py_extract_exact_f64_ptr(oy)?;
    Some((x, y))
}

#[inline]
unsafe fn py_seq_kind_len(obj: *mut pyo3::ffi::PyObject) -> Option<(bool, isize)> {
    if pyo3::ffi::PyList_CheckExact(obj) != 0 {
        Some((true, pyo3::ffi::PyList_Size(obj)))
    } else if pyo3::ffi::PyTuple_CheckExact(obj) != 0 {
        Some((false, pyo3::ffi::PyTuple_Size(obj)))
    } else {
        None
    }
}

#[inline]
unsafe fn py_seq_get(obj: *mut pyo3::ffi::PyObject, is_list: bool, idx: isize) -> *mut pyo3::ffi::PyObject {
    if is_list {
        pyo3::ffi::PyList_GetItem(obj, idx)
    } else {
        pyo3::ffi::PyTuple_GetItem(obj, idx)
    }
}

/// Zero-allocation abi3-safe Rust twin of `check_drc._point_to_polys_distance` (Wave 54).
/// Walks exact `list`/`tuple` polygon sequences directly via CPython FFI,
/// returning `None` to fall back to Python for exotic iterables, oversized ints, or non-numeric types.
#[pyfunction]
fn point_to_polys_distance_rs(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    polys: &Bound<'_, PyAny>,
) -> PyResult<Option<f64>> {
    let Some(x) = py_extract_exact_f64_ptr(x.as_ptr()) else { return Ok(None); };
    let Some(y) = py_extract_exact_f64_ptr(y.as_ptr()) else { return Ok(None); };
    let mut best_sq = f64::INFINITY;
    unsafe {
        let p_ptr = polys.as_ptr();
        let Some((p_is_list, p_len)) = py_seq_kind_len(p_ptr) else { return Ok(None); };
        for pi in 0..p_len {
            let poly_obj = py_seq_get(p_ptr, p_is_list, pi);
            let Some((v_is_list, n)) = py_seq_kind_len(poly_obj) else { return Ok(None); };
            if n == 0 {
                continue;
            }
            let mut inside = false;
            let Some((mut xj, mut yj)) = py_extract_xy_fast(py_seq_get(poly_obj, v_is_list, n - 1)) else {
                return Ok(None);
            };
            for i in 0..n {
                let Some((xi, yi)) = py_extract_xy_fast(py_seq_get(poly_obj, v_is_list, i)) else {
                    return Ok(None);
                };
                if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
                    inside = !inside;
                }
                let dx = xi - xj;
                let dy = yi - yj;
                let l2 = dx * dx + dy * dy;
                let (px_e, py_e) = if l2 < 1e-10 {
                    (xj, yj)
                } else {
                    let t = ((x - xj) * dx + (y - yj) * dy) / l2;
                    if t <= 0.0 {
                        (xj, yj)
                    } else if t >= 1.0 || t.is_nan() {
                        (xj + dx, yj + dy)
                    } else {
                        (xj + t * dx, yj + t * dy)
                    }
                };
                let d2 = py_pow2(x - px_e)? + py_pow2(y - py_e)?;
                if d2 < best_sq {
                    best_sq = d2;
                }
                xj = xi;
                yj = yi;
            }
            if inside {
                return Ok(Some(0.0));
            }
        }
    }
    Ok(Some(best_sq.sqrt()))
}

/// Exact analytical minimum edge distance from a segment to foreign rotated
/// rounded-rect pads on a layer, matching `single_ended_routing._seg_foreign_pad_dist`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x1, y1, x2, y2, net_id, window, nids, cx, cy, hx, hy, cr, rc, rs, ex, ey, plc, base_clearance=None, net_clearances=None))]
fn seg_foreign_pad_min_dist(
    py: Python<'_>,
    x1: &Bound<'_, PyAny>,
    y1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    y2: &Bound<'_, PyAny>,
    net_id: &Bound<'_, PyAny>,
    window: &Bound<'_, PyAny>,
    nids: &Bound<'_, PyAny>,
    cx: &Bound<'_, PyAny>,
    cy: &Bound<'_, PyAny>,
    hx: &Bound<'_, PyAny>,
    hy: &Bound<'_, PyAny>,
    cr: &Bound<'_, PyAny>,
    rc: &Bound<'_, PyAny>,
    rs: &Bound<'_, PyAny>,
    ex: &Bound<'_, PyAny>,
    ey: &Bound<'_, PyAny>,
    plc: &Bound<'_, PyAny>,
    base_clearance: Option<&Bound<'_, PyAny>>,
    net_clearances: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<f64>> {
    let Some(x1) = py_extract_exact_f64_ptr(x1.as_ptr()) else { return Ok(None); };
    let Some(y1) = py_extract_exact_f64_ptr(y1.as_ptr()) else { return Ok(None); };
    let Some(x2) = py_extract_exact_f64_ptr(x2.as_ptr()) else { return Ok(None); };
    let Some(y2) = py_extract_exact_f64_ptr(y2.as_ptr()) else { return Ok(None); };
    let Some(net_id) = py_extract_exact_i64_ptr(net_id.as_ptr()) else { return Ok(None); };
    let Some(window) = py_extract_exact_f64_ptr(window.as_ptr()) else { return Ok(None); };

    let bc_opt: Option<f64> = match base_clearance {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let Some(v) = py_extract_exact_f64_ptr(obj.as_ptr()) else {
                return Ok(None);
            };
            Some(v)
        }
    };
    let nc_dict: Option<&Bound<'_, PyDict>> = match net_clearances {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let Ok(d) = obj.downcast::<PyDict>() else { return Ok(None); };
            Some(d)
        }
    };
    let Some(has_nc_raw) = py_dict_check_exact_nonempty(nc_dict) else {
        return Ok(None);
    };
    let has_nc = has_nc_raw && bc_opt.is_some();

    let mut hits: Vec<(i64, f64, f64)> = Vec::new();
    let mut best = f64::INFINITY;
    let mut any_hit = false;
    let mut saw_nan = false;

    {
        let Some(nids_ro) = try_aligned_c_1d::<i64>(nids, b'i') else { return Ok(None); };
        let Some(cx_ro) = try_aligned_c_1d::<f64>(cx, b'f') else { return Ok(None); };
        let Some(cy_ro) = try_aligned_c_1d::<f64>(cy, b'f') else { return Ok(None); };
        let Some(hx_ro) = try_aligned_c_1d::<f64>(hx, b'f') else { return Ok(None); };
        let Some(hy_ro) = try_aligned_c_1d::<f64>(hy, b'f') else { return Ok(None); };
        let Some(cr_ro) = try_aligned_c_1d::<f64>(cr, b'f') else { return Ok(None); };
        let Some(rc_ro) = try_aligned_c_1d::<f64>(rc, b'f') else { return Ok(None); };
        let Some(rs_ro) = try_aligned_c_1d::<f64>(rs, b'f') else { return Ok(None); };
        let Some(ex_ro) = try_aligned_c_1d::<f64>(ex, b'f') else { return Ok(None); };
        let Some(ey_ro) = try_aligned_c_1d::<f64>(ey, b'f') else { return Ok(None); };
        let Some(plc_ro) = try_aligned_c_1d::<f64>(plc, b'f') else { return Ok(None); };

        let nid_s = nids_ro.as_slice().unwrap();
        let cx_s = cx_ro.as_slice().unwrap();
        let cy_s = cy_ro.as_slice().unwrap();
        let hx_s = hx_ro.as_slice().unwrap();
        let hy_s = hy_ro.as_slice().unwrap();
        let cr_s = cr_ro.as_slice().unwrap();
        let rc_s = rc_ro.as_slice().unwrap();
        let rs_s = rs_ro.as_slice().unwrap();
        let ex_s = ex_ro.as_slice().unwrap();
        let ey_s = ey_ro.as_slice().unwrap();
        let plc_s = plc_ro.as_slice().unwrap();
        let n = nid_s.len();
        if cx_s.len() != n || cy_s.len() != n || hx_s.len() != n || hy_s.len() != n
            || cr_s.len() != n || rc_s.len() != n || rs_s.len() != n
            || ex_s.len() != n || ey_s.len() != n || plc_s.len() != n
        {
            return Err(pyo3::exceptions::PyValueError::new_err("array length mismatch"));
        }
        if n == 0 {
            return Ok(Some(1e9));
        }

        let sminx = x1.min(x2) - window;
        let smaxx = x1.max(x2) + window;
        let sminy = y1.min(y2) - window;
        let smaxy = y1.max(y2) + window;

        for i in 0..n {
            let f_nid = nid_s[i];
            if f_nid == net_id {
                continue;
            }
            if !(cx_s[i] + ex_s[i] >= sminx
                && cx_s[i] - ex_s[i] <= smaxx
                && cy_s[i] + ey_s[i] >= sminy
                && cy_s[i] - ey_s[i] <= smaxy)
            {
                continue;
            }
            any_hit = true;
            let ihx = (hx_s[i] - cr_s[i]).max(0.0);
            let ihy = (hy_s[i] - cr_s[i]).max(0.0);
            let mut d = clearance_index::seg_to_rounded_rect_dist(
                x1, y1, x2, y2,
                cx_s[i], cy_s[i], ihx, ihy, cr_s[i], rc_s[i], rs_s[i],
            );
            if has_nc {
                hits.push((f_nid, d, plc_s[i]));
            } else {
                if let Some(bc) = bc_opt {
                    d -= py_max_f64(plc_s[i] - bc, 0.0);
                }
                if d.is_nan() {
                    saw_nan = true;
                    break;
                }
                if d < best {
                    best = d;
                }
            }
        }
    }

    if !any_hit {
        return Ok(Some(1e9));
    }
    if !has_nc {
        return Ok(Some(if saw_nan { f64::NAN } else { best }));
    }

    if !unsafe { py_dict_all_keys_exact_num(nc_dict.unwrap().as_ptr()) } {
        return Ok(None);
    }

    let bc = bc_opt.unwrap();
    for (f_nid, raw_d, plc_i) in hits {
        let Some(nv) = py_dict_lookup_i64_f64_exact(py, nc_dict, f_nid, bc)? else {
            return Ok(None);
        };
        let nc_exc = py_max_f64(0.0, nv - bc);
        let ex_c = py_max_f64(py_max_f64(plc_i - bc, 0.0), nc_exc);
        let d = raw_d - ex_c;
        if d.is_nan() {
            saw_nan = true;
        } else if !saw_nan && d < best {
            best = d;
        }
    }
    Ok(Some(if saw_nan { f64::NAN } else { best }))
}


/// Exact vertical span generator `(gx, gy_lo, gy_hi)` for
/// `obstacle_map.py::block_via_cells_near_drills` (checked i64 arithmetic,
/// handles `required_dist < tie_eps` identically to Python `(required_dist - tie_eps)**2`).
#[pyfunction]
fn drill_via_spans<'py>(
    py: Python<'py>,
    drill_holes: Vec<(f64, f64, f64)>,
    via_drill: f64,
    hole_to_hole_clearance: f64,
    grid_step: f64,
    tie_eps: f64,
) -> PyResult<Bound<'py, numpy::PyArray2<i32>>> {
    if !(via_drill.is_finite()
        && hole_to_hole_clearance.is_finite()
        && grid_step.is_finite()
        && tie_eps.is_finite())
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "drill_via_spans: non-finite scalar parameter",
        ));
    }
    if !(hole_to_hole_clearance > 0.0) || !(grid_step > 0.0) || !(1.0 / grid_step).is_finite() || drill_holes.is_empty() {
        let arr = numpy::ndarray::Array2::<i32>::zeros((0, 3));
        return Ok(numpy::IntoPyArray::into_pyarray(arr, py));
    }
    let inv_step = 1.0 / grid_step;
    let mut rows: Vec<[i32; 3]> = Vec::with_capacity(drill_holes.len() * 8);
    for (hx, hy, drill_dia) in drill_holes {
        if !(hx.is_finite() && hy.is_finite() && drill_dia.is_finite()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "drill_via_spans: non-finite drill hole coordinate or diameter",
            ));
        }
        let required_dist = drill_dia * 0.5 + via_drill * 0.5 + hole_to_hole_clearance;
        let r_eff = required_dist - tie_eps;
        let req_sq = r_eff * r_eff;
        if !(req_sq > 0.0) {
            continue;
        }
        // Exact `* inv_step` matching `GridCoord.to_grid` and `to_grid_dist_safe`.
        let gx_f = (hx * inv_step).round_ties_even();
        let gy_f = (hy * inv_step).round_ties_even();
        let expand_f = (required_dist * inv_step).ceil() + 1.0;
        if !(gx_f.is_finite()
            && gy_f.is_finite()
            && gx_f >= (i32::MIN as f64)
            && gx_f <= (i32::MAX as f64)
            && gy_f >= (i32::MIN as f64)
            && gy_f <= (i32::MAX as f64)
            && expand_f.is_finite()
            && expand_f >= 0.0
            && expand_f <= 100_000.0)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "drill_via_spans: drill coordinate or expand radius out of bounds",
            ));
        }
        let gx = gx_f as i64;
        let gy = gy_f as i64;
        let expand = expand_f as i64;
        let ex_lo = gx - expand;
        let ex_hi = gx + expand;
        let ey_lo = gy - expand;
        let ey_hi = gy + expand;
        if ex_lo < (i32::MIN as i64)
            || ex_hi > (i32::MAX as i64)
            || ey_lo < (i32::MIN as i64)
            || ey_hi > (i32::MAX as i64)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "drill_via_spans: output span coordinates overflow i32",
            ));
        }
        for ex in ex_lo..=ex_hi {
            let dx = (ex as f64) * grid_step - hx;
            let rem = req_sq - dx * dx;
            if !(rem > 0.0) {
                continue;
            }
            let half = rem.sqrt() * inv_step;
            let fy = hy * inv_step;
            let y0_f = ((fy - half).floor() - 1.0).clamp(ey_lo as f64, ey_hi as f64);
            let y1_f = ((fy + half).ceil() + 1.0).clamp(ey_lo as f64, ey_hi as f64);
            let mut y0 = y0_f as i64;
            let mut y1 = y1_f as i64;
            while y0 <= y1 {
                let dy = (y0 as f64) * grid_step - hy;
                if dx * dx + dy * dy < req_sq {
                    break;
                }
                y0 += 1;
            }
            while y1 >= y0 {
                let dy = (y1 as f64) * grid_step - hy;
                if dx * dx + dy * dy < req_sq {
                    break;
                }
                y1 -= 1;
            }
            if y0 <= y1 {
                // Expand outward in case rounding shifted the initial bracket
                while y0 > ey_lo {
                    let dy = ((y0 - 1) as f64) * grid_step - hy;
                    if dx * dx + dy * dy < req_sq {
                        y0 -= 1;
                    } else {
                        break;
                    }
                }
                while y1 < ey_hi {
                    let dy = ((y1 + 1) as f64) * grid_step - hy;
                    if dx * dx + dy * dy < req_sq {
                        y1 += 1;
                    } else {
                        break;
                    }
                }
                rows.push([ex as i32, y0 as i32, y1 as i32]);
            }
        }
    }
    let m = rows.len();
    let mut flat = Vec::with_capacity(m * 3);
    for r in rows {
        flat.extend_from_slice(&r);
    }
    let arr = numpy::ndarray::Array2::from_shape_vec((m, 3), flat)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(numpy::IntoPyArray::into_pyarray(arr, py))
}

/// Python module

/// Exact Rust twin of `plane_blocker_detection.py:find_route_blocker_from_frontier`
/// cell-counting loop. Filters `blocked_cells` to layer 0, deduplicates them into a
/// compact flat bitset (or FxHashSet for huge bboxes), and scans `segs` and `vias`
/// directly in list order with bbox culling and exact `GridCoord.to_grid` /
/// `to_grid_dist` / `walk_line` semantics. Returns `Ok(None)` if any segment or via
/// has a non-numeric field so Python falls back cleanly.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn find_route_blocker_from_frontier_rs(
    py: Python<'_>,
    blocked_cells: &Bound<'_, PyAny>,
    segs: &Bound<'_, PyAny>,
    vias: &Bound<'_, PyAny>,
    exclude_net_id: i64,
    grid_step: f64,
    default_track_width: f64,
    clearance: f64,
    default_via_size: f64,
) -> PyResult<Option<Vec<(i64, usize, u8, usize)>>> {
    if grid_step <= 0.0
        || !grid_step.is_finite()
        || !default_track_width.is_finite()
        || !clearance.is_finite()
        || !default_via_size.is_finite()
    {
        return Ok(None);
    }
    let inv_step = 1.0 / grid_step;
    if !inv_step.is_finite() {
        return Ok(None);
    }
    let routing_half = default_track_width * 0.5;
    const MAX_COORD_F64: f64 = 1e14;

    // Collect deduplicated layer-0 blocked cells + tight bbox (i64 to avoid any overflow)
    let mut l0_cells: rustc_hash::FxHashSet<(i64, i64)> = rustc_hash::FxHashSet::default();
    let mut bb_min_x = i64::MAX;
    let mut bb_max_x = i64::MIN;
    let mut bb_min_y = i64::MAX;
    let mut bb_max_y = i64::MIN;
    for item_res in blocked_cells.try_iter()? {
        let item = item_res?;
        let (gx, gy, layer): (i64, i64, i64) = match item.extract() {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        if layer != 0 {
            continue;
        }
        if gx.unsigned_abs() > 1_000_000_000_000u64 || gy.unsigned_abs() > 1_000_000_000_000u64 {
            return Ok(None);
        }
        if l0_cells.insert((gx, gy)) {
            if gx < bb_min_x { bb_min_x = gx; }
            if gx > bb_max_x { bb_max_x = gx; }
            if gy < bb_min_y { bb_min_y = gy; }
            if gy > bb_max_y { bb_max_y = gy; }
        }
    }
    if l0_cells.is_empty() {
        return Ok(Some(Vec::new()));
    }

    // Flat bitset when bbox is <= 262,144 cells (~32 KB, fits in L1 cache!)
    let span_x = (bb_max_x as i128) - (bb_min_x as i128) + 1;
    let span_y = (bb_max_y as i128) - (bb_min_y as i128) + 1;
    let flat_bits: Option<(Vec<u64>, usize)> = if span_x > 0 && span_y > 0 && span_x <= 262_144 && span_y <= 262_144 {
        let area = (span_x as usize).saturating_mul(span_y as usize);
        if area <= 262_144 {
            let words = (area + 63) >> 6;
            let mut bits = vec![0u64; words];
            let sx_u = span_x as usize;
            for &(gx, gy) in &l0_cells {
                let idx = ((gy - bb_min_y) as usize) * sx_u + ((gx - bb_min_x) as usize);
                bits[idx >> 6] |= 1u64 << (idx & 63);
            }
            Some((bits, sx_u))
        } else {
            None
        }
    } else {
        None
    };

    #[inline]
    fn cell_blocked(
        gx: i64,
        gy: i64,
        bb_min_x: i64,
        bb_min_y: i64,
        flat_bits: &Option<(Vec<u64>, usize)>,
        l0_cells: &rustc_hash::FxHashSet<(i64, i64)>,
    ) -> bool {
        if let Some((ref bits, sx_u)) = flat_bits {
            let idx = ((gy - bb_min_y) as usize) * sx_u + ((gx - bb_min_x) as usize);
            ((bits[idx >> 6] >> (idx & 63)) & 1) != 0
        } else {
            l0_cells.contains(&(gx, gy))
        }
    }

    #[inline]
    unsafe fn get_exact_i64_attr_pbd(
        py: Python<'_>,
        obj: *mut pyo3::ffi::PyObject,
        attr: *mut pyo3::ffi::PyObject,
    ) -> PyResult<Option<i64>> {
        let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
        if v.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            return Err(PyErr::fetch(py));
        }
        if pyo3::ffi::PyLong_CheckExact(v) != 0 {
            let mut ov: std::os::raw::c_int = 0;
            let iv = pyo3::ffi::PyLong_AsLongLongAndOverflow(v, &mut ov);
            pyo3::ffi::Py_DECREF(v);
            if ov == 0 && !(iv == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
                return Ok(Some(iv));
            }
            pyo3::ffi::PyErr_Clear();
            return Ok(None);
        }
        pyo3::ffi::Py_DECREF(v);
        Ok(None)
    }

    #[inline]
    unsafe fn get_f64_attr_req(
        py: Python<'_>,
        obj: *mut pyo3::ffi::PyObject,
        attr: *mut pyo3::ffi::PyObject,
    ) -> PyResult<Option<f64>> {
        let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
        if v.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            return Err(PyErr::fetch(py));
        }
        let res = if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
            let f = pyo3::ffi::PyFloat_AsDouble(v);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::Py_DECREF(v);
                return Err(PyErr::fetch(py));
            }
            Some(f)
        } else if pyo3::ffi::PyLong_CheckExact(v) != 0 {
            let f = pyo3::ffi::PyLong_AsDouble(v);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                None
            } else {
                Some(f)
            }
        } else {
            None
        };
        pyo3::ffi::Py_DECREF(v);
        Ok(res)
    }

    #[inline]
    unsafe fn get_f64_attr_opt_pos(
        py: Python<'_>,
        obj: *mut pyo3::ffi::PyObject,
        attr: *mut pyo3::ffi::PyObject,
        fallback: f64,
    ) -> PyResult<Option<f64>> {
        let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
        if v.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(Some(fallback));
            }
            return Err(PyErr::fetch(py));
        }
        if v == pyo3::ffi::Py_None() {
            pyo3::ffi::Py_DECREF(v);
            return Ok(Some(fallback));
        }
        let res = if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
            let f = pyo3::ffi::PyFloat_AsDouble(v);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::Py_DECREF(v);
                return Err(PyErr::fetch(py));
            }
            Some(if f > 0.0 { f } else { fallback })
        } else if pyo3::ffi::PyLong_CheckExact(v) != 0 {
            let f = pyo3::ffi::PyLong_AsDouble(v);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                None
            } else {
                Some(if f > 0.0 { f } else { fallback })
            }
        } else {
            None
        };
        pyo3::ffi::Py_DECREF(v);
        Ok(res)
    }

    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_x = pyo3::intern!(py, "x").as_ptr();
    let k_y = pyo3::intern!(py, "y").as_ptr();
    let k_sz = pyo3::intern!(py, "size").as_ptr();

    // net_id -> (count, first_rank_kind, first_rank_idx)
    let mut net_stats: rustc_hash::FxHashMap<i64, (usize, u8, usize)> =
        rustc_hash::FxHashMap::default();

    let mut process_seg = |sidx: usize, item: *mut pyo3::ffi::PyObject| -> PyResult<bool> {
        unsafe {
            let Some(snid) = get_exact_i64_attr_pbd(py, item, k_nid)? else {
                return Ok(false);
            };
            if snid == exclude_net_id {
                return Ok(true);
            }
            let Some(sx) = get_f64_attr_req(py, item, k_sx)? else { return Ok(false); };
            let Some(sy) = get_f64_attr_req(py, item, k_sy)? else { return Ok(false); };
            let Some(ex) = get_f64_attr_req(py, item, k_ex)? else { return Ok(false); };
            let Some(ey) = get_f64_attr_req(py, item, k_ey)? else { return Ok(false); };
            let Some(w) = get_f64_attr_opt_pos(py, item, k_w, default_track_width)? else {
                return Ok(false);
            };
            if !sx.is_finite() || !sy.is_finite() || !ex.is_finite() || !ey.is_finite() || !w.is_finite() {
                return Ok(false);
            }
            let seg_half = w * 0.5;
            let d_f = (seg_half + clearance + routing_half) * inv_step;
            let gx1_f = (sx * inv_step).round_ties_even();
            let gy1_f = (sy * inv_step).round_ties_even();
            let gx2_f = (ex * inv_step).round_ties_even();
            let gy2_f = (ey * inv_step).round_ties_even();
            if !d_f.is_finite() || d_f.abs() > MAX_COORD_F64
                || !gx1_f.is_finite() || gx1_f.abs() > MAX_COORD_F64
                || !gy1_f.is_finite() || gy1_f.abs() > MAX_COORD_F64
                || !gx2_f.is_finite() || gx2_f.abs() > MAX_COORD_F64
                || !gy2_f.is_finite() || gy2_f.abs() > MAX_COORD_F64
            {
                return Ok(false);
            }
            let dist_grid = d_f as i64;
            let exp = dist_grid.max(1);
            let gx1 = gx1_f as i64;
            let gy1 = gy1_f as i64;
            let gx2 = gx2_f as i64;
            let gy2 = gy2_f as i64;
            if gx1.max(gx2) + exp < bb_min_x
                || gx1.min(gx2) - exp > bb_max_x
                || gy1.max(gy2) + exp < bb_min_y
                || gy1.min(gy2) - exp > bb_max_y
            {
                return Ok(true);
            }
            // Exact Bresenham walk_line from bresenham_utils.py
            let dx = (gx2 - gx1).abs();
            let dy = (gy2 - gy1).abs();
            let step_x = if gx1 < gx2 { 1 } else { -1 };
            let step_y = if gy1 < gy2 { 1 } else { -1 };
            let mut err = dx - dy;
            let mut gx = gx1;
            let mut gy = gy1;
            let mut count: usize = 0;
            loop {
                let x_lo = (gx - exp).max(bb_min_x);
                let x_hi = (gx + exp).min(bb_max_x);
                let y_lo = (gy - exp).max(bb_min_y);
                let y_hi = (gy + exp).min(bb_max_y);
                if x_lo <= x_hi && y_lo <= y_hi {
                    for cy in y_lo..=y_hi {
                        for cx in x_lo..=x_hi {
                            if cell_blocked(cx, cy, bb_min_x, bb_min_y, &flat_bits, &l0_cells) {
                                count += 1;
                            }
                        }
                    }
                }
                if gx == gx2 && gy == gy2 {
                    break;
                }
                let e2 = 2 * err;
                if e2 > -dy {
                    err -= dy;
                    gx += step_x;
                }
                if e2 < dx {
                    err += dx;
                    gy += step_y;
                }
            }
            if count > 0 {
                net_stats
                    .entry(snid)
                    .and_modify(|e| e.0 += count)
                    .or_insert((count, 0u8, sidx));
            }
            Ok(true)
        }
    };

    if let Ok(seg_list) = segs.downcast::<PyList>() {
        let lp = seg_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                if !process_seg(i as usize, item_ref.as_ptr())? {
                    return Ok(None);
                }
            }
        }
    } else {
        for (i, item_res) in segs.try_iter()?.enumerate() {
            let item = item_res?;
            if !process_seg(i, item.as_ptr())? {
                return Ok(None);
            }
        }
    }

    let mut process_via = |vidx: usize, item: *mut pyo3::ffi::PyObject| -> PyResult<bool> {
        unsafe {
            let Some(vnid) = get_exact_i64_attr_pbd(py, item, k_nid)? else {
                return Ok(false);
            };
            if vnid == exclude_net_id {
                return Ok(true);
            }
            let Some(vx) = get_f64_attr_req(py, item, k_x)? else { return Ok(false); };
            let Some(vy) = get_f64_attr_req(py, item, k_y)? else { return Ok(false); };
            let Some(vsz) = get_f64_attr_opt_pos(py, item, k_sz, default_via_size)? else {
                return Ok(false);
            };
            if !vx.is_finite() || !vy.is_finite() || !vsz.is_finite() {
                return Ok(false);
            }
            let via_r = vsz * 0.5;
            let d_f = (via_r + routing_half + clearance) * inv_step;
            let gx_f = (vx * inv_step).round_ties_even();
            let gy_f = (vy * inv_step).round_ties_even();
            if !d_f.is_finite() || d_f.abs() > MAX_COORD_F64
                || !gx_f.is_finite() || gx_f.abs() > MAX_COORD_F64
                || !gy_f.is_finite() || gy_f.abs() > MAX_COORD_F64
            {
                return Ok(false);
            }
            let dist_grid = d_f as i64;
            let exp = dist_grid.max(1);
            let gx = gx_f as i64;
            let gy = gy_f as i64;
            if gx + exp < bb_min_x
                || gx - exp > bb_max_x
                || gy + exp < bb_min_y
                || gy - exp > bb_max_y
            {
                return Ok(true);
            }
            let exp_sq = (exp as i128) * (exp as i128);
            let x_lo = (gx - exp).max(bb_min_x);
            let x_hi = (gx + exp).min(bb_max_x);
            let y_lo = (gy - exp).max(bb_min_y);
            let y_hi = (gy + exp).min(bb_max_y);
            let mut count: usize = 0;
            for cy in y_lo..=y_hi {
                let dey = (cy - gy) as i128;
                let dey_sq = dey * dey;
                for cx in x_lo..=x_hi {
                    let dex = (cx - gx) as i128;
                    if dex * dex + dey_sq <= exp_sq
                        && cell_blocked(cx, cy, bb_min_x, bb_min_y, &flat_bits, &l0_cells)
                    {
                        count += 1;
                    }
                }
            }
            if count > 0 {
                net_stats
                    .entry(vnid)
                    .and_modify(|e| e.0 += count)
                    .or_insert((count, 1u8, vidx));
            }
            Ok(true)
        }
    };

    if let Ok(via_list) = vias.downcast::<PyList>() {
        let lp = via_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                if !process_via(i as usize, item_ref.as_ptr())? {
                    return Ok(None);
                }
            }
        }
    } else {
        for (i, item_res) in vias.try_iter()?.enumerate() {
            let item = item_res?;
            if !process_via(i, item.as_ptr())? {
                return Ok(None);
            }
        }
    }

    let out: Vec<(i64, usize, u8, usize)> = net_stats
        .into_iter()
        .map(|(nid, (cnt, kind, idx))| (nid, cnt, kind, idx))
        .collect();
    Ok(Some(out))
}

/// Fast Rust structural digest of `pads_by_net` restricted to `net_ids` for
/// `pairwise_clearances.py` (`_get_domain_static_geom` and `_domain_copper_sig`).
/// Mixes sorted net IDs and every pad's `(global_x, global_y, size_x, size_y,
/// drill, pad_type, layers)` using exact structural hashing so any in-place
/// mutation (e.g. `pad.drill = 0.8`) invalidates the digest immediately.
#[pyfunction]
fn fast_domain_pad_digest(
    py: Python<'_>,
    pads_by_net: &Bound<'_, PyAny>,
    net_ids: &Bound<'_, PyAny>,
) -> PyResult<Option<(u64, u64, usize)>> {
    let Ok(pdict) = pads_by_net.downcast::<pyo3::types::PyDict>() else {
        return Ok(None);
    };
    let mut nids: Vec<i64> = Vec::new();
    for nid_res in net_ids.try_iter()? {
        let nid_obj = nid_res?;
        let Ok(nid) = nid_obj.extract::<i64>() else {
            return Ok(None);
        };
        nids.push(nid);
    }
    nids.sort_unstable();
    nids.dedup();

    let k_gx = pyo3::intern!(py, "global_x").as_ptr();
    let k_gy = pyo3::intern!(py, "global_y").as_ptr();
    let k_sx = pyo3::intern!(py, "size_x").as_ptr();
    let k_sy = pyo3::intern!(py, "size_y").as_ptr();
    let k_dr = pyo3::intern!(py, "drill").as_ptr();
    let k_pt = pyo3::intern!(py, "pad_type").as_ptr();
    let k_ls = pyo3::intern!(py, "layers").as_ptr();

    let mut h1: u64 = 0x517C_C1B7_2722_0A95;
    let mut h2: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut total_pads: usize = 0;

    for nid in nids {
        let Some(pads_any) = pdict.get_item(nid)? else {
            continue;
        };
        let Ok(pad_list) = pads_any.downcast::<PyList>() else {
            return Ok(None);
        };
        let lp = pad_list.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(lp);
            if n == 0 {
                continue;
            }
            mix128(&mut h1, &mut h2, nid as u64);
            mix128(&mut h1, &mut h2, n as u64);
            total_pads += n as usize;
            for i in 0..n {
                let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                    return Err(PyErr::fetch(py));
                };
                let p = item_ref.as_ptr();
                if !mix_f64_attr(py, p, k_gx, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_gy, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_sx, &mut h1, &mut h2)? { return Ok(None); }
                if !mix_f64_attr(py, p, k_sy, &mut h1, &mut h2)? { return Ok(None); }
                // drill: default 0.0 if missing (matches getattr(p, 'drill', 0.0))
                let v_dr = pyo3::ffi::PyObject_GetAttr(p, k_dr);
                if v_dr.is_null() {
                    if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                        pyo3::ffi::PyErr_Clear();
                        mix128(&mut h1, &mut h2, 0x7001_0003);
                        mix128(&mut h1, &mut h2, canon_f64_bits(0.0));
                    } else {
                        return Err(PyErr::fetch(py));
                    }
                } else {
                    let ok = mix_pyobj_exact(v_dr, &mut h1, &mut h2, 0);
                    pyo3::ffi::Py_DECREF(v_dr);
                    if !ok { return Ok(None); }
                }
                // pad_type: default "" if missing (matches getattr(p, 'pad_type', ''))
                let v_pt = pyo3::ffi::PyObject_GetAttr(p, k_pt);
                if v_pt.is_null() {
                    if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                        pyo3::ffi::PyErr_Clear();
                        if !mix_exact_unicode_bytes(pyo3::intern!(py, "").as_ptr(), &mut h1, &mut h2) {
                            return Ok(None);
                        }
                    } else {
                        return Err(PyErr::fetch(py));
                    }
                } else {
                    let ok = mix_pyobj_exact(v_pt, &mut h1, &mut h2, 0);
                    pyo3::ffi::Py_DECREF(v_pt);
                    if !ok { return Ok(None); }
                }
                // layers: required attribute (Python does tuple(p.layers or ()));
                // return None on missing so Python preserves exact AttributeError semantics.
                let v_ls = pyo3::ffi::PyObject_GetAttr(p, k_ls);
                if v_ls.is_null() {
                    if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                        pyo3::ffi::PyErr_Clear();
                        return Ok(None);
                    }
                    return Err(PyErr::fetch(py));
                } else {
                    let ok = mix_pyobj_exact(v_ls, &mut h1, &mut h2, 0);
                    pyo3::ffi::Py_DECREF(v_ls);
                    if !ok { return Ok(None); }
                }
            }
        }
    }

    Ok(Some((h1, h2, total_pads)))
}

/// Recursive 128-bit structural digest for `plane_pad_tap._window_value` cache keys
/// (`_tap_window_key`, `_memo_window_build`, and `obstacle_map` custom-pad fallback).
///
/// Mirrors `_window_value` semantics:
/// - Scalars (`None`, `bool`, exact `int` within i64, `float`, `str`, `bytes`)
/// - Sequences (`tuple`, `list`, and `namedtuple` subclasses)
/// - `dict` (insertion-order `(k, v)` pairs, matching `_window_value`)
/// - `set` and `frozenset` (order-independent commutative 128-bit accumulator)
/// - `__dict__`-backed Python instances (non-callable): hashes `Py_TYPE` + all
///   public keys (skipping `_`-prefixed keys EXCEPT `_trapezoid_unrot_bbox`,
///   order-independent across attribute insertion order).
/// Returns `Ok(None)` on callables, big ints, custom non-`__dict__` types, or
/// depth > 24 so Python falls back cleanly to `_window_value`.
unsafe fn is_immutable_scalar_ring(v: *mut pyo3::ffi::PyObject) -> bool {
    if v == pyo3::ffi::Py_None() {
        return true;
    }
    if pyo3::ffi::PyTuple_CheckExact(v) == 0 {
        return false;
    }
    let n = pyo3::ffi::PyTuple_Size(v);
    if n < 0 {
        pyo3::ffi::PyErr_Clear();
        return false;
    }
    for i in 0..n {
        let el = pyo3::ffi::PyTuple_GetItem(v, i);
        if el.is_null() {
            pyo3::ffi::PyErr_Clear();
            return false;
        }
        if pyo3::ffi::PyFloat_CheckExact(el) != 0
            || pyo3::ffi::PyLong_CheckExact(el) != 0
            || pyo3::ffi::PyUnicode_CheckExact(el) != 0
            || pyo3::ffi::PyBool_Check(el) != 0
            || el == pyo3::ffi::Py_None()
        {
            continue;
        }
        if pyo3::ffi::PyTuple_CheckExact(el) != 0 {
            let m = pyo3::ffi::PyTuple_Size(el);
            if m < 0 {
                pyo3::ffi::PyErr_Clear();
                return false;
            }
            for j in 0..m {
                let sub = pyo3::ffi::PyTuple_GetItem(el, j);
                if sub.is_null()
                    || (pyo3::ffi::PyFloat_CheckExact(sub) == 0
                        && pyo3::ffi::PyLong_CheckExact(sub) == 0)
                {
                    return false;
                }
            }
            continue;
        }
        return false;
    }
    true
}

/// Safe recursive structural digest for `plane_pad_tap._window_key`:
/// - Holds owned references (OwnedPyRef) across all recursive calls on tuple/dict/instance
///   entries so reentrant callbacks can never cause use-after-free (H1).
/// - Exact tuples only; tuple/list/dict/set subclasses fall back to Python (M2).
/// - Generic `__dict__` objects: verifies non-mutated exact dict, hashes public fields in
///   exact `PyDict_Next` insertion order, appends `_trapezoid_unrot_bbox` LAST (M1),
///   special-cases `graphic_ring` (M3), and collects encountered type objects into
///   `pinned_types` so dynamic classes stay alive for the cache entry lifetime (M6).
unsafe fn mix_window_value_obj(
    v: *mut pyo3::ffi::PyObject,
    h1: &mut u64,
    h2: &mut u64,
    depth: u16,
    k_dict: *mut pyo3::ffi::PyObject,
    k_trap: *mut pyo3::ffi::PyObject,
    k_gring: *mut pyo3::ffi::PyObject,
    pinned_types: &mut Vec<OwnedPyRef>,
) -> bool {
    // Allow deep left-recursive DRU condition ASTs (depth ~100+) without
    // falling back to Python _window_value, while still rejecting cycles.
    if v.is_null() || depth > 256 {
        return false;
    }
    if v == pyo3::ffi::Py_None() {
        mix128(h1, h2, 0x8101_0001);
        return true;
    }
    if pyo3::ffi::PyBool_Check(v) != 0 {
        mix128(h1, h2, 0x8101_0002);
        mix128(h1, h2, (v == pyo3::ffi::Py_True()) as u64);
        return true;
    }
    if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
        let f = pyo3::ffi::PyFloat_AsDouble(v);
        if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
            pyo3::ffi::PyErr_Clear();
            return false;
        }
        if f.is_nan() {
            return false;
        }
        mix128(h1, h2, 0x8101_0003);
        mix128(h1, h2, canon_f64_bits(f));
        return true;
    }
    if pyo3::ffi::PyLong_CheckExact(v) != 0 {
        let mut overflow: std::os::raw::c_int = 0;
        let iv = pyo3::ffi::PyLong_AsLongLongAndOverflow(v, &mut overflow);
        if overflow == 0 && !(iv == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
            mix128(h1, h2, 0x8101_0004);
            mix128(h1, h2, iv as u64);
            return true;
        }
        pyo3::ffi::PyErr_Clear();
        return false;
    }
    if pyo3::ffi::PyUnicode_CheckExact(v) != 0 {
        mix128(h1, h2, 0x8101_0005);
        return mix_exact_unicode_bytes(v, h1, h2);
    }
    if pyo3::ffi::PyBytes_CheckExact(v) != 0 {
        mix128(h1, h2, 0x8101_0006);
        return mix_exact_bytes(v, h1, h2);
    }
    if pyo3::ffi::PyTuple_CheckExact(v) != 0 {
        let n = pyo3::ffi::PyTuple_Size(v);
        if n < 0 {
            pyo3::ffi::PyErr_Clear();
            return false;
        }
        mix128(h1, h2, 0x8101_0007);
        mix128(h1, h2, n as u64);
        for i in 0..n {
            let el = pyo3::ffi::PyTuple_GetItem(v, i);
            if el.is_null() {
                pyo3::ffi::PyErr_Clear();
                return false;
            }
            // Hold owned reference across recursive call (H1)
            pyo3::ffi::Py_INCREF(el);
            let el_ref = OwnedPyRef(el);
            if !mix_window_value_obj(el_ref.as_ptr(), h1, h2, depth + 1, k_dict, k_trap, k_gring, pinned_types) {
                return false;
            }
        }
        return true;
    }
    if pyo3::ffi::PyList_CheckExact(v) != 0 {
        let n = pyo3::ffi::PyList_Size(v);
        if n < 0 {
            pyo3::ffi::PyErr_Clear();
            return false;
        }
        mix128(h1, h2, 0x8101_0007);
        mix128(h1, h2, n as u64);
        for i in 0..n {
            let Some(el) = OwnedPyRef::borrow_from_list(v, i) else {
                pyo3::ffi::PyErr_Clear();
                return false;
            };
            if !mix_window_value_obj(el.as_ptr(), h1, h2, depth + 1, k_dict, k_trap, k_gring, pinned_types) {
                return false;
            }
        }
        if pyo3::ffi::PyList_Size(v) != n {
            return false;
        }
        return true;
    }
    if pyo3::ffi::PyDict_CheckExact(v) != 0 {
        let n = pyo3::ffi::PyDict_Size(v);
        if n < 0 {
            pyo3::ffi::PyErr_Clear();
            return false;
        }
        mix128(h1, h2, 0x8101_000A);
        mix128(h1, h2, n as u64);
        // Snapshot owned (k, val) pairs before recursing so reentrant callbacks
        // can never invalidate borrowed PyDict_Next pointers (H1).
        let mut entries: Vec<(OwnedPyRef, OwnedPyRef)> = Vec::with_capacity(n as usize);
        let mut pos: pyo3::ffi::Py_ssize_t = 0;
        let mut k: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        let mut val: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        while pyo3::ffi::PyDict_Next(v, &mut pos, &mut k, &mut val) != 0 {
            pyo3::ffi::Py_INCREF(k);
            pyo3::ffi::Py_INCREF(val);
            entries.push((OwnedPyRef(k), OwnedPyRef(val)));
        }
        for (kr, vr) in &entries {
            if !mix_window_value_obj(kr.as_ptr(), h1, h2, depth + 1, k_dict, k_trap, k_gring, pinned_types) {
                return false;
            }
            if !mix_window_value_obj(vr.as_ptr(), h1, h2, depth + 1, k_dict, k_trap, k_gring, pinned_types) {
                return false;
            }
        }
        if pyo3::ffi::PyDict_Size(v) != n {
            return false;
        }
        return true;
    }
    if pyo3::ffi::PyAnySet_CheckExact(v) != 0 {
        let n = pyo3::ffi::PySet_Size(v);
        if n < 0 {
            pyo3::ffi::PyErr_Clear();
            return false;
        }
        mix128(h1, h2, 0x8101_000B);
        mix128(h1, h2, n as u64);
        let iter = pyo3::ffi::PyObject_GetIter(v);
        if iter.is_null() {
            pyo3::ffi::PyErr_Clear();
            return false;
        }
        let mut items: Vec<OwnedPyRef> = Vec::with_capacity(n as usize);
        let mut ok = true;
        loop {
            let item = pyo3::ffi::PyIter_Next(iter);
            if item.is_null() {
                if !pyo3::ffi::PyErr_Occurred().is_null() {
                    pyo3::ffi::PyErr_Clear();
                    ok = false;
                }
                break;
            }
            items.push(OwnedPyRef(item));
        }
        pyo3::ffi::Py_DECREF(iter);
        if !ok {
            return false;
        }
        let mut acc_xor: u64 = 0;
        let mut acc_sum1: u64 = 0;
        let mut acc_sum2: u64 = 0;
        for ir in &items {
            let mut eh1: u64 = 0x243F_6A88_85A3_08D3;
            let mut eh2: u64 = 0x1319_8A2E_0370_7344;
            if !mix_window_value_obj(ir.as_ptr(), &mut eh1, &mut eh2, depth + 1, k_dict, k_trap, k_gring, pinned_types) {
                return false;
            }
            acc_xor ^= eh1;
            acc_sum1 = acc_sum1.wrapping_add(eh2);
            acc_sum2 = acc_sum2.wrapping_add(eh1.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ eh2.rotate_left(17));
        }
        mix128(h1, h2, acc_xor);
        mix128(h1, h2, acc_sum1);
        mix128(h1, h2, acc_sum2);
        return true;
    }
    // Callables, scalar subclasses, and ALL container subclasses (including tuple/namedtuple,
    // OrderedDict, defaultdict, Counter, UserList) fall back cleanly to Python _window_value (M2).
    if pyo3::ffi::PyCallable_Check(v) != 0
        || pyo3::ffi::PyLong_Check(v) != 0
        || pyo3::ffi::PyFloat_Check(v) != 0
        || pyo3::ffi::PyUnicode_Check(v) != 0
        || pyo3::ffi::PyBytes_Check(v) != 0
        || pyo3::ffi::PyTuple_Check(v) != 0
        || pyo3::ffi::PyDict_Check(v) != 0
        || pyo3::ffi::PyList_Check(v) != 0
        || pyo3::ffi::PyAnySet_Check(v) != 0
    {
        return false;
    }
    // Generic __dict__-backed Python instance: hold an owned ref to v while fetching
    // __dict__ and snapshot owned (k, val) entries before recursing (H1).
    pyo3::ffi::Py_INCREF(v);
    let _v_guard = OwnedPyRef(v);
    let dict_ptr = pyo3::ffi::PyObject_GetAttr(v, k_dict);
    if dict_ptr.is_null() {
        pyo3::ffi::PyErr_Clear();
        return false;
    }
    let dict_ref = OwnedPyRef(dict_ptr);
    if pyo3::ffi::PyDict_CheckExact(dict_ref.as_ptr()) == 0 {
        if !pyo3::ffi::PyErr_Occurred().is_null() {
            pyo3::ffi::PyErr_Clear();
        }
        return false;
    }
    let ty_ptr = pyo3::ffi::Py_TYPE(v) as *mut pyo3::ffi::PyObject;
    if !pinned_types.iter().any(|p| p.as_ptr() == ty_ptr) {
        pyo3::ffi::Py_INCREF(ty_ptr);
        pinned_types.push(OwnedPyRef(ty_ptr));
    }
    mix128(h1, h2, 0x8101_000C);
    mix128(h1, h2, ty_ptr as usize as u64);

    let d_len = pyo3::ffi::PyDict_Size(dict_ref.as_ptr());
    if d_len < 0 {
        pyo3::ffi::PyErr_Clear();
        return false;
    }
    let mut pub_entries: Vec<(OwnedPyRef, OwnedPyRef, bool)> = Vec::with_capacity(d_len as usize);
    let mut trap_entry: Option<OwnedPyRef> = None;
    let mut pos: pyo3::ffi::Py_ssize_t = 0;
    let mut k: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
    let mut val: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
    while pyo3::ffi::PyDict_Next(dict_ref.as_ptr(), &mut pos, &mut k, &mut val) != 0 {
        if pyo3::ffi::PyUnicode_CheckExact(k) == 0 {
            return false;
        }
        let klen = pyo3::ffi::PyUnicode_GetLength(k);
        if klen < 0 {
            pyo3::ffi::PyErr_Clear();
            return false;
        }
        if klen > 0 {
            let ch0 = pyo3::ffi::PyUnicode_ReadChar(k, 0);
            if ch0 == u32::MAX && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                return false;
            }
            if ch0 == ('_' as u32) {
                let is_trap = if k == k_trap {
                    true
                } else {
                    let eq = pyo3::ffi::PyObject_RichCompareBool(k, k_trap, pyo3::ffi::Py_EQ);
                    if eq < 0 {
                        pyo3::ffi::PyErr_Clear();
                        return false;
                    }
                    eq == 1
                };
                if is_trap {
                    pyo3::ffi::Py_INCREF(val);
                    trap_entry = Some(OwnedPyRef(val));
                }
                continue;
            }
        }
        // Check graphic_ring special case (M3)
        let is_gring = if k == k_gring {
            true
        } else if klen == 12 {
            let eq = pyo3::ffi::PyObject_RichCompareBool(k, k_gring, pyo3::ffi::Py_EQ);
            if eq < 0 {
                pyo3::ffi::PyErr_Clear();
                return false;
            }
            eq == 1
        } else {
            false
        };
        pyo3::ffi::Py_INCREF(k);
        pyo3::ffi::Py_INCREF(val);
        pub_entries.push((OwnedPyRef(k), OwnedPyRef(val), is_gring));
    }

    // Hash public fields in exact insertion order (M1)
    let total_fields = pub_entries.len() as u64 + if trap_entry.is_some() { 1 } else { 0 };
    mix128(h1, h2, total_fields);
    for (kr, vr, is_gring) in &pub_entries {
        if *is_gring && !is_immutable_scalar_ring(vr.as_ptr()) {
            return false;
        }
        if !mix_exact_unicode_bytes(kr.as_ptr(), h1, h2) {
            return false;
        }
        if !mix_window_value_obj(vr.as_ptr(), h1, h2, depth + 1, k_dict, k_trap, k_gring, pinned_types) {
            return false;
        }
    }
    // Append _trapezoid_unrot_bbox LAST, matching _window_value exactly (M1)
    if let Some(tr) = &trap_entry {
        if !mix_exact_unicode_bytes(k_trap, h1, h2) {
            return false;
        }
        if !mix_window_value_obj(tr.as_ptr(), h1, h2, depth + 1, k_dict, k_trap, k_gring, pinned_types) {
            return false;
        }
    }
    if pyo3::ffi::PyDict_Size(dict_ref.as_ptr()) != d_len {
        return false;
    }
    true
}

#[pyfunction]
fn fast_window_value_digest(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Option<((u64, u64), Vec<Py<PyAny>>)>> {
    let mut h1: u64 = 0x6A09_E667_F3BC_C908;
    let mut h2: u64 = 0xBB67_AE85_84CA_A73B;
    let k_dict = pyo3::intern!(py, "__dict__").as_ptr();
    let k_trap = pyo3::intern!(py, "_trapezoid_unrot_bbox").as_ptr();
    let k_gring = pyo3::intern!(py, "graphic_ring").as_ptr();
    let mut pinned_refs: Vec<OwnedPyRef> = Vec::with_capacity(8);
    let ok = unsafe {
        mix_window_value_obj(
            obj.as_ptr(), &mut h1, &mut h2, 0, k_dict, k_trap, k_gring, &mut pinned_refs,
        )
    };
    if ok {
        let mut pinned_py: Vec<Py<PyAny>> = Vec::with_capacity(pinned_refs.len());
        for r in &pinned_refs {
            unsafe {
                let ptr = r.as_ptr();
                pyo3::ffi::Py_INCREF(ptr);
                pinned_py.push(Py::<PyAny>::from_owned_ptr(py, ptr));
            }
        }
        Ok(Some(((h1, h2), pinned_py)))
    } else {
        Ok(None)
    }
}

/// Fast single-pass Rust scanner for `si_enforce._dynamic_ref_slot_field_pfs` (Wave 26B).
///
/// Uses interned Python layer-string pointers for zero-allocation O(1) layer matching,
/// rejects list subclasses (`PyList_CheckExact`), rejects NaN coords/widths (matching
/// Python tuple `NaN != NaN` rebuild semantics), and verifies append-only prefixes via
/// exact 128-bit running digests.
#[pyfunction]
#[pyo3(signature = (segs, poured_layers, sig_layers, sig_ids, prev_poured_len=None, prev_poured_digest=None, prev_sig_len=None, prev_sig_digest=None))]
#[allow(clippy::too_many_arguments)]
fn scan_ref_slot_delta_rs(
    py: Python<'_>,
    segs: &Bound<'_, PyAny>,
    poured_layers: Vec<String>,
    sig_layers: Vec<String>,
    sig_ids: &Bound<'_, PyAny>,
    prev_poured_len: Option<usize>,
    prev_poured_digest: Option<(u64, u64)>,
    prev_sig_len: Option<usize>,
    prev_sig_digest: Option<(u64, u64)>,
) -> PyResult<Option<(
    usize, (u64, u64), bool, Vec<usize>,
    usize, (u64, u64), bool, Vec<usize>,
)>> {
    // Exact built-in list only so list subclasses with custom __iter__ fall back cleanly (L2)
    if unsafe { pyo3::ffi::PyList_CheckExact(segs.as_ptr()) == 0 } {
        return Ok(None);
    }
    let mut sig_id_set: rustc_hash::FxHashSet<i64> = rustc_hash::FxHashSet::default();
    for item_res in sig_ids.try_iter()? {
        let item = item_res?;
        if unsafe { pyo3::ffi::PyBool_Check(item.as_ptr()) != 0 } {
            return Ok(None);
        }
        let Ok(nid) = item.extract::<i64>() else {
            return Ok(None);
        };
        sig_id_set.insert(nid);
    }

    // Build small interned table of distinct layer names: (Py<PyString>, lh1, lh2, is_poured, is_sig)
    #[inline]
    fn hash_layer_bytes(b: &[u8]) -> (u64, u64) {
        let mut rh1: u64 = 0x517C_C1B7_2722_0A95;
        let mut rh2: u64 = 0x9E37_79B9_7F4A_7C15;
        mix128(&mut rh1, &mut rh2, b.len() as u64);
        let mut chunks = b.chunks_exact(8);
        for ch in &mut chunks {
            mix128(&mut rh1, &mut rh2, u64::from_le_bytes(ch.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            mix128(&mut rh1, &mut rh2, u64::from_le_bytes(tail));
        }
        (rh1, rh2)
    }

    let mut layer_map: rustc_hash::FxHashMap<String, (bool, bool)> = rustc_hash::FxHashMap::default();
    for s in poured_layers {
        layer_map.entry(s).and_modify(|e| e.0 = true).or_insert((true, false));
    }
    for s in sig_layers {
        layer_map.entry(s).and_modify(|e| e.1 = true).or_insert((false, true));
    }
    struct LayerEntry {
        _py_obj: Py<pyo3::types::PyString>,
        ptr: *mut pyo3::ffi::PyObject,
        lh1: u64,
        lh2: u64,
        in_poured: bool,
        in_sig_layer: bool,
    }
    let mut layer_entries: Vec<LayerEntry> = Vec::with_capacity(layer_map.len());
    for (name, (in_p, in_s)) in layer_map {
        let (lh1, lh2) = hash_layer_bytes(name.as_bytes());
        let py_str = pyo3::types::PyString::intern(py, &name).unbind();
        let ptr = py_str.as_ptr();
        layer_entries.push(LayerEntry {
            _py_obj: py_str,
            ptr,
            lh1,
            lh2,
            in_poured: in_p,
            in_sig_layer: in_s,
        });
    }
    let _keep_alive = &layer_entries;

    #[inline]
    unsafe fn mix_f64_non_nan_attr(
        py: Python<'_>,
        obj: *mut pyo3::ffi::PyObject,
        attr: *mut pyo3::ffi::PyObject,
        h1: &mut u64,
        h2: &mut u64,
    ) -> PyResult<bool> {
        let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
        if v.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(false);
            }
            return Err(PyErr::fetch(py));
        }
        let ok = if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
            let f = pyo3::ffi::PyFloat_AsDouble(v);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::Py_DECREF(v);
                return Err(PyErr::fetch(py));
            }
            if f.is_nan() {
                false
            } else {
                mix128(h1, h2, 0x7002_0001);
                mix128(h1, h2, canon_f64_bits(f));
                true
            }
        } else if pyo3::ffi::PyLong_CheckExact(v) != 0 {
            let mut ov: std::os::raw::c_int = 0;
            let iv = pyo3::ffi::PyLong_AsLongLongAndOverflow(v, &mut ov);
            if ov == 0 && !(iv == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
                mix128(h1, h2, 0x7002_0002);
                mix128(h1, h2, iv as u64);
                true
            } else {
                pyo3::ffi::PyErr_Clear();
                false
            }
        } else {
            false
        };
        pyo3::ffi::Py_DECREF(v);
        Ok(ok)
    }

    let k_graphic = pyo3::intern!(py, "graphic").as_ptr();
    let k_layer = pyo3::intern!(py, "layer").as_ptr();
    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();

    let mut ph1: u64 = 0x243F_6A88_85A3_08D3;
    let mut ph2: u64 = 0x1319_8A2E_0370_7344;
    let mut p_count: usize = 0;
    let mut p_prefix_ok = prev_poured_len == Some(0) && prev_poured_digest == Some((ph1, ph2));
    let mut p_all_idxs: Vec<usize> = Vec::new();
    let mut p_tail_idxs: Vec<usize> = Vec::new();
    let p_target = prev_poured_len.unwrap_or(usize::MAX);

    let mut sh1: u64 = 0xA409_3822_299F_31D0;
    let mut sh2: u64 = 0x082E_FA98_EC4E_6C89;
    let mut s_count: usize = 0;
    let mut s_prefix_ok = prev_sig_len == Some(0) && prev_sig_digest == Some((sh1, sh2));
    let mut s_all_idxs: Vec<usize> = Vec::new();
    let mut s_tail_idxs: Vec<usize> = Vec::new();
    let s_target = prev_sig_len.unwrap_or(usize::MAX);

    let lp = segs.as_ptr();
    unsafe {
        let n = pyo3::ffi::PyList_Size(lp);
        for i in 0..n {
            let Some(item_ref) = OwnedPyRef::borrow_from_list(lp, i) else {
                return Err(PyErr::fetch(py));
            };
            let p = item_ref.as_ptr();
            // graphic check: getattr(s, "graphic", False)
            let v_g = pyo3::ffi::PyObject_GetAttr(p, k_graphic);
            if v_g.is_null() {
                if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                    pyo3::ffi::PyErr_Clear();
                } else {
                    return Err(PyErr::fetch(py));
                }
            } else {
                let truthy = pyo3::ffi::PyObject_IsTrue(v_g);
                pyo3::ffi::Py_DECREF(v_g);
                if truthy < 0 {
                    return Err(PyErr::fetch(py));
                }
                if truthy != 0 {
                    continue;
                }
            }
            // Fast pointer-equality layer match against interned layer_entries (zero allocation!)
            let v_l = pyo3::ffi::PyObject_GetAttr(p, k_layer);
            if v_l.is_null() {
                if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                return Err(PyErr::fetch(py));
            }
            if pyo3::ffi::PyUnicode_CheckExact(v_l) == 0 {
                pyo3::ffi::Py_DECREF(v_l);
                return Ok(None);
            }
            let mut matched_idx: Option<usize> = None;
            for (li, le) in _keep_alive.iter().enumerate() {
                if v_l == le.ptr {
                    matched_idx = Some(li);
                    break;
                }
            }
            if matched_idx.is_none() {
                for (li, le) in _keep_alive.iter().enumerate() {
                    let eq = pyo3::ffi::PyObject_RichCompareBool(v_l, le.ptr, pyo3::ffi::Py_EQ);
                    if eq < 0 {
                        pyo3::ffi::PyErr_Clear();
                        pyo3::ffi::Py_DECREF(v_l);
                        return Ok(None);
                    }
                    if eq == 1 {
                        matched_idx = Some(li);
                        break;
                    }
                }
            }
            pyo3::ffi::Py_DECREF(v_l);
            let Some(mli) = matched_idx else {
                continue;
            };
            let le = &_keep_alive[mli];
            let in_poured = le.in_poured;
            let in_sig_layer = le.in_sig_layer;

            // net_id
            let v_nid = pyo3::ffi::PyObject_GetAttr(p, k_nid);
            if v_nid.is_null() {
                if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                    pyo3::ffi::PyErr_Clear();
                    return Ok(None);
                }
                return Err(PyErr::fetch(py));
            }
            if pyo3::ffi::PyLong_CheckExact(v_nid) == 0 {
                pyo3::ffi::Py_DECREF(v_nid);
                return Ok(None);
            }
            let mut ov: std::os::raw::c_int = 0;
            let nid = pyo3::ffi::PyLong_AsLongLongAndOverflow(v_nid, &mut ov);
            pyo3::ffi::Py_DECREF(v_nid);
            if ov != 0 || (nid == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            let in_sig = in_sig_layer && sig_id_set.contains(&nid);
            if !in_poured && !in_sig {
                continue;
            }
            let mut rh1 = le.lh1;
            let mut rh2 = le.lh2;
            mix128(&mut rh1, &mut rh2, nid as u64);
            // Reject NaNs so Python tuple inequality (NaN != NaN) is preserved (M4)
            if !mix_f64_non_nan_attr(py, p, k_sx, &mut rh1, &mut rh2)? { return Ok(None); }
            if !mix_f64_non_nan_attr(py, p, k_sy, &mut rh1, &mut rh2)? { return Ok(None); }
            if !mix_f64_non_nan_attr(py, p, k_ex, &mut rh1, &mut rh2)? { return Ok(None); }
            if !mix_f64_non_nan_attr(py, p, k_ey, &mut rh1, &mut rh2)? { return Ok(None); }
            if !mix_f64_non_nan_attr(py, p, k_w, &mut rh1, &mut rh2)? { return Ok(None); }

            let idx_u = i as usize;
            if in_poured {
                mix128(&mut ph1, &mut ph2, rh1);
                mix128(&mut ph1, &mut ph2, rh2);
                p_count += 1;
                if p_count == p_target && prev_poured_digest == Some((ph1, ph2)) {
                    p_prefix_ok = true;
                } else if p_count > p_target && p_prefix_ok {
                    p_tail_idxs.push(idx_u);
                }
                p_all_idxs.push(idx_u);
            }
            if in_sig {
                mix128(&mut sh1, &mut sh2, rh1);
                mix128(&mut sh1, &mut sh2, rh2);
                s_count += 1;
                if s_count == s_target && prev_sig_digest == Some((sh1, sh2)) {
                    s_prefix_ok = true;
                } else if s_count > s_target && s_prefix_ok {
                    s_tail_idxs.push(idx_u);
                }
                s_all_idxs.push(idx_u);
            }
        }
    }

    let p_out_idxs = if p_prefix_ok { p_tail_idxs } else { p_all_idxs };
    let s_out_idxs = if s_prefix_ok { s_tail_idxs } else { s_all_idxs };
    Ok(Some((
        p_count, (ph1, ph2), p_prefix_ok, p_out_idxs,
        s_count, (sh1, sh2), s_prefix_ok, s_out_idxs,
    )))
}

/// Fast C-API bounding-box prefilter for `rip_up_reroute._saved_route_colliders` (Wave 26C).
///
/// Exact match to Python `rip_up_reroute.py:497-518`: returns `(o_seg_idxs, o_via_idxs,
/// own_via_idxs)`, or `None` on non-exact-list inputs / non-numeric attributes / non-finite
/// bounds so Python falls back cleanly.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn filter_copper_in_box_rs(
    py: Python<'_>,
    segs: &Bound<'_, PyAny>,
    vias: &Bound<'_, PyAny>,
    own_net_ids: &Bound<'_, PyAny>,
    minx: f64,
    maxx: f64,
    miny: f64,
    maxy: f64,
    want_own_drilled_vias: bool,
) -> PyResult<Option<(Vec<usize>, Vec<usize>, Vec<usize>)>> {
    if !minx.is_finite() || !maxx.is_finite() || !miny.is_finite() || !maxy.is_finite() {
        return Ok(None);
    }
    // Exact built-in lists only so list subclasses with custom __iter__ fall back cleanly (L2)
    if unsafe {
        pyo3::ffi::PyList_CheckExact(segs.as_ptr()) == 0
            || pyo3::ffi::PyList_CheckExact(vias.as_ptr()) == 0
    } {
        return Ok(None);
    }
    let mut own_set: rustc_hash::FxHashSet<i64> = rustc_hash::FxHashSet::default();
    for item_res in own_net_ids.try_iter()? {
        let item = item_res?;
        if unsafe { pyo3::ffi::PyBool_Check(item.as_ptr()) != 0 } {
            return Ok(None);
        }
        let Ok(nid) = item.extract::<i64>() else {
            return Ok(None);
        };
        own_set.insert(nid);
    }

    #[inline]
    unsafe fn get_exact_i64_attr_fcb(
        py: Python<'_>,
        obj: *mut pyo3::ffi::PyObject,
        attr: *mut pyo3::ffi::PyObject,
    ) -> PyResult<Option<i64>> {
        let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
        if v.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            return Err(PyErr::fetch(py));
        }
        if pyo3::ffi::PyLong_CheckExact(v) != 0 {
            let mut ov: std::os::raw::c_int = 0;
            let iv = pyo3::ffi::PyLong_AsLongLongAndOverflow(v, &mut ov);
            pyo3::ffi::Py_DECREF(v);
            if ov == 0 && !(iv == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
                return Ok(Some(iv));
            }
            pyo3::ffi::PyErr_Clear();
            return Ok(None);
        }
        pyo3::ffi::Py_DECREF(v);
        Ok(None)
    }

    #[inline]
    unsafe fn get_f64_req_fcb(
        py: Python<'_>,
        obj: *mut pyo3::ffi::PyObject,
        attr: *mut pyo3::ffi::PyObject,
    ) -> PyResult<Option<f64>> {
        let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
        if v.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            return Err(PyErr::fetch(py));
        }
        let res = if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
            let f = pyo3::ffi::PyFloat_AsDouble(v);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::Py_DECREF(v);
                return Err(PyErr::fetch(py));
            }
            Some(f)
        } else if pyo3::ffi::PyLong_CheckExact(v) != 0 {
            let f = pyo3::ffi::PyLong_AsDouble(v);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                None
            } else {
                Some(f)
            }
        } else {
            None
        };
        pyo3::ffi::Py_DECREF(v);
        Ok(res)
    }

    #[inline]
    unsafe fn get_opt_drill_fcb(
        py: Python<'_>,
        obj: *mut pyo3::ffi::PyObject,
        attr: *mut pyo3::ffi::PyObject,
    ) -> PyResult<Option<f64>> {
        let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
        if v.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(Some(0.0));
            }
            return Err(PyErr::fetch(py));
        }
        if v == pyo3::ffi::Py_None() {
            pyo3::ffi::Py_DECREF(v);
            return Ok(Some(0.0));
        }
        let res = if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
            let f = pyo3::ffi::PyFloat_AsDouble(v);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::Py_DECREF(v);
                return Err(PyErr::fetch(py));
            }
            Some(f)
        } else if pyo3::ffi::PyLong_CheckExact(v) != 0 {
            let f = pyo3::ffi::PyLong_AsDouble(v);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                None
            } else {
                Some(f)
            }
        } else {
            None
        };
        pyo3::ffi::Py_DECREF(v);
        Ok(res)
    }

    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_w = pyo3::intern!(py, "width").as_ptr();
    let k_x = pyo3::intern!(py, "x").as_ptr();
    let k_y = pyo3::intern!(py, "y").as_ptr();
    let k_sz = pyo3::intern!(py, "size").as_ptr();
    let k_dr = pyo3::intern!(py, "drill").as_ptr();

    let mut o_seg_idxs: Vec<usize> = Vec::new();
    let slp = segs.as_ptr();
    unsafe {
        let n = pyo3::ffi::PyList_Size(slp);
        for i in 0..n {
            let Some(item_ref) = OwnedPyRef::borrow_from_list(slp, i) else {
                return Err(PyErr::fetch(py));
            };
            let p = item_ref.as_ptr();
            let Some(nid) = get_exact_i64_attr_fcb(py, p, k_nid)? else { return Ok(None); };
            if nid == 0 || own_set.contains(&nid) {
                continue;
            }
            let Some(sx) = get_f64_req_fcb(py, p, k_sx)? else { return Ok(None); };
            let Some(sy) = get_f64_req_fcb(py, p, k_sy)? else { return Ok(None); };
            let Some(ex) = get_f64_req_fcb(py, p, k_ex)? else { return Ok(None); };
            let Some(ey) = get_f64_req_fcb(py, p, k_ey)? else { return Ok(None); };
            let Some(w) = get_f64_req_fcb(py, p, k_w)? else { return Ok(None); };
            if !sx.is_finite() || !sy.is_finite() || !ex.is_finite() || !ey.is_finite() || !w.is_finite() {
                return Ok(None);
            }
            let h = w * 0.5;
            let lo_x = sx.min(ex) - h;
            let hi_x = sx.max(ex) + h;
            let lo_y = sy.min(ey) - h;
            let hi_y = sy.max(ey) + h;
            if !(hi_x < minx || lo_x > maxx || hi_y < miny || lo_y > maxy) {
                o_seg_idxs.push(i as usize);
            }
        }
    }

    let mut o_via_idxs: Vec<usize> = Vec::new();
    let mut own_via_idxs: Vec<usize> = Vec::new();
    let vlp = vias.as_ptr();
    unsafe {
        let n = pyo3::ffi::PyList_Size(vlp);
        for i in 0..n {
            let Some(item_ref) = OwnedPyRef::borrow_from_list(vlp, i) else {
                return Err(PyErr::fetch(py));
            };
            let p = item_ref.as_ptr();
            // Match Python attribute access order: size, drill, x, y, box test, then net_id (L3)
            let Some(vsz) = get_f64_req_fcb(py, p, k_sz)? else { return Ok(None); };
            let Some(vdr) = get_opt_drill_fcb(py, p, k_dr)? else { return Ok(None); };
            let Some(vx) = get_f64_req_fcb(py, p, k_x)? else { return Ok(None); };
            let Some(vy) = get_f64_req_fcb(py, p, k_y)? else { return Ok(None); };
            if !vx.is_finite() || !vy.is_finite() || !vsz.is_finite() || !vdr.is_finite() {
                return Ok(None);
            }
            let h = (vsz * 0.5).max(vdr * 0.5);
            if vx + h < minx || vx - h > maxx || vy + h < miny || vy - h > maxy {
                continue;
            }
            let Some(nid) = get_exact_i64_attr_fcb(py, p, k_nid)? else { return Ok(None); };
            if nid == 0 || own_set.contains(&nid) {
                if want_own_drilled_vias && vdr > 0.0 {
                    own_via_idxs.push(i as usize);
                }
                continue;
            }
            o_via_idxs.push(i as usize);
        }
    }

    Ok(Some((o_seg_idxs, o_via_idxs, own_via_idxs)))
}

/// Fast single-pass Rust kernel for `net_queries.get_chip_pad_positions` (Wave 27B).
///
/// Replaces building `_attach_pts_memo` dicts + NumPy arrays on every `_copper_epoch` bump.
/// Given `(segs, vias, pads_meta)` where `pads_meta` is `[(net_id, px, py, reach_sq), ...]`,
/// scans `segs` and `vias` once in C-API (only inspecting items whose net still has an
/// un-retired chip pad!) and returns a `Vec<bool>` active mask (`true` = pad not yet
/// escaped/retired), or `None` on non-exact-list / non-numeric attrs for clean fallback.
#[pyfunction]
fn chip_active_pads_rs(
    py: Python<'_>,
    segs: &Bound<'_, PyAny>,
    vias: &Bound<'_, PyAny>,
    pads_meta: Vec<(i64, f64, f64, f64)>,
) -> PyResult<Option<Vec<bool>>> {
    if unsafe {
        pyo3::ffi::PyList_CheckExact(segs.as_ptr()) == 0
            || pyo3::ffi::PyList_CheckExact(vias.as_ptr()) == 0
    } {
        return Ok(None);
    }
    let n_pads = pads_meta.len();
    let mut active = vec![true; n_pads];
    if n_pads == 0 {
        return Ok(Some(active));
    }
    let mut by_net: rustc_hash::FxHashMap<i64, Vec<usize>> = rustc_hash::FxHashMap::default();
    let mut rem_by_net: rustc_hash::FxHashMap<i64, usize> = rustc_hash::FxHashMap::default();
    let mut total_rem = 0usize;
    for (idx, &(nid, px, py, rsq)) in pads_meta.iter().enumerate() {
        if !px.is_finite() || !py.is_finite() || !rsq.is_finite() {
            return Ok(None);
        }
        if nid == 0 {
            continue;
        }
        by_net.entry(nid).or_default().push(idx);
        *rem_by_net.entry(nid).or_insert(0) += 1;
        total_rem += 1;
    }
    if total_rem == 0 {
        return Ok(Some(active));
    }

    #[inline]
    unsafe fn get_i64_cap(
        py: Python<'_>,
        obj: *mut pyo3::ffi::PyObject,
        attr: *mut pyo3::ffi::PyObject,
    ) -> PyResult<Option<i64>> {
        let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
        if v.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            return Err(PyErr::fetch(py));
        }
        if pyo3::ffi::PyLong_CheckExact(v) != 0 {
            let mut ov: std::os::raw::c_int = 0;
            let iv = pyo3::ffi::PyLong_AsLongLongAndOverflow(v, &mut ov);
            pyo3::ffi::Py_DECREF(v);
            if ov == 0 && !(iv == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
                return Ok(Some(iv));
            }
            pyo3::ffi::PyErr_Clear();
            return Ok(None);
        }
        pyo3::ffi::Py_DECREF(v);
        Ok(None)
    }

    #[inline]
    unsafe fn get_f64_cap(
        py: Python<'_>,
        obj: *mut pyo3::ffi::PyObject,
        attr: *mut pyo3::ffi::PyObject,
    ) -> PyResult<Option<f64>> {
        let v = pyo3::ffi::PyObject_GetAttr(obj, attr);
        if v.is_null() {
            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                pyo3::ffi::PyErr_Clear();
                return Ok(None);
            }
            return Err(PyErr::fetch(py));
        }
        let res = if pyo3::ffi::PyFloat_CheckExact(v) != 0 {
            let f = pyo3::ffi::PyFloat_AsDouble(v);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::Py_DECREF(v);
                return Err(PyErr::fetch(py));
            }
            if f.is_finite() { Some(f) } else { None }
        } else if pyo3::ffi::PyLong_CheckExact(v) != 0 {
            let f = pyo3::ffi::PyLong_AsDouble(v);
            if f == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
                None
            } else if f.is_finite() {
                Some(f)
            } else {
                None
            }
        } else {
            None
        };
        pyo3::ffi::Py_DECREF(v);
        Ok(res)
    }

    let k_nid = pyo3::intern!(py, "net_id").as_ptr();
    let k_sx = pyo3::intern!(py, "start_x").as_ptr();
    let k_sy = pyo3::intern!(py, "start_y").as_ptr();
    let k_ex = pyo3::intern!(py, "end_x").as_ptr();
    let k_ey = pyo3::intern!(py, "end_y").as_ptr();
    let k_x = pyo3::intern!(py, "x").as_ptr();
    let k_y = pyo3::intern!(py, "y").as_ptr();

    let slp = segs.as_ptr();
    unsafe {
        let n = pyo3::ffi::PyList_Size(slp);
        for i in 0..n {
            if total_rem == 0 {
                break;
            }
            let Some(item_ref) = OwnedPyRef::borrow_from_list(slp, i) else {
                if !pyo3::ffi::PyErr_Occurred().is_null() {
                    return Err(PyErr::fetch(py));
                }
                return Ok(None);
            };
            let p = item_ref.as_ptr();
            let Some(nid) = get_i64_cap(py, p, k_nid)? else { return Ok(None); };
            let Some(rem) = rem_by_net.get_mut(&nid) else {
                continue;
            };
            if *rem == 0 {
                continue;
            }
            let Some(sx) = get_f64_cap(py, p, k_sx)? else { return Ok(None); };
            let Some(sy) = get_f64_cap(py, p, k_sy)? else { return Ok(None); };
            let Some(ex) = get_f64_cap(py, p, k_ex)? else { return Ok(None); };
            let Some(ey) = get_f64_cap(py, p, k_ey)? else { return Ok(None); };
            let pidxs = &by_net[&nid];
            for &pi in pidxs {
                if !active[pi] {
                    continue;
                }
                let (_, px, py_c, rsq) = pads_meta[pi];
                let dx1 = sx - px;
                let dy1 = sy - py_c;
                let dx2 = ex - px;
                let dy2 = ey - py_c;
                if dx1 * dx1 + dy1 * dy1 <= rsq || dx2 * dx2 + dy2 * dy2 <= rsq {
                    active[pi] = false;
                    *rem -= 1;
                    total_rem -= 1;
                }
            }
        }
    }

    if total_rem > 0 {
        let vlp = vias.as_ptr();
        unsafe {
            let n = pyo3::ffi::PyList_Size(vlp);
            for i in 0..n {
                if total_rem == 0 {
                    break;
                }
                let Some(item_ref) = OwnedPyRef::borrow_from_list(vlp, i) else {
                    if !pyo3::ffi::PyErr_Occurred().is_null() {
                        return Err(PyErr::fetch(py));
                    }
                    return Ok(None);
                };
                let p = item_ref.as_ptr();
                let Some(nid) = get_i64_cap(py, p, k_nid)? else { return Ok(None); };
                let Some(rem) = rem_by_net.get_mut(&nid) else {
                    continue;
                };
                if *rem == 0 {
                    continue;
                }
                let Some(vx) = get_f64_cap(py, p, k_x)? else { return Ok(None); };
                let Some(vy) = get_f64_cap(py, p, k_y)? else { return Ok(None); };
                let pidxs = &by_net[&nid];
                for &pi in pidxs {
                    if !active[pi] {
                        continue;
                    }
                    let (_, px, py_c, rsq) = pads_meta[pi];
                    let dx = vx - px;
                    let dy = vy - py_c;
                    if dx * dx + dy * dy <= rsq {
                        active[pi] = false;
                        *rem -= 1;
                        total_rem -= 1;
                    }
                }
            }
        }
    }

    Ok(Some(active))
}

extern "C" {
    fn mi_collect(force: bool);
}

/// Best-effort calling-thread cleanup: releases this thread's Rust TLS span
/// arenas and A* scratch pools and invokes `mi_collect(true)` on the calling
/// thread's mimalloc heap (GitHub #42/#45).
#[pyfunction]
fn clear_thread_local_caches() {
    obstacle_map::clear_obstacle_tls_caches();
    router::clear_router_tls_caches();
    unsafe {
        mi_collect(true);
    }
}

#[pymodule]
fn grid_router(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<GridObstacleMap>()?;
    m.add_class::<obstacle_map::CopperDiffTracker>()?;
    m.add_function(wrap_pyfunction!(obstacle_map::edge_pads_sig_rs, m)?)?;
    m.add_class::<ProximityField>()?;
    m.add_class::<SpatialClearanceIndex>()?;
    m.add_class::<GridRouter>()?;
    m.add_class::<FrontierSearch>()?;
    m.add_class::<PoseRouter>()?;
    m.add_function(wrap_pyfunction!(fast_copper_list_digest, m)?)?;
    m.add_function(wrap_pyfunction!(fast_tap_spatial_digest, m)?)?;
    m.add_function(wrap_pyfunction!(extract_foreign_seg_arrays_rs, m)?)?;
    m.add_function(wrap_pyfunction!(build_tap_seg_buckets_rs, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_window_copper_maps_rs, m)?)?;
    m.add_function(wrap_pyfunction!(build_pfm_copper_grid_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fast_tap_spatial_digest_parts, m)?)?;
    m.add_function(wrap_pyfunction!(fast_pads_by_net_geom_digest, m)?)?;
    m.add("PADS_DIGEST_V2", true)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::points_to_vertical_spans, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::pad_blocked_offsets_rs, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::pad_blocked_spans_rel_rs, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::topology_split_layer_segs_rs, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::topology_cluster_endpoints_rs, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::stamp_thermal_box_obstacles_rs, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::thermal_island_bfs_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fast_copper_geom_digest, m)?)?;
    m.add_function(wrap_pyfunction!(fast_thermal_copper_prefix_digest_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fast_foreign_copper_digest, m)?)?;
    m.add_function(wrap_pyfunction!(fast_domain_copper_digest, m)?)?;
    m.add_function(wrap_pyfunction!(fast_domain_pad_digest, m)?)?;
    m.add_function(wrap_pyfunction!(find_route_blocker_from_frontier_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fast_tap_window_items_digest, m)?)?;
    m.add_function(wrap_pyfunction!(fast_window_value_digest, m)?)?;
    m.add_function(wrap_pyfunction!(scan_ref_slot_delta_rs, m)?)?;
    m.add_function(wrap_pyfunction!(filter_copper_in_box_rs, m)?)?;
    m.add_function(wrap_pyfunction!(chip_active_pads_rs, m)?)?;
    m.add_class::<connectivity::ConnPadPack>()?;
    m.add_function(wrap_pyfunction!(connectivity::fast_net_connectivity, m)?)?;
    m.add_function(wrap_pyfunction!(connectivity::fast_net_connectivity_roots, m)?)?;
    m.add_function(wrap_pyfunction!(connectivity::fast_net_cyclomatic, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::cleanup_cyclomatic, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::fast_net_cycle_rank, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::jog_direction, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::jog_deviations, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::jog_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::jog_pro_candidates_and_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::via_support_seg_hits_rs, m)?)?;
    m.add_class::<cleanup_kernels::JogForeignIndex>()?;
    m.add_class::<cleanup_kernels::ConnGraphFast>()?;
    m.add_class::<cleanup_kernels::CorridorObsFast>()?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::concat_dedup_i32_rows_rs, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::paint_domain_halo_rs, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::paint_domain_halo_or_rs, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::cells_to_vertical_spans_rs, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::concat_cells_to_vertical_spans_rs, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_kernels::mask2d_to_vertical_spans_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::segment_hits_keepout_rings, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::keepout_polygon_vertical_spans_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::keepin_polygon_vertical_spans_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::rasterize_polygon_clear_masks_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::rasterize_cutout_cells_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::board_edge_cell_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::board_edge_blocked_cells_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::board_edge_blocked_spans_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::fragility_rows_from_dist_rs, m)?)?;
    m.add_function(wrap_pyfunction!(router::run_frontier_pair_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::merge_vertical_spans_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::seg_pad_edge_dist_analytic, m)?)?;
    m.add_function(wrap_pyfunction!(connectivity::fast_net_components_rs, m)?)?;
    m.add_function(wrap_pyfunction!(sexpr_fast::find_matching_paren_ascii_unchecked, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::rasterize_slot_field_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::dedup_max_lxyc_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::filter_own_pad_exempt_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::poly_dir_dev_check_rs, m)?)?;
    m.add_function(wrap_pyfunction!(obstacle_map::points_in_poly_batch_rs, m)?)?;
    m.add_class::<underpad::UnderpadAstar>()?;
    m.add_function(wrap_pyfunction!(seg_foreign_seg_min_dist, m)?)?;
    m.add_function(wrap_pyfunction!(seg_foreign_seg_min_dist_pair, m)?)?;
    m.add_function(wrap_pyfunction!(seg_foreign_pad_min_dist, m)?)?;
    m.add_function(wrap_pyfunction!(seg_foreign_via_min_dist, m)?)?;
    m.add_function(wrap_pyfunction!(seg_foreign_hole_min_dist, m)?)?;
    m.add_function(wrap_pyfunction!(segment_to_segment_distance_rs, m)?)?;
    m.add_function(wrap_pyfunction!(point_to_polys_distance_rs, m)?)?;
    m.add_function(wrap_pyfunction!(drill_via_spans, m)?)?;
    m.add_function(wrap_pyfunction!(sexpr_fast::assert_balanced_sexpr_fast, m)?)?;
    m.add_function(wrap_pyfunction!(sexpr_fast::find_matching_paren_ascii_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(sexpr_fast::find_matching_paren_utf32le_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(sexpr_fast::find_matching_paren_str, m)?)?;
    m.add_function(wrap_pyfunction!(sexpr_fast::strip_segments_fast, m)?)?;
    m.add_function(wrap_pyfunction!(sexpr_fast::strip_vias_fast, m)?)?;
    m.add_function(wrap_pyfunction!(identify_blocking_obstacles, m)?)?;
    m.add_function(wrap_pyfunction!(identify_blocking_obstacles_split_rs, m)?)?;
    m.add_function(wrap_pyfunction!(pack_blocking_copper_rs, m)?)?;
    m.add_function(wrap_pyfunction!(clear_thread_local_caches, m)?)?;
    m.add_function(wrap_pyfunction!(lane_search::lane_search, m)?)?;
    m.add_function(wrap_pyfunction!(pair_search::pair_search, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::capsule_spans, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::capsule_cells, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::point_segment_distances, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::poly_keepout_cells, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::component_labels, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::count_crossings_rs, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::compute_mst_edges_rs, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_kernels::polylabel_radius_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::fill_carve_segments, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::fill_carve_rects, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::fill_and_fine, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::fill_dilate_disc, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::fill_near_resample_dilate_and_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::erode_depth_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::points_in_polygon_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::query_zone_components_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::carve_fragility_window_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::fill_spread_labels, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::fill_label_components, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::fill_scanline_inside_rows, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::fill_banded_edge_distance_rows, m)?)?;
    m.add_function(wrap_pyfunction!(fill_kernels::fill_find_round_pinch_bridges, m)?)?;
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
            let excl = range(1, 15);
            let (sc, sp) = identify_blocking_obstacles_split_impl(
                &blocked, &segs, &vias, &pads, Some(excl), e, ve, nl,
            );
            let f_segs: Vec<[i64; 6]> = segs.iter().copied().filter(|r| r[5] != excl).collect();
            let f_vias: Vec<[i64; 3]> = vias.iter().copied().filter(|r| r[2] != excl).collect();
            let f_pads: Vec<[i64; 6]> = pads.iter().copied().filter(|r| r[4] != excl).collect();
            let ref_cu = reference_identify(&blocked, &f_segs, &f_vias, &[], e, ve, nl);
            let ref_pd = reference_identify(&blocked, &[], &[], &f_pads, e, ve, nl);
            assert_eq!(sc, ref_cu, "split copper mismatch on trial {}", trial);
            assert_eq!(sp, ref_pd, "split pads mismatch on trial {}", trial);
        }
    }

    #[test]
    fn bresenham_closed_form_matches_stepwise_and_handles_i64_extremes() {
        let mut seed: u64 = 0x5EED_6565_CAFE_BABE;
        let mut next_i64 = |lo: i64, hi: i64| -> i64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let span = (hi - lo + 1) as u64;
            lo + ((seed >> 33) % span) as i64
        };
        for _ in 0..2000 {
            let x1 = next_i64(-40, 40);
            let y1 = next_i64(-40, 40);
            let x2 = next_i64(-40, 40);
            let y2 = next_i64(-40, 40);
            let e = next_i64(-1, 4);
            let bx = next_i64(-45, 45);
            let by = next_i64(-45, 45);

            let want = if e < 0 {
                false
            } else {
                let dx = (x2 - x1).abs();
                let dy = (y2 - y1).abs();
                let sx = if x1 < x2 { 1 } else { -1 };
                let sy = if y1 < y2 { 1 } else { -1 };
                let mut err = dx - dy;
                let (mut gx, mut gy) = (x1, y1);
                let mut h = false;
                loop {
                    if (gx - bx).abs() <= e && (gy - by).abs() <= e {
                        h = true;
                        break;
                    }
                    if gx == x2 && gy == y2 {
                        break;
                    }
                    let e2 = 2 * err;
                    if e2 > -dy { err -= dy; gx += sx; }
                    if e2 < dx { err += dx; gy += sy; }
                }
                h
            };
            let got = bresenham_segment_hits_point(x1, y1, x2, y2, e, bx, by);
            assert_eq!(got, want, "mismatch seg=({},{})->({},{}) e={} pt=({},{})", x1, y1, x2, y2, e, bx, by);
        }

        // Codex M3: extreme i64::MIN..0 segment must terminate instantly without overflow.
        let blocked_fast = vec![[0, 0, 0], [10, 0, 0]];
        let segs_extreme = vec![[i64::MIN, 0, 0, 0, 0, 7]];
        let (c_fast, p_fast) = identify_blocking_obstacles_split_impl(
            &blocked_fast, &segs_extreme, &[], &[], None, 0, 0, 2,
        );
        assert_eq!(c_fast.get(&7).copied(), Some(1));
        assert!(p_fast.is_empty());

        // Codex M3: i64::MAX neighborhood must never wrap around to i64::MIN.
        let blocked_fb = vec![[i64::MIN, 0, 0], [0, 0, 0]];
        let segs_wrap = vec![[i64::MAX, 0, i64::MAX, 0, 0, 11]];
        let vias_wrap = vec![[i64::MAX, 0, 12]];
        let pads_wrap = vec![[i64::MAX, 0, 2, 2, 13, 1]];
        let (c_fb, p_fb) = identify_blocking_obstacles_split_impl(
            &blocked_fb, &segs_wrap, &vias_wrap, &pads_wrap, None, 2, 2, 2,
        );
        assert!(c_fb.is_empty(), "wrap-around false copper hit: {:?}", c_fb);
        assert!(p_fb.is_empty(), "wrap-around false pad hit: {:?}", p_fb);

        // Deterministic fallback fixtures: guaranteed hits, excluded net, duplicates,
        // negative expansion, out-of-range layer id, and bit 63 set.
        let blocked_det = vec![
            [0, 0, 0],
            [0, 0, 0],
            [5000, 0, 0],
            [5000, 10, 63],
            [2500, 5, -1],
        ];
        let segs_det = vec![
            [0, 0, 5, 0, 0, 1],
            [0, 0, 5, 0, 0, 99],
            [2500, 5, 2500, 5, -1, 2],
        ];
        let vias_det = vec![
            [5000, 0, 3],
            [5000, 0, 99],
        ];
        let pads_det = vec![
            [5000, 10, 1, 1, 4, i64::MIN],
            [5000, 10, 1, 1, 99, i64::MIN],
            [5000, 10, -1, 1, 5, i64::MIN],
        ];
        let (cd, pd) = identify_blocking_obstacles_split_impl(
            &blocked_det, &segs_det, &vias_det, &pads_det, Some(99), 1, 1, 64,
        );
        assert_eq!(cd.get(&1).copied(), Some(1));
        assert_eq!(cd.get(&2).copied(), Some(1));
        assert_eq!(cd.get(&3).copied(), Some(1));
        assert!(!cd.contains_key(&99));
        assert_eq!(pd.get(&4).copied(), Some(1));
        assert!(!pd.contains_key(&5));
        assert!(!pd.contains_key(&99));
    }

    #[test]
    fn wave54_segment_to_segment_distance_parity() {
        // Crossing segments -> exact 0.0
        assert_eq!(segment_to_segment_distance_impl(0.0, 0.0, 2.0, 2.0, 0.0, 2.0, 2.0, 0.0).unwrap(), 0.0);
        // Parallel horizontal segments separated by 1.5
        let d = segment_to_segment_distance_impl(0.0, 0.0, 4.0, 0.0, 1.0, 1.5, 3.0, 1.5).unwrap();
        assert!((d - 1.5).abs() < 1e-12, "expected 1.5, got {}", d);
        // Degenerate zero-length segments
        let d0 = segment_to_segment_distance_impl(1.0, 2.0, 1.0, 2.0, 4.0, 6.0, 4.0, 6.0).unwrap();
        assert!((d0 - 5.0).abs() < 1e-12, "expected 5.0, got {}", d0);
        // NaN propagation
        assert!(segment_to_segment_distance_impl(f64::NAN, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0).unwrap().is_nan());
        // OverflowError on finite 1e200**2
        pyo3::prepare_freethreaded_python();
        assert!(segment_to_segment_distance_impl(1e200, 0.0, 1e200, 0.0, 0.0, 0.0, 0.0, 0.0).is_err());
        // NaN-propagating hole max
        assert!(py_max_f64_nan(0.0, f64::NAN).is_nan());
        assert!(py_max_f64_nan(f64::NAN, 0.0).is_nan());
        assert_eq!(py_max_f64_nan(0.0, 0.5), 0.5);
    }

    #[test]
    fn wave67_clear_tls_caches_and_mi_collect() {
        // Populate router heap pool + obstacle map TLS arena, clear twice, verify reuse.
        {
            let mut h = router::QuaternaryHeap::new();
            h.push(types::OpenEntry { f_score: 10, g_score: 5, counter: 0, node_idx: 0 });
            let _ = h.pop();
            let mut m = obstacle_map::GridObstacleMap::new(2);
            m.add_blocked_via(1, 2);
            assert!(m.is_via_blocked(1, 2));
        }
        clear_thread_local_caches();
        clear_thread_local_caches();
        let mut h2 = router::QuaternaryHeap::new();
        h2.push(types::OpenEntry { f_score: 42, g_score: 7, counter: 1, node_idx: 1 });
        let top = h2.pop().expect("heap pop after clear");
        assert_eq!(top.f_score, 42);
        assert_eq!(top.g_score, 7);
    }
}

//! Fast, bit-exact Rust occupancy grid and A* search for `py_router/bga_fanout/underpad.py`.
//!
//! Preserves exact Python parity:
//! - Exact float64 arithmetic (`1.0` / `1.6` step, `+ 4.0` soft penalty, `ng = cg + step`, `ng + h`).
//! - Exact `(f, x, y, layer)` lexicographical min-heap tie-breaking (matching Python `heapq`).
//! - Exact `_STEPS` neighbor order, strict `<` relaxation, corner-cutting checks,
//!   exit-cell occupancy checks, `heur(cx, cy)` on via transitions, `reach_out` collection,
//!   and lazy memoized `via_ok(x, y, at_center)` callback.
//! - Exact `_disk_spans` and `_capsule_spans` rasterizers for `block_layer`, `block_all`,
//!   `block_segment`, `mark_soft_layer`, plus `seg_clear`, `seg_soft_hits`, and snapshot/restore.
//! - Generation-stamped flat scratch buffers eliminate per-ball allocations.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyByteArray, PyDict};
use rustc_hash::{FxHashMap, FxHashSet};

const STEPS: [(i32, i32); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
];

const NONE_U32: u32 = u32::MAX;
const NO_OWNER: i64 = i64::MIN;

const MAX_UNDERPAD_TOTAL_BYTES: usize = 256 * 1024 * 1024;
const MAX_SEG_SAMPLES: f64 = 10_000_000.0;

#[inline]
fn try_alloc_vec<T: Clone>(len: usize, val: T) -> PyResult<Vec<T>> {
    let mut v: Vec<T> = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        PyMemoryError::new_err(format!("UnderpadAstar: failed to allocate {} elements", len))
    })?;
    v.resize(len, val);
    Ok(v)
}

/// Exact Python `round(v, 9)` parity (including 15.0 / 1e9 exact division and
/// decimal halfway ties).
#[inline]
fn round9(v: f64) -> f64 {
    if !v.is_finite() || v == 0.0 || v.abs() >= 1e16 {
        return v;
    }
    let scaled = v * 1e9;
    // When |scaled| < 4e12, 1 ULP of scaled is <= 2^-10 (~0.001), so staying
    // > 1e-2 away from a half-integer guarantees `scaled.round_ties_even()`
    // picks the exact decimal integer, and dividing exact integer `k` (< 2^53)
    // by exact integer `1e9` produces the correctly-rounded IEEE-754 binary64
    // value matching CPython `round(v, 9)`.
    if scaled.abs() < 4e12 {
        let frac = scaled - scaled.floor();
        if (frac - 0.5).abs() > 1e-2 {
            let r = scaled.round_ties_even() / 1e9;
            return if r == 0.0 { 0.0_f64.copysign(v) } else { r };
        }
    }
    // Exact decimal fallback for halfway ties and huge magnitudes.
    let s = format!("{:.9}", v);
    s.parse::<f64>().unwrap_or_else(|_| scaled.round_ties_even() / 1e9)
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    f: f64,
    x: i32,
    y: i32,
    l: u8,
}

impl PartialEq for HeapEntry {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits()
            && self.x == other.x
            && self.y == other.y
            && self.l == other.l
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| other.x.cmp(&self.x))
            .then_with(|| other.y.cmp(&self.y))
            .then_with(|| other.l.cmp(&self.l))
    }
}

#[inline]
fn left_on(side_code: u8, cx: i32, cy: i32, bx0: i32, by0: i32, bx1: i32, by1: i32) -> bool {
    match side_code {
        1 => cx < bx0,
        2 => cx > bx1,
        3 => cy < by0,
        4 => cy > by1,
        _ => true,
    }
}

#[inline]
fn heur_boundary(ix: i32, iy: i32, bx0: i32, by0: i32, bx1: i32, by1: i32) -> f64 {
    let m = (ix - bx0).min(bx1 - ix).min(iy - by0).min(by1 - iy);
    if m > 0 {
        m as f64
    } else {
        0.0
    }
}

#[inline]
fn eval_h(
    hm: u8,
    ix: i32,
    iy: i32,
    bx0: i32,
    by0: i32,
    bx1: i32,
    by1: i32,
    gx: i32,
    gy: i32,
) -> f64 {
    match hm {
        0 => {
            let ddx = (ix - gx).abs();
            let ddy = (iy - gy).abs();
            1.6 * (ddx.min(ddy) as f64) + ((ddx - ddy).abs() as f64)
        }
        1 => (ix - bx0).max(0) as f64,
        2 => (bx1 - ix).max(0) as f64,
        3 => (iy - by0).max(0) as f64,
        4 => (by1 - iy).max(0) as f64,
        _ => heur_boundary(ix, iy, bx0, by0, bx1, by1),
    }
}

#[pyclass]
pub struct UnderpadAstar {
    nx: usize,
    ny: usize,
    nl: usize,
    ncells: usize,
    x0: f64,
    y0: f64,
    res: f64,
    grid: Vec<u8>,
    soft: Vec<u8>,
    soft_owner: Vec<i64>,
    has_soft: bool,

    // Generation-stamped scratch buffers reused across calls.
    search_gen: u32,
    g_gen: Vec<u32>,
    g_val: Vec<f64>,
    came: Vec<u32>,
    exp_gen: Vec<u32>,
    exp_g: Vec<f64>,

    exempt_gen: u32,
    home_gen: Vec<u32>,
    cv_all_gen: Vec<u32>,
    cv_lay_gen: Vec<u32>,

    pq: BinaryHeap<HeapEntry>,
    span_buf: Vec<(i32, i32, i32)>,
}

impl UnderpadAstar {
    fn ensure_soft_buffers(&mut self) -> PyResult<()> {
        if self.soft.is_empty() {
            let total = self.ncells * self.nl;
            let soft = try_alloc_vec(total, 0u8)?;
            let soft_owner = try_alloc_vec(total, NO_OWNER)?;
            self.soft = soft;
            self.soft_owner = soft_owner;
        }
        Ok(())
    }

    fn ensure_astar_scratch(&mut self) -> PyResult<()> {
        if self.g_gen.is_empty() {
            let total = self.ncells * self.nl;
            let ncells = self.ncells;
            let g_gen = try_alloc_vec(total, 0u32)?;
            let g_val = try_alloc_vec(total, 0.0f64)?;
            let came = try_alloc_vec(total, NONE_U32)?;
            let exp_gen = try_alloc_vec(total, 0u32)?;
            let exp_g = try_alloc_vec(total, 0.0f64)?;
            let home_gen = try_alloc_vec(ncells, 0u32)?;
            let cv_all_gen = try_alloc_vec(ncells, 0u32)?;
            let cv_lay_gen = try_alloc_vec(total, 0u32)?;
            self.g_gen = g_gen;
            self.g_val = g_val;
            self.came = came;
            self.exp_gen = exp_gen;
            self.exp_g = exp_g;
            self.home_gen = home_gen;
            self.cv_all_gen = cv_all_gen;
            self.cv_lay_gen = cv_lay_gen;
        }
        Ok(())
    }

    fn next_search_gen(&mut self) -> u32 {
        if self.search_gen == u32::MAX {
            self.g_gen.fill(0);
            self.exp_gen.fill(0);
            self.search_gen = 1;
        } else {
            self.search_gen += 1;
        }
        self.search_gen
    }

    fn next_exempt_gen(&mut self) -> u32 {
        if self.exempt_gen == u32::MAX {
            self.home_gen.fill(0);
            self.cv_all_gen.fill(0);
            self.cv_lay_gen.fill(0);
            self.exempt_gen = 1;
        } else {
            self.exempt_gen += 1;
        }
        self.exempt_gen
    }

    #[inline]
    fn is_exempt(&self, l_off: usize, cidx: usize, egen: u32, has_cv_lay: bool) -> bool {
        if self.home_gen[cidx] != egen || self.cv_all_gen[cidx] == egen {
            return false;
        }
        if has_cv_lay && self.cv_lay_gen[l_off + cidx] == egen {
            return false;
        }
        true
    }

    /// Exact port of `_Occ._disk_spans(x, y, r)` with safe finite/f64 clipping.
    fn compute_disk_spans(&mut self, x: f64, y: f64, r: f64) -> PyResult<()> {
        self.span_buf.clear();
        if !(x.is_finite() && y.is_finite() && r.is_finite()) {
            return Err(PyValueError::new_err(
                "UnderpadAstar: non-finite disk coordinate or radius",
            ));
        }
        if r < 0.0 {
            return Ok(());
        }
        let fx = round9((x - self.x0) / self.res);
        let fy = round9((y - self.y0) / self.res);
        let r_res = r / self.res;
        if !(fx.is_finite() && fy.is_finite() && r_res.is_finite()) {
            return Err(PyValueError::new_err(
                "UnderpadAstar: disk coordinate/radius overflows grid scale",
            ));
        }
        let thr = r_res * r_res;
        if !thr.is_finite() {
            return Err(PyValueError::new_err(
                "UnderpadAstar: disk radius^2 overflows f64",
            ));
        }
        const MAX_GRID_COORD: f64 = 1e15;
        if fx.abs() > MAX_GRID_COORD || fy.abs() > MAX_GRID_COORD || r_res > MAX_GRID_COORD {
            return Err(PyValueError::new_err(
                "UnderpadAstar: disk coordinate or radius exceeds safe integer precision",
            ));
        }
        let nx_m1 = (self.nx - 1) as i64;
        let ny_m1 = (self.ny - 1) as i64;
        let cx = fx.trunc() as i64;
        let cy = fy.trunc() as i64;
        let rc = (r_res.trunc() as i64).saturating_add(2);
        let a0 = cx.saturating_sub(rc).max(0);
        let a1 = cx.saturating_add(rc).min(nx_m1);
        let blo_lim = cy.saturating_sub(rc).max(0);
        let bhi_lim = cy.saturating_add(rc).min(ny_m1);
        if a0 > a1 || blo_lim > bhi_lim {
            return Ok(());
        }
        if self.span_buf.capacity() > 65536 {
            self.span_buf = Vec::new();
        }
        let need_spans = (a1 - a0 + 1) as usize;
        if self.span_buf.capacity() < need_spans {
            self.span_buf
                .try_reserve_exact(need_spans - self.span_buf.len())
                .map_err(|_| PyMemoryError::new_err("UnderpadAstar: span_buf allocation failed"))?;
        }
        for a in a0..=a1 {
            let ad = (a as f64) - fx;
            let adx2 = ad * ad;
            let rem = thr - adx2;
            if rem < 0.0 {
                continue;
            }
            let half = rem.sqrt();
            let b0_raw = ((fy - half).trunc() - 1.0).clamp(blo_lim as f64, (bhi_lim + 1) as f64);
            let b1_raw = ((fy + half).trunc() + 1.0).clamp((blo_lim - 1) as f64, bhi_lim as f64);
            let mut b0 = b0_raw as i64;
            let mut b1 = b1_raw as i64;
            while b0 <= b1 && adx2 + ((b0 as f64) - fy) * ((b0 as f64) - fy) > thr {
                b0 += 1;
            }
            while b1 >= b0 && adx2 + ((b1 as f64) - fy) * ((b1 as f64) - fy) > thr {
                b1 -= 1;
            }
            if b0 > b1 {
                continue;
            }
            while b0 - 1 >= blo_lim
                && adx2 + (((b0 - 1) as f64) - fy) * (((b0 - 1) as f64) - fy) <= thr
            {
                b0 -= 1;
            }
            while b1 + 1 <= bhi_lim
                && adx2 + (((b1 + 1) as f64) - fy) * (((b1 + 1) as f64) - fy) <= thr
            {
                b1 += 1;
            }
            self.span_buf.push((a as i32, b0 as i32, b1 as i32));
        }
        Ok(())
    }

    /// Exact port of `_Occ._capsule_spans(p, q, r)` with safe finite/f64 clipping.
    fn compute_capsule_spans(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        r: f64,
    ) -> PyResult<()> {
        self.span_buf.clear();
        if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() && r.is_finite()) {
            return Err(PyValueError::new_err(
                "UnderpadAstar: non-finite capsule coordinate or radius",
            ));
        }
        if r < 0.0 {
            return Ok(());
        }
        let inv = 1.0 / self.res;
        let fx0 = round9((x0 - self.x0) * inv);
        let fy0 = round9((y0 - self.y0) * inv);
        let fx1 = round9((x1 - self.x0) * inv);
        let fy1 = round9((y1 - self.y0) * inv);
        let rr = r * inv;
        let thr = rr * rr;
        if !(fx0.is_finite()
            && fy0.is_finite()
            && fx1.is_finite()
            && fy1.is_finite()
            && rr.is_finite()
            && thr.is_finite())
        {
            return Err(PyValueError::new_err(
                "UnderpadAstar: capsule coordinate/radius overflows grid scale",
            ));
        }
        const MAX_GRID_COORD: f64 = 1e15;
        if fx0.abs() > MAX_GRID_COORD
            || fy0.abs() > MAX_GRID_COORD
            || fx1.abs() > MAX_GRID_COORD
            || fy1.abs() > MAX_GRID_COORD
            || rr > MAX_GRID_COORD
        {
            return Err(PyValueError::new_err(
                "UnderpadAstar: capsule coordinate or radius exceeds safe integer precision",
            ));
        }
        let dx = fx1 - fx0;
        let dy = fy1 - fy0;
        let seg_len2 = dx * dx + dy * dy;
        let seg_len = seg_len2.sqrt();
        if !seg_len2.is_finite() || !seg_len.is_finite() {
            return Err(PyValueError::new_err(
                "UnderpadAstar: capsule segment length overflows f64",
            ));
        }
        let rect = if seg_len2 > 0.0 {
            let inv_len = 1.0 / seg_len;
            if !inv_len.is_finite() {
                return Err(PyValueError::new_err(
                    "UnderpadAstar: capsule segment inverse length overflows f64",
                ));
            }
            let nx_ = -dy * inv_len * rr;
            let ny_ = dx * inv_len * rr;
            if !(nx_.is_finite() && ny_.is_finite()) {
                return Err(PyValueError::new_err(
                    "UnderpadAstar: capsule normal vector overflows f64",
                ));
            }
            Some([
                (fx0 + nx_, fy0 + ny_),
                (fx1 + nx_, fy1 + ny_),
                (fx1 - nx_, fy1 - ny_),
                (fx0 - nx_, fy0 - ny_),
            ])
        } else {
            None
        };

        let nx_m1 = (self.nx - 1) as i64;
        let ny_m1_f = (self.ny - 1) as f64;
        let lo_x = fx0.min(fx1);
        let hi_x = fx0.max(fx1);
        let a0 = ((lo_x - rr).trunc() as i64).saturating_sub(1).max(0);
        let a1 = ((hi_x + rr).trunc() as i64).saturating_add(1).min(nx_m1);
        if a0 > a1 {
            return Ok(());
        }
        if self.span_buf.capacity() > 65536 {
            self.span_buf = Vec::new();
        }
        let need_spans = (a1 - a0 + 1) as usize;
        if self.span_buf.capacity() < need_spans {
            self.span_buf
                .try_reserve_exact(need_spans - self.span_buf.len())
                .map_err(|_| PyMemoryError::new_err("UnderpadAstar: span_buf allocation failed"))?;
        }

        for a in a0..=a1 {
            let af = a as f64;
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            let d0 = thr - (af - fx0) * (af - fx0);
            if d0 >= 0.0 {
                let h = d0.sqrt();
                if fy0 - h < lo {
                    lo = fy0 - h;
                }
                if fy0 + h > hi {
                    hi = fy0 + h;
                }
            }
            let d1 = thr - (af - fx1) * (af - fx1);
            if d1 >= 0.0 {
                let h = d1.sqrt();
                if fy1 - h < lo {
                    lo = fy1 - h;
                }
                if fy1 + h > hi {
                    hi = fy1 + h;
                }
            }
            if let Some(ref rc) = rect {
                for i in 0..4 {
                    let (xa, ya) = rc[i];
                    let (xb, yb) = rc[(i + 1) & 3];
                    if (xa <= af && af <= xb) || (xb <= af && af <= xa) {
                        let y = if xa != xb {
                            let t = (af - xa) / (xb - xa);
                            ya + (yb - ya) * t
                        } else {
                            let ymin = ya.min(yb);
                            if ymin < lo {
                                lo = ymin;
                            }
                            ya.max(yb)
                        };
                        if y < lo {
                            lo = y;
                        }
                        if y > hi {
                            hi = y;
                        }
                    }
                }
            }
            if !(lo <= hi) {
                continue;
            }
            let b0_f = lo.ceil();
            let b1_f = hi.floor();
            if b0_f > ny_m1_f || b1_f < 0.0 || b0_f > b1_f {
                continue;
            }
            let b0 = b0_f.max(0.0) as i64;
            let b1 = b1_f.min(ny_m1_f) as i64;
            if b0 > b1 {
                continue;
            }
            self.span_buf.push((a as i32, b0 as i32, b1 as i32));
        }
        Ok(())
    }

    #[inline]
    fn fill_span_buf_layer(&mut self, li: usize) {
        let base = li * self.ncells;
        let ny = self.ny;
        for &(a, b0, b1) in &self.span_buf {
            let s = base + (a as usize) * ny;
            self.grid[s + (b0 as usize)..=s + (b1 as usize)].fill(1);
        }
    }

    #[inline]
    fn fill_span_buf_all(&mut self) {
        let ny = self.ny;
        let ncells = self.ncells;
        let nl = self.nl;
        for &(a, b0, b1) in &self.span_buf {
            let col_off = (a as usize) * ny;
            let lo = b0 as usize;
            let hi = b1 as usize;
            for li in 0..nl {
                let s = li * ncells + col_off;
                self.grid[s + lo..=s + hi].fill(1);
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn run_astar_rust<F>(
        &mut self,
        sx: i32,
        sy: i32,
        start_layer: usize,
        bx0: i32,
        by0: i32,
        bx1: i32,
        by1: i32,
        route_layers: &[usize],
        allow_via: bool,
        via_cost: f64,
        net_id: i64,
        side_code: u8,
        goal: Option<(i32, i32)>,
        want_reach_out: bool,
        egen: u32,
        has_cv_lay: bool,
        mut via_ok: Option<F>,
    ) -> PyResult<(
        Option<Vec<(i32, i32, usize)>>,
        Option<f64>,
        Option<Vec<(i32, i32)>>,
    )>
    where
        F: FnMut(f64, f64, bool) -> PyResult<bool>,
    {
        if !via_cost.is_finite() || via_cost < 0.0 {
            return Err(PyValueError::new_err(
                "UnderpadAstar.astar: via_cost must be finite and >= 0",
            ));
        }
        self.ensure_astar_scratch()?;

        let onx = self.nx as i32;
        let ony = self.ny as i32;
        let ony_u = self.ny;
        let ncells = self.ncells;

        if sx < 0 || sx >= onx || sy < 0 || sy >= ony || start_layer >= self.nl {
            return Ok((
                None,
                None,
                if want_reach_out { Some(Vec::new()) } else { None },
            ));
        }

        let mut route_mask: u64 = 0;
        let mut route_sorted: Vec<u8> = Vec::with_capacity(route_layers.len());
        for &l in route_layers {
            if l < self.nl {
                let bit = 1u64 << l;
                if (route_mask & bit) == 0 {
                    route_mask |= bit;
                    route_sorted.push(l as u8);
                }
            }
        }
        route_sorted.sort_unstable();

        let (hm, gx, gy) = if let Some((gx_, gy_)) = goal {
            (0u8, gx_, gy_)
        } else if side_code != 0 {
            (side_code, 0, 0)
        } else {
            (5u8, 0, 0)
        };

        let gen = self.next_search_gen();
        self.pq.clear();

        let start_cidx = (sx as usize) * ony_u + (sy as usize);
        let start_sidx = start_layer * ncells + start_cidx;
        self.g_gen[start_sidx] = gen;
        self.g_val[start_sidx] = 0.0;
        self.came[start_sidx] = NONE_U32;

        let h0 = eval_h(hm, sx, sy, bx0, by0, bx1, by1, gx, gy);
        self.pq.push(HeapEntry {
            f: h0,
            x: sx,
            y: sy,
            l: start_layer as u8,
        });

        let mut reach_set: FxHashSet<(i32, i32)> = FxHashSet::default();
        let mut vcache: FxHashMap<(i32, i32, bool), bool> = FxHashMap::default();
        let has_soft = self.has_soft;

        while let Some(entry) = self.pq.pop() {
            let cx = entry.x;
            let cy = entry.y;
            let l_u8 = entry.l;
            let l = l_u8 as usize;
            let cidx = (cx as usize) * ony_u + (cy as usize);
            let l_off = l * ncells;
            let cur_sidx = l_off + cidx;

            let done = if hm == 0 {
                cx == gx && cy == gy
            } else {
                !(bx0 <= cx && cx <= bx1 && by0 <= cy && cy <= by1)
                    && (side_code == 0 || left_on(side_code, cx, cy, bx0, by0, bx1, by1))
            };
            if done {
                let mut path: Vec<(i32, i32, usize)> = Vec::new();
                let mut cur = cur_sidx as u32;
                while cur != NONE_U32 {
                    let cu = cur as usize;
                    let pl = cu / ncells;
                    let rem = cu - pl * ncells;
                    let px = (rem / ony_u) as i32;
                    let py = (rem - (px as usize) * ony_u) as i32;
                    path.push((px, py, pl));
                    cur = self.came[cu];
                }
                path.reverse();
                return Ok((
                    Some(path),
                    Some(entry.f),
                    if want_reach_out {
                        Some(reach_set.into_iter().collect())
                    } else {
                        None
                    },
                ));
            }

            let cg = self.g_val[cur_sidx];
            if self.exp_gen[cur_sidx] == gen && self.exp_g[cur_sidx].to_bits() == cg.to_bits() {
                continue;
            }
            self.exp_gen[cur_sidx] = gen;
            self.exp_g[cur_sidx] = cg;

            if ((route_mask >> l) & 1) != 0 {
                for &(dx, dy) in &STEPS {
                    let nx = cx + dx;
                    let ny = cy + dy;
                    if nx < 0 || nx >= onx || ny < 0 || ny >= ony {
                        continue;
                    }
                    let inwin = bx0 <= nx && nx <= bx1 && by0 <= ny && ny <= by1;
                    if side_code != 0
                        && !inwin
                        && !left_on(side_code, nx, ny, bx0, by0, bx1, by1)
                    {
                        continue;
                    }
                    let corner = if dx != 0 && dy != 0 {
                        let c1_idx = ((cx + dx) as usize) * ony_u + (cy as usize);
                        let mut c_hit = self.grid[l_off + c1_idx] != 0
                            && !self.is_exempt(l_off, c1_idx, egen, has_cv_lay);
                        if !c_hit {
                            let c2_idx = (cx as usize) * ony_u + ((cy + dy) as usize);
                            c_hit = self.grid[l_off + c2_idx] != 0
                                && !self.is_exempt(l_off, c2_idx, egen, has_cv_lay);
                        }
                        c_hit
                    } else {
                        false
                    };
                    if hm == 0 && !inwin && (nx != gx || ny != gy) {
                        if want_reach_out && !corner {
                            reach_set.insert((nx, ny));
                        }
                        continue;
                    }
                    let nidx = (nx as usize) * ony_u + (ny as usize);
                    if self.grid[l_off + nidx] != 0
                        && !self.is_exempt(l_off, nidx, egen, has_cv_lay)
                    {
                        continue;
                    }
                    if corner {
                        continue;
                    }
                    let mut step = if dx == 0 || dy == 0 { 1.0 } else { 1.6 };
                    if has_soft
                        && self.home_gen[nidx] != egen
                        && self.soft[l_off + nidx] != 0
                        && self.soft_owner[l_off + nidx] != net_id
                    {
                        step += 4.0;
                    }
                    let ng = cg + step;
                    let nsidx = l_off + nidx;
                    let prev_g = if self.g_gen[nsidx] == gen {
                        self.g_val[nsidx]
                    } else {
                        1e18
                    };
                    if ng < prev_g {
                        self.g_gen[nsidx] = gen;
                        self.g_val[nsidx] = ng;
                        self.came[nsidx] = cur_sidx as u32;
                        let h = eval_h(hm, nx, ny, bx0, by0, bx1, by1, gx, gy);
                        self.pq.push(HeapEntry {
                            f: ng + h,
                            x: nx,
                            y: ny,
                            l: l_u8,
                        });
                    }
                }
            }

            if allow_via && self.home_gen[cidx] == egen {
                let at_center = cx == sx && cy == sy;
                let vr = if let Some(ref mut cb) = via_ok {
                    let vk = (cx, cy, at_center);
                    if let Some(&cached) = vcache.get(&vk) {
                        cached
                    } else {
                        let rx = self.x0 + (cx as f64) * self.res;
                        let ry = self.y0 + (cy as f64) * self.res;
                        let res_ok = cb(rx, ry, at_center)?;
                        vcache.insert(vk, res_ok);
                        res_ok
                    }
                } else {
                    true
                };
                if vr {
                    let h_via = heur_boundary(cx, cy, bx0, by0, bx1, by1);
                    let ng = cg + via_cost;
                    for &l2_u8 in &route_sorted {
                        if l2_u8 == l_u8 {
                            continue;
                        }
                        let l2 = l2_u8 as usize;
                        let l2_off = l2 * ncells;
                        if !at_center && self.grid[l2_off + cidx] != 0 {
                            continue;
                        }
                        let nsidx = l2_off + cidx;
                        let prev_g = if self.g_gen[nsidx] == gen {
                            self.g_val[nsidx]
                        } else {
                            1e18
                        };
                        if ng < prev_g {
                            self.g_gen[nsidx] = gen;
                            self.g_val[nsidx] = ng;
                            self.came[nsidx] = cur_sidx as u32;
                            self.pq.push(HeapEntry {
                                f: ng + h_via,
                                x: cx,
                                y: cy,
                                l: l2_u8,
                            });
                        }
                    }
                }
            }
        }

        Ok((
            None,
            None,
            if want_reach_out {
                Some(reach_set.into_iter().collect())
            } else {
                None
            },
        ))
    }
}

#[pymethods]
impl UnderpadAstar {
    #[new]
    pub fn new(nx: usize, ny: usize, nl: usize, x0: f64, y0: f64, res: f64) -> PyResult<Self> {
        if nx == 0
            || ny == 0
            || nl == 0
            || nl > 64
            || nx > (i32::MAX as usize)
            || ny > (i32::MAX as usize)
        {
            return Err(PyValueError::new_err(
                "UnderpadAstar: invalid grid dimensions (need 1<=nx,ny<=i32::MAX, 1<=nl<=64)",
            ));
        }
        if !(x0.is_finite() && y0.is_finite() && res.is_finite() && res > 0.0 && (1.0 / res).is_finite()) {
            return Err(PyValueError::new_err(
                "UnderpadAstar: x0, y0 must be finite and res must be finite > 0",
            ));
        }
        let ncells = nx
            .checked_mul(ny)
            .ok_or_else(|| PyValueError::new_err("UnderpadAstar: nx*ny overflow"))?;
        let total = ncells
            .checked_mul(nl)
            .ok_or_else(|| PyValueError::new_err("UnderpadAstar: nx*ny*nl overflow"))?;
        if total >= (u32::MAX as usize) - 1 {
            return Err(PyValueError::new_err(
                "UnderpadAstar: grid exceeds u32 index capacity",
            ));
        }
        let max_bytes = total
            .checked_mul(42)
            .and_then(|b| ncells.checked_mul(8).and_then(|c| b.checked_add(c)));
        if max_bytes.map_or(true, |b| b > MAX_UNDERPAD_TOTAL_BYTES) {
            return Err(PyMemoryError::new_err(
                "UnderpadAstar: grid exceeds maximum allowed memory budget",
            ));
        }
        let grid = try_alloc_vec(total, 0u8)?;
        Ok(Self {
            nx,
            ny,
            nl,
            ncells,
            x0,
            y0,
            res,
            grid,
            soft: Vec::new(),
            soft_owner: Vec::new(),
            has_soft: false,
            search_gen: 0,
            g_gen: Vec::new(),
            g_val: Vec::new(),
            came: Vec::new(),
            exp_gen: Vec::new(),
            exp_g: Vec::new(),
            exempt_gen: 0,
            home_gen: Vec::new(),
            cv_all_gen: Vec::new(),
            cv_lay_gen: Vec::new(),
            pq: BinaryHeap::new(),
            span_buf: Vec::with_capacity(128),
        })
    }

    pub fn block_disk_layer(&mut self, li: usize, x: f64, y: f64, r: f64) -> PyResult<()> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        self.compute_disk_spans(x, y, r)?;
        self.fill_span_buf_layer(li);
        Ok(())
    }

    pub fn block_disk_all(&mut self, x: f64, y: f64, r: f64) -> PyResult<()> {
        self.compute_disk_spans(x, y, r)?;
        self.fill_span_buf_all();
        Ok(())
    }

    pub fn block_segment_fast(
        &mut self,
        li: usize,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        r: f64,
    ) -> PyResult<()> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        self.compute_capsule_spans(x0, y0, x1, y1, r)?;
        self.fill_span_buf_layer(li);
        Ok(())
    }

    pub fn block_segments_batch(
        &mut self,
        segs: Vec<(usize, f64, f64, f64, f64, f64)>,
    ) -> PyResult<()> {
        let inv = 1.0 / self.res;
        const MAX_GRID_COORD: f64 = 1e15;
        for &(li, x0, y0, x1, y1, r) in &segs {
            if li >= self.nl {
                return Err(PyValueError::new_err("layer index out of bounds"));
            }
            if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() && r.is_finite()) {
                return Err(PyValueError::new_err(
                    "UnderpadAstar: non-finite segment coordinate or radius",
                ));
            }
            if r < 0.0 {
                continue;
            }
            let fx0 = round9((x0 - self.x0) * inv);
            let fy0 = round9((y0 - self.y0) * inv);
            let fx1 = round9((x1 - self.x0) * inv);
            let fy1 = round9((y1 - self.y0) * inv);
            let rr = r * inv;
            let thr = rr * rr;
            let dx = fx1 - fx0;
            let dy = fy1 - fy0;
            let l2 = dx * dx + dy * dy;
            if !(fx0.is_finite()
                && fy0.is_finite()
                && fx1.is_finite()
                && fy1.is_finite()
                && rr.is_finite()
                && thr.is_finite()
                && l2.is_finite()
                && l2.sqrt().is_finite()
                && fx0.abs() <= MAX_GRID_COORD
                && fy0.abs() <= MAX_GRID_COORD
                && fx1.abs() <= MAX_GRID_COORD
                && fy1.abs() <= MAX_GRID_COORD
                && rr <= MAX_GRID_COORD
                && (l2 == 0.0 || (1.0 / l2.sqrt()).is_finite()))
            {
                return Err(PyValueError::new_err(
                    "UnderpadAstar: batch segment coordinate/radius/length overflows safe range",
                ));
            }
        }
        for (li, x0, y0, x1, y1, r) in segs {
            self.compute_capsule_spans(x0, y0, x1, y1, r)?;
            self.fill_span_buf_layer(li);
        }
        Ok(())
    }

    pub fn mark_soft_disk(
        &mut self,
        li: usize,
        x: f64,
        y: f64,
        r: f64,
        net_id: i64,
    ) -> PyResult<()> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        self.ensure_soft_buffers()?;
        self.compute_disk_spans(x, y, r)?;
        let base = li * self.ncells;
        let ny = self.ny;
        for &(a, b0, b1) in &self.span_buf {
            let s = base + (a as usize) * ny;
            for b in (b0 as usize)..=(b1 as usize) {
                let idx = s + b;
                self.soft[idx] = 1;
                let owner = self.soft_owner[idx];
                if owner == NO_OWNER {
                    self.soft_owner[idx] = net_id;
                } else if owner != net_id {
                    self.soft_owner[idx] = -1;
                }
            }
        }
        self.has_soft = true;
        Ok(())
    }

    #[pyo3(signature = (hits, li=None))]
    pub fn mark_indices_layers(
        &mut self,
        hits: PyReadonlyArray1<i64>,
        li: Option<usize>,
    ) -> PyResult<()> {
        let hs = hits.as_slice()?;
        let ncells = self.ncells;
        if let Some(k) = li {
            if k >= self.nl {
                return Err(PyValueError::new_err("layer index out of bounds"));
            }
            let base = k * ncells;
            for &h in hs {
                if h >= 0 && (h as usize) < ncells {
                    self.grid[base + (h as usize)] = 1;
                }
            }
        } else {
            for k in 0..self.nl {
                let base = k * ncells;
                for &h in hs {
                    if h >= 0 && (h as usize) < ncells {
                        self.grid[base + (h as usize)] = 1;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn set_cell(&mut self, li: usize, ix: i32, iy: i32, val: u8) -> PyResult<()> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        if ix >= 0 && (ix as usize) < self.nx && iy >= 0 && (iy as usize) < self.ny {
            self.grid[li * self.ncells + (ix as usize) * self.ny + (iy as usize)] = val;
        }
        Ok(())
    }

    pub fn get_cell(&self, li: usize, ix: i32, iy: i32) -> PyResult<u8> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        if ix < 0 || (ix as usize) >= self.nx || iy < 0 || (iy as usize) >= self.ny {
            return Err(PyValueError::new_err("cell index out of bounds"));
        }
        Ok(self.grid[li * self.ncells + (ix as usize) * self.ny + (iy as usize)])
    }

    pub fn is_soft_foreign(&self, li: usize, ix: i32, iy: i32, net_id: i64) -> PyResult<bool> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        if !self.has_soft || ix < 0 || (ix as usize) >= self.nx || iy < 0 || (iy as usize) >= self.ny {
            return Ok(false);
        }
        let idx = li * self.ncells + (ix as usize) * self.ny + (iy as usize);
        Ok(self.soft[idx] != 0 && self.soft_owner[idx] != net_id)
    }

    pub fn snapshot_grid(&self) -> PyResult<Vec<u8>> {
        let mut grid_copy: Vec<u8> = Vec::new();
        grid_copy
            .try_reserve_exact(self.grid.len())
            .map_err(|_| PyMemoryError::new_err("UnderpadAstar.snapshot_grid: OOM allocating grid"))?;
        grid_copy.extend_from_slice(&self.grid);
        Ok(grid_copy)
    }

    pub fn restore_grid(&mut self, snap: Vec<u8>) -> PyResult<()> {
        if snap.len() != self.grid.len() {
            return Err(PyValueError::new_err("snapshot length mismatch"));
        }
        self.grid = snap;
        Ok(())
    }

    /// Export soft keep-out planes only (bytes-only snapshot, no owner tuples).
    pub fn snapshot_soft(&self) -> PyResult<Vec<u8>> {
        if !self.has_soft || self.soft.is_empty() {
            return Ok(Vec::new());
        }
        let mut soft_copy: Vec<u8> = Vec::new();
        soft_copy
            .try_reserve_exact(self.soft.len())
            .map_err(|_| PyMemoryError::new_err("UnderpadAstar.snapshot_soft: OOM allocating soft planes"))?;
        soft_copy.extend_from_slice(&self.soft);
        Ok(soft_copy)
    }

    /// Export soft keep-out planes and owners with fallible allocation so
    /// Python fallback inherits exact soft state without aborting on OOM.
    pub fn export_soft(&self) -> PyResult<(Vec<u8>, Vec<(usize, usize, i64)>)> {
        if !self.has_soft || self.soft.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut soft_copy: Vec<u8> = Vec::new();
        soft_copy
            .try_reserve_exact(self.soft.len())
            .map_err(|_| PyMemoryError::new_err("UnderpadAstar.export_soft: OOM allocating soft planes"))?;
        soft_copy.extend_from_slice(&self.soft);

        let ncells = self.ncells;
        let mut count: usize = 0;
        for li in 0..self.nl {
            let base = li * ncells;
            for idx in 0..ncells {
                if self.soft[base + idx] != 0 && self.soft_owner[base + idx] != NO_OWNER {
                    count += 1;
                }
            }
        }
        let mut owners: Vec<(usize, usize, i64)> = Vec::new();
        owners
            .try_reserve_exact(count)
            .map_err(|_| PyMemoryError::new_err("UnderpadAstar.export_soft: OOM allocating soft owners"))?;
        for li in 0..self.nl {
            let base = li * ncells;
            for idx in 0..ncells {
                if self.soft[base + idx] != 0 {
                    let o = self.soft_owner[base + idx];
                    if o != NO_OWNER {
                        owners.push((li, idx, o));
                    }
                }
            }
        }
        Ok((soft_copy, owners))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (li, x0, y0, x1, y1, cell_eps, exempt=None))]
    pub fn seg_clear(
        &self,
        li: usize,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        cell_eps: f64,
        exempt: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() && cell_eps.is_finite()) {
            return Err(PyValueError::new_err(
                "UnderpadAstar.seg_clear: non-finite coordinate or cell_eps",
            ));
        }
        let n_f = ((x1 - x0).abs().max((y1 - y0).abs()) / (self.res * 0.5)).trunc() + 1.0;
        if !n_f.is_finite() || n_f < 1.0 || n_f > MAX_SEG_SAMPLES {
            return Err(PyValueError::new_err(
                "UnderpadAstar.seg_clear: invalid or excessive sample count",
            ));
        }
        let n = n_f as i64;
        let base = li * self.ncells;
        let onx_f = self.nx as f64;
        let ony_f = self.ny as f64;
        let ny = self.ny;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let n_den = n as f64;
        for i in 0..=n {
            let t = (i as f64) / n_den;
            let ix_f = ((x0 + dx * t - self.x0) / self.res + cell_eps).trunc();
            let iy_f = ((y0 + dy * t - self.y0) / self.res + cell_eps).trunc();
            if !(ix_f >= 0.0 && ix_f < onx_f && iy_f >= 0.0 && iy_f < ony_f) {
                continue;
            }
            let ix = ix_f as i32;
            let iy = iy_f as i32;
            if self.grid[base + (ix as usize) * ny + (iy as usize)] != 0 {
                if let Some(ex) = exempt {
                    if ex.contains((ix, iy))? {
                        continue;
                    }
                }
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (li, x0, y0, x1, y1, cell_eps, net_id, exempt=None))]
    pub fn seg_soft_hits(
        &self,
        li: usize,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        cell_eps: f64,
        net_id: i64,
        exempt: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() && cell_eps.is_finite()) {
            return Err(PyValueError::new_err(
                "UnderpadAstar.seg_soft_hits: non-finite coordinate or cell_eps",
            ));
        }
        if !self.has_soft || self.soft.is_empty() {
            return Ok(0);
        }
        let n_f = ((x1 - x0).abs().max((y1 - y0).abs()) / (self.res * 0.5)).trunc() + 1.0;
        if !n_f.is_finite() || n_f < 1.0 || n_f > MAX_SEG_SAMPLES {
            return Err(PyValueError::new_err(
                "UnderpadAstar.seg_soft_hits: invalid or excessive sample count",
            ));
        }
        let n = n_f as i64;
        let base = li * self.ncells;
        let onx_f = self.nx as f64;
        let ony_f = self.ny as f64;
        let ny = self.ny;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let n_den = n as f64;
        let mut hits = 0usize;
        for i in 0..=n {
            let t = (i as f64) / n_den;
            let ix_f = ((x0 + dx * t - self.x0) / self.res + cell_eps).trunc();
            let iy_f = ((y0 + dy * t - self.y0) / self.res + cell_eps).trunc();
            if !(ix_f >= 0.0 && ix_f < onx_f && iy_f >= 0.0 && iy_f < ony_f) {
                continue;
            }
            let ix = ix_f as i32;
            let iy = iy_f as i32;
            let idx = base + (ix as usize) * ny + (iy as usize);
            if self.soft[idx] != 0 && self.soft_owner[idx] != net_id {
                if let Some(ex) = exempt {
                    if ex.contains((ix, iy))? {
                        continue;
                    }
                }
                hits += 1;
            }
        }
        Ok(hits)
    }

    pub fn block_spans_layer(&mut self, li: usize, spans: Vec<(i32, i32, i32)>) -> PyResult<()> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        let base = li * self.ncells;
        let ny = self.ny;
        let nx = self.nx as i32;
        let ny_i = self.ny as i32;
        for (a, b0, b1) in spans {
            if a < 0 || a >= nx || b1 < 0 || b0 >= ny_i || b0 > b1 {
                continue;
            }
            let lo = b0.max(0) as usize;
            let hi = b1.min(ny_i - 1) as usize;
            let s = base + (a as usize) * ny;
            self.grid[s + lo..=s + hi].fill(1);
        }
        Ok(())
    }

    pub fn block_spans_all(&mut self, spans: Vec<(i32, i32, i32)>) {
        let ny = self.ny;
        let nx = self.nx as i32;
        let ny_i = self.ny as i32;
        let ncells = self.ncells;
        let nl = self.nl;
        for (a, b0, b1) in spans {
            if a < 0 || a >= nx || b1 < 0 || b0 >= ny_i || b0 > b1 {
                continue;
            }
            let lo = b0.max(0) as usize;
            let hi = b1.min(ny_i - 1) as usize;
            let col_off = (a as usize) * ny;
            for li in 0..nl {
                let s = li * ncells + col_off;
                self.grid[s + lo..=s + hi].fill(1);
            }
        }
    }

    pub fn mark_soft_spans(
        &mut self,
        li: usize,
        spans: Vec<(i32, i32, i32)>,
        net_id: i64,
    ) -> PyResult<()> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        let base = li * self.ncells;
        let ny = self.ny;
        let nx = self.nx as i32;
        let ny_i = self.ny as i32;
        for (a, b0, b1) in spans {
            if a < 0 || a >= nx || b1 < 0 || b0 >= ny_i || b0 > b1 {
                continue;
            }
            let lo = b0.max(0) as usize;
            let hi = b1.min(ny_i - 1) as usize;
            let s = base + (a as usize) * ny;
            for b in lo..=hi {
                let idx = s + b;
                self.soft[idx] = 1;
                let owner = self.soft_owner[idx];
                if owner == NO_OWNER {
                    self.soft_owner[idx] = net_id;
                } else if owner != net_id {
                    self.soft_owner[idx] = -1;
                }
            }
        }
        self.has_soft = true;
        Ok(())
    }

    pub fn sync_layer_bytearray(
        &mut self,
        li: usize,
        buf: &Bound<'_, PyByteArray>,
    ) -> PyResult<()> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        let src = unsafe { buf.as_bytes() };
        if src.len() != self.ncells {
            return Err(PyValueError::new_err("bytearray length mismatch"));
        }
        let base = li * self.ncells;
        self.grid[base..base + self.ncells].copy_from_slice(src);
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (
        sx, sy, start_layer, bx0, by0, bx1, by1,
        route_layers, allow_via, via_cost, net_id,
        home, cv_all=None, cv_lay=None,
        side_code=0, goal=None, want_reach_out=false, via_ok=None
    ))]
    pub fn astar(
        &mut self,
        sx: i32,
        sy: i32,
        start_layer: usize,
        bx0: i32,
        by0: i32,
        bx1: i32,
        by1: i32,
        route_layers: Vec<usize>,
        allow_via: bool,
        via_cost: f64,
        net_id: i64,
        home: &Bound<'_, PyAny>,
        cv_all: Option<&Bound<'_, PyAny>>,
        cv_lay: Option<&Bound<'_, PyDict>>,
        side_code: u8,
        goal: Option<(i32, i32)>,
        want_reach_out: bool,
        via_ok: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(
        Option<Vec<(i32, i32, usize)>>,
        Option<f64>,
        Option<Vec<(i32, i32)>>,
    )> {
        if !via_cost.is_finite() || via_cost < 0.0 {
            return Err(PyValueError::new_err(
                "UnderpadAstar.astar: via_cost must be finite and >= 0",
            ));
        }
        self.ensure_astar_scratch()?;
        let egen = self.next_exempt_gen();
        let onx = self.nx as i32;
        let ony = self.ny as i32;
        let ony_u = self.ny;
        let ncells = self.ncells;

        for item in home.try_iter()? {
            let (ix, iy): (i32, i32) = item?.extract()?;
            if ix >= 0 && ix < onx && iy >= 0 && iy < ony {
                self.home_gen[(ix as usize) * ony_u + (iy as usize)] = egen;
            }
        }
        if let Some(ca) = cv_all {
            for item in ca.try_iter()? {
                let (ix, iy): (i32, i32) = item?.extract()?;
                if ix >= 0 && ix < onx && iy >= 0 && iy < ony {
                    self.cv_all_gen[(ix as usize) * ony_u + (iy as usize)] = egen;
                }
            }
        }
        let mut has_cv_lay = false;
        if let Some(cl_dict) = cv_lay {
            for (k, v) in cl_dict.iter() {
                let li: usize = k.extract()?;
                if li >= self.nl {
                    continue;
                }
                let l_off = li * ncells;
                for item in v.try_iter()? {
                    let (ix, iy): (i32, i32) = item?.extract()?;
                    if ix >= 0 && ix < onx && iy >= 0 && iy < ony {
                        self.cv_lay_gen[l_off + (ix as usize) * ony_u + (iy as usize)] = egen;
                        has_cv_lay = true;
                    }
                }
            }
        }

        if let Some(cb_obj) = via_ok {
            let cb = |x: f64, y: f64, at_center: bool| -> PyResult<bool> {
                cb_obj.call1((x, y, at_center))?.is_truthy()
            };
            self.run_astar_rust(
                sx,
                sy,
                start_layer,
                bx0,
                by0,
                bx1,
                by1,
                &route_layers,
                allow_via,
                via_cost,
                net_id,
                side_code,
                goal,
                want_reach_out,
                egen,
                has_cv_lay,
                Some(cb),
            )
        } else {
            let no_cb: Option<fn(f64, f64, bool) -> PyResult<bool>> = None;
            self.run_astar_rust(
                sx,
                sy,
                start_layer,
                bx0,
                by0,
                bx1,
                by1,
                &route_layers,
                allow_via,
                via_cost,
                net_id,
                side_code,
                goal,
                want_reach_out,
                egen,
                has_cv_lay,
                no_cb,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_underpad_astar_basic_and_via() {
        let mut grid = UnderpadAstar::new(20, 20, 2, 0.0, 0.0, 0.025).unwrap();
        for a in 0..20 {
            grid.block_spans_layer(0, vec![(a, 0, 19)]).unwrap();
        }
        grid.ensure_astar_scratch().unwrap();
        let egen = grid.next_exempt_gen();
        grid.home_gen[10 * 20 + 10] = egen;

        let no_cb: Option<fn(f64, f64, bool) -> PyResult<bool>> = None;
        let (path, cost, _) = grid
            .run_astar_rust(
                10,
                10,
                0,
                5,
                5,
                15,
                15,
                &[1],
                true,
                14.0,
                1,
                0,
                None,
                false,
                egen,
                false,
                no_cb,
            )
            .unwrap();
        let path = path.expect("should escape via layer 1");
        assert_eq!(path[0], (10, 10, 0));
        assert_eq!(path[1], (10, 10, 1));
        assert_eq!(path.last().unwrap().2, 1);
        assert!(cost.unwrap() >= 14.0);
    }

    #[test]
    fn test_underpad_astar_corner_cutting_and_goal_reach() {
        let mut grid = UnderpadAstar::new(12, 12, 1, 0.0, 0.0, 0.025).unwrap();
        grid.block_spans_layer(0, vec![(5, 6, 6), (6, 5, 5)]).unwrap();
        grid.ensure_astar_scratch().unwrap();
        let egen = grid.next_exempt_gen();
        let no_cb: Option<fn(f64, f64, bool) -> PyResult<bool>> = None;
        let (path, _, _) = grid
            .run_astar_rust(
                5,
                5,
                0,
                2,
                2,
                9,
                9,
                &[0],
                false,
                14.0,
                1,
                2,
                None,
                false,
                egen,
                false,
                no_cb,
            )
            .unwrap();
        let path = path.expect("should route around diagonal wall");
        for w in path.windows(2) {
            assert!(!(w[0] == (5, 5, 0) && w[1] == (6, 6, 0)));
        }
    }

    #[test]
    fn test_underpad_disk_and_capsule_spans() {
        let mut grid = UnderpadAstar::new(40, 40, 2, 0.0, 0.0, 0.025).unwrap();
        grid.block_disk_layer(0, 0.5, 0.5, 0.1).unwrap();
        assert_eq!(grid.get_cell(0, 20, 20).unwrap(), 1);
        assert_eq!(grid.get_cell(0, 24, 20).unwrap(), 1);
        assert_eq!(grid.get_cell(0, 25, 20).unwrap(), 0);
        assert_eq!(grid.get_cell(1, 20, 20).unwrap(), 0);
        grid.block_segment_fast(1, 0.25, 0.25, 0.75, 0.75, 0.05).unwrap();
        assert_eq!(grid.get_cell(1, 20, 20).unwrap(), 1);
        let snap = grid.snapshot_grid().unwrap();
        grid.block_disk_all(0.1, 0.1, 0.1).unwrap();
        assert_eq!(grid.get_cell(0, 4, 4).unwrap(), 1);
        grid.restore_grid(snap).unwrap();
        assert_eq!(grid.get_cell(0, 4, 4).unwrap(), 0);
    }

    #[test]
    fn test_underpad_r2_round9_oom_and_via_cost_guards() {
        assert_eq!(round9(15.0).to_bits(), 15.0_f64.to_bits());
        // Exact binary64 value of 0.0000000005 is > 0.5e-9 -> rounds up to 1e-9 (matches Python!)
        assert_eq!(round9(0.0000000005), 1e-9);
        // Exact dyadic halfway ties at 10th decimal digit (k / 1024):
        // 1/1024 = 0.0009765625 -> even digit 2; 3/1024 = 0.0029296875 -> even digit 8
        assert_eq!(round9(1.0 / 1024.0), 0.000976562);
        assert_eq!(round9(3.0 / 1024.0), 0.002929688);
        assert_eq!(round9(-1.0 / 1024.0), -0.000976562);
        assert_eq!(round9(-3.0 / 1024.0), -0.002929688);
        // Exact disk (15, 0), r=1 on x0=0, y0=0, res=1 MUST include col 14!
        let mut g = UnderpadAstar::new(20, 5, 2, 0.0, 0.0, 1.0).unwrap();
        g.compute_disk_spans(15.0, 0.0, 1.0).unwrap();
        assert!(g.span_buf.iter().any(|&(a, b0, b1)| a == 14 && b0 == 0 && b1 == 0),
                "col 14 missing from (15,0) r=1 spans: {:?}", g.span_buf);
        // OOM guard rejects 2048x2048x8
        assert!(UnderpadAstar::new(2048, 2048, 8, 0.0, 0.0, 0.025).is_err());
        // Invalid res / NaN origin rejected
        assert!(UnderpadAstar::new(10, 10, 2, f64::NAN, 0.0, 0.1).is_err());
        assert!(UnderpadAstar::new(10, 10, 2, 0.0, 0.0, 0.0).is_err());
        // Negative / NaN via_cost rejected
        g.ensure_astar_scratch().unwrap();
        let egen = g.next_exempt_gen();
        let res_neg = g.run_astar_rust::<fn(f64, f64, bool) -> PyResult<bool>>(
            5, 2, 0, 2, 1, 8, 3, &[0, 1], true, -1.0, 1, 0, None, false, egen, false, None,
        );
        assert!(res_neg.is_err());
        let res_nan = g.run_astar_rust::<fn(f64, f64, bool) -> PyResult<bool>>(
            5, 2, 0, 2, 1, 8, 3, &[0, 1], true, f64::NAN, 1, 0, None, false, egen, false, None,
        );
        assert!(res_nan.is_err());
    }
}

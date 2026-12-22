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
use pyo3::exceptions::PyValueError;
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

#[inline]
fn round9(v: f64) -> f64 {
    (v * 1e9).round_ties_even() * 1e-9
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

    /// Exact port of `_Occ._disk_spans(x, y, r)`.
    fn compute_disk_spans(&mut self, x: f64, y: f64, r: f64) {
        self.span_buf.clear();
        let fx = round9((x - self.x0) / self.res);
        let fy = round9((y - self.y0) / self.res);
        let cx = fx.trunc() as i32;
        let cy = fy.trunc() as i32;
        let r_res = r / self.res;
        let rc = r_res.trunc() as i32 + 2;
        let thr = r_res * r_res;
        let nx_m1 = (self.nx as i32) - 1;
        let ny_m1 = (self.ny as i32) - 1;
        let a0 = (cx - rc).max(0);
        let a1 = (cx + rc).min(nx_m1);
        let blo_lim = (cy - rc).max(0);
        let bhi_lim = (cy + rc).min(ny_m1);
        if a0 > a1 || blo_lim > bhi_lim {
            return;
        }
        for a in a0..=a1 {
            let ad = (a as f64) - fx;
            let adx2 = ad * ad;
            let rem = thr - adx2;
            if rem < 0.0 {
                continue;
            }
            let half = rem.sqrt();
            let mut b0 = ((fy - half).trunc() as i32 - 1).max(blo_lim);
            let mut b1 = ((fy + half).trunc() as i32 + 1).min(bhi_lim);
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
            self.span_buf.push((a, b0, b1));
        }
    }

    /// Exact port of `_Occ._capsule_spans(p, q, r)`.
    fn compute_capsule_spans(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, r: f64) {
        self.span_buf.clear();
        let inv = 1.0 / self.res;
        let fx0 = round9((x0 - self.x0) * inv);
        let fy0 = round9((y0 - self.y0) * inv);
        let fx1 = round9((x1 - self.x0) * inv);
        let fy1 = round9((y1 - self.y0) * inv);
        let rr = r * inv;
        let thr = rr * rr;
        let lo_x = fx0.min(fx1);
        let hi_x = fx0.max(fx1);
        let nx_m1 = (self.nx as i32) - 1;
        let ny_m1 = (self.ny as i32) - 1;
        let a0 = ((lo_x - rr).trunc() as i32 - 1).max(0);
        let a1 = ((hi_x + rr).trunc() as i32 + 1).min(nx_m1);
        if a0 > a1 {
            return;
        }

        let dx = fx1 - fx0;
        let dy = fy1 - fy0;
        let seg_len2 = dx * dx + dy * dy;
        let rect = if seg_len2 > 0.0 {
            let inv_len = 1.0 / seg_len2.sqrt();
            let nx_ = -dy * inv_len * rr;
            let ny_ = dx * inv_len * rr;
            Some([
                (fx0 + nx_, fy0 + ny_),
                (fx1 + nx_, fy1 + ny_),
                (fx1 - nx_, fy1 - ny_),
                (fx0 - nx_, fy0 - ny_),
            ])
        } else {
            None
        };

        for a in a0..=a1 {
            let af = a as f64;
            let mut lo = 1e30f64;
            let mut hi = -1e30f64;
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
            if hi < lo {
                continue;
            }
            let mut b0 = lo.trunc() as i32;
            if lo < 0.0 && lo != (b0 as f64) {
                b0 -= 1;
            }
            let mut b1 = hi.trunc() as i32;
            if hi < 0.0 && hi != (b1 as f64) {
                b1 -= 1;
            }
            if (b0 as f64) < lo {
                b0 += 1;
            }
            if b0 < 0 {
                b0 = 0;
            }
            if b1 > ny_m1 {
                b1 = ny_m1;
            }
            if b0 > b1 {
                continue;
            }
            self.span_buf.push((a, b0, b1));
        }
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
        if nx == 0 || ny == 0 || nl == 0 || nl > 64 {
            return Err(PyValueError::new_err(
                "UnderpadAstar: invalid grid dimensions (need nx>0, ny>0, 1<=nl<=64)",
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
        Ok(Self {
            nx,
            ny,
            nl,
            ncells,
            x0,
            y0,
            res,
            grid: vec![0u8; total],
            soft: vec![0u8; total],
            soft_owner: vec![NO_OWNER; total],
            has_soft: false,
            search_gen: 0,
            g_gen: vec![0u32; total],
            g_val: vec![0.0f64; total],
            came: vec![NONE_U32; total],
            exp_gen: vec![0u32; total],
            exp_g: vec![0.0f64; total],
            exempt_gen: 0,
            home_gen: vec![0u32; ncells],
            cv_all_gen: vec![0u32; ncells],
            cv_lay_gen: vec![0u32; total],
            pq: BinaryHeap::new(),
            span_buf: Vec::with_capacity(128),
        })
    }

    pub fn block_disk_layer(&mut self, li: usize, x: f64, y: f64, r: f64) -> PyResult<()> {
        if li >= self.nl {
            return Err(PyValueError::new_err("layer index out of bounds"));
        }
        self.compute_disk_spans(x, y, r);
        self.fill_span_buf_layer(li);
        Ok(())
    }

    pub fn block_disk_all(&mut self, x: f64, y: f64, r: f64) {
        self.compute_disk_spans(x, y, r);
        self.fill_span_buf_all();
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
        self.compute_capsule_spans(x0, y0, x1, y1, r);
        self.fill_span_buf_layer(li);
        Ok(())
    }

    pub fn block_segments_batch(
        &mut self,
        segs: Vec<(usize, f64, f64, f64, f64, f64)>,
    ) -> PyResult<()> {
        for (li, x0, y0, x1, y1, r) in segs {
            if li >= self.nl {
                return Err(PyValueError::new_err("layer index out of bounds"));
            }
            self.compute_capsule_spans(x0, y0, x1, y1, r);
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
        self.compute_disk_spans(x, y, r);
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

    pub fn snapshot_grid(&self) -> Vec<u8> {
        self.grid.clone()
    }

    pub fn restore_grid(&mut self, snap: Vec<u8>) -> PyResult<()> {
        if snap.len() != self.grid.len() {
            return Err(PyValueError::new_err("snapshot length mismatch"));
        }
        self.grid = snap;
        Ok(())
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
        let n = (((x1 - x0).abs().max((y1 - y0).abs()) / (self.res * 0.5)).trunc() as i32) + 1;
        let base = li * self.ncells;
        let onx = self.nx as i32;
        let ony = self.ny as i32;
        let ny = self.ny;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let inv_n = 1.0 / (n as f64);
        for i in 0..=n {
            let t = (i as f64) * inv_n;
            let ix = ((x0 + dx * t - self.x0) / self.res + cell_eps).trunc() as i32;
            let iy = ((y0 + dy * t - self.y0) / self.res + cell_eps).trunc() as i32;
            if ix < 0 || ix >= onx || iy < 0 || iy >= ony {
                continue;
            }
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
        if !self.has_soft {
            return Ok(0);
        }
        let n = (((x1 - x0).abs().max((y1 - y0).abs()) / (self.res * 0.5)).trunc() as i32) + 1;
        let base = li * self.ncells;
        let onx = self.nx as i32;
        let ony = self.ny as i32;
        let ny = self.ny;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let inv_n = 1.0 / (n as f64);
        let mut hits = 0usize;
        for i in 0..=n {
            let t = (i as f64) * inv_n;
            let ix = ((x0 + dx * t - self.x0) / self.res + cell_eps).trunc() as i32;
            let iy = ((y0 + dy * t - self.y0) / self.res + cell_eps).trunc() as i32;
            if ix < 0 || ix >= onx || iy < 0 || iy >= ony {
                continue;
            }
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
        let snap = grid.snapshot_grid();
        grid.block_disk_all(0.1, 0.1, 0.1);
        assert_eq!(grid.get_cell(0, 4, 4).unwrap(), 1);
        grid.restore_grid(snap).unwrap();
        assert_eq!(grid.get_cell(0, 4, 4).unwrap(), 0);
    }
}

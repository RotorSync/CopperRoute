//! Uniform-grid 2D spatial index for exact analytical float64 clearance queries.
//!
//! Matches the exact geometry of `py_router/clearance_batch.py` and
//! `py_router/single_ended_routing.py` (`_seg_foreign_seg_dist`,
//! `_seg_foreign_pad_dist`, `_seg_foreign_via_dist`), returning `1e9` when no
//! foreign obstacle lies within `search_r`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustc_hash::FxHashMap;

use crate::types::pack_xy;

/// Sentinel distance returned when no foreign obstacle falls within `search_r`.
pub const NO_OBSTACLE_DIST: f64 = 1e9;

/// Obstacles whose AABB covers more than this many grid cells are stored in a
/// per-layer overflow vector rather than scattered across hundreds of cells.
const LARGE_CELL_THRESHOLD: i64 = 64;

#[derive(Clone, Debug)]
struct SegEntry {
    alive: bool,
    net_id: i64,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    half_w: f64,
    minx: f64,
    maxx: f64,
    miny: f64,
    maxy: f64,
    cx0: i32,
    cy0: i32,
    cx1: i32,
    cy1: i32,
    is_large: bool,
}

#[derive(Clone, Debug)]
struct PadEntry {
    alive: bool,
    net_id: i64,
    cx: f64,
    cy: f64,
    rc: f64,
    rs: f64,
    ihx: f64,
    ihy: f64,
    cr: f64,
    minx: f64,
    maxx: f64,
    miny: f64,
    maxy: f64,
    gx0: i32,
    gy0: i32,
    gx1: i32,
    gy1: i32,
    is_large: bool,
}

#[derive(Clone, Debug)]
struct ViaEntry {
    alive: bool,
    net_id: i64,
    layer_mask: u64,
    x: f64,
    y: f64,
    radius: f64,
    minx: f64,
    maxx: f64,
    miny: f64,
    maxy: f64,
    gx0: i32,
    gy0: i32,
    gx1: i32,
    gy1: i32,
    is_large: bool,
}

#[derive(Default)]
struct LayerGrid {
    segs: Vec<SegEntry>,
    free_segs: Vec<u32>,
    seg_cells: FxHashMap<u64, Vec<u32>>,
    large_segs: Vec<u32>,

    pads: Vec<PadEntry>,
    free_pads: Vec<u32>,
    pad_cells: FxHashMap<u64, Vec<u32>>,
    large_pads: Vec<u32>,
}

#[inline]
fn cell_coord(v: f64, inv_cell: f64) -> i32 {
    let f = (v * inv_cell).floor();
    if f <= (i32::MIN as f64) {
        i32::MIN
    } else if f >= (i32::MAX as f64) {
        i32::MAX
    } else {
        f as i32
    }
}

#[inline]
fn cell_box_count(cx0: i32, cy0: i32, cx1: i32, cy1: i32) -> i64 {
    let w = (cx1 as i64) - (cx0 as i64) + 1;
    let h = (cy1 as i64) - (cy0 as i64) + 1;
    if w <= 0 || h <= 0 {
        return 0;
    }
    w.saturating_mul(h)
}

#[inline]
fn pt_to_seg_dist(px: f64, py: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let l2 = dx * dx + dy * dy;
    if l2 <= 0.0 {
        return (px - x1).hypot(py - y1);
    }
    let t = (((px - x1) * dx + (py - y1) * dy) / l2).clamp(0.0, 1.0);
    (px - (x1 + t * dx)).hypot(py - (y1 + t * dy))
}

/// Exact analytical segment-to-segment centerline distance (0.0 on proper crossing),
/// matching `clearance_batch._capsule_batch_dist`.
#[inline]
pub(crate) fn seg_to_seg_axis_dist(
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
) -> f64 {
    let sdx = x2 - x1;
    let sdy = y2 - y1;
    let hdx = bx - ax;
    let hdy = by - ay;
    let o1 = sdx * (ay - y1) - sdy * (ax - x1);
    let o2 = sdx * (by - y1) - sdy * (bx - x1);
    let o3 = hdx * (y1 - ay) - hdy * (x1 - ax);
    let o4 = hdx * (y2 - ay) - hdy * (x2 - ax);
    if (o1 * o2 < 0.0) && (o3 * o4 < 0.0) {
        return 0.0;
    }
    let d1 = pt_to_seg_dist(ax, ay, x1, y1, x2, y2);
    let d2 = pt_to_seg_dist(bx, by, x1, y1, x2, y2);
    let d3 = pt_to_seg_dist(x1, y1, ax, ay, bx, by);
    let d4 = pt_to_seg_dist(x2, y2, ax, ay, bx, by);
    d1.min(d2).min(d3.min(d4))
}

/// Exact analytical segment-to-rotated-rounded-rect edge distance,
/// matching `single_ended_routing._seg_foreign_pad_dist` and `clearance_batch._seg_foreign_pad_dist_batch`.
#[inline]
pub(crate) fn seg_to_rounded_rect_dist(
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    cx: f64,
    cy: f64,
    ihx: f64,
    ihy: f64,
    cr: f64,
    rc: f64,
    rs: f64,
) -> f64 {
    let ddx1 = x1 - cx;
    let ddy1 = y1 - cy;
    let ddx2 = x2 - cx;
    let ddy2 = y2 - cy;
    let ax = ddx1 * rc + ddy1 * rs;
    let ay = -ddx1 * rs + ddy1 * rc;
    let bx = ddx2 * rc + ddy2 * rs;
    let by = -ddx2 * rs + ddy2 * rc;

    let sdx = bx - ax;
    let sdy = by - ay;

    // Liang-Barsky intersection against inner rect [-ihx, ihx] x [-ihy, ihy].
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    let mut hit = true;
    for &(p, q) in &[
        (-sdx, ax + ihx),
        (sdx, ihx - ax),
        (-sdy, ay + ihy),
        (sdy, ihy - ay),
    ] {
        if p.abs() <= 1e-15 {
            if q < 0.0 {
                hit = false;
                break;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t0 {
                    t0 = r;
                }
            } else if r < t1 {
                t1 = r;
            }
        }
    }
    if hit && t0 <= t1 {
        return -cr;
    }

    // Distance from segment endpoints to inner rect.
    let da = (ax.abs() - ihx).max(0.0).hypot((ay.abs() - ihy).max(0.0));
    let db = (bx.abs() - ihx).max(0.0).hypot((by.abs() - ihy).max(0.0));
    let mut d_inner = da.min(db);

    // Distance from inner rect corners to the segment.
    let seg_len2 = sdx * sdx + sdy * sdy;
    if ihx == 0.0 && ihy == 0.0 {
        let dc = if seg_len2 > 0.0 {
            let t = ((-ax * sdx - ay * sdy) / seg_len2).clamp(0.0, 1.0);
            (ax + t * sdx).hypot(ay + t * sdy)
        } else {
            ax.hypot(ay)
        };
        if dc < d_inner {
            d_inner = dc;
        }
    } else {
        for &sx_sign in &[-1.0f64, 1.0f64] {
            let px = sx_sign * ihx;
            for &sy_sign in &[-1.0f64, 1.0f64] {
                let py = sy_sign * ihy;
                let dc = if seg_len2 > 0.0 {
                    let t = (((px - ax) * sdx + (py - ay) * sdy) / seg_len2).clamp(0.0, 1.0);
                    (px - (ax + t * sdx)).hypot(py - (ay + t * sdy))
                } else {
                    (px - ax).hypot(py - ay)
                };
                if dc < d_inner {
                    d_inner = dc;
                }
            }
        }
    }

    d_inner - cr
}

#[inline]
fn remove_slot_from_cells(
    cells: &mut FxHashMap<u64, Vec<u32>>,
    slot: u32,
    cx0: i32,
    cy0: i32,
    cx1: i32,
    cy1: i32,
) {
    for cx in cx0..=cx1 {
        for cy in cy0..=cy1 {
            let key = pack_xy(cx, cy);
            let mut empty = false;
            if let Some(v) = cells.get_mut(&key) {
                if let Some(pos) = v.iter().position(|&id| id == slot) {
                    v.swap_remove(pos);
                }
                empty = v.is_empty();
            }
            if empty {
                cells.remove(&key);
            }
        }
    }
}

#[inline]
fn insert_slot_into_cells(
    cells: &mut FxHashMap<u64, Vec<u32>>,
    slot: u32,
    cx0: i32,
    cy0: i32,
    cx1: i32,
    cy1: i32,
) {
    for cx in cx0..=cx1 {
        for cy in cy0..=cy1 {
            cells.entry(pack_xy(cx, cy)).or_default().push(slot);
        }
    }
}

#[inline]
fn remove_slot_from_vec(vec: &mut Vec<u32>, slot: u32) {
    if let Some(pos) = vec.iter().position(|&id| id == slot) {
        vec.swap_remove(pos);
    }
}

#[pyclass]
pub struct SpatialClearanceIndex {
    cell_size: f64,
    inv_cell: f64,
    layers: FxHashMap<i32, LayerGrid>,
    seg_lookup: FxHashMap<i64, (i32, u32)>,
    pad_lookup: FxHashMap<(i32, i64), u32>,
    vias: Vec<ViaEntry>,
    free_vias: Vec<u32>,
    via_cells: FxHashMap<u64, Vec<u32>>,
    large_vias: Vec<u32>,
    via_lookup: FxHashMap<i64, u32>,
}

impl SpatialClearanceIndex {
    pub(crate) fn new_inner(cell_size_mm: f64) -> Result<Self, &'static str> {
        if !cell_size_mm.is_finite() || cell_size_mm <= 0.0 {
            return Err("cell_size_mm must be finite and > 0.0");
        }
        Ok(Self {
            cell_size: cell_size_mm,
            inv_cell: 1.0 / cell_size_mm,
            layers: FxHashMap::default(),
            seg_lookup: FxHashMap::default(),
            pad_lookup: FxHashMap::default(),
            vias: Vec::new(),
            free_vias: Vec::new(),
            via_cells: FxHashMap::default(),
            large_vias: Vec::new(),
            via_lookup: FxHashMap::default(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_segment_inner(
        &mut self,
        seg_id: i64,
        net_id: i64,
        layer: i32,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        half_w: f64,
    ) -> Result<(), &'static str> {
        if !x1.is_finite()
            || !y1.is_finite()
            || !x2.is_finite()
            || !y2.is_finite()
            || !half_w.is_finite()
            || half_w < 0.0
        {
            return Err("segment coordinates must be finite and half_w >= 0");
        }
        // Replace existing seg_id cleanly if already present.
        if self.seg_lookup.contains_key(&seg_id) {
            self.remove_segment_inner(seg_id);
        }

        let minx = x1.min(x2) - half_w;
        let maxx = x1.max(x2) + half_w;
        let miny = y1.min(y2) - half_w;
        let maxy = y1.max(y2) + half_w;
        let cx0 = cell_coord(minx, self.inv_cell);
        let cy0 = cell_coord(miny, self.inv_cell);
        let cx1 = cell_coord(maxx, self.inv_cell);
        let cy1 = cell_coord(maxy, self.inv_cell);
        let is_large = cell_box_count(cx0, cy0, cx1, cy1) > LARGE_CELL_THRESHOLD;

        let entry = SegEntry {
            alive: true,
            net_id,
            x1,
            y1,
            x2,
            y2,
            half_w,
            minx,
            maxx,
            miny,
            maxy,
            cx0,
            cy0,
            cx1,
            cy1,
            is_large,
        };

        let grid = self.layers.entry(layer).or_default();
        let slot = if let Some(s) = grid.free_segs.pop() {
            grid.segs[s as usize] = entry;
            s
        } else {
            let s = grid.segs.len() as u32;
            grid.segs.push(entry);
            s
        };
        if is_large {
            grid.large_segs.push(slot);
        } else {
            insert_slot_into_cells(&mut grid.seg_cells, slot, cx0, cy0, cx1, cy1);
        }
        self.seg_lookup.insert(seg_id, (layer, slot));
        Ok(())
    }

    pub(crate) fn remove_segment_inner(&mut self, seg_id: i64) {
        let Some((layer, slot)) = self.seg_lookup.remove(&seg_id) else {
            return;
        };
        let Some(grid) = self.layers.get_mut(&layer) else {
            return;
        };
        let seg = &mut grid.segs[slot as usize];
        if !seg.alive {
            return;
        }
        seg.alive = false;
        let (cx0, cy0, cx1, cy1, is_large) = (seg.cx0, seg.cy0, seg.cx1, seg.cy1, seg.is_large);
        if is_large {
            remove_slot_from_vec(&mut grid.large_segs, slot);
        } else {
            remove_slot_from_cells(&mut grid.seg_cells, slot, cx0, cy0, cx1, cy1);
        }
        grid.free_segs.push(slot);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_pad_inner(
        &mut self,
        pad_id: i64,
        net_id: i64,
        layer: i32,
        cx: f64,
        cy: f64,
        sx: f64,
        sy: f64,
        rot_deg: f64,
        shape: &str,
        corner_r: f64,
    ) -> Result<(), &'static str> {
        if !cx.is_finite()
            || !cy.is_finite()
            || !sx.is_finite()
            || !sy.is_finite()
            || !rot_deg.is_finite()
            || !corner_r.is_finite()
        {
            return Err("pad parameters must be finite");
        }

        // Remove previous entry for (layer, pad_id) if updated.
        if let Some(old_slot) = self.pad_lookup.remove(&(layer, pad_id)) {
            if let Some(grid) = self.layers.get_mut(&layer) {
                let p = &mut grid.pads[old_slot as usize];
                if p.alive {
                    p.alive = false;
                    let (gx0, gy0, gx1, gy1, is_large) =
                        (p.gx0, p.gy0, p.gx1, p.gy1, p.is_large);
                    if is_large {
                        remove_slot_from_vec(&mut grid.large_pads, old_slot);
                    } else {
                        remove_slot_from_cells(&mut grid.pad_cells, old_slot, gx0, gy0, gx1, gy1);
                    }
                    grid.free_pads.push(old_slot);
                }
            }
        }

        let hx = sx.abs() * 0.5;
        let hy = sy.abs() * 0.5;
        let min_half = hx.min(hy);
        let cr = match shape {
            "circle" | "oval" => min_half,
            "roundrect" => corner_r.clamp(0.0, min_half),
            "rect" => 0.0,
            "custom" => {
                return Err("custom polygon pads are not supported by SpatialClearanceIndex; use exact polygon clearance fallback");
            }
            _ => 0.0,
        };
        let (rc, rs, ex, ey) = if rot_deg != 0.0 {
            let rad = rot_deg.to_radians();
            let c = rad.cos();
            let s = rad.sin();
            (
                c,
                s,
                (hx * c).abs() + (hy * s).abs(),
                (hx * s).abs() + (hy * c).abs(),
            )
        } else {
            (1.0, 0.0, hx, hy)
        };
        let ihx = (hx - cr).max(0.0);
        let ihy = (hy - cr).max(0.0);

        let minx = cx - ex;
        let maxx = cx + ex;
        let miny = cy - ey;
        let maxy = cy + ey;
        let gx0 = cell_coord(minx, self.inv_cell);
        let gy0 = cell_coord(miny, self.inv_cell);
        let gx1 = cell_coord(maxx, self.inv_cell);
        let gy1 = cell_coord(maxy, self.inv_cell);
        let is_large = cell_box_count(gx0, gy0, gx1, gy1) > LARGE_CELL_THRESHOLD;

        let entry = PadEntry {
            alive: true,
            net_id,
            cx,
            cy,
            rc,
            rs,
            ihx,
            ihy,
            cr,
            minx,
            maxx,
            miny,
            maxy,
            gx0,
            gy0,
            gx1,
            gy1,
            is_large,
        };

        let grid = self.layers.entry(layer).or_default();
        let slot = if let Some(s) = grid.free_pads.pop() {
            grid.pads[s as usize] = entry;
            s
        } else {
            let s = grid.pads.len() as u32;
            grid.pads.push(entry);
            s
        };
        if is_large {
            grid.large_pads.push(slot);
        } else {
            insert_slot_into_cells(&mut grid.pad_cells, slot, gx0, gy0, gx1, gy1);
        }
        self.pad_lookup.insert((layer, pad_id), slot);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_via_inner(
        &mut self,
        via_id: i64,
        net_id: i64,
        layer_mask: i64,
        x: f64,
        y: f64,
        half_d: f64,
        drill_r: f64,
    ) -> Result<(), &'static str> {
        if !x.is_finite()
            || !y.is_finite()
            || !half_d.is_finite()
            || !drill_r.is_finite()
            || half_d < 0.0
            || drill_r < 0.0
        {
            return Err("via parameters must be finite and radii >= 0");
        }

        if let Some(old_slot) = self.via_lookup.remove(&via_id) {
            let v = &mut self.vias[old_slot as usize];
            if v.alive {
                v.alive = false;
                let (gx0, gy0, gx1, gy1, is_large) = (v.gx0, v.gy0, v.gx1, v.gy1, v.is_large);
                if is_large {
                    remove_slot_from_vec(&mut self.large_vias, old_slot);
                } else {
                    remove_slot_from_cells(&mut self.via_cells, old_slot, gx0, gy0, gx1, gy1);
                }
                self.free_vias.push(old_slot);
            }
        }

        let radius = half_d.max(drill_r);
        let minx = x - radius;
        let maxx = x + radius;
        let miny = y - radius;
        let maxy = y + radius;
        let gx0 = cell_coord(minx, self.inv_cell);
        let gy0 = cell_coord(miny, self.inv_cell);
        let gx1 = cell_coord(maxx, self.inv_cell);
        let gy1 = cell_coord(maxy, self.inv_cell);
        let is_large = cell_box_count(gx0, gy0, gx1, gy1) > LARGE_CELL_THRESHOLD;

        let entry = ViaEntry {
            alive: true,
            net_id,
            layer_mask: layer_mask as u64,
            x,
            y,
            radius,
            minx,
            maxx,
            miny,
            maxy,
            gx0,
            gy0,
            gx1,
            gy1,
            is_large,
        };

        let slot = if let Some(s) = self.free_vias.pop() {
            self.vias[s as usize] = entry;
            s
        } else {
            let s = self.vias.len() as u32;
            self.vias.push(entry);
            s
        };
        if is_large {
            self.large_vias.push(slot);
        } else {
            insert_slot_into_cells(&mut self.via_cells, slot, gx0, gy0, gx1, gy1);
        }
        self.via_lookup.insert(via_id, slot);
        Ok(())
    }


    #[allow(clippy::too_many_arguments)]
    pub(crate) fn min_foreign_seg_dist_inner(
        &self,
        net_id: i64,
        layer: i32,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        search_r: f64,
    ) -> Result<f64, &'static str> {
        if !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite()
            || search_r.is_nan() || search_r < 0.0
        {
            return Err("query coordinates must be finite and search_r >= 0 (not NaN)");
        }
        let Some(grid) = self.layers.get(&layer) else {
            return Ok(NO_OBSTACLE_DIST);
        };
        if grid.seg_cells.is_empty() && grid.large_segs.is_empty() {
            return Ok(NO_OBSTACLE_DIST);
        }
        let unbounded = search_r.is_infinite();
        let qminx = if unbounded { f64::NEG_INFINITY } else { x1.min(x2) - search_r };
        let qmaxx = if unbounded { f64::INFINITY } else { x1.max(x2) + search_r };
        let qminy = if unbounded { f64::NEG_INFINITY } else { y1.min(y2) - search_r };
        let qmaxy = if unbounded { f64::INFINITY } else { y1.max(y2) + search_r };

        let mut best = f64::INFINITY;
        let mut found = false;

        let use_full_scan = if unbounded {
            true
        } else {
            let qcx0 = cell_coord(qminx, self.inv_cell);
            let qcy0 = cell_coord(qminy, self.inv_cell);
            let qcx1 = cell_coord(qmaxx, self.inv_cell);
            let qcy1 = cell_coord(qmaxy, self.inv_cell);
            cell_box_count(qcx0, qcy0, qcx1, qcy1) > grid.seg_cells.len() as i64
        };

        if use_full_scan {
            for seg in &grid.segs {
                if !seg.alive || seg.net_id == net_id {
                    continue;
                }
                if !unbounded && (seg.maxx < qminx || seg.minx > qmaxx || seg.maxy < qminy || seg.miny > qmaxy) {
                    continue;
                }
                let d = seg_to_seg_axis_dist(x1, y1, x2, y2, seg.x1, seg.y1, seg.x2, seg.y2) - seg.half_w;
                if d < best {
                    best = d;
                    found = true;
                }
            }
        } else {
            let qcx0 = cell_coord(qminx, self.inv_cell);
            let qcy0 = cell_coord(qminy, self.inv_cell);
            let qcx1 = cell_coord(qmaxx, self.inv_cell);
            let qcy1 = cell_coord(qmaxy, self.inv_cell);
            for cx in qcx0..=qcx1 {
                for cy in qcy0..=qcy1 {
                    let Some(slots) = grid.seg_cells.get(&pack_xy(cx, cy)) else {
                        continue;
                    };
                    for &slot in slots {
                        let seg = &grid.segs[slot as usize];
                        if !seg.alive || seg.net_id == net_id {
                            continue;
                        }
                        if cx != seg.cx0.max(qcx0) || cy != seg.cy0.max(qcy0) {
                            continue;
                        }
                        if seg.maxx < qminx || seg.minx > qmaxx || seg.maxy < qminy || seg.miny > qmaxy {
                            continue;
                        }
                        let d = seg_to_seg_axis_dist(x1, y1, x2, y2, seg.x1, seg.y1, seg.x2, seg.y2) - seg.half_w;
                        if d < best {
                            best = d;
                            found = true;
                        }
                    }
                }
            }
            for &slot in &grid.large_segs {
                let seg = &grid.segs[slot as usize];
                if !seg.alive || seg.net_id == net_id {
                    continue;
                }
                if seg.maxx < qminx || seg.minx > qmaxx || seg.maxy < qminy || seg.miny > qmaxy {
                    continue;
                }
                let d = seg_to_seg_axis_dist(x1, y1, x2, y2, seg.x1, seg.y1, seg.x2, seg.y2) - seg.half_w;
                if d < best {
                    best = d;
                    found = true;
                }
            }
        }

        Ok(if found { best } else { NO_OBSTACLE_DIST })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn min_foreign_pad_dist_inner(
        &self,
        net_id: i64,
        layer: i32,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        search_r: f64,
    ) -> Result<f64, &'static str> {
        if !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite()
            || search_r.is_nan() || search_r < 0.0
        {
            return Err("query coordinates must be finite and search_r >= 0 (not NaN)");
        }
        let Some(grid) = self.layers.get(&layer) else {
            return Ok(NO_OBSTACLE_DIST);
        };
        if grid.pad_cells.is_empty() && grid.large_pads.is_empty() {
            return Ok(NO_OBSTACLE_DIST);
        }
        let unbounded = search_r.is_infinite();
        let qminx = if unbounded { f64::NEG_INFINITY } else { x1.min(x2) - search_r };
        let qmaxx = if unbounded { f64::INFINITY } else { x1.max(x2) + search_r };
        let qminy = if unbounded { f64::NEG_INFINITY } else { y1.min(y2) - search_r };
        let qmaxy = if unbounded { f64::INFINITY } else { y1.max(y2) + search_r };

        let mut best = f64::INFINITY;
        let mut found = false;

        let use_full_scan = if unbounded {
            true
        } else {
            let qcx0 = cell_coord(qminx, self.inv_cell);
            let qcy0 = cell_coord(qminy, self.inv_cell);
            let qcx1 = cell_coord(qmaxx, self.inv_cell);
            let qcy1 = cell_coord(qmaxy, self.inv_cell);
            cell_box_count(qcx0, qcy0, qcx1, qcy1) > grid.pad_cells.len() as i64
        };

        if use_full_scan {
            for pad in &grid.pads {
                if !pad.alive || pad.net_id == net_id {
                    continue;
                }
                if !unbounded && (pad.maxx < qminx || pad.minx > qmaxx || pad.maxy < qminy || pad.miny > qmaxy) {
                    continue;
                }
                let d = seg_to_rounded_rect_dist(
                    x1, y1, x2, y2, pad.cx, pad.cy, pad.ihx, pad.ihy, pad.cr, pad.rc, pad.rs,
                );
                if d < best {
                    best = d;
                    found = true;
                }
            }
        } else {
            let qcx0 = cell_coord(qminx, self.inv_cell);
            let qcy0 = cell_coord(qminy, self.inv_cell);
            let qcx1 = cell_coord(qmaxx, self.inv_cell);
            let qcy1 = cell_coord(qmaxy, self.inv_cell);
            for cx in qcx0..=qcx1 {
                for cy in qcy0..=qcy1 {
                    let Some(slots) = grid.pad_cells.get(&pack_xy(cx, cy)) else {
                        continue;
                    };
                    for &slot in slots {
                        let pad = &grid.pads[slot as usize];
                        if !pad.alive || pad.net_id == net_id {
                            continue;
                        }
                        if cx != pad.gx0.max(qcx0) || cy != pad.gy0.max(qcy0) {
                            continue;
                        }
                        if pad.maxx < qminx || pad.minx > qmaxx || pad.maxy < qminy || pad.miny > qmaxy {
                            continue;
                        }
                        let d = seg_to_rounded_rect_dist(
                            x1, y1, x2, y2, pad.cx, pad.cy, pad.ihx, pad.ihy, pad.cr, pad.rc, pad.rs,
                        );
                        if d < best {
                            best = d;
                            found = true;
                        }
                    }
                }
            }
            for &slot in &grid.large_pads {
                let pad = &grid.pads[slot as usize];
                if !pad.alive || pad.net_id == net_id {
                    continue;
                }
                if pad.maxx < qminx || pad.minx > qmaxx || pad.maxy < qminy || pad.miny > qmaxy {
                    continue;
                }
                let d = seg_to_rounded_rect_dist(
                    x1, y1, x2, y2, pad.cx, pad.cy, pad.ihx, pad.ihy, pad.cr, pad.rc, pad.rs,
                );
                if d < best {
                    best = d;
                    found = true;
                }
            }
        }

        Ok(if found { best } else { NO_OBSTACLE_DIST })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn min_foreign_via_dist_inner(
        &self,
        net_id: i64,
        layer_bit: i64,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        search_r: f64,
    ) -> Result<f64, &'static str> {
        if !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite()
            || search_r.is_nan() || search_r < 0.0
        {
            return Err("query coordinates must be finite and search_r >= 0 (not NaN)");
        }
        if self.via_cells.is_empty() && self.large_vias.is_empty() {
            return Ok(NO_OBSTACLE_DIST);
        }
        let lbit = layer_bit as u64;
        if lbit == 0 {
            return Ok(NO_OBSTACLE_DIST);
        }
        let unbounded = search_r.is_infinite();
        let qminx = if unbounded { f64::NEG_INFINITY } else { x1.min(x2) - search_r };
        let qmaxx = if unbounded { f64::INFINITY } else { x1.max(x2) + search_r };
        let qminy = if unbounded { f64::NEG_INFINITY } else { y1.min(y2) - search_r };
        let qmaxy = if unbounded { f64::INFINITY } else { y1.max(y2) + search_r };

        let mut best = f64::INFINITY;
        let mut found = false;

        let use_full_scan = if unbounded {
            true
        } else {
            let qcx0 = cell_coord(qminx, self.inv_cell);
            let qcy0 = cell_coord(qminy, self.inv_cell);
            let qcx1 = cell_coord(qmaxx, self.inv_cell);
            let qcy1 = cell_coord(qmaxy, self.inv_cell);
            cell_box_count(qcx0, qcy0, qcx1, qcy1) > self.via_cells.len() as i64
        };

        if use_full_scan {
            for via in &self.vias {
                if !via.alive || via.net_id == net_id || (via.layer_mask & lbit) == 0 {
                    continue;
                }
                if !unbounded && (via.maxx < qminx || via.minx > qmaxx || via.maxy < qminy || via.miny > qmaxy) {
                    continue;
                }
                let d = pt_to_seg_dist(via.x, via.y, x1, y1, x2, y2) - via.radius;
                if d < best {
                    best = d;
                    found = true;
                }
            }
        } else {
            let qcx0 = cell_coord(qminx, self.inv_cell);
            let qcy0 = cell_coord(qminy, self.inv_cell);
            let qcx1 = cell_coord(qmaxx, self.inv_cell);
            let qcy1 = cell_coord(qmaxy, self.inv_cell);
            for cx in qcx0..=qcx1 {
                for cy in qcy0..=qcy1 {
                    let Some(slots) = self.via_cells.get(&pack_xy(cx, cy)) else {
                        continue;
                    };
                    for &slot in slots {
                        let via = &self.vias[slot as usize];
                        if !via.alive || via.net_id == net_id || (via.layer_mask & lbit) == 0 {
                            continue;
                        }
                        if cx != via.gx0.max(qcx0) || cy != via.gy0.max(qcy0) {
                            continue;
                        }
                        if via.maxx < qminx || via.minx > qmaxx || via.maxy < qminy || via.miny > qmaxy {
                            continue;
                        }
                        let d = pt_to_seg_dist(via.x, via.y, x1, y1, x2, y2) - via.radius;
                        if d < best {
                            best = d;
                            found = true;
                        }
                    }
                }
            }
            for &slot in &self.large_vias {
                let via = &self.vias[slot as usize];
                if !via.alive || via.net_id == net_id || (via.layer_mask & lbit) == 0 {
                    continue;
                }
                if via.maxx < qminx || via.minx > qmaxx || via.maxy < qminy || via.miny > qmaxy {
                    continue;
                }
                let d = pt_to_seg_dist(via.x, via.y, x1, y1, x2, y2) - via.radius;
                if d < best {
                    best = d;
                    found = true;
                }
            }
        }

        Ok(if found { best } else { NO_OBSTACLE_DIST })
    }
}

#[pymethods]
impl SpatialClearanceIndex {
    #[new]
    #[pyo3(signature = (cell_size_mm=2.0))]
    pub fn new(cell_size_mm: f64) -> PyResult<Self> {
        Self::new_inner(cell_size_mm).map_err(PyValueError::new_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_segment(
        &mut self,
        seg_id: i64,
        net_id: i64,
        layer: i32,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        half_w: f64,
    ) -> PyResult<()> {
        self.add_segment_inner(seg_id, net_id, layer, x1, y1, x2, y2, half_w)
            .map_err(PyValueError::new_err)
    }

    pub fn remove_segment(&mut self, seg_id: i64) {
        self.remove_segment_inner(seg_id);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_pad(
        &mut self,
        pad_id: i64,
        net_id: i64,
        layer: i32,
        cx: f64,
        cy: f64,
        sx: f64,
        sy: f64,
        rot_deg: f64,
        shape: &str,
        corner_r: f64,
    ) -> PyResult<()> {
        self.add_pad_inner(pad_id, net_id, layer, cx, cy, sx, sy, rot_deg, shape, corner_r)
            .map_err(PyValueError::new_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_via(
        &mut self,
        via_id: i64,
        net_id: i64,
        layer_mask: i64,
        x: f64,
        y: f64,
        half_d: f64,
        drill_r: f64,
    ) -> PyResult<()> {
        self.add_via_inner(via_id, net_id, layer_mask, x, y, half_d, drill_r)
            .map_err(PyValueError::new_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn min_foreign_seg_dist(
        &self,
        net_id: i64,
        layer: i32,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        search_r: f64,
    ) -> PyResult<f64> {
        self.min_foreign_seg_dist_inner(net_id, layer, x1, y1, x2, y2, search_r)
            .map_err(PyValueError::new_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn min_foreign_pad_dist(
        &self,
        net_id: i64,
        layer: i32,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        search_r: f64,
    ) -> PyResult<f64> {
        self.min_foreign_pad_dist_inner(net_id, layer, x1, y1, x2, y2, search_r)
            .map_err(PyValueError::new_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn min_foreign_via_dist(
        &self,
        net_id: i64,
        layer_bit: i64,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        search_r: f64,
    ) -> PyResult<f64> {
        self.min_foreign_via_dist_inner(net_id, layer_bit, x1, y1, x2, y2, search_r)
            .map_err(PyValueError::new_err)
    }

    pub fn remove_via(&mut self, via_id: i64) {
        let Some(slot) = self.via_lookup.remove(&via_id) else {
            return;
        };
        let v = &mut self.vias[slot as usize];
        if !v.alive {
            return;
        }
        v.alive = false;
        let (gx0, gy0, gx1, gy1, is_large) = (v.gx0, v.gy0, v.gx1, v.gy1, v.is_large);
        if is_large {
            remove_slot_from_vec(&mut self.large_vias, slot);
        } else {
            remove_slot_from_cells(&mut self.via_cells, slot, gx0, gy0, gx1, gy1);
        }
        self.free_vias.push(slot);
    }

    pub fn segment_count(&self) -> usize {
        self.seg_lookup.len()
    }

    pub fn pad_count(&self) -> usize {
        self.pad_lookup.len()
    }

    pub fn via_count(&self) -> usize {
        self.via_lookup.len()
    }

    pub fn cell_size_mm(&self) -> f64 {
        self.cell_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn f64_range(&mut self, lo: f64, hi: f64) -> f64 {
            let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
            lo + u * (hi - lo)
        }
        fn i64_range(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next_u64() % ((hi - lo + 1) as u64)) as i64
        }
    }

    #[test]
    fn spatial_clearance_fuzz_vs_bruteforce() {
        let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
        let mut idx = SpatialClearanceIndex::new_inner(2.0).unwrap();

        let mut segs: Vec<(i64, i64, i32, f64, f64, f64, f64, f64)> = Vec::new();
        for sid in 0..80i64 {
            let net = rng.i64_range(1, 8);
            let layer = rng.i64_range(0, 3) as i32;
            let x1 = rng.f64_range(-20.0, 20.0);
            let y1 = rng.f64_range(-20.0, 20.0);
            // Include both short and long (>16mm -> large_segs) segments
            let span = if sid % 15 == 0 { 25.0 } else { 4.0 };
            let x2 = x1 + rng.f64_range(-span, span);
            let y2 = y1 + rng.f64_range(-span, span);
            let hw = rng.f64_range(0.05, 0.5);
            idx.add_segment_inner(sid, net, layer, x1, y1, x2, y2, hw).unwrap();
            segs.push((sid, net, layer, x1, y1, x2, y2, hw));
        }

        // Remove 20 segments and re-add 10 to exercise O(1) incremental updates
        for sid in 0..20i64 {
            idx.remove_segment_inner(sid);
        }
        segs.retain(|s| s.0 >= 20);
        for sid in 0..10i64 {
            let net = rng.i64_range(1, 8);
            let layer = rng.i64_range(0, 3) as i32;
            let x1 = rng.f64_range(-20.0, 20.0);
            let y1 = rng.f64_range(-20.0, 20.0);
            let x2 = x1 + rng.f64_range(-3.0, 3.0);
            let y2 = y1 + rng.f64_range(-3.0, 3.0);
            let hw = rng.f64_range(0.05, 0.4);
            idx.add_segment_inner(sid, net, layer, x1, y1, x2, y2, hw).unwrap();
            segs.push((sid, net, layer, x1, y1, x2, y2, hw));
        }

        let shapes = ["circle", "oval", "roundrect", "rect"];
        let mut pads: Vec<(i64, i64, i32, f64, f64, f64, f64, f64, &str, f64)> = Vec::new();
        for pid in 0..60i64 {
            let net = rng.i64_range(1, 8);
            let layer = rng.i64_range(0, 3) as i32;
            let cx = rng.f64_range(-20.0, 20.0);
            let cy = rng.f64_range(-20.0, 20.0);
            let sx = rng.f64_range(0.2, 3.0);
            let sy = rng.f64_range(0.2, 3.0);
            let rot = rng.f64_range(-180.0, 180.0);
            let shape = shapes[(rng.next_u64() % 4) as usize];
            let cr = match shape {
                "circle" | "oval" => sx.min(sy) * 0.5,
                "roundrect" => rng.f64_range(0.0, 0.5) * sx.min(sy),
                _ => 0.0,
            };
            idx.add_pad_inner(pid, net, layer, cx, cy, sx, sy, rot, shape, cr).unwrap();
            pads.push((pid, net, layer, cx, cy, sx, sy, rot, shape, cr));
        }

        let mut vias: Vec<(i64, i64, u64, f64, f64, f64)> = Vec::new();
        for vid in 0..50i64 {
            let net = rng.i64_range(1, 8);
            let lmask = (rng.next_u64() & 0xF) | 1;
            let x = rng.f64_range(-20.0, 20.0);
            let y = rng.f64_range(-20.0, 20.0);
            let hd = rng.f64_range(0.15, 0.5);
            let dr = rng.f64_range(0.05, hd);
            idx.add_via_inner(vid, net, lmask as i64, x, y, hd, dr).unwrap();
            vias.push((vid, net, lmask, x, y, hd.max(dr)));
        }

        for _ in 0..1000 {
            let net = rng.i64_range(1, 8);
            let layer = rng.i64_range(0, 3) as i32;
            let x1 = rng.f64_range(-22.0, 22.0);
            let y1 = rng.f64_range(-22.0, 22.0);
            let x2 = x1 + rng.f64_range(-5.0, 5.0);
            let y2 = y1 + rng.f64_range(-5.0, 5.0);
            let sr = rng.f64_range(0.5, 4.0);
            let qminx = x1.min(x2) - sr;
            let qmaxx = x1.max(x2) + sr;
            let qminy = y1.min(y2) - sr;
            let qmaxy = y1.max(y2) + sr;

            // Brute-force seg
            let mut bf_seg = f64::INFINITY;
            for &(_, snet, sl, ax, ay, bx, by, hw) in &segs {
                if snet == net || sl != layer { continue; }
                if ax.max(bx) + hw < qminx || ax.min(bx) - hw > qmaxx
                    || ay.max(by) + hw < qminy || ay.min(by) - hw > qmaxy { continue; }
                let d = seg_to_seg_axis_dist(x1, y1, x2, y2, ax, ay, bx, by) - hw;
                if d < bf_seg { bf_seg = d; }
            }
            let bf_seg = if bf_seg.is_finite() { bf_seg } else { NO_OBSTACLE_DIST };
            let got_seg = idx.min_foreign_seg_dist_inner(net, layer, x1, y1, x2, y2, sr).unwrap();
            assert!((got_seg - bf_seg).abs() <= 1e-12, "seg mismatch: got {} vs {}", got_seg, bf_seg);

            // Brute-force pad
            let mut bf_pad = f64::INFINITY;
            for &(_, pnet, pl, cx, cy, sx, sy, rot, _sh, cr) in &pads {
                if pnet == net || pl != layer { continue; }
                let hx = sx * 0.5;
                let hy = sy * 0.5;
                let rad = rot.to_radians();
                let (c, s) = if rot != 0.0 { (rad.cos(), rad.sin()) } else { (1.0, 0.0) };
                let ex = (hx * c).abs() + (hy * s).abs();
                let ey = (hx * s).abs() + (hy * c).abs();
                if cx + ex < qminx || cx - ex > qmaxx || cy + ey < qminy || cy - ey > qmaxy { continue; }
                let d = seg_to_rounded_rect_dist(x1, y1, x2, y2, cx, cy, (hx - cr).max(0.0), (hy - cr).max(0.0), cr, c, s);
                if d < bf_pad { bf_pad = d; }
            }
            let bf_pad = if bf_pad.is_finite() { bf_pad } else { NO_OBSTACLE_DIST };
            let got_pad = idx.min_foreign_pad_dist_inner(net, layer, x1, y1, x2, y2, sr).unwrap();
            assert!((got_pad - bf_pad).abs() <= 1e-12, "pad mismatch: got {} vs {}", got_pad, bf_pad);

            // Brute-force via
            let lbit = 1i64 << layer;
            let mut bf_via = f64::INFINITY;
            for &(_, vnet, lmask, vx, vy, rad) in &vias {
                if vnet == net || (lmask & (lbit as u64)) == 0 { continue; }
                if vx + rad < qminx || vx - rad > qmaxx || vy + rad < qminy || vy - rad > qmaxy { continue; }
                let d = pt_to_seg_dist(vx, vy, x1, y1, x2, y2) - rad;
                if d < bf_via { bf_via = d; }
            }
            let bf_via = if bf_via.is_finite() { bf_via } else { NO_OBSTACLE_DIST };
            let got_via = idx.min_foreign_via_dist_inner(net, lbit, x1, y1, x2, y2, sr).unwrap();
            assert!((got_via - bf_via).abs() <= 1e-12, "via mismatch: got {} vs {}", got_via, bf_via);
        }
    }
}

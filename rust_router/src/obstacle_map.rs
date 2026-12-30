//! Grid-based obstacle map for PCB routing.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use pyo3::exceptions::PyValueError;
use std::mem::align_of;
use pyo3::prelude::*;
use pyo3::types::PyAny;
use numpy::IntoPyArray;
use numpy::npyffi::{NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS};
use numpy::{PyArray2, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods};

#[inline(always)]
fn is_strictly_aligned_c_i32(untyped: &Bound<'_, PyUntypedArray>) -> bool {
    let ptr = untyped.as_array_ptr();
    let (flags, data) = unsafe { ((*ptr).flags, (*ptr).data as usize) };
    (flags & NPY_ARRAY_ALIGNED) != 0
        && (flags & NPY_ARRAY_C_CONTIGUOUS) != 0
        && (data % align_of::<i32>()) == 0
}

#[inline(always)]
fn is_signed_int32_dtype(untyped: &Bound<'_, PyUntypedArray>) -> bool {
    let dt = untyped.dtype();
    let ptr = dt.as_dtype_ptr();
    let kind = unsafe { (*ptr).kind };
    kind == (b'i' as std::os::raw::c_char) && dt.itemsize() == 4
}

/// Validate and normalize `obj` into a strictly pointer-aligned C-contiguous
/// native-endian 2D `int32` NumPy array with exactly `expected_cols` columns.
/// Strictly requires signed 32-bit integer dtype (no silent narrowing from
/// int64/uint64 or float/NaN casts). Returns `Ok(None)` for empty
/// `(0, expected_cols)` arrays without constructing an unaligned typed view.
fn as_aligned_c_i32_2d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_cols: usize,
) -> PyResult<Option<PyReadonlyArray2<'py, i32>>> {
    let untyped = obj.downcast::<PyUntypedArray>().map_err(|_| {
        PyValueError::new_err(format!("{name}: expected a 2D int32 numpy array"))
    })?;
    if !is_signed_int32_dtype(untyped) {
        return Err(PyValueError::new_err(format!(
            "{name}: expected int32 dtype (refusing narrowing/float cast)"
        )));
    }
    if untyped.ndim() != 2 || untyped.shape()[1] != expected_cols {
        return Err(PyValueError::new_err(format!(
            "{name}: expected shape (N, {expected_cols})"
        )));
    }
    if untyped.shape()[0] == 0 {
        return Ok(None);
    }
    if is_strictly_aligned_c_i32(untyped) {
        if let Ok(typed) = obj.downcast::<PyArray2<i32>>() {
            return Ok(Some(typed.readonly()));
        }
    }
    // Lossless normalization of endianness/striding/alignment for verified int32 arrays.
    let np = py.import("numpy")?;
    let arr = np.call_method1("require", (obj, np.getattr("int32")?, ("C", "A")))?;
    let u2 = arr
        .downcast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected a 2D int32 array")))?;
    let arr_owned = if is_strictly_aligned_c_i32(u2) {
        arr
    } else {
        arr.call_method0("copy")?
    };
    let typed = arr_owned
        .downcast::<PyArray2<i32>>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected a 2D int32 array")))?;
    if !is_strictly_aligned_c_i32(typed.as_untyped()) {
        return Err(PyValueError::new_err(format!(
            "{name}: unable to materialize aligned int32 array"
        )));
    }
    Ok(Some(typed.readonly()))
}
use rustc_hash::{FxHashMap, FxHashSet};

use crate::types::{pack_xy, unpack_xy};

static NEXT_OBS_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_obs_id() -> u64 {
    NEXT_OBS_ID.fetch_add(1, AtomicOrdering::Relaxed)
}

/// Compact dense 2D directory mapping tile `(tx, ty)` -> `u32` tile index
/// (`u32::MAX` = absent). Covers `[min_tx .. min_tx + w, min_ty .. min_ty + h]`
/// up to `TILE_DIR_MAX_ENTRIES` (131,072 entries = 512 KB), overflowing far
/// outliers seamlessly into `overflow` so lookups are O(1) array loads on all
/// real boards and 100% exact across all i32 coordinates.
const TILE_DIR_GROW_MARGIN: i32 = 8;
const TILE_DIR_MAX_ENTRIES: i64 = 1 << 17; // 131,072 entries (512 KB)

#[derive(Clone)]
struct DenseTileDir {
    min_tx: i32,
    min_ty: i32,
    w: i32,
    h: i32,
    entries: Vec<u32>,
    overflow: FxHashMap<u64, u32>,
}

impl DenseTileDir {
    #[inline]
    fn new() -> Self {
        Self {
            min_tx: 0,
            min_ty: 0,
            w: 0,
            h: 0,
            entries: Vec::new(),
            overflow: FxHashMap::default(),
        }
    }

    #[inline]
    fn get(&self, tx: i32, ty: i32) -> Option<u32> {
        let dx = tx.wrapping_sub(self.min_tx) as u32;
        let dy = ty.wrapping_sub(self.min_ty) as u32;
        if dx < self.w as u32 && dy < self.h as u32 {
            let v = self.entries[dy as usize * self.w as usize + dx as usize];
            if v != u32::MAX {
                return Some(v);
            }
            return None;
        }
        if !self.overflow.is_empty() {
            self.overflow.get(&pack_xy(tx, ty)).copied()
        } else {
            None
        }
    }

    #[inline]
    fn insert(&mut self, tx: i32, ty: i32, val: u32) {
        let dx = tx.wrapping_sub(self.min_tx) as u32;
        let dy = ty.wrapping_sub(self.min_ty) as u32;
        if dx < self.w as u32 && dy < self.h as u32 {
            self.entries[dy as usize * self.w as usize + dx as usize] = val;
            return;
        }
        self.insert_slow(tx, ty, val);
    }

    #[cold]
    fn insert_slow(&mut self, tx: i32, ty: i32, val: u32) {
        let compute = |mx: i32, my: i32| -> Option<(i32, i32, i32, i32)> {
            let (mut nmin_x, mut nmin_y, mut nmax_x, mut nmax_y) = (
                tx.saturating_sub(mx),
                ty.saturating_sub(my),
                tx.saturating_add(mx),
                ty.saturating_add(my),
            );
            if self.w > 0 {
                let old_max_x = (self.min_tx as i64 + self.w as i64 - 1) as i32;
                let old_max_y = (self.min_ty as i64 + self.h as i64 - 1) as i32;
                nmin_x = nmin_x.min(self.min_tx);
                nmin_y = nmin_y.min(self.min_ty);
                nmax_x = nmax_x.max(old_max_x);
                nmax_y = nmax_y.max(old_max_y);
            }
            let nw = nmax_x as i64 - nmin_x as i64 + 1;
            let nh = nmax_y as i64 - nmin_y as i64 + 1;
            if nw <= 0 || nh <= 0 || nw > i32::MAX as i64 || nh > i32::MAX as i64 {
                return None;
            }
            if nw.saturating_mul(nh) > TILE_DIR_MAX_ENTRIES {
                return None;
            }
            Some((nmin_x, nmin_y, nw as i32, nh as i32))
        };

        let mx = (self.w / 2).max(TILE_DIR_GROW_MARGIN);
        let my = (self.h / 2).max(TILE_DIR_GROW_MARGIN);
        let Some((new_min_x, new_min_y, new_w, new_h)) = compute(mx, my)
            .or_else(|| compute(TILE_DIR_GROW_MARGIN, TILE_DIR_GROW_MARGIN))
            .or_else(|| compute(0, 0))
        else {
            self.overflow.insert(pack_xy(tx, ty), val);
            return;
        };

        let mut new_entries = vec![u32::MAX; new_w as usize * new_h as usize];
        if self.w > 0 {
            let x_shift = (self.min_tx as i64 - new_min_x as i64) as usize;
            let y_shift = (self.min_ty as i64 - new_min_y as i64) as usize;
            let old_w = self.w as usize;
            let old_h = self.h as usize;
            let nw = new_w as usize;
            for dy in 0..old_h {
                let src = dy * old_w;
                let dst = (dy + y_shift) * nw + x_shift;
                new_entries[dst..dst + old_w].copy_from_slice(&self.entries[src..src + old_w]);
            }
        }
        self.min_tx = new_min_x;
        self.min_ty = new_min_y;
        self.w = new_w;
        self.h = new_h;
        self.entries = new_entries;

        if !self.overflow.is_empty() {
            let mut migrated = Vec::new();
            for (&k, &v) in &self.overflow {
                let (ox, oy) = unpack_xy(k);
                let dx = ox.wrapping_sub(self.min_tx) as u32;
                let dy = oy.wrapping_sub(self.min_ty) as u32;
                if dx < self.w as u32 && dy < self.h as u32 {
                    self.entries[dy as usize * self.w as usize + dx as usize] = v;
                    migrated.push(k);
                }
            }
            for k in migrated {
                self.overflow.remove(&k);
            }
        }

        let dx = tx.wrapping_sub(self.min_tx) as u32;
        let dy = ty.wrapping_sub(self.min_ty) as u32;
        if dx < self.w as u32 && dy < self.h as u32 {
            self.entries[dy as usize * self.w as usize + dx as usize] = val;
        } else {
            self.overflow.insert(pack_xy(tx, ty), val);
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.min_tx = 0;
        self.min_ty = 0;
        self.w = 0;
        self.h = 0;
        self.entries.clear();
        self.overflow.clear();
    }

    #[inline]
    fn shrink_to_fit(&mut self) {
        self.entries.shrink_to_fit();
        self.overflow.shrink_to_fit();
    }

    #[inline]
    fn for_each<F: FnMut(i32, i32, u32)>(&self, mut f: F) {
        if self.w > 0 && self.h > 0 {
            let w = self.w as usize;
            let h = self.h as usize;
            for dy in 0..h {
                let ty = self.min_ty.wrapping_add(dy as i32);
                let row = dy * w;
                for dx in 0..w {
                    let v = self.entries[row + dx];
                    if v != u32::MAX {
                        f(self.min_tx.wrapping_add(dx as i32), ty, v);
                    }
                }
            }
        }
        for (&k, &v) in &self.overflow {
            let (tx, ty) = unpack_xy(k);
            f(tx, ty, v);
        }
    }
}

/// Inclusive 16x16 tile window for `GridObstacleMap::clone_window`.
#[derive(Clone, Copy)]
struct Window16 {
    tx0: i32,
    ty0: i32,
    tx1: i32,
    ty1: i32,
}

impl Window16 {
    #[inline]
    fn contains(self, tx: i32, ty: i32) -> bool {
        tx >= self.tx0 && tx <= self.tx1 && ty >= self.ty0 && ty <= self.ty1
    }

    #[inline]
    fn visit(
        self,
        dir: &DenseTileDir,
        coords: &[(i32, i32)],
        mut f: impl FnMut(i32, i32, usize),
    ) {
        let w = self.tx1 as i64 - self.tx0 as i64 + 1;
        let h = self.ty1 as i64 - self.ty0 as i64 + 1;
        if w * h <= coords.len() as i64 {
            for ty in self.ty0..=self.ty1 {
                for tx in self.tx0..=self.tx1 {
                    if let Some(i) = dir.get(tx, ty) {
                        f(tx, ty, i as usize);
                    }
                }
            }
        } else {
            for (i, &(tx, ty)) in coords.iter().enumerate() {
                if self.contains(tx, ty) {
                    f(tx, ty, i);
                }
            }
        }
    }
}

/// 16x16 tiled i32 map for proximity/attraction fields (1 KB/tile, contiguous
/// storage, dense tile directory + 1-entry hot tile cache). Replaces giant
/// FxHashMap<u64, i32> on the A* hot path while keeping sparse memory small
/// and clone_fresh() fast.
const PROX_TILE_BITS: i32 = 4;
const PROX_TILE_MASK: i32 = (1 << PROX_TILE_BITS) - 1;
const PROX_TILE_CELLS: usize = 1 << (PROX_TILE_BITS * 2); // 256

#[derive(Clone)]
pub struct TiledI32Map {
    tiles: Vec<[i32; PROX_TILE_CELLS]>,
    tile_coords: Vec<(i32, i32)>,
    dir: DenseTileDir,
    count: usize,
    last_key: u64,
    last_idx: u32,
}

impl Default for TiledI32Map {
    fn default() -> Self {
        Self::new()
    }
}

impl TiledI32Map {
    fn clone_window(&self, w: Window16) -> Self {
        let mut out = Self::new();
        if self.count == 0 {
            return out;
        }
        w.visit(&self.dir, &self.tile_coords, |tx, ty, i| {
            let tile = &self.tiles[i];
            let n = tile.iter().filter(|&&v| v != 0).count();
            if n == 0 {
                return;
            }
            let idx = out.tiles.len() as u32;
            out.tiles.push(*tile);
            out.tile_coords.push((tx, ty));
            out.dir.insert(tx, ty, idx);
            out.count += n;
        });
        out
    }

    pub fn new() -> Self {
        Self {
            tiles: Vec::new(),
            tile_coords: Vec::new(),
            dir: DenseTileDir::new(),
            count: 0,
            last_key: 0,
            last_idx: u32::MAX,
        }
    }

    #[inline]
    fn slot_of(gx: i32, gy: i32) -> usize {
        (((gy & PROX_TILE_MASK) << PROX_TILE_BITS) | (gx & PROX_TILE_MASK)) as usize
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn get(&self, gx: i32, gy: i32) -> i32 {
        if self.count == 0 {
            return 0;
        }
        let tx = gx >> PROX_TILE_BITS;
        let ty = gy >> PROX_TILE_BITS;
        let t = match self.dir.get(tx, ty) {
            Some(idx) => idx as usize,
            None => return 0,
        };
        self.tiles[t][Self::slot_of(gx, gy)]
    }

    /// Borrow a 16x16 tile slice directly by tile coords `(gx >> 4, gy >> 4)`.
    /// Lets `GridSearch::step` hoist the tile lookup out of its 8-neighbor loop.
    #[inline]
    pub(crate) fn tile_slice(&self, tx: i32, ty: i32) -> Option<&[i32; PROX_TILE_CELLS]> {
        if self.count == 0 {
            return None;
        }
        let t = self.dir.get(tx, ty)? as usize;
        Some(&self.tiles[t])
    }

    #[inline]
    fn ensure_tile(&mut self, tkey: u64, tx: i32, ty: i32) -> usize {
        if tkey == self.last_key && self.last_idx != u32::MAX {
            return self.last_idx as usize;
        }
        let t = match self.dir.get(tx, ty) {
            Some(idx) => idx,
            None => {
                let idx = self.tiles.len() as u32;
                self.tiles.push([0i32; PROX_TILE_CELLS]);
                self.tile_coords.push((tx, ty));
                self.dir.insert(tx, ty, idx);
                idx
            }
        };
        self.last_key = tkey;
        self.last_idx = t;
        t as usize
    }

    #[inline]
    pub fn set_max(&mut self, gx: i32, gy: i32, cost: i32) {
        if cost <= 0 {
            return;
        }
        let tx = gx >> PROX_TILE_BITS;
        let ty = gy >> PROX_TILE_BITS;
        let tkey = pack_xy(tx, ty);
        let t = self.ensure_tile(tkey, tx, ty);
        let slot = &mut self.tiles[t][Self::slot_of(gx, gy)];
        if *slot == 0 {
            self.count += 1;
            *slot = cost;
        } else if cost > *slot {
            *slot = cost;
        }
    }

    /// Wave 34A: Set exact cell cost (clearing to 0 if `cost <= 0`) without
    /// allocating a tile when clearing an absent cell. Keeps `self.count` exact.
    #[inline]
    pub fn set_exact(&mut self, gx: i32, gy: i32, cost: i32) {
        let tx = gx >> PROX_TILE_BITS;
        let ty = gy >> PROX_TILE_BITS;
        let tkey = pack_xy(tx, ty);
        if cost <= 0 {
            if self.count == 0 {
                return;
            }
            let t = if tkey == self.last_key && self.last_idx != u32::MAX {
                self.last_idx as usize
            } else {
                match self.dir.get(tx, ty) {
                    Some(idx) => {
                        self.last_key = tkey;
                        self.last_idx = idx;
                        idx as usize
                    }
                    None => return,
                }
            };
            let slot = &mut self.tiles[t][Self::slot_of(gx, gy)];
            if *slot != 0 {
                *slot = 0;
                self.count -= 1;
            }
            return;
        }
        let t = self.ensure_tile(tkey, tx, ty);
        let slot = &mut self.tiles[t][Self::slot_of(gx, gy)];
        if *slot == 0 {
            self.count += 1;
        }
        *slot = cost;
    }

    /// Wave 31A-2: Batch `set_max` over `(N, 4)` `[layer, gx, gy, cost]` rows for a
    /// `layers: &mut [TiledI32Map]` slice using an 8-slot direct-mapped `(layer, tkey) -> tile_idx`
    /// register/stack cache (eliminates ~90% of `DenseTileDir` lookups on spatially local batches).
    #[inline]
    fn set_max_lxyc_slice(layers: &mut [TiledI32Map], sl: &[i32]) {
        let num_layers = layers.len();
        // Direct-mapped 16-entry cache: (packed_layer_tkey, tile_idx); u32::MAX = empty.
        let mut c_key = [0u64; 16];
        let mut c_l = [usize::MAX; 16];
        let mut c_idx = [u32::MAX; 16];
        for c in sl.chunks_exact(4) {
            let layer = c[0] as usize;
            let cost = c[3];
            if layer >= num_layers || cost <= 0 {
                continue;
            }
            let gx = c[1];
            let gy = c[2];
            let tx = gx >> PROX_TILE_BITS;
            let ty = gy >> PROX_TILE_BITS;
            let tkey = pack_xy(tx, ty);
            let h = (((tx as u32).wrapping_mul(7) ^ (ty as u32).wrapping_mul(13) ^ (layer as u32).wrapping_mul(31)) & 15) as usize;
            let t = if c_l[h] == layer && c_key[h] == tkey && c_idx[h] != u32::MAX {
                c_idx[h] as usize
            } else {
                let ti = layers[layer].ensure_tile(tkey, tx, ty);
                c_l[h] = layer;
                c_key[h] = tkey;
                c_idx[h] = ti as u32;
                ti
            };
            let m = &mut layers[layer];
            let slot = &mut m.tiles[t][Self::slot_of(gx, gy)];
            if *slot == 0 {
                m.count += 1;
                *slot = cost;
            } else if cost > *slot {
                *slot = cost;
            }
        }
    }

    /// Wave 31B: Tile-level count of cells nonzero in `self` and zero in `base`.
    fn count_nonzero_not_in(&self, base: &TiledI32Map) -> usize {
        if self.count == 0 {
            return 0;
        }
        let mut extra = 0usize;
        for (ti, tile) in self.tiles.iter().enumerate() {
            let (tx, ty) = self.tile_coords[ti];
            if let Some(bi) = base.dir.get(tx, ty) {
                let btile = &base.tiles[bi as usize];
                for k in 0..PROX_TILE_CELLS {
                    if tile[k] > 0 && btile[k] == 0 {
                        extra += 1;
                    }
                }
            } else {
                for &v in tile.iter() {
                    if v > 0 {
                        extra += 1;
                    }
                }
            }
        }
        extra
    }

    #[inline]
    pub fn add_cost(&mut self, gx: i32, gy: i32, cost: i32) {
        if cost <= 0 {
            return;
        }
        let tx = gx >> PROX_TILE_BITS;
        let ty = gy >> PROX_TILE_BITS;
        let tkey = pack_xy(tx, ty);
        let t = self.ensure_tile(tkey, tx, ty);
        let slot = &mut self.tiles[t][Self::slot_of(gx, gy)];
        if *slot == 0 {
            self.count += 1;
        }
        *slot = slot.saturating_add(cost);
    }

    /// Visit every cell with positive cost in tile order.
    pub fn for_each_nonzero<F: FnMut(i32, i32, i32)>(&self, mut f: F) {
        if self.count == 0 {
            return;
        }
        for (ti, tile) in self.tiles.iter().enumerate() {
            let (tx, ty) = self.tile_coords[ti];
            let bx = tx << PROX_TILE_BITS;
            let by = ty << PROX_TILE_BITS;
            for (slot, &val) in tile.iter().enumerate() {
                if val > 0 {
                    let gx = bx | (slot & (PROX_TILE_MASK as usize)) as i32;
                    let gy = by | (slot >> PROX_TILE_BITS) as i32;
                    f(gx, gy, val);
                }
            }
        }
    }

    /// Wave 50: Branchless, auto-vectorization-friendly tile-level max-merge from `other` into `self`.
    /// Every cell in `TiledI32Map` is non-negative (`>= 0`), so `cur.max(v)` and
    /// `((cur == 0) & (v > 0))` are bit-exact with the previous per-cell branch.
    pub fn merge_max_from(&mut self, other: &TiledI32Map) {
        if other.count == 0 {
            return;
        }
        for (ti, src_tile) in other.tiles.iter().enumerate() {
            let (tx, ty) = other.tile_coords[ti];
            if let Some(dst_idx_u32) = self.dir.get(tx, ty) {
                let dst_tile = &mut self.tiles[dst_idx_u32 as usize];
                let mut added = 0usize;
                for s in 0..PROX_TILE_CELLS {
                    let v = src_tile[s];
                    let cur = dst_tile[s];
                    added += ((cur == 0) & (v > 0)) as usize;
                    dst_tile[s] = cur.max(v);
                }
                self.count += added;
            } else {
                let mut nz = 0usize;
                for s in 0..PROX_TILE_CELLS {
                    nz += (src_tile[s] > 0) as usize;
                }
                if nz > 0 {
                    let idx = self.tiles.len() as u32;
                    let mut copy = *src_tile;
                    // Defensive clamp: TiledI32Map only stores >= 0, keep exact parity if any <= 0.
                    for c in copy.iter_mut() {
                        if *c < 0 {
                            *c = 0;
                        }
                    }
                    self.tiles.push(copy);
                    self.tile_coords.push((tx, ty));
                    self.dir.insert(tx, ty, idx);
                    self.count += nz;
                }
            }
        }
    }

    /// Tile-level max-merge from `other` into `self`, skipping any cells in `exempt`.
    /// Returns the number of positive cells from `other` that were not exempted.
    pub(crate) fn merge_max_from_exempt(
        &mut self,
        other: &TiledI32Map,
        exempt: Option<&LayerExempt>,
    ) -> usize {
        if other.count == 0 {
            return 0;
        }
        let mut stamped = 0usize;
        for (ti, src_tile) in other.tiles.iter().enumerate() {
            let (tx, ty) = other.tile_coords[ti];
            let bx = (tx as i64) << PROX_TILE_BITS;
            let by = (ty as i64) << PROX_TILE_BITS;
            let tile_overlaps = match exempt {
                Some(ex) => {
                    bx <= ex.max_x as i64
                        && bx + (PROX_TILE_MASK as i64) >= ex.min_x as i64
                        && by <= ex.max_y as i64
                        && by + (PROX_TILE_MASK as i64) >= ex.min_y as i64
                }
                None => false,
            };
            if tile_overlaps {
                let ex = exempt.unwrap();
                let bx32 = bx as i32;
                let by32 = by as i32;
                for s in 0..PROX_TILE_CELLS {
                    let v = src_tile[s];
                    if v > 0 {
                        let gx = bx32 | (s & (PROX_TILE_MASK as usize)) as i32;
                        let gy = by32 | (s >> PROX_TILE_BITS) as i32;
                        if !ex.set.contains(&(gx, gy)) {
                            self.set_max(gx, gy, v);
                            stamped += 1;
                        }
                    }
                }
                continue;
            }
            // Fast path: tile is disjoint from exempt bbox (Wave 50 branchless SIMD).
            if let Some(dst_idx_u32) = self.dir.get(tx, ty) {
                let dst_tile = &mut self.tiles[dst_idx_u32 as usize];
                let mut added = 0usize;
                let mut tile_stamped = 0usize;
                for s in 0..PROX_TILE_CELLS {
                    let v = src_tile[s];
                    let pos = v > 0;
                    let cur = dst_tile[s];
                    tile_stamped += pos as usize;
                    added += ((cur == 0) & pos) as usize;
                    dst_tile[s] = cur.max(v);
                }
                self.count += added;
                stamped += tile_stamped;
            } else {
                let mut nz = 0usize;
                for s in 0..PROX_TILE_CELLS {
                    nz += (src_tile[s] > 0) as usize;
                }
                if nz > 0 {
                    let idx = self.tiles.len() as u32;
                    self.tiles.push(*src_tile);
                    self.tile_coords.push((tx, ty));
                    self.dir.insert(tx, ty, idx);
                    self.count += nz;
                    stamped += nz;
                }
            }
        }
        stamped
    }

    pub fn clear(&mut self) {
        self.tiles.clear();
        self.tile_coords.clear();
        self.dir.clear();
        self.count = 0;
        self.last_idx = u32::MAX;
    }

    pub fn shrink_to_fit(&mut self) {
        self.tiles.shrink_to_fit();
        self.tile_coords.shrink_to_fit();
        self.dir.shrink_to_fit();
    }
}

/// 16x16 tiled u16 reference-count map with inline 256-bit occupancy mask and
/// exact `u32` overflow side-table for refcounts >= u16::MAX (65,535).
/// - Eliminates >95% of hashing on dense 2D pads/capsules/vertical spans
/// - Exact refcounts up to u32::MAX with zero overhead below 65,535
/// - Contiguous `Vec<RefTile>` storage makes `clone_fresh()` a fast memcpy.
const REF_TILE_BITS: i32 = 4;
const REF_TILE_MASK: i32 = (1 << REF_TILE_BITS) - 1;
const REF_TILE_CELLS: usize = 1 << (REF_TILE_BITS * 2); // 256

#[derive(Clone)]
struct RefTile {
    /// Column-major: `slot = (lx << 4) | ly` so vertical capsule spans `[y0..=y1]`
    /// are contiguous in memory and auto-vectorize cleanly.
    counts: [u16; REF_TILE_CELLS],
    /// Column bitmasks: bit `ly` of `col_mask[lx]` is 1 iff `counts[(lx << 4) | ly] > 0`.
    col_mask: [u16; 16],
    /// Conservative upper bound on the max cell refcount in this tile.
    /// While `max_est < u16::MAX`, no cell can overflow `u16::MAX`, enabling a
    /// branchless contiguous SIMD span-increment fast path.
    max_est: u16,
}

impl RefTile {
    #[inline]
    fn new() -> Self {
        Self {
            counts: [0u16; REF_TILE_CELLS],
            col_mask: [0u16; 16],
            max_est: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        let mut acc: u16 = 0;
        for &m in &self.col_mask {
            acc |= m;
        }
        acc == 0
    }
}

/// Spatial tiled refcount table replacing `FxHashMap<u64, u32>` for blocked_cells /
/// blocked_vias. Eliminates per-cell hashing on adjacent capsule/pad cells while
/// keeping exact u64 overflow safety via a cold side table for counts > 65,535.
/// Reusable per-`tx` L1 tile-index cache shared across objects in a batch stamp.
pub struct TileColCache {
    pub tx: i32,
    pub ty_base: i32,
    pub valid: bool,
    pub slots: [u32; 128],
}

impl TileColCache {
    #[inline]
    pub fn new() -> Self {
        Self {
            tx: 0,
            ty_base: 0,
            valid: false,
            slots: [u32::MAX; 128],
        }
    }
}

/// Bounded thread-local span arena with safe batch-start eviction so arena slice
/// indices collected during a batch can never be invalidated mid-batch.
struct PlaneSpanArena<K: Eq + std::hash::Hash + Copy> {
    map: FxHashMap<K, (u32, u32, i32, i32, i32, i32)>,
    arena: Vec<[i32; 3]>,
    scratch: Vec<[i32; 3]>,
}

const PLANE_ARENA_MAX_SINGLE: usize = 8192;
const PLANE_ARENA_SOFT_SPANS: usize = 3_500_000;
const PLANE_ARENA_HARD_SPANS: usize = 4_000_000;
const PLANE_ARENA_SOFT_KEYS: usize = 480_000;
const PLANE_ARENA_HARD_KEYS: usize = 524_288;

impl<K: Eq + std::hash::Hash + Copy> PlaneSpanArena<K> {
    fn new() -> Self {
        Self {
            map: FxHashMap::default(),
            arena: Vec::new(),
            scratch: Vec::new(),
        }
    }

    #[inline]
    fn maybe_evict_before_batch(&mut self) {
        if self.arena.len() >= PLANE_ARENA_SOFT_SPANS
            || self.arena.capacity() > 8_000_000
            || self.map.len() >= PLANE_ARENA_SOFT_KEYS
        {
            self.map = FxHashMap::default();
            self.arena = Vec::with_capacity(65536);
        }
        self.trim_scratch();
    }

    #[inline]
    fn trim_scratch(&mut self) {
        if self.scratch.capacity() > 16384 {
            self.scratch = Vec::with_capacity(256);
        }
    }

    fn clear(&mut self) {
        self.map = FxHashMap::default();
        self.arena = Vec::new();
        self.scratch = Vec::new();
    }

    /// Look up `key`, or compute spans via `fill(&mut scratch)`.
    /// Returns `Some((start, end, min_x, min_y, max_x, max_y))` when stored in `self.arena`,
    /// or `None` when the spans were too large or arena hit hard cap during this batch
    /// (in which case the caller reads them immediately from `self.scratch`).
    #[inline]
    fn get_or_fill<F>(
        &mut self,
        key: K,
        fill: F,
    ) -> PyResult<Option<(u32, u32, i32, i32, i32, i32)>>
    where
        F: FnOnce(&mut Vec<[i32; 3]>) -> PyResult<()>,
    {
        if let Some(&entry) = self.map.get(&key) {
            return Ok(Some(entry));
        }
        self.scratch.clear();
        fill(&mut self.scratch)?;
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for &[gx, lo, hi] in &self.scratch {
            if gx < min_x { min_x = gx; }
            if gx > max_x { max_x = gx; }
            if lo < min_y { min_y = lo; }
            if hi > max_y { max_y = hi; }
        }
        if self.scratch.len() > PLANE_ARENA_MAX_SINGLE
            || self.arena.len().saturating_add(self.scratch.len()) >= PLANE_ARENA_HARD_SPANS
            || self.map.len() >= PLANE_ARENA_HARD_KEYS
        {
            return Ok(None);
        }
        let start = self.arena.len() as u32;
        self.arena.extend_from_slice(&self.scratch);
        let end = self.arena.len() as u32;
        let entry = (start, end, min_x, min_y, max_x, max_y);
        self.map.insert(key, entry);
        Ok(Some(entry))
    }
}

const MAX_SINGLE_CACHE_SPANS: usize = 8192;

struct SpanArenaCache {
    map: FxHashMap<[u64; 7], (u32, u32)>,
    arena: Vec<[i32; 3]>,
    scratch: Vec<[i32; 3]>,
}

impl SpanArenaCache {
    fn new() -> Self {
        Self {
            map: FxHashMap::default(),
            arena: Vec::new(),
            scratch: Vec::new(),
        }
    }

    #[inline]
    fn get_or_compute(
        &mut self,
        x1: f64, y1: f64, x2: f64, y2: f64,
        margin: f64, grid_step: f64, tie_eps: f64,
    ) -> PyResult<&[[i32; 3]]> {
        if self.scratch.capacity() > 16384 {
            self.scratch = Vec::with_capacity(256);
        }
        let key = [
            x1.to_bits(), y1.to_bits(), x2.to_bits(), y2.to_bits(),
            margin.to_bits(), grid_step.to_bits(), tie_eps.to_bits(),
        ];
        if let Some(&(s, e)) = self.map.get(&key) {
            return Ok(&self.arena[s as usize..e as usize]);
        }
        self.scratch.clear();
        crate::geometry_kernels::for_each_capsule_span(
            x1, y1, x2, y2, margin, grid_step, tie_eps,
            |gx, lo, hi| {
                self.scratch.push([gx, lo, hi]);
            },
        )?;
        if self.scratch.len() > MAX_SINGLE_CACHE_SPANS {
            // Huge single miss: serve from scratch without poisoning TLS arena.
            return Ok(&self.scratch);
        }
        if self.arena.len().saturating_add(self.scratch.len()) >= 4_000_000
            || self.arena.capacity() > 8_000_000
            || self.map.len() >= 524_288
        {
            self.map = FxHashMap::default();
            self.arena = Vec::with_capacity(65536);
        }
        let start = self.arena.len() as u32;
        self.arena.extend_from_slice(&self.scratch);
        let end = self.arena.len() as u32;
        self.map.insert(key, (start, end));
        Ok(&self.arena[start as usize..end as usize])
    }

    fn trim_scratch(&mut self) {
        if self.scratch.capacity() > 16384 {
            self.scratch = Vec::with_capacity(256);
        }
    }

    fn clear(&mut self) {
        self.map = FxHashMap::default();
        self.arena = Vec::new();
        self.scratch = Vec::new();
    }
}

thread_local! {
    static PLANE_CAPSULE_ARENA: std::cell::RefCell<PlaneSpanArena<[u64; 7]>> =
        std::cell::RefCell::new(PlaneSpanArena::new());
    static PLANE_PAD_ARENA: std::cell::RefCell<PlaneSpanArena<[u64; 10]>> =
        std::cell::RefCell::new(PlaneSpanArena::new());
    static CAPSULE_SPAN_ARENA: std::cell::RefCell<SpanArenaCache> =
        std::cell::RefCell::new(SpanArenaCache::new());
}

/// Drop all thread-local span arenas so phase/reconcile boundaries return
/// their memory to the allocator (GitHub #42/#45).
pub(crate) fn clear_obstacle_tls_caches() {
    let _ = PLANE_CAPSULE_ARENA.try_with(|c| {
        if let Ok(mut a) = c.try_borrow_mut() {
            a.clear();
        }
    });
    let _ = PLANE_PAD_ARENA.try_with(|c| {
        if let Ok(mut a) = c.try_borrow_mut() {
            a.clear();
        }
    });
    let _ = CAPSULE_SPAN_ARENA.try_with(|c| {
        if let Ok(mut a) = c.try_borrow_mut() {
            a.clear();
        }
    });
}

#[derive(Clone)]
pub struct TiledRefCount {
    tiles: Vec<RefTile>,
    tile_coords: Vec<(i32, i32)>,
    dir: DenseTileDir,
    overflow_counts: FxHashMap<u64, u64>,
    count: usize,
    last_key: u64,
    last_idx: u32,
}

impl Default for TiledRefCount {
    fn default() -> Self {
        Self::new()
    }
}

impl TiledRefCount {
    fn clone_window(&self, w: Window16) -> Self {
        let mut out = Self::new();
        if self.count == 0 {
            return out;
        }
        w.visit(&self.dir, &self.tile_coords, |tx, ty, i| {
            let tile = &self.tiles[i];
            let n: usize = tile.col_mask.iter().map(|m| m.count_ones() as usize).sum();
            if n == 0 {
                return;
            }
            let idx = out.tiles.len() as u32;
            out.tiles.push(tile.clone());
            out.tile_coords.push((tx, ty));
            out.dir.insert(tx, ty, idx);
            out.count += n;
        });
        if !self.overflow_counts.is_empty() {
            for (&key, &count) in &self.overflow_counts {
                let (gx, gy) = unpack_xy(key);
                if w.contains(gx >> 4, gy >> 4) {
                    out.overflow_counts.insert(key, count);
                }
            }
        }
        out
    }

    /// Extract a 64x64 bitmask tile at 64-tile coords `(tx, ty)` (covering
    /// `[tx*64 .. tx*64+64) x [ty*64 .. ty*64+64)`) from the 16x16 refcount tiles.
    pub(crate) fn extract_64x64_tile(&self, tx: i32, ty: i32) -> [u64; 64] {
        let mut out = [0u64; 64];
        if self.count == 0 {
            return out;
        }
        let base_stx = tx.wrapping_mul(4);
        let base_sty = ty.wrapping_mul(4);
        for qy in 0..4i32 {
            let sty = base_sty.wrapping_add(qy);
            let row_off = (qy as usize) * 16;
            for qx in 0..4i32 {
                let stx = base_stx.wrapping_add(qx);
                if let Some(idx) = self.dir.get(stx, sty) {
                    let col_mask = &self.tiles[idx as usize].col_mask;
                    let shift = (qx as u32) * 16;
                    for lx in 0..16usize {
                        let mut col = col_mask[lx];
                        if col == 0 {
                            continue;
                        }
                        let x_bit = 1u64 << (shift + lx as u32);
                        if col == u16::MAX {
                            for r in 0..16usize {
                                out[row_off + r] |= x_bit;
                            }
                        } else {
                            while col != 0 {
                                let ly = col.trailing_zeros() as usize;
                                col &= col - 1;
                                out[row_off + ly] |= x_bit;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    pub fn new() -> Self {
        Self {
            tiles: Vec::new(),
            tile_coords: Vec::new(),
            dir: DenseTileDir::new(),
            overflow_counts: FxHashMap::default(),
            count: 0,
            last_key: u64::MAX,
            last_idx: u32::MAX,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline]
    fn slot_of(gx: i32, gy: i32) -> (usize, usize, usize) {
        let lx = (gx & REF_TILE_MASK) as usize;
        let ly = (gy & REF_TILE_MASK) as usize;
        (lx, ly, (lx << REF_TILE_BITS) | ly)
    }

    #[inline]
    fn ensure_tile(&mut self, tx: i32, ty: i32) -> usize {
        let tkey = pack_xy(tx, ty);
        if tkey == self.last_key && self.last_idx != u32::MAX {
            return self.last_idx as usize;
        }
        let idx = match self.dir.get(tx, ty) {
            Some(i) => i,
            None => {
                let i = self.tiles.len() as u32;
                self.tiles.push(RefTile::new());
                self.tile_coords.push((tx, ty));
                self.dir.insert(tx, ty, i);
                i
            }
        };
        self.last_key = tkey;
        self.last_idx = idx;
        idx as usize
    }

    #[inline]
    fn ensure_tile_raw(&mut self, tx: i32, ty: i32) -> usize {
        match self.dir.get(tx, ty) {
            Some(idx) => idx as usize,
            None => {
                let idx = self.tiles.len() as u32;
                self.tiles.push(RefTile::new());
                self.tile_coords.push((tx, ty));
                self.dir.insert(tx, ty, idx);
                idx as usize
            }
        }
    }

    #[inline]
    fn find_tile(&mut self, tx: i32, ty: i32) -> Option<usize> {
        if self.count == 0 {
            return None;
        }
        let tkey = pack_xy(tx, ty);
        if tkey == self.last_key && self.last_idx != u32::MAX {
            return Some(self.last_idx as usize);
        }
        if let Some(idx) = self.dir.get(tx, ty) {
            self.last_key = tkey;
            self.last_idx = idx;
            Some(idx as usize)
        } else {
            None
        }
    }

    /// Return the 16-column bitmask slice for 16x16 tile `(tx, ty)`, if allocated.
    #[inline]
    pub fn col_mask_at(&self, tx: i32, ty: i32) -> Option<&[u16; 16]> {
        if self.count == 0 {
            return None;
        }
        self.dir.get(tx, ty).map(|i| &self.tiles[i as usize].col_mask)
    }

    /// Hot-path occupancy test: true iff refcount > 0.
    #[inline]
    pub fn is_set(&self, gx: i32, gy: i32) -> bool {
        if self.count == 0 {
            return false;
        }
        let idx = match self.dir.get(gx >> REF_TILE_BITS, gy >> REF_TILE_BITS) {
            Some(i) => i as usize,
            None => return false,
        };
        let lx = (gx & REF_TILE_MASK) as usize;
        let ly = (gy & REF_TILE_MASK) as usize;
        (self.tiles[idx].col_mask[lx] >> ly) & 1 != 0
    }

    #[cold]
    fn inc_overflow(&mut self, gx: i32, gy: i32) {
        let key = pack_xy(gx, gy);
        let e = self.overflow_counts.entry(key).or_insert(u16::MAX as u64);
        *e = e.saturating_add(1);
    }

    #[cold]
    fn add_count_overflow(&mut self, gx: i32, gy: i32, old: u16, delta: u64) {
        let key = pack_xy(gx, gy);
        let e = self.overflow_counts.entry(key).or_insert(old as u64);
        *e = e.saturating_add(delta);
    }

    #[cold]
    fn dec_at_max(&mut self, tile_idx: usize, slot: usize, gx: i32, gy: i32) {
        let key = pack_xy(gx, gy);
        if let Some(ov) = self.overflow_counts.get_mut(&key) {
            if *ov > (u16::MAX as u64) + 1 {
                *ov -= 1;
                return;
            }
            self.overflow_counts.remove(&key);
            return;
        }
        self.tiles[tile_idx].counts[slot] = u16::MAX - 1;
    }

    /// Increment refcount at (gx, gy). Returns true on 0 -> 1 transition.
    #[inline]
    pub fn inc(&mut self, gx: i32, gy: i32) -> bool {
        let t = self.ensure_tile(gx >> REF_TILE_BITS, gy >> REF_TILE_BITS);
        let (lx, ly, slot) = Self::slot_of(gx, gy);
        let tile = &mut self.tiles[t];
        tile.max_est = tile.max_est.saturating_add(1);
        let old = tile.counts[slot];
        if old == 0 {
            tile.counts[slot] = 1;
            tile.col_mask[lx] |= 1u16 << ly;
            self.count += 1;
            true
        } else if old < u16::MAX {
            tile.counts[slot] = old + 1;
            false
        } else {
            self.inc_overflow(gx, gy);
            false
        }
    }

    /// Register-hoisted batch increment for `(gx, gy)` pairs.
    #[inline]
    pub fn add_pairs_slice(&mut self, sl: &[i32]) {
        let mut cur_tkey = self.last_key;
        let mut cur_tidx = self.last_idx;
        for c in sl.chunks_exact(2) {
            let gx = c[0];
            let gy = c[1];
            let tx = gx >> REF_TILE_BITS;
            let ty = gy >> REF_TILE_BITS;
            let tkey = pack_xy(tx, ty);
            let t = if tkey == cur_tkey && cur_tidx != u32::MAX {
                cur_tidx as usize
            } else {
                let ti = self.ensure_tile_raw(tx, ty);
                cur_tkey = tkey;
                cur_tidx = ti as u32;
                ti
            };
            let (lx, ly, slot) = Self::slot_of(gx, gy);
            let tile = &mut self.tiles[t];
            tile.max_est = tile.max_est.saturating_add(1);
            let old = tile.counts[slot];
            if old == 0 {
                tile.counts[slot] = 1;
                tile.col_mask[lx] |= 1u16 << ly;
                self.count += 1;
            } else if old < u16::MAX {
                tile.counts[slot] = old + 1;
            } else {
                self.inc_overflow(gx, gy);
            }
        }
        self.last_key = cur_tkey;
        self.last_idx = cur_tidx;
    }

    /// Add `delta` to refcount at (gx, gy). Returns true on 0 -> >0 transition.
    #[inline]
    pub fn add_count(&mut self, gx: i32, gy: i32, delta: u64) -> bool {
        if delta == 0 {
            return false;
        }
        let t = self.ensure_tile(gx >> REF_TILE_BITS, gy >> REF_TILE_BITS);
        let (lx, ly, slot) = Self::slot_of(gx, gy);
        let tile = &mut self.tiles[t];
        tile.max_est = tile.max_est.saturating_add(delta.min(u16::MAX as u64) as u16);
        let old = tile.counts[slot];
        let sum = (old as u64).saturating_add(delta);
        if sum <= u16::MAX as u64 {
            tile.counts[slot] = sum as u16;
        } else {
            tile.counts[slot] = u16::MAX;
            self.add_count_overflow(gx, gy, old, delta);
        }
        if old == 0 {
            self.tiles[t].col_mask[lx] |= 1u16 << ly;
            self.count += 1;
            true
        } else {
            false
        }
    }

    /// Decrement refcount at (gx, gy). Returns true on 1 -> 0 transition.
    #[inline]
    pub fn dec(&mut self, gx: i32, gy: i32) -> bool {
        let t = match self.find_tile(gx >> REF_TILE_BITS, gy >> REF_TILE_BITS) {
            Some(idx) => idx,
            None => return false,
        };
        let (lx, ly, slot) = Self::slot_of(gx, gy);
        let tile = &mut self.tiles[t];
        let old = tile.counts[slot];
        if old == 1 {
            tile.counts[slot] = 0;
            tile.col_mask[lx] &= !(1u16 << ly);
            self.count -= 1;
            true
        } else if old > 1 && old < u16::MAX {
            tile.counts[slot] = old - 1;
            false
        } else if old == u16::MAX {
            self.dec_at_max(t, slot, gx, gy);
            false
        } else {
            false
        }
    }

    #[cold]
    fn sub_count_at_max(&mut self, tile_idx: usize, lx: usize, ly: usize, slot: usize, gx: i32, gy: i32, delta: u64) -> bool {
        let key = pack_xy(gx, gy);
        let cur = self.overflow_counts.remove(&key).unwrap_or(u16::MAX as u64);
        if delta >= cur {
            self.tiles[tile_idx].counts[slot] = 0;
            self.tiles[tile_idx].col_mask[lx] &= !(1u16 << ly);
            self.count -= 1;
            true
        } else {
            let rem = cur - delta;
            if rem > u16::MAX as u64 {
                self.overflow_counts.insert(key, rem);
            } else {
                self.tiles[tile_idx].counts[slot] = rem as u16;
            }
            false
        }
    }

    /// Subtract `delta` from refcount at (gx, gy). Returns true on >0 -> 0 transition.
    #[inline]
    pub fn sub_count(&mut self, gx: i32, gy: i32, delta: u64) -> bool {
        if delta == 0 {
            return false;
        }
        let t = match self.find_tile(gx >> REF_TILE_BITS, gy >> REF_TILE_BITS) {
            Some(idx) => idx,
            None => return false,
        };
        let (lx, ly, slot) = Self::slot_of(gx, gy);
        let tile = &mut self.tiles[t];
        let old = tile.counts[slot];
        if old == 0 {
            return false;
        }
        if old < u16::MAX {
            if delta >= old as u64 {
                tile.counts[slot] = 0;
                tile.col_mask[lx] &= !(1u16 << ly);
                self.count -= 1;
                true
            } else {
                tile.counts[slot] = old - (delta as u16);
                false
            }
        } else {
            self.sub_count_at_max(t, lx, ly, slot, gx, gy, delta)
        }
    }

    /// Per-`(tx)` direct-indexed L1 tile-column cache for vertical span batches.
    /// `mask2d_to_vertical_spans_rs` emits spans sorted by `gx`, so 16 consecutive
    /// columns share the same `tx = gx >> 4` and walk nearly identical `ty` ranges.
    #[inline]
    fn ensure_tile_with_cache(
        &mut self,
        cache_tx: &mut i32,
        cache_ty_base: &mut i32,
        cache_valid: &mut bool,
        cache: &mut [u32; 128],
        tx: i32,
        ty: i32,
        ty_lo: i32,
    ) -> usize {
        if !*cache_valid || tx != *cache_tx {
            *cache_tx = tx;
            *cache_ty_base = ty_lo.saturating_sub(32);
            *cache_valid = true;
            cache.fill(u32::MAX);
        }
        let off = ty.wrapping_sub(*cache_ty_base) as u32;
        if off < 128 {
            let slot = unsafe { *cache.get_unchecked(off as usize) };
            if slot != u32::MAX {
                return slot as usize;
            }
            let idx = self.ensure_tile_raw(tx, ty);
            if idx < (u32::MAX - 1) as usize {
                unsafe { *cache.get_unchecked_mut(off as usize) = idx as u32; }
            }
            idx
        } else {
            self.ensure_tile_raw(tx, ty)
        }
    }

    #[inline]
    fn find_tile_with_cache(
        &self,
        cache_tx: &mut i32,
        cache_ty_base: &mut i32,
        cache_valid: &mut bool,
        cache: &mut [u32; 128],
        tx: i32,
        ty: i32,
        ty_lo: i32,
    ) -> Option<usize> {
        const TX_UNCACHED: u32 = u32::MAX;
        const TX_ABSENT: u32 = u32::MAX - 1;
        if !*cache_valid || tx != *cache_tx {
            *cache_tx = tx;
            *cache_ty_base = ty_lo.saturating_sub(32);
            *cache_valid = true;
            cache.fill(TX_UNCACHED);
        }
        let off = ty.wrapping_sub(*cache_ty_base) as u32;
        if off < 128 {
            let slot = unsafe { *cache.get_unchecked(off as usize) };
            if slot < TX_ABSENT {
                return Some(slot as usize);
            }
            if slot == TX_ABSENT {
                return None;
            }
            match self.dir.get(tx, ty) {
                Some(idx) => {
                    if idx < TX_ABSENT {
                        unsafe { *cache.get_unchecked_mut(off as usize) = idx; }
                    }
                    Some(idx as usize)
                }
                None => {
                    unsafe { *cache.get_unchecked_mut(off as usize) = TX_ABSENT; }
                    None
                }
            }
        } else {
            self.dir.get(tx, ty).map(|idx| idx as usize)
        }
    }

    /// Increment refcounts in one tile column `[y0..=y1]` and return the bitmask
    /// of cells that transitioned `0 -> 1` (bit `ly` set iff `(gx, (ty<<4)|ly)` became 1).
    #[inline]
    fn add_tile_col_mask(
        &mut self,
        t: usize,
        gx: i32,
        ty: i32,
        lx: usize,
        y0: usize,
        y1: usize,
    ) -> u16 {
        let col_base = lx << REF_TILE_BITS;
        let tile = &mut self.tiles[t];
        if tile.max_est < u16::MAX {
            tile.max_est += 1;
            let prev = tile.col_mask[lx];
            if y0 == 0 && y1 == 15 {
                let col = &mut tile.counts[col_base..col_base + 16];
                for c in col.iter_mut() {
                    *c += 1;
                }
                tile.col_mask[lx] = u16::MAX;
                let new_bits = !prev;
                if new_bits != 0 {
                    self.count += new_bits.count_ones() as usize;
                }
                new_bits
            } else {
                let span_mask = (((1u32 << (y1 - y0 + 1)) - 1) << y0) as u16;
                let new_bits = span_mask & !prev;
                tile.col_mask[lx] = prev | span_mask;
                for c in &mut tile.counts[col_base + y0..=col_base + y1] {
                    *c += 1;
                }
                if new_bits != 0 {
                    self.count += new_bits.count_ones() as usize;
                }
                new_bits
            }
        } else {
            let base_y = ty << REF_TILE_BITS;
            let mut newly_set = 0usize;
            let mut new_bits: u16 = 0;
            let mut ov_mask: u16 = 0;
            for ly in y0..=y1 {
                let slot = col_base | ly;
                let old = tile.counts[slot];
                if old == 0 {
                    tile.counts[slot] = 1;
                    tile.col_mask[lx] |= 1u16 << ly;
                    new_bits |= 1u16 << ly;
                    newly_set += 1;
                } else if old < u16::MAX {
                    tile.counts[slot] = old + 1;
                } else {
                    ov_mask |= 1u16 << ly;
                }
            }
            if ov_mask != 0 {
                let mut m = ov_mask;
                while m != 0 {
                    let ly = m.trailing_zeros() as i32;
                    m &= m - 1;
                    self.inc_overflow(gx, base_y | ly);
                }
            }
            self.count += newly_set;
            new_bits
        }
    }

    /// Decrement refcounts in one tile column `[y0..=y1]` and return the bitmask
    /// of cells that transitioned `1 -> 0` (bit `ly` set iff `(gx, (ty<<4)|ly)` cleared).
    #[inline]
    fn remove_tile_col_mask(
        &mut self,
        t: usize,
        gx: i32,
        ty: i32,
        lx: usize,
        y0: usize,
        y1: usize,
    ) -> u16 {
        let col_base = lx << REF_TILE_BITS;
        let span_mask = if y0 == 0 && y1 == 15 {
            u16::MAX
        } else {
            (((1u32 << (y1 - y0 + 1)) - 1) << y0) as u16
        };
        let prev = self.tiles[t].col_mask[lx];
        if (prev & span_mask) == 0 {
            return 0;
        }
        if self.tiles[t].max_est < u16::MAX {
            let tile = &mut self.tiles[t];
            if y0 == 0 && y1 == 15 && prev == u16::MAX {
                // Full-column SIMD fast path: every cell in [0..16] is guaranteed >= 1.
                let col = &mut tile.counts[col_base..col_base + 16];
                let mut min_after = u16::MAX;
                let mut max_after = 0u16;
                for c in col.iter_mut() {
                    let v = *c - 1;
                    *c = v;
                    if v < min_after { min_after = v; }
                    if v > max_after { max_after = v; }
                }
                if min_after != 0 {
                    return 0;
                }
                if max_after == 0 {
                    tile.col_mask[lx] = 0;
                    self.count -= 16;
                    return u16::MAX;
                }
                let mut clr_mask: u16 = 0;
                for ly in 0..16usize {
                    clr_mask |= ((col[ly] == 0) as u16) << ly;
                }
                tile.col_mask[lx] = !clr_mask;
                self.count -= clr_mask.count_ones() as usize;
                return clr_mask;
            }
            if (prev & span_mask) == span_mask {
                // Partial-span all-set branchless decrement.
                let mut clr_mask: u16 = 0;
                for ly in y0..=y1 {
                    let slot = col_base | ly;
                    let v = tile.counts[slot] - 1;
                    tile.counts[slot] = v;
                    clr_mask |= ((v == 0) as u16) << ly;
                }
                if clr_mask != 0 {
                    tile.col_mask[lx] = prev & !clr_mask;
                    self.count -= clr_mask.count_ones() as usize;
                }
                return clr_mask;
            }
            let mut clr_mask: u16 = 0;
            for ly in y0..=y1 {
                let c = &mut tile.counts[col_base | ly];
                let old = *c;
                if old == 1 {
                    *c = 0;
                    clr_mask |= 1u16 << ly;
                } else if old > 1 {
                    *c = old - 1;
                }
            }
            if clr_mask != 0 {
                tile.col_mask[lx] = prev & !clr_mask;
                self.count -= clr_mask.count_ones() as usize;
            }
            clr_mask
        } else {
            let base_y = ty << REF_TILE_BITS;
            let mut clr_mask: u16 = 0;
            for ly in y0..=y1 {
                let slot = col_base | ly;
                let old = self.tiles[t].counts[slot];
                if old == 1 {
                    self.tiles[t].counts[slot] = 0;
                    self.tiles[t].col_mask[lx] &= !(1u16 << ly);
                    clr_mask |= 1u16 << ly;
                } else if old > 1 && old < u16::MAX {
                    self.tiles[t].counts[slot] = old - 1;
                } else if old == u16::MAX {
                    self.dec_at_max(t, slot, gx, base_y | (ly as i32));
                }
            }
            if clr_mask != 0 {
                self.count -= clr_mask.count_ones() as usize;
            }
            clr_mask
        }
    }

    /// Increment vertical column span `(gx, lo..=hi)` in-tile.
    #[inline]
    pub fn add_span(&mut self, gx: i32, lo: i32, hi: i32) {
        if hi < lo {
            return;
        }
        let tx = gx >> REF_TILE_BITS;
        let lx = (gx & REF_TILE_MASK) as usize;
        let ty_lo = lo >> REF_TILE_BITS;
        let ty_hi = hi >> REF_TILE_BITS;
        for ty in ty_lo..=ty_hi {
            let t = self.ensure_tile(tx, ty);
            let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
            let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
            let _ = self.add_tile_col_mask(t, gx, ty, lx, y0, y1);
        }
    }

    /// Increment vertical column span `(gx, lo..=hi)`, calling `on_zero_to_one(gy)`
    /// for each cell that transitioned from refcount 0 to 1.
    #[inline]
    pub fn add_span_notify<F: FnMut(i32)>(&mut self, gx: i32, lo: i32, hi: i32, mut on_zero_to_one: F) {
        if hi < lo {
            return;
        }
        let tx = gx >> REF_TILE_BITS;
        let lx = (gx & REF_TILE_MASK) as usize;
        let ty_lo = lo >> REF_TILE_BITS;
        let ty_hi = hi >> REF_TILE_BITS;
        for ty in ty_lo..=ty_hi {
            let t = self.ensure_tile(tx, ty);
            let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
            let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
            let mut new_bits = self.add_tile_col_mask(t, gx, ty, lx, y0, y1);
            if new_bits != 0 {
                let base_y = ty << REF_TILE_BITS;
                while new_bits != 0 {
                    let ly = new_bits.trailing_zeros() as i32;
                    new_bits &= new_bits - 1;
                    on_zero_to_one(base_y | ly);
                }
            }
        }
    }

    /// Increment vertical column span `(gx, lo..=hi)` using a caller-held L1 tile cache.
    #[inline]
    pub fn add_span_cached(&mut self, tc: &mut TileColCache, gx: i32, lo: i32, hi: i32) {
        if hi < lo {
            return;
        }
        let tx = gx >> REF_TILE_BITS;
        let lx = (gx & REF_TILE_MASK) as usize;
        let ty_lo = lo >> REF_TILE_BITS;
        let ty_hi = hi >> REF_TILE_BITS;
        for ty in ty_lo..=ty_hi {
            let t = self.ensure_tile_with_cache(
                &mut tc.tx, &mut tc.ty_base, &mut tc.valid, &mut tc.slots, tx, ty, ty_lo,
            );
            let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
            let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
            let _ = self.add_tile_col_mask(t, gx, ty, lx, y0, y1);
        }
    }

    /// Increment a slice of `[gx, lo, hi]` triples using a caller-held L1 tile cache.
    #[inline]
    pub fn add_spans_triples_cached(&mut self, tc: &mut TileColCache, spans: &[[i32; 3]]) {
        for &[gx, lo, hi] in spans {
            self.add_span_cached(tc, gx, lo, hi);
        }
    }

    /// Increment a slice of `[gx, lo, hi]` triples using a caller-held L1 tile cache,
    /// calling `on_zero_to_one(gx, gy)` ONLY for cells transitioning 0 -> 1.
    #[inline]
    pub fn add_spans_triples_notify_cached<F: FnMut(i32, i32)>(
        &mut self,
        tc: &mut TileColCache,
        spans: &[[i32; 3]],
        mut on_zero_to_one: F,
    ) {
        for &[gx, lo, hi] in spans {
            if hi < lo {
                continue;
            }
            let tx = gx >> REF_TILE_BITS;
            let lx = (gx & REF_TILE_MASK) as usize;
            let ty_lo = lo >> REF_TILE_BITS;
            let ty_hi = hi >> REF_TILE_BITS;
            for ty in ty_lo..=ty_hi {
                let t = self.ensure_tile_with_cache(
                    &mut tc.tx, &mut tc.ty_base, &mut tc.valid, &mut tc.slots, tx, ty, ty_lo,
                );
                let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
                let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
                let mut new_bits = self.add_tile_col_mask(t, gx, ty, lx, y0, y1);
                if new_bits != 0 {
                    let base_y = ty << REF_TILE_BITS;
                    while new_bits != 0 {
                        let ly = new_bits.trailing_zeros() as i32;
                        new_bits &= new_bits - 1;
                        on_zero_to_one(gx, base_y | ly);
                    }
                }
            }
        }
    }

    /// Per-`tx` L1-cached batch increment for `(gx, lo, hi)` span triples.
    #[inline]
    pub fn add_spans_slice(&mut self, sl: &[i32]) {
        let mut cache_tx: i32 = 0;
        let mut cache_ty_base: i32 = 0;
        let mut cache_valid = false;
        let mut cache = [u32::MAX; 128];
        for c in sl.chunks_exact(3) {
            let gx = c[0];
            let lo = c[1];
            let hi = c[2];
            if hi < lo {
                continue;
            }
            let tx = gx >> REF_TILE_BITS;
            let lx = (gx & REF_TILE_MASK) as usize;
            let ty_lo = lo >> REF_TILE_BITS;
            let ty_hi = hi >> REF_TILE_BITS;
            for ty in ty_lo..=ty_hi {
                let t = self.ensure_tile_with_cache(
                    &mut cache_tx, &mut cache_ty_base, &mut cache_valid, &mut cache, tx, ty, ty_lo,
                );
                let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
                let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
                let _ = self.add_tile_col_mask(t, gx, ty, lx, y0, y1);
            }
        }
    }

    /// Per-`tx` L1-cached batch decrement for `(gx, lo, hi)` span triples.
    #[inline]
    pub fn remove_spans_slice(&mut self, sl: &[i32]) {
        if self.count == 0 {
            return;
        }
        let mut cache_tx: i32 = 0;
        let mut cache_ty_base: i32 = 0;
        let mut cache_valid = false;
        let mut cache = [u32::MAX; 128];
        for c in sl.chunks_exact(3) {
            let gx = c[0];
            let lo = c[1];
            let hi = c[2];
            if hi < lo {
                continue;
            }
            let tx = gx >> REF_TILE_BITS;
            let lx = (gx & REF_TILE_MASK) as usize;
            let ty_lo = lo >> REF_TILE_BITS;
            let ty_hi = hi >> REF_TILE_BITS;
            for ty in ty_lo..=ty_hi {
                let Some(t) = self.find_tile_with_cache(
                    &mut cache_tx, &mut cache_ty_base, &mut cache_valid, &mut cache, tx, ty, ty_lo,
                ) else {
                    continue;
                };
                let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
                let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
                let _ = self.remove_tile_col_mask(t, gx, ty, lx, y0, y1);
            }
        }
    }

    /// Per-`tx` L1-cached SIMD-friendly batch increment for `&[[i32; 3]]` span triples.
    #[inline]
    pub fn add_spans_triples(&mut self, spans: &[[i32; 3]]) {
        let mut cache_tx: i32 = 0;
        let mut cache_ty_base: i32 = 0;
        let mut cache_valid = false;
        let mut cache = [u32::MAX; 128];
        for &[gx, lo, hi] in spans {
            if hi < lo {
                continue;
            }
            let tx = gx >> REF_TILE_BITS;
            let lx = (gx & REF_TILE_MASK) as usize;
            let ty_lo = lo >> REF_TILE_BITS;
            let ty_hi = hi >> REF_TILE_BITS;
            for ty in ty_lo..=ty_hi {
                let t = self.ensure_tile_with_cache(
                    &mut cache_tx, &mut cache_ty_base, &mut cache_valid, &mut cache, tx, ty, ty_lo,
                );
                let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
                let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
                let _ = self.add_tile_col_mask(t, gx, ty, lx, y0, y1);
            }
        }
    }

    /// Per-`tx` L1-cached SIMD-friendly batch increment for `&[[i32; 3]]` span triples,
    /// calling `on_zero_to_one(gx, gy)` ONLY for cells transitioning 0 -> 1.
    #[inline]
    pub fn add_spans_triples_notify<F: FnMut(i32, i32)>(&mut self, spans: &[[i32; 3]], mut on_zero_to_one: F) {
        let mut cache_tx: i32 = 0;
        let mut cache_ty_base: i32 = 0;
        let mut cache_valid = false;
        let mut cache = [u32::MAX; 128];
        for &[gx, lo, hi] in spans {
            if hi < lo {
                continue;
            }
            let tx = gx >> REF_TILE_BITS;
            let lx = (gx & REF_TILE_MASK) as usize;
            let ty_lo = lo >> REF_TILE_BITS;
            let ty_hi = hi >> REF_TILE_BITS;
            for ty in ty_lo..=ty_hi {
                let t = self.ensure_tile_with_cache(
                    &mut cache_tx, &mut cache_ty_base, &mut cache_valid, &mut cache, tx, ty, ty_lo,
                );
                let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
                let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
                let mut new_bits = self.add_tile_col_mask(t, gx, ty, lx, y0, y1);
                if new_bits != 0 {
                    let base_y = ty << REF_TILE_BITS;
                    while new_bits != 0 {
                        let ly = new_bits.trailing_zeros() as i32;
                        new_bits &= new_bits - 1;
                        on_zero_to_one(gx, base_y | ly);
                    }
                }
            }
        }
    }

    /// Increment refcount by 1 for every unique set cell (`count > 0`) in `other`.
    pub fn merge_set_cells_from(&mut self, other: &TiledRefCount) {
        if other.count == 0 {
            return;
        }
        other.dir.for_each(|tx, ty, idx| {
            let tile = &other.tiles[idx as usize];
            if tile.is_empty() {
                return;
            }
            let t = self.ensure_tile(tx, ty);
            let bx = tx << REF_TILE_BITS;
            let by = ty << REF_TILE_BITS;
            let mut newly_set = 0usize;
            let mut ov_slots: Vec<usize> = Vec::new();
            {
                let dst = &mut self.tiles[t];
                dst.max_est = dst.max_est.saturating_add(1);
                for lx in 0..16usize {
                    let mut m = tile.col_mask[lx];
                    if m == 0 {
                        continue;
                    }
                    let col_base = lx << REF_TILE_BITS;
                    while m != 0 {
                        let ly = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let slot = col_base | ly;
                        let old = dst.counts[slot];
                        if old == 0 {
                            dst.counts[slot] = 1;
                            dst.col_mask[lx] |= 1u16 << ly;
                            newly_set += 1;
                        } else if old < u16::MAX {
                            dst.counts[slot] = old + 1;
                        } else {
                            ov_slots.push(slot);
                        }
                    }
                }
            }
            for slot in ov_slots {
                let lx = (slot >> REF_TILE_BITS) as i32;
                let ly = (slot & REF_TILE_MASK as usize) as i32;
                self.inc_overflow(bx | lx, by | ly);
            }
            self.count += newly_set;
        });
    }

    /// Clamp every occupied cell (`count > 0`) to refcount 1 and clear overflows.
    pub fn normalize_counts_to_one(&mut self) {
        if self.count == 0 {
            return;
        }
        for tile in &mut self.tiles {
            if tile.is_empty() {
                tile.max_est = 0;
                continue;
            }
            for lx in 0..16usize {
                let mut m = tile.col_mask[lx];
                if m == 0 {
                    continue;
                }
                let col_base = lx << REF_TILE_BITS;
                while m != 0 {
                    let ly = m.trailing_zeros() as usize;
                    m &= m - 1;
                    tile.counts[col_base | ly] = 1;
                }
            }
            tile.max_est = 1;
        }
        self.overflow_counts.clear();
    }

    /// Decrement vertical column span `(gx, lo..=hi)` in-tile.
    #[inline]
    pub fn remove_span(&mut self, gx: i32, lo: i32, hi: i32) {
        if hi < lo || self.count == 0 {
            return;
        }
        let tx = gx >> REF_TILE_BITS;
        let lx = (gx & REF_TILE_MASK) as usize;
        let ty_lo = lo >> REF_TILE_BITS;
        let ty_hi = hi >> REF_TILE_BITS;
        for ty in ty_lo..=ty_hi {
            let t = match self.find_tile(tx, ty) {
                Some(idx) => idx,
                None => continue,
            };
            let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
            let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
            let _ = self.remove_tile_col_mask(t, gx, ty, lx, y0, y1);
        }
    }

    /// Decrement vertical column span `(gx, lo..=hi)`, calling `on_one_to_zero(gy)`
    /// for each cell that dropped to refcount 0.
    #[inline]
    pub fn remove_span_notify<F: FnMut(i32)>(&mut self, gx: i32, lo: i32, hi: i32, mut on_one_to_zero: F) {
        if hi < lo || self.count == 0 {
            return;
        }
        let tx = gx >> REF_TILE_BITS;
        let lx = (gx & REF_TILE_MASK) as usize;
        let ty_lo = lo >> REF_TILE_BITS;
        let ty_hi = hi >> REF_TILE_BITS;
        for ty in ty_lo..=ty_hi {
            let t = match self.find_tile(tx, ty) {
                Some(idx) => idx,
                None => continue,
            };
            let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
            let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
            let mut clr_mask = self.remove_tile_col_mask(t, gx, ty, lx, y0, y1);
            if clr_mask != 0 {
                let base_y = ty << REF_TILE_BITS;
                while clr_mask != 0 {
                    let ly = clr_mask.trailing_zeros() as i32;
                    clr_mask &= clr_mask - 1;
                    on_one_to_zero(base_y | ly);
                }
            }
        }
    }

    /// Visit every cell with refcount > 0 via column bitmask scan.
    #[inline]
    pub fn for_each_set<F: FnMut(i32, i32, u64)>(&self, mut f: F) {
        if self.count == 0 {
            return;
        }
        let has_ov = !self.overflow_counts.is_empty();
        for (tile, &(tx, ty)) in self.tiles.iter().zip(self.tile_coords.iter()) {
            let base_x = tx << REF_TILE_BITS;
            let base_y = ty << REF_TILE_BITS;
            for lx in 0..16usize {
                let mut m = tile.col_mask[lx];
                if m == 0 {
                    continue;
                }
                let col_base = lx << REF_TILE_BITS;
                let gx = base_x | (lx as i32);
                while m != 0 {
                    let ly = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let gy = base_y | (ly as i32);
                    let raw = tile.counts[col_base | ly];
                    let cnt = if raw == u16::MAX && has_ov {
                        self.overflow_counts.get(&pack_xy(gx, gy)).copied().unwrap_or(u16::MAX as u64)
                    } else {
                        raw as u64
                    };
                    f(gx, gy, cnt);
                }
            }
        }
    }

    /// Bounding box of occupied tiles (conservative O(#tiles) bound for batch bitmap growth).
    pub fn tile_bounds(&self) -> Option<(i32, i32, i32, i32)> {
        if self.count == 0 {
            return None;
        }
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for (tile, &(tx, ty)) in self.tiles.iter().zip(self.tile_coords.iter()) {
            if tile.is_empty() {
                continue;
            }
            let x0 = tx << REF_TILE_BITS;
            let y0 = ty << REF_TILE_BITS;
            let x1 = x0 | REF_TILE_MASK;
            let y1 = y0 | REF_TILE_MASK;
            if x0 < min_x { min_x = x0; }
            if y0 < min_y { min_y = y0; }
            if x1 > max_x { max_x = x1; }
            if y1 > max_y { max_y = y1; }
        }
        if min_x <= max_x { Some((min_x, min_y, max_x, max_y)) } else { None }
    }

    pub fn clear(&mut self) {
        self.tiles.clear();
        self.tile_coords.clear();
        self.dir.clear();
        self.overflow_counts.clear();
        self.count = 0;
        self.last_idx = u32::MAX;
    }

    /// Drop any completely-emptied tiles and shrink backing buffers.
    pub fn shrink_to_fit(&mut self) {
        if self.count == 0 {
            self.clear();
            self.tiles.shrink_to_fit();
            self.tile_coords.shrink_to_fit();
            self.dir.shrink_to_fit();
            self.overflow_counts.shrink_to_fit();
            return;
        }
        let mut new_tiles = Vec::with_capacity(self.tiles.len());
        let mut new_coords = Vec::with_capacity(self.tile_coords.len());
        let mut new_dir = DenseTileDir::new();
        for (tile, coords) in self.tiles.drain(..).zip(self.tile_coords.drain(..)) {
            if !tile.is_empty() {
                let idx = new_tiles.len() as u32;
                new_dir.insert(coords.0, coords.1, idx);
                new_tiles.push(tile);
                new_coords.push(coords);
            }
        }
        new_tiles.shrink_to_fit();
        new_coords.shrink_to_fit();
        new_dir.shrink_to_fit();
        self.overflow_counts.shrink_to_fit();
        self.tiles = new_tiles;
        self.tile_coords = new_coords;
        self.dir = new_dir;
        self.last_idx = u32::MAX;
    }
}

/// Per-layer bitmap of blocked cells (S2, issue #384). A PURE CACHE of
/// "refcount > 0" for `GridObstacleMap.blocked_cells`: the refcount hashmaps
/// remain authoritative, and the bitmap is written ONLY at the 0->1 / 1->0
/// transitions inside the very same functions that touch the refcounts
/// (add_blocked_cell[s_batch], merge_blocked_from, remove_blocked_cells_batch)
/// -- never anywhere else, to keep the #208/#309 desync class closed.
///
/// The window grows lazily to cover the cells actually blocked (with a margin
/// so growth amortizes). Cells outside a size-capped window land in a per-layer
/// overflow hash set, so pathological coordinates degrade performance, never
/// correctness. `test()` is the is_blocked hot path: one bounds check + one
/// bit load (the overflow branch is a cheap is_empty() when unused).
#[derive(Clone)]
struct BlockedBitmap {
    min_x: i32,   // always 64-aligned (min_x & 63 == 0)
    min_y: i32,
    width: i32,   // always a multiple of 64 (0 = empty)
    height: i32,
    row_words: usize,       // width / 64
    words_per_layer: usize, // height * row_words
    num_layers: usize,
    bits: Vec<u64>, // num_layers * words_per_layer, layer-major, row-aligned
    overflow: Vec<FxHashSet<u64>>, // per-layer cells outside the capped window
}

/// Window growth margin in cells (amortizes reallocation).
const BITMAP_GROW_MARGIN: i32 = 128;
/// Hard cap on window area per layer (cells). 1<<26 cells = 8 MB of bits per
/// layer; a realistic board at 0.02-0.1 mm grid is a few thousand cells across,
/// far below this. Beyond the cap, cells go to the overflow sets.
const BITMAP_MAX_CELLS: i64 = 1 << 26;

impl BlockedBitmap {
    fn clone_window(&self, w: Window16) -> Self {
        let mut out = Self::new(self.num_layers);
        let x0 = w.tx0 << 4;
        let y0 = w.ty0 << 4;
        let x1 = (w.tx1 << 4) | 15;
        let y1 = (w.ty1 << 4) | 15;

        if self.width > 0 {
            let sx1 = (self.min_x as i64 + self.width as i64 - 1) as i32;
            let sy1 = (self.min_y as i64 + self.height as i64 - 1) as i32;
            let a = x0.max(self.min_x);
            let b = x1.min(sx1);
            let c = y0.max(self.min_y);
            let d = y1.min(sy1);

            if a <= b && c <= d {
                out.min_x = a & !63;
                out.min_y = c;
                out.width = ((b | 63) as i64 - out.min_x as i64 + 1) as i32;
                out.height = (d as i64 - c as i64 + 1) as i32;
                out.row_words = out.width as usize >> 6;
                out.words_per_layer = out.row_words * out.height as usize;

                let rw = out.row_words;
                let xoff = ((out.min_x as i64 - self.min_x as i64) >> 6) as usize;
                let yoff = (c as i64 - self.min_y as i64) as usize;
                let first_mask = !0u64 << (a & 63);
                let last_mask = !0u64 >> (63 - (b & 63));

                out.bits.resize(out.words_per_layer * self.num_layers, 0);
                for l in 0..self.num_layers {
                    for row in 0..out.height as usize {
                        let src = l * self.words_per_layer + (row + yoff) * self.row_words + xoff;
                        let dst = l * out.words_per_layer + row * rw;
                        out.bits[dst..dst + rw].copy_from_slice(&self.bits[src..src + rw]);
                        out.bits[dst] &= first_mask;
                        out.bits[dst + rw - 1] &= last_mask;
                    }
                }
            }
        }

        for (l, overflow) in self.overflow.iter().enumerate() {
            for &key in overflow {
                let (gx, gy) = unpack_xy(key);
                if w.contains(gx >> 4, gy >> 4) {
                    out.set_fast(gx, gy, l);
                }
            }
        }
        out
    }

    fn new(num_layers: usize) -> Self {
        Self {
            min_x: 0,
            min_y: 0,
            width: 0,
            height: 0,
            row_words: 0,
            words_per_layer: 0,
            num_layers,
            bits: Vec::new(),
            overflow: (0..num_layers).map(|_| FxHashSet::default()).collect(),
        }
    }

    /// Word index within a layer and bit offset (0..64), or None if outside the window.
    #[inline]
    fn word_and_bit(&self, gx: i32, gy: i32) -> Option<(usize, u32)> {
        let dx = gx.wrapping_sub(self.min_x);
        let dy = gy.wrapping_sub(self.min_y);
        if (dx as u32) < self.width as u32 && (dy as u32) < self.height as u32 {
            Some((dy as usize * self.row_words + ((dx as usize) >> 6), (dx & 63) as u32))
        } else {
            None
        }
    }

    /// Total number of set bits across all layers plus overflow cells (#422:
    /// used only by get_static_stats for memory diagnostics -- popcount is O(bits)
    /// but this is off the routing hot path).
    fn population(&self) -> usize {
        let bits: usize = self.bits.iter().map(|w| w.count_ones() as usize).sum();
        let ov: usize = self.overflow.iter().map(|s| s.len()).sum();
        bits + ov
    }

    /// True when the layer has zero blocked cells in both dense storage and overflow.
    #[inline]
    fn is_layer_empty(&self, layer: usize) -> bool {
        self.width == 0 && self.overflow.get(layer).map_or(true, |o| o.is_empty())
    }

    /// Extract a 9-bit 3x3 mask around `(cx, cy)` on `layer` in one shot when
    /// `[cx-1..=cx+1] x [cy-1..=cy+1]` lies strictly inside dense storage.
    /// Bit layout: `bit = (dy + 1) * 3 + (dx + 1)` for `dx, dy in {-1, 0, 1}`.
    /// Returns `Some(0)` if the layer is completely empty.
    #[inline]
    fn mask_3x3(&self, cx: i32, cy: i32, layer: usize) -> Option<u16> {
        if self.width == 0 {
            return if self.overflow[layer].is_empty() {
                Some(0)
            } else {
                None
            };
        }
        let dx = (cx as i64) - (self.min_x as i64);
        let dy = (cy as i64) - (self.min_y as i64);
        if dx < 1 || dx + 1 >= self.width as i64 || dy < 1 || dy + 1 >= self.height as i64 {
            return None;
        }
        let dx_u = dx as usize;
        let dy_u = dy as usize;
        let rw = self.row_words;
        let row_mid = layer * self.words_per_layer + dy_u * rw;
        let row_up = row_mid - rw;
        let row_dn = row_mid + rw;
        let w = dx_u >> 6;
        let b = dx_u & 63;
        let (m0, m1, m2) = if b >= 1 && b <= 62 {
            let sh = b - 1;
            (
                ((self.bits[row_up + w] >> sh) & 7) as u16,
                ((self.bits[row_mid + w] >> sh) & 7) as u16,
                ((self.bits[row_dn + w] >> sh) & 7) as u16,
            )
        } else if b == 0 {
            let wm = w - 1;
            (
                ((((self.bits[row_up + wm] >> 63) & 1) | ((self.bits[row_up + w] & 3) << 1))) as u16,
                ((((self.bits[row_mid + wm] >> 63) & 1) | ((self.bits[row_mid + w] & 3) << 1))) as u16,
                ((((self.bits[row_dn + wm] >> 63) & 1) | ((self.bits[row_dn + w] & 3) << 1))) as u16,
            )
        } else {
            let wp = w + 1;
            (
                ((((self.bits[row_up + w] >> 62) & 3) | ((self.bits[row_up + wp] & 1) << 2))) as u16,
                ((((self.bits[row_mid + w] >> 62) & 3) | ((self.bits[row_mid + wp] & 1) << 2))) as u16,
                ((((self.bits[row_dn + w] >> 62) & 3) | ((self.bits[row_dn + wp] & 1) << 2))) as u16,
            )
        };
        Some(m0 | (m1 << 3) | (m2 << 6))
    }

    /// Hot-path test: is the cell's blocked bit set?
    #[inline]
    fn test(&self, gx: i32, gy: i32, layer: usize) -> bool {
        if self.width == 0 {
            let ov = &self.overflow[layer];
            return !ov.is_empty() && ov.contains(&pack_xy(gx, gy));
        }
        match self.word_and_bit(gx, gy) {
            Some((w_off, bit)) => {
                let w = self.bits[layer * self.words_per_layer + w_off];
                (w >> bit) & 1 != 0
            }
            None => {
                let ov = &self.overflow[layer];
                !ov.is_empty() && ov.contains(&pack_xy(gx, gy))
            }
        }
    }

    #[inline]
    pub(crate) fn is_completely_empty(&self) -> bool {
        self.width == 0 && self.overflow.iter().all(|o| o.is_empty())
    }

    /// Word range covering the row segment [x0..=x1] on row y for `layer`.
    /// Because every row is 64-bit aligned (`row_words`), words NEVER straddle
    /// adjacent rows. Returns `(row_base_word, w0, w1, dx0, dx1)` where `w0..=w1`
    /// are word indices within the row and `dx0..=dx1` are bit offsets within the row.
    #[inline]
    fn row_word_range(&self, layer: usize, y: i32, x0: i32, x1: i32)
        -> Option<(usize, usize, usize, usize, usize)> {
        if self.width == 0 {
            return None;
        }
        let dy = y.wrapping_sub(self.min_y);
        if (dy as u32) >= self.height as u32 {
            return None;
        }
        let dx0 = (x0 as i64 - self.min_x as i64).max(0);
        let dx1 = (x1 as i64 - self.min_x as i64).min(self.width as i64 - 1);
        if dx0 > dx1 {
            return None;
        }
        let dx0 = dx0 as usize;
        let dx1 = dx1 as usize;
        let row_base = layer * self.words_per_layer + dy as usize * self.row_words;
        Some((row_base, dx0 >> 6, dx1 >> 6, dx0, dx1))
    }

    /// Extract a 64-bit horizontal slice covering `[base_x .. base_x + 64)` on
    /// row `y` for `layer`. `base_x` MUST be 64-aligned (`(tx as i64) << 6`).
    /// Because `min_x` and `width` are always 64-aligned, this is ONE u64 load!
    #[inline]
    fn extract_u64_row(&self, layer: usize, y: i64, base_x: i64) -> u64 {
        debug_assert_eq!(base_x & 63, 0);
        if self.width == 0 {
            return 0;
        }
        let dy = y - self.min_y as i64;
        if dy < 0 || dy >= self.height as i64 {
            return 0;
        }
        let dx = base_x - self.min_x as i64;
        if dx < 0 || dx >= self.width as i64 {
            return 0;
        }
        let w_idx = (dx as usize) >> 6;
        self.bits[layer * self.words_per_layer + dy as usize * self.row_words + w_idx]
    }

    /// Mask a row word `wi` to the bits in `[dx0, dx1]` (row-relative bit indices).
    #[inline]
    fn mask_word(word: u64, wi: usize, dx0: usize, dx1: usize) -> u64 {
        let w_lo = wi * 64;
        let w_hi = w_lo + 63;
        let lo_bit = dx0.max(w_lo);
        let hi_bit = dx1.min(w_hi);
        if lo_bit > hi_bit {
            return 0;
        }
        let mask = (!0u64 << (lo_bit - w_lo)) & (!0u64 >> (63 - (hi_bit - w_lo)));
        word & mask
    }

    /// Mark a cell blocked (refcount transitioned 0 -> 1), growing the window if needed.
    #[inline]
    fn set(&mut self, gx: i32, gy: i32, layer: usize) {
        if let Some((w_off, bit)) = self.word_and_bit(gx, gy) {
            self.bits[layer * self.words_per_layer + w_off] |= 1u64 << bit;
            return;
        }
        self.ensure_bounds(gx, gy, gx, gy);
        self.set_fast(gx, gy, layer);
    }

    /// Mark a cell blocked assuming `ensure_bounds` was already called for this batch
    /// (never triggers window growth; falls back to overflow if outside capped window).
    #[inline]
    fn set_fast(&mut self, gx: i32, gy: i32, layer: usize) {
        match self.word_and_bit(gx, gy) {
            Some((w_off, bit)) => {
                self.bits[layer * self.words_per_layer + w_off] |= 1u64 << bit;
            }
            None => {
                self.overflow[layer].insert(pack_xy(gx, gy));
            }
        }
    }

    /// Wave 30A-1: 64-bit word-fill for an entire horizontal row segment `[x0..=x1]` at `gy`.
    #[inline]
    fn set_row_range(&mut self, x0: i32, x1: i32, gy: i32, layer: usize) {
        if x0 > x1 {
            return;
        }
        let dy = (gy as i64) - (self.min_y as i64);
        let dx0_i = (x0 as i64) - (self.min_x as i64);
        let dx1_i = (x1 as i64) - (self.min_x as i64);
        if self.width > 0
            && dy >= 0
            && dy < (self.height as i64)
            && dx0_i >= 0
            && dx1_i < (self.width as i64)
        {
            let dx0 = dx0_i as usize;
            let dx1 = dx1_i as usize;
            let row_off = layer * self.words_per_layer + (dy as usize) * self.row_words;
            let w0 = dx0 >> 6;
            let w1 = dx1 >> 6;
            let lo_mask = !0u64 << (dx0 & 63);
            let hi_mask = !0u64 >> (63 - (dx1 & 63));
            if w0 == w1 {
                self.bits[row_off + w0] |= lo_mask & hi_mask;
            } else {
                self.bits[row_off + w0] |= lo_mask;
                if w0 + 1 < w1 {
                    self.bits[row_off + w0 + 1..row_off + w1].fill(!0u64);
                }
                self.bits[row_off + w1] |= hi_mask;
            }
        } else {
            for gx64 in (x0 as i64)..=(x1 as i64) {
                self.set_fast(gx64 as i32, gy, layer);
            }
        }
    }

    /// Unmark a cell (refcount transitioned 1 -> 0).
    #[inline]
    fn clear(&mut self, gx: i32, gy: i32, layer: usize) {
        match self.word_and_bit(gx, gy) {
            Some((w_off, bit)) => {
                self.bits[layer * self.words_per_layer + w_off] &= !(1u64 << bit);
            }
            None => {
                self.overflow[layer].remove(&pack_xy(gx, gy));
            }
        }
    }

    /// True iff the dense bitmap window currently covers every cell in
    /// `[min_x..=max_x, min_y..=max_y]`. Must be checked after `ensure_bounds`
    /// before indexing `self.bits` directly, because `ensure_bounds` declines
    /// growth when the requested span exceeds `BITMAP_MAX_CELLS`.
    #[inline]
    fn covers_bounds(&self, min_x: i32, min_y: i32, max_x: i32, max_y: i32) -> bool {
        self.width > 0
            && (min_x as i64) >= (self.min_x as i64)
            && (max_x as i64) < (self.min_x as i64 + self.width as i64)
            && (min_y as i64) >= (self.min_y as i64)
            && (max_y as i64) < (self.min_y as i64 + self.height as i64)
    }

    /// Ensure the window covers `[req_min_x..=req_max_x, req_min_y..=req_max_y]`
    /// in a single O(old_words) row-memcpy reallocation with amortized doubling
    /// margin. Keeps `min_x` and `width` 64-aligned so every row copy is an
    /// exact slice memcpy. Refuses to grow past BITMAP_MAX_CELLS (overflow fallback).
    fn ensure_bounds(&mut self, req_min_x: i32, req_min_y: i32, req_max_x: i32, req_max_y: i32) {
        if req_min_x > req_max_x || req_min_y > req_max_y {
            return;
        }
        if self.width > 0 {
            let cur_min_x = self.min_x as i64;
            let cur_max_x = cur_min_x + self.width as i64 - 1;
            let cur_min_y = self.min_y as i64;
            let cur_max_y = cur_min_y + self.height as i64 - 1;
            if (req_min_x as i64) >= cur_min_x
                && (req_max_x as i64) <= cur_max_x
                && (req_min_y as i64) >= cur_min_y
                && (req_max_y as i64) <= cur_max_y
            {
                return;
            }
        }

        let compute_aligned = |mx: i32, my: i32| -> Option<(i32, i32, i32, i32)> {
            let (mut nmin_x, mut nmin_y, mut nmax_x, mut nmax_y) = (
                req_min_x.saturating_sub(mx),
                req_min_y.saturating_sub(my),
                req_max_x.saturating_add(mx),
                req_max_y.saturating_add(my),
            );
            if self.width > 0 {
                let old_max_x = (self.min_x as i64 + self.width as i64 - 1) as i32;
                let old_max_y = (self.min_y as i64 + self.height as i64 - 1) as i32;
                nmin_x = nmin_x.min(self.min_x);
                nmin_y = nmin_y.min(self.min_y);
                nmax_x = nmax_x.max(old_max_x);
                nmax_y = nmax_y.max(old_max_y);
            }
            // Align x window to 64-cell boundaries (i32::MIN & !63 == i32::MIN,
            // i32::MAX | 63 == i32::MAX -- never overflows or underflows).
            nmin_x &= !63;
            nmax_x |= 63;
            let nw = nmax_x as i64 - nmin_x as i64 + 1;
            let nh = nmax_y as i64 - nmin_y as i64 + 1;
            if nw <= 0 || nh <= 0 || nw > i32::MAX as i64 || nh > i32::MAX as i64 {
                return None;
            }
            if nw.saturating_mul(nh) > BITMAP_MAX_CELLS {
                return None;
            }
            Some((nmin_x, nmin_y, nw as i32, nh as i32))
        };

        let margin_x = (self.width / 2).max(BITMAP_GROW_MARGIN);
        let margin_y = (self.height / 2).max(BITMAP_GROW_MARGIN);
        let (new_min_x, new_min_y, new_w, new_h) = match compute_aligned(margin_x, margin_y)
            .or_else(|| compute_aligned(BITMAP_GROW_MARGIN, BITMAP_GROW_MARGIN))
            .or_else(|| compute_aligned(0, 0))
        {
            Some(b) => b,
            None => return, // caller falls back to overflow set
        };

        let new_rw = (new_w as usize) >> 6;
        let new_words = match (new_h as usize).checked_mul(new_rw) {
            Some(w) => w,
            None => return,
        };
        let total_words = match self.num_layers.checked_mul(new_words) {
            Some(t) => t,
            None => return,
        };
        let mut new_bits = vec![0u64; total_words];

        // Word-aligned row memcpy (both old min_x and new min_x are multiples of 64).
        if self.width > 0 {
            let word_shift = ((self.min_x as i64 - new_min_x as i64) >> 6) as usize;
            let y_shift = (self.min_y as i64 - new_min_y as i64) as usize;
            let old_rw = self.row_words;
            let old_h = self.height as usize;
            for layer in 0..self.num_layers {
                let old_base = layer * self.words_per_layer;
                let new_base = layer * new_words;
                for dy in 0..old_h {
                    let src_off = old_base + dy * old_rw;
                    let dst_off = new_base + (dy + y_shift) * new_rw + word_shift;
                    new_bits[dst_off..dst_off + old_rw]
                        .copy_from_slice(&self.bits[src_off..src_off + old_rw]);
                }
            }
        }

        self.min_x = new_min_x;
        self.min_y = new_min_y;
        self.width = new_w;
        self.height = new_h;
        self.row_words = new_rw;
        self.words_per_layer = new_words;
        self.bits = new_bits;

        // Migrate overflow cells that now fall inside the window.
        for layer in 0..self.num_layers {
            if self.overflow[layer].is_empty() {
                continue;
            }
            let inside: Vec<u64> = self.overflow[layer]
                .iter()
                .copied()
                .filter(|&key| {
                    let (x, y) = unpack_xy(key);
                    self.word_and_bit(x, y).is_some()
                })
                .collect();
            for key in inside {
                self.overflow[layer].remove(&key);
                let (x, y) = unpack_xy(key);
                if let Some((w_off, bit)) = self.word_and_bit(x, y) {
                    self.bits[layer * self.words_per_layer + w_off] |= 1u64 << bit;
                }
            }
        }
    }
}

/// Per-layer exempt cell set with bounding box for fast tile/row rejection.
pub(crate) struct LayerExempt {
    pub(crate) lidx: i32,
    pub(crate) min_x: i32,
    pub(crate) max_x: i32,
    pub(crate) min_y: i32,
    pub(crate) max_y: i32,
    pub(crate) set: rustc_hash::FxHashSet<(i32, i32)>,
}

fn build_layer_exempt(
    exempt_by_layer: &[(i32, PyReadonlyArray2<i32>)],
) -> PyResult<Vec<LayerExempt>> {
    let mut ex_layers: Vec<LayerExempt> = Vec::with_capacity(exempt_by_layer.len());
    for (lidx, pts_arr) in exempt_by_layer {
        let pv = pts_arr.as_array();
        if pv.nrows() == 0 {
            continue;
        }
        if pv.ncols() != 2 {
            return Err(PyValueError::new_err(
                "exempt_by_layer entries must have shape (N, 2)",
            ));
        }
        if let Some(existing) = ex_layers.iter_mut().find(|e| e.lidx == *lidx) {
            existing.set.reserve(pv.nrows());
            if let Some(sl) = pv.as_slice() {
                for c in sl.chunks_exact(2) {
                    let (x, y) = (c[0], c[1]);
                    if x < existing.min_x { existing.min_x = x; }
                    if x > existing.max_x { existing.max_x = x; }
                    if y < existing.min_y { existing.min_y = y; }
                    if y > existing.max_y { existing.max_y = y; }
                    existing.set.insert((x, y));
                }
            } else {
                for row in pv.rows() {
                    let (x, y) = (row[0], row[1]);
                    if x < existing.min_x { existing.min_x = x; }
                    if x > existing.max_x { existing.max_x = x; }
                    if y < existing.min_y { existing.min_y = y; }
                    if y > existing.max_y { existing.max_y = y; }
                    existing.set.insert((x, y));
                }
            }
            continue;
        }
        let mut min_x = i32::MAX;
        let mut max_x = i32::MIN;
        let mut min_y = i32::MAX;
        let mut max_y = i32::MIN;
        let mut set = rustc_hash::FxHashSet::default();
        set.reserve(pv.nrows());
        if let Some(sl) = pv.as_slice() {
            for c in sl.chunks_exact(2) {
                let (x, y) = (c[0], c[1]);
                if x < min_x { min_x = x; }
                if x > max_x { max_x = x; }
                if y < min_y { min_y = y; }
                if y > max_y { max_y = y; }
                set.insert((x, y));
            }
        } else {
            for row in pv.rows() {
                let (x, y) = (row[0], row[1]);
                if x < min_x { min_x = x; }
                if x > max_x { max_x = x; }
                if y < min_y { min_y = y; }
                if y > max_y { max_y = y; }
                set.insert((x, y));
            }
        }
        ex_layers.push(LayerExempt {
            lidx: *lidx,
            min_x,
            max_x,
            min_y,
            max_y,
            set,
        });
    }
    Ok(ex_layers)
}

#[inline]
fn is_cell_exempt(ex_layers: &[LayerExempt], l: i32, x: i32, y: i32) -> bool {
    for ex in ex_layers {
        if ex.lidx == l {
            return x >= ex.min_x
                && x <= ex.max_x
                && y >= ex.min_y
                && y <= ex.max_y
                && ex.set.contains(&(x, y));
        }
    }
    false
}

/// Persistent Arc-backed per-layer proximity field for zero-copy attachment
/// onto `GridObstacleMap` (eliminates re-inserting 500k-1M unchanged static/
/// fragility/track proximity rows on every net prepare).
/// Zero-filled 16x16 proximity tile for stack-array initialization in `router.rs`.
pub(crate) static EMPTY_PROX_TILE: [i32; PROX_TILE_CELLS] = [0; PROX_TILE_CELLS];

/// Per-layer sparse 16x16 tile bitmasks (`[u64; 4]` = 256 bits) for own-pad
/// exempt cells. Typically holds only 2-10 tiles per net across the entire board.
pub(crate) type LayerExemptTiles = Vec<FxHashMap<u64, [u64; 4]>>;

/// Wave 35A: Zero-copy Arc-shared `ProximityField` attached to a `GridObstacleMap`
/// with a shared sparse tile-bitmask of own-pad exempt cells and optional skip layers.
#[derive(Clone)]
pub(crate) struct ExemptProximityEntry {
    pub(crate) layers: Arc<Vec<TiledI32Map>>,
    pub(crate) skip_mask: u64,
    pub(crate) skip_extra: Vec<usize>,
    pub(crate) exempt_tiles: Arc<LayerExemptTiles>,
}

impl ExemptProximityEntry {
    #[inline]
    pub(crate) fn skips_layer(&self, layer: usize) -> bool {
        if layer < 64 {
            ((self.skip_mask >> layer) & 1) != 0
        } else {
            self.skip_extra.contains(&layer)
        }
    }

    #[inline]
    pub(crate) fn is_exempt(&self, gx: i32, gy: i32, layer: usize) -> bool {
        if let Some(lmap) = self.exempt_tiles.get(layer) {
            let tkey = pack_xy(gx >> PROX_TILE_BITS, gy >> PROX_TILE_BITS);
            if let Some(mask) = lmap.get(&tkey) {
                let slot = TiledI32Map::slot_of(gx, gy);
                return ((mask[slot >> 6] >> (slot & 63)) & 1) != 0;
            }
        }
        false
    }

    #[inline]
    pub(crate) fn get_cost(&self, gx: i32, gy: i32, layer: usize) -> i32 {
        if self.skips_layer(layer) {
            return 0;
        }
        let Some(lm) = self.layers.get(layer) else {
            return 0;
        };
        let v = lm.get(gx, gy);
        if v <= 0 || self.is_exempt(gx, gy, layer) {
            0
        } else {
            v
        }
    }
}

impl ExemptProximityEntry {
    /// M4: Clip both field layers and sparse exempt tile masks to `w` for `clone_window`.
    fn clone_window(&self, w: Window16) -> Option<Self> {
        let mut clipped_layers: Vec<TiledI32Map> = Vec::with_capacity(self.layers.len());
        let mut any_nonempty = false;
        let mut skip_mask = self.skip_mask;
        let mut skip_extra = self.skip_extra.clone();
        let mut clipped_ex: LayerExemptTiles =
            Vec::with_capacity(self.exempt_tiles.len());
        for (l, em) in self.exempt_tiles.iter().enumerate() {
            let mut m = FxHashMap::default();
            if !self.skips_layer(l) && !em.is_empty() {
                for (&tkey, &bits) in em.iter() {
                    let (tx, ty) = unpack_xy(tkey);
                    if w.contains(tx, ty) {
                        m.insert(tkey, bits);
                    }
                }
            }
            clipped_ex.push(m);
        }
        for (l, lm) in self.layers.iter().enumerate() {
            if self.skips_layer(l) || lm.is_empty() {
                clipped_layers.push(TiledI32Map::new());
                continue;
            }
            let cl = lm.clone_window(w);
            let ex_hit = clipped_ex
                .get(l)
                .map_or(0, |em| count_exempt_hits_in_layer(&cl, em));
            let eff = cl.len().saturating_sub(ex_hit);
            if eff == 0 {
                if l < 64 {
                    skip_mask |= 1u64 << l;
                } else if !skip_extra.contains(&l) {
                    skip_extra.push(l);
                }
                clipped_layers.push(TiledI32Map::new());
            } else {
                any_nonempty = true;
                clipped_layers.push(cl);
            }
        }
        if !any_nonempty {
            return None;
        }
        Some(Self {
            layers: Arc::new(clipped_layers),
            skip_mask,
            skip_extra,
            exempt_tiles: Arc::new(clipped_ex),
        })
    }
}

/// M3: Count positive cells in `lm` whose coordinates are set in sparse `exempt_lmap`
/// in O(|exempt_lmap|) time (typically 2-10 tiles per net).
#[inline]
fn count_exempt_hits_in_layer(lm: &TiledI32Map, exempt_lmap: &FxHashMap<u64, [u64; 4]>) -> usize {
    if lm.is_empty() || exempt_lmap.is_empty() {
        return 0;
    }
    let mut hits = 0usize;
    for (&tkey, mask) in exempt_lmap.iter() {
        let (tx, ty) = unpack_xy(tkey);
        let Some(tile) = lm.tile_slice(tx, ty) else {
            continue;
        };
        for (wi, &word) in mask.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                if tile[base + b] > 0 {
                    hits += 1;
                }
                w &= w - 1;
            }
        }
    }
    hits
}

fn build_exempt_tile_masks(
    num_layers: usize,
    exempt_by_layer: &[(i32, PyReadonlyArray2<i32>)],
) -> PyResult<LayerExemptTiles> {
    let mut by_layer: LayerExemptTiles = (0..num_layers).map(|_| FxHashMap::default()).collect();
    for (lidx, pts) in exempt_by_layer {
        let arr = pts.as_array();
        // L1: Skip empty arrays BEFORE shape check (matches legacy build_layer_exempt).
        if arr.nrows() == 0 {
            continue;
        }
        if arr.ncols() != 2 {
            return Err(PyValueError::new_err(
                "exempt_by_layer arrays must have shape (M, 2)",
            ));
        }
        if *lidx < 0 || (*lidx as usize) >= num_layers {
            continue;
        }
        let lmap = &mut by_layer[*lidx as usize];
        if let Some(sl) = arr.as_slice() {
            for c in sl.chunks_exact(2) {
                let gx = c[0];
                let gy = c[1];
                let tkey = pack_xy(gx >> PROX_TILE_BITS, gy >> PROX_TILE_BITS);
                let slot = TiledI32Map::slot_of(gx, gy);
                let entry = lmap.entry(tkey).or_insert([0u64; 4]);
                entry[slot >> 6] |= 1u64 << (slot & 63);
            }
        } else {
            for row in arr.rows() {
                let gx = row[0];
                let gy = row[1];
                let tkey = pack_xy(gx >> PROX_TILE_BITS, gy >> PROX_TILE_BITS);
                let slot = TiledI32Map::slot_of(gx, gy);
                let entry = lmap.entry(tkey).or_insert([0u64; 4]);
                entry[slot >> 6] |= 1u64 << (slot & 63);
            }
        }
    }
    Ok(by_layer)
}

static NEXT_PROX_FIELD_TOKEN: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_prox_field_token() -> u64 {
    NEXT_PROX_FIELD_TOKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

#[pyclass]
pub struct ProximityField {
    #[pyo3(get)]
    pub num_layers: usize,
    /// Monotonic process-wide state token bumped on every mutation and preserved
    /// across `clone_field()` (same immutable Arc snapshot). Eliminates `id()`
    /// recycling and stale in-place mutation cache keys.
    #[pyo3(get)]
    pub state_token: u64,
    pub(crate) layers: Arc<Vec<TiledI32Map>>,
}

#[pymethods]
impl ProximityField {
    #[new]
    pub fn new(num_layers: usize) -> Self {
        Self {
            num_layers,
            state_token: next_prox_field_token(),
            layers: Arc::new((0..num_layers).map(|_| TiledI32Map::new()).collect()),
        }
    }

    /// Insert [layer, gx, gy, cost] rows via per-cell max (CoW via Arc::make_mut).
    pub fn add_rows_batch(&mut self, costs: PyReadonlyArray2<i32>) -> PyResult<()> {
        let arr = costs.as_array();
        if arr.nrows() == 0 {
            return Ok(());
        }
        if arr.ncols() != 4 {
            return Err(PyValueError::new_err(
                "ProximityField.add_rows_batch expects array of shape (N, 4)",
            ));
        }
        let num_layers = self.num_layers;
        let layers = Arc::make_mut(&mut self.layers);
        if let Some(sl) = arr.as_slice() {
            TiledI32Map::set_max_lxyc_slice(layers, sl);
            self.state_token = next_prox_field_token();
            return Ok(());
        }
        for row in arr.rows() {
            let layer = row[0] as usize;
            let cost = row[3];
            if layer < num_layers && cost > 0 {
                layers[layer].set_max(row[1], row[2], cost);
            }
        }
        self.state_token = next_prox_field_token();
        Ok(())
    }

    /// Tile-level max-merge another ProximityField into this one (CoW via Arc::make_mut).
    /// Accepts `other.num_layers <= self.num_layers` (missing trailing layers treated as empty).
    pub fn merge_from(&mut self, other: &ProximityField) -> PyResult<()> {
        if other.num_layers > self.num_layers {
            return Err(PyValueError::new_err(
                "ProximityField.merge_from requires other.num_layers <= self.num_layers",
            ));
        }
        if other.is_empty() {
            return Ok(());
        }
        let layers = Arc::make_mut(&mut self.layers);
        for l in 0..other.num_layers {
            layers[l].merge_max_from(&other.layers[l]);
        }
        self.state_token = next_prox_field_token();
        Ok(())
    }

    /// O(1) Arc-shared clone of this ProximityField (preserves `state_token`).
    pub fn clone_field(&self) -> Self {
        Self {
            num_layers: self.num_layers,
            state_token: self.state_token,
            layers: Arc::clone(&self.layers),
        }
    }

    pub fn clear(&mut self) {
        self.layers = Arc::new((0..self.num_layers).map(|_| TiledI32Map::new()).collect());
        self.state_token = next_prox_field_token();
    }

    #[inline]
    pub fn get(&self, gx: i32, gy: i32, layer: usize) -> i32 {
        if layer >= self.num_layers {
            return 0;
        }
        self.layers[layer].get(gx, gy)
    }

    pub fn len(&self) -> usize {
        self.layers.iter().map(|m| m.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.iter().all(|m| m.is_empty())
    }

    /// Insert (N, 2) int32 [gx, gy] cells onto a single layer with constant `cost`
    /// via per-cell max (avoids allocating an intermediate (N, 4) array).
    pub fn add_layer_xy_const(
        &mut self,
        layer: usize,
        xy: PyReadonlyArray2<i32>,
        cost: i32,
    ) -> PyResult<()> {
        let arr = xy.as_array();
        if arr.ncols() != 2 {
            return Err(PyValueError::new_err(
                "ProximityField.add_layer_xy_const expects array of shape (N, 2)",
            ));
        }
        if arr.nrows() == 0 || cost <= 0 || layer >= self.num_layers {
            return Ok(());
        }
        let layers = Arc::make_mut(&mut self.layers);
        let lmap = &mut layers[layer];
        if let Some(sl) = arr.as_slice() {
            for c in sl.chunks_exact(2) {
                lmap.set_max(c[0], c[1], cost);
            }
        } else {
            for row in arr.rows() {
                lmap.set_max(row[0], row[1], cost);
            }
        }
        self.state_token = next_prox_field_token();
        Ok(())
    }

    /// Rasterize Bresenham slot-penalty segments directly into `self.layers[lidx]`
    /// via per-cell max (zero intermediate FxHashMap / sort / numpy array).
    pub fn rasterize_slot_field(
        &mut self,
        lidx: usize,
        segs: Vec<(i32, i32, i32, i32, usize)>,
        offsets_list: Vec<Vec<(i32, i32, i32)>>,
        sample_every: usize,
    ) -> PyResult<()> {
        if lidx >= self.num_layers || segs.is_empty() {
            return Ok(());
        }
        let step_every = sample_every.max(1);
        let layers = Arc::make_mut(&mut self.layers);
        let lmap = &mut layers[lidx];
        for &(gx1, gy1, gx2, gy2, bi) in &segs {
            if bi >= offsets_list.len() {
                continue;
            }
            let offs = &offsets_list[bi];
            if offs.is_empty() {
                continue;
            }
            let dx = (gx2 as i64 - gx1 as i64).abs();
            let dy = (gy2 as i64 - gy1 as i64).abs();
            let sx: i64 = if gx1 < gx2 { 1 } else { -1 };
            let sy: i64 = if gy1 < gy2 { 1 } else { -1 };
            let mut err = dx - dy;
            let mut gx = gx1 as i64;
            let mut gy = gy1 as i64;
            let gx2_64 = gx2 as i64;
            let gy2_64 = gy2 as i64;
            let mut idx = 0usize;
            loop {
                if idx % step_every == 0 {
                    for &(odx, ody, ov) in offs {
                        if ov > 0 {
                            let cx = gx + odx as i64;
                            let cy = gy + ody as i64;
                            if cx >= i32::MIN as i64
                                && cx <= i32::MAX as i64
                                && cy >= i32::MIN as i64
                                && cy <= i32::MAX as i64
                            {
                                lmap.set_max(cx as i32, cy as i32, ov);
                            }
                        }
                    }
                }
                if gx == gx2_64 && gy == gy2_64 {
                    break;
                }
                let e2 = err * 2;
                if e2 > -dy {
                    err -= dy;
                    gx += sx;
                }
                if e2 < dx {
                    err += dx;
                    gy += sy;
                }
                idx += 1;
            }
        }
        self.state_token = next_prox_field_token();
        Ok(())
    }

    /// Wave 34A: Incrementally update fragility costs for window `[wj0..wj1, wi0..wi1]`
    /// directly inside `self.layers[li]` in O(window) time (bit-exact with
    /// `fragility_rows_from_dist_rs`, zero `(N, 4)` array allocation/realloc/vstack).
    #[pyo3(signature = (mask, dist, li, gx0, gy0, wj0, wj1, wi0, wi1, depth, scaled_cost, layer_scale=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_fragility_window(
        &mut self,
        mask: PyReadonlyArray2<bool>,
        dist: PyReadonlyArray2<i16>,
        li: usize,
        gx0: i32,
        gy0: i32,
        wj0: usize,
        wj1: usize,
        wi0: usize,
        wi1: usize,
        depth: i32,
        scaled_cost: f64,
        layer_scale: Option<f64>,
    ) -> PyResult<()> {
        if li >= self.num_layers {
            return Err(PyValueError::new_err(
                "set_fragility_window: layer index out of range",
            ));
        }
        let mv = mask.as_array();
        let dv = dist.as_array();
        if mv.shape() != dv.shape() {
            return Err(PyValueError::new_err(
                "set_fragility_window: mask and dist shapes must match",
            ));
        }
        let ny = mv.nrows();
        let nx = mv.ncols();
        if wj0 >= wj1 || wi0 >= wi1 || wj0 >= ny || wi0 >= nx {
            return Ok(());
        }
        let j_end = wj1.min(ny);
        let i_end = wi1.min(nx);
        // L1: Validate coordinate bounds consistently with `fragility_rows_from_dist_rs`.
        let max_j_off = i32::try_from(j_end - 1).map_err(|_| {
            PyValueError::new_err("set_fragility_window: y window exceeds i32 range")
        })?;
        let max_i_off = i32::try_from(i_end - 1).map_err(|_| {
            PyValueError::new_err("set_fragility_window: x window exceeds i32 range")
        })?;
        if gy0.checked_add(max_j_off).is_none() || gx0.checked_add(max_i_off).is_none() {
            return Err(PyValueError::new_err(
                "set_fragility_window: grid coordinate overflow",
            ));
        }
        let layers = Arc::make_mut(&mut self.layers);
        let lm = &mut layers[li];
        // M3: depth <= 0 matches fragility_rows_from_dist_rs (emits empty) by clearing the window.
        if depth <= 0 {
            for j in wj0..j_end {
                let gy = gy0 + j as i32;
                for i in wi0..i_end {
                    lm.set_exact(gx0 + i as i32, gy, 0);
                }
            }
            self.state_token = next_prox_field_token();
            return Ok(());
        }
        let depth_f = depth as f64;
        #[inline]
        fn compute_cost(d: i16, depth_f: f64, scaled_cost: f64, layer_scale: Option<f64>) -> i32 {
            let frag = 1.0 - ((d as f64) - 1.0) / depth_f;
            let raw = match layer_scale {
                Some(sc) => (frag * scaled_cost) * sc,
                None => frag * scaled_cost,
            };
            (raw as i32).max(1)
        }
        let lut_len = (depth as usize).min(4096) + 1;
        let mut cost_lut = vec![0i32; lut_len];
        for d in 1..lut_len {
            cost_lut[d] = compute_cost(d as i16, depth_f, scaled_cost, layer_scale);
        }
        if let (Some(ms), Some(ds)) = (mv.as_slice(), dv.as_slice()) {
            for j in wj0..j_end {
                let gy = gy0 + j as i32;
                let row_off = j * nx;
                for i in wi0..i_end {
                    let idx = row_off + i;
                    let c = if ms[idx] {
                        let d = ds[idx];
                        if d > 0 {
                            let du = d as usize;
                            if du < lut_len {
                                cost_lut[du]
                            } else {
                                compute_cost(d, depth_f, scaled_cost, layer_scale)
                            }
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    lm.set_exact(gx0 + i as i32, gy, c);
                }
            }
        } else {
            for j in wj0..j_end {
                let gy = gy0 + j as i32;
                for i in wi0..i_end {
                    let c = if mv[[j, i]] {
                        let d = dv[[j, i]];
                        if d > 0 {
                            let du = d as usize;
                            if du < lut_len {
                                cost_lut[du]
                            } else {
                                compute_cost(d, depth_f, scaled_cost, layer_scale)
                            }
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    lm.set_exact(gx0 + i as i32, gy, c);
                }
            }
        }
        self.state_token = next_prox_field_token();
        Ok(())
    }

    /// Export positive cells as a deterministic sorted (N, 4) int32 [layer, gx, gy, cost] array.
    #[pyo3(signature = (skip_layers=None))]
    pub fn to_array<'py>(
        &self,
        py: Python<'py>,
        skip_layers: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let mut total = 0usize;
        for (l, m) in self.layers.iter().enumerate() {
            if skip_layers.as_ref().map_or(false, |sk| sk.contains(&l)) {
                continue;
            }
            total += m.len();
        }
        if total == 0 {
            let empty = numpy::ndarray::Array2::<i32>::zeros((0, 4));
            return Ok(empty.into_pyarray(py));
        }
        let mut flat = Vec::with_capacity(total * 4);
        let mut layer_items: Vec<(i32, i32, i32)> = Vec::new();
        for (l, m) in self.layers.iter().enumerate() {
            if skip_layers.as_ref().map_or(false, |sk| sk.contains(&l)) || m.is_empty() {
                continue;
            }
            layer_items.clear();
            layer_items.reserve(m.len());
            m.for_each_nonzero(|gx, gy, v| layer_items.push((gx, gy, v)));
            layer_items.sort_unstable_by_key(|&(gx, gy, _)| (gx, gy));
            let li = l as i32;
            for &(gx, gy, v) in &layer_items {
                flat.push(li);
                flat.push(gx);
                flat.push(gy);
                flat.push(v);
            }
        }
        let nrows = flat.len() / 4;
        let out = numpy::ndarray::Array2::from_shape_vec((nrows, 4), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    }
}

/// Soft inner-layer via-column protection entry for a bare BGA ball.
/// Fast inline path holds up to 2 distinct `(owner_net, pad_layer)` entries
/// directly in the 16x16 tile; cells with >=3 overlapping contributors set
/// `has_overflow = 1` and spill all entries to `TiledBgaColMap::overflow`.
#[derive(Clone, Copy, Default)]
pub(crate) struct BgaColCell {
    pub cost: i32,
    pub owner_net: i32,
    pub owner_net2: i32,
    pub pad_layer: u8,
    pub pad_layer2: u8,
    pub has_overflow: u8,
}

impl BgaColCell {
    /// Fast inline evaluation when `has_overflow == 0`.
    #[inline(always)]
    pub fn applies_inline(&self, exempt_net: i32, layer: usize) -> bool {
        if self.cost <= 0 {
            return false;
        }
        if self.owner_net != 0
            && self.owner_net != exempt_net
            && layer != (self.pad_layer as usize)
        {
            return true;
        }
        self.owner_net2 != 0
            && self.owner_net2 != exempt_net
            && layer != (self.pad_layer2 as usize)
    }
}

/// 16x16 tiled map matching `PROX_TILE_BITS`/`PROX_TILE_CELLS` so A* can hoist
/// a single tile slice per popped node with zero extra hash lookups per neighbor.
#[derive(Clone)]
pub(crate) struct TiledBgaColMap {
    dir: DenseTileDir,
    tiles: Vec<[BgaColCell; PROX_TILE_CELLS]>,
    overflow: FxHashMap<u64, Vec<(i32, u8, i32)>>,
    len: usize,
}

impl Default for TiledBgaColMap {
    fn default() -> Self {
        Self {
            dir: DenseTileDir::new(),
            tiles: Vec::new(),
            overflow: FxHashMap::default(),
            len: 0,
        }
    }
}

impl TiledBgaColMap {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn ensure_tile(&mut self, tx: i32, ty: i32) -> usize {
        if let Some(idx) = self.dir.get(tx, ty) {
            return idx as usize;
        }
        let idx = self.tiles.len() as u32;
        self.tiles.push([BgaColCell::default(); PROX_TILE_CELLS]);
        self.dir.insert(tx, ty, idx);
        idx as usize
    }

    #[inline]
    pub fn insert_ball(&mut self, gx: i32, gy: i32, cost: i32, owner_net: i32, pad_layer: u8) {
        if cost <= 0 || owner_net == 0 {
            return;
        }
        let t = self.ensure_tile(gx >> PROX_TILE_BITS, gy >> PROX_TILE_BITS);
        let slot = (((gy & PROX_TILE_MASK) << PROX_TILE_BITS) | (gx & PROX_TILE_MASK)) as usize;
        let cell = &mut self.tiles[t][slot];
        if cell.cost == 0 {
            *cell = BgaColCell {
                cost,
                owner_net,
                owner_net2: 0,
                pad_layer,
                pad_layer2: 0,
                has_overflow: 0,
            };
            self.len += 1;
            return;
        }
        if cell.has_overflow != 0 {
            let v = self.overflow.entry(pack_xy(gx, gy)).or_default();
            if let Some(e) = v.iter_mut().find(|e| e.0 == owner_net && e.1 == pad_layer) {
                if cost > e.2 {
                    e.2 = cost;
                }
            } else {
                v.push((owner_net, pad_layer, cost));
            }
            if cost > cell.cost {
                cell.cost = cost;
            }
            return;
        }
        if cell.owner_net == owner_net && cell.pad_layer == pad_layer {
            if cost > cell.cost {
                cell.cost = cost;
            }
            return;
        }
        if cell.owner_net2 == 0 {
            cell.owner_net2 = owner_net;
            cell.pad_layer2 = pad_layer;
            if cost > cell.cost {
                cell.cost = cost;
            }
            return;
        }
        if cell.owner_net2 == owner_net && cell.pad_layer2 == pad_layer {
            if cost > cell.cost {
                cell.cost = cost;
            }
            return;
        }
        // >= 3 distinct (owner_net, pad_layer) contributors: spill all to overflow
        let prev1 = (cell.owner_net, cell.pad_layer, cell.cost);
        let prev2 = (cell.owner_net2, cell.pad_layer2, cell.cost);
        cell.has_overflow = 1;
        if cost > cell.cost {
            cell.cost = cost;
        }
        let v = self.overflow.entry(pack_xy(gx, gy)).or_default();
        v.clear();
        v.push(prev1);
        v.push(prev2);
        v.push((owner_net, pad_layer, cost));
    }

    #[inline]
    pub fn get_cost(&self, gx: i32, gy: i32, exempt_net: i32, layer: usize) -> i32 {
        if self.len == 0 {
            return 0;
        }
        if let Some(idx) = self.dir.get(gx >> PROX_TILE_BITS, gy >> PROX_TILE_BITS) {
            let slot = (((gy & PROX_TILE_MASK) << PROX_TILE_BITS) | (gx & PROX_TILE_MASK)) as usize;
            let c = self.tiles[idx as usize][slot];
            if c.cost <= 0 {
                return 0;
            }
            if c.has_overflow == 0 {
                return if c.applies_inline(exempt_net, layer) { c.cost } else { 0 };
            }
            if let Some(entries) = self.overflow.get(&pack_xy(gx, gy)) {
                let mut best = 0i32;
                for &(owner, pl, cost) in entries {
                    if owner != 0 && owner != exempt_net && layer != (pl as usize) && cost > best {
                        best = cost;
                    }
                }
                return best;
            }
        }
        0
    }

    #[inline]
    pub fn tile_slice(&self, tx: i32, ty: i32) -> Option<&[BgaColCell; PROX_TILE_CELLS]> {
        if self.len == 0 {
            return None;
        }
        self.dir.get(tx, ty).map(|idx| &self.tiles[idx as usize])
    }

    /// Canonicalize per-cell contributors in sorted `(owner_net, pad_layer, cost)`
    /// order so digest is completely independent of ball insertion order.
    pub fn for_each_canonical_contributor<F: FnMut(i32, i32, usize, i32, u8, i32)>(&self, mut f: F) {
        if self.len == 0 {
            return;
        }
        let mut buf: Vec<(i32, u8, i32)> = Vec::with_capacity(4);
        self.dir.for_each(|tx, ty, idx| {
            let bx = tx << PROX_TILE_BITS;
            let by = ty << PROX_TILE_BITS;
            let tile = &self.tiles[idx as usize];
            for ly in 0..16i32 {
                let row = (ly << PROX_TILE_BITS) as usize;
                for lx in 0..16i32 {
                    let c = tile[row | (lx as usize)];
                    if c.cost <= 0 {
                        continue;
                    }
                    let gx = bx | lx;
                    let gy = by | ly;
                    buf.clear();
                    if c.has_overflow != 0 {
                        if let Some(entries) = self.overflow.get(&pack_xy(gx, gy)) {
                            buf.extend_from_slice(entries);
                        }
                    } else {
                        if c.owner_net != 0 {
                            buf.push((c.owner_net, c.pad_layer, c.cost));
                        }
                        if c.owner_net2 != 0 {
                            buf.push((c.owner_net2, c.pad_layer2, c.cost));
                        }
                    }
                    buf.sort_unstable();
                    for (rank, &(owner, pl, cost)) in buf.iter().enumerate() {
                        f(gx, gy, rank, owner, pl, cost);
                    }
                }
            }
        });
    }
}

/// Grid-based obstacle map with reference counting for incremental updates.
/// Reference counting allows cells blocked by multiple nets to be correctly
/// managed when nets are added/removed.
#[pyclass]
pub struct GridObstacleMap {
    /// Blocked cells per layer: 16x16 tiled refcounts (refcount > 0 => blocked)
    pub blocked_cells: Vec<TiledRefCount>,
    /// S2: per-layer bitmap CACHE of "blocked_cells refcount > 0". Written only
    /// at 0->1 / 1->0 transitions inside the refcount-mutating functions.
    blocked_bitmap: BlockedBitmap,
    /// #422: per-layer bitmap of PERMANENT keep-out cells (board-edge clearance,
    /// off-board / outside-outline area, board cutouts / switch holes).
    static_blocked_bitmap: Arc<BlockedBitmap>,
    /// #422: single-"layer" bitmap of PERMANENT via keep-out cells.
    static_via_bitmap: Arc<BlockedBitmap>,
    /// Blocked via positions: 16x16 tiled refcounts with inline occupancy bitmask
    /// (O(1) is_via_blocked without separate dynamic bitmap growth/sync overhead).
    pub blocked_vias: TiledRefCount,
    /// #568 / #530: via blocking at every OTHER via geometry a search may use,
    /// one refcounted tiled map per rung, rung r stored at index r-1 (rung 0 is
    /// `blocked_vias`).
    pub blocked_vias_rungs: Vec<TiledRefCount>,
    /// True for rung index `i` when a windowed clone dropped occupied cells outside
    /// its retained rectangle, preserving rung selection when local occupancy is 0.
    rung_has_outside: Vec<bool>,
    /// Stub proximity costs: (gx, gy) -> cost (16x16 tiled)
    pub stub_proximity: TiledI32Map,
    /// Layer-specific proximity costs (per-net overlay / delta, 16x16 tiled)
    pub layer_proximity_costs: Vec<TiledI32Map>,
    /// Persistent Arc-shared base layer proximity field (O(1) attach/clone; effective cost = max(base, overlay))
    pub base_layer_proximity: Option<Arc<Vec<TiledI32Map>>>,
    /// Wave 35A: Per-net zero-copy Arc-shared exempt proximity fields (cleared by clear_layer_proximity_overlay)
    pub(crate) exempt_proximity_entries: Vec<ExemptProximityEntry>,
    /// Optional Arc-shared BGA ball via-column soft penalty map (None on non-BGA boards = 0 overhead)
    pub(crate) bga_ball_columns: Option<Arc<TiledBgaColMap>>,
    /// Active net exempted from its own BGA ball column penalties (0 = none)
    pub(crate) bga_ball_exempt_net: i32,
    /// Number of layers
    #[pyo3(get)]
    pub num_layers: usize,
    /// BGA exclusion zones (min_gx, min_gy, max_gx, max_gy) - multiple zones supported
    pub bga_zones: Vec<(i32, i32, i32, i32)>,
    /// BGA proximity radius in grid units (for vertical attraction exclusion)
    pub bga_proximity_radius: i32,
    /// Allowed cells that override BGA zone blocking (for source/target points inside BGA)
    pub allowed_cells: FxHashSet<u64>,
    /// Source/target cells that can be routed to even if near obstacles
    /// These override regular blocking but NOT BGA zone blocking
    /// Stored per-layer: layer -> set of (gx, gy) packed as u64
    pub source_target_cells: Vec<FxHashSet<u64>>,
    /// Cross-layer track positions for vertical alignment attraction
    /// Key: packed (gx, gy), Value: bitmask of layers that have tracks here
    /// (B3, issue #386: u32 -- the old u8 wrapped/panicked on layers >= 8)
    pub cross_layer_tracks: FxHashMap<u64, u32>,
    /// P3 (#424 soft-knobs review): per-layer precomputed max attraction
    /// bonus, built once per net by build_attraction_field(); empty = the
    /// O(radius^2)-per-move scan fallback. attraction_field[L] answers
    /// "max falloff bonus at this cell from tracks on any layer != L".
    pub attraction_field: Vec<TiledI32Map>,
    /// Endpoint positions exempt from stub proximity costs (source and target)
    pub endpoint_exempt_positions: Vec<(i32, i32)>,
    /// Radius around endpoints to exempt from stub proximity costs
    pub endpoint_exempt_radius: i32,
    /// Free via positions: positions where layer changes have zero cost
    /// (e.g., through-hole pads on the same net - reuse existing holes instead of adding vias)
    pub free_via_positions: FxHashSet<u64>,
    /// Unique map instance ID & monotonic mutation counter (checked by
    /// `FrontierSearch::run` so resuming against a mutated or different map fails loudly).
    pub(crate) obs_id: u64,
    pub(crate) mutation_rev: u64,
}

#[pymethods]
impl GridObstacleMap {
    #[new]
    pub fn new(num_layers: usize) -> Self {
        Self {
            blocked_cells: (0..num_layers).map(|_| TiledRefCount::new()).collect(),
            blocked_bitmap: BlockedBitmap::new(num_layers),
            static_blocked_bitmap: Arc::new(BlockedBitmap::new(num_layers)),
            static_via_bitmap: Arc::new(BlockedBitmap::new(1)),
            blocked_vias: TiledRefCount::new(),
            blocked_vias_rungs: Vec::new(),
            rung_has_outside: Vec::new(),
            stub_proximity: TiledI32Map::new(),
            layer_proximity_costs: (0..num_layers).map(|_| TiledI32Map::new()).collect(),
            base_layer_proximity: None,
            exempt_proximity_entries: Vec::new(),
            bga_ball_columns: None,
            bga_ball_exempt_net: 0,
            num_layers,
            bga_zones: Vec::new(),
            bga_proximity_radius: 0,
            allowed_cells: FxHashSet::default(),
            source_target_cells: (0..num_layers).map(|_| FxHashSet::default()).collect(),
            cross_layer_tracks: FxHashMap::default(),
            attraction_field: Vec::new(),
            endpoint_exempt_positions: Vec::new(),
            endpoint_exempt_radius: 0,
            free_via_positions: FxHashSet::default(),
            obs_id: next_obs_id(),
            mutation_rev: 0,
        }
    }

    /// Set endpoint positions exempt from stub proximity costs
    /// Call this before routing each net with source and target positions
    pub fn set_endpoint_exempt(&mut self, positions: Vec<(i32, i32)>, radius: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.endpoint_exempt_positions = positions;
        self.endpoint_exempt_radius = radius;
    }

    /// Clear endpoint exemptions
    pub fn clear_endpoint_exempt(&mut self) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.endpoint_exempt_positions.clear();
        self.endpoint_exempt_radius = 0;
    }

    /// Set BGA proximity radius in grid units (for vertical attraction exclusion)
    pub fn set_bga_proximity_radius(&mut self, radius: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.bga_proximity_radius = radius;
    }

    /// Add a source/target cell that can be routed to even if near obstacles
    pub fn add_source_target_cell(&mut self, gx: i32, gy: i32, layer: usize) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if layer < self.num_layers {
            self.source_target_cells[layer].insert(pack_xy(gx, gy));
        }
    }

    /// Clear all source/target cells
    pub fn clear_source_target_cells(&mut self) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        for layer_set in &mut self.source_target_cells {
            layer_set.clear();
        }
    }

    /// Add multiple source/target cells in one batch FFI call (additive twin of add_source_target_cell).
    pub fn add_source_target_cells_batch(&mut self, cells: Vec<(i32, i32, usize)>) {
        if cells.is_empty() {
            return;
        }
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        for (gx, gy, layer) in cells {
            if layer < self.num_layers {
                self.source_target_cells[layer].insert(pack_xy(gx, gy));
            }
        }
    }

    /// Replace all source/target cells in one batch FFI call.
    pub fn set_source_target_cells_batch(&mut self, cells: Vec<(i32, i32, usize)>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        for layer_set in &mut self.source_target_cells {
            layer_set.clear();
        }
        for (gx, gy, layer) in cells {
            if layer < self.num_layers {
                self.source_target_cells[layer].insert(pack_xy(gx, gy));
            }
        }
    }

    /// Check in one batch FFI call whether any cell lies in stub proximity or BGA proximity.
    pub fn check_zones_batch(&self, cells: Vec<(i32, i32, usize)>) -> (bool, bool) {
        let mut in_stub = false;
        let mut in_bga = false;
        let check_stub = !self.stub_proximity.is_empty();
        let check_bga = self.bga_proximity_radius > 0 && !self.bga_zones.is_empty();
        if !check_stub && !check_bga {
            return (false, false);
        }
        for (gx, gy, _) in cells {
            if check_stub && !in_stub && self.get_stub_proximity_cost(gx, gy) > 0 {
                in_stub = true;
            }
            if check_bga && !in_bga && self.is_in_bga_proximity(gx, gy) {
                in_bga = true;
            }
            if (!check_stub || in_stub) && (!check_bga || in_bga) {
                break;
            }
        }
        (in_stub, in_bga)
    }

    /// Create a deep copy of this obstacle map
    #[pyo3(name = "clone")]
    pub fn py_clone(&self) -> Self {
        Self {
            blocked_cells: self.blocked_cells.clone(),
            blocked_bitmap: self.blocked_bitmap.clone(),
            static_blocked_bitmap: Arc::clone(&self.static_blocked_bitmap),
            static_via_bitmap: Arc::clone(&self.static_via_bitmap),
            blocked_vias: self.blocked_vias.clone(),
            blocked_vias_rungs: self.blocked_vias_rungs.clone(),
            rung_has_outside: self.rung_has_outside.clone(),
            stub_proximity: self.stub_proximity.clone(),
            layer_proximity_costs: self.layer_proximity_costs.clone(),
            base_layer_proximity: self.base_layer_proximity.as_ref().map(Arc::clone),
            exempt_proximity_entries: self.exempt_proximity_entries.clone(),
            bga_ball_columns: self.bga_ball_columns.as_ref().map(Arc::clone),
            bga_ball_exempt_net: self.bga_ball_exempt_net,
            num_layers: self.num_layers,
            bga_zones: self.bga_zones.clone(),
            bga_proximity_radius: self.bga_proximity_radius,
            allowed_cells: self.allowed_cells.clone(),
            source_target_cells: self.source_target_cells.clone(),
            cross_layer_tracks: self.cross_layer_tracks.clone(),
            attraction_field: self.attraction_field.clone(),
            endpoint_exempt_positions: self.endpoint_exempt_positions.clone(),
            endpoint_exempt_radius: self.endpoint_exempt_radius,
            free_via_positions: self.free_via_positions.clone(),
            obs_id: next_obs_id(),
            mutation_rev: 0,
        }
    }

    /// Create a deep copy for a fresh route (clears source_target_cells)
    ///
    /// Use this instead of clone() when starting a new route to avoid
    /// source/target cells from a previous route leaking into the new one.
    pub fn clone_fresh(&self) -> Self {
        Self {
            blocked_cells: self.blocked_cells.clone(),
            blocked_bitmap: self.blocked_bitmap.clone(),
            static_blocked_bitmap: Arc::clone(&self.static_blocked_bitmap),
            static_via_bitmap: Arc::clone(&self.static_via_bitmap),
            blocked_vias: self.blocked_vias.clone(),
            blocked_vias_rungs: self.blocked_vias_rungs.clone(),
            rung_has_outside: self.rung_has_outside.clone(),
            stub_proximity: self.stub_proximity.clone(),
            layer_proximity_costs: self.layer_proximity_costs.clone(),
            base_layer_proximity: self.base_layer_proximity.as_ref().map(Arc::clone),
            exempt_proximity_entries: self.exempt_proximity_entries.clone(),
            bga_ball_columns: self.bga_ball_columns.as_ref().map(Arc::clone),
            bga_ball_exempt_net: 0,
            num_layers: self.num_layers,
            bga_zones: self.bga_zones.clone(),
            bga_proximity_radius: self.bga_proximity_radius,
            allowed_cells: self.allowed_cells.clone(),
            source_target_cells: (0..self.num_layers).map(|_| FxHashSet::default()).collect(),
            cross_layer_tracks: self.cross_layer_tracks.clone(),
            attraction_field: self.attraction_field.clone(),
            endpoint_exempt_positions: self.endpoint_exempt_positions.clone(),
            endpoint_exempt_radius: self.endpoint_exempt_radius,
            free_via_positions: self.free_via_positions.clone(),
            obs_id: next_obs_id(),
            mutation_rev: 0,
        }
    }

    /// Fast tile-cropped clone covering `[min_gx..=max_gx] x [min_gy..=max_gy]`
    /// (rounded outward to 16x16 tile boundaries). Copies only overlapping tiles
    /// of dynamic maps and masks `blocked_bitmap` to the exact same retained box.
    pub fn clone_window(&self, min_gx: i32, min_gy: i32, max_gx: i32, max_gy: i32) -> Self {
        if min_gx > max_gx || min_gy > max_gy {
            return Self::new(self.num_layers);
        }
        let w = Window16 {
            tx0: min_gx >> 4,
            ty0: min_gy >> 4,
            tx1: max_gx >> 4,
            ty1: max_gy >> 4,
        };
        let blocked_vias_rungs: Vec<TiledRefCount> = self
            .blocked_vias_rungs
            .iter()
            .map(|m| m.clone_window(w))
            .collect();
        let rung_has_outside: Vec<bool> = self
            .blocked_vias_rungs
            .iter()
            .zip(&blocked_vias_rungs)
            .enumerate()
            .map(|(i, (src, dst))| {
                self.rung_has_outside.get(i).copied().unwrap_or(false) || src.len() > dst.len()
            })
            .collect();
        Self {
            blocked_cells: self.blocked_cells.iter().map(|m| m.clone_window(w)).collect(),
            blocked_bitmap: self.blocked_bitmap.clone_window(w),
            static_blocked_bitmap: Arc::clone(&self.static_blocked_bitmap),
            static_via_bitmap: Arc::clone(&self.static_via_bitmap),
            blocked_vias: self.blocked_vias.clone_window(w),
            blocked_vias_rungs,
            rung_has_outside,
            stub_proximity: self.stub_proximity.clone_window(w),
            layer_proximity_costs: self
                .layer_proximity_costs
                .iter()
                .map(|m| m.clone_window(w))
                .collect(),
            base_layer_proximity: self.base_layer_proximity.as_ref().map(Arc::clone),
            exempt_proximity_entries: self
                .exempt_proximity_entries
                .iter()
                .filter_map(|e| e.clone_window(w))
                .collect(),
            bga_ball_columns: self.bga_ball_columns.as_ref().map(Arc::clone),
            bga_ball_exempt_net: 0,
            num_layers: self.num_layers,
            bga_zones: self.bga_zones.clone(),
            bga_proximity_radius: self.bga_proximity_radius,
            allowed_cells: self.allowed_cells.clone(),
            source_target_cells: (0..self.num_layers).map(|_| FxHashSet::default()).collect(),
            cross_layer_tracks: self.cross_layer_tracks.clone(),
            attraction_field: self.attraction_field.iter().map(|m| m.clone_window(w)).collect(),
            endpoint_exempt_positions: self.endpoint_exempt_positions.clone(),
            endpoint_exempt_radius: self.endpoint_exempt_radius,
            free_via_positions: self.free_via_positions.clone(),
            obs_id: next_obs_id(),
            mutation_rev: 0,
        }
    }

    /// Get memory statistics for this obstacle map
    /// Returns (blocked_cells_count, blocked_vias_count, stub_proximity_count,
    ///          layer_proximity_count, cross_layer_count, source_target_count, free_vias_count)
    pub fn get_stats(&self) -> (usize, usize, usize, usize, usize, usize, usize, usize) {
        let blocked_cells_count: usize = self.blocked_cells.iter().map(|m| m.len()).sum();
        let blocked_vias_count = self.blocked_vias.len();
        // #568: small-rung via map appended LAST so positional consumers of the
        // legacy 7-tuple (audit labels, dump harnesses) stay index-compatible.
        // #530: with several rungs this is the SUM over all of them.
        let blocked_vias_small_count: usize =
            self.blocked_vias_rungs.iter().map(|m| m.len()).sum();
        let stub_proximity_count = self.stub_proximity.len();
        let layer_proximity_count: usize = if !self.exempt_proximity_entries.is_empty() {
            let mut total = 0usize;
            for l in 0..self.num_layers {
                let mut merged = self.layer_proximity_costs[l].clone();
                if let Some(bm) = self.base_layer_proximity.as_ref().and_then(|b| b.get(l)) {
                    merged.merge_max_from(bm);
                }
                for entry in &self.exempt_proximity_entries {
                    if entry.skips_layer(l) {
                        continue;
                    }
                    if let Some(lm) = entry.layers.get(l) {
                        lm.for_each_nonzero(|gx, gy, v| {
                            if !entry.is_exempt(gx, gy, l) {
                                merged.set_max(gx, gy, v);
                            }
                        });
                    }
                }
                total += merged.len();
            }
            total
        } else if let Some(ref base) = self.base_layer_proximity {
            let mut total = 0usize;
            for l in 0..self.num_layers {
                let ov = &self.layer_proximity_costs[l];
                if let Some(bm) = base.get(l) {
                    total += bm.len();
                    if !ov.is_empty() {
                        total += ov.count_nonzero_not_in(bm);
                    }
                } else {
                    total += ov.len();
                }
            }
            total
        } else {
            self.layer_proximity_costs.iter().map(|m| m.len()).sum()
        };
        let cross_layer_count = self.cross_layer_tracks.len();
        let source_target_count: usize = self.source_target_cells.iter().map(|s| s.len()).sum();
        let free_vias_count = self.free_via_positions.len();

        (blocked_cells_count, blocked_vias_count, stub_proximity_count,
         layer_proximity_count, cross_layer_count, source_target_count, free_vias_count,
         blocked_vias_small_count)
    }

    /// Wave 31B: O(1) getter for `free_via_positions.len()` without scanning proximity maps.
    #[inline]
    pub fn free_via_count(&self) -> usize {
        self.free_via_positions.len()
    }

    /// #422: Promote ALL current dynamic blocked cells/vias into the permanent
    /// static bitmaps, then empty the dynamic refcount maps. Valid ONLY on a map
    /// that will never have any of these cells individually removed again -- i.e.
    /// the BASE obstacle map, which holds non-target, non-rippable copper + board
    /// geometry and is never mutated after construction (target nets and rippable
    /// pre-existing nets live in the per-net caches added on top of a CLONE, not
    /// in base). After freezing, is_blocked/is_via_blocked read these cells from
    /// the static bitmap (identical result); the working clone then carries the
    /// frozen base as cheap bits and only the mutable per-net caches as refcount
    /// entries. Cuts the working map's hashmap to just the cache cells.
    pub fn freeze_dynamic_to_static(&mut self) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let static_blocked = Arc::make_mut(&mut self.static_blocked_bitmap);
        for layer in 0..self.num_layers {
            let m = std::mem::take(&mut self.blocked_cells[layer]);
            if let Some((min_x, min_y, max_x, max_y)) = m.tile_bounds() {
                static_blocked.ensure_bounds(min_x, min_y, max_x, max_y);
            }
            m.for_each_set(|gx, gy, _| {
                static_blocked.set_fast(gx, gy, layer);
            });
        }
        // The dynamic bitmap cached exactly these (now-frozen) cells; reset it.
        self.blocked_bitmap = BlockedBitmap::new(self.num_layers);
        let mv = std::mem::take(&mut self.blocked_vias);
        let static_via = Arc::make_mut(&mut self.static_via_bitmap);
        if let Some((min_x, min_y, max_x, max_y)) = mv.tile_bounds() {
            static_via.ensure_bounds(min_x, min_y, max_x, max_y);
        }
        mv.for_each_set(|gx, gy, _| {
            static_via.set_fast(gx, gy, 0);
        });
        // #568 / #530: keep any rung cells beyond the frozen full-size via set.
        for m in self.blocked_vias_rungs.iter_mut() {
            let mut keep = TiledRefCount::new();
            m.for_each_set(|gx, gy, c| {
                if !static_via.test(gx, gy, 0) {
                    keep.add_count(gx, gy, c);
                }
            });
            *m = keep;
        }
    }

    /// #422 diagnostic: (distinct_cells, cells_with_refcount>=2, max_refcount,
    /// distinct_vias, vias_refcount>=2) across the DYNAMIC refcount maps.
    pub fn dynamic_refcount_stats(&self) -> (usize, usize, usize, usize, usize) {
        let mut distinct = 0usize;
        let mut ge2 = 0usize;
        let mut maxc = 0usize;
        for layer in &self.blocked_cells {
            layer.for_each_set(|_, _, c| {
                distinct += 1;
                if c >= 2 { ge2 += 1; }
                if c as usize > maxc { maxc = c as usize; }
            });
        }
        let vd = self.blocked_vias.len();
        let mut vge2 = 0usize;
        self.blocked_vias.for_each_set(|_, _, c| {
            if c >= 2 { vge2 += 1; }
        });
        (distinct, ge2, maxc, vd, vge2)
    }

    /// Clear stub proximity costs and zone centers (for reuse with different stubs).
    pub fn clear_stub_proximity(&mut self) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.stub_proximity.clear();
    }

    /// Shrink all internal collections to fit their contents.
    /// Call this after bulk operations to release excess memory.
    pub fn shrink_to_fit(&mut self) {
        for layer_map in &mut self.blocked_cells {
            layer_map.shrink_to_fit();
        }
        self.blocked_vias.shrink_to_fit();
        for rung_map in &mut self.blocked_vias_rungs {
            rung_map.shrink_to_fit();
        }
        self.stub_proximity.shrink_to_fit();
        for layer_map in &mut self.layer_proximity_costs {
            layer_map.shrink_to_fit();
        }
        self.exempt_proximity_entries.shrink_to_fit();
        self.allowed_cells.shrink_to_fit();
        for layer_set in &mut self.source_target_cells {
            layer_set.shrink_to_fit();
        }
        self.cross_layer_tracks.shrink_to_fit();
        self.free_via_positions.shrink_to_fit();
        if let Some(sb) = Arc::get_mut(&mut self.static_blocked_bitmap) {
            sb.bits.shrink_to_fit();
        }
        if let Some(sv) = Arc::get_mut(&mut self.static_via_bitmap) {
            sv.bits.shrink_to_fit();
        }
    }

    /// Clear allowed cells (for reuse with different source/target)
    pub fn clear_allowed_cells(&mut self) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.allowed_cells.clear();
    }

    /// Add an allowed cell that overrides BGA zone blocking
    pub fn add_allowed_cell(&mut self, gx: i32, gy: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.allowed_cells.insert(pack_xy(gx, gy));
    }

    /// #800: add a RECTANGLE of allowed cells in one crossing, inclusive of
    /// both bounds. Exactly `add_allowed_cell` over the same cells -- same set,
    /// same idempotence -- with the loop moved across the boundary.
    ///
    /// A rect rather than the `N x 3` cell batch the issue sketched, for two
    /// reasons found in the code. First, `allowed_cells` is ONE set keyed by
    /// `pack_xy` with no layer dimension at all, so an `N x 3` array would
    /// carry a column this map cannot store. Second, every caller is already a
    /// rectangle around a terminal (5 sites: the 21x21 exemption block in
    /// `route_net_with_obstacles`, the via-unblock 11x11, the target 11x11, and
    /// two diff-pair blocks), so a rect costs 4 ints per terminal where a cell
    /// batch would have Python build a 441-row array first -- paying much of
    /// the per-cell cost the batch exists to remove.
    ///
    /// Cost, per cell, which is the part that reproduces: ~50 ns -> ~3 ns, a
    /// 15-17x reduction, against the ~2.5x an `N x 3` cell batch would have
    /// given (93 -> 37 ns/cell in the issue's own microbenchmark). One rp2350
    /// route emits 655,531,651 exemption cells in 1,487,872 blocks (441 cells
    /// each), counted directly.
    ///
    /// Deliberately no whole-route percentage: it divides by a route time that
    /// swings with board, machine and run, and a single A/B pair cannot resolve
    /// a low-single-digit effect from noise.
    ///
    /// An inverted range (min > max) inserts nothing, which is what makes the
    /// callers' bounds clipping safe to hand over verbatim: a terminal whose
    /// block lies wholly outside `bounds` clips to an empty range and must add
    /// no cells, exactly as the Python `range()` did.
    pub fn add_allowed_rect(&mut self, min_gx: i32, min_gy: i32, max_gx: i32, max_gy: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if min_gx > max_gx || min_gy > max_gy {
            return;
        }
        let w = (max_gx - min_gx + 1) as usize;
        let h = (max_gy - min_gy + 1) as usize;
        self.allowed_cells.reserve(w.saturating_mul(h));
        for gx in min_gx..=max_gx {
            for gy in min_gy..=max_gy {
                self.allowed_cells.insert(pack_xy(gx, gy));
            }
        }
    }

    /// Add a BGA exclusion zone (multiple zones supported)
    pub fn set_bga_zone(&mut self, min_gx: i32, min_gy: i32, max_gx: i32, max_gy: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.bga_zones.push((min_gx, min_gy, max_gx, max_gy));
    }

    /// Add a blocked cell (increments reference count)
    pub fn add_blocked_cell(&mut self, gx: i32, gy: i32, layer: usize) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if layer < self.num_layers {
            if self.blocked_cells[layer].inc(gx, gy) {
                self.blocked_bitmap.set(gx, gy, layer); // S2: 0->1 transition
            }
        }
    }

    /// Add a blocked via position (increments reference count)
    pub fn add_blocked_via(&mut self, gx: i32, gy: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.blocked_vias.inc(gx, gy);
    }

    /// #568: add/remove a SMALL-rung (rung 1) blocked via (refcounted, mirrors
    /// blocked_vias). Callers stamping a net's via blocking at both rungs
    /// use the same cell-set discipline as the full-size map so the
    /// obstacle audit's working==base+caches invariant holds per rung.
    pub fn add_blocked_via_small(&mut self, gx: i32, gy: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.add_blocked_via_rung(1, gx, gy);
    }

    pub fn remove_blocked_via_small(&mut self, gx: i32, gy: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.remove_blocked_via_rung(1, gx, gy);
    }

    /// Batch forms (shape: N x 2, columns gx, gy).
    pub fn add_blocked_vias_small_batch(&mut self, vias: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.add_blocked_vias_rung_batch(1, vias);
    }

    pub fn remove_blocked_vias_small_batch(&mut self, vias: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.remove_blocked_vias_rung_batch(1, vias);
    }

    /// #530: the general rung API. Rung 0 is `blocked_vias` (the configured
    /// via); rung r >= 1 is its own refcounted map, created on first use.
    pub fn rung_count(&self) -> usize {
        self.blocked_vias_rungs.len() + 1
    }

    /// Number of blocked cells at `rung` (0 when the rung is unpopulated).
    pub fn rung_len(&self, rung: usize) -> usize {
        if rung == 0 { return self.blocked_vias.len(); }
        self.blocked_vias_rungs.get(rung - 1).map(|m| m.len()).unwrap_or(0)
    }

    /// True if `rung` is logically active (either has local blocked cells or
    /// carried outside occupancy before `clone_window`). Matches `active_via_mask`.
    pub fn rung_is_active(&self, rung: usize) -> bool {
        if rung == 0 {
            return !self.blocked_vias.is_empty();
        }
        let idx = rung - 1;
        let has_local = self.blocked_vias_rungs.get(idx).map(|m| !m.is_empty()).unwrap_or(false);
        has_local || self.rung_has_outside.get(idx).copied().unwrap_or(false)
    }

    pub fn add_blocked_via_rung(&mut self, rung: usize, gx: i32, gy: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if rung == 0 {
            self.blocked_vias.inc(gx, gy);
            return;
        }
        self.rung_map_mut(rung).inc(gx, gy);
    }

    pub fn remove_blocked_via_rung(&mut self, rung: usize, gx: i32, gy: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if rung == 0 {
            self.blocked_vias.dec(gx, gy);
            return;
        }
        self.rung_map_mut(rung).dec(gx, gy);
    }

    pub fn add_blocked_vias_rung_batch(&mut self, rung: usize, vias: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if rung == 0 {
            self.add_blocked_vias_batch(vias);
            return;
        }
        let arr = vias.as_array();
        if arr.nrows() == 0 {
            return;
        }
        let m = self.rung_map_mut(rung);
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 2 {
                m.add_pairs_slice(sl);
                return;
            }
        }
        for row in arr.rows() {
            m.inc(row[0], row[1]);
        }
    }

    pub fn remove_blocked_vias_rung_batch(&mut self, rung: usize, vias: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if rung == 0 {
            self.remove_blocked_vias_batch(vias);
            return;
        }
        let arr = vias.as_array();
        if arr.nrows() == 0 {
            return;
        }
        let m = self.rung_map_mut(rung);
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 2 {
                for chunk in sl.chunks_exact(2) {
                    m.dec(chunk[0], chunk[1]);
                }
                return;
            }
        }
        for row in arr.rows() {
            m.dec(row[0], row[1]);
        }
    }

    /// Copy every unique dynamically blocked via cell from `src` at `src_rung`
    /// into `self` at `dst_rung` directly inside Rust (zero Python/NumPy copies).
    pub fn copy_via_rung_from(&mut self, dst_rung: usize, src: &GridObstacleMap, src_rung: usize) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let src_map: Option<&TiledRefCount> = if src_rung == 0 {
            Some(&src.blocked_vias)
        } else {
            src.blocked_vias_rungs.get(src_rung - 1)
        };
        if let Some(sm) = src_map {
            if sm.is_empty() {
                return;
            }
            let dst_map = if dst_rung == 0 {
                &mut self.blocked_vias
            } else {
                self.rung_map_mut(dst_rung)
            };
            dst_map.merge_set_cells_from(sm);
        }
    }

    /// Normalize every occupied cell in `rung` to refcount 1.
    pub fn normalize_via_rung_counts(&mut self, rung: usize) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if rung == 0 {
            self.blocked_vias.normalize_counts_to_one();
        } else if let Some(m) = self.blocked_vias_rungs.get_mut(rung - 1) {
            m.normalize_counts_to_one();
        }
    }

    /// SPAN form of add_blocked_vias_rung_batch (shape: N x 3: gx, y_lo, y_hi).
    pub fn add_blocked_via_spans_rung_batch(
        &mut self,
        py: Python<'_>,
        rung: usize,
        spans: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let Some(ro) = as_aligned_c_i32_2d(py, spans, "add_blocked_via_spans_rung_batch", 3)? else {
            return Ok(());
        };
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let sl = ro.as_slice().map_err(|_| {
            PyValueError::new_err("add_blocked_via_spans_rung_batch: expected contiguous int32 spans")
        })?;
        let m = if rung == 0 {
            &mut self.blocked_vias
        } else {
            self.rung_map_mut(rung)
        };
        m.add_spans_slice(sl);
        Ok(())
    }

    /// SPAN form of remove_blocked_vias_rung_batch (shape: N x 3: gx, y_lo, y_hi).
    pub fn remove_blocked_via_spans_rung_batch(
        &mut self,
        py: Python<'_>,
        rung: usize,
        spans: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let Some(ro) = as_aligned_c_i32_2d(py, spans, "remove_blocked_via_spans_rung_batch", 3)? else {
            return Ok(());
        };
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let sl = ro.as_slice().map_err(|_| {
            PyValueError::new_err("remove_blocked_via_spans_rung_batch: expected contiguous int32 spans")
        })?;
        let m = if rung == 0 {
            &mut self.blocked_vias
        } else {
            if rung > self.blocked_vias_rungs.len() {
                return Ok(());
            }
            &mut self.blocked_vias_rungs[rung - 1]
        };
        m.remove_spans_slice(sl);
        Ok(())
    }

    /// Every dynamically blocked via cell at `rung` as a list of (gx, gy) --
    /// sorted, so two maps stamped identically export identically.
    pub fn blocked_via_cells_at_rung(&self, rung: usize) -> Vec<(i32, i32)> {
        let src: Option<&TiledRefCount> = if rung == 0 {
            Some(&self.blocked_vias)
        } else {
            self.blocked_vias_rungs.get(rung - 1)
        };
        let mut rows: Vec<(i32, i32)> = Vec::new();
        if let Some(m) = src {
            rows.reserve(m.len());
            m.for_each_set(|gx, gy, _| rows.push((gx, gy)));
        }
        rows.sort_unstable();
        rows
    }

    /// #568 / #530: rung-aware via legality.
    #[inline]
    pub fn is_via_blocked_rung(&self, gx: i32, gy: i32, rung: usize) -> bool {
        if self.active_via_mask(rung).is_set(gx, gy) || self.static_via_bitmap.test(gx, gy, 0) {
            return true;
        }
        if !self.bga_zones.is_empty() {
            let key = pack_xy(gx, gy);
            for (min_gx, min_gy, max_gx, max_gy) in &self.bga_zones {
                if gx >= *min_gx && gx <= *max_gx && gy >= *min_gy && gy <= *max_gy {
                    return !self.allowed_cells.contains(&key);
                }
            }
        }
        false
    }

    /// Batch add blocked cells from numpy array (shape: N x 3, columns: gx, gy, layer)
    pub fn add_blocked_cells_batch(&mut self, cells: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = cells.as_array();
        if arr.nrows() == 0 {
            return;
        }
        let num_layers = self.num_layers;
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 3 {
                // Single-pass fast path with register-hoisted tile cache per layer:
                // stamp directly while inside current bitmap window; only if a newly-set
                // cell lands outside the window do we scan the remaining tail ONCE to
                // grow `blocked_bitmap` in bulk.
                let mut bounds_grown = false;
                let mut i = 0usize;
                let n = sl.len() / 3;
                let mut cur_layer = usize::MAX;
                let mut cur_tx = i32::MIN;
                let mut cur_ty = i32::MIN;
                let mut cur_tidx = u32::MAX;
                while i < n {
                    let off = i * 3;
                    let gx = sl[off];
                    let gy = sl[off + 1];
                    let layer = sl[off + 2] as usize;
                    if layer < num_layers {
                        let tx = gx >> REF_TILE_BITS;
                        let ty = gy >> REF_TILE_BITS;
                        let rc = &mut self.blocked_cells[layer];
                        let t = if layer == cur_layer && tx == cur_tx && ty == cur_ty && cur_tidx != u32::MAX {
                            cur_tidx as usize
                        } else {
                            let ti = rc.ensure_tile_raw(tx, ty);
                            cur_layer = layer;
                            cur_tx = tx;
                            cur_ty = ty;
                            cur_tidx = ti as u32;
                            ti
                        };
                        let (lx, ly, slot) = TiledRefCount::slot_of(gx, gy);
                        let tile = &mut rc.tiles[t];
                        tile.max_est = tile.max_est.saturating_add(1);
                        let old = tile.counts[slot];
                        let newly_blocked = if old == 0 {
                            tile.counts[slot] = 1;
                            tile.col_mask[lx] |= 1u16 << ly;
                            rc.count += 1;
                            true
                        } else if old < u16::MAX {
                            tile.counts[slot] = old + 1;
                            false
                        } else {
                            rc.inc_overflow(gx, gy);
                            false
                        };
                        if newly_blocked {
                            if let Some((w_off, bit)) = self.blocked_bitmap.word_and_bit(gx, gy) {
                                let idx = layer * self.blocked_bitmap.words_per_layer + w_off;
                                self.blocked_bitmap.bits[idx] |= 1u64 << bit;
                            } else {
                                if !bounds_grown {
                                    let mut min_x = gx;
                                    let mut max_x = gx;
                                    let mut min_y = gy;
                                    let mut max_y = gy;
                                    for c in sl[(i + 1) * 3..].chunks_exact(3) {
                                        if (c[2] as usize) < num_layers {
                                            if c[0] < min_x { min_x = c[0]; }
                                            if c[0] > max_x { max_x = c[0]; }
                                            if c[1] < min_y { min_y = c[1]; }
                                            if c[1] > max_y { max_y = c[1]; }
                                        }
                                    }
                                    self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
                                    bounds_grown = true;
                                }
                                self.blocked_bitmap.set_fast(gx, gy, layer);
                            }
                        }
                    }
                    i += 1;
                }
                return;
            }
        }
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for row in arr.rows() {
            if (row[2] as usize) < num_layers {
                let gx = row[0];
                let gy = row[1];
                if gx < min_x { min_x = gx; }
                if gy < min_y { min_y = gy; }
                if gx > max_x { max_x = gx; }
                if gy > max_y { max_y = gy; }
            }
        }
        if min_x <= max_x {
            self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
            for row in arr.rows() {
                let layer = row[2] as usize;
                if layer < num_layers {
                    let gx = row[0];
                    let gy = row[1];
                    if self.blocked_cells[layer].inc(gx, gy) {
                        self.blocked_bitmap.set_fast(gx, gy, layer);
                    }
                }
            }
        }
    }

    /// Single-layer `(N, 2)` form of `add_blocked_cells_batch` — avoids allocating
    /// and copying an `(N, 3)` array with a constant layer column in Python.
    pub fn add_blocked_cells_layer_batch(&mut self, cells_xy: PyReadonlyArray2<i32>, layer: usize) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if layer >= self.num_layers {
            return;
        }
        let arr = cells_xy.as_array();
        if arr.nrows() == 0 || arr.ncols() != 2 {
            return;
        }
        if let Some(sl) = arr.as_slice() {
            let mut min_x = i32::MAX;
            let mut min_y = i32::MAX;
            let mut max_x = i32::MIN;
            let mut max_y = i32::MIN;
            for c in sl.chunks_exact(2) {
                let gx = c[0];
                let gy = c[1];
                if gx < min_x { min_x = gx; }
                if gx > max_x { max_x = gx; }
                if gy < min_y { min_y = gy; }
                if gy > max_y { max_y = gy; }
            }
            if min_x <= max_x {
                self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
                let bm = &mut self.blocked_bitmap;
                let in_window = bm.covers_bounds(min_x, min_y, max_x, max_y);
                let rc = &mut self.blocked_cells[layer];
                let mut last_tx = i32::MIN;
                let mut last_ty = i32::MIN;
                let mut last_t = 0usize;
                if in_window {
                    let bm_min_x = bm.min_x;
                    let bm_min_y = bm.min_y;
                    let bm_rw = bm.row_words;
                    let layer_base = layer * bm.words_per_layer;
                    let bm_bits = &mut bm.bits;
                    for c in sl.chunks_exact(2) {
                        let gx = c[0];
                        let gy = c[1];
                        let tx = gx >> REF_TILE_BITS;
                        let ty = gy >> REF_TILE_BITS;
                        let t = if tx == last_tx && ty == last_ty {
                            last_t
                        } else {
                            let ti = rc.ensure_tile(tx, ty);
                            last_tx = tx;
                            last_ty = ty;
                            last_t = ti;
                            ti
                        };
                        let (lx, ly, slot) = TiledRefCount::slot_of(gx, gy);
                        let tile = &mut rc.tiles[t];
                        tile.max_est = tile.max_est.saturating_add(1);
                        let old = tile.counts[slot];
                        let newly_blocked = if old == 0 {
                            tile.counts[slot] = 1;
                            tile.col_mask[lx] |= 1u16 << ly;
                            rc.count += 1;
                            true
                        } else if old < u16::MAX {
                            tile.counts[slot] = old + 1;
                            false
                        } else {
                            rc.inc_overflow(gx, gy);
                            false
                        };
                        if newly_blocked {
                            let dx = (gx - bm_min_x) as usize;
                            let dy = (gy - bm_min_y) as usize;
                            let w_idx = layer_base + dy * bm_rw + (dx >> 6);
                            bm_bits[w_idx] |= 1u64 << (dx & 63);
                        }
                    }
                } else {
                    for c in sl.chunks_exact(2) {
                        let gx = c[0];
                        let gy = c[1];
                        if rc.inc(gx, gy) {
                            bm.set_fast(gx, gy, layer);
                        }
                    }
                }
            }
            return;
        }
        for row in arr.rows() {
            let gx = row[0];
            let gy = row[1];
            if self.blocked_cells[layer].inc(gx, gy) {
                self.blocked_bitmap.set(gx, gy, layer);
            }
        }
    }

    /// Stamp `centers[i] + offsets[j]` directly onto `layer` without allocating an
    /// intermediate `(N*K, 3)` NumPy broadcast array (`plane_obstacle_builder._batch_block_circles_cell`).
    pub fn add_blocked_circles_offsets_batch(
        &mut self,
        centers: Vec<(i32, i32)>,
        offsets: PyReadonlyArray2<i32>,
        layer: usize,
    ) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if layer >= self.num_layers || centers.is_empty() {
            return;
        }
        let off_arr = offsets.as_array();
        if off_arr.nrows() == 0 || off_arr.ncols() != 2 {
            return;
        }
        let mut offs: Vec<(i32, i32)> = Vec::with_capacity(off_arr.nrows());
        let mut min_ox = i32::MAX;
        let mut max_ox = i32::MIN;
        let mut min_oy = i32::MAX;
        let mut max_oy = i32::MIN;
        for row in off_arr.rows() {
            let ox = row[0];
            let oy = row[1];
            if ox < min_ox { min_ox = ox; }
            if ox > max_ox { max_ox = ox; }
            if oy < min_oy { min_oy = oy; }
            if oy > max_oy { max_oy = oy; }
            offs.push((ox, oy));
        }
        let mut min_cx = i32::MAX;
        let mut max_cx = i32::MIN;
        let mut min_cy = i32::MAX;
        let mut max_cy = i32::MIN;
        for &(cx, cy) in &centers {
            if cx < min_cx { min_cx = cx; }
            if cx > max_cx { max_cx = cx; }
            if cy < min_cy { min_cy = cy; }
            if cy > max_cy { max_cy = cy; }
        }
        let (min_x, max_x, min_y, max_y) = if let Some((((x0, x1), y0), y1)) = min_cx
            .checked_add(min_ox)
            .zip(max_cx.checked_add(max_ox))
            .zip(min_cy.checked_add(min_oy))
            .zip(max_cy.checked_add(max_oy))
        {
            (x0, x1, y0, y1)
        } else {
            // Exact wrapped bounds matching NumPy int32 broadcast + add_blocked_cells_batch (M2)
            let mut wx0 = i32::MAX;
            let mut wx1 = i32::MIN;
            let mut wy0 = i32::MAX;
            let mut wy1 = i32::MIN;
            for &(cx, cy) in &centers {
                for &(ox, oy) in &offs {
                    let gx = cx.wrapping_add(ox);
                    let gy = cy.wrapping_add(oy);
                    if gx < wx0 { wx0 = gx; }
                    if gx > wx1 { wx1 = gx; }
                    if gy < wy0 { wy0 = gy; }
                    if gy > wy1 { wy1 = gy; }
                }
            }
            (wx0, wx1, wy0, wy1)
        };
        let in_window = if min_x <= max_x && min_y <= max_y {
            self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
            self.blocked_bitmap.covers_bounds(min_x, min_y, max_x, max_y)
        } else {
            false
        };
        let bm = &mut self.blocked_bitmap;
        let rc = &mut self.blocked_cells[layer];
        let mut last_tx = i32::MIN;
        let mut last_ty = i32::MIN;
        let mut last_t = 0usize;
        if in_window {
            let bm_min_x = bm.min_x;
            let bm_min_y = bm.min_y;
            let bm_rw = bm.row_words;
            let layer_base = layer * bm.words_per_layer;
            let bm_bits = &mut bm.bits;
            for &(cx, cy) in &centers {
                for &(ox, oy) in &offs {
                    let gx = cx.wrapping_add(ox);
                    let gy = cy.wrapping_add(oy);
                    let tx = gx >> REF_TILE_BITS;
                    let ty = gy >> REF_TILE_BITS;
                    let t = if tx == last_tx && ty == last_ty {
                        last_t
                    } else {
                        let ti = rc.ensure_tile(tx, ty);
                        last_tx = tx;
                        last_ty = ty;
                        last_t = ti;
                        ti
                    };
                    let (lx, ly, slot) = TiledRefCount::slot_of(gx, gy);
                    let tile = &mut rc.tiles[t];
                    tile.max_est = tile.max_est.saturating_add(1);
                    let old = tile.counts[slot];
                    let newly_blocked = if old == 0 {
                        tile.counts[slot] = 1;
                        tile.col_mask[lx] |= 1u16 << ly;
                        rc.count += 1;
                        true
                    } else if old < u16::MAX {
                        tile.counts[slot] = old + 1;
                        false
                    } else {
                        rc.inc_overflow(gx, gy);
                        false
                    };
                    if newly_blocked {
                        let dx = (gx - bm_min_x) as usize;
                        let dy = (gy - bm_min_y) as usize;
                        let w_idx = layer_base + dy * bm_rw + (dx >> 6);
                        bm_bits[w_idx] |= 1u64 << (dx & 63);
                    }
                }
            }
        } else {
            for &(cx, cy) in &centers {
                for &(ox, oy) in &offs {
                    let gx = cx.wrapping_add(ox);
                    let gy = cy.wrapping_add(oy);
                    if rc.inc(gx, gy) {
                        bm.set_fast(gx, gy, layer);
                    }
                }
            }
        }
    }

    /// Stamp `centers[i] + offsets[j]` directly into `blocked_vias` without allocating an
    /// intermediate `(N*K, 2)` NumPy broadcast array (`plane_obstacle_builder._batch_block_circles_via`).
    pub fn add_blocked_vias_offsets_batch(
        &mut self,
        centers: Vec<(i32, i32)>,
        offsets: PyReadonlyArray2<i32>,
    ) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if centers.is_empty() {
            return;
        }
        let off_arr = offsets.as_array();
        if off_arr.nrows() == 0 || off_arr.ncols() != 2 {
            return;
        }
        let mut offs: Vec<(i32, i32)> = Vec::with_capacity(off_arr.nrows());
        for row in off_arr.rows() {
            offs.push((row[0], row[1]));
        }
        let bv = &mut self.blocked_vias;
        for &(cx, cy) in &centers {
            for &(ox, oy) in &offs {
                bv.inc(cx.wrapping_add(ox), cy.wrapping_add(oy));
            }
        }
    }

    /// Single-layer `(N, 2)` form of `add_static_blocked_cells_batch`.
    pub fn add_static_blocked_cells_layer_batch(&mut self, cells_xy: PyReadonlyArray2<i32>, layer: usize) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if layer >= self.num_layers {
            return;
        }
        let arr = cells_xy.as_array();
        if arr.nrows() == 0 || arr.ncols() != 2 {
            return;
        }
        let sb = Arc::make_mut(&mut self.static_blocked_bitmap);
        if let Some(sl) = arr.as_slice() {
            let mut min_x = i32::MAX;
            let mut min_y = i32::MAX;
            let mut max_x = i32::MIN;
            let mut max_y = i32::MIN;
            for c in sl.chunks_exact(2) {
                let gx = c[0];
                let gy = c[1];
                if gx < min_x { min_x = gx; }
                if gx > max_x { max_x = gx; }
                if gy < min_y { min_y = gy; }
                if gy > max_y { max_y = gy; }
            }
            if min_x <= max_x {
                sb.ensure_bounds(min_x, min_y, max_x, max_y);
                if sb.covers_bounds(min_x, min_y, max_x, max_y) {
                    let sb_min_x = sb.min_x;
                    let sb_min_y = sb.min_y;
                    let sb_rw = sb.row_words;
                    let layer_base = layer * sb.words_per_layer;
                    let sb_bits = &mut sb.bits;
                    for c in sl.chunks_exact(2) {
                        let dx = (c[0] - sb_min_x) as usize;
                        let dy = (c[1] - sb_min_y) as usize;
                        sb_bits[layer_base + dy * sb_rw + (dx >> 6)] |= 1u64 << (dx & 63);
                    }
                } else {
                    for c in sl.chunks_exact(2) {
                        sb.set_fast(c[0], c[1], layer);
                    }
                }
            }
            return;
        }
        for row in arr.rows() {
            sb.set(row[0], row[1], layer);
        }
    }

    /// SPAN form of add_blocked_cells_batch (shape: N x 4, columns:
    /// gx, y_lo, y_hi, layer; both y bounds INCLUSIVE).
    pub fn add_blocked_cell_spans_batch(&mut self, spans: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = spans.as_array();
        if arr.nrows() == 0 {
            return;
        }
        let num_layers = self.num_layers;
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 4 {
                let mut min_x = i32::MAX;
                let mut min_y = i32::MAX;
                let mut max_x = i32::MIN;
                let mut max_y = i32::MIN;
                for c in sl.chunks_exact(4) {
                    let layer = c[3] as usize;
                    let lo = c[1];
                    let hi = c[2];
                    if layer < num_layers && hi >= lo {
                        let gx = c[0];
                        if gx < min_x { min_x = gx; }
                        if gx > max_x { max_x = gx; }
                        if lo < min_y { min_y = lo; }
                        if hi > max_y { max_y = hi; }
                    }
                }
                if min_x > max_x {
                    return;
                }
                self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
                let bm = &mut self.blocked_bitmap;
                let bm_min_x = bm.min_x;
                let bm_min_y = bm.min_y;
                let bm_w = bm.width as u32;
                let bm_h = bm.height as u32;
                let bm_rw = bm.row_words;
                let bm_wpl = bm.words_per_layer;
                let mut cache_layer: usize = usize::MAX;
                let mut cache_tx: i32 = 0;
                let mut cache_ty_base: i32 = 0;
                let mut cache_valid = false;
                let mut cache = [u32::MAX; 128];
                for c in sl.chunks_exact(4) {
                    let layer = c[3] as usize;
                    let lo = c[1];
                    let hi = c[2];
                    if layer >= num_layers || hi < lo {
                        continue;
                    }
                    if layer != cache_layer {
                        cache_layer = layer;
                        cache_valid = false;
                    }
                    let gx = c[0];
                    let tx = gx >> REF_TILE_BITS;
                    let lx = (gx & REF_TILE_MASK) as usize;
                    let ty_lo = lo >> REF_TILE_BITS;
                    let ty_hi = hi >> REF_TILE_BITS;
                    let dx = gx.wrapping_sub(bm_min_x) as u32;
                    let dlo = lo.wrapping_sub(bm_min_y) as u32;
                    let dhi = hi.wrapping_sub(bm_min_y) as u32;
                    let rc = &mut self.blocked_cells[layer];
                    if dx < bm_w && dlo < bm_h && dhi < bm_h {
                        let col_base = layer * bm_wpl + ((dx as usize) >> 6);
                        let bit = 1u64 << (dx & 63);
                        let bits = bm.bits.as_mut_slice();
                        for ty in ty_lo..=ty_hi {
                            let t = rc.ensure_tile_with_cache(
                                &mut cache_tx, &mut cache_ty_base, &mut cache_valid, &mut cache, tx, ty, ty_lo,
                            );
                            let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
                            let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
                            let mut new_bits = rc.add_tile_col_mask(t, gx, ty, lx, y0, y1);
                            if new_bits != 0 {
                                let base_y = ty << REF_TILE_BITS;
                                if new_bits == u16::MAX {
                                    let dy0 = base_y.wrapping_sub(bm_min_y) as usize;
                                    let mut off = col_base + dy0 * bm_rw;
                                    for _ in 0..16 {
                                        bits[off] |= bit;
                                        off += bm_rw;
                                    }
                                } else {
                                    while new_bits != 0 {
                                        let ly = new_bits.trailing_zeros() as i32;
                                        new_bits &= new_bits - 1;
                                        let dy = (base_y | ly).wrapping_sub(bm_min_y) as usize;
                                        bits[col_base + dy * bm_rw] |= bit;
                                    }
                                }
                            }
                        }
                    } else {
                        for ty in ty_lo..=ty_hi {
                            let t = rc.ensure_tile_with_cache(
                                &mut cache_tx, &mut cache_ty_base, &mut cache_valid, &mut cache, tx, ty, ty_lo,
                            );
                            let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
                            let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
                            let mut new_bits = rc.add_tile_col_mask(t, gx, ty, lx, y0, y1);
                            if new_bits != 0 {
                                let base_y = ty << REF_TILE_BITS;
                                while new_bits != 0 {
                                    let ly = new_bits.trailing_zeros() as i32;
                                    new_bits &= new_bits - 1;
                                    bm.set_fast(gx, base_y | ly, layer);
                                }
                            }
                        }
                    }
                }
                return;
            }
        }
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for row in arr.rows() {
            let layer = row[3] as usize;
            let lo = row[1];
            let hi = row[2];
            if layer < num_layers && hi >= lo {
                let gx = row[0];
                if gx < min_x { min_x = gx; }
                if gx > max_x { max_x = gx; }
                if lo < min_y { min_y = lo; }
                if hi > max_y { max_y = hi; }
            }
        }
        if min_x <= max_x {
            self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
            let bm = &mut self.blocked_bitmap;
            for row in arr.rows() {
                let layer = row[3] as usize;
                let lo = row[1];
                let hi = row[2];
                if layer >= num_layers || hi < lo {
                    continue;
                }
                let gx = row[0];
                self.blocked_cells[layer].add_span_notify(gx, lo, hi, |gy| {
                    bm.set_fast(gx, gy, layer);
                });
            }
        }
    }

    /// Bulk Rust twin of `plane_obstacle_builder.py` via-to-via blocking loop:
    /// takes `(x, y, r_mm)` tuples and stamps all grid cells `(gx, gy)` whose
    /// true float center satisfies `(gx*step - x)^2 + (gy*step - y)^2 <= (r_mm - tie_eps)^2`
    /// directly as vertical column spans into `self.blocked_vias`.
    #[pyo3(signature = (vias_xyr, grid_step, tie_eps, layer=None, rg_pad=1))]
    pub fn stamp_plane_vias_exact(
        &mut self,
        vias_xyr: Vec<(f64, f64, f64)>,
        grid_step: f64,
        tie_eps: f64,
        layer: Option<usize>,
        rg_pad: i32,
    ) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if vias_xyr.is_empty() || grid_step <= 0.0 {
            return;
        }
        if let Some(li) = layer {
            if li >= self.num_layers {
                return;
            }
        }
        let inv_step = 1.0 / grid_step;
        let mut cell_spans: Vec<[i32; 3]> = Vec::new();
        let mut tcache = TileColCache::new();
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for (vx, vy, r_mm) in vias_xyr {
            let eff = r_mm - tie_eps;
            if eff <= 0.0 {
                continue;
            }
            let r_sq = eff * eff;
            let gx_c = (vx / grid_step).round_ties_even() as i32;
            let gy_c = (vy / grid_step).round_ties_even() as i32;
            let rg = ((r_mm * inv_step).ceil() as i32).saturating_add(rg_pad.clamp(0, 4)).max(0);
            for ex in -rg..=rg {
                let gx = gx_c + ex;
                let dx = (gx as f64) * grid_step - vx;
                let rem = r_sq - dx * dx;
                if rem < 0.0 {
                    continue;
                }
                let dy_max = rem.sqrt();
                let mut y_lo = ((vy - dy_max) * inv_step).floor() as i32 - 1;
                let mut y_hi = ((vy + dy_max) * inv_step).ceil() as i32 + 1;
                // Clamp to exact [-rg..=rg] box around gy_c and verify float inequality
                let box_lo = gy_c - rg;
                let box_hi = gy_c + rg;
                if y_lo < box_lo { y_lo = box_lo; }
                if y_hi > box_hi { y_hi = box_hi; }
                while y_lo <= y_hi {
                    let dy = (y_lo as f64) * grid_step - vy;
                    if dx * dx + dy * dy <= r_sq { break; }
                    y_lo += 1;
                }
                while y_hi >= y_lo {
                    let dy = (y_hi as f64) * grid_step - vy;
                    if dx * dx + dy * dy <= r_sq { break; }
                    y_hi -= 1;
                }
                if y_lo <= y_hi {
                    if layer.is_none() {
                        self.blocked_vias.add_span_cached(&mut tcache, gx, y_lo, y_hi);
                    } else {
                        if gx < min_x { min_x = gx; }
                        if gx > max_x { max_x = gx; }
                        if y_lo < min_y { min_y = y_lo; }
                        if y_hi > max_y { max_y = y_hi; }
                        cell_spans.push([gx, y_lo, y_hi]);
                    }
                }
            }
        }
        if let Some(li) = layer {
            if min_x <= max_x {
                self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
                let bm = &mut self.blocked_bitmap;
                self.blocked_cells[li].add_spans_triples_notify_cached(&mut tcache, &cell_spans, |gx, gy| {
                    bm.set_fast(gx, gy, li);
                });
            }
        }
    }

    /// Bulk Rust capsule-span stamper into `self.blocked_vias` for plane via maps.
    /// Exact twin of calling `segment_blocked_spans(x1,y1,x2,y2,margin,step)` +
    /// `add_blocked_via_spans_batch` for every segment in `(x1, y1, x2, y2, margin)`.
    #[pyo3(signature = (segs_xyr, grid_step, tie_eps, clip_box=None))]
    pub fn stamp_plane_seg_capsules_via_direct(
        &mut self,
        segs_xyr: Vec<(f64, f64, f64, f64, f64)>,
        grid_step: f64,
        tie_eps: f64,
        clip_box: Option<(i32, i32, i32, i32)>,
    ) -> PyResult<()> {
        if segs_xyr.is_empty() {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
            return Ok(());
        }
        crate::geometry_kernels::validate_capsule_batch(&segs_xyr, grid_step, tie_eps)?;
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let mut tcache = TileColCache::new();
        if clip_box.is_none() {
            let gs_bits = grid_step.to_bits();
            let te_bits = tie_eps.to_bits();
            let bv = &mut self.blocked_vias;
            PLANE_CAPSULE_ARENA.with(|cell| -> PyResult<()> {
                let mut arena = cell.borrow_mut();
                arena.maybe_evict_before_batch();
                for (x1, y1, x2, y2, margin) in segs_xyr {
                    let key = [
                        x1.to_bits(), y1.to_bits(), x2.to_bits(), y2.to_bits(),
                        margin.to_bits(), gs_bits, te_bits,
                    ];
                    match arena.get_or_fill(key, |out| {
                        crate::geometry_kernels::for_each_capsule_span_clipped(
                            x1, y1, x2, y2, margin, grid_step, tie_eps, None,
                            |gx, lo, hi| {
                                if hi >= lo {
                                    out.push([gx, lo, hi]);
                                }
                            },
                        )
                    })? {
                        Some((s, e, _, _, _, _)) => {
                            bv.add_spans_triples_cached(&mut tcache, &arena.arena[s as usize..e as usize]);
                        }
                        None => {
                            bv.add_spans_triples_cached(&mut tcache, &arena.scratch);
                            arena.trim_scratch();
                        }
                    }
                }
                Ok(())
            })?;
        } else {
            for (x1, y1, x2, y2, margin) in segs_xyr {
                crate::geometry_kernels::for_each_capsule_span_clipped(
                    x1, y1, x2, y2, margin, grid_step, tie_eps, clip_box,
                    |gx, lo, hi| {
                        if hi >= lo {
                            self.blocked_vias.add_span_cached(&mut tcache, gx, lo, hi);
                        }
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Bulk Rust capsule-span stamper into `self.blocked_cells[layer]` for plane
    /// single-layer routing maps.
    #[pyo3(signature = (segs_xyr, grid_step, tie_eps, layer, clip_box=None))]
    pub fn stamp_plane_seg_capsules_layer_direct(
        &mut self,
        segs_xyr: Vec<(f64, f64, f64, f64, f64)>,
        grid_step: f64,
        tie_eps: f64,
        layer: usize,
        clip_box: Option<(i32, i32, i32, i32)>,
    ) -> PyResult<()> {
        if layer >= self.num_layers || segs_xyr.is_empty() {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
            return Ok(());
        }
        crate::geometry_kernels::validate_capsule_batch(&segs_xyr, grid_step, tie_eps)?;
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let mut tcache = TileColCache::new();
        if clip_box.is_none() {
            let gs_bits = grid_step.to_bits();
            let te_bits = tie_eps.to_bits();
            let bm = &mut self.blocked_bitmap;
            let bc = &mut self.blocked_cells[layer];
            PLANE_CAPSULE_ARENA.with(|cell| -> PyResult<()> {
                let mut arena = cell.borrow_mut();
                arena.maybe_evict_before_batch();
                let mut slices: Vec<(u32, u32)> = Vec::with_capacity(segs_xyr.len());
                let mut overflow: Vec<[i32; 3]> = Vec::new();
                let mut min_x = i32::MAX;
                let mut min_y = i32::MAX;
                let mut max_x = i32::MIN;
                let mut max_y = i32::MIN;
                for (x1, y1, x2, y2, margin) in segs_xyr {
                    let key = [
                        x1.to_bits(), y1.to_bits(), x2.to_bits(), y2.to_bits(),
                        margin.to_bits(), gs_bits, te_bits,
                    ];
                    match arena.get_or_fill(key, |out| {
                        crate::geometry_kernels::for_each_capsule_span_clipped(
                            x1, y1, x2, y2, margin, grid_step, tie_eps, None,
                            |gx, lo, hi| {
                                if hi >= lo {
                                    out.push([gx, lo, hi]);
                                }
                            },
                        )
                    })? {
                        Some((s, e, x0, y0, x1b, y1b)) => {
                            if x0 <= x1b {
                                if x0 < min_x { min_x = x0; }
                                if x1b > max_x { max_x = x1b; }
                                if y0 < min_y { min_y = y0; }
                                if y1b > max_y { max_y = y1b; }
                                slices.push((s, e));
                            }
                        }
                        None => {
                            for &[gx, lo, hi] in &arena.scratch {
                                if gx < min_x { min_x = gx; }
                                if gx > max_x { max_x = gx; }
                                if lo < min_y { min_y = lo; }
                                if hi > max_y { max_y = hi; }
                                overflow.push([gx, lo, hi]);
                            }
                            arena.trim_scratch();
                        }
                    }
                }
                if min_x <= max_x {
                    bm.ensure_bounds(min_x, min_y, max_x, max_y);
                    for (s, e) in slices {
                        bc.add_spans_triples_notify_cached(
                            &mut tcache,
                            &arena.arena[s as usize..e as usize],
                            |gx, gy| { bm.set_fast(gx, gy, layer); },
                        );
                    }
                    if !overflow.is_empty() {
                        bc.add_spans_triples_notify_cached(
                            &mut tcache,
                            &overflow,
                            |gx, gy| { bm.set_fast(gx, gy, layer); },
                        );
                    }
                }
                Ok(())
            })?;
        } else {
            let mut spans: Vec<[i32; 3]> = Vec::with_capacity(segs_xyr.len() * 8);
            let mut min_x = i32::MAX;
            let mut min_y = i32::MAX;
            let mut max_x = i32::MIN;
            let mut max_y = i32::MIN;
            for (x1, y1, x2, y2, margin) in segs_xyr {
                crate::geometry_kernels::for_each_capsule_span_clipped(
                    x1, y1, x2, y2, margin, grid_step, tie_eps, clip_box,
                    |gx, lo, hi| {
                        if hi >= lo {
                            if gx < min_x { min_x = gx; }
                            if gx > max_x { max_x = gx; }
                            if lo < min_y { min_y = lo; }
                            if hi > max_y { max_y = hi; }
                            spans.push([gx, lo, hi]);
                        }
                    },
                )?;
            }
            if min_x <= max_x {
                self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
                let bm = &mut self.blocked_bitmap;
                self.blocked_cells[layer].add_spans_triples_notify_cached(
                    &mut tcache,
                    &spans,
                    |gx, gy| { bm.set_fast(gx, gy, layer); },
                );
            }
        }
        Ok(())
    }

    /// Wave 41B: Symmetric Rust span-based removal twin of `stamp_plane_seg_capsules_via_direct`.
    #[pyo3(signature = (segs_xyr, grid_step, tie_eps, clip_box=None))]
    pub fn remove_plane_seg_capsules_via_direct(
        &mut self,
        segs_xyr: Vec<(f64, f64, f64, f64, f64)>,
        grid_step: f64,
        tie_eps: f64,
        clip_box: Option<(i32, i32, i32, i32)>,
    ) -> PyResult<()> {
        if segs_xyr.is_empty() {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
            return Ok(());
        }
        crate::geometry_kernels::validate_capsule_batch(&segs_xyr, grid_step, tie_eps)?;
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        for (x1, y1, x2, y2, margin) in segs_xyr {
            crate::geometry_kernels::for_each_capsule_span_clipped(
                x1, y1, x2, y2, margin, grid_step, tie_eps, clip_box,
                |gx, lo, hi| {
                    if hi >= lo {
                        self.blocked_vias.remove_span(gx, lo, hi);
                    }
                },
            )?;
        }
        Ok(())
    }

    /// Wave 41B: Symmetric Rust span-based removal twin of `stamp_plane_seg_capsules_layer_direct`.
    #[pyo3(signature = (segs_xyr, grid_step, tie_eps, layer, clip_box=None))]
    pub fn remove_plane_seg_capsules_layer_direct(
        &mut self,
        segs_xyr: Vec<(f64, f64, f64, f64, f64)>,
        grid_step: f64,
        tie_eps: f64,
        layer: usize,
        clip_box: Option<(i32, i32, i32, i32)>,
    ) -> PyResult<()> {
        if layer >= self.num_layers || segs_xyr.is_empty() {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
            return Ok(());
        }
        crate::geometry_kernels::validate_capsule_batch(&segs_xyr, grid_step, tie_eps)?;
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let bm = &mut self.blocked_bitmap;
        let rc = &mut self.blocked_cells[layer];
        for (x1, y1, x2, y2, margin) in segs_xyr {
            crate::geometry_kernels::for_each_capsule_span_clipped(
                x1, y1, x2, y2, margin, grid_step, tie_eps, clip_box,
                |gx, lo, hi| {
                    if hi >= lo {
                        rc.remove_span_notify(gx, lo, hi, |gy| {
                            bm.clear(gx, gy, layer);
                        });
                    }
                },
            )?;
        }
        Ok(())
    }

    /// Wave 41B: Direct Rust span-based capsule stamper into a via rung (0 = blocked_vias, 1 = small via).
    #[pyo3(signature = (rung, segs_xyr, grid_step, tie_eps, clip_box=None))]
    pub fn stamp_plane_seg_capsules_via_rung_direct(
        &mut self,
        rung: usize,
        segs_xyr: Vec<(f64, f64, f64, f64, f64)>,
        grid_step: f64,
        tie_eps: f64,
        clip_box: Option<(i32, i32, i32, i32)>,
    ) -> PyResult<()> {
        if segs_xyr.is_empty() {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
            return Ok(());
        }
        crate::geometry_kernels::validate_capsule_batch(&segs_xyr, grid_step, tie_eps)?;
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let target: &mut TiledRefCount = if rung == 0 {
            &mut self.blocked_vias
        } else {
            self.rung_map_mut(rung)
        };
        for (x1, y1, x2, y2, margin) in segs_xyr {
            crate::geometry_kernels::for_each_capsule_span_clipped(
                x1, y1, x2, y2, margin, grid_step, tie_eps, clip_box,
                |gx, lo, hi| {
                    if hi >= lo {
                        target.add_span(gx, lo, hi);
                    }
                },
            )?;
        }
        Ok(())
    }

    /// Wave 41B: Symmetric Rust span-based removal twin of `stamp_plane_seg_capsules_via_rung_direct`.
    #[pyo3(signature = (rung, segs_xyr, grid_step, tie_eps, clip_box=None))]
    pub fn remove_plane_seg_capsules_via_rung_direct(
        &mut self,
        rung: usize,
        segs_xyr: Vec<(f64, f64, f64, f64, f64)>,
        grid_step: f64,
        tie_eps: f64,
        clip_box: Option<(i32, i32, i32, i32)>,
    ) -> PyResult<()> {
        if segs_xyr.is_empty() {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
            return Ok(());
        }
        crate::geometry_kernels::validate_capsule_batch(&segs_xyr, grid_step, tie_eps)?;
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let target: &mut TiledRefCount = if rung == 0 {
            &mut self.blocked_vias
        } else {
            if rung > self.blocked_vias_rungs.len() {
                return Ok(());
            }
            &mut self.blocked_vias_rungs[rung - 1]
        };
        for (x1, y1, x2, y2, margin) in segs_xyr {
            crate::geometry_kernels::for_each_capsule_span_clipped(
                x1, y1, x2, y2, margin, grid_step, tie_eps, clip_box,
                |gx, lo, hi| {
                    if hi >= lo {
                        target.remove_span(gx, lo, hi);
                    }
                },
            )?;
        }
        Ok(())
    }

    /// Bulk Rust exact twin of `routing_utils.pad_blocked_cells_array` stamping
    /// directly into `self.blocked_vias` (when `layer` is None) or
    /// `self.blocked_cells[layer]` (when `layer` is Some(li)).
    /// Each tuple is `(gx, gy, half_w, half_h, margin, corner_radius, off_x, off_y, rot_deg)`.
    #[pyo3(signature = (pads, grid_step, layer=None))]
    pub fn stamp_plane_pads_exact(
        &mut self,
        pads: Vec<(i32, i32, f64, f64, f64, f64, f64, f64, f64)>,
        grid_step: f64,
        layer: Option<usize>,
    ) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if pads.is_empty() || grid_step <= 0.0 {
            return;
        }
        if let Some(li) = layer {
            if li >= self.num_layers {
                return;
            }
        }
        #[inline]
        #[allow(clippy::too_many_arguments)]
        fn fill_pad_spans(
            out: &mut Vec<[i32; 3]>,
            pad_gx: i32,
            pad_gy: i32,
            half_w: f64,
            half_h: f64,
            margin: f64,
            corner_radius: f64,
            off_x: f64,
            off_y: f64,
            rot_deg: f64,
            grid_step: f64,
        ) {
            let corner_buffer = grid_step * 0.5;
            let rotated = rot_deg.abs() > 1e-9 && (rot_deg.abs() - 180.0).abs() > 1e-9;
            let (rc, rs, gext_x, gext_y) = if rotated {
                let rad = rot_deg.to_radians();
                let c = rad.cos();
                let s = rad.sin();
                (c, s, (half_w * c).abs() + (half_h * s).abs(), (half_w * s).abs() + (half_h * c).abs())
            } else {
                (1.0, 0.0, half_w, half_h)
            };
            let expand_x = ((gext_x + margin + corner_buffer) / grid_step).ceil() as i32 + 1;
            let expand_y = ((gext_y + margin + corner_buffer) / grid_step).ceil() as i32 + 1;
            let margin_sq = margin * margin;
            let buffered_margin_sq = (margin + corner_buffer) * (margin + corner_buffer);
            let corner_threshold = if corner_radius == 0.0 { grid_step * 0.5 } else { 0.0 };
            let inner_half_w = half_w - corner_radius - corner_threshold;
            let inner_half_h = half_h - corner_radius - corner_threshold;
            let cr_inner_w = half_w - corner_radius;
            let cr_inner_h = half_h - corner_radius;

            let can_fast_axis = !rotated
                && half_w >= 0.0
                && half_h >= 0.0
                && margin > 0.0
                && corner_radius >= 0.0
                && corner_radius <= half_w.min(half_h) + 1e-12
                && half_w.is_finite()
                && half_h.is_finite()
                && margin.is_finite()
                && corner_radius.is_finite()
                && off_x.is_finite()
                && off_y.is_finite();
            let inv_step = 1.0 / grid_step;
            let outer_x_lim = half_w + margin + corner_buffer;
            let inner_x_lim = half_w + margin;
            #[inline]
            #[allow(clippy::too_many_arguments)]
            fn axis_cell_blocked(
                cx0: f64,
                ax: f64,
                cy0: f64,
                half_w: f64,
                half_h: f64,
                corner_radius: f64,
                inner_half_w: f64,
                inner_half_h: f64,
                cr_inner_w: f64,
                cr_inner_h: f64,
                margin_sq: f64,
                buffered_margin_sq: f64,
            ) -> bool {
                let ay = cy0.abs();
                let eff_sq = if ax > inner_half_w && ay > inner_half_h {
                    buffered_margin_sq
                } else {
                    margin_sq
                };
                let dist_sq = if corner_radius > 0.0 && ax > cr_inner_w && ay > cr_inner_h {
                    let dxc = ax - cr_inner_w;
                    let dyc = ay - cr_inner_h;
                    let d = (dxc * dxc + dyc * dyc).sqrt() - corner_radius;
                    if d > 0.0 { d * d } else { 0.0 }
                } else {
                    let clx = cx0.clamp(-half_w, half_w);
                    let cly = cy0.clamp(-half_h, half_h);
                    let dx = cx0 - clx;
                    let dy = cy0 - cly;
                    dx * dx + dy * dy
                };
                dist_sq < eff_sq
            }

            for ex in -expand_x..=expand_x {
                let gx = pad_gx + ex;
                let cx0 = (ex as f64) * grid_step - off_x;
                if can_fast_axis {
                    let ax = cx0.abs();
                    if ax > outer_x_lim + 1e-9 {
                        continue;
                    }
                    if ax < inner_x_lim {
                        let eff_m = if ax > inner_half_w {
                            margin + corner_buffer
                        } else {
                            margin
                        };
                        let max_ay = if corner_radius > 0.0 && ax > cr_inner_w {
                            let dxc = ax - cr_inner_w;
                            let r_tot = corner_radius + eff_m;
                            let rem = r_tot * r_tot - dxc * dxc;
                            if rem > 0.0 { cr_inner_h + rem.sqrt() } else { cr_inner_h }
                        } else {
                            let dx = if ax > half_w { ax - half_w } else { 0.0 };
                            let rem = eff_m * eff_m - dx * dx;
                            if rem > 0.0 { half_h + rem.sqrt() } else { half_h }
                        };
                        let mut lo_ey = (((off_y - max_ay) * inv_step).ceil() as i32)
                            .clamp(-expand_y, expand_y + 1);
                        let mut hi_ey = (((off_y + max_ay) * inv_step).floor() as i32)
                            .clamp(-expand_y - 1, expand_y);
                        if lo_ey > hi_ey {
                            let mid = ((off_y * inv_step).round() as i32).clamp(-expand_y, expand_y);
                            if axis_cell_blocked(
                                cx0, ax, (mid as f64) * grid_step - off_y,
                                half_w, half_h, corner_radius, inner_half_w, inner_half_h,
                                cr_inner_w, cr_inner_h, margin_sq, buffered_margin_sq,
                            ) {
                                lo_ey = mid;
                                hi_ey = mid;
                            }
                        }
                        if lo_ey <= hi_ey {
                            while lo_ey > -expand_y
                                && axis_cell_blocked(
                                    cx0, ax, ((lo_ey - 1) as f64) * grid_step - off_y,
                                    half_w, half_h, corner_radius, inner_half_w, inner_half_h,
                                    cr_inner_w, cr_inner_h, margin_sq, buffered_margin_sq,
                                )
                            {
                                lo_ey -= 1;
                            }
                            while lo_ey <= hi_ey
                                && !axis_cell_blocked(
                                    cx0, ax, (lo_ey as f64) * grid_step - off_y,
                                    half_w, half_h, corner_radius, inner_half_w, inner_half_h,
                                    cr_inner_w, cr_inner_h, margin_sq, buffered_margin_sq,
                                )
                            {
                                lo_ey += 1;
                            }
                            while hi_ey < expand_y
                                && axis_cell_blocked(
                                    cx0, ax, ((hi_ey + 1) as f64) * grid_step - off_y,
                                    half_w, half_h, corner_radius, inner_half_w, inner_half_h,
                                    cr_inner_w, cr_inner_h, margin_sq, buffered_margin_sq,
                                )
                            {
                                hi_ey += 1;
                            }
                            while hi_ey >= lo_ey
                                && !axis_cell_blocked(
                                    cx0, ax, (hi_ey as f64) * grid_step - off_y,
                                    half_w, half_h, corner_radius, inner_half_w, inner_half_h,
                                    cr_inner_w, cr_inner_h, margin_sq, buffered_margin_sq,
                                )
                            {
                                hi_ey -= 1;
                            }
                            if lo_ey <= hi_ey {
                                out.push([gx, pad_gy + lo_ey, pad_gy + hi_ey]);
                            }
                        }
                        continue;
                    }
                }
                let mut run_lo: Option<i32> = None;
                for ey in -expand_y..=expand_y {
                    let cy0 = (ey as f64) * grid_step - off_y;
                    let (lx, ly) = if rotated {
                        (cx0 * rc + cy0 * rs, -cx0 * rs + cy0 * rc)
                    } else {
                        (cx0, cy0)
                    };
                    let ax = lx.abs();
                    let ay = ly.abs();
                    let eff_sq = if ax > inner_half_w && ay > inner_half_h {
                        buffered_margin_sq
                    } else {
                        margin_sq
                    };
                    let dist_sq = if corner_radius > 0.0 && ax > cr_inner_w && ay > cr_inner_h {
                        let dxc = ax - cr_inner_w;
                        let dyc = ay - cr_inner_h;
                        let d = (dxc * dxc + dyc * dyc).sqrt() - corner_radius;
                        if d > 0.0 { d * d } else { 0.0 }
                    } else {
                        let clx = lx.clamp(-half_w, half_w);
                        let cly = ly.clamp(-half_h, half_h);
                        let dx = lx - clx;
                        let dy = ly - cly;
                        dx * dx + dy * dy
                    };
                    let gy = pad_gy + ey;
                    if dist_sq < eff_sq {
                        if run_lo.is_none() {
                            run_lo = Some(gy);
                        }
                    } else if let Some(lo) = run_lo.take() {
                        out.push([gx, lo, gy - 1]);
                    }
                }
                if let Some(lo) = run_lo {
                    out.push([gx, lo, pad_gy + expand_y]);
                }
            }
        }

        let gs_bits = grid_step.to_bits();
        let mut tcache = TileColCache::new();
        if let Some(li) = layer {
            let bm = &mut self.blocked_bitmap;
            let bc = &mut self.blocked_cells[li];
            PLANE_PAD_ARENA.with(|cell| {
                let mut arena = cell.borrow_mut();
                arena.maybe_evict_before_batch();
                let mut slices: Vec<(u32, u32)> = Vec::with_capacity(pads.len());
                let mut overflow: Vec<[i32; 3]> = Vec::new();
                let mut min_x = i32::MAX;
                let mut min_y = i32::MAX;
                let mut max_x = i32::MIN;
                let mut max_y = i32::MIN;
                for (pad_gx, pad_gy, half_w, half_h, margin, corner_radius, off_x, off_y, rot_deg) in pads {
                    let key = [
                        pad_gx as u32 as u64,
                        pad_gy as u32 as u64,
                        half_w.to_bits(),
                        half_h.to_bits(),
                        margin.to_bits(),
                        corner_radius.to_bits(),
                        off_x.to_bits(),
                        off_y.to_bits(),
                        rot_deg.to_bits(),
                        gs_bits,
                    ];
                    let entry = arena.get_or_fill(key, |out| {
                        fill_pad_spans(
                            out, pad_gx, pad_gy, half_w, half_h, margin,
                            corner_radius, off_x, off_y, rot_deg, grid_step,
                        );
                        Ok(())
                    }).unwrap();
                    match entry {
                        Some((s, e, x0, y0, x1b, y1b)) => {
                            if x0 <= x1b {
                                if x0 < min_x { min_x = x0; }
                                if x1b > max_x { max_x = x1b; }
                                if y0 < min_y { min_y = y0; }
                                if y1b > max_y { max_y = y1b; }
                                slices.push((s, e));
                            }
                        }
                        None => {
                            for &[gx, lo, hi] in &arena.scratch {
                                if gx < min_x { min_x = gx; }
                                if gx > max_x { max_x = gx; }
                                if lo < min_y { min_y = lo; }
                                if hi > max_y { max_y = hi; }
                                overflow.push([gx, lo, hi]);
                            }
                            arena.trim_scratch();
                        }
                    }
                }
                if min_x <= max_x {
                    bm.ensure_bounds(min_x, min_y, max_x, max_y);
                    for (s, e) in slices {
                        bc.add_spans_triples_notify_cached(
                            &mut tcache,
                            &arena.arena[s as usize..e as usize],
                            |gx, gy| { bm.set_fast(gx, gy, li); },
                        );
                    }
                    if !overflow.is_empty() {
                        bc.add_spans_triples_notify_cached(
                            &mut tcache,
                            &overflow,
                            |gx, gy| { bm.set_fast(gx, gy, li); },
                        );
                    }
                }
            });
        } else {
            let bv = &mut self.blocked_vias;
            PLANE_PAD_ARENA.with(|cell| {
                let mut arena = cell.borrow_mut();
                arena.maybe_evict_before_batch();
                for (pad_gx, pad_gy, half_w, half_h, margin, corner_radius, off_x, off_y, rot_deg) in pads {
                    let key = [
                        pad_gx as u32 as u64,
                        pad_gy as u32 as u64,
                        half_w.to_bits(),
                        half_h.to_bits(),
                        margin.to_bits(),
                        corner_radius.to_bits(),
                        off_x.to_bits(),
                        off_y.to_bits(),
                        rot_deg.to_bits(),
                        gs_bits,
                    ];
                    let entry = arena.get_or_fill(key, |out| {
                        fill_pad_spans(
                            out, pad_gx, pad_gy, half_w, half_h, margin,
                            corner_radius, off_x, off_y, rot_deg, grid_step,
                        );
                        Ok(())
                    }).unwrap();
                    match entry {
                        Some((s, e, _, _, _, _)) => {
                            bv.add_spans_triples_cached(&mut tcache, &arena.arena[s as usize..e as usize]);
                        }
                        None => {
                            bv.add_spans_triples_cached(&mut tcache, &arena.scratch);
                            arena.trim_scratch();
                        }
                    }
                }
            });
        }
    }
    /// Bulk Rust stamper for `pcb_modification._local_single_layer_route`:
    /// stamps border fence + clipped segments/vias/pads into layer 0 in ONE call,
    /// replacing hundreds of thousands of per-segment PyO3 `capsule_spans` calls.
    #[allow(clippy::too_many_arguments)]
    pub fn stamp_local_2d_obstacles(
        &mut self,
        segs: Vec<(f64, f64, f64, f64, f64)>,
        vias: Vec<(f64, f64, f64)>,
        pads: Vec<(f64, f64, f64, f64)>,
        x0: f64,
        y0: f64,
        nx: i32,
        ny: i32,
        step: f64,
    ) -> PyResult<()> {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if self.num_layers == 0 || nx <= 0 || ny <= 0 || step <= 0.0 {
            return Ok(());
        }
        let inv_step = 1.0 / step;
        let mut spans: Vec<(i32, i32, i32)> = Vec::with_capacity((nx as usize) * 2 + segs.len() * 6 + vias.len() * 4 + pads.len() * 4);
        // 1-cell border fence around [0..nx-1, 0..ny-1]
        for gx in 0..nx {
            spans.push((gx, -1, -1));
            spans.push((gx, ny, ny));
        }
        spans.push((-1, -1, ny));
        spans.push((nx, -1, ny));

        // Segments (shifted by x0, y0 into local grid, clipped to [0..nx-1, 0..ny-1])
        for (ax, ay, bx, by, r) in segs {
            if r <= 1e-6 {
                continue;
            }
            let lax = ax - x0;
            let lay = ay - y0;
            let lbx = bx - x0;
            let lby = by - y0;
            let s_min_x = lax.min(lbx) - r;
            let s_max_x = lax.max(lbx) + r;
            let s_min_y = lay.min(lby) - r;
            let s_max_y = lay.max(lby) + r;
            let win_w = ((nx - 1) as f64) * step;
            let win_h = ((ny - 1) as f64) * step;
            if s_max_x < 0.0 || s_min_x > win_w || s_max_y < 0.0 || s_min_y > win_h {
                continue;
            }
            let unclipped_cols = ((s_max_x - s_min_x) * inv_step) + 4.0;
            let unclipped_rows = ((s_max_y - s_min_y) * inv_step) + 4.0;
            if unclipped_cols * unclipped_rows <= 500_000.0 {
                crate::geometry_kernels::for_each_capsule_span(
                    lax, lay, lbx, lby, r, step, 1e-9,
                    |gx, mut lo, mut hi| {
                        if gx >= 0 && gx < nx && hi >= 0 && lo < ny {
                            if lo < 0 { lo = 0; }
                            if hi >= ny { hi = ny - 1; }
                            if lo <= hi {
                                spans.push((gx, lo, hi));
                            }
                        }
                    },
                )?;
            } else {
                let eff = r - 1e-9;
                if eff <= 0.0 { continue; }
                let eff_sq = eff * eff;
                let svx = lbx - lax;
                let svy = lby - lay;
                let l2 = svx * svx + svy * svy;
                let ix0 = ((s_min_x * inv_step).floor() as i32).max(0);
                let ix1 = ((s_max_x * inv_step).ceil() as i32).min(nx - 1);
                let iy0 = ((s_min_y * inv_step).floor() as i32).max(0);
                let iy1 = ((s_max_y * inv_step).ceil() as i32).min(ny - 1);
                for gx in ix0..=ix1 {
                    let px = (gx as f64) * step;
                    let mut run_lo: Option<i32> = None;
                    for gy in iy0..=iy1 {
                        let py = (gy as f64) * step;
                        let d2 = if l2 <= 0.0 {
                            let rx = px - lax; let ry = py - lay; rx * rx + ry * ry
                        } else {
                            let t = (((px - lax) * svx + (py - lay) * svy) / l2).clamp(0.0, 1.0);
                            let rx = px - (lax + t * svx); let ry = py - (lay + t * svy);
                            rx * rx + ry * ry
                        };
                        if d2 <= eff_sq {
                            if run_lo.is_none() { run_lo = Some(gy); }
                        } else if let Some(lo) = run_lo.take() {
                            spans.push((gx, lo, gy - 1));
                        }
                    }
                    if let Some(lo) = run_lo {
                        spans.push((gx, lo, iy1));
                    }
                }
            }
        }

        // Vias (discs in local grid)
        for (vx, vy, r) in vias {
            if r <= 1e-6 {
                continue;
            }
            let lvx = vx - x0;
            let lvy = vy - y0;
            let r_sq = r * r;
            let mut ix0 = ((lvx - r) * inv_step).floor() as i32;
            let mut ix1 = ((lvx + r) * inv_step).ceil() as i32;
            if ix0 < 0 { ix0 = 0; }
            if ix1 >= nx { ix1 = nx - 1; }
            for gx in ix0..=ix1 {
                let dx = (gx as f64) * step - lvx;
                let rem = r_sq - dx * dx;
                if rem <= 0.0 {
                    continue;
                }
                let dy_max = rem.sqrt();
                let mut lo = ((lvy - dy_max) * inv_step).floor() as i32 - 1;
                let mut hi = ((lvy + dy_max) * inv_step).ceil() as i32 + 1;
                if lo < 0 { lo = 0; }
                if hi >= ny { hi = ny - 1; }
                while lo <= hi && { let dy = (lo as f64) * step - lvy; dx * dx + dy * dy >= r_sq } {
                    lo += 1;
                }
                while hi >= lo && { let dy = (hi as f64) * step - lvy; dx * dx + dy * dy >= r_sq } {
                    hi -= 1;
                }
                if lo <= hi {
                    spans.push((gx, lo, hi));
                }
            }
        }

        // Pads (axis-aligned rectangles in local grid: |gx*step - (cx-x0)| < rx and |gy*step - (cy-y0)| < ry)
        for (cx, cy, rx, ry) in pads {
            let lcx = cx - x0;
            let lcy = cy - y0;
            let mut ix0 = ((lcx - rx) * inv_step).floor() as i32;
            let mut ix1 = ((lcx + rx) * inv_step).ceil() as i32;
            let mut iy0 = ((lcy - ry) * inv_step).floor() as i32;
            let mut iy1 = ((lcy + ry) * inv_step).ceil() as i32;
            if ix0 < 0 { ix0 = 0; }
            if ix1 >= nx { ix1 = nx - 1; }
            if iy0 < 0 { iy0 = 0; }
            if iy1 >= ny { iy1 = ny - 1; }
            while iy0 <= iy1 && ((iy0 as f64) * step - lcy).abs() >= ry { iy0 += 1; }
            while iy1 >= iy0 && ((iy1 as f64) * step - lcy).abs() >= ry { iy1 -= 1; }
            if iy0 > iy1 {
                continue;
            }
            for gx in ix0..=ix1 {
                if ((gx as f64) * step - lcx).abs() < rx {
                    spans.push((gx, iy0, iy1));
                }
            }
        }

        self.blocked_bitmap.ensure_bounds(-1, -1, nx, ny);
        let bm = &mut self.blocked_bitmap;
        for (gx, lo, hi) in spans {
            self.blocked_cells[0].add_span_notify(gx, lo, hi, |gy| {
                bm.set_fast(gx, gy, 0);
            });
        }
        Ok(())
    }

    /// Bulk Rust exact twin of `obstacle_map.py:add_rule_area_keepout_obstacles`
    /// (for non-keep_in polygons, including rings with holes).
    /// Stamps blocked cells directly into `blocked_cells[li]` and `blocked_vias`
    /// using scanline ray-cast + Y-banded edge distance with zero NumPy allocations.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (outer_poly, holes, track_clear, via_clear, grid_step, tie_eps, layer_idxs, block_tracks, block_vias, clip=None))]
    pub fn stamp_keepout_polygon(
        &mut self,
        outer_poly: Vec<(f64, f64)>,
        holes: Vec<Vec<(f64, f64)>>,
        track_clear: f64,
        via_clear: f64,
        grid_step: f64,
        tie_eps: f64,
        layer_idxs: Vec<usize>,
        block_tracks: bool,
        block_vias: bool,
        clip: Option<(f64, f64, f64, f64)>,
    ) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let (t_spans, v_spans) = compute_keepout_polygon_spans(
            &outer_poly, &holes, track_clear, via_clear, grid_step, tie_eps,
            block_tracks, block_vias, clip,
        );
        if block_tracks && !t_spans.is_empty() {
            let mut min_x = i32::MAX;
            let mut max_x = i32::MIN;
            let mut min_y = i32::MAX;
            let mut max_y = i32::MIN;
            for &(gx, lo, hi) in &t_spans {
                if gx < min_x { min_x = gx; }
                if gx > max_x { max_x = gx; }
                if lo < min_y { min_y = lo; }
                if hi > max_y { max_y = hi; }
            }
            self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
            let bm = &mut self.blocked_bitmap;
            for &li in &layer_idxs {
                if li < self.num_layers {
                    for &(gx, lo, hi) in &t_spans {
                        self.blocked_cells[li].add_span_notify(gx, lo, hi, |gy| {
                            bm.set_fast(gx, gy, li);
                        });
                    }
                }
            }
        }
        if block_vias {
            for &(gx, lo, hi) in &v_spans {
                self.blocked_vias.add_span(gx, lo, hi);
            }
        }
    }

    /// Stamp a keep-in containment region (one or more allowed polygons with optional holes)
    /// directly as vertical spans using scanline ray-cast + Y-banded edge distance.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (polys_with_holes, in_track_clear, in_via_clear, wall, grid_step, tie_eps, layer_idxs, block_tracks, block_vias, clip=None))]
    pub fn stamp_keepin_polygon(
        &mut self,
        polys_with_holes: Vec<(Vec<(f64, f64)>, Vec<Vec<(f64, f64)>>)>,
        in_track_clear: f64,
        in_via_clear: f64,
        wall: f64,
        grid_step: f64,
        tie_eps: f64,
        layer_idxs: Vec<usize>,
        block_tracks: bool,
        block_vias: bool,
        clip: Option<(f64, f64, f64, f64)>,
    ) -> PyResult<()> {
        let (t_spans, v_spans) = compute_keepin_polygon_spans(
            &polys_with_holes, in_track_clear, in_via_clear, wall, grid_step, tie_eps,
            block_tracks, block_vias, clip,
        ).map_err(PyValueError::new_err)?;
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if block_tracks && !t_spans.is_empty() {
            let mut min_x = i32::MAX;
            let mut max_x = i32::MIN;
            let mut min_y = i32::MAX;
            let mut max_y = i32::MIN;
            for &(gx, lo, hi) in &t_spans {
                if gx < min_x { min_x = gx; }
                if gx > max_x { max_x = gx; }
                if lo < min_y { min_y = lo; }
                if hi > max_y { max_y = hi; }
            }
            self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
            let bm = &mut self.blocked_bitmap;
            for &li in &layer_idxs {
                if li < self.num_layers {
                    for &(gx, lo, hi) in &t_spans {
                        self.blocked_cells[li].add_span_notify(gx, lo, hi, |gy| {
                            bm.set_fast(gx, gy, li);
                        });
                    }
                }
            }
        }
        if block_vias {
            for &(gx, lo, hi) in &v_spans {
                self.blocked_vias.add_span(gx, lo, hi);
            }
        }
        Ok(())
    }

    /// Exact Rust twin of `pcb_modification.py:_local_single_layer_route`
    /// fallback 2D A* (8-connected, turn_penalty=0.05, corner-squeeze guard,
    /// octile heuristic, exact `max_g_cost` & `max_exp`). Operates directly on
    /// layer 0 of `self` after `stamp_local_2d_obstacles` with zero NumPy/heapq overhead.
    #[allow(clippy::too_many_arguments)]
    pub fn route_local_2d_exact(
        &self,
        sx: i32,
        sy: i32,
        gx: i32,
        gy: i32,
        nx: i32,
        ny: i32,
        max_g_cost: f64,
        max_exp: usize,
    ) -> Option<Vec<(i32, i32)>> {
        if nx <= 0 || ny <= 0 || sx < 0 || sx >= nx || sy < 0 || sy >= ny || gx < 0 || gx >= nx || gy < 0 || gy >= ny {
            return None;
        }
        if sx == gx && sy == gy {
            return Some(vec![(sx, sy)]);
        }
        let n_cells = (nx as usize).checked_mul(ny as usize)?;
        if n_cells > 4_000_000 {
            return None;
        }
        #[derive(Copy, Clone)]
        struct Node {
            f: f64,
            g: f64,
            idx: u32,
            pdir: i8,
        }
        impl PartialEq for Node {
            fn eq(&self, other: &Self) -> bool {
                self.f.to_bits() == other.f.to_bits() && self.g.to_bits() == other.g.to_bits() && self.idx == other.idx
            }
        }
        impl Eq for Node {}
        impl PartialOrd for Node {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Node {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                other.f.total_cmp(&self.f)
                    .then_with(|| other.g.total_cmp(&self.g))
                    .then_with(|| other.idx.cmp(&self.idx))
            }
        }
        #[inline]
        fn oct_h(x: i32, y: i32, gx: i32, gy: i32) -> f64 {
            let dx = (x - gx).abs() as f64;
            let dy = (y - gy).abs() as f64;
            dx.max(dy) + 0.41421356 * dx.min(dy)
        }
        // Snapshot local [0..nx, 0..ny] occupancy once into a flat byte grid
        // so inner loop is a single L1 array lookup.
        let mut blk = vec![0u8; n_cells];
        for x in 0..nx {
            let base = (x as usize) * (ny as usize);
            for y in 0..ny {
                if self.is_blocked(x, y, 0) {
                    blk[base + (y as usize)] = 1;
                }
            }
        }
        let s_idx = (sx as usize) * (ny as usize) + (sy as usize);
        let g_idx = (gx as usize) * (ny as usize) + (gy as usize);
        blk[s_idx] = 0;
        blk[g_idx] = 0;

        let mut best_g = vec![1e18f64; n_cells];
        let mut came = vec![u32::MAX; n_cells];
        best_g[s_idx] = 0.0;

        let mut pq: std::collections::BinaryHeap<Node> = std::collections::BinaryHeap::with_capacity(256);
        pq.push(Node { f: oct_h(sx, sy, gx, gy), g: 0.0, idx: s_idx as u32, pdir: -1 });

        const DIRS: [(i32, i32, f64); 8] = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.41421356), (1, -1, 1.41421356), (-1, 1, 1.41421356), (-1, -1, 1.41421356),
        ];

        let mut expansions = 0usize;
        let mut found = false;
        let ny_u = ny as usize;
        while let Some(cur) = pq.pop() {
            if expansions >= max_exp {
                break;
            }
            let cidx = cur.idx as usize;
            if cur.g > best_g[cidx] + 1e-6 {
                continue;
            }
            if cidx == g_idx {
                found = true;
                break;
            }
            expansions += 1;
            let cx = (cidx / ny_u) as i32;
            let cy = (cidx % ny_u) as i32;
            for (di, &(dx, dy, dc)) in DIRS.iter().enumerate() {
                let nbx = cx + dx;
                let nby = cy + dy;
                if nbx < 0 || nbx >= nx || nby < 0 || nby >= ny {
                    continue;
                }
                let nidx = (nbx as usize) * ny_u + (nby as usize);
                if blk[nidx] != 0 {
                    continue;
                }
                if dx != 0 && dy != 0 {
                    let b1 = blk[((cx + dx) as usize) * ny_u + (cy as usize)] != 0;
                    let b2 = blk[(cx as usize) * ny_u + ((cy + dy) as usize)] != 0;
                    if b1 && b2 {
                        continue;
                    }
                }
                let ng = cur.g + dc + if cur.pdir >= 0 && cur.pdir != di as i8 { 0.05 } else { 0.0 };
                if ng > max_g_cost {
                    continue;
                }
                if ng + 1e-6 < best_g[nidx] {
                    best_g[nidx] = ng;
                    came[nidx] = cur.idx;
                    pq.push(Node { f: ng + oct_h(nbx, nby, gx, gy), g: ng, idx: nidx as u32, pdir: di as i8 });
                }
            }
        }
        if !found {
            return None;
        }
        let mut path: Vec<(i32, i32)> = Vec::new();
        let mut node = g_idx as u32;
        while node != s_idx as u32 {
            let nu = node as usize;
            path.push(((nu / ny_u) as i32, (nu % ny_u) as i32));
            node = came[nu];
            if node == u32::MAX {
                return None;
            }
        }
        path.push((sx, sy));
        path.reverse();
        Some(path)
    }

    /// SPAN form of add_blocked_vias_batch (shape: N x 3: gx, y_lo, y_hi).
    pub fn add_blocked_via_spans_batch(&mut self, spans: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = spans.as_array();
        if arr.nrows() == 0 {
            return;
        }
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 3 {
                self.blocked_vias.add_spans_slice(sl);
                return;
            }
        }
        for row in arr.rows() {
            if row[2] >= row[1] {
                self.blocked_vias.add_span(row[0], row[1], row[2]);
            }
        }
    }

    /// Stamp `(gx, gy, spans_nx3_i32)` relative span groups on `layer` directly
    /// without allocating shifted NumPy arrays or concatenating in Python.
    pub fn add_offset_span_groups(
        &mut self,
        groups: Vec<(i32, i32, PyReadonlyArray2<i32>)>,
        layer: usize,
    ) -> PyResult<()> {
        if layer >= self.num_layers || groups.is_empty() {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
            return Ok(());
        }
        let mut min_x = i64::MAX;
        let mut min_y = i64::MAX;
        let mut max_x = i64::MIN;
        let mut max_y = i64::MIN;
        let mut check_span = |ox: i32, oy: i32, c0: i32, c1: i32, c2: i32| -> PyResult<()> {
            if c2 < c1 {
                return Ok(());
            }
            let gx = (ox as i64) + (c0 as i64);
            let lo = (oy as i64) + (c1 as i64);
            let hi = (oy as i64) + (c2 as i64);
            if gx < (i32::MIN as i64)
                || gx > (i32::MAX as i64)
                || lo < (i32::MIN as i64)
                || lo > (i32::MAX as i64)
                || hi < (i32::MIN as i64)
                || hi > (i32::MAX as i64)
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "add_offset_span_groups: shifted coordinate overflows i32",
                ));
            }
            if gx < min_x { min_x = gx; }
            if gx > max_x { max_x = gx; }
            if lo < min_y { min_y = lo; }
            if hi > max_y { max_y = hi; }
            Ok(())
        };
        for (ox, oy, sp) in &groups {
            let arr = sp.as_array();
            if arr.nrows() == 0 {
                continue;
            }
            if arr.ncols() != 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "add_offset_span_groups: expected span array with 3 columns",
                ));
            }
            if let Some(sl) = arr.as_slice() {
                for c in sl.chunks_exact(3) {
                    check_span(*ox, *oy, c[0], c[1], c[2])?;
                }
            } else {
                for row in arr.rows() {
                    check_span(*ox, *oy, row[0], row[1], row[2])?;
                }
            }
        }
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if min_x > max_x {
            return Ok(());
        }
        self.blocked_bitmap
            .ensure_bounds(min_x as i32, min_y as i32, max_x as i32, max_y as i32);
        let bm = &mut self.blocked_bitmap;
        let bm_min_x = bm.min_x;
        let bm_min_y = bm.min_y;
        let bm_w = bm.width as u32;
        let bm_h = bm.height as u32;
        let bm_rw = bm.row_words;
        let bm_wpl = bm.words_per_layer;
        let has_dense = bm_w > 0 && bm_h > 0;
        let bc = &mut self.blocked_cells[layer];
        for (ox, oy, sp) in &groups {
            let arr = sp.as_array();
            if arr.nrows() == 0 {
                continue;
            }
            if let Some(sl) = arr.as_slice() {
                for c in sl.chunks_exact(3) {
                    if c[2] < c[1] {
                        continue;
                    }
                    let gx = ((*ox as i64) + (c[0] as i64)) as i32;
                    let lo = ((*oy as i64) + (c[1] as i64)) as i32;
                    let hi = ((*oy as i64) + (c[2] as i64)) as i32;
                    let dx = gx.wrapping_sub(bm_min_x) as u32;
                    let dlo = lo.wrapping_sub(bm_min_y) as u32;
                    let dhi = hi.wrapping_sub(bm_min_y) as u32;
                    if has_dense && dx < bm_w && dlo < bm_h && dhi < bm_h {
                        let col_base = layer * bm_wpl + ((dx as usize) >> 6);
                        let bit = 1u64 << (dx & 63);
                        let bits = bm.bits.as_mut_slice();
                        bc.add_span_notify(gx, lo, hi, |gy| {
                            let dy = gy.wrapping_sub(bm_min_y) as usize;
                            bits[col_base + dy * bm_rw] |= bit;
                        });
                    } else {
                        bc.add_span_notify(gx, lo, hi, |gy| {
                            bm.set_fast(gx, gy, layer);
                        });
                    }
                }
            } else {
                for row in arr.rows() {
                    if row[2] < row[1] {
                        continue;
                    }
                    let gx = ((*ox as i64) + (row[0] as i64)) as i32;
                    let lo = ((*oy as i64) + (row[1] as i64)) as i32;
                    let hi = ((*oy as i64) + (row[2] as i64)) as i32;
                    bc.add_span_notify(gx, lo, hi, |gy| {
                        bm.set_fast(gx, gy, layer);
                    });
                }
            }
        }
        Ok(())
    }

    /// Stamp `(gx, gy, spans_nx3_i32)` relative via span groups directly.
    pub fn add_via_offset_span_groups(
        &mut self,
        groups: Vec<(i32, i32, PyReadonlyArray2<i32>)>,
    ) -> PyResult<()> {
        let check_span = |ox: i32, oy: i32, c0: i32, c1: i32, c2: i32| -> PyResult<()> {
            if c2 < c1 {
                return Ok(());
            }
            let gx = (ox as i64) + (c0 as i64);
            let lo = (oy as i64) + (c1 as i64);
            let hi = (oy as i64) + (c2 as i64);
            if gx < (i32::MIN as i64)
                || gx > (i32::MAX as i64)
                || lo < (i32::MIN as i64)
                || lo > (i32::MAX as i64)
                || hi < (i32::MIN as i64)
                || hi > (i32::MAX as i64)
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "add_via_offset_span_groups: shifted coordinate overflows i32",
                ));
            }
            Ok(())
        };
        for (ox, oy, sp) in &groups {
            let arr = sp.as_array();
            if arr.nrows() == 0 {
                continue;
            }
            if arr.ncols() != 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "add_via_offset_span_groups: expected span array with 3 columns",
                ));
            }
            if let Some(sl) = arr.as_slice() {
                for c in sl.chunks_exact(3) {
                    check_span(*ox, *oy, c[0], c[1], c[2])?;
                }
            } else {
                for row in arr.rows() {
                    check_span(*ox, *oy, row[0], row[1], row[2])?;
                }
            }
        }
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let mut via_cache = TileColCache::new();
        for (ox, oy, sp) in &groups {
            let arr = sp.as_array();
            if arr.nrows() == 0 {
                continue;
            }
            if let Some(sl) = arr.as_slice() {
                for c in sl.chunks_exact(3) {
                    if c[2] >= c[1] {
                        self.blocked_vias.add_span_cached(
                            &mut via_cache,
                            ((*ox as i64) + (c[0] as i64)) as i32,
                            ((*oy as i64) + (c[1] as i64)) as i32,
                            ((*oy as i64) + (c[2] as i64)) as i32,
                        );
                    }
                }
            } else {
                for row in arr.rows() {
                    if row[2] >= row[1] {
                        self.blocked_vias.add_span_cached(
                            &mut via_cache,
                            ((*ox as i64) + (row[0] as i64)) as i32,
                            ((*oy as i64) + (row[1] as i64)) as i32,
                            ((*oy as i64) + (row[2] as i64)) as i32,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Direct Rust stamping of `pcb_data.segments` for `build_base_obstacle_map`:
    /// computes exact capsule spans inline in Rust and stamps straight into
    /// `blocked_cells` + `blocked_bitmap` and `blocked_vias`, zero NumPy allocations.
    /// Graphic segments with a non-empty `owner_ref` are returned in `skipped_indices`
    /// so Python handles `#908` own-pad lifts identically.
    /// Atomic: pre-validates ALL segment & via capsule boxes before writing a single cell.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (segs, excluded_nets, layer_names, reserve_widths, track_widths, fallback_track_width, base_clearance, effective_clearance, layer_clearances, net_clearances, track_clearances, extra_clearance, via_size, grid_step, tie_eps, has_own_pad_nets=false, clip_bbox=None, via_rung=0))]
    pub fn stamp_segments_direct(
        &mut self,
        py: Python<'_>,
        segs: &Bound<'_, pyo3::types::PyAny>,
        excluded_nets: Vec<i64>,
        layer_names: Vec<String>,
        reserve_widths: Vec<f64>,
        track_widths: Vec<f64>,
        fallback_track_width: f64,
        base_clearance: f64,
        effective_clearance: f64,
        layer_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        net_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        track_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        extra_clearance: f64,
        via_size: f64,
        grid_step: f64,
        tie_eps: f64,
        has_own_pad_nets: bool,
        clip_bbox: Option<(i32, i32, i32, i32)>,
        via_rung: usize,
    ) -> PyResult<Vec<usize>> {
        self.stamp_segments_direct_impl(
            py, segs, excluded_nets, layer_names, reserve_widths, track_widths,
            fallback_track_width, base_clearance, effective_clearance,
            layer_clearances, net_clearances, track_clearances, extra_clearance,
            via_size, grid_step, tie_eps, has_own_pad_nets, false, clip_bbox, false, via_rung,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (segs, excluded_nets, layer_names, reserve_widths, track_widths, fallback_track_width, base_clearance, effective_clearance, layer_clearances, net_clearances, track_clearances, extra_clearance, via_size, grid_step, tie_eps, has_own_pad_nets=false, clip_bbox=None, via_rung=0))]
    pub fn unstamp_segments_direct(
        &mut self,
        py: Python<'_>,
        segs: &Bound<'_, pyo3::types::PyAny>,
        excluded_nets: Vec<i64>,
        layer_names: Vec<String>,
        reserve_widths: Vec<f64>,
        track_widths: Vec<f64>,
        fallback_track_width: f64,
        base_clearance: f64,
        effective_clearance: f64,
        layer_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        net_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        track_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        extra_clearance: f64,
        via_size: f64,
        grid_step: f64,
        tie_eps: f64,
        has_own_pad_nets: bool,
        clip_bbox: Option<(i32, i32, i32, i32)>,
        via_rung: usize,
    ) -> PyResult<Vec<usize>> {
        self.stamp_segments_direct_impl(
            py, segs, excluded_nets, layer_names, reserve_widths, track_widths,
            fallback_track_width, base_clearance, effective_clearance,
            layer_clearances, net_clearances, track_clearances, extra_clearance,
            via_size, grid_step, tie_eps, has_own_pad_nets, false, clip_bbox, true, via_rung,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (segs, excluded_nets, layer_names, reserve_widths, track_widths, fallback_track_width, base_clearance, effective_clearance, layer_clearances, net_clearances, track_clearances, extra_clearance, via_size, grid_step, tie_eps, has_own_pad_nets=false, clip_bbox=None, via_rung=0))]
    pub fn stamp_segments_via_only_direct(
        &mut self,
        py: Python<'_>,
        segs: &Bound<'_, pyo3::types::PyAny>,
        excluded_nets: Vec<i64>,
        layer_names: Vec<String>,
        reserve_widths: Vec<f64>,
        track_widths: Vec<f64>,
        fallback_track_width: f64,
        base_clearance: f64,
        effective_clearance: f64,
        layer_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        net_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        track_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        extra_clearance: f64,
        via_size: f64,
        grid_step: f64,
        tie_eps: f64,
        has_own_pad_nets: bool,
        clip_bbox: Option<(i32, i32, i32, i32)>,
        via_rung: usize,
    ) -> PyResult<Vec<usize>> {
        self.stamp_segments_direct_impl(
            py, segs, excluded_nets, layer_names, reserve_widths, track_widths,
            fallback_track_width, base_clearance, effective_clearance,
            layer_clearances, net_clearances, track_clearances, extra_clearance,
            via_size, grid_step, tie_eps, has_own_pad_nets, true, clip_bbox, false, via_rung,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (segs, excluded_nets, layer_names, reserve_widths, track_widths, fallback_track_width, base_clearance, effective_clearance, layer_clearances, net_clearances, track_clearances, extra_clearance, via_size, grid_step, tie_eps, has_own_pad_nets=false, clip_bbox=None, via_rung=0))]
    pub fn unstamp_segments_via_only_direct(
        &mut self,
        py: Python<'_>,
        segs: &Bound<'_, pyo3::types::PyAny>,
        excluded_nets: Vec<i64>,
        layer_names: Vec<String>,
        reserve_widths: Vec<f64>,
        track_widths: Vec<f64>,
        fallback_track_width: f64,
        base_clearance: f64,
        effective_clearance: f64,
        layer_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        net_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        track_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        extra_clearance: f64,
        via_size: f64,
        grid_step: f64,
        tie_eps: f64,
        has_own_pad_nets: bool,
        clip_bbox: Option<(i32, i32, i32, i32)>,
        via_rung: usize,
    ) -> PyResult<Vec<usize>> {
        self.stamp_segments_direct_impl(
            py, segs, excluded_nets, layer_names, reserve_widths, track_widths,
            fallback_track_width, base_clearance, effective_clearance,
            layer_clearances, net_clearances, track_clearances, extra_clearance,
            via_size, grid_step, tie_eps, has_own_pad_nets, true, clip_bbox, true, via_rung,
        )
    }

    /// Direct Rust stamping of through-hole vias for `build_base_obstacle_map`,
    /// matching `_add_via_obstacle` bit-for-bit (`circle_offsets(ceil(r), r*r)`).
    /// Returns indices of any blind/buried vias (or all vias if `routing_layers`
    /// doesn't cover every map layer) for Python fallback.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (vias, excluded_nets, routing_layers, default_via_size, reserve_widths, base_clearance, effective_clearance, layer_clearances, net_clearances, max_layer_clearance, extra_clearance, diagonal_margin, grid_step, clip_bbox=None, via_rung=0))]
    pub fn stamp_vias_direct(
        &mut self,
        py: Python<'_>,
        vias: &Bound<'_, pyo3::types::PyAny>,
        excluded_nets: Vec<i64>,
        routing_layers: Vec<String>,
        default_via_size: f64,
        reserve_widths: Vec<f64>,
        base_clearance: f64,
        effective_clearance: f64,
        layer_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        net_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        max_layer_clearance: Option<f64>,
        extra_clearance: f64,
        diagonal_margin: f64,
        grid_step: f64,
        clip_bbox: Option<(i32, i32, i32, i32)>,
        via_rung: usize,
    ) -> PyResult<Vec<usize>> {
        self.stamp_vias_direct_impl(
            py, vias, excluded_nets, routing_layers, default_via_size,
            reserve_widths, base_clearance, effective_clearance,
            layer_clearances, net_clearances, max_layer_clearance,
            extra_clearance, diagonal_margin, grid_step, false, clip_bbox, false, via_rung,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (vias, excluded_nets, routing_layers, default_via_size, reserve_widths, base_clearance, effective_clearance, layer_clearances, net_clearances, max_layer_clearance, extra_clearance, diagonal_margin, grid_step, clip_bbox=None, via_rung=0))]
    pub fn unstamp_vias_direct(
        &mut self,
        py: Python<'_>,
        vias: &Bound<'_, pyo3::types::PyAny>,
        excluded_nets: Vec<i64>,
        routing_layers: Vec<String>,
        default_via_size: f64,
        reserve_widths: Vec<f64>,
        base_clearance: f64,
        effective_clearance: f64,
        layer_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        net_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        max_layer_clearance: Option<f64>,
        extra_clearance: f64,
        diagonal_margin: f64,
        grid_step: f64,
        clip_bbox: Option<(i32, i32, i32, i32)>,
        via_rung: usize,
    ) -> PyResult<Vec<usize>> {
        self.stamp_vias_direct_impl(
            py, vias, excluded_nets, routing_layers, default_via_size,
            reserve_widths, base_clearance, effective_clearance,
            layer_clearances, net_clearances, max_layer_clearance,
            extra_clearance, diagonal_margin, grid_step, false, clip_bbox, true, via_rung,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (vias, excluded_nets, routing_layers, default_via_size, reserve_widths, base_clearance, effective_clearance, layer_clearances, net_clearances, max_layer_clearance, extra_clearance, diagonal_margin, grid_step, clip_bbox=None, via_rung=0))]
    pub fn stamp_vias_via_only_direct(
        &mut self,
        py: Python<'_>,
        vias: &Bound<'_, pyo3::types::PyAny>,
        excluded_nets: Vec<i64>,
        routing_layers: Vec<String>,
        default_via_size: f64,
        reserve_widths: Vec<f64>,
        base_clearance: f64,
        effective_clearance: f64,
        layer_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        net_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        max_layer_clearance: Option<f64>,
        extra_clearance: f64,
        diagonal_margin: f64,
        grid_step: f64,
        clip_bbox: Option<(i32, i32, i32, i32)>,
        via_rung: usize,
    ) -> PyResult<Vec<usize>> {
        self.stamp_vias_direct_impl(
            py, vias, excluded_nets, routing_layers, default_via_size,
            reserve_widths, base_clearance, effective_clearance,
            layer_clearances, net_clearances, max_layer_clearance,
            extra_clearance, diagonal_margin, grid_step, true, clip_bbox, false, via_rung,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (vias, excluded_nets, routing_layers, default_via_size, reserve_widths, base_clearance, effective_clearance, layer_clearances, net_clearances, max_layer_clearance, extra_clearance, diagonal_margin, grid_step, clip_bbox=None, via_rung=0))]
    pub fn unstamp_vias_via_only_direct(
        &mut self,
        py: Python<'_>,
        vias: &Bound<'_, pyo3::types::PyAny>,
        excluded_nets: Vec<i64>,
        routing_layers: Vec<String>,
        default_via_size: f64,
        reserve_widths: Vec<f64>,
        base_clearance: f64,
        effective_clearance: f64,
        layer_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        net_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        max_layer_clearance: Option<f64>,
        extra_clearance: f64,
        diagonal_margin: f64,
        grid_step: f64,
        clip_bbox: Option<(i32, i32, i32, i32)>,
        via_rung: usize,
    ) -> PyResult<Vec<usize>> {
        self.stamp_vias_direct_impl(
            py, vias, excluded_nets, routing_layers, default_via_size,
            reserve_widths, base_clearance, effective_clearance,
            layer_clearances, net_clearances, max_layer_clearance,
            extra_clearance, diagonal_margin, grid_step, true, clip_bbox, true, via_rung,
        )
    }



    /// Exact Rust rectangular board-edge static keep-out stamper matching
    /// `obstacle_map._add_rectangular_edge_obstacles` bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (gmin_x, gmin_y, gmax_x, gmax_y, track_expand, via_expand, edge_expand, layer_exempt=None))]
    pub fn stamp_rect_edge_band(
        &mut self,
        gmin_x: i32,
        gmin_y: i32,
        gmax_x: i32,
        gmax_y: i32,
        track_expand: i32,
        via_expand: i32,
        edge_expand: i32,
        layer_exempt: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<()> {
        let num_layers = self.num_layers;
        let check_i32 = |v: i64| -> PyResult<i32> {
            if v < (i32::MIN as i64) || v > (i32::MAX as i64) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "stamp_rect_edge_band: coordinate overflows i32",
                ));
            }
            Ok(v as i32)
        };
        let grid_margin = (edge_expand as i64) + 5;
        let min_x = check_i32((gmin_x as i64) - grid_margin)?;
        let max_x = check_i32((gmax_x as i64) + grid_margin)?;
        let min_y = check_i32((gmin_y as i64) - grid_margin)?;
        let max_y = check_i32((gmax_y as i64) + grid_margin)?;

        let lx_t_hi = check_i32(((gmin_x as i64) + (track_expand as i64)).min((gmin_x as i64) + (edge_expand as i64)))?;
        let lx_v_hi = check_i32(((gmin_x as i64) + (via_expand as i64) - 1).min((gmin_x as i64) + (edge_expand as i64)))?;
        let rx_t_lo = check_i32(((gmax_x as i64) - (track_expand as i64)).max((gmax_x as i64) - (edge_expand as i64)))?;
        let rx_v_lo = check_i32(((gmax_x as i64) - (via_expand as i64) + 1).max((gmax_x as i64) - (edge_expand as i64)))?;
        let mx0 = check_i32((gmin_x as i64) + (track_expand as i64) + 1)?;
        let mx1 = check_i32((gmax_x as i64) - (track_expand as i64) - 1)?;
        let ty_t_hi = check_i32(((gmin_y as i64) + (track_expand as i64)).min((gmin_y as i64) + (edge_expand as i64)))?;
        let ty_v_hi = check_i32(((gmin_y as i64) + (via_expand as i64) - 1).min((gmin_y as i64) + (edge_expand as i64)))?;
        let by_t_lo = check_i32(((gmax_y as i64) - (track_expand as i64)).max((gmax_y as i64) - (edge_expand as i64)))?;
        let by_v_lo = check_i32(((gmax_y as i64) - (via_expand as i64) + 1).max((gmax_y as i64) - (edge_expand as i64)))?;

        let mut ex_sets: Vec<FxHashSet<i64>> = vec![FxHashSet::default(); num_layers];
        let mut ex_rows: Vec<FxHashSet<i32>> = vec![FxHashSet::default(); num_layers];
        let mut any_ex = false;
        if let Some(d) = layer_exempt {
            for (k, v) in d.iter() {
                let li: usize = k.extract()?;
                if li < num_layers {
                    for it in v.try_iter()? {
                        let packed: i64 = it?.extract()?;
                        ex_sets[li].insert(packed);
                        ex_rows[li].insert((packed as u32) as i32);
                        any_ex = true;
                    }
                }
            }
        }

        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let sb = Arc::make_mut(&mut self.static_blocked_bitmap);
        sb.ensure_bounds(min_x, min_y, max_x, max_y);
        let sv = Arc::make_mut(&mut self.static_via_bitmap);
        sv.ensure_bounds(min_x, min_y, max_x, max_y);

        let mut stamp_rect = |x0: i32, x1: i32, y0: i32, y1: i32, do_track: bool, do_via: bool| {
            if x0 > x1 || y0 > y1 {
                return;
            }
            let x0_64 = x0 as i64;
            let x1_64 = x1 as i64;
            let y0_64 = y0 as i64;
            let y1_64 = y1 as i64;
            if do_track {
                if !any_ex {
                    for li in 0..num_layers {
                        for gy64 in y0_64..=y1_64 {
                            sb.set_row_range(x0, x1, gy64 as i32, li);
                        }
                    }
                } else {
                    for li in 0..num_layers {
                        let ex_s = &ex_sets[li];
                        if ex_s.is_empty() {
                            for gy64 in y0_64..=y1_64 {
                                sb.set_row_range(x0, x1, gy64 as i32, li);
                            }
                        } else {
                            let ex_r = &ex_rows[li];
                            for gy64 in y0_64..=y1_64 {
                                let gy = gy64 as i32;
                                if !ex_r.contains(&gy) {
                                    sb.set_row_range(x0, x1, gy, li);
                                    continue;
                                }
                                let y_lo = (gy as i64) & 0xFFFF_FFFF;
                                for gx64 in x0_64..=x1_64 {
                                    let gx = gx64 as i32;
                                    let key = ((gx as i64) << 32) + y_lo;
                                    if !ex_s.contains(&key) {
                                        sb.set_fast(gx, gy, li);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if do_via {
                for gy64 in y0_64..=y1_64 {
                    sv.set_row_range(x0, x1, gy64 as i32, 0);
                }
            }
        };

        // Left band: x in [min_x, gmin_x + edge_expand], y in [min_y, max_y]
        stamp_rect(min_x, lx_t_hi, min_y, max_y, true, false);
        stamp_rect(min_x, lx_v_hi, min_y, max_y, false, true);

        // Right band: x in [gmax_x - edge_expand, max_x], y in [min_y, max_y]
        stamp_rect(rx_t_lo, max_x, min_y, max_y, true, false);
        stamp_rect(rx_v_lo, max_x, min_y, max_y, false, true);

        // Middle x band: [gmin_x + edge_expand + 1, gmax_x - edge_expand - 1]
        if mx0 <= mx1 {
            stamp_rect(mx0, mx1, min_y, ty_t_hi, true, false);
            stamp_rect(mx0, mx1, min_y, ty_v_hi, false, true);

            stamp_rect(mx0, mx1, by_t_lo, max_y, true, false);
            stamp_rect(mx0, mx1, by_v_lo, max_y, false, true);
        }
        Ok(())
    }

    /// Exact Rust polygon board-edge static keep-out stamper matching
    /// `obstacle_map._add_polygon_edge_obstacles` bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rings, grid_step, track_edge_clearance, via_edge_clearance, gmin_x, gmin_y, gmax_x, gmax_y, track_expand, via_expand, layer_exempt=None))]
    pub fn stamp_polygon_edge_band(
        &mut self,
        rings: Vec<Vec<(f64, f64)>>,
        grid_step: f64,
        track_edge_clearance: f64,
        via_edge_clearance: f64,
        gmin_x: i32,
        gmin_y: i32,
        gmax_x: i32,
        gmax_y: i32,
        track_expand: i32,
        via_expand: i32,
        layer_exempt: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<()> {
        if !(grid_step.is_finite()
            && grid_step > 0.0
            && (1.0 / grid_step).is_finite()
            && track_edge_clearance.is_finite()
            && via_edge_clearance.is_finite())
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "stamp_polygon_edge_band: non-finite scalar parameter or grid_step <= 0",
            ));
        }
        let grid_margin = (track_expand.max(via_expand) as i64).max(0) + 5;
        let gx_lo64 = (gmin_x as i64) - grid_margin;
        let gx_hi64 = (gmax_x as i64) + grid_margin;
        let gy_lo64 = (gmin_y as i64) - grid_margin;
        let gy_hi64 = (gmax_y as i64) + grid_margin;
        if gx_lo64 < (i32::MIN as i64)
            || gx_hi64 > (i32::MAX as i64)
            || gy_lo64 < (i32::MIN as i64)
            || gy_hi64 > (i32::MAX as i64)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "stamp_polygon_edge_band: grid bounds overflow i32",
            ));
        }
        if gx_hi64 < gx_lo64 || gy_hi64 < gy_lo64 || rings.is_empty() {
            return Ok(());
        }
        let nx64 = gx_hi64 - gx_lo64 + 1;
        if nx64 <= 0 || nx64 > 2_000_000 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "stamp_polygon_edge_band: row width exceeds allowed bound",
            ));
        }
        let nx = nx64 as usize;
        let gx_lo = gx_lo64 as i32;
        let gx_hi = gx_hi64 as i32;
        let gy_lo = gy_lo64 as i32;
        let gy_hi = gy_hi64 as i32;
        let num_layers = self.num_layers;

        let mut ex_sets: Vec<FxHashSet<i64>> = vec![FxHashSet::default(); num_layers];
        let mut any_ex = false;
        if let Some(d) = layer_exempt {
            for (k, v) in d.iter() {
                let li: usize = k.extract()?;
                if li < num_layers {
                    for it in v.try_iter()? {
                        let packed: i64 = it?.extract()?;
                        ex_sets[li].insert(packed);
                        any_ex = true;
                    }
                }
            }
        }

        // Build per-ring edges and flat edge list with y-bounds for fast per-row scan
        struct Edge {
            x1: f64,
            y1: f64,
            x2: f64,
            y2: f64,
            dx: f64,
            dy: f64,
            len_sq: f64,
            min_x: f64,
            max_x: f64,
            min_y: f64,
            max_y: f64,
        }
        let inv_step = 1.0 / grid_step;
        let dist_thr = track_edge_clearance.max(via_edge_clearance) + grid_step;
        if !dist_thr.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "stamp_polygon_edge_band: clearance threshold overflows f64",
            ));
        }
        let mut ring_edges: Vec<Vec<Edge>> = Vec::with_capacity(rings.len());
        let mut all_edges: Vec<Edge> = Vec::new();
        for ring in &rings {
            let m = ring.len();
            if m < 3 {
                continue;
            }
            let mut re = Vec::with_capacity(m);
            for i in 0..m {
                let (x1, y1) = ring[i];
                let (x2, y2) = ring[(i + 1) % m];
                if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()) {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "stamp_polygon_edge_band: non-finite ring vertex",
                    ));
                }
                let dx = x2 - x1;
                let dy = y2 - y1;
                let len_sq = dx * dx + dy * dy;
                let min_x = x1.min(x2);
                let max_x = x1.max(x2);
                let min_y = y1.min(y2);
                let max_y = y1.max(y2);
                if !(len_sq.is_finite()
                    && ((min_x - dist_thr) * inv_step).is_finite()
                    && ((max_x + dist_thr) * inv_step).is_finite()
                    && (min_y - dist_thr).is_finite()
                    && (max_y + dist_thr).is_finite())
                {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "stamp_polygon_edge_band: scaled edge endpoint overflows f64",
                    ));
                }
                let e = Edge {
                    x1, y1, x2, y2, dx, dy,
                    len_sq, min_x, max_x, min_y, max_y,
                };
                all_edges.push(Edge {
                    x1: e.x1, y1: e.y1, x2: e.x2, y2: e.y2, dx: e.dx, dy: e.dy,
                    len_sq: e.len_sq, min_x: e.min_x, max_x: e.max_x, min_y: e.min_y, max_y: e.max_y,
                });
                re.push(e);
            }
            ring_edges.push(re);
        }
        if ring_edges.is_empty() {
            return Ok(());
        }

        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let sb = Arc::make_mut(&mut self.static_blocked_bitmap);
        sb.ensure_bounds(gx_lo, gy_lo, gx_hi, gy_hi);
        let sv = Arc::make_mut(&mut self.static_via_bitmap);
        sv.ensure_bounds(gx_lo, gy_lo, gx_hi, gy_hi);

        let mut inside_row: Vec<u8> = vec![0u8; nx];
        let mut dist_sq_row: Vec<f64> = vec![f64::INFINITY; nx];
        let mut xis: Vec<f64> = Vec::with_capacity(64);
        let mut px_axis: Vec<f64> = Vec::with_capacity(nx);
        for gx64 in gx_lo64..=gx_hi64 {
            px_axis.push((gx64 as f64) * grid_step);
        }

        for gy64 in gy_lo64..=gy_hi64 {
            let gy = gy64 as i32;
            let py = (gy as f64) * grid_step;
            inside_row.fill(0);
            for re in &ring_edges {
                xis.clear();
                for e in re {
                    if (e.y1 > py) != (e.y2 > py) {
                        let safe_dy = if e.dy == 0.0 { 1.0 } else { e.dy };
                        let xi = e.dx * (py - e.y1) / safe_dy + e.x1;
                        xis.push(xi);
                    }
                }
                if xis.is_empty() {
                    continue;
                }
                xis.sort_unstable_by(|a, b| a.total_cmp(b));
                let nxi = xis.len();
                let mut k = 0usize;
                for i in 0..nx {
                    let px = px_axis[i];
                    // side='right' count of xi <= px => gt = nxi - k
                    while k < nxi && xis[k] <= px {
                        k += 1;
                    }
                    if ((nxi - k) & 1) != 0 {
                        inside_row[i] = 1;
                    }
                }
            }

            // Stamp outside cells (all layers + via)
            let mut any_inside = false;
            for i in 0..nx {
                if inside_row[i] == 0 {
                    let gx = (gx_lo64 + (i as i64)) as i32;
                    for li in 0..num_layers {
                        sb.set_fast(gx, gy, li);
                    }
                    sv.set_fast(gx, gy, 0);
                } else {
                    any_inside = true;
                }
            }
            if !any_inside {
                continue;
            }

            // Banded edge distance for inside cells on this row
            dist_sq_row.fill(f64::INFINITY);
            let mut any_near_edge = false;
            for e in &all_edges {
                if py < e.min_y - dist_thr || py > e.max_y + dist_thr {
                    continue;
                }
                let x_lo = e.min_x - dist_thr;
                let x_hi = e.max_x + dist_thr;
                let x0_f = (x_lo * inv_step).floor();
                let x1_f = (x_hi * inv_step).ceil();
                if !x0_f.is_finite() || !x1_f.is_finite() {
                    continue;
                }
                let lo_c = x0_f.clamp(gx_lo64 as f64, (gx_hi64 + 1) as f64) as i64;
                let hi_c = x1_f.clamp((gx_lo64 - 1) as f64, gx_hi64 as f64) as i64;
                let i0 = (lo_c - gx_lo64).clamp(0, nx64) as usize;
                let i1 = (hi_c - gx_lo64 + 1).clamp(0, nx64) as usize;
                if i0 >= i1 {
                    continue;
                }
                any_near_edge = true;
                let dpy = py - e.y1;
                if e.len_sq < 1e-10 {
                    let dy2 = dpy * dpy;
                    for i in i0..i1 {
                        if inside_row[i] == 0 {
                            continue;
                        }
                        let dpx = px_axis[i] - e.x1;
                        let d2 = dpx * dpx + dy2;
                        if d2 < dist_sq_row[i] {
                            dist_sq_row[i] = d2;
                        }
                    }
                } else {
                    let dpy_dy = dpy * e.dy;
                    for i in i0..i1 {
                        if inside_row[i] == 0 {
                            continue;
                        }
                        let px = px_axis[i];
                        let t = (((px - e.x1) * e.dx + dpy_dy) / e.len_sq).clamp(0.0, 1.0);
                        let cx = e.x1 + t * e.dx;
                        let cy = e.y1 + t * e.dy;
                        let ddx = px - cx;
                        let ddy = py - cy;
                        let d2 = ddx * ddx + ddy * ddy;
                        if d2 < dist_sq_row[i] {
                            dist_sq_row[i] = d2;
                        }
                    }
                }
            }
            if !any_near_edge {
                continue;
            }
            let y_lo = (gy as i64) & 0xFFFF_FFFF;
            for i in 0..nx {
                if inside_row[i] == 0 || !dist_sq_row[i].is_finite() {
                    continue;
                }
                let md = dist_sq_row[i].sqrt();
                let gx = (gx_lo64 + (i as i64)) as i32;
                if md < track_edge_clearance {
                    if !any_ex {
                        for li in 0..num_layers {
                            sb.set_fast(gx, gy, li);
                        }
                    } else {
                        let key = ((gx as i64) << 32) + y_lo;
                        for li in 0..num_layers {
                            if ex_sets[li].is_empty() || !ex_sets[li].contains(&key) {
                                sb.set_fast(gx, gy, li);
                            }
                        }
                    }
                }
                if md < via_edge_clearance {
                    sv.set_fast(gx, gy, 0);
                }
            }
        }
        Ok(())
    }

    /// SPAN form of add_static_blocked_cells_batch (shape: N x 4).
    pub fn add_static_blocked_cell_spans_batch(&mut self, spans: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = spans.as_array();
        if arr.nrows() == 0 {
            return;
        }
        let num_layers = self.num_layers;
        let sb = Arc::make_mut(&mut self.static_blocked_bitmap);
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 4 {
                let mut min_x = i32::MAX;
                let mut min_y = i32::MAX;
                let mut max_x = i32::MIN;
                let mut max_y = i32::MIN;
                for c in sl.chunks_exact(4) {
                    let layer = c[3] as usize;
                    if layer < num_layers && c[2] >= c[1] {
                        if c[0] < min_x { min_x = c[0]; }
                        if c[0] > max_x { max_x = c[0]; }
                        if c[1] < min_y { min_y = c[1]; }
                        if c[2] > max_y { max_y = c[2]; }
                    }
                }
                if min_x <= max_x {
                    sb.ensure_bounds(min_x, min_y, max_x, max_y);
                    for c in sl.chunks_exact(4) {
                        let layer = c[3] as usize;
                        if layer >= num_layers || c[2] < c[1] {
                            continue;
                        }
                        for gy in c[1]..=c[2] {
                            sb.set_fast(c[0], gy, layer);
                        }
                    }
                }
                return;
            }
        }
        for row in arr.rows() {
            let gx = row[0];
            let lo = row[1];
            let hi = row[2];
            let layer = row[3] as usize;
            if layer >= num_layers || hi < lo {
                continue;
            }
            for gy in lo..=hi {
                sb.set(gx, gy, layer);
            }
        }
    }

    /// Batch add blocked vias from numpy array (shape: N x 2, columns: gx, gy)
    pub fn add_blocked_vias_batch(&mut self, vias: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = vias.as_array();
        if arr.nrows() == 0 {
            return;
        }
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 2 {
                self.blocked_vias.add_pairs_slice(sl);
                return;
            }
        }
        for row in arr.rows() {
            self.blocked_vias.inc(row[0], row[1]);
        }
    }

    /// Wave 40B: Stamp the 4 rectangular board-edge border strips directly via
    /// `TiledRefCount::add_span` (zero NumPy meshgrid allocation).
    ///
    /// Matches `_edge_band_grid(gmin_x, gmin_y, gmax_x, gmax_y, grid_margin)` with
    /// mask `(gx < gmin_x + expand) | (gx > gmax_x - expand) | (gy < gmin_y + expand) | (gy > gmax_y - expand)`.
    /// When `layer` is `None`, stamps `blocked_vias`; when `Some(l)`, stamps `blocked_cells[l]`.
    #[pyo3(signature = (gmin_x, gmin_y, gmax_x, gmax_y, grid_margin, expand, layer=None))]
    pub fn add_blocked_border_rect(
        &mut self,
        gmin_x: i32,
        gmin_y: i32,
        gmax_x: i32,
        gmax_y: i32,
        grid_margin: i32,
        expand: i32,
        layer: Option<usize>,
    ) {
        let x0 = (gmin_x as i64) - (grid_margin as i64);
        let x1 = (gmax_x as i64) + (grid_margin as i64);
        let y0 = (gmin_y as i64) - (grid_margin as i64);
        let y1 = (gmax_y as i64) + (grid_margin as i64);
        if x0 > x1 || y0 > y1 {
            return;
        }
        // Clamp to valid i32 range
        let x0 = x0.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        let x1 = x1.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        let y0 = y0.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        let y1 = y1.clamp(i32::MIN as i64, i32::MAX as i64) as i32;

        // Inner open box (cells strictly NOT in the border mask):
        // gx in [gmin_x + expand ..= gmax_x - expand] and gy in [gmin_y + expand ..= gmax_y - expand]
        let ix0_i64 = ((gmin_x as i64) + (expand as i64)).max(x0 as i64);
        let ix1_i64 = ((gmax_x as i64) - (expand as i64)).min(x1 as i64);
        let iy0_i64 = ((gmin_y as i64) + (expand as i64)).max(y0 as i64);
        let iy1_i64 = ((gmax_y as i64) - (expand as i64)).min(y1 as i64);

        let full_box = ix0_i64 > ix1_i64 || iy0_i64 > iy1_i64;
        let ix0 = ix0_i64 as i32;
        let ix1 = ix1_i64 as i32;
        let iy0 = iy0_i64 as i32;
        let iy1 = iy1_i64 as i32;
        let has_left = !full_box && x0 < ix0;
        let has_right = !full_box && ix1 < x1;
        let has_bot = !full_box && y0 < iy0;
        let has_top = !full_box && iy1 < y1;
        if !full_box && !has_left && !has_right && !has_bot && !has_top {
            return;
        }

        match layer {
            None => {
                let target = &mut self.blocked_vias;
                if full_box {
                    for gx in x0..=x1 {
                        target.add_span(gx, y0, y1);
                    }
                } else {
                    if has_left {
                        for gx in x0..ix0 {
                            target.add_span(gx, y0, y1);
                        }
                    }
                    if has_right {
                        for gx in (ix1 + 1)..=x1 {
                            target.add_span(gx, y0, y1);
                        }
                    }
                    if has_bot || has_top {
                        for gx in ix0..=ix1 {
                            if has_bot {
                                target.add_span(gx, y0, iy0 - 1);
                            }
                            if has_top {
                                target.add_span(gx, iy1 + 1, y1);
                            }
                        }
                    }
                }
            }
            Some(l) => {
                if l >= self.num_layers {
                    self.mutation_rev = self.mutation_rev.wrapping_add(1);
                    return;
                }
                self.blocked_bitmap.ensure_bounds(x0, y0, x1, y1);
                let bm = &mut self.blocked_bitmap;
                let target = &mut self.blocked_cells[l];
                if full_box {
                    for gx in x0..=x1 {
                        target.add_span_notify(gx, y0, y1, |gy| bm.set_fast(gx, gy, l));
                    }
                } else {
                    if has_left {
                        for gx in x0..ix0 {
                            target.add_span_notify(gx, y0, y1, |gy| bm.set_fast(gx, gy, l));
                        }
                    }
                    if has_right {
                        for gx in (ix1 + 1)..=x1 {
                            target.add_span_notify(gx, y0, y1, |gy| bm.set_fast(gx, gy, l));
                        }
                    }
                    if has_bot || has_top {
                        for gx in ix0..=ix1 {
                            if has_bot {
                                target.add_span_notify(gx, y0, iy0 - 1, |gy| bm.set_fast(gx, gy, l));
                            }
                            if has_top {
                                target.add_span_notify(gx, iy1 + 1, y1, |gy| bm.set_fast(gx, gy, l));
                            }
                        }
                    }
                }
            }
        }
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
    }

    /// Wave 42A: Stamp `(S, 3)` int32 vertical spans `[gx, y_lo, y_hi]` onto a single
    /// routing layer without allocating an `(S, 4)` array or `(K, 3)` pair array.
    pub fn add_blocked_cell_spans_layer_batch(
        &mut self,
        py: Python<'_>,
        layer: usize,
        spans: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let Some(ro) = as_aligned_c_i32_2d(py, spans, "add_blocked_cell_spans_layer_batch", 3)? else {
            return Ok(());
        };
        if layer >= self.num_layers {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
            return Ok(());
        }
        let sl = ro.as_slice().map_err(|_| {
            PyValueError::new_err("add_blocked_cell_spans_layer_batch: expected contiguous int32 spans")
        })?;
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for c in sl.chunks_exact(3) {
            let gx = c[0];
            let lo = c[1];
            let hi = c[2];
            if hi < lo {
                continue;
            }
            if gx < min_x { min_x = gx; }
            if gx > max_x { max_x = gx; }
            if lo < min_y { min_y = lo; }
            if hi > max_y { max_y = hi; }
        }
        if min_x <= max_x {
            self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
            let bm = &mut self.blocked_bitmap;
            let rc = &mut self.blocked_cells[layer];
            for c in sl.chunks_exact(3) {
                let gx = c[0];
                let lo = c[1];
                let hi = c[2];
                if hi >= lo {
                    rc.add_span_notify(gx, lo, hi, |gy| {
                        bm.set_fast(gx, gy, layer);
                    });
                }
            }
        }
        Ok(())
    }

    /// Wave 42A: Bit-exact direct Rust span stamper for polygon board-edge obstacles
    /// (both via maps `layer=None` and single-layer track maps `layer=Some(l)`), with
    /// optional local-window parent fence bits (`fence_mask`: bit0=left, bit1=top/min_y,
    /// bit2=right, bit3=bottom/max_y). Eliminates full-window NumPy meshgrids, pair
    /// array allocations, and ray-casting on interior pad-tap windows.
    #[pyo3(signature = (rings, gmin_x, gmin_y, gmax_x, gmax_y, grid_margin, grid_step, edge_clearance, tie_eps, layer=None, fence_expand=0, fence_mask=0))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_blocked_border_polygon_direct(
        &mut self,
        rings: Vec<Vec<(f64, f64)>>,
        gmin_x: i32,
        gmin_y: i32,
        gmax_x: i32,
        gmax_y: i32,
        grid_margin: i32,
        grid_step: f64,
        edge_clearance: f64,
        tie_eps: f64,
        layer: Option<usize>,
        fence_expand: i32,
        fence_mask: u8,
    ) -> PyResult<()> {
        let spans = compute_board_edge_spans_core(
            &rings,
            gmin_x,
            gmin_y,
            gmax_x,
            gmax_y,
            grid_margin,
            grid_step,
            edge_clearance,
            tie_eps,
            fence_expand,
            fence_mask,
        )
        .map_err(|msg| {
            if msg.starts_with("MEMORY_LIMIT:") {
                pyo3::exceptions::PyMemoryError::new_err(msg)
            } else {
                PyValueError::new_err(msg)
            }
        })?;
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if spans.is_empty() {
            return Ok(());
        }
        match layer {
            None => {
                let target = &mut self.blocked_vias;
                for (gx, lo, hi) in spans {
                    target.add_span(gx, lo, hi);
                }
            }
            Some(l) => {
                if l >= self.num_layers {
                    return Ok(());
                }
                let mut min_x = i32::MAX;
                let mut min_y = i32::MAX;
                let mut max_x = i32::MIN;
                let mut max_y = i32::MIN;
                for &(gx, lo, hi) in &spans {
                    if gx < min_x { min_x = gx; }
                    if gx > max_x { max_x = gx; }
                    if lo < min_y { min_y = lo; }
                    if hi > max_y { max_y = hi; }
                }
                if min_x <= max_x {
                    self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
                    let bm = &mut self.blocked_bitmap;
                    let rc = &mut self.blocked_cells[l];
                    for (gx, lo, hi) in spans {
                        rc.add_span_notify(gx, lo, hi, |gy| {
                            bm.set_fast(gx, gy, l);
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// #422: Add a single PERMANENT (static) blocked cell (bitmap only, no
    /// refcount entry). Mirrors add_blocked_cell for board geometry.
    pub fn add_static_blocked_cell(&mut self, gx: i32, gy: i32, layer: usize) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if layer < self.num_layers {
            Arc::make_mut(&mut self.static_blocked_bitmap).set(gx, gy, layer);
        }
    }

    /// #422: Add a single PERMANENT (static) blocked via cell (bitmap only).
    pub fn add_static_blocked_via(&mut self, gx: i32, gy: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        Arc::make_mut(&mut self.static_via_bitmap).set(gx, gy, 0);
    }

    /// #422: Batch add PERMANENT (static) blocked cells from numpy array
    /// (shape: N x 3, columns gx, gy, layer).
    pub fn add_static_blocked_cells_batch(&mut self, cells: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = cells.as_array();
        if arr.nrows() == 0 {
            return;
        }
        let num_layers = self.num_layers;
        let sb = Arc::make_mut(&mut self.static_blocked_bitmap);
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 3 {
                let mut min_x = i32::MAX;
                let mut min_y = i32::MAX;
                let mut max_x = i32::MIN;
                let mut max_y = i32::MIN;
                for c in sl.chunks_exact(3) {
                    if (c[2] as usize) < num_layers {
                        if c[0] < min_x { min_x = c[0]; }
                        if c[1] < min_y { min_y = c[1]; }
                        if c[0] > max_x { max_x = c[0]; }
                        if c[1] > max_y { max_y = c[1]; }
                    }
                }
                if min_x <= max_x {
                    sb.ensure_bounds(min_x, min_y, max_x, max_y);
                    for c in sl.chunks_exact(3) {
                        let layer = c[2] as usize;
                        if layer < num_layers {
                            sb.set_fast(c[0], c[1], layer);
                        }
                    }
                }
                return;
            }
        }
        for row in arr.rows() {
            let layer = row[2] as usize;
            if layer < num_layers {
                sb.set(row[0], row[1], layer);
            }
        }
    }

    /// #422: Batch add PERMANENT (static) blocked via cells (shape: N x 2,
    /// columns gx, gy).
    pub fn add_static_blocked_vias_batch(&mut self, vias: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = vias.as_array();
        if arr.nrows() == 0 {
            return;
        }
        let sv = Arc::make_mut(&mut self.static_via_bitmap);
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 2 {
                let mut min_x = i32::MAX;
                let mut min_y = i32::MAX;
                let mut max_x = i32::MIN;
                let mut max_y = i32::MIN;
                for c in sl.chunks_exact(2) {
                    if c[0] < min_x { min_x = c[0]; }
                    if c[1] < min_y { min_y = c[1]; }
                    if c[0] > max_x { max_x = c[0]; }
                    if c[1] > max_y { max_y = c[1]; }
                }
                if min_x <= max_x {
                    sv.ensure_bounds(min_x, min_y, max_x, max_y);
                    for c in sl.chunks_exact(2) {
                        sv.set_fast(c[0], c[1], 0);
                    }
                }
                return;
            }
        }
        for row in arr.rows() {
            sv.set(row[0], row[1], 0);
        }
    }

    /// SPAN form of add_static_blocked_vias_batch (shape: N x 3: gx, lo, hi).
    pub fn add_static_blocked_via_spans_batch(&mut self, spans: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = spans.as_array();
        if arr.nrows() == 0 {
            return;
        }
        let sv = Arc::make_mut(&mut self.static_via_bitmap);
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 3 {
                let mut min_x = i32::MAX;
                let mut min_y = i32::MAX;
                let mut max_x = i32::MIN;
                let mut max_y = i32::MIN;
                for c in sl.chunks_exact(3) {
                    if c[2] >= c[1] {
                        if c[0] < min_x { min_x = c[0]; }
                        if c[0] > max_x { max_x = c[0]; }
                        if c[1] < min_y { min_y = c[1]; }
                        if c[2] > max_y { max_y = c[2]; }
                    }
                }
                if min_x <= max_x {
                    sv.ensure_bounds(min_x, min_y, max_x, max_y);
                    for c in sl.chunks_exact(3) {
                        if c[2] < c[1] {
                            continue;
                        }
                        for gy in c[1]..=c[2] {
                            sv.set_fast(c[0], gy, 0);
                        }
                    }
                }
                return;
            }
        }
        for row in arr.rows() {
            let gx = row[0];
            let lo = row[1];
            let hi = row[2];
            if hi < lo {
                continue;
            }
            for gy in lo..=hi {
                sv.set(gx, gy, 0);
            }
        }
    }

    /// #422: (static_blocked_cells, static_blocked_vias) population counts, for
    /// memory diagnostics only.
    pub fn get_static_stats(&self) -> (usize, usize) {
        (self.static_blocked_bitmap.population(),
         self.static_via_bitmap.population())
    }

    /// Merge blocked cells and vias from another obstacle map into this one
    /// (Adds reference counts from other map to this one)
    pub fn merge_blocked_from(&mut self, other: &GridObstacleMap) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for (layer, other_cells) in other.blocked_cells.iter().enumerate() {
            if layer < self.num_layers {
                if let Some((x0, y0, x1, y1)) = other_cells.tile_bounds() {
                    if x0 < min_x { min_x = x0; }
                    if y0 < min_y { min_y = y0; }
                    if x1 > max_x { max_x = x1; }
                    if y1 > max_y { max_y = y1; }
                }
            }
        }
        if min_x <= max_x {
            self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
        }
        for (layer, other_cells) in other.blocked_cells.iter().enumerate() {
            if layer < self.num_layers {
                let dst = &mut self.blocked_cells[layer];
                let bm = &mut self.blocked_bitmap;
                other_cells.for_each_set(|gx, gy, count| {
                    if dst.add_count(gx, gy, count) {
                        bm.set_fast(gx, gy, layer);
                    }
                });
            }
        }
        other.blocked_vias.for_each_set(|gx, gy, count| {
            self.blocked_vias.add_count(gx, gy, count);
        });
    }

    /// Subtract another map's refcounts from this one (exact inverse of
    /// `merge_blocked_from`): blocked cells, blocked vias, and via rungs.
    /// Cells whose count reaches 0 clear their `blocked_bitmap` bit; counts
    /// below what `other` holds saturate at 0.
    pub fn subtract_counts(&mut self, other: &GridObstacleMap) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        for (layer, other_cells) in other.blocked_cells.iter().enumerate() {
            if layer >= self.num_layers {
                break;
            }
            let dst = &mut self.blocked_cells[layer];
            let bm = &mut self.blocked_bitmap;
            other_cells.for_each_set(|gx, gy, count| {
                if dst.sub_count(gx, gy, count) {
                    bm.clear(gx, gy, layer);
                }
            });
        }
        other.blocked_vias.for_each_set(|gx, gy, count| {
            self.blocked_vias.sub_count(gx, gy, count);
        });
        for (i, other_rung) in other.blocked_vias_rungs.iter().enumerate() {
            if i >= self.blocked_vias_rungs.len() {
                break;
            }
            let mine = &mut self.blocked_vias_rungs[i];
            other_rung.for_each_set(|gx, gy, count| {
                mine.sub_count(gx, gy, count);
            });
        }
    }

    /// Order-independent 64-bit digest of obstacle content (refcounts, bitmaps,
    /// BGA zones, stub & effective layer proximity, allowed cells, free vias,
    /// cross-layer tracks). Independent of tile insertion or hash iteration order.
    pub fn content_digest(&self) -> u64 {
        #[inline]
        fn mix(mut z: u64) -> u64 {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }
        #[inline]
        fn item(tag: u64, key: u64, val: u64) -> u64 {
            mix(mix(mix(tag) ^ key) ^ val)
        }
        let mut h: u64 = 0;
        for (layer, cells) in self.blocked_cells.iter().enumerate() {
            let tag = 1 + (layer as u64) * 16;
            cells.for_each_set(|gx, gy, c| {
                h = h.wrapping_add(item(tag, pack_xy(gx, gy), c as u64));
            });
        }
        self.blocked_vias.for_each_set(|gx, gy, c| {
            h = h.wrapping_add(item(2, pack_xy(gx, gy), c as u64));
        });
        for (r, rung) in self.blocked_vias_rungs.iter().enumerate() {
            let tag = 3 + (r as u64) * 16;
            rung.for_each_set(|gx, gy, c| {
                h = h.wrapping_add(item(tag, pack_xy(gx, gy), c as u64));
            });
        }
        let bm = |b: &BlockedBitmap, tag: u64, h: &mut u64| {
            for layer in 0..b.num_layers {
                let ltag = tag + (layer as u64) * 16;
                if b.width > 0 && b.height > 0 {
                    let base = layer * b.words_per_layer;
                    for row in 0..(b.height as usize) {
                        let gy = b.min_y + row as i32;
                        let row_base = base + row * b.row_words;
                        for w in 0..b.row_words {
                            let mut word = b.bits[row_base + w];
                            while word != 0 {
                                let bit = word.trailing_zeros() as usize;
                                word &= word - 1;
                                let gx = b.min_x + ((w << 6) + bit) as i32;
                                *h = h.wrapping_add(item(ltag, pack_xy(gx, gy), 0));
                            }
                        }
                    }
                }
                for &k in b.overflow[layer].iter() {
                    *h = h.wrapping_add(item(ltag, k, 0));
                }
            }
        };
        bm(&self.blocked_bitmap, 4, &mut h);
        bm(&self.static_blocked_bitmap, 5, &mut h);
        bm(&self.static_via_bitmap, 6, &mut h);
        for &(a, b, c, d) in self.bga_zones.iter() {
            h = h.wrapping_add(item(
                7,
                ((a as u32 as u64) << 32) | (b as u32 as u64),
                ((c as u32 as u64) << 32) | (d as u32 as u64),
            ));
        }
        h = h.wrapping_add(item(
            8,
            self.bga_proximity_radius as u32 as u64,
            self.num_layers as u64,
        ));
        self.stub_proximity.for_each_nonzero(|gx, gy, v| {
            h = h.wrapping_add(item(9, pack_xy(gx, gy), v as u32 as u64));
        });
        if let Some(ref bga_cols) = self.bga_ball_columns {
            h = h.wrapping_add(item(95, self.bga_ball_exempt_net as u32 as u64, 1));
            bga_cols.for_each_canonical_contributor(|gx, gy, rank, owner, pl, cost| {
                let xy = pack_xy(gx, gy);
                let tag_a = 96u64.wrapping_add((rank as u64) * 2);
                let tag_b = tag_a.wrapping_add(1);
                let p1 = ((cost as u32 as u64) << 32) | (owner as u32 as u64);
                h = h.wrapping_add(item(tag_a, xy, p1));
                h = h.wrapping_add(item(tag_b, xy, pl as u64));
            });
        }
        for layer in 0..self.num_layers {
            let ltag = 10 + (layer as u64) * 16;
            let ov = &self.layer_proximity_costs[layer];
            if !self.exempt_proximity_entries.is_empty() {
                let mut merged = ov.clone();
                if let Some(bm) = self.base_layer_proximity.as_ref().and_then(|b| b.get(layer)) {
                    merged.merge_max_from(bm);
                }
                for entry in &self.exempt_proximity_entries {
                    if entry.skips_layer(layer) {
                        continue;
                    }
                    if let Some(lm) = entry.layers.get(layer) {
                        lm.for_each_nonzero(|gx, gy, v| {
                            if !entry.is_exempt(gx, gy, layer) {
                                merged.set_max(gx, gy, v);
                            }
                        });
                    }
                }
                merged.for_each_nonzero(|gx, gy, v| {
                    h = h.wrapping_add(item(ltag, pack_xy(gx, gy), v as u32 as u64));
                });
            } else if let Some(bm) = self.base_layer_proximity.as_ref().and_then(|b| b.get(layer)) {
                bm.for_each_nonzero(|gx, gy, bv| {
                    let v = bv.max(ov.get(gx, gy));
                    h = h.wrapping_add(item(ltag, pack_xy(gx, gy), v as u32 as u64));
                });
                ov.for_each_nonzero(|gx, gy, v| {
                    if bm.get(gx, gy) == 0 {
                        h = h.wrapping_add(item(ltag, pack_xy(gx, gy), v as u32 as u64));
                    }
                });
            } else {
                ov.for_each_nonzero(|gx, gy, v| {
                    h = h.wrapping_add(item(ltag, pack_xy(gx, gy), v as u32 as u64));
                });
            }
        }
        for &k in self.allowed_cells.iter() {
            h = h.wrapping_add(item(11, k, 0));
        }
        for &k in self.free_via_positions.iter() {
            h = h.wrapping_add(item(12, k, 0));
        }
        for (&k, &v) in self.cross_layer_tracks.iter() {
            h = h.wrapping_add(item(13, k, v as u64));
        }
        for (layer, st) in self.source_target_cells.iter().enumerate() {
            let ltag = 14 + (layer as u64) * 16;
            for &k in st.iter() {
                h = h.wrapping_add(item(ltag, k, 0));
            }
        }
        if self.endpoint_exempt_radius > 0 && !self.endpoint_exempt_positions.is_empty() {
            h = h.wrapping_add(item(15, self.endpoint_exempt_radius as u32 as u64, self.endpoint_exempt_positions.len() as u64));
            for &(ex, ey) in self.endpoint_exempt_positions.iter() {
                h = h.wrapping_add(item(15, pack_xy(ex, ey), 1));
            }
        }
        for (layer, af) in self.attraction_field.iter().enumerate() {
            let ltag = 16 + (layer as u64) * 16;
            af.for_each_nonzero(|gx, gy, v| {
                h = h.wrapping_add(item(ltag, pack_xy(gx, gy), v as u32 as u64));
            });
        }
        h
    }

    /// Remove blocked cells from numpy array (decrements reference count, removes entry when count reaches 0)
    pub fn remove_blocked_cells_batch(&mut self, cells: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = cells.as_array();
        if arr.nrows() == 0 {
            return;
        }
        let num_layers = self.num_layers;
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 3 {
                for c in sl.chunks_exact(3) {
                    let layer = c[2] as usize;
                    if layer < num_layers && self.blocked_cells[layer].dec(c[0], c[1]) {
                        self.blocked_bitmap.clear(c[0], c[1], layer);
                    }
                }
                return;
            }
        }
        for row in arr.rows() {
            let layer = row[2] as usize;
            if layer < num_layers && self.blocked_cells[layer].dec(row[0], row[1]) {
                self.blocked_bitmap.clear(row[0], row[1], layer);
            }
        }
    }

    /// Remove blocked vias from numpy array (decrements reference count, removes entry when count reaches 0)
    pub fn remove_blocked_vias_batch(&mut self, vias: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = vias.as_array();
        if arr.nrows() == 0 {
            return;
        }
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 2 {
                for c in sl.chunks_exact(2) {
                    self.blocked_vias.dec(c[0], c[1]);
                }
                return;
            }
        }
        for row in arr.rows() {
            self.blocked_vias.dec(row[0], row[1]);
        }
    }

    /// SPAN form of remove_blocked_cells_batch (shape: N x 4: gx, y_lo, y_hi, layer).
    pub fn remove_blocked_cell_spans_batch(&mut self, spans: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = spans.as_array();
        if arr.nrows() == 0 {
            return;
        }
        let num_layers = self.num_layers;
        let bm = &mut self.blocked_bitmap;
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 4 {
                let bm_min_x = bm.min_x;
                let bm_min_y = bm.min_y;
                let bm_w = bm.width as u32;
                let bm_h = bm.height as u32;
                let bm_rw = bm.row_words;
                let bm_wpl = bm.words_per_layer;
                let mut cache_layer: usize = usize::MAX;
                let mut cache_tx: i32 = 0;
                let mut cache_ty_base: i32 = 0;
                let mut cache_valid = false;
                let mut cache = [u32::MAX; 128];
                for c in sl.chunks_exact(4) {
                    let layer = c[3] as usize;
                    let lo = c[1];
                    let hi = c[2];
                    if layer >= num_layers || hi < lo {
                        continue;
                    }
                    let rc = &mut self.blocked_cells[layer];
                    if rc.count == 0 {
                        continue;
                    }
                    if layer != cache_layer {
                        cache_layer = layer;
                        cache_valid = false;
                    }
                    let gx = c[0];
                    let tx = gx >> REF_TILE_BITS;
                    let lx = (gx & REF_TILE_MASK) as usize;
                    let ty_lo = lo >> REF_TILE_BITS;
                    let ty_hi = hi >> REF_TILE_BITS;
                    let dx = gx.wrapping_sub(bm_min_x) as u32;
                    let dlo = lo.wrapping_sub(bm_min_y) as u32;
                    let dhi = hi.wrapping_sub(bm_min_y) as u32;
                    if dx < bm_w && dlo < bm_h && dhi < bm_h {
                        let col_base = layer * bm_wpl + ((dx as usize) >> 6);
                        let inv_bit = !(1u64 << (dx & 63));
                        let bits = bm.bits.as_mut_slice();
                        for ty in ty_lo..=ty_hi {
                            let Some(t) = rc.find_tile_with_cache(
                                &mut cache_tx, &mut cache_ty_base, &mut cache_valid, &mut cache, tx, ty, ty_lo,
                            ) else {
                                continue;
                            };
                            let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
                            let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
                            let mut clr_mask = rc.remove_tile_col_mask(t, gx, ty, lx, y0, y1);
                            if clr_mask != 0 {
                                let base_y = ty << REF_TILE_BITS;
                                if clr_mask == u16::MAX {
                                    let dy0 = base_y.wrapping_sub(bm_min_y) as usize;
                                    let mut off = col_base + dy0 * bm_rw;
                                    for _ in 0..16 {
                                        bits[off] &= inv_bit;
                                        off += bm_rw;
                                    }
                                } else {
                                    while clr_mask != 0 {
                                        let ly = clr_mask.trailing_zeros() as i32;
                                        clr_mask &= clr_mask - 1;
                                        let dy = (base_y | ly).wrapping_sub(bm_min_y) as usize;
                                        bits[col_base + dy * bm_rw] &= inv_bit;
                                    }
                                }
                            }
                        }
                    } else {
                        for ty in ty_lo..=ty_hi {
                            let Some(t) = rc.find_tile_with_cache(
                                &mut cache_tx, &mut cache_ty_base, &mut cache_valid, &mut cache, tx, ty, ty_lo,
                            ) else {
                                continue;
                            };
                            let y0 = if ty == ty_lo { (lo & REF_TILE_MASK) as usize } else { 0 };
                            let y1 = if ty == ty_hi { (hi & REF_TILE_MASK) as usize } else { 15 };
                            let mut clr_mask = rc.remove_tile_col_mask(t, gx, ty, lx, y0, y1);
                            if clr_mask != 0 {
                                let base_y = ty << REF_TILE_BITS;
                                while clr_mask != 0 {
                                    let ly = clr_mask.trailing_zeros() as i32;
                                    clr_mask &= clr_mask - 1;
                                    bm.clear(gx, base_y | ly, layer);
                                }
                            }
                        }
                    }
                }
                return;
            }
        }
        for row in arr.rows() {
            let gx = row[0];
            let lo = row[1];
            let hi = row[2];
            let layer = row[3] as usize;
            if layer >= num_layers || hi < lo {
                continue;
            }
            self.blocked_cells[layer].remove_span_notify(gx, lo, hi, |gy| {
                bm.clear(gx, gy, layer);
            });
        }
    }

    /// SPAN form of remove_blocked_vias_batch (shape: N x 3: gx, y_lo, y_hi).
    pub fn remove_blocked_via_spans_batch(&mut self, spans: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = spans.as_array();
        if arr.nrows() == 0 {
            return;
        }
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 3 {
                self.blocked_vias.remove_spans_slice(sl);
                return;
            }
        }
        for row in arr.rows() {
            if row[2] >= row[1] {
                self.blocked_vias.remove_span(row[0], row[1], row[2]);
            }
        }
    }

    /// Set stub proximity cost
    pub fn set_stub_proximity(&mut self, gx: i32, gy: i32, cost: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.stub_proximity.set_max(gx, gy, cost);
    }

    /// Batch compute and add stub proximity costs (much faster than Python iteration)
    /// stubs: Vec of (gx, gy) grid positions
    /// radius: proximity radius in grid units
    /// max_cost: maximum cost at stub center
    ///
    /// (Historically also took block_vias for the via_proximity_cost=0 ban
    /// mode; 0 now means "no extra via cost" so the ban -- and its B2
    /// refcount ledger -- is gone.)
    pub fn add_stub_proximity_costs_batch(
        &mut self,
        stubs: Vec<(i32, i32)>,
        radius: i32,
        max_cost: i32,
    ) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if stubs.is_empty() || radius <= 0 || max_cost <= 0 {
            return;
        }
        let radius_sq = (radius as i64) * (radius as i64);
        let radius_f = radius as f32;
        if radius <= 64 {
            // Wave 31A-1: Precompute row spans of the disk and stamp each stub
            // tile-by-tile (4-9 tile lookups per stub instead of ~1,600!).
            let side = (2i64 * (radius as i64) + 1) as usize;
            let mut disk_grid = vec![0i32; side * side];
            let mut row_xrange: Vec<(i32, i32)> = Vec::with_capacity(side);
            for dy in -radius..=radius {
                let dy2 = (dy as i64) * (dy as i64);
                let row_off = ((dy + radius) as usize) * side;
                let mut xmin = i32::MAX;
                let mut xmax = i32::MIN;
                for dx in -radius..=radius {
                    let dist_sq = (dx as i64) * (dx as i64) + dy2;
                    if dist_sq <= radius_sq {
                        let dist = (dist_sq as f32).sqrt();
                        let proximity = 1.0 - (dist / radius_f);
                        let cost = (proximity * max_cost as f32) as i32;
                        if cost > 0 {
                            disk_grid[row_off + ((dx + radius) as usize)] = cost;
                            if dx < xmin { xmin = dx; }
                            if dx > xmax { xmax = dx; }
                        }
                    }
                }
                row_xrange.push((xmin, xmax));
            }
            let r64 = radius as i64;
            for (gcx, gcy) in stubs {
                let cx64 = gcx as i64;
                let cy64 = gcy as i64;
                // Guard against i32 saturation near extremes (exact parity with saturating_add)
                if cx64 - r64 < (i32::MIN as i64) || cx64 + r64 > (i32::MAX as i64)
                    || cy64 - r64 < (i32::MIN as i64) || cy64 + r64 > (i32::MAX as i64)
                {
                    for (ri, &(xmin, xmax)) in row_xrange.iter().enumerate() {
                        if xmin > xmax { continue; }
                        let dy = (ri as i32) - radius;
                        let gy = gcy.saturating_add(dy);
                        let row_off = ri * side;
                        for dx in xmin..=xmax {
                            let cost = disk_grid[row_off + ((dx + radius) as usize)];
                            if cost > 0 {
                                self.stub_proximity.set_max(gcx.saturating_add(dx), gy, cost);
                            }
                        }
                    }
                    continue;
                }
                let x_lo = gcx - radius;
                let x_hi = gcx + radius;
                let y_lo = gcy - radius;
                let y_hi = gcy + radius;
                let tx0 = x_lo >> PROX_TILE_BITS;
                let tx1 = x_hi >> PROX_TILE_BITS;
                let ty0 = y_lo >> PROX_TILE_BITS;
                let ty1 = y_hi >> PROX_TILE_BITS;
                for ty in ty0..=ty1 {
                    let tile_y0 = ty << PROX_TILE_BITS;
                    let gy0 = y_lo.max(tile_y0);
                    let gy1 = y_hi.min(tile_y0 + PROX_TILE_MASK);
                    for tx in tx0..=tx1 {
                        let tile_x0 = tx << PROX_TILE_BITS;
                        let gx0 = x_lo.max(tile_x0);
                        let gx1 = x_hi.min(tile_x0 + PROX_TILE_MASK);
                        // Skip empty corner tiles before allocating a tile
                        let mut any_in_tile = false;
                        for gy in gy0..=gy1 {
                            let (xmin, xmax) = row_xrange[(gy - y_lo) as usize];
                            if xmin <= xmax {
                                let rx0 = (gcx + xmin).max(gx0);
                                let rx1 = (gcx + xmax).min(gx1);
                                if rx0 <= rx1 {
                                    any_in_tile = true;
                                    break;
                                }
                            }
                        }
                        if !any_in_tile {
                            continue;
                        }
                        let tkey = pack_xy(tx, ty);
                        let ti = self.stub_proximity.ensure_tile(tkey, tx, ty);
                        let tile = &mut self.stub_proximity.tiles[ti];
                        let mut added = 0usize;
                        for gy in gy0..=gy1 {
                            let ri = (gy - y_lo) as usize;
                            let (xmin, xmax) = row_xrange[ri];
                            if xmin > xmax {
                                continue;
                            }
                            let rx0 = (gcx + xmin).max(gx0);
                            let rx1 = (gcx + xmax).min(gx1);
                            if rx0 > rx1 {
                                continue;
                            }
                            let d_off = ri * side + ((rx0 - x_lo) as usize);
                            let t_off = (((gy & PROX_TILE_MASK) << PROX_TILE_BITS) | (rx0 & PROX_TILE_MASK)) as usize;
                            let len = (rx1 - rx0 + 1) as usize;
                            let d_sl = &disk_grid[d_off..d_off + len];
                            let t_sl = &mut tile[t_off..t_off + len];
                            for k in 0..len {
                                let cost = d_sl[k];
                                if cost <= 0 {
                                    continue;
                                }
                                let prev = t_sl[k];
                                if prev == 0 {
                                    t_sl[k] = cost;
                                    added += 1;
                                } else if cost > prev {
                                    t_sl[k] = cost;
                                }
                            }
                        }
                        self.stub_proximity.count += added;
                    }
                }
            }
        } else {
            for (gcx, gcy) in stubs {
                for dy in -radius..=radius {
                    let dy2 = (dy as i64) * (dy as i64);
                    for dx in -radius..=radius {
                        let dist_sq = (dx as i64) * (dx as i64) + dy2;
                        if dist_sq <= radius_sq {
                            let dist = (dist_sq as f32).sqrt();
                            let proximity = 1.0 - (dist / radius_f);
                            let cost = (proximity * max_cost as f32) as i32;
                            if cost > 0 {
                                self.stub_proximity.set_max(gcx.saturating_add(dx), gcy.saturating_add(dy), cost);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Sum-composition stub proximity (KICAD_PROXIMITY_SUM): each group is one
    /// SOURCE (a net's stubs, a ripped net's ghost vias) with its own
    /// (radius, max_cost) falloff. Within a group the per-cell cost is the MAX
    /// over the group's point disks (dedupe: a net's 6 connector stubs are one
    /// source, and cost stays independent of point/sampling density); across
    /// groups the per-cell costs ADD (a corridor threading 10 nets' stub
    /// fields prices 10x one net's). Adds into the existing map -- callers
    /// clear (or start from a fresh clone) before the per-route stamp
    /// sequence, exactly like the max-mode batch above.
    ///
    /// max_zone_rects ('zoned' mode): inclusive grid rectangles (BGA zones
    /// expanded by the proximity radius -- the escape fields) inside which
    /// cells compose by MAX instead of ADD: there the stacked foreign-stub
    /// fields price a net's MANDATORY approach, not an avoidable crowd.
    #[pyo3(signature = (groups, max_zone_rects=None))]
    pub fn add_stub_proximity_costs_grouped(
        &mut self,
        groups: Vec<(Vec<(i32, i32)>, i32, i32)>,
        max_zone_rects: Option<Vec<(i32, i32, i32, i32)>>,
    ) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let rects = max_zone_rects.unwrap_or_default();
        for (points, radius, max_cost) in groups {
            if radius <= 0 || points.is_empty() {
                continue;
            }
            let radius_sq = radius * radius;
            let radius_f = radius as f32;
            let mut field: FxHashMap<u64, i32> = FxHashMap::default();
            for (gcx, gcy) in points {
                for dx in -radius..=radius {
                    for dy in -radius..=radius {
                        let dist_sq = dx * dx + dy * dy;
                        if dist_sq <= radius_sq {
                            let dist = (dist_sq as f32).sqrt();
                            let proximity = 1.0 - (dist / radius_f);
                            let cost = (proximity * max_cost as f32) as i32;
                            if cost > 0 {
                                let entry = field.entry(pack_xy(gcx + dx, gcy + dy)).or_insert(0);
                                if cost > *entry {
                                    *entry = cost;
                                }
                            }
                        }
                    }
                }
            }
            for (key, cost) in field {
                let (gx, gy) = unpack_xy(key);
                let in_max_zone = !rects.is_empty() && {
                    rects.iter().any(|&(x0, y0, x1, y1)|
                        gx >= x0 && gx <= x1 && gy >= y0 && gy <= y1)
                };
                if in_max_zone {
                    self.stub_proximity.set_max(gx, gy, cost);
                } else {
                    self.stub_proximity.add_cost(gx, gy, cost);
                }
            }
        }
    }

    /// Fast bounded 8-connected BFS on layer 0 from `(start_x, start_y)` to any cell
    /// in `targets` (ignoring diagonal corner-cutting so reachability is a strict
    /// superset of legal single-layer A* paths).
    /// Returns `false` ONLY when the BFS exhausts a finite sealed component
    /// (`< max_expand` cells) containing zero target cells -- mathematically proving
    /// `route_with_frontier` on layer 0 cannot find a path.
    /// Returns `true` if any target is reached OR `max_expand` is hit (conservative).
    pub fn layer0_can_reach_any(
        &self,
        start_x: i32,
        start_y: i32,
        targets: Vec<(i32, i32, usize)>,
        max_expand: usize,
    ) -> bool {
        if self.num_layers == 0 || targets.is_empty() {
            return false;
        }
        // Multi-layer maps can escape a layer-0 ring via layer changes: stay conservative.
        if self.num_layers > 1 {
            return true;
        }
        // Stay conservative outside signed 20-bit A* key range (Codex LOW #7).
        const COORD_LIM: i32 = 1 << 19;
        if start_x.saturating_abs() >= COORD_LIM || start_y.saturating_abs() >= COORD_LIM {
            return true;
        }
        let mut target_set: FxHashSet<u64> =
            FxHashSet::with_capacity_and_hasher(targets.len(), Default::default());
        for (tx, ty, layer) in targets {
            if layer == 0 {
                if tx.saturating_abs() >= COORD_LIM || ty.saturating_abs() >= COORD_LIM {
                    return true;
                }
                target_set.insert(pack_xy(tx, ty));
            }
        }
        if target_set.is_empty() {
            return false;
        }
        let start_key = pack_xy(start_x, start_y);
        if target_set.contains(&start_key) {
            return true;
        }
        // Count the start cell toward max_expand (Codex LOW #8).
        if max_expand <= 1 {
            return true;
        }
        let cap = max_expand.min(1024);
        let mut visited: FxHashSet<u64> =
            FxHashSet::with_capacity_and_hasher(cap, Default::default());
        let mut queue: std::collections::VecDeque<(i32, i32)> =
            std::collections::VecDeque::with_capacity(cap);
        visited.insert(start_key);
        queue.push_back((start_x, start_y));
        let mut expanded: usize = 1;
        const DIRS8: [(i32, i32); 8] = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ];
        while let Some((cx, cy)) = queue.pop_front() {
            for (dx, dy) in DIRS8 {
                let Some(nx) = cx.checked_add(dx) else {
                    return true;
                };
                let Some(ny) = cy.checked_add(dy) else {
                    return true;
                };
                if nx.saturating_abs() >= COORD_LIM || ny.saturating_abs() >= COORD_LIM {
                    return true;
                }
                let key = pack_xy(nx, ny);
                if target_set.contains(&key) {
                    return true;
                }
                if visited.contains(&key) {
                    continue;
                }
                if self.is_blocked(nx, ny, 0) {
                    continue;
                }
                visited.insert(key);
                expanded += 1;
                if expanded >= max_expand {
                    return true;
                }
                queue.push_back((nx, ny));
            }
        }
        false
    }

    /// Check if cell is blocked
    #[inline]
    pub fn is_blocked(&self, gx: i32, gy: i32, layer: usize) -> bool {
        if layer >= self.num_layers {
            return true;
        }

        // Check if cell is in blocked_cells (tracks, stubs, pads from other nets).
        // S2: the per-layer bitmap caches "refcount > 0" (the refcount hashmaps
        // stay authoritative; the bitmap is written only at their transitions).
        // #422: OR the static keep-out bitmap (board edge / off-board / cutouts).
        // A statically-blocked cell behaves identically to a refcounted one --
        // same source/target override -- it is just stored as a bit, not a
        // hashmap entry, and never cleared by per-net remove/restore.
        if self.blocked_bitmap.test(gx, gy, layer)
            || self.static_blocked_bitmap.test(gx, gy, layer) {
            // Blocked by other nets' obstacles - check if it's a source/target cell.
            // source_target_cells can override blocking for exact endpoint positions
            // only; this takes precedence over BGA zone allowed_cells.
            return !self.source_target_cells[layer].contains(&pack_xy(gx, gy));
        }

        // S2 hoist: with no BGA zones nothing else can block - skip the zone scan.
        if self.bga_zones.is_empty() {
            return false;
        }

        // If in BGA zone: allowed_cells overrides the zone blocking
        // (but NOT blocking from blocked_cells which was already checked above)
        let in_bga_zone = self.bga_zones.iter().any(|(min_gx, min_gy, max_gx, max_gy)| {
            gx >= *min_gx && gx <= *max_gx && gy >= *min_gy && gy <= *max_gy
        });
        if in_bga_zone {
            // Allowed cell inside BGA zone - permit routing here
            return !self.allowed_cells.contains(&pack_xy(gx, gy));
        }

        false
    }

    /// Check if cell is blocked with extra margin (for wide tracks)
    /// Checks all cells within margin radius - if any is blocked, returns true.
    /// This is O(margin^2) so only use for wide power tracks.
    #[inline]
    pub fn is_blocked_with_margin(&self, gx: i32, gy: i32, layer: usize, margin: i32) -> bool {
        if margin <= 0 {
            return self.is_blocked(gx, gy, layer);
        }

        // Check all cells within the margin square
        // Early exit on first blocked cell found
        for dx in -margin..=margin {
            for dy in -margin..=margin {
                if self.is_blocked(gx + dx, gy + dy, layer) {
                    return true;
                }
            }
        }
        false
    }

    /// Swept-capsule clearance check for wide tracks (issues #156 / #173): true if
    /// any blocked cell centre is within Euclidean distance `r` (in grid cells) of
    /// the SEGMENT (gx1,gy1)->(gx2,gy2) -- i.e. the extra-half-width `r` of a wide
    /// track swept along this A* move.
    ///
    /// Replaces is_blocked_with_margin for wide tracks. That function tested a
    /// Chebyshev SQUARE around ONLY the destination cell, so (a) it over-covered
    /// corners and (b) it never checked the swept body of a 45deg move -- a
    /// diagonal step could slip a blocked cell sub-cell between its endpoints
    /// (the residual grazes in #173, and why #156's point-disc was a no-win:
    /// a disc at the endpoint still misses the swept segment). This checks the
    /// true point-to-segment distance with an exact Euclidean radius, covering
    /// the diagonal sweep. A degenerate segment (p1==p2, used for layer-change
    /// checks) reduces to a disc of radius `r` about the point. `r <= 0` falls
    /// back to a plain destination-cell check (base-width tracks: identical to
    /// the old is_blocked_with_margin(.., 0)).
    ///
    /// Fast path (crate 0.27.0): when there are no BGA zones and neither bitmap
    /// has overflow cells, the box is swept WORD-AT-A-TIME -- each row's covering
    /// words are loaded from both bitmaps and only SET bits are distance-checked
    /// (with the source/target override applied identically to is_blocked). This
    /// skips whole empty words instead of probing every cell, which is the
    /// dominant cost for wide power trunks (margins of 3-8 cells => 49-289
    /// probes per move). The result is byte-identical to the per-cell loop:
    /// every cell in the box is either skipped (no bit set => not blocked) or
    /// distance-checked with the same override, in the same order. When BGA
    /// zones or overflow cells are present the exact per-cell loop below runs.
    #[inline]
    pub fn segment_blocked(&self, gx1: i32, gy1: i32, gx2: i32, gy2: i32,
                           layer: usize, r: f64) -> bool {
        if !(r > 0.0) {
            return self.is_blocked(gx2, gy2, layer);
        }
        let r2 = r * r;
        let rc = r.ceil() as i32;
        let lo_x = gx1.min(gx2) - rc;
        let hi_x = gx1.max(gx2) + rc;
        let lo_y = gy1.min(gy2) - rc;
        let hi_y = gy1.max(gy2) + rc;
        let (ax, ay) = (gx1 as f64, gy1 as f64);
        let dx = (gx2 - gx1) as f64;
        let dy = (gy2 - gy1) as f64;
        let len2 = dx * dx + dy * dy;

        // Fast path: word-at-a-time sweep. Gated PER QUERY BBOX on BGA zones
        // (Codex #3.1: one distant BGA zone or overflow cell must not disable
        // the bitmap fast path across the rest of the board).
        let bga_hits_box = !self.bga_zones.is_empty() && self.bga_zones.iter().any(
            |&(min_gx, min_gy, max_gx, max_gy)| {
                hi_x >= min_gx && lo_x <= max_gx && hi_y >= min_gy && lo_y <= max_gy
            },
        );
        if !bga_hits_box {
            let st_set = &self.source_target_cells[layer];
            let has_st = !st_set.is_empty();
            for cy in lo_y..=hi_y {
                // Scan the dynamic bitmap's row-aligned words for this row.
                if let Some((row_base, dw0, dw1, dx0, dx1)) =
                    self.blocked_bitmap.row_word_range(layer, cy, lo_x, hi_x) {
                    for wi in dw0..=dw1 {
                        let mut word = self.blocked_bitmap.bits[row_base + wi];
                        word = BlockedBitmap::mask_word(word, wi, dx0, dx1);
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            word &= word - 1;
                            let cx = self.blocked_bitmap.min_x + (wi * 64 + bit) as i32;
                            if has_st && st_set.contains(&pack_xy(cx, cy)) {
                                continue;
                            }
                            let px = cx as f64;
                            let py = cy as f64;
                            let d2 = if len2 <= 0.0 {
                                let ex = px - ax;
                                let ey = py - ay;
                                ex * ex + ey * ey
                            } else {
                                let mut t = ((px - ax) * dx + (py - ay) * dy) / len2;
                                if t < 0.0 { t = 0.0; } else if t > 1.0 { t = 1.0; }
                                let ex = px - (ax + t * dx);
                                let ey = py - (ay + t * dy);
                                ex * ex + ey * ey
                            };
                            if d2 <= r2 {
                                return true;
                            }
                        }
                    }
                }
                // Scan the static bitmap's row-aligned words for this row.
                if let Some((st_row_base, sw0, sw1, sdx0, sdx1)) =
                    self.static_blocked_bitmap.row_word_range(layer, cy, lo_x, hi_x) {
                    for wi in sw0..=sw1 {
                        let mut word = self.static_blocked_bitmap.bits[st_row_base + wi];
                        word = BlockedBitmap::mask_word(word, wi, sdx0, sdx1);
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            word &= word - 1;
                            let cx = self.static_blocked_bitmap.min_x + (wi * 64 + bit) as i32;
                            if has_st && st_set.contains(&pack_xy(cx, cy)) {
                                continue;
                            }
                            let px = cx as f64;
                            let py = cy as f64;
                            let d2 = if len2 <= 0.0 {
                                let ex = px - ax;
                                let ey = py - ay;
                                ex * ex + ey * ey
                            } else {
                                let mut t = ((px - ax) * dx + (py - ay) * dy) / len2;
                                if t < 0.0 { t = 0.0; } else if t > 1.0 { t = 1.0; }
                                let ex = px - (ax + t * dx);
                                let ey = py - (ay + t * dy);
                                ex * ex + ey * ey
                            };
                            if d2 <= r2 {
                                return true;
                            }
                        }
                    }
                }
            }
            // Check any overflow cells (rare) directly against [lo_x..=hi_x, lo_y..=hi_y].
            if !self.blocked_bitmap.overflow[layer].is_empty()
                || !self.static_blocked_bitmap.overflow[layer].is_empty()
            {
                for &key in self.blocked_bitmap.overflow[layer]
                    .iter()
                    .chain(self.static_blocked_bitmap.overflow[layer].iter())
                {
                    let (cx, cy) = unpack_xy(key);
                    if cx < lo_x || cx > hi_x || cy < lo_y || cy > hi_y {
                        continue;
                    }
                    if has_st && st_set.contains(&key) {
                        continue;
                    }
                    let px = cx as f64;
                    let py = cy as f64;
                    let d2 = if len2 <= 0.0 {
                        let ex = px - ax;
                        let ey = py - ay;
                        ex * ex + ey * ey
                    } else {
                        let mut t = ((px - ax) * dx + (py - ay) * dy) / len2;
                        if t < 0.0 { t = 0.0; } else if t > 1.0 { t = 1.0; }
                        let ex = px - (ax + t * dx);
                        let ey = py - (ay + t * dy);
                        ex * ex + ey * ey
                    };
                    if d2 <= r2 {
                        return true;
                    }
                }
            }
            return false;
        }
        // Slow path: exact per-cell loop (unchanged semantics).
        for cx in lo_x..=hi_x {
            for cy in lo_y..=hi_y {
                if !self.is_blocked(cx, cy, layer) {
                    continue;
                }
                let px = cx as f64;
                let py = cy as f64;
                let d2 = if len2 <= 0.0 {
                    let ex = px - ax;
                    let ey = py - ay;
                    ex * ex + ey * ey
                } else {
                    let mut t = ((px - ax) * dx + (py - ay) * dy) / len2;
                    if t < 0.0 { t = 0.0; } else if t > 1.0 { t = 1.0; }
                    let ex = px - (ax + t * dx);
                    let ey = py - (ay + t * dy);
                    ex * ex + ey * ey
                };
                if d2 <= r2 {
                    return true;
                }
            }
        }
        false
    }

    /// Check if via is blocked
    #[inline]
    pub fn is_via_blocked(&self, gx: i32, gy: i32) -> bool {
        // O(1) tiled refcount mask + static via bitmap tests
        if self.blocked_vias.is_set(gx, gy)
            || self.static_via_bitmap.test(gx, gy, 0) {
            return true;
        }
        // Check BGA zones - vias blocked inside unless allowed
        if !self.bga_zones.is_empty() {
            let key = pack_xy(gx, gy);
            for (min_gx, min_gy, max_gx, max_gy) in &self.bga_zones {
                if gx >= *min_gx && gx <= *max_gx && gy >= *min_gy && gy <= *max_gy {
                    return !self.allowed_cells.contains(&key);
                }
            }
        }
        false
    }

    /// Fast O(area) check for whether ANY cell in `[x0..=x1] x [y0..=y1]` has
    /// `!is_via_blocked(gx, gy)`. Used by `plane_pad_tap.try_tap_pad` to skip
    /// eager `build_routing_obstacle_map` builds when no via site exists.
    pub fn has_unblocked_via_in_rect(&self, x0: i32, y0: i32, x1: i32, y1: i32) -> bool {
        if x0 > x1 || y0 > y1 {
            return false;
        }
        let w = (x1 as i64) - (x0 as i64) + 1;
        let h = (y1 as i64) - (y0 as i64) + 1;
        if w.saturating_mul(h) > 1_000_000 {
            return true;
        }
        let has_static = !self.static_via_bitmap.is_layer_empty(0);
        let has_bga = !self.bga_zones.is_empty();
        if !has_static && !has_bga {
            if self.blocked_vias.is_empty() {
                return true;
            }
            let tx0 = x0 >> REF_TILE_BITS;
            let tx1 = x1 >> REF_TILE_BITS;
            let ty0 = y0 >> REF_TILE_BITS;
            let ty1 = y1 >> REF_TILE_BITS;
            for tx in tx0..=tx1 {
                let lx0 = if tx == tx0 { (x0 & REF_TILE_MASK) as usize } else { 0 };
                let lx1 = if tx == tx1 { (x1 & REF_TILE_MASK) as usize } else { 15 };
                for ty in ty0..=ty1 {
                    let ly0 = if ty == ty0 { (y0 & REF_TILE_MASK) as usize } else { 0 };
                    let ly1 = if ty == ty1 { (y1 & REF_TILE_MASK) as usize } else { 15 };
                    let span_mask = (((1u32 << (ly1 - ly0 + 1)) - 1) << ly0) as u16;
                    match self.blocked_vias.col_mask_at(tx, ty) {
                        None => return true,
                        Some(cm) => {
                            for lx in lx0..=lx1 {
                                if (cm[lx] & span_mask) != span_mask {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            return false;
        }
        for gx in x0..=x1 {
            for gy in y0..=y1 {
                if !self.is_via_blocked(gx, gy) {
                    return true;
                }
            }
        }
        false
    }

    /// Wave 48: Exact boolean equivalent of `!open_via_cells_within_np(cx, cy, radius).is_empty()`
    /// (and `!open_via_cells_within(cx, cy, radius).is_empty()` for all `radius >= 0`).
    /// Checks Chebyshev square `[cx - radius..=cx + radius] x [cy - radius..=cy + radius]`
    /// excluding `(cx, cy)`, returning `true` on the first unblocked cell with zero allocations.
    pub fn has_unblocked_via_in_rect_excl_center(&self, cx: i32, cy: i32, radius: i32) -> bool {
        if radius <= 0 {
            return false;
        }
        let x0_i64 = (cx as i64) - (radius as i64);
        let x1_i64 = (cx as i64) + (radius as i64);
        let y0_i64 = (cy as i64) - (radius as i64);
        let y1_i64 = (cy as i64) + (radius as i64);
        let in_i32_bounds = x0_i64 >= (i32::MIN as i64)
            && x1_i64 <= (i32::MAX as i64)
            && y0_i64 >= (i32::MIN as i64)
            && y1_i64 <= (i32::MAX as i64);
        let has_static = !self.static_via_bitmap.is_layer_empty(0);
        let has_bga = !self.bga_zones.is_empty();
        if in_i32_bounds && !has_static && !has_bga {
            if self.blocked_vias.is_empty() {
                return true;
            }
            let x0 = x0_i64 as i32;
            let x1 = x1_i64 as i32;
            let y0 = y0_i64 as i32;
            let y1 = y1_i64 as i32;
            let ctx = cx >> REF_TILE_BITS;
            let cty = cy >> REF_TILE_BITS;
            let clx = (cx & REF_TILE_MASK) as usize;
            let cbit = 1u16 << ((cy & REF_TILE_MASK) as usize);
            let tx0 = x0 >> REF_TILE_BITS;
            let tx1 = x1 >> REF_TILE_BITS;
            let ty0 = y0 >> REF_TILE_BITS;
            let ty1 = y1 >> REF_TILE_BITS;
            for tx in tx0..=tx1 {
                let lx0 = if tx == tx0 { (x0 & REF_TILE_MASK) as usize } else { 0 };
                let lx1 = if tx == tx1 { (x1 & REF_TILE_MASK) as usize } else { 15 };
                for ty in ty0..=ty1 {
                    let ly0 = if ty == ty0 { (y0 & REF_TILE_MASK) as usize } else { 0 };
                    let ly1 = if ty == ty1 { (y1 & REF_TILE_MASK) as usize } else { 15 };
                    let span_mask = (((1u32 << (ly1 - ly0 + 1)) - 1) << ly0) as u16;
                    match self.blocked_vias.col_mask_at(tx, ty) {
                        None => return true, // at least one cell != (cx, cy) since radius >= 1 (3x3+)
                        Some(cm) => {
                            let is_center_tile = tx == ctx && ty == cty;
                            for lx in lx0..=lx1 {
                                let req = if is_center_tile && lx == clx {
                                    span_mask & !cbit
                                } else {
                                    span_mask
                                };
                                if (cm[lx] & req) != req {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            return false;
        }
        for dy in -radius..=radius {
            let gy = cy.wrapping_add(dy);
            for dx in -radius..=radius {
                if dx == 0 && dy == 0 {
                    continue;
                }
                if !self.is_via_blocked(cx.wrapping_add(dx), gy) {
                    return true;
                }
            }
        }
        false
    }

    /// All open (non-via-blocked) cells within Chebyshev `radius` of (cx, cy),
    /// excluding the center, returned nearest-first (by squared Euclidean
    /// distance). Lets the Python via-site search (`find_via_position`) replace
    /// its per-cell `is_via_blocked()` spiral - one batched query across the FFI
    /// boundary instead of O(radius^2) calls. (v0.16.0)
    pub fn open_via_cells_within(&self, cx: i32, cy: i32, radius: i32) -> Vec<(i32, i32)> {
        let mut cells: Vec<(i64, i32, i32)> = Vec::new();
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let gx = cx + dx;
                let gy = cy + dy;
                if !self.is_via_blocked(gx, gy) {
                    let d2 = (dx as i64) * (dx as i64) + (dy as i64) * (dy as i64);
                    cells.push((d2, gx, gy));
                }
            }
        }
        cells.sort_by_key(|c| c.0);
        cells.into_iter().map(|c| (c.1, c.2)).collect()
    }

    /// Wave 37B: Fast tile-cached open-via scan returning `(raw_open_count, (M, 2) int32 ndarray)`
    /// in exact nearest-first `(dy, dx)` tie-break order. Optionally applies `skip_disks`,
    /// `skip_rects`, and `via_bin` deduplication (when `raw_open_count > via_bin_threshold`
    /// and `via_bin > 0`) directly in Rust, eliminating Python tuple allocation, `np.asarray`,
    /// and 2D `np.unique(..., axis=0)`.
    #[pyo3(signature = (cx, cy, radius, skip_disks=None, skip_radius_sq=0, skip_rects=None, via_bin_threshold=4000, via_bin=0))]
    #[allow(clippy::too_many_arguments)]
    pub fn open_via_cells_within_np<'py>(
        &self,
        py: Python<'py>,
        cx: i32,
        cy: i32,
        radius: i32,
        skip_disks: Option<Vec<(i32, i32)>>,
        skip_radius_sq: i64,
        skip_rects: Option<Vec<(i32, i32, i32, i32)>>,
        via_bin_threshold: usize,
        via_bin: i32,
    ) -> PyResult<(usize, Bound<'py, PyArray2<i32>>)> {
        if radius <= 0 {
            let empty = numpy::ndarray::Array2::<i32>::zeros((0, 2));
            return Ok((0, empty.into_pyarray(py)));
        }
        let has_static = !self.static_via_bitmap.is_layer_empty(0);
        let has_dyn = !self.blocked_vias.is_empty();
        let has_bga = !self.bga_zones.is_empty();
        let mut cells: Vec<(i64, i32, i32)> = Vec::new();
        for dy in -radius..=radius {
            let gy = cy.wrapping_add(dy);
            let ty = gy >> REF_TILE_BITS;
            let y_bit = 1u16 << ((gy & REF_TILE_MASK) as usize);
            let dy_sq = (dy as i64) * (dy as i64);
            let mut cur_tx = i32::MIN;
            let mut cur_mask: Option<&[u16; 16]> = None;
            for dx in -radius..=radius {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let gx = cx.wrapping_add(dx);
                if has_dyn {
                    let tx = gx >> REF_TILE_BITS;
                    if tx != cur_tx {
                        cur_tx = tx;
                        cur_mask = self.blocked_vias.col_mask_at(tx, ty);
                    }
                    if let Some(cm) = cur_mask {
                        if (cm[(gx & REF_TILE_MASK) as usize] & y_bit) != 0 {
                            continue;
                        }
                    }
                }
                if has_static && self.static_via_bitmap.test(gx, gy, 0) {
                    continue;
                }
                if has_bga {
                    let mut bga_blocked = false;
                    for &(min_gx, min_gy, max_gx, max_gy) in &self.bga_zones {
                        if gx >= min_gx && gx <= max_gx && gy >= min_gy && gy <= max_gy {
                            bga_blocked = !self.allowed_cells.contains(&pack_xy(gx, gy));
                            break;
                        }
                    }
                    if bga_blocked {
                        continue;
                    }
                }
                let d2 = (dx as i64) * (dx as i64) + dy_sq;
                cells.push((d2, gx, gy));
            }
        }
        let raw_count = cells.len();
        if raw_count == 0 {
            let empty = numpy::ndarray::Array2::<i32>::zeros((0, 2));
            return Ok((0, empty.into_pyarray(py)));
        }
        cells.sort_by_key(|c| c.0);

        let disks = skip_disks.as_deref().unwrap_or(&[]);
        let rects = skip_rects.as_deref().unwrap_or(&[]);
        let do_disks = !disks.is_empty() && skip_radius_sq > 0;
        let do_rects = !rects.is_empty();
        let do_bin = via_bin > 0 && raw_count > via_bin_threshold;
        let mut seen_bins: FxHashSet<u64> = FxHashSet::default();
        let skip_r2_128 = skip_radius_sq as i128;

        let mut flat: Vec<i32> = Vec::with_capacity(if do_bin { raw_count.min(8192) * 2 } else { raw_count * 2 });
        'cell: for &(_, gx, gy) in &cells {
            if do_disks {
                let gx128 = gx as i128;
                let gy128 = gy as i128;
                for &(fx, fy) in disks {
                    let ddx = gx128 - (fx as i128);
                    let ddy = gy128 - (fy as i128);
                    if ddx * ddx + ddy * ddy <= skip_r2_128 {
                        continue 'cell;
                    }
                }
            }
            if do_rects {
                for &(mnx, mny, mxx, mxy) in rects {
                    if gx >= mnx && gx <= mxx && gy >= mny && gy <= mxy {
                        continue 'cell;
                    }
                }
            }
            if do_bin {
                let bx = gx.div_euclid(via_bin);
                let by = gy.div_euclid(via_bin);
                if !seen_bins.insert(pack_xy(bx, by)) {
                    continue 'cell;
                }
            }
            flat.push(gx);
            flat.push(gy);
        }
        let n_out = flat.len() / 2;
        let arr = numpy::ndarray::Array2::from_shape_vec((n_out, 2), flat)
            .map_err(|e| PyValueError::new_err(format!("open_via_cells_within_np shape: {e}")))?;
        Ok((raw_count, arr.into_pyarray(py)))
    }

    /// Check if position is within BGA proximity radius of any BGA zone
    #[inline]
    pub fn is_in_bga_proximity(&self, gx: i32, gy: i32) -> bool {
        if self.bga_proximity_radius <= 0 {
            return false;
        }
        for (min_gx, min_gy, max_gx, max_gy) in &self.bga_zones {
            // Expand zone by proximity radius
            let expanded_min_gx = min_gx - self.bga_proximity_radius;
            let expanded_min_gy = min_gy - self.bga_proximity_radius;
            let expanded_max_gx = max_gx + self.bga_proximity_radius;
            let expanded_max_gy = max_gy + self.bga_proximity_radius;
            if gx >= expanded_min_gx && gx <= expanded_max_gx &&
               gy >= expanded_min_gy && gy <= expanded_max_gy {
                return true;
            }
        }
        false
    }

    /// Check if position is in any proximity zone (stub or BGA)
    /// Used to determine if a route endpoint requires proximity heuristic
    #[inline]
    pub fn is_in_any_proximity_zone(&self, gx: i32, gy: i32) -> bool {
        // Check stub proximity (has non-zero cost at this position)
        if self.stub_proximity.get(gx, gy) > 0 {
            return true;
        }
        // Check BGA proximity
        self.is_in_bga_proximity(gx, gy)
    }

    /// Get stub proximity cost
    /// Returns 0 if position is within endpoint_exempt_radius of any endpoint
    #[inline]
    pub fn get_stub_proximity_cost(&self, gx: i32, gy: i32) -> i32 {
        // Lookup FIRST, exemption scan only on a nonzero hit (soft-knobs P4).
        let cost = self.stub_proximity.get(gx, gy);
        if cost == 0 {
            return 0;
        }
        self.apply_stub_exempt(gx, gy, cost)
    }

    /// Set layer-specific proximity cost (for track proximity on same layer)
    pub fn set_layer_proximity(&mut self, gx: i32, gy: i32, layer: usize, cost: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if layer < self.num_layers && cost > 0 {
            self.layer_proximity_costs[layer].set_max(gx, gy, cost);
        }
    }

    /// Batch set layer proximity costs from numpy array
    /// Array should have shape (N, 4) with columns [layer, gx, gy, cost]
    pub fn set_layer_proximity_batch(&mut self, costs: PyReadonlyArray2<i32>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        let arr = costs.as_array();
        if arr.nrows() == 0 {
            return;
        }
        let num_layers = self.num_layers;
        if let Some(sl) = arr.as_slice() {
            if arr.ncols() == 4 {
                TiledI32Map::set_max_lxyc_slice(&mut self.layer_proximity_costs, sl);
                return;
            }
        }
        for row in arr.rows() {
            let layer = row[0] as usize;
            let cost = row[3];
            if layer < num_layers && cost > 0 {
                self.layer_proximity_costs[layer].set_max(row[1], row[2], cost);
            }
        }
    }

    /// Zero-copy batch set of one or more (N, 4) [layer, gx, gy, cost] arrays
    /// directly into `self.layer_proximity_costs`, skipping any cell in `exempt_by_layer`.
    /// Eliminates `np.concatenate` and `filter_own_pad_exempt_rs` intermediate allocations.
    pub fn set_layer_proximity_batches_exempt(
        &mut self,
        batches: Vec<PyReadonlyArray2<i32>>,
        exempt_by_layer: Vec<(i32, PyReadonlyArray2<i32>)>,
    ) -> PyResult<usize> {
        if batches.is_empty() {
            return Ok(0);
        }
        let ex_layers = build_layer_exempt(&exempt_by_layer)?;
        let num_layers = self.num_layers;
        let mut stamped = 0usize;
        let mut touched = false;
        for costs in &batches {
            let arr = costs.as_array();
            if arr.nrows() == 0 {
                continue;
            }
            if arr.ncols() != 4 {
                return Err(PyValueError::new_err(
                    "set_layer_proximity_batches_exempt expects (N, 4) arrays",
                ));
            }
            touched = true;
            if let Some(sl) = arr.as_slice() {
                if ex_layers.is_empty() {
                    for c in sl.chunks_exact(4) {
                        let l = c[0];
                        let cost = c[3];
                        if l >= 0 && (l as usize) < num_layers && cost > 0 {
                            self.layer_proximity_costs[l as usize].set_max(c[1], c[2], cost);
                            stamped += 1;
                        }
                    }
                } else {
                    for c in sl.chunks_exact(4) {
                        let l = c[0];
                        let cost = c[3];
                        if l >= 0
                            && (l as usize) < num_layers
                            && cost > 0
                            && !is_cell_exempt(&ex_layers, l, c[1], c[2])
                        {
                            self.layer_proximity_costs[l as usize].set_max(c[1], c[2], cost);
                            stamped += 1;
                        }
                    }
                }
            } else {
                for row in arr.rows() {
                    let l = row[0];
                    let cost = row[3];
                    if l >= 0
                        && (l as usize) < num_layers
                        && cost > 0
                        && (ex_layers.is_empty()
                            || !is_cell_exempt(&ex_layers, l, row[1], row[2]))
                    {
                        self.layer_proximity_costs[l as usize].set_max(row[1], row[2], cost);
                        stamped += 1;
                    }
                }
            }
        }
        if touched {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
        }
        Ok(stamped)
    }

    /// Tile-level max-merge of a persistent `ProximityField` directly into
    /// `self.layer_proximity_costs`, skipping any cell in `exempt_by_layer` and
    /// any layer in `skip_layers`.
    #[pyo3(signature = (field, exempt_by_layer, skip_layers=None))]
    pub fn merge_layer_proximity_field_exempt(
        &mut self,
        field: &ProximityField,
        exempt_by_layer: Vec<(i32, PyReadonlyArray2<i32>)>,
        skip_layers: Option<Vec<usize>>,
    ) -> PyResult<usize> {
        if field.num_layers != self.num_layers {
            return Err(PyValueError::new_err(
                "ProximityField num_layers must match GridObstacleMap num_layers",
            ));
        }
        if field.is_empty() {
            return Ok(0);
        }
        let ex_layers = build_layer_exempt(&exempt_by_layer)?;
        let mut stamped = 0usize;
        for l in 0..self.num_layers {
            if skip_layers.as_ref().map_or(false, |sk| sk.contains(&l)) {
                continue;
            }
            if field.layers[l].is_empty() {
                continue;
            }
            let ex = ex_layers.iter().find(|e| e.lidx == l as i32);
            stamped += self.layer_proximity_costs[l]
                .merge_max_from_exempt(&field.layers[l], ex);
        }
        if stamped > 0 {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
        }
        Ok(stamped)
    }

    /// Attach (or clear with None) a persistent Arc-shared base ProximityField
    /// in O(1) time. Effective layer proximity cost at any cell is
    /// `max(base_cost, overlay_cost)`.
    #[pyo3(signature = (field=None))]
    pub fn set_base_proximity_field(&mut self, field: Option<&ProximityField>) -> PyResult<()> {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.set_base_proximity_field_inner(field)
            .map_err(PyValueError::new_err)
    }

    /// Attach or max-merge a persistent `ProximityField` into the base slot:
    /// O(1) `Arc::clone` when empty, O(1) no-op when already attached to the
    /// same `Arc`, or CoW tile-level max-merge when stacking a distinct field.
    pub fn merge_base_proximity_field(&mut self, field: &ProximityField) -> PyResult<()> {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.merge_base_proximity_field_inner(field)
            .map_err(PyValueError::new_err)
    }

    /// Wave 35A: Attach one or more `ProximityField`s zero-copy (O(1) Arc clone)
    /// with a shared sparse tile-bitmask of own-pad exempt cells and optional per-field
    /// `skip_layers`. Cleared automatically by `clear_layer_proximity_overlay` /
    /// `clear_layer_proximity`. Bit-exact with `merge_layer_proximity_field_exempt`.
    pub fn attach_exempt_proximity_fields(
        &mut self,
        fields: Vec<(PyRef<'_, ProximityField>, Option<Vec<usize>>)>,
        exempt_by_layer: Vec<(i32, PyReadonlyArray2<i32>)>,
    ) -> PyResult<usize> {
        if fields.is_empty() {
            return Ok(0);
        }
        // Validate all fields first (exception safety: zero mutation on error).
        for (field, _) in &fields {
            if field.num_layers > self.num_layers {
                return Err(PyValueError::new_err(
                    "ProximityField num_layers must be <= GridObstacleMap num_layers",
                ));
            }
        }
        let exempt_tiles = Arc::new(build_exempt_tile_masks(self.num_layers, &exempt_by_layer)?);
        let mut prepared: Vec<(Arc<Vec<TiledI32Map>>, u64, Vec<usize>)> =
            Vec::with_capacity(fields.len());
        let mut total_cells = 0usize;
        for (field, skip_layers) in &fields {
            if field.is_empty() {
                continue;
            }
            let mut skip_mask = 0u64;
            let mut skip_extra = Vec::new();
            if let Some(sk) = skip_layers {
                for &l in sk {
                    if l < 64 {
                        skip_mask |= 1u64 << l;
                    } else if !skip_extra.contains(&l) {
                        skip_extra.push(l);
                    }
                }
            }
            let mut active_cells = 0usize;
            for l in 0..field.num_layers {
                let skipped = if l < 64 {
                    ((skip_mask >> l) & 1) != 0
                } else {
                    skip_extra.contains(&l)
                };
                if skipped {
                    continue;
                }
                let raw_n = field.layers[l].len();
                if raw_n == 0 {
                    continue;
                }
                // M3: Subtract exempt cells in O(|exempt|) so all-exempt layers are
                // auto-skipped (matching eager merge on has_layer_proximity, return
                // count, and mutation_rev!).
                let ex_hits = exempt_tiles
                    .get(l)
                    .map_or(0, |em| count_exempt_hits_in_layer(&field.layers[l], em));
                let eff_n = raw_n.saturating_sub(ex_hits);
                if eff_n == 0 {
                    if l < 64 {
                        skip_mask |= 1u64 << l;
                    } else if !skip_extra.contains(&l) {
                        skip_extra.push(l);
                    }
                } else {
                    active_cells += eff_n;
                }
            }
            if active_cells == 0 {
                continue;
            }
            total_cells += active_cells;
            prepared.push((Arc::clone(&field.layers), skip_mask, skip_extra));
        }
        if prepared.is_empty() {
            return Ok(0);
        }
        for (layers, skip_mask, skip_extra) in prepared {
            self.exempt_proximity_entries.push(ExemptProximityEntry {
                layers,
                skip_mask,
                skip_extra,
                exempt_tiles: Arc::clone(&exempt_tiles),
            });
        }
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        Ok(total_cells)
    }

    /// Clear ONLY the per-net overlay layer proximity costs (and zero-copy exempt
    /// overlay fields), keeping any attached persistent base `ProximityField` intact.
    pub fn clear_layer_proximity_overlay(&mut self) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.exempt_proximity_entries.clear();
        for layer_map in &mut self.layer_proximity_costs {
            layer_map.clear();
        }
    }

    /// Register bare BGA ball via-column soft penalties.
    /// `balls` has shape (N, 5) int32: [gx, gy, radius_cells, pad_layer, net_id].
    /// Foreign routes on layers != pad_layer see soft cost `cost` over each ball's
    /// via-in-pad disk, steering inner-layer tracks into ball-row channels.
    pub fn set_bga_ball_columns(
        &mut self,
        py: Python<'_>,
        balls: &Bound<'_, PyAny>,
        cost: i32,
    ) -> PyResult<()> {
        let ro_opt = as_aligned_c_i32_2d(py, balls, "set_bga_ball_columns", 5)?;
        let Some(ro) = ro_opt else {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
            self.bga_ball_columns = None;
            return Ok(());
        };
        let sl = ro.as_slice().map_err(|_| {
            PyValueError::new_err("set_bga_ball_columns: expected contiguous int32 array")
        })?;
        // Pre-validate every row BEFORE mutating self.bga_ball_columns, checking
        // cost <= 0, or bumping mutation_rev.
        for row in sl.chunks_exact(5) {
            if row[2] < 0 || row[2] > 64 {
                return Err(PyValueError::new_err(format!(
                    "set_bga_ball_columns: radius_cells {} out of range [0, 64]",
                    row[2]
                )));
            }
            if row[3] < 0 || row[3] > 255 {
                return Err(PyValueError::new_err(format!(
                    "set_bga_ball_columns: pad_layer {} out of range [0, 255]",
                    row[3]
                )));
            }
        }
        if cost <= 0 {
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
            self.bga_ball_columns = None;
            return Ok(());
        }
        let mut map = TiledBgaColMap::default();
        for row in sl.chunks_exact(5) {
            let cx = row[0];
            let cy = row[1];
            let r = row[2];
            let pad_layer = row[3] as u8;
            let owner_net = row[4];
            if owner_net == 0 {
                continue;
            }
            let r2 = (r as i64) * (r as i64);
            for dx in -r..=r {
                let dx2 = (dx as i64) * (dx as i64);
                let gx = match cx.checked_add(dx) {
                    Some(v) => v,
                    None => continue,
                };
                for dy in -r..=r {
                    if dx2 + (dy as i64) * (dy as i64) > r2 {
                        continue;
                    }
                    let gy = match cy.checked_add(dy) {
                        Some(v) => v,
                        None => continue,
                    };
                    map.insert_ball(gx, gy, cost, owner_net, pad_layer);
                }
            }
        }
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.bga_ball_columns = if map.is_empty() { None } else { Some(Arc::new(map)) };
        Ok(())
    }

    /// Clear all BGA ball via-column soft penalties.
    pub fn clear_bga_ball_columns(&mut self) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.bga_ball_columns = None;
    }

    /// Set the active net exempted from BGA ball column penalties; returns previous value.
    pub fn set_bga_ball_exempt_net(&mut self, net_id: i32) -> i32 {
        let prev = self.bga_ball_exempt_net;
        if prev != net_id {
            self.bga_ball_exempt_net = net_id;
            self.mutation_rev = self.mutation_rev.wrapping_add(1);
        }
        prev
    }

    /// True if bare BGA ball via-column soft penalties are installed.
    pub fn has_bga_ball_columns(&self) -> bool {
        self.bga_ball_columns.is_some()
    }

    /// Get layer-specific proximity cost (max of persistent base, per-net overlay,
    /// and bare BGA ball via-column soft penalty on non-pad layers for foreign nets).
    #[inline]
    pub fn get_layer_proximity_cost(&self, gx: i32, gy: i32, layer: usize) -> i32 {
        if layer >= self.num_layers {
            return 0;
        }
        let mut res = self.layer_proximity_costs[layer].get(gx, gy);
        if let Some(bm) = self.base_layer_proximity.as_ref().and_then(|b| b.get(layer)) {
            res = res.max(bm.get(gx, gy));
        }
        if !self.exempt_proximity_entries.is_empty() {
            res = res.max(self.get_exempt_layer_proximity_cost(gx, gy, layer));
        }
        if let Some(ref bga_cols) = self.bga_ball_columns {
            res = res.max(bga_cols.get_cost(gx, gy, self.bga_ball_exempt_net, layer));
        }
        res
    }

    /// Clear ALL layer-specific proximity costs (persistent base, exempt overlays, and overlay)
    pub fn clear_layer_proximity(&mut self) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.base_layer_proximity = None;
        self.exempt_proximity_entries.clear();
        for layer_map in &mut self.layer_proximity_costs {
            layer_map.clear();
        }
    }

    /// Add a track position for cross-layer attraction lookup
    pub fn add_cross_layer_track(&mut self, gx: i32, gy: i32, layer: usize) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if layer < self.num_layers && layer < 32 {
            // u32 bitmask supports up to 32 layers (B3: the u8 mask silently
            // wrapped `1 << layer` for layers >= 8 in release builds)
            let key = pack_xy(gx, gy);
            let entry = self.cross_layer_tracks.entry(key).or_insert(0);
            *entry |= 1 << layer;
        }
    }

    /// Get cross-layer attraction bonus (positive = cost reduction) at position for given layer
    /// Returns a bonus if OTHER layers have tracks here (not the current layer)
    /// Returns 0 if position is in stub proximity zone or BGA exclusion zone
    #[inline]
    pub fn get_cross_layer_attraction(
        &self,
        gx: i32,
        gy: i32,
        current_layer: usize,
        attraction_radius: i32,
        attraction_bonus: i32,
    ) -> i32 {
        if attraction_radius <= 0 || attraction_bonus <= 0 {
            return 0;
        }

        // No attraction bonus in stub proximity zones (near unrouted stubs)
        if self.stub_proximity.get(gx, gy) > 0 {
            return 0;
        }

        // No attraction bonus inside BGA exclusion zones (but allow within proximity radius)
        if !self.bga_zones.is_empty() {
            let in_bga_zone = self.bga_zones.iter().any(|(min_gx, min_gy, max_gx, max_gy)| {
                gx >= *min_gx && gx <= *max_gx && gy >= *min_gy && gy <= *max_gy
            });
            if in_bga_zone {
                return 0;
            }
        }

        // P3: precomputed field short-circuit (exact same semantics as the
        // scan below; the field was built with identical falloff math).
        if !self.attraction_field.is_empty() {
            if current_layer < self.attraction_field.len() {
                return self.attraction_field[current_layer].get(gx, gy);
            }
            return 0;
        }

        let radius_sq = attraction_radius * attraction_radius;
        let mut max_bonus = 0;

        for dx in -attraction_radius..=attraction_radius {
            for dy in -attraction_radius..=attraction_radius {
                let dist_sq = dx * dx + dy * dy;
                if dist_sq > radius_sq {
                    continue;
                }

                let key = pack_xy(gx + dx, gy + dy);
                if let Some(&layers_mask) = self.cross_layer_tracks.get(&key) {
                    // Check if any OTHER layer has a track here (B3: guard the
                    // shift -- current_layer >= 32 has no bit to mask out)
                    let own_bit = if current_layer < 32 { 1u32 << current_layer } else { 0 };
                    let other_layers = layers_mask & !own_bit;
                    if other_layers != 0 {
                        // Linear falloff: full bonus at center, zero at radius edge
                        let dist = (dist_sq as f32).sqrt();
                        let falloff = 1.0 - (dist / attraction_radius as f32);
                        let bonus = (falloff * attraction_bonus as f32) as i32;
                        max_bonus = max_bonus.max(bonus);
                    }
                }
            }
        }

        max_bonus
    }

    /// Clear cross-layer track data
    pub fn clear_cross_layer_tracks(&mut self) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.cross_layer_tracks.clear();
        self.attraction_field.clear();
    }

    /// P3: precompute the per-layer attraction field so the hot path is an
    /// O(1) lookup instead of an O(radius^2) scan per candidate move. Call
    /// after the per-net add_cross_layer_track loop; cleared with the
    /// tracks. Gated to <= 8 layers (field memory is entries x disk x
    /// layers); more layers keep the scan fallback.
    pub fn build_attraction_field(&mut self, attraction_radius: i32, attraction_bonus: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.attraction_field.clear();
        if attraction_radius <= 0 || attraction_bonus <= 0 || self.num_layers > 8
            || self.cross_layer_tracks.is_empty() {
            return;
        }
        let radius_sq = attraction_radius * attraction_radius;
        let mut field: Vec<TiledI32Map> =
            (0..self.num_layers).map(|_| TiledI32Map::new()).collect();
        for (&key, &mask) in self.cross_layer_tracks.iter() {
            let (cx, cy) = unpack_xy(key);
            for dx in -attraction_radius..=attraction_radius {
                for dy in -attraction_radius..=attraction_radius {
                    let dist_sq = dx * dx + dy * dy;
                    if dist_sq > radius_sq {
                        continue;
                    }
                    let dist = (dist_sq as f32).sqrt();
                    let falloff = 1.0 - (dist / attraction_radius as f32);
                    let bonus = (falloff * attraction_bonus as f32) as i32;
                    if bonus <= 0 {
                        continue;
                    }
                    let gx = cx + dx;
                    let gy = cy + dy;
                    for l in 0..self.num_layers {
                        let own_bit = if l < 32 { 1u32 << l } else { 0 };
                        if mask & !own_bit != 0 {
                            field[l].set_max(gx, gy, bonus);
                        }
                    }
                }
            }
        }
        self.attraction_field = field;
    }

    /// Add a free via position (layer change here has zero cost)
    /// Used for through-hole pads on the same net where we can reuse the existing hole
    pub fn add_free_via(&mut self, gx: i32, gy: i32) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.free_via_positions.insert(pack_xy(gx, gy));
    }

    /// Check if position is a free via (zero-cost layer change)
    #[inline]
    pub fn is_free_via(&self, gx: i32, gy: i32) -> bool {
        !self.free_via_positions.is_empty() && self.free_via_positions.contains(&pack_xy(gx, gy))
    }

    /// Clear all free via positions
    pub fn clear_free_vias(&mut self) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        self.free_via_positions.clear();
    }

    /// Batch add free via positions from a list of (gx, gy) tuples
    pub fn add_free_vias_batch(&mut self, positions: Vec<(i32, i32)>) {
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        for (gx, gy) in positions {
            self.free_via_positions.insert(pack_xy(gx, gy));
        }
    }
}

// #530: plain (non-Python) helpers for the rung maps. Kept OUTSIDE the
// #[pymethods] block: pyo3 wraps every method in that block for Python, and a
// method returning `&mut FxHashMap` cannot be wrapped.
impl GridObstacleMap {
    #[inline]
    fn active_via_mask(&self, rung: usize) -> &TiledRefCount {
        if let Some(i) = rung.checked_sub(1) {
            if let Some(m) = self.blocked_vias_rungs.get(i) {
                if !m.is_empty() || self.rung_has_outside.get(i).copied().unwrap_or(false) {
                    return m;
                }
            }
        }
        &self.blocked_vias
    }

    #[allow(clippy::too_many_arguments)]
    fn stamp_segments_direct_impl(
        &mut self,
        py: Python<'_>,
        segs: &Bound<'_, pyo3::types::PyAny>,
        excluded_nets: Vec<i64>,
        layer_names: Vec<String>,
        reserve_widths: Vec<f64>,
        track_widths: Vec<f64>,
        fallback_track_width: f64,
        base_clearance: f64,
        effective_clearance: f64,
        layer_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        net_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        track_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        extra_clearance: f64,
        via_size: f64,
        grid_step: f64,
        tie_eps: f64,
        has_own_pad_nets: bool,
        via_only: bool,
        clip_bbox: Option<(i32, i32, i32, i32)>,
        remove: bool,
        via_rung: usize,
    ) -> PyResult<Vec<usize>> {
        let seg_list = segs.downcast::<pyo3::types::PyList>()?;
        let lp = seg_list.as_ptr();
        let n = unsafe { pyo3::ffi::PyList_Size(lp) } as usize;
        if n == 0 {
            return Ok(Vec::new());
        }
        if reserve_widths.len() < layer_names.len() || track_widths.len() < layer_names.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "reserve_widths and track_widths must match layer_names length",
            ));
        }
        if !(grid_step.is_finite()
            && grid_step > 0.0
            && (1.0 / grid_step).is_finite()
            && tie_eps.is_finite()
            && base_clearance.is_finite()
            && effective_clearance.is_finite()
            && extra_clearance.is_finite()
            && via_size.is_finite()
            && fallback_track_width.is_finite())
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "stamp_segments_direct: non-finite scalar parameter or grid_step <= 0",
            ));
        }
        let excl: FxHashSet<i64> = excluded_nets.into_iter().collect();
        let mut layer_idx_map: FxHashMap<String, usize> = FxHashMap::default();
        for (i, name) in layer_names.iter().enumerate() {
            layer_idx_map.entry(name.clone()).or_insert(i);
        }
        let Some(lc_opt) = crate::extract_str_f64_dict_exact(layer_clearances)? else {
            return Ok((0..n).collect());
        };
        let lc_by_name = lc_opt.unwrap_or_default();
        let Some(nc_opt) = crate::extract_i64_f64_dict_exact(net_clearances)? else {
            return Ok((0..n).collect());
        };
        let nc_map = nc_opt.unwrap_or_default();
        let Some(tc_opt) = crate::extract_i64_f64_dict_exact(track_clearances)? else {
            return Ok((0..n).collect());
        };
        let tc_map = tc_opt.unwrap_or_default();

        let k_nid = pyo3::intern!(py, "net_id").as_ptr();
        let k_l = pyo3::intern!(py, "layer").as_ptr();
        let k_sx = pyo3::intern!(py, "start_x").as_ptr();
        let k_sy = pyo3::intern!(py, "start_y").as_ptr();
        let k_ex = pyo3::intern!(py, "end_x").as_ptr();
        let k_ey = pyo3::intern!(py, "end_y").as_ptr();
        let k_w = pyo3::intern!(py, "width").as_ptr();
        let k_g = pyo3::intern!(py, "graphic").as_ptr();
        let k_or = pyo3::intern!(py, "owner_ref").as_ptr();

        // Layer string pointer cache (exact pinned PyUnicode -> (Option<usize>, bool is_cu, Option<f64> layer_clr))
        let mut lcache: Vec<(crate::OwnedPyRef, Option<usize>, bool, Option<f64>)> = Vec::with_capacity(16);
        let mut last_lptr: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        let mut last_linfo: (Option<usize>, bool, Option<f64>) = (None, false, None);

        let num_layers = self.num_layers;
        let mut skipped: Vec<usize> = Vec::new();

        struct SegWork {
            x1: f64,
            y1: f64,
            x2: f64,
            y2: f64,
            em: f64,
            vb: f64,
            li: i32, // -1 if non-routing .Cu layer (via block only)
        }
        let mut work: Vec<SegWork> = Vec::with_capacity(n);
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;

        unsafe {
            // Wave 30A-2: VerifiedDictSchema eliminates 9 PyObject_GetAttr calls +
            // per-segment AttributeError on optional `graphic` / `owner_ref` fields.
            let seg_schema = if let Some(first_ref) = crate::OwnedPyRef::borrow_from_list(lp, 0) {
                crate::VerifiedDictSchema::try_for_item(
                    py,
                    first_ref.as_ptr(),
                    [k_nid, k_l, k_sx, k_sy, k_ex, k_ey, k_w, k_g, k_or],
                )?
            } else {
                None
            };

            for i in 0..n {
                let Some(item_ref) = crate::OwnedPyRef::borrow_from_list(lp, i as pyo3::ffi::Py_ssize_t) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();
                let dref = if let Some(ref sc) = seg_schema {
                    sc.get_instance_dict(py, item)?
                } else {
                    None
                };

                // Resolve nid, graphic/owner_ref skip, and layer BEFORE reading coordinates
                // (preserves exact skip order for non-.Cu layers and ensures no borrowed
                // pointer is held across any Python conversion callback).
                let use_fast = seg_schema.is_some() && dref.is_some();
                let nid = if use_fast {
                    let sc = seg_schema.as_ref().unwrap();
                    let dp = dref.as_ref().unwrap().as_ptr();
                    let o_nid = sc.lookup(py, dp, 0)?;
                    if !o_nid.is_null() {
                        if pyo3::ffi::PyLong_CheckExact(o_nid) != 0 {
                            let v = pyo3::ffi::PyLong_AsLongLong(o_nid);
                            if v == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                                return Err(PyErr::fetch(py));
                            }
                            v
                        } else {
                            pyo3::ffi::Py_INCREF(o_nid);
                            let v = pyo3::ffi::PyLong_AsLongLong(o_nid);
                            pyo3::ffi::Py_DECREF(o_nid);
                            if v == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                                return Err(PyErr::fetch(py));
                            }
                            v
                        }
                    } else {
                        let o = pyo3::ffi::PyObject_GetAttr(item, k_nid);
                        if o.is_null() { return Err(PyErr::fetch(py)); }
                        let v = pyo3::ffi::PyLong_AsLongLong(o);
                        pyo3::ffi::Py_DECREF(o);
                        if v == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                            return Err(PyErr::fetch(py));
                        }
                        v
                    }
                } else {
                    let nid_obj = pyo3::ffi::PyObject_GetAttr(item, k_nid);
                    if nid_obj.is_null() {
                        return Err(PyErr::fetch(py));
                    }
                    let v = pyo3::ffi::PyLong_AsLongLong(nid_obj);
                    pyo3::ffi::Py_DECREF(nid_obj);
                    if v == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                        return Err(PyErr::fetch(py));
                    }
                    v
                };

                if has_own_pad_nets {
                    let is_g = if use_fast {
                        let sc = seg_schema.as_ref().unwrap();
                        let dp = dref.as_ref().unwrap().as_ptr();
                        let o_g = sc.lookup(py, dp, 7)?;
                        if o_g.is_null() || o_g == pyo3::ffi::Py_None() {
                            false
                        } else if pyo3::ffi::PyBool_Check(o_g) != 0 {
                            o_g == pyo3::ffi::Py_True()
                        } else {
                            pyo3::ffi::Py_INCREF(o_g);
                            let rc = pyo3::ffi::PyObject_IsTrue(o_g);
                            pyo3::ffi::Py_DECREF(o_g);
                            if rc < 0 { return Err(PyErr::fetch(py)); }
                            rc > 0
                        }
                    } else {
                        let g_obj = pyo3::ffi::PyObject_GetAttr(item, k_g);
                        if g_obj.is_null() {
                            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                                pyo3::ffi::PyErr_Clear();
                                false
                            } else {
                                return Err(PyErr::fetch(py));
                            }
                        } else {
                            let rc = pyo3::ffi::PyObject_IsTrue(g_obj);
                            pyo3::ffi::Py_DECREF(g_obj);
                            if rc < 0 { return Err(PyErr::fetch(py)); }
                            rc > 0
                        }
                    };
                    if is_g {
                        let has_or = if use_fast {
                            let sc = seg_schema.as_ref().unwrap();
                            let dp = dref.as_ref().unwrap().as_ptr();
                            let o_or = sc.lookup(py, dp, 8)?;
                            if o_or.is_null() || o_or == pyo3::ffi::Py_None() {
                                false
                            } else if pyo3::ffi::PyBool_Check(o_or) != 0 {
                                o_or == pyo3::ffi::Py_True()
                            } else {
                                pyo3::ffi::Py_INCREF(o_or);
                                let rc = pyo3::ffi::PyObject_IsTrue(o_or);
                                pyo3::ffi::Py_DECREF(o_or);
                                if rc < 0 { return Err(PyErr::fetch(py)); }
                                rc > 0
                            }
                        } else {
                            let or_obj = pyo3::ffi::PyObject_GetAttr(item, k_or);
                            if or_obj.is_null() {
                                if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                                    pyo3::ffi::PyErr_Clear();
                                    false
                                } else {
                                    return Err(PyErr::fetch(py));
                                }
                            } else {
                                let rc = pyo3::ffi::PyObject_IsTrue(or_obj);
                                pyo3::ffi::Py_DECREF(or_obj);
                                if rc < 0 { return Err(PyErr::fetch(py)); }
                                rc > 0
                            }
                        };
                        if has_or {
                            skipped.push(i);
                            continue;
                        }
                    }
                }
                if excl.contains(&nid) {
                    continue;
                }

                // Resolve layer immediately (before reading coordinates) so non-.Cu
                // layers skip without accessing start_x/end_x/width and `lobj` is
                // never held borrowed across numeric conversions.
                let (lobj, lobj_owned) = if use_fast {
                    let sc = seg_schema.as_ref().unwrap();
                    let dp = dref.as_ref().unwrap().as_ptr();
                    let o_l = sc.lookup(py, dp, 1)?;
                    if !o_l.is_null() {
                        (o_l, false)
                    } else {
                        let o = pyo3::ffi::PyObject_GetAttr(item, k_l);
                        if o.is_null() { return Err(PyErr::fetch(py)); }
                        (o, true)
                    }
                } else {
                    let o = pyo3::ffi::PyObject_GetAttr(item, k_l);
                    if o.is_null() { return Err(PyErr::fetch(py)); }
                    (o, true)
                };
                let (li_opt, is_cu, lclr_opt) = if lobj == last_lptr {
                    if lobj_owned { pyo3::ffi::Py_DECREF(lobj); }
                    last_linfo
                } else {
                    let mut hit = None;
                    for (pinned, li, cu, lc) in &lcache {
                        if pinned.as_ptr() == lobj {
                            hit = Some((*li, *cu, *lc));
                            break;
                        }
                    }
                    if let Some(info) = hit {
                        if lobj_owned { pyo3::ffi::Py_DECREF(lobj); }
                        last_lptr = lobj;
                        last_linfo = info;
                        info
                    } else {
                        let b = if lobj_owned {
                            Bound::from_owned_ptr(py, lobj)
                        } else {
                            pyo3::ffi::Py_INCREF(lobj);
                            Bound::from_owned_ptr(py, lobj)
                        };
                        let lname: String = b.extract()?;
                        let info = (
                            layer_idx_map.get(&lname).copied(),
                            lname.ends_with(".Cu"),
                            lc_by_name.get(&lname).copied(),
                        );
                        if lcache.len() < 24 && pyo3::ffi::PyUnicode_CheckExact(b.as_ptr()) != 0 {
                            let raw = b.into_ptr();
                            last_lptr = raw;
                            last_linfo = info;
                            lcache.push((crate::OwnedPyRef(raw), info.0, info.1, info.2));
                        }
                        info
                    }
                };
                if li_opt.is_none() && !is_cu {
                    continue;
                }

                // Read coordinates & width one-by-one (pinning non-exact objects with
                // Py_INCREF before PyFloat_AsDouble so dict mutation cannot UAF).
                let (x1, y1, x2, y2, w_raw) = if use_fast {
                    let sc = seg_schema.as_ref().unwrap();
                    let dp = dref.as_ref().unwrap().as_ptr();
                    let read_f64_safe = |idx: usize, attr: *mut pyo3::ffi::PyObject, optional_zero: bool| -> PyResult<f64> {
                        let o = sc.lookup(py, dp, idx)?;
                        if !o.is_null() {
                            if pyo3::ffi::PyFloat_CheckExact(o) != 0 {
                                Ok(pyo3::ffi::PyFloat_AsDouble(o))
                            } else {
                                pyo3::ffi::Py_INCREF(o);
                                let v = pyo3::ffi::PyFloat_AsDouble(o);
                                pyo3::ffi::Py_DECREF(o);
                                if v == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                                    return Err(PyErr::fetch(py));
                                }
                                Ok(v)
                            }
                        } else if optional_zero {
                            Ok(0.0)
                        } else {
                            let o2 = pyo3::ffi::PyObject_GetAttr(item, attr);
                            if o2.is_null() { return Err(PyErr::fetch(py)); }
                            let v = pyo3::ffi::PyFloat_AsDouble(o2);
                            pyo3::ffi::Py_DECREF(o2);
                            if v == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                                return Err(PyErr::fetch(py));
                            }
                            Ok(v)
                        }
                    };
                    (
                        read_f64_safe(2, k_sx, false)?,
                        read_f64_safe(3, k_sy, false)?,
                        read_f64_safe(4, k_ex, false)?,
                        read_f64_safe(5, k_ey, false)?,
                        read_f64_safe(6, k_w, true)?,
                    )
                } else {
                    let get_f64 = |attr: *mut pyo3::ffi::PyObject| -> PyResult<f64> {
                        let o = pyo3::ffi::PyObject_GetAttr(item, attr);
                        if o.is_null() {
                            return Err(PyErr::fetch(py));
                        }
                        let v = pyo3::ffi::PyFloat_AsDouble(o);
                        pyo3::ffi::Py_DECREF(o);
                        if v == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                            return Err(PyErr::fetch(py));
                        }
                        Ok(v)
                    };
                    let x1 = get_f64(k_sx)?;
                    let y1 = get_f64(k_sy)?;
                    let x2 = get_f64(k_ex)?;
                    let y2 = get_f64(k_ey)?;
                    let w_raw = {
                        let o = pyo3::ffi::PyObject_GetAttr(item, k_w);
                        if o.is_null() {
                            if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                                pyo3::ffi::PyErr_Clear();
                                0.0
                            } else {
                                return Err(PyErr::fetch(py));
                            }
                        } else {
                            let v = pyo3::ffi::PyFloat_AsDouble(o);
                            pyo3::ffi::Py_DECREF(o);
                            if v == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                                return Err(PyErr::fetch(py));
                            }
                            v
                        }
                    };
                    (x1, y1, x2, y2, w_raw)
                };

                let obs_clr = effective_clearance.max(nc_map.get(&nid).copied().unwrap_or(base_clearance));
                let seg_clr = lclr_opt.unwrap_or(obs_clr);
                if let Some(li) = li_opt {
                    if li >= num_layers {
                        continue;
                    }
                    let rw = reserve_widths[li];
                    let sw = if w_raw > 0.0 { w_raw } else { track_widths[li] };
                    let trk_clr = seg_clr.max(tc_map.get(&nid).copied().unwrap_or(0.0));
                    let em = rw * 0.5 + sw * 0.5 + trk_clr + extra_clearance;
                    let vb = via_size * 0.5 + sw * 0.5 + seg_clr + extra_clearance;
                    // Validate BOTH track & via capsule boxes BEFORE any mutation!
                    let tbox = crate::geometry_kernels::validate_capsule_box(
                        x1, y1, x2, y2, em, grid_step, tie_eps,
                    )?;
                    let vbox = crate::geometry_kernels::validate_capsule_box(
                        x1, y1, x2, y2, vb, grid_step, tie_eps,
                    )?;
                    if let Some((cx0, cy0, cx1, cy1)) = clip_bbox {
                        let t_hit = tbox.map_or(false, |(gx0, gy0, gx1, gy1)| {
                            gx1 >= cx0 && gx0 <= cx1 && gy1 >= cy0 && gy0 <= cy1
                        });
                        let v_hit = vbox.map_or(false, |(gx0, gy0, gx1, gy1)| {
                            gx1 >= cx0 && gx0 <= cx1 && gy1 >= cy0 && gy0 <= cy1
                        });
                        if !t_hit && !v_hit {
                            continue;
                        }
                        if t_hit {
                            if let Some((gx0, gy0, gx1, gy1)) = tbox {
                                let cgx0 = gx0.max(cx0);
                                let cgx1 = gx1.min(cx1);
                                let cgy0 = gy0.max(cy0);
                                let cgy1 = gy1.min(cy1);
                                if cgx0 < min_x { min_x = cgx0; }
                                if cgx1 > max_x { max_x = cgx1; }
                                if cgy0 < min_y { min_y = cgy0; }
                                if cgy1 > max_y { max_y = cgy1; }
                            }
                        }
                    } else if let Some((gx0, gy0, gx1, gy1)) = tbox {
                        if gx0 < min_x { min_x = gx0; }
                        if gx1 > max_x { max_x = gx1; }
                        if gy0 < min_y { min_y = gy0; }
                        if gy1 > max_y { max_y = gy1; }
                    }
                    work.push(SegWork { x1, y1, x2, y2, em, vb, li: li as i32 });
                } else {
                    let sw = if w_raw > 0.0 { w_raw } else { fallback_track_width };
                    let vb = via_size * 0.5 + sw * 0.5 + seg_clr + extra_clearance;
                    let vbox = crate::geometry_kernels::validate_capsule_box(
                        x1, y1, x2, y2, vb, grid_step, tie_eps,
                    )?;
                    if let Some((cx0, cy0, cx1, cy1)) = clip_bbox {
                        let v_hit = vbox.map_or(false, |(gx0, gy0, gx1, gy1)| {
                            gx1 >= cx0 && gx0 <= cx1 && gy1 >= cy0 && gy0 <= cy1
                        });
                        if !v_hit {
                            continue;
                        }
                    }
                    work.push(SegWork { x1, y1, x2, y2, em: 0.0, vb, li: -1 });
                }
            }
        }

        // All inputs and capsule boxes validated: commit atomically.
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if !remove && !via_only && min_x <= max_x {
            self.blocked_bitmap.ensure_bounds(min_x, min_y, max_x, max_y);
        }
        let bm = &mut self.blocked_bitmap;
        let bm_min_x = bm.min_x;
        let bm_min_y = bm.min_y;
        let bm_w = bm.width as u32;
        let bm_h = bm.height as u32;
        let bm_rw = bm.row_words;
        let bm_wpl = bm.words_per_layer;

        // Uses module-level CAPSULE_SPAN_ARENA (clearable at phase boundaries).

        CAPSULE_SPAN_ARENA.with(|cell| -> PyResult<()> {
            let mut cache = cell.borrow_mut();
            let has_dense = bm_w > 0 && bm_h > 0;
            let mut clipped: Vec<[i32; 3]> = Vec::new();
            // Wave 49: share TileColCache across all segments in the batch (per layer + via).
            let mut layer_caches: Vec<TileColCache> = if !remove && !via_only {
                (0..num_layers).map(|_| TileColCache::new()).collect()
            } else {
                Vec::new()
            };
            let mut via_cache = TileColCache::new();
            for w in &work {
                if !via_only && w.li >= 0 {
                    let li = w.li as usize;
                    let spans = cache.get_or_compute(
                        w.x1, w.y1, w.x2, w.y2, w.em, grid_step, tie_eps,
                    )?;
                    let active_spans: &[[i32; 3]] = if let Some((cx0, cy0, cx1, cy1)) = clip_bbox {
                        clipped.clear();
                        for &[gx, lo, hi] in spans {
                            if gx < cx0 || gx > cx1 {
                                continue;
                            }
                            let clo = lo.max(cy0);
                            let chi = hi.min(cy1);
                            if clo <= chi {
                                clipped.push([gx, clo, chi]);
                            }
                        }
                        &clipped
                    } else {
                        spans
                    };
                    if !active_spans.is_empty() {
                        let bc = &mut self.blocked_cells[li];
                        let layer_base = li * bm_wpl;
                        if remove {
                            for &[gx, lo, hi] in active_spans {
                                let dx = gx.wrapping_sub(bm_min_x) as u32;
                                let dlo = lo.wrapping_sub(bm_min_y) as u32;
                                let dhi = hi.wrapping_sub(bm_min_y) as u32;
                                if has_dense && dx < bm_w && dlo < bm_h && dhi < bm_h {
                                    let col_base = layer_base + ((dx as usize) >> 6);
                                    let inv_bit = !(1u64 << (dx & 63));
                                    let bits = bm.bits.as_mut_slice();
                                    bc.remove_span_notify(gx, lo, hi, |gy| {
                                        let dy = gy.wrapping_sub(bm_min_y) as usize;
                                        bits[col_base + dy * bm_rw] &= inv_bit;
                                    });
                                } else {
                                    bc.remove_span_notify(gx, lo, hi, |gy| {
                                        bm.clear(gx, gy, li);
                                    });
                                }
                            }
                        } else {
                            bc.add_spans_triples_notify_cached(
                                &mut layer_caches[li],
                                active_spans,
                                |gx, gy| {
                                    let dx = gx.wrapping_sub(bm_min_x) as u32;
                                    let dy = gy.wrapping_sub(bm_min_y) as u32;
                                    if has_dense && dx < bm_w && dy < bm_h {
                                        let idx = layer_base + (dy as usize) * bm_rw + ((dx as usize) >> 6);
                                        bm.bits[idx] |= 1u64 << (dx & 63);
                                    } else {
                                        bm.set_fast(gx, gy, li);
                                    }
                                },
                            );
                        }
                    }
                }
                let vspans = cache.get_or_compute(
                    w.x1, w.y1, w.x2, w.y2, w.vb, grid_step, tie_eps,
                )?;
                let active_vspans: &[[i32; 3]] = if let Some((cx0, cy0, cx1, cy1)) = clip_bbox {
                    clipped.clear();
                    for &[gx, lo, hi] in vspans {
                        if gx < cx0 || gx > cx1 {
                            continue;
                        }
                        let clo = lo.max(cy0);
                        let chi = hi.min(cy1);
                        if clo <= chi {
                            clipped.push([gx, clo, chi]);
                        }
                    }
                    &clipped
                } else {
                    vspans
                };
                if !active_vspans.is_empty() {
                    if via_rung == 0 {
                        if remove {
                            for &[gx, lo, hi] in active_vspans {
                                self.blocked_vias.remove_span(gx, lo, hi);
                            }
                        } else {
                            self.blocked_vias.add_spans_triples_cached(&mut via_cache, active_vspans);
                        }
                    } else {
                        let idx = via_rung - 1;
                        if remove {
                            if let Some(rm) = self.blocked_vias_rungs.get_mut(idx) {
                                for &[gx, lo, hi] in active_vspans {
                                    rm.remove_span(gx, lo, hi);
                                }
                            }
                        } else {
                            while self.blocked_vias_rungs.len() <= idx {
                                self.blocked_vias_rungs.push(TiledRefCount::new());
                            }
                            self.blocked_vias_rungs[idx].add_spans_triples_cached(&mut via_cache, active_vspans);
                        }
                    }
                }
            }
            cache.trim_scratch();
            Ok(())
        })?;

        Ok(skipped)
    }

    #[allow(clippy::too_many_arguments)]
    fn stamp_vias_direct_impl(
        &mut self,
        py: Python<'_>,
        vias: &Bound<'_, pyo3::types::PyAny>,
        excluded_nets: Vec<i64>,
        routing_layers: Vec<String>,
        default_via_size: f64,
        reserve_widths: Vec<f64>,
        base_clearance: f64,
        effective_clearance: f64,
        layer_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        net_clearances: Option<&Bound<'_, pyo3::types::PyDict>>,
        max_layer_clearance: Option<f64>,
        extra_clearance: f64,
        diagonal_margin: f64,
        grid_step: f64,
        via_only: bool,
        clip_bbox: Option<(i32, i32, i32, i32)>,
        remove: bool,
        via_rung: usize,
    ) -> PyResult<Vec<usize>> {
        let via_list = vias.downcast::<pyo3::types::PyList>()?;
        let lp = via_list.as_ptr();
        let n = unsafe { pyo3::ffi::PyList_Size(lp) } as usize;
        if n == 0 {
            return Ok(Vec::new());
        }
        let num_layers = self.num_layers;
        if routing_layers.len() != num_layers || reserve_widths.len() < num_layers {
            return Ok((0..n).collect());
        }
        if !(grid_step.is_finite()
            && grid_step > 0.0
            && (1.0 / grid_step).is_finite()
            && default_via_size.is_finite()
            && base_clearance.is_finite()
            && effective_clearance.is_finite()
            && extra_clearance.is_finite()
            && diagonal_margin.is_finite()
            && diagonal_margin >= 0.0
            && max_layer_clearance.map_or(true, |v| v.is_finite()))
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "stamp_vias_direct: invalid scalar parameter (need finite, grid_step > 0, diagonal_margin >= 0)",
            ));
        }
        let excl: FxHashSet<i64> = excluded_nets.into_iter().collect();
        let Some(lc_opt) = crate::extract_str_f64_dict_exact(layer_clearances)? else {
            return Ok((0..n).collect());
        };
        let lc_by_name = lc_opt.unwrap_or_default();
        let mut lc_per_li: Vec<Option<f64>> = vec![None; num_layers];
        for (li, lname) in routing_layers.iter().take(num_layers).enumerate() {
            lc_per_li[li] = lc_by_name.get(lname).copied();
        }
        let Some(nc_opt) = crate::extract_i64_f64_dict_exact(net_clearances)? else {
            return Ok((0..n).collect());
        };
        let nc_map = nc_opt.unwrap_or_default();
        let first_lay = routing_layers.first().cloned().unwrap_or_default();
        let last_lay = routing_layers.last().cloned().unwrap_or_default();

        let k_nid = pyo3::intern!(py, "net_id").as_ptr();
        let k_x = pyo3::intern!(py, "x").as_ptr();
        let k_y = pyo3::intern!(py, "y").as_ptr();
        let k_sz = pyo3::intern!(py, "size").as_ptr();
        let k_ls = pyo3::intern!(py, "layers").as_ptr();
        let k_vt = pyo3::intern!(py, "via_type").as_ptr();

        let mut skipped: Vec<usize> = Vec::new();
        struct ViaWork {
            gx: i64,
            gy: i64,
            off_cells: f64,
            via_size: f64,
            obs_clr: f64,
            vr: f64,
        }
        let mut work: Vec<ViaWork> = Vec::with_capacity(n);
        let mut min_x = i64::MAX;
        let mut min_y = i64::MAX;
        let mut max_x = i64::MIN;
        let mut max_y = i64::MIN;
        const MAX_VIA_RADIUS_CELLS: f64 = 100_000.0;

        unsafe {
            for i in 0..n {
                let Some(item_ref) = crate::OwnedPyRef::borrow_from_list(lp, i as pyo3::ffi::Py_ssize_t) else {
                    return Err(PyErr::fetch(py));
                };
                let item = item_ref.as_ptr();

                let nid_obj = pyo3::ffi::PyObject_GetAttr(item, k_nid);
                if nid_obj.is_null() {
                    return Err(PyErr::fetch(py));
                }
                let nid = pyo3::ffi::PyLong_AsLongLong(nid_obj);
                pyo3::ffi::Py_DECREF(nid_obj);
                if nid == -1 && !pyo3::ffi::PyErr_Occurred().is_null() {
                    return Err(PyErr::fetch(py));
                }
                if excl.contains(&nid) {
                    continue;
                }

                // Check if via is standard through-hole covering all routing layers
                let mut is_through = true;
                let vt_obj = pyo3::ffi::PyObject_GetAttr(item, k_vt);
                if !vt_obj.is_null() {
                    let b = Bound::from_owned_ptr(py, vt_obj);
                    if let Ok(vt_s) = b.extract::<String>() {
                        if !vt_s.is_empty() && vt_s != "through" {
                            is_through = false;
                        }
                    }
                } else if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                    pyo3::ffi::PyErr_Clear();
                } else {
                    return Err(PyErr::fetch(py));
                }
                if is_through {
                    let ls_obj = pyo3::ffi::PyObject_GetAttr(item, k_ls);
                    if !ls_obj.is_null() {
                        let b = Bound::from_owned_ptr(py, ls_obj);
                        if let Ok(ls_v) = b.extract::<Vec<String>>() {
                            if ls_v.len() == 1 {
                                is_through = false;
                            } else if ls_v.len() >= 2 {
                                let a = &ls_v[0];
                                let z = &ls_v[ls_v.len() - 1];
                                let full_fb = (a == "F.Cu" && z == "B.Cu") || (a == "B.Cu" && z == "F.Cu");
                                let full_rt = (a == &first_lay && z == &last_lay) || (a == &last_lay && z == &first_lay);
                                if !full_fb && !full_rt {
                                    is_through = false;
                                }
                            }
                        }
                    } else if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                        pyo3::ffi::PyErr_Clear();
                    } else {
                        return Err(PyErr::fetch(py));
                    }
                }
                if !is_through {
                    skipped.push(i);
                    continue;
                }

                let get_f64 = |attr: *mut pyo3::ffi::PyObject| -> PyResult<f64> {
                    let o = pyo3::ffi::PyObject_GetAttr(item, attr);
                    if o.is_null() {
                        return Err(PyErr::fetch(py));
                    }
                    let v = pyo3::ffi::PyFloat_AsDouble(o);
                    pyo3::ffi::Py_DECREF(o);
                    if v == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                        return Err(PyErr::fetch(py));
                    }
                    Ok(v)
                };
                let vx = get_f64(k_x)?;
                let vy = get_f64(k_y)?;
                let vs_raw = {
                    let o = pyo3::ffi::PyObject_GetAttr(item, k_sz);
                    if o.is_null() {
                        if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
                            pyo3::ffi::PyErr_Clear();
                            0.0
                        } else {
                            return Err(PyErr::fetch(py));
                        }
                    } else {
                        let v = pyo3::ffi::PyFloat_AsDouble(o);
                        pyo3::ffi::Py_DECREF(o);
                        if v == -1.0 && !pyo3::ffi::PyErr_Occurred().is_null() {
                            return Err(PyErr::fetch(py));
                        }
                        v
                    }
                };
                if !(vx.is_finite() && vy.is_finite() && vs_raw.is_finite()) {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "stamp_vias_direct: non-finite via coordinate or size",
                    ));
                }
                let inv_step = 1.0 / grid_step;
                let via_size = if vs_raw > 0.0 { vs_raw } else { default_via_size };
                // Exact `* inv_step` matching `GridCoord.to_grid` (`round(x * inv_step)`).
                let gx_f = (vx * inv_step).round_ties_even();
                let gy_f = (vy * inv_step).round_ties_even();
                if !(gx_f.is_finite()
                    && gy_f.is_finite()
                    && gx_f >= (i32::MIN as f64)
                    && gx_f <= (i32::MAX as f64)
                    && gy_f >= (i32::MIN as f64)
                    && gy_f <= (i32::MAX as f64))
                {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "stamp_vias_direct: via grid coordinate outside i32 range",
                    ));
                }
                let gx = gx_f as i64;
                let gy = gy_f as i64;
                // Exact `/ grid_step` matching `_add_via_obstacle` (`hypot(...) / coord.grid_step`).
                let off_cells = (vx - (gx as f64) * grid_step)
                    .hypot(vy - (gy as f64) * grid_step)
                    / grid_step;
                let obs_clr = effective_clearance.max(nc_map.get(&nid).copied().unwrap_or(base_clearance));
                let mut max_exp_f = 1.0f64;
                for li in 0..num_layers {
                    let lclr = lc_per_li[li].unwrap_or(obs_clr);
                    let dist = via_size * 0.5 + reserve_widths[li] * 0.5 + lclr + extra_clearance;
                    // Exact `* inv_step` matching `GridCoord.to_grid_dist_safe`.
                    let e_f = (dist * inv_step).ceil().max(1.0);
                    if !e_f.is_finite() || e_f > MAX_VIA_RADIUS_CELLS {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "stamp_vias_direct: via track expansion exceeds allowed radius",
                        ));
                    }
                    if e_f > max_exp_f { max_exp_f = e_f; }
                }
                let max_r_f = (max_exp_f + diagonal_margin + off_cells).ceil();
                let stack_clr = match max_layer_clearance {
                    Some(mlc) => obs_clr.max(mlc),
                    None => obs_clr,
                };
                let vvg = ((via_size * 0.5 + default_via_size * 0.5 + stack_clr) * inv_step).max(1.0);
                let vr = vvg + off_cells;
                let vr_r_f = vr.ceil();
                if !(max_r_f.is_finite()
                    && vr_r_f.is_finite()
                    && max_r_f <= MAX_VIA_RADIUS_CELLS
                    && vr_r_f <= MAX_VIA_RADIUS_CELLS)
                {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "stamp_vias_direct: via block radius exceeds allowed bound",
                    ));
                }
                let max_r = max_r_f.max(0.0) as i64;
                let vr_r = vr_r_f.max(0.0) as i64;
                let reach = max_r.max(vr_r);
                if gx - reach < (i32::MIN as i64)
                    || gx + reach > (i32::MAX as i64)
                    || gy - reach < (i32::MIN as i64)
                    || gy + reach > (i32::MAX as i64)
                {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "stamp_vias_direct: via footprint overflows i32 bounds",
                    ));
                }
                if let Some((cx0, cy0, cx1, cy1)) = clip_bbox {
                    if gx + reach < (cx0 as i64)
                        || gx - reach > (cx1 as i64)
                        || gy + reach < (cy0 as i64)
                        || gy - reach > (cy1 as i64)
                    {
                        continue;
                    }
                    let bx0 = (gx - max_r).max(cx0 as i64);
                    let bx1 = (gx + max_r).min(cx1 as i64);
                    let by0 = (gy - max_r).max(cy0 as i64);
                    let by1 = (gy + max_r).min(cy1 as i64);
                    if bx0 <= bx1 && by0 <= by1 {
                        if bx0 < min_x { min_x = bx0; }
                        if bx1 > max_x { max_x = bx1; }
                        if by0 < min_y { min_y = by0; }
                        if by1 > max_y { max_y = by1; }
                    }
                } else {
                    if gx - max_r < min_x { min_x = gx - max_r; }
                    if gx + max_r > max_x { max_x = gx + max_r; }
                    if gy - max_r < min_y { min_y = gy - max_r; }
                    if gy + max_r > max_y { max_y = gy + max_r; }
                }
                work.push(ViaWork { gx, gy, off_cells, via_size, obs_clr, vr });
            }
        }

        // All vias validated: commit atomically.
        self.mutation_rev = self.mutation_rev.wrapping_add(1);
        if !remove && !via_only && min_x <= max_x {
            self.blocked_bitmap
                .ensure_bounds(min_x as i32, min_y as i32, max_x as i32, max_y as i32);
        }
        let bm = &mut self.blocked_bitmap;
        let bm_min_x = bm.min_x;
        let bm_min_y = bm.min_y;
        let bm_w = bm.width as u32;
        let bm_h = bm.height as u32;
        let bm_rw = bm.row_words;
        let bm_wpl = bm.words_per_layer;
        let has_dense = bm_w > 0 && bm_h > 0;

        // Exact disk-span helper matching `circle_offsets(ceil(r), r*r)`:
        // (ex^2 + ey^2) as f64 <= r*r
        let mut disk_spans: Vec<(i32, i32)> = Vec::with_capacity(64);
        let fill_disk = |r: f64, out: &mut Vec<(i32, i32)>| {
            out.clear();
            if !r.is_finite() || r < 0.0 || r > MAX_VIA_RADIUS_CELLS {
                return;
            }
            let br = r.ceil() as i32;
            let r_sq = r * r;
            for ex in -br..=br {
                let ex_sq = (ex as i64) * (ex as i64);
                let rem = r_sq - (ex_sq as f64);
                if rem < 0.0 {
                    continue;
                }
                let mut ey = (rem.sqrt().floor() as i32).min(br);
                while ey < br && ((ex_sq + ((ey + 1) as i64) * ((ey + 1) as i64)) as f64) <= r_sq {
                    ey += 1;
                }
                while ey >= 0 && ((ex_sq + (ey as i64) * (ey as i64)) as f64) > r_sq {
                    ey -= 1;
                }
                if ey >= 0 {
                    out.push((ex, ey));
                }
            }
        };

        for w in &work {
            if !via_only {
            // Group layers with identical expansion (common 8L case: all layers share 1 expansion)
            let mut last_exp: i64 = -1;
            for li in 0..num_layers {
                let lclr = lc_per_li[li].unwrap_or(w.obs_clr);
                let dist = w.via_size * 0.5 + reserve_widths[li] * 0.5 + lclr + extra_clearance;
                let exp = ((dist * (1.0 / grid_step)).ceil() as i64).max(1);
                if exp != last_exp {
                    let r = (exp as f64) + diagonal_margin + w.off_cells;
                    fill_disk(r, &mut disk_spans);
                    last_exp = exp;
                }
                let bc = &mut self.blocked_cells[li];
                for &(ex, ey) in &disk_spans {
                    let gx = (w.gx + (ex as i64)) as i32;
                    let mut lo = (w.gy - (ey as i64)) as i32;
                    let mut hi = (w.gy + (ey as i64)) as i32;
                    if let Some((cx0, cy0, cx1, cy1)) = clip_bbox {
                        if gx < cx0 || gx > cx1 { continue; }
                        lo = lo.max(cy0);
                        hi = hi.min(cy1);
                        if hi < lo { continue; }
                    }
                    let dx = gx.wrapping_sub(bm_min_x) as u32;
                    let dlo = lo.wrapping_sub(bm_min_y) as u32;
                    let dhi = hi.wrapping_sub(bm_min_y) as u32;
                    if remove {
                        if has_dense && dx < bm_w && dlo < bm_h && dhi < bm_h {
                            let col_base = li * bm_wpl + ((dx as usize) >> 6);
                            let inv_bit = !(1u64 << (dx & 63));
                            let bits = bm.bits.as_mut_slice();
                            bc.remove_span_notify(gx, lo, hi, |gy| {
                                let dy = gy.wrapping_sub(bm_min_y) as usize;
                                bits[col_base + dy * bm_rw] &= inv_bit;
                            });
                        } else {
                            bc.remove_span_notify(gx, lo, hi, |gy| {
                                bm.clear(gx, gy, li);
                            });
                        }
                    } else if has_dense && dx < bm_w && dlo < bm_h && dhi < bm_h {
                        let col_base = li * bm_wpl + ((dx as usize) >> 6);
                        let bit = 1u64 << (dx & 63);
                        let bits = bm.bits.as_mut_slice();
                        bc.add_span_notify(gx, lo, hi, |gy| {
                            let dy = gy.wrapping_sub(bm_min_y) as usize;
                            bits[col_base + dy * bm_rw] |= bit;
                        });
                    } else {
                        bc.add_span_notify(gx, lo, hi, |gy| {
                            bm.set_fast(gx, gy, li);
                        });
                    }
                }
            }
            }
            fill_disk(w.vr, &mut disk_spans);
            if via_rung == 0 {
                for &(ex, ey) in &disk_spans {
                    let gx = (w.gx + (ex as i64)) as i32;
                    let mut lo = (w.gy - (ey as i64)) as i32;
                    let mut hi = (w.gy + (ey as i64)) as i32;
                    if let Some((cx0, cy0, cx1, cy1)) = clip_bbox {
                        if gx < cx0 || gx > cx1 { continue; }
                        lo = lo.max(cy0);
                        hi = hi.min(cy1);
                        if hi < lo { continue; }
                    }
                    if remove {
                        self.blocked_vias.remove_span(gx, lo, hi);
                    } else {
                        self.blocked_vias.add_span(gx, lo, hi);
                    }
                }
            } else {
                let idx = via_rung - 1;
                if remove {
                    if let Some(rm) = self.blocked_vias_rungs.get_mut(idx) {
                        for &(ex, ey) in &disk_spans {
                            let gx = (w.gx + (ex as i64)) as i32;
                            let mut lo = (w.gy - (ey as i64)) as i32;
                            let mut hi = (w.gy + (ey as i64)) as i32;
                            if let Some((cx0, cy0, cx1, cy1)) = clip_bbox {
                                if gx < cx0 || gx > cx1 { continue; }
                                lo = lo.max(cy0);
                                hi = hi.min(cy1);
                                if hi < lo { continue; }
                            }
                            rm.remove_span(gx, lo, hi);
                        }
                    }
                } else {
                    while self.blocked_vias_rungs.len() <= idx {
                        self.blocked_vias_rungs.push(TiledRefCount::new());
                    }
                    let rm = &mut self.blocked_vias_rungs[idx];
                    for &(ex, ey) in &disk_spans {
                        let gx = (w.gx + (ex as i64)) as i32;
                        let mut lo = (w.gy - (ey as i64)) as i32;
                        let mut hi = (w.gy + (ey as i64)) as i32;
                        if let Some((cx0, cy0, cx1, cy1)) = clip_bbox {
                            if gx < cx0 || gx > cx1 { continue; }
                            lo = lo.max(cy0);
                            hi = hi.min(cy1);
                            if hi < lo { continue; }
                        }
                        rm.add_span(gx, lo, hi);
                    }
                }
            }
        }
        Ok(skipped)
    }

    fn rung_map_mut(&mut self, rung: usize) -> &mut TiledRefCount {
        // rung 0 is blocked_vias; callers route rung 0 there explicitly
        let idx = rung - 1;
        while self.blocked_vias_rungs.len() <= idx {
            self.blocked_vias_rungs.push(TiledRefCount::new());
        }
        &mut self.blocked_vias_rungs[idx]
    }

    /// Apply endpoint-exempt radius check to a known-positive raw stub proximity cost.
    #[inline]
    pub(crate) fn apply_stub_exempt(&self, gx: i32, gy: i32, cost: i32) -> i32 {
        if cost == 0 {
            return 0;
        }
        if self.endpoint_exempt_radius > 0 {
            let r = self.endpoint_exempt_radius as i64;
            let radius_sq = r.saturating_mul(r);
            for &(ex, ey) in &self.endpoint_exempt_positions {
                let dx = gx as i64 - ex as i64;
                let dy = gy as i64 - ey as i64;
                if dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy)) <= radius_sq {
                    return 0;
                }
            }
        }
        cost
    }

    /// Fast `is_blocked` helper for `GridSearch::step`'s 8-neighbor loop when
    /// `layer < num_layers`, `has_bga`, and `has_st` are hoisted outside the loop.
    pub(crate) fn set_base_proximity_field_inner(
        &mut self,
        field: Option<&ProximityField>,
    ) -> Result<(), &'static str> {
        if let Some(f) = field {
            if f.num_layers != self.num_layers {
                return Err("ProximityField num_layers must match GridObstacleMap num_layers");
            }
            self.base_layer_proximity = Some(Arc::clone(&f.layers));
        } else {
            self.base_layer_proximity = None;
        }
        Ok(())
    }

    pub(crate) fn merge_base_proximity_field_inner(
        &mut self,
        field: &ProximityField,
    ) -> Result<(), &'static str> {
        if field.num_layers != self.num_layers {
            return Err("ProximityField num_layers must match GridObstacleMap num_layers");
        }
        if field.is_empty() {
            return Ok(());
        }
        match self.base_layer_proximity {
            None => {
                self.base_layer_proximity = Some(Arc::clone(&field.layers));
            }
            Some(ref mut cur) => {
                if Arc::ptr_eq(cur, &field.layers) {
                    return Ok(());
                }
                let dst = Arc::make_mut(cur);
                if dst.len() < field.num_layers {
                    dst.resize_with(field.num_layers, TiledI32Map::new);
                }
                for l in 0..field.num_layers {
                    dst[l].merge_max_from(&field.layers[l]);
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn has_layer_proximity(&self, layer: usize) -> bool {
        if self.bga_ball_columns.is_some() {
            return true;
        }
        let has_ov = layer < self.layer_proximity_costs.len()
            && !self.layer_proximity_costs[layer].is_empty();
        if has_ov {
            return true;
        }
        if self.base_layer_proximity
            .as_ref()
            .and_then(|b| b.get(layer))
            .map_or(false, |m| !m.is_empty())
        {
            return true;
        }
        for entry in &self.exempt_proximity_entries {
            if !entry.skips_layer(layer)
                && entry.layers.get(layer).map_or(false, |m| !m.is_empty())
            {
                return true;
            }
        }
        false
    }

    #[inline]
    pub(crate) fn get_exempt_layer_proximity_cost(&self, gx: i32, gy: i32, layer: usize) -> i32 {
        let mut res = 0i32;
        for entry in &self.exempt_proximity_entries {
            let c = entry.get_cost(gx, gy, layer);
            if c > res {
                res = c;
            }
        }
        res
    }

    #[inline]
    pub(crate) fn bga_ball_column_tile(
        &self,
        tx: i32,
        ty: i32,
    ) -> Option<&[BgaColCell; PROX_TILE_CELLS]> {
        self.bga_ball_columns.as_ref().and_then(|m| m.tile_slice(tx, ty))
    }

    #[inline]
    pub(crate) fn base_layer_proximity_tile(
        &self,
        layer: usize,
        tx: i32,
        ty: i32,
    ) -> Option<&[i32; PROX_TILE_CELLS]> {
        self.base_layer_proximity
            .as_ref()
            .and_then(|b| b.get(layer))
            .and_then(|m| m.tile_slice(tx, ty))
    }

    /// Hoisted 3x3 raw blocked bitmask (`blocked_bitmap | static_blocked_bitmap`)
    /// around `(cx, cy)` on `layer`, or `None` if either bitmap crosses a dense boundary.
    #[inline]
    pub(crate) fn hoist_blocked_3x3(&self, cx: i32, cy: i32, layer: usize) -> Option<u16> {
        let m_dyn = self.blocked_bitmap.mask_3x3(cx, cy, layer)?;
        if self.static_blocked_bitmap.is_layer_empty(layer) {
            return Some(m_dyn);
        }
        let m_stat = self.static_blocked_bitmap.mask_3x3(cx, cy, layer)?;
        Some(m_dyn | m_stat)
    }

    /// True if `(cx, cy)` is within 1 grid cell of any BGA exclusion zone.
    #[inline]
    pub(crate) fn is_near_bga_zone(&self, cx: i32, cy: i32) -> bool {
        let cx64 = cx as i64;
        let cy64 = cy as i64;
        self.bga_zones.iter().any(|&(min_gx, min_gy, max_gx, max_gy)| {
            cx64 >= (min_gx as i64) - 1
                && cx64 <= (max_gx as i64) + 1
                && cy64 >= (min_gy as i64) - 1
                && cy64 <= (max_gy as i64) + 1
        })
    }

    #[inline]
    pub(crate) fn is_blocked_hoisted(
        &self,
        gx: i32,
        gy: i32,
        layer: usize,
        has_bga: bool,
        has_st: bool,
    ) -> bool {
        if self.blocked_bitmap.test(gx, gy, layer)
            || self.static_blocked_bitmap.test(gx, gy, layer)
        {
            return !(has_st && self.source_target_cells[layer].contains(&pack_xy(gx, gy)));
        }
        if !has_bga {
            return false;
        }
        let in_bga_zone = self.bga_zones.iter().any(|&(min_gx, min_gy, max_gx, max_gy)| {
            gx >= min_gx && gx <= max_gx && gy >= min_gy && gy <= max_gy
        });
        if in_bga_zone {
            return !self.allowed_cells.contains(&pack_xy(gx, gy));
        }
        false
    }
}

/// Word-parallel horizontal bit smearing of a u128 row by +/- `hw` bits.
/// For each bit `k` set in `w`, sets all bits in `[k - hw ..= k + hw]`.
/// Overflow-safe for `rc <= 32` (active bits live in `[0 .. 64 + 2*rc) <= 128`).
#[inline]
fn smear_u128_both(w: u128, hw: u32) -> u128 {
    if hw == 0 {
        return w;
    }
    let mut wl = w;
    let mut wr = w;
    let mut step = 1u32;
    let mut rem = hw;
    while rem > 0 {
        let s = step.min(rem);
        wl |= wl << s;
        wr |= wr >> s;
        rem -= s;
        step <<= 1;
    }
    wl | wr
}

struct DiskStencil {
    r_bits: u64,
    rc: i32,
    /// For diagonal unit steps (|dx|=1, |dy|=1), at most ONE integer `m >= 0`
    /// satisfies `2*(m+0.5)^2 <= r^2 < 2*(m+0.5)^2 + 0.5` (cells strictly
    /// closer to the diagonal midpoint than either endpoint).
    diag_extra_m: Option<i32>,
    /// Active `(dy_idx, hw)` pairs where `dy = dy_idx as i32 - rc` has at least
    /// one integer `dx` with `dx^2 + dy^2 <= r^2` (`hw = max |dx| >= 0`).
    active_rows: Vec<(usize, u32)>,
}

impl DiskStencil {
    fn new(r: f64) -> Self {
        let r2 = r * r;
        let rc = r.ceil() as i32;
        let mut active_rows = Vec::with_capacity((2 * rc + 1) as usize);
        for (dy_idx, dy) in (-rc..=rc).enumerate() {
            let dy_f = dy as f64;
            let rem = r2 - dy_f * dy_f;
            if rem < 0.0 {
                continue;
            }
            let mut hw = rem.sqrt().floor() as i32;
            // Guard float sqrt rounding against exact f64 comparison `dx^2 + dy^2 <= r2`.
            while hw >= 0 && ((hw as f64) * (hw as f64) + dy_f * dy_f) > r2 {
                hw -= 1;
            }
            while (((hw + 1) as f64) * ((hw + 1) as f64) + dy_f * dy_f) <= r2 {
                hw += 1;
            }
            if hw >= 0 {
                active_rows.push((dy_idx, hw as u32));
            }
        }
        let mut diag_extra_m = None;
        if r2 >= 0.5 {
            let m0 = ((r2 * 0.5).sqrt() - 0.5).floor().max(0.0) as i32;
            for m in [m0, m0 + 1] {
                let d2_mid = 2.0 * (m as f64 + 0.5) * (m as f64 + 0.5);
                if d2_mid <= r2 && r2 < d2_mid + 0.5 {
                    diag_extra_m = Some(m);
                    break;
                }
            }
        }
        Self { r_bits: r.to_bits(), rc, diag_extra_m, active_rows }
    }
}

/// Exact lazy 64x64 tiled Minkowski-dilated obstacle view for a single A*
/// search (`GridSearch`). Computes each 64x64 tile (512 bytes) on first touch
/// by combining `blocked_bitmap | static_blocked_bitmap`, applying
/// `source_target_cells`, `bga_zones \ allowed_cells`, and `overflow` per tile,
/// then dilating by `r` with word-parallel u128 bit-smearing.
///
/// Turns O(r^2) swept-capsule `segment_blocked` checks into O(1) (1..3 single-
/// bit loads) while remaining 100% bit-for-bit identical to
/// `GridObstacleMap::segment_blocked` for all unit-grid and point queries.
pub(crate) struct CellBlockProbe {
    xy_key: u64,
    dyn_wb: Option<(usize, u32)>,
    sta_wb: Option<(usize, u32)>,
    has_static: bool,
    bga_blocked: bool,
}

impl CellBlockProbe {
    #[inline(always)]
    pub(crate) fn is_blocked_at(&self, obs: &GridObstacleMap, layer: usize, has_st: bool) -> bool {
        if let Some((w_off, bit)) = self.dyn_wb {
            let hit = (obs.blocked_bitmap.bits[layer * obs.blocked_bitmap.words_per_layer + w_off]
                >> bit)
                & 1
                != 0;
            if hit {
                return if !has_st {
                    true
                } else {
                    self.check_st_exempt(obs, layer)
                };
            }
            if !self.has_static {
                return self.bga_blocked;
            }
            if let Some((sw_off, sbit)) = self.sta_wb {
                let shit = (obs.static_blocked_bitmap.bits
                    [layer * obs.static_blocked_bitmap.words_per_layer + sw_off]
                    >> sbit)
                    & 1
                    != 0;
                if shit {
                    return if !has_st {
                        true
                    } else {
                        self.check_st_exempt(obs, layer)
                    };
                }
                return self.bga_blocked;
            }
        }
        self.is_blocked_at_slow(obs, layer, has_st)
    }

    #[cold]
    #[inline(never)]
    fn check_st_exempt(&self, obs: &GridObstacleMap, layer: usize) -> bool {
        !obs.source_target_cells[layer].contains(&self.xy_key)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn is_blocked_at_slow(&self, obs: &GridObstacleMap, layer: usize, has_st: bool) -> bool {
        let dyn_hit = match self.dyn_wb {
            Some((w_off, bit)) => {
                (obs.blocked_bitmap.bits[layer * obs.blocked_bitmap.words_per_layer + w_off] >> bit) & 1 != 0
            }
            None => {
                let ov = &obs.blocked_bitmap.overflow[layer];
                !ov.is_empty() && ov.contains(&self.xy_key)
            }
        };
        let sta_hit = if dyn_hit {
            true
        } else if !self.has_static {
            false
        } else {
            match self.sta_wb {
                Some((w_off, bit)) => {
                    (obs.static_blocked_bitmap.bits[layer * obs.static_blocked_bitmap.words_per_layer + w_off] >> bit) & 1 != 0
                }
                None => {
                    let ov = &obs.static_blocked_bitmap.overflow[layer];
                    !ov.is_empty() && ov.contains(&self.xy_key)
                }
            }
        };
        if sta_hit {
            return !(has_st && obs.source_target_cells[layer].contains(&self.xy_key));
        }
        self.bga_blocked
    }
}

impl GridObstacleMap {
    #[inline]
    pub(crate) fn has_static_blocked(&self) -> bool {
        !self.static_blocked_bitmap.is_completely_empty()
    }

    #[inline]
    pub(crate) fn has_free_vias(&self) -> bool {
        !self.free_via_positions.is_empty()
    }

    #[inline]
    pub(crate) fn has_static_via(&self) -> bool {
        !self.static_via_bitmap.is_completely_empty()
    }

    #[inline]
    pub(crate) fn has_stub_exempt(&self) -> bool {
        self.endpoint_exempt_radius > 0 && !self.endpoint_exempt_positions.is_empty()
    }

    /// Wave 71A: Fast via-blocked check with hoisted `has_static_via` & `has_bga` flags.
    #[inline(always)]
    pub(crate) fn is_via_blocked_rung_fast(
        &self,
        gx: i32,
        gy: i32,
        rung: usize,
        has_static_via: bool,
        has_bga: bool,
    ) -> bool {
        if self.active_via_mask(rung).is_set(gx, gy) {
            return true;
        }
        if has_static_via && self.static_via_bitmap.test(gx, gy, 0) {
            return true;
        }
        if has_bga {
            let key = pack_xy(gx, gy);
            for (min_gx, min_gy, max_gx, max_gy) in &self.bga_zones {
                if gx >= *min_gx && gx <= *max_gx && gy >= *min_gy && gy <= *max_gy {
                    return !self.allowed_cells.contains(&key);
                }
            }
        }
        false
    }

    /// Precompute position-only blocking coordinates once for multi-layer via
    /// fan-out at `(gx, gy)` (eliminates 7x repeated word_and_bit + BGA scans on 8L).
    #[inline]
    pub(crate) fn cell_block_probe(&self, gx: i32, gy: i32, has_bga: bool) -> CellBlockProbe {
        self.cell_block_probe_fast(gx, gy, has_bga, self.has_static_blocked())
    }

    #[inline]
    pub(crate) fn cell_block_probe_fast(
        &self,
        gx: i32,
        gy: i32,
        has_bga: bool,
        has_static: bool,
    ) -> CellBlockProbe {
        let xy_key = pack_xy(gx, gy);
        let dyn_wb = self.blocked_bitmap.word_and_bit(gx, gy);
        let sta_wb = if has_static {
            self.static_blocked_bitmap.word_and_bit(gx, gy)
        } else {
            None
        };
        let bga_blocked = if !has_bga {
            false
        } else {
            let in_bga = self.bga_zones.iter().any(|(min_gx, min_gy, max_gx, max_gy)| {
                gx >= *min_gx && gx <= *max_gx && gy >= *min_gy && gy <= *max_gy
            });
            in_bga && !self.allowed_cells.contains(&xy_key)
        };
        CellBlockProbe { xy_key, dyn_wb, sta_wb, has_static, bga_blocked }
    }
}

pub(crate) struct DilatedObstacleView {
    raw_tiles: Vec<[u64; 64]>,
    raw_index: FxHashMap<u64, u32>,
    dil_tiles: Vec<[u64; 64]>,
    dil_index: FxHashMap<(u64, u64), u32>,
    stencils: Vec<DiskStencil>,
    overflow_by_tile: FxHashMap<u64, Vec<(u8, u8)>>,
    st_by_tile: FxHashMap<u64, Vec<(u8, u8)>>,
    bga_bbox: Option<(i32, i32, i32, i32)>,
    last_raw_key: u64,
    last_raw_idx: u32,
    last_dil_key: (u64, u64),
    last_dil_idx: u32,
}

impl DilatedObstacleView {
    pub(crate) fn new(obs: &GridObstacleMap) -> Self {
        let mut overflow_by_tile: FxHashMap<u64, Vec<(u8, u8)>> = FxHashMap::default();
        let mut st_by_tile: FxHashMap<u64, Vec<(u8, u8)>> = FxHashMap::default();
        for l in 0..obs.num_layers {
            for &key in obs.blocked_bitmap.overflow[l]
                .iter()
                .chain(obs.static_blocked_bitmap.overflow[l].iter())
            {
                let (x, y) = unpack_xy(key);
                let tk = Self::tile_key(x >> 6, y >> 6, l);
                overflow_by_tile
                    .entry(tk)
                    .or_default()
                    .push(((x & 63) as u8, (y & 63) as u8));
            }

            for &key in &obs.source_target_cells[l] {
                let (x, y) = unpack_xy(key);
                let tk = Self::tile_key(x >> 6, y >> 6, l);
                st_by_tile
                    .entry(tk)
                    .or_default()
                    .push(((x & 63) as u8, (y & 63) as u8));
            }
        }
        let mut bga_bbox: Option<(i32, i32, i32, i32)> = None;
        for &(x0, y0, x1, y1) in &obs.bga_zones {
            bga_bbox = Some(match bga_bbox {
                None => (x0, y0, x1, y1),
                Some((ax0, ay0, ax1, ay1)) => (ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)),
            });
        }
        Self {
            raw_tiles: Vec::new(),
            raw_index: FxHashMap::default(),
            dil_tiles: Vec::new(),
            dil_index: FxHashMap::default(),
            stencils: Vec::new(),
            overflow_by_tile,
            st_by_tile,
            bga_bbox,
            last_raw_key: u64::MAX,
            last_raw_idx: u32::MAX,
            last_dil_key: (u64::MAX, u64::MAX),
            last_dil_idx: u32::MAX,
        }
    }

    #[inline]
    fn tile_key(tx: i32, ty: i32, layer: usize) -> u64 {
        let ux = (tx as u64) & 0x0FFF_FFFF;
        let uy = (ty as u64) & 0x0FFF_FFFF;
        (ux << 36) | (uy << 8) | (layer as u64 & 0xFF)
    }

    #[inline]
    fn bbox_overlaps_tile(bb: Option<(i32, i32, i32, i32)>, bx: i64, by: i64) -> bool {
        match bb {
            Some((x0, y0, x1, y1)) => {
                let bx1 = bx + 63;
                let by1 = by + 63;
                bx1 >= x0 as i64 && bx <= x1 as i64 && by1 >= y0 as i64 && by <= y1 as i64
            }
            None => false,
        }
    }

    fn get_or_build_raw_tile(&mut self, obs: &GridObstacleMap, tx: i32, ty: i32, layer: usize) -> u32 {
        let key = Self::tile_key(tx, ty, layer);
        if key == self.last_raw_key && self.last_raw_idx != u32::MAX {
            return self.last_raw_idx;
        }
        if let Some(&idx) = self.raw_index.get(&key) {
            self.last_raw_key = key;
            self.last_raw_idx = idx;
            return idx;
        }
        // Use i64 tile origins so halo tiles adjacent to i32::MAX/i32::MIN
        // never wrap around to the opposite end of coordinate space.
        let base_x = (tx as i64) << 6;
        let base_y = (ty as i64) << 6;
        let mut obs_bits = [0u64; 64];
        for ly in 0..64 {
            let y = base_y + ly as i64;
            obs_bits[ly] = obs.blocked_bitmap.extract_u64_row(layer, y, base_x)
                | obs.static_blocked_bitmap.extract_u64_row(layer, y, base_x);
        }
        if !self.overflow_by_tile.is_empty() {
            if let Some(ov_cells) = self.overflow_by_tile.get(&key) {
                for &(lx, ly) in ov_cells {
                    obs_bits[ly as usize] |= 1u64 << lx;
                }
            }
        }
        let mut eff = obs_bits;
        if !self.st_by_tile.is_empty() {
            if let Some(st_cells) = self.st_by_tile.get(&key) {
                for &(lx, ly) in st_cells {
                    eff[ly as usize] &= !(1u64 << lx);
                }
            }
        }
        if Self::bbox_overlaps_tile(self.bga_bbox, base_x, base_y) {
            let mut bga_bits = [0u64; 64];
            let mut any_bga = false;
            for &(zx0, zy0, zx1, zy1) in &obs.bga_zones {
                let ix0 = base_x.max(zx0 as i64);
                let ix1 = (base_x + 63).min(zx1 as i64);
                let iy0 = base_y.max(zy0 as i64);
                let iy1 = (base_y + 63).min(zy1 as i64);
                if ix0 <= ix1 && iy0 <= iy1 {
                    any_bga = true;
                    let lx0 = (ix0 - base_x) as u32;
                    let n = (ix1 - ix0 + 1) as u32;
                    let row_mask = (if n == 64 { !0u64 } else { (1u64 << n) - 1 }) << lx0;
                    for y in iy0..=iy1 {
                        bga_bits[(y - base_y) as usize] |= row_mask;
                    }
                }
            }
            if any_bga {
                for ly in 0..64 {
                    let mut cand = bga_bits[ly] & !obs_bits[ly];
                    if cand == 0 {
                        continue;
                    }
                    let y = (base_y + ly as i64) as i32;
                    let mut blocked_bga = cand;
                    while cand != 0 {
                        let lx = cand.trailing_zeros();
                        cand &= cand - 1;
                        if obs.allowed_cells.contains(&pack_xy((base_x + lx as i64) as i32, y)) {
                            blocked_bga &= !(1u64 << lx);
                        }
                    }
                    eff[ly] |= blocked_bga;
                }
            }
        }
        let idx = self.raw_tiles.len() as u32;
        self.raw_tiles.push(eff);
        self.raw_index.insert(key, idx);
        self.last_raw_key = key;
        self.last_raw_idx = idx;
        idx
    }

    #[inline]
    pub(crate) fn is_raw_blocked(&mut self, obs: &GridObstacleMap, gx: i32, gy: i32, layer: usize) -> bool {
        if layer >= obs.num_layers {
            return true;
        }
        let idx = self.get_or_build_raw_tile(obs, gx >> 6, gy >> 6, layer);
        (self.raw_tiles[idx as usize][(gy & 63) as usize] >> (gx & 63)) & 1 != 0
    }

    #[inline]
    fn get_stencil_idx(&mut self, r: f64) -> usize {
        let r_bits = r.to_bits();
        for (i, s) in self.stencils.iter().enumerate() {
            if s.r_bits == r_bits {
                return i;
            }
        }
        let i = self.stencils.len();
        self.stencils.push(DiskStencil::new(r));
        i
    }

    fn get_or_build_dilated_tile(
        &mut self,
        obs: &GridObstacleMap,
        tx: i32,
        ty: i32,
        layer: usize,
        stencil_idx: usize,
    ) -> u32 {
        let r_bits = self.stencils[stencil_idx].r_bits;
        let tkey = Self::tile_key(tx, ty, layer);
        let dkey = (tkey, r_bits);
        if dkey == self.last_dil_key && self.last_dil_idx != u32::MAX {
            return self.last_dil_idx;
        }
        if let Some(&idx) = self.dil_index.get(&dkey) {
            self.last_dil_key = dkey;
            self.last_dil_idx = idx;
            return idx;
        }

        let rc = self.stencils[stencil_idx].rc;
        let rc_u = rc as usize;
        // Fetch 3x3 raw tile indices covering [base_x - rc .. base_x + 64 + rc) x [base_y - rc .. base_y + 64 + rc)
        let mut ridx = [[0u32; 3]; 3];
        for dty in 0..3i32 {
            for dtx in 0..3i32 {
                ridx[dty as usize][dtx as usize] =
                    self.get_or_build_raw_tile(obs, tx + dtx - 1, ty + dty - 1, layer);
            }
        }

        let total_h = 64 + 2 * rc_u;
        let mut src_rows = [0u128; 128];
        let right_mask = if rc >= 64 { !0u64 } else { (1u64 << rc) - 1 };
        let left_shift = 64 - rc;
        let mut any_nonzero = 0u128;

        for ry in 0..total_h {
            let rel_y = ry as i32 - rc; // in [-rc .. 64 + rc)
            let (dty, ly) = if rel_y < 0 {
                (0usize, (rel_y + 64) as usize)
            } else if rel_y < 64 {
                (1usize, rel_y as usize)
            } else {
                (2usize, (rel_y - 64) as usize)
            };
            let w_left = self.raw_tiles[ridx[dty][0] as usize][ly];
            let w_mid = self.raw_tiles[ridx[dty][1] as usize][ly];
            let w_right = self.raw_tiles[ridx[dty][2] as usize][ly];
            let row = ((w_left >> left_shift) as u128)
                | ((w_mid as u128) << rc)
                | (((w_right & right_mask) as u128) << (rc + 64));
            src_rows[ry] = row;
            any_nonzero |= row;
        }

        let mut out = [0u64; 64];
        if any_nonzero != 0 {
            let active_rows = &self.stencils[stencil_idx].active_rows;
            for &(dy_idx, hw) in active_rows {
                for ly in 0..64 {
                    let w = src_rows[ly + dy_idx];
                    if w != 0 {
                        let smeared = smear_u128_both(w, hw);
                        out[ly] |= (smeared >> rc) as u64;
                    }
                }
            }
        }

        let idx = self.dil_tiles.len() as u32;
        self.dil_tiles.push(out);
        self.dil_index.insert(dkey, idx);
        self.last_dil_key = dkey;
        self.last_dil_idx = idx;
        idx
    }

    #[inline]
    fn reachability_rows(
        &mut self,
        obs: &GridObstacleMap,
        tx: i32,
        ty: i32,
        layer: usize,
        r: f64,
    ) -> &[u64; 64] {
        if r > 0.0 && r.is_finite() && r <= 32.0 {
            let s = self.get_stencil_idx(r);
            let i = self.get_or_build_dilated_tile(obs, tx, ty, layer, s) as usize;
            &self.dil_tiles[i]
        } else {
            let i = self.get_or_build_raw_tile(obs, tx, ty, layer) as usize;
            &self.raw_tiles[i]
        }
    }

    #[inline]
    fn point_blocked_r(&mut self, obs: &GridObstacleMap, gx: i32, gy: i32, layer: usize, stencil_idx: usize) -> bool {
        let idx = self.get_or_build_dilated_tile(obs, gx >> 6, gy >> 6, layer, stencil_idx);
        (self.dil_tiles[idx as usize][(gy & 63) as usize] >> (gx & 63)) & 1 != 0
    }

    /// Hoist dilated tile lookup and current-point block check once per popped
    /// node when `all_in_node_tile` holds (`cx & 63 in 1..=62`, `cy & 63 in 1..=62`).
    /// Returns `(dil_tile_idx, cur_pt_blocked, diag_extra_m)`.
    #[inline]
    pub(crate) fn hoist_tile_step(
        &mut self,
        obs: &GridObstacleMap,
        cx: i32,
        cy: i32,
        layer: usize,
        r: f64,
    ) -> (usize, bool, Option<i32>) {
        let s_idx = self.get_stencil_idx(r);
        let didx = self.get_or_build_dilated_tile(obs, cx >> 6, cy >> 6, layer, s_idx) as usize;
        let cur_blocked = (self.dil_tiles[didx][(cy & 63) as usize] >> (cx & 63)) & 1 != 0;
        let diag_extra_m = self.stencils[s_idx].diag_extra_m;
        (didx, cur_blocked, diag_extra_m)
    }

    /// Fast in-tile unit-step check paired with `hoist_tile_step`.
    /// Caller guarantees `(cx, cy)` and `(cx+dx, cy+dy)` lie in tile `didx` and `|dx|<=1, |dy|<=1`.
    #[inline]
    pub(crate) fn segment_blocked_hoisted(
        &mut self,
        obs: &GridObstacleMap,
        didx: usize,
        cur_pt_blocked: bool,
        diag_extra_m: Option<i32>,
        cx: i32,
        cy: i32,
        dx: i32,
        dy: i32,
        layer: usize,
        r: f64,
    ) -> bool {
        if cur_pt_blocked {
            return true;
        }
        let nlx = (cx & 63) + dx;
        let nly = (cy & 63) + dy;
        if (self.dil_tiles[didx][nly as usize] >> nlx) & 1 != 0 {
            return true;
        }
        if dx != 0 && dy != 0 {
            if let Some(m) = diag_extra_m {
                let p1 = cx.checked_add((1 + m) * dx).zip(cy.checked_sub(m * dy));
                let p2 = cx.checked_sub(m * dx).zip(cy.checked_add((1 + m) * dy));
                if let Some((x1, y1)) = p1 {
                    if self.is_raw_blocked(obs, x1, y1, layer) {
                        return true;
                    }
                }
                if let Some((x2, y2)) = p2 {
                    if self.is_raw_blocked(obs, x2, y2, layer) {
                        return true;
                    }
                }
                if p1.is_none() || p2.is_none() {
                    return obs.segment_blocked(cx, cy, cx + dx, cy + dy, layer, r);
                }
            }
        }
        false
    }

    /// Exact unit-step / point `segment_blocked` query (bit-for-bit identical
    /// to `GridObstacleMap::segment_blocked` for `|gx2-gx1| <= 1, |gy2-gy1| <= 1`).
    #[inline]
    pub(crate) fn segment_blocked(
        &mut self,
        obs: &GridObstacleMap,
        gx1: i32,
        gy1: i32,
        gx2: i32,
        gy2: i32,
        layer: usize,
        r: f64,
    ) -> bool {
        if layer >= obs.num_layers {
            return true;
        }
        if !(r > 0.0) {
            return obs.is_blocked(gx2, gy2, layer);
        }
        let dx = gx2 as i64 - gx1 as i64;
        let dy = gy2 as i64 - gy1 as i64;
        // Fallback for non-unit segments or extreme/non-finite radii (>32 cells)
        if dx.abs() > 1 || dy.abs() > 1 || !r.is_finite() || r > 32.0 {
            return obs.segment_blocked(gx1, gy1, gx2, gy2, layer, r);
        }
        let dx = dx as i32;
        let dy = dy as i32;
        let s_idx = self.get_stencil_idx(r);
        // Point check (via landing) or endpoint checks
        if self.point_blocked_r(obs, gx2, gy2, layer, s_idx) {
            return true;
        }
        if dx == 0 && dy == 0 {
            return false;
        }
        if self.point_blocked_r(obs, gx1, gy1, layer, s_idx) {
            return true;
        }
        // For orthogonal unit steps, endpoints are 100% exact.
        // For diagonal unit steps, at most ONE pair of midpoint-bisector cells can
        // lie within r of the midpoint while outside r of both endpoints.
        if dx != 0 && dy != 0 {
            if let Some(m) = self.stencils[s_idx].diag_extra_m {
                let p1 = gx1.checked_add((1 + m) * dx).zip(gy1.checked_sub(m * dy));
                let p2 = gx1.checked_sub(m * dx).zip(gy1.checked_add((1 + m) * dy));
                if let Some((x1, y1)) = p1 {
                    if self.is_raw_blocked(obs, x1, y1, layer) {
                        return true;
                    }
                }
                if let Some((x2, y2)) = p2 {
                    if self.is_raw_blocked(obs, x2, y2, layer) {
                        return true;
                    }
                }
                if p1.is_none() || p2.is_none() {
                    return obs.segment_blocked(gx1, gy1, gx2, gy2, layer, r);
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference implementation of the ORIGINAL per-cell segment_blocked loop,
    /// used to prove the word-at-a-time fast path is byte-identical.
    fn slow_segment_blocked(obs: &GridObstacleMap, gx1: i32, gy1: i32, gx2: i32, gy2: i32,
                            layer: usize, r: f64) -> bool {
        if r <= 0.0 {
            return obs.is_blocked(gx2, gy2, layer);
        }
        let r2 = r * r;
        let rc = r.ceil() as i32;
        let lo_x = gx1.min(gx2) - rc;
        let hi_x = gx1.max(gx2) + rc;
        let lo_y = gy1.min(gy2) - rc;
        let hi_y = gy1.max(gy2) + rc;
        let (ax, ay) = (gx1 as f64, gy1 as f64);
        let dx = (gx2 - gx1) as f64;
        let dy = (gy2 - gy1) as f64;
        let len2 = dx * dx + dy * dy;
        for cx in lo_x..=hi_x {
            for cy in lo_y..=hi_y {
                if !obs.is_blocked(cx, cy, layer) {
                    continue;
                }
                let px = cx as f64;
                let py = cy as f64;
                let d2 = if len2 <= 0.0 {
                    let ex = px - ax;
                    let ey = py - ay;
                    ex * ex + ey * ey
                } else {
                    let mut t = ((px - ax) * dx + (py - ay) * dy) / len2;
                    if t < 0.0 { t = 0.0; } else if t > 1.0 { t = 1.0; }
                    let ex = px - (ax + t * dx);
                    let ey = py - (ay + t * dy);
                    ex * ex + ey * ey
                };
                if d2 <= r2 {
                    return true;
                }
            }
        }
        false
    }

    /// Deterministic pseudo-random generator (xorshift) so the test is
    /// reproducible across runs.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn range(&mut self, lo: i32, hi: i32) -> i32 {
            lo + (self.next() % (hi - lo + 1) as u64) as i32
        }
    }

    /// The word-at-a-time fast path must be byte-identical to the per-cell
    /// loop on random maps with no BGA zones and no overflow cells. BIASED
    /// toward window edges and non-multiple-of-64 widths: a flat w*h bitmap
    /// has no per-row padding, so straddling words hold adjacent-row bits and
    /// query boxes near a window edge can extend past it -- both were real
    /// fast-path bugs (false block / false clear) that only fire under those
    /// coincidences.
    #[test]
    fn segment_blocked_fast_equals_slow() {
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for _trial in 0..400 {
            let num_layers = 1 + (rng.next() % 4) as usize;
            let mut obs = GridObstacleMap::new(num_layers);
            // Seed (0,0): window becomes [-128,128]^2 -> width/height 257,
            // which is NOT a multiple of 64 (rows straddle word boundaries).
            obs.add_blocked_cell(0, 0, 0);
            let n_blocked = rng.next() % 300;
            for _ in 0..n_blocked {
                // Bias some cells toward the window edges.
                let edge = rng.next() % 4 == 0;
                let gx = if edge { rng.range(-130, 130) } else { rng.range(-120, 120) };
                let gy = if edge { rng.range(-130, 130) } else { rng.range(-120, 120) };
                let layer = (rng.next() % num_layers as u64) as usize;
                obs.add_blocked_cell(gx, gy, layer);
            }
            let n_st = rng.next() % 6;
            for _ in 0..n_st {
                let gx = rng.range(-130, 130);
                let gy = rng.range(-130, 130);
                let layer = (rng.next() % num_layers as u64) as usize;
                obs.add_source_target_cell(gx, gy, layer);
            }
            for _ in 0..60 {
                let layer = (rng.next() % num_layers as u64) as usize;
                let r = match rng.next() % 7 {
                    0 => 0.0,
                    1 => 0.5,
                    2 => 1.0,
                    3 => 2.0,
                    4 => 3.0,
                    5 => 5.0,
                    _ => 8.0,
                };
                // Bias half the queries toward a window edge/corner so the
                // query box frequently extends past min/max.
                let near_edge = rng.next() % 2 == 0;
                let (gx1, gy1) = if near_edge {
                    let corner = match rng.next() % 4 {
                        0 => (-128i32, -128i32),
                        1 => (128i32, -128i32),
                        2 => (-128i32, 128i32),
                        _ => (128i32, 128i32),
                    };
                    (corner.0 + rng.range(-12, 12), corner.1 + rng.range(-12, 12))
                } else {
                    (rng.range(-120, 120), rng.range(-120, 120))
                };
                let gx2 = gx1 + rng.range(-30, 30);
                let gy2 = gy1 + rng.range(-30, 30);
                let fast = obs.segment_blocked(gx1, gy1, gx2, gy2, layer, r);
                let slow = slow_segment_blocked(&obs, gx1, gy1, gx2, gy2, layer, r);
                assert_eq!(fast, slow,
                    "segment_blocked mismatch trial={} seg=({},{})->({},{}) layer={} r={}",
                    _trial, gx1, gy1, gx2, gy2, layer, r);
            }
        }
    }

    /// The fast path must fall back to the per-cell loop (identical results)
    /// when overflow cells are present.
    #[test]
    fn segment_blocked_overflow_fallback_equals_slow() {
        let mut obs = GridObstacleMap::new(2);
        obs.add_blocked_cell(5, 5, 0);
        obs.add_blocked_cell(100000, 100000, 0); // forces overflow on layer 0
        for r in [1.0f64, 2.0, 3.0] {
            for seg in [(0i32, 0i32, 10i32, 10i32), (5, 5, 5, 5), (-5, -5, 5, 5)] {
                let fast = obs.segment_blocked(seg.0, seg.1, seg.2, seg.3, 0, r);
                let slow = slow_segment_blocked(&obs, seg.0, seg.1, seg.2, seg.3, 0, r);
                assert_eq!(fast, slow, "overflow fallback mismatch seg={:?} r={}", seg, r);
            }
        }
    }

    /// The fast path must fall back to the per-cell loop (identical results)
    /// when BGA zones are present.
    #[test]
    fn segment_blocked_bga_fallback_equals_slow() {
        let mut obs = GridObstacleMap::new(2);
        obs.add_blocked_cell(5, 5, 0);
        obs.bga_zones.push((0, 0, 20, 20));
        obs.allowed_cells.insert(pack_xy(5, 5));
        for r in [1.0f64, 3.0] {
            for seg in [(0i32, 0i32, 10i32, 10i32), (5i32, 5i32, 5i32, 5i32)] {
                let fast = obs.segment_blocked(seg.0, seg.1, seg.2, seg.3, 0, r);
                let slow = slow_segment_blocked(&obs, seg.0, seg.1, seg.2, seg.3, 0, r);
                assert_eq!(fast, slow, "bga fallback mismatch seg={:?} r={}", seg, r);
            }
        }
    }
    /// Regression: adjacent-row bits in a straddling word must be masked out.
    /// Window width is NOT a multiple of 64 (257), so rows straddle word
    /// boundaries. A blocked cell at the END of row y-1 near max_x sits in the
    /// same word as row y's right-edge cells; an unmasked decode misattributes
    /// it to row y and reports a FALSE BLOCK when the query box touches the
    /// right edge.
    #[test]
    fn segment_blocked_adjacent_row_mask() {
        // Seed (0,0) -> window [-128,128]^2, width=257 (257 % 64 = 1).
        let mut obs = GridObstacleMap::new(2);
        obs.add_blocked_cell(0, 0, 0);
        // Blocked cell at END of row y-1 (gy=-128), right edge gx=128=max_x.
        obs.add_blocked_cell(128, -128, 0);
        // Query box on row y=-127 touching the right edge: segment
        // (-120,-127)->(126,-127), r=2 -> box x in [-122,128], y in [-129,-125].
        // Pre-fix this returned true (false block); slow path returns false.
        let fast = obs.segment_blocked(-120, -127, 126, -127, 0, 2.0);
        let slow = slow_segment_blocked(&obs, -120, -127, 126, -127, 0, 2.0);
        assert_eq!(fast, slow,
            "adjacent-row false block: fast={} slow={}", fast, slow);
        assert!(!fast, "the blocked cell is on row -128, not row -127");
    }

    /// Regression: a query box extending past a window edge must still scan
    /// its in-window portion (clamp), not skip the whole row. Window width is
    /// NOT a multiple of 64. A blocked cell at the START of row y+1 near min_x
    /// is inside the window; a query on row y whose box extends left of min_x
    /// used to skip row y+1 entirely and report a FALSE CLEAR.
    #[test]
    fn segment_blocked_window_edge_clamp() {
        // Seed (0,0) -> window [-128,128]^2.
        let mut obs = GridObstacleMap::new(2);
        obs.add_blocked_cell(0, 0, 0);
        // Blocked cell at START of row y+1 (gy=-126), left edge gx=-128=min_x.
        obs.add_blocked_cell(-128, -126, 0);
        // Query on row y=-127 whose box extends left of min_x: segment
        // (-126,-127)->(120,-127), r=3 -> box x in [-129,123], y in [-130,-124].
        // The blocked cell at (-128,-126) is within r=3 of the segment.
        // Pre-fix this returned false (false clear); slow path returns true.
        let fast = obs.segment_blocked(-126, -127, 120, -127, 0, 3.0);
        let slow = slow_segment_blocked(&obs, -126, -127, 120, -127, 0, 3.0);
        assert_eq!(fast, slow,
            "window-edge false clear: fast={} slow={}", fast, slow);
        assert!(fast, "the blocked cell at (-128,-126) is within r=3 of the segment");
    }

    /// 10,000+ trial fuzz parity test: `DilatedObstacleView::segment_blocked`
    /// MUST be bit-for-bit identical to `slow_segment_blocked` across random
    /// dynamic/static bitmaps, non-integer corner-cut radii (0.05..12.0),
    /// source_target_cells overrides, BGA zones + allowed_cells, tile edges,
    /// negative coordinates, and overflow cells.
    #[test]
    fn dilated_view_10k_fuzz_equals_slow() {
        let mut rng = Rng(0xD1A7_E570_1234_5678);
        let radii = [
            0.0f64, 0.05, 0.5, 0.7071, 0.71, 0.8, 0.99, 1.0,
            1.414, 1.5, 2.12, 2.2, 2.24, 3.0, 3.54, 4.95, 5.0, 7.9, 8.0, 12.3,
        ];
        let mut checked = 0usize;
        for trial in 0..200 {
            let num_layers = 1 + (rng.next() % 3) as usize;
            let mut obs = GridObstacleMap::new(num_layers);
            obs.add_blocked_cell(0, 0, 0);
            let n_dyn = rng.next() % 180;
            for _ in 0..n_dyn {
                let gx = rng.range(-140, 140);
                let gy = rng.range(-140, 140);
                let layer = (rng.next() % num_layers as u64) as usize;
                obs.add_blocked_cell(gx, gy, layer);
            }
            let n_stat = rng.next() % 120;
            for _ in 0..n_stat {
                let gx = rng.range(-140, 140);
                let gy = rng.range(-140, 140);
                let layer = (rng.next() % num_layers as u64) as usize;
                obs.add_static_blocked_cell(gx, gy, layer);
            }
            if trial % 4 == 0 {
                // Inject overflow cell far outside window
                obs.add_blocked_cell(200_000, 200_000, 0);
            }
            if trial % 3 == 0 {
                // Inject BGA zone with some allowed_cells
                let zx0 = rng.range(-80, 40);
                let zy0 = rng.range(-80, 40);
                let zx1 = zx0 + rng.range(5, 35);
                let zy1 = zy0 + rng.range(5, 35);
                obs.set_bga_zone(zx0, zy0, zx1, zy1);
                for _ in 0..25 {
                    obs.add_allowed_cell(rng.range(zx0, zx1), rng.range(zy0, zy1));
                }
            }
            let n_st = rng.next() % 10;
            for _ in 0..n_st {
                let gx = rng.range(-140, 140);
                let gy = rng.range(-140, 140);
                let layer = (rng.next() % num_layers as u64) as usize;
                obs.add_source_target_cell(gx, gy, layer);
            }

            let mut view = DilatedObstacleView::new(&obs);
            for _ in 0..60 {
                let layer = (rng.next() % num_layers as u64) as usize;
                let r = radii[(rng.next() as usize) % radii.len()];
                // Bias half the queries toward tile boundaries (-64, 0, 64)
                let (gx1, gy1) = if rng.next() % 2 == 0 {
                    let bx = match rng.next() % 4 { 0 => -64, 1 => 0, 2 => 64, _ => 128 };
                    let by = match rng.next() % 4 { 0 => -64, 1 => 0, 2 => 64, _ => -128 };
                    (bx + rng.range(-4, 4), by + rng.range(-4, 4))
                } else {
                    (rng.range(-135, 135), rng.range(-135, 135))
                };
                let d_idx = (rng.next() % 9) as i32;
                let (dx, dy) = match d_idx {
                    0 => (0, 0),
                    1 => (1, 0),
                    2 => (-1, 0),
                    3 => (0, 1),
                    4 => (0, -1),
                    5 => (1, 1),
                    6 => (1, -1),
                    7 => (-1, 1),
                    _ => (-1, -1),
                };
                let gx2 = gx1 + dx;
                let gy2 = gy1 + dy;
                let fast = view.segment_blocked(&obs, gx1, gy1, gx2, gy2, layer, r);
                let slow = slow_segment_blocked(&obs, gx1, gy1, gx2, gy2, layer, r);
                assert_eq!(
                    fast, slow,
                    "DilatedObstacleView mismatch trial={} seg=({},{})->({},{}) layer={} r={}",
                    trial, gx1, gy1, gx2, gy2, layer, r
                );
                let direct = obs.segment_blocked(gx1, gy1, gx2, gy2, layer, r);
                assert_eq!(
                    direct, slow,
                    "GridObstacleMap::segment_blocked mismatch trial={} seg=({},{})->({},{}) layer={} r={}",
                    trial, gx1, gy1, gx2, gy2, layer, r
                );
                checked += 1;
            }
        }
        assert!(checked >= 10_000);
    }

    /// Dynamic via bitmap + rungs + Arc static clone must stay strictly synced
    /// across add/remove/refcount/freeze/clone operations.
    #[test]
    fn dynamic_via_bitmap_and_arc_clone_sync() {
        let mut obs = GridObstacleMap::new(2);
        obs.add_blocked_via(10, 20);
        obs.add_blocked_via(10, 20);
        assert!(obs.is_via_blocked(10, 20));
        obs.remove_blocked_via_rung(0, 10, 20);
        assert!(obs.is_via_blocked(10, 20)); // refcount still 1
        obs.remove_blocked_via_rung(0, 10, 20);
        assert!(!obs.is_via_blocked(10, 20)); // refcount 0

        // Rung 1 independent tracking
        obs.add_blocked_via_rung(1, 30, 40);
        assert!(obs.is_via_blocked_rung(30, 40, 1));
        assert!(!obs.is_via_blocked(30, 40));
        obs.remove_blocked_via_rung(1, 30, 40);
        assert!(!obs.is_via_blocked_rung(30, 40, 1));

        // Freeze + Arc clone_fresh sharing + independent CoW mutation
        obs.add_blocked_cell(5, 6, 0);
        obs.add_blocked_via(7, 8);
        obs.freeze_dynamic_to_static();
        let mut c1 = obs.clone_fresh();
        assert!(c1.is_blocked(5, 6, 0));
        assert!(c1.is_via_blocked(7, 8));
        c1.add_static_blocked_cell(50, 50, 0);
        assert!(c1.is_blocked(50, 50, 0));
        assert!(!obs.is_blocked(50, 50, 0)); // Arc::make_mut preserved parent
    }

    /// Codex #35 §3.5 regression: refcount > u16::MAX (65,535) must NEVER
    /// saturate or prematurely unblock copper on inc/dec/span/merge.
    #[test]
    fn wave28a_span_tx_cache_and_simd_remove_fuzz_parity() {
        let collect_counts = |rc: &TiledRefCount| -> Vec<(i32, i32, u64)> {
            let mut v = Vec::new();
            rc.for_each_set(|x, y, c| v.push((x, y, c)));
            v.sort_unstable();
            v
        };
        let mut fast = TiledRefCount::new();
        let mut slow = TiledRefCount::new();
        let mut seed: u64 = 0x5EED_28A0_1234_5678;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };

        // Phase 1: sorted dense moat-like blocks (full-16 columns + partial edges + negative coords)
        let mut add_sl: Vec<i32> = Vec::new();
        let mut rem_sl: Vec<i32> = Vec::new();
        for _ in 0..12 {
            let x0 = (next_u32() % 200) as i32 - 80;
            let w = (next_u32() % 48) as i32 + 1;
            let y0 = (next_u32() % 200) as i32 - 80;
            let h = (next_u32() % 80) as i32 + 1;
            for gx in x0..(x0 + w) {
                let lo = y0 + ((gx - x0).abs() % 5);
                let hi = y0 + h - ((gx - x0).abs() % 4);
                add_sl.push(gx);
                add_sl.push(lo);
                add_sl.push(hi);
                if hi >= lo {
                    for gy in lo..=hi {
                        slow.inc(gx, gy);
                    }
                }
            }
        }
        fast.add_spans_slice(&add_sl);
        assert_eq!(fast.len(), slow.len());
        assert_eq!(collect_counts(&fast), collect_counts(&slow));

        // Phase 2: partial, full-16, 2->1, 1->0, mixed, and absent removals
        for _ in 0..15 {
            let x0 = (next_u32() % 240) as i32 - 100;
            let w = (next_u32() % 40) as i32 + 1;
            let y0 = (next_u32() % 240) as i32 - 100;
            let h = (next_u32() % 70) as i32 + 1;
            for gx in x0..(x0 + w) {
                let lo = y0;
                let hi = y0 + h;
                rem_sl.push(gx);
                rem_sl.push(lo);
                rem_sl.push(hi);
                for gy in lo..=hi {
                    slow.dec(gx, gy);
                }
            }
        }
        fast.remove_spans_slice(&rem_sl);
        assert_eq!(fast.len(), slow.len());
        assert_eq!(collect_counts(&fast), collect_counts(&slow));

        // Phase 3: GridObstacleMap bitmap + refcount parity across add/remove spans
        let mut gm_fast = GridObstacleMap::new(4);
        let mut gm_slow = GridObstacleMap::new(4);
        let mut cell_spans: Vec<[i32; 4]> = Vec::new();
        for lay in 0..4i32 {
            for gx in -20..44i32 {
                let lo = -18 + (gx & 3);
                let hi = 35 - (gx & 1);
                cell_spans.push([gx, lo, hi, lay]);
                for gy in lo..=hi {
                    gm_slow.add_blocked_cell(gx, gy, lay as usize);
                }
            }
            for gx in -10..26i32 {
                let lo = 0;
                let hi = 31;
                cell_spans.push([gx, lo, hi, lay]);
                for gy in lo..=hi {
                    gm_slow.add_blocked_cell(gx, gy, lay as usize);
                }
            }
        }
        for lay in 0..4usize {
            let triples: Vec<[i32; 3]> = cell_spans.iter().filter(|s| s[3] as usize == lay).map(|s| [s[0], s[1], s[2]]).collect();
            gm_fast.blocked_bitmap.ensure_bounds(-20, -18, 43, 35);
            let bm = &mut gm_fast.blocked_bitmap;
            gm_fast.blocked_cells[lay].add_spans_triples_notify(&triples, |gx, gy| {
                bm.set_fast(gx, gy, lay);
            });
            assert_eq!(collect_counts(&gm_fast.blocked_cells[lay]), collect_counts(&gm_slow.blocked_cells[lay]));
        }
        assert_eq!(gm_fast.content_digest(), gm_slow.content_digest());
        for lay in 0..4usize {
            for gx in -25..50 {
                for gy in -25..45 {
                    assert_eq!(gm_fast.is_blocked(gx, gy, lay), gm_slow.is_blocked(gx, gy, lay));
                }
            }
        }
        // Remove half the spans and re-verify refcounts, digest, and bitmap
        for s in cell_spans.iter().step_by(2) {
            let lay = s[3] as usize;
            let bm = &mut gm_fast.blocked_bitmap;
            gm_fast.blocked_cells[lay].remove_span_notify(s[0], s[1], s[2], |gy| {
                bm.clear(s[0], gy, lay);
            });
            for gy in s[1]..=s[2] {
                if gm_slow.blocked_cells[lay].dec(s[0], gy) {
                    gm_slow.blocked_bitmap.clear(s[0], gy, lay);
                }
            }
        }
        assert_eq!(gm_fast.content_digest(), gm_slow.content_digest());
        for lay in 0..4usize {
            assert_eq!(collect_counts(&gm_fast.blocked_cells[lay]), collect_counts(&gm_slow.blocked_cells[lay]));
            for gx in -25..50 {
                for gy in -25..45 {
                    assert_eq!(gm_fast.is_blocked(gx, gy, lay), gm_slow.is_blocked(gx, gy, lay));
                }
            }
        }

        // Phase 4 (L9): u16::MAX overflow path in add_tile_col_mask & remove_tile_col_mask
        let mut ov_fast = TiledRefCount::new();
        let mut ov_slow = TiledRefCount::new();
        ov_fast.add_count(5, 8, (u16::MAX as u64) - 1);
        ov_slow.add_count(5, 8, (u16::MAX as u64) - 1);
        for _ in 0..4 {
            ov_fast.add_spans_slice(&[5, 0, 15]);
            for gy in 0..=15 {
                ov_slow.inc(5, gy);
            }
        }
        assert_eq!(collect_counts(&ov_fast), collect_counts(&ov_slow));
        for _ in 0..5 {
            ov_fast.remove_spans_slice(&[5, 0, 15]);
            for gy in 0..=15 {
                ov_slow.dec(5, gy);
            }
        }
        assert_eq!(collect_counts(&ov_fast), collect_counts(&ov_slow));
    }

    #[test]
    fn tiled_refcount_u16_overflow_exact() {
        let mut rc = TiledRefCount::new();
        // Stamp 65,536 times on negative tile boundary cell (-1, -16)
        for _ in 0..65_536u32 {
            rc.inc(-1, -16);
        }
        assert!(rc.is_set(-1, -16));
        assert_eq!(rc.len(), 1);
        // Remove 65,535 times -> 1 reference MUST still remain!
        for _ in 0..65_535u32 {
            assert!(!rc.dec(-1, -16));
        }
        assert!(rc.is_set(-1, -16));
        assert_eq!(rc.len(), 1);
        // 65,536th removal finally transitions 1 -> 0
        assert!(rc.dec(-1, -16));
        assert!(!rc.is_set(-1, -16));
        assert_eq!(rc.len(), 0);

        // Merge two maps each with 32,768 stamps on same cell -> 65,536 total
        let mut a = GridObstacleMap::new(1);
        let mut b = GridObstacleMap::new(1);
        a.blocked_cells[0].add_count(-1, -16, 32_768);
        a.blocked_bitmap.set(-1, -16, 0);
        b.blocked_cells[0].add_count(-1, -16, 32_768);
        b.blocked_bitmap.set(-1, -16, 0);
        a.merge_blocked_from(&b);
        assert!(a.is_blocked(-1, -16, 0));
        for _ in 0..65_535u32 {
            assert!(!a.blocked_cells[0].dec(-1, -16));
        }
        assert!(a.blocked_cells[0].is_set(-1, -16));
        assert!(a.blocked_cells[0].dec(-1, -16));
        assert!(!a.blocked_cells[0].is_set(-1, -16));
    }

    #[test]
    fn subtract_counts_and_content_digest_parity() {
        let mut base = GridObstacleMap::new(2);
        let mut net_a = GridObstacleMap::new(2);
        let mut net_b = GridObstacleMap::new(2);

        // Stamp net_a (including >65,535 overflow count and via rungs)
        net_a.blocked_cells[0].add_count(-10, 20, 70_000);
        net_a.blocked_bitmap.set(-10, 20, 0);
        net_a.add_blocked_cell(5, 6, 1);
        net_a.add_blocked_via(10, 10);
        net_a.add_blocked_via_rung(1, 10, 10);

        // Stamp net_b overlapping (-10, 20) and disjoint (30, -40)
        net_b.blocked_cells[0].add_count(-10, 20, 5);
        net_b.blocked_bitmap.set(-10, 20, 0);
        net_b.add_blocked_cell(30, -40, 0);
        net_b.add_blocked_via(10, 10);
        net_b.add_blocked_via_rung(1, 10, 10);

        // Merge A then B into base, then subtract A -> must match net_b digest exactly
        base.merge_blocked_from(&net_a);
        base.merge_blocked_from(&net_b);
        assert!(base.is_blocked(-10, 20, 0));
        assert!(base.is_blocked(5, 6, 1));

        // Also test subtract_counts on via rungs explicitly
        base.add_blocked_via_rung(1, 10, 10);
        base.add_blocked_via_rung(1, 10, 10);
        base.subtract_counts(&net_a);
        assert!(base.is_blocked(-10, 20, 0));
        assert!(!base.is_blocked(5, 6, 1));
        assert!(base.is_blocked(30, -40, 0));
        assert!(base.is_via_blocked(10, 10));
        assert!(base.is_via_blocked_rung(10, 10, 1));
        assert_eq!(base.content_digest(), net_b.content_digest());

        // Subtract B -> empty map digest
        base.subtract_counts(&net_b);
        let empty = GridObstacleMap::new(2);
        assert!(!base.is_blocked(-10, 20, 0));
        assert!(!base.is_via_blocked(10, 10));
        assert!(!base.is_via_blocked_rung(10, 10, 1));
        assert_eq!(base.get_stats(), empty.get_stats());
        assert_eq!(base.content_digest(), empty.content_digest());

        // ProximityField base+overlay must match flat layer_proximity_costs
        let mut flat = GridObstacleMap::new(2);
        flat.set_layer_proximity(3, 4, 0, 100);
        flat.set_layer_proximity(3, 4, 0, 250);
        flat.set_layer_proximity(7, -8, 1, 500);

        let mut field = ProximityField::new(2);
        Arc::make_mut(&mut field.layers)[0].set_max(3, 4, 100);
        Arc::make_mut(&mut field.layers)[1].set_max(7, -8, 500);

        let mut layered = GridObstacleMap::new(2);
        layered.set_base_proximity_field_inner(Some(&field)).unwrap();
        layered.set_layer_proximity(3, 4, 0, 250);

        assert_eq!(layered.get_layer_proximity_cost(3, 4, 0), 250);
        assert_eq!(layered.get_layer_proximity_cost(7, -8, 1), 500);
        assert_eq!(layered.get_stats(), flat.get_stats());
        assert_eq!(layered.content_digest(), flat.content_digest());

        // clear_layer_proximity_overlay preserves base; clear_layer_proximity wipes both
        layered.clear_layer_proximity_overlay();
        assert_eq!(layered.get_layer_proximity_cost(3, 4, 0), 100);
        assert_eq!(layered.get_layer_proximity_cost(7, -8, 1), 500);
        layered.clear_layer_proximity();
        assert_eq!(layered.get_layer_proximity_cost(3, 4, 0), 0);
        assert_eq!(layered.get_layer_proximity_cost(7, -8, 1), 0);
        assert_eq!(layered.get_stats(), empty.get_stats());
    }

    #[test]
    fn tiled_merge_max_from_exempt_skips_only_exempt_cells() {
        let mut src = TiledI32Map::new();
        src.set_max(10, 10, 500);
        src.set_max(11, 10, 600);
        src.set_max(100, 100, 700);
        src.set_max(-5, -5, 800);

        let mut dst = TiledI32Map::new();
        dst.set_max(10, 10, 200);
        dst.set_max(11, 10, 900);

        let mut set = rustc_hash::FxHashSet::default();
        set.insert((10, 10));
        set.insert((-5, -5));
        let ex = LayerExempt {
            lidx: 0,
            min_x: -5,
            max_x: 10,
            min_y: -5,
            max_y: 10,
            set,
        };
        let stamped = dst.merge_max_from_exempt(&src, Some(&ex));
        assert_eq!(stamped, 2);
        assert_eq!(dst.get(10, 10), 200);
        assert_eq!(dst.get(11, 10), 900);
        assert_eq!(dst.get(100, 100), 700);
        assert_eq!(dst.get(-5, -5), 0);
        assert_eq!(dst.len(), 3);
    }

    #[test]
    fn dedup_max_lxyc_flat_dense_and_sparse_parity() {
        let rows = vec![
            1, 5, 2, 100,
            0, -3, 4, 50,
            0, -3, 4, 250,
            0, -3, 3, -10,
            1, 5, 2, 80,
            1, 4, 9, 300,
        ];
        let out = dedup_max_lxyc_flat(&rows);
        assert_eq!(
            out,
            vec![
                0, -3, 3, -10,
                0, -3, 4, 250,
                1, 4, 9, 300,
                1, 5, 2, 100,
            ]
        );
        let mixed = vec![
            1, 0, 0, 10,
            1, 100_000, 100_000, 20,
            0, 2, 2, 30,
            0, 2, 2, 40,
            1, 0, 0, 15,
        ];
        let out_m = dedup_max_lxyc_flat(&mixed);
        assert_eq!(
            out_m,
            vec![
                0, 2, 2, 40,
                1, 0, 0, 15,
                1, 100_000, 100_000, 20,
            ]
        );
        let min_rows = vec![0, 1, 1, i32::MIN, 0, 1, 2, 5];
        assert_eq!(dedup_max_lxyc_flat(&min_rows), vec![0, 1, 1, i32::MIN, 0, 1, 2, 5]);
    }

    #[test]
    fn dense_tile_dir_and_cell_block_probe_exact_parity() {
        // Dense + negative + extreme outlier coordinates in TiledI32Map & TiledRefCount
        let mut tm = TiledI32Map::new();
        let coords = [
            (0, 0, 10), (-1, -1, 20), (-17, 35, 30), (500, -400, 40),
            (1_000_000, -1_000_000, 50), (i32::MIN + 16, i32::MAX - 16, 60),
        ];
        for &(x, y, c) in &coords {
            tm.set_max(x, y, c);
        }
        for &(x, y, c) in &coords {
            assert_eq!(tm.get(x, y), c);
            let ts = tm.tile_slice(x >> 4, y >> 4).expect("tile_slice must cover overflow too");
            assert_eq!(ts[(((y & 15) << 4) | (x & 15)) as usize], c);
        }

        // CellBlockProbe must match is_blocked identically across 8L, BGA zones,
        // allowed_cells, static keep-outs, and source_target_cells precedence!
        let mut obs = GridObstacleMap::new(8);
        obs.set_bga_zone(10, 10, 20, 20);
        obs.add_allowed_cell(15, 15);
        obs.add_blocked_cell(12, 12, 0);
        obs.add_blocked_cell(15, 15, 2);
        obs.add_static_blocked_cell(12, 12, 3);
        obs.add_source_target_cell(12, 12, 0); // overrides blocked inside BGA!
        obs.add_source_target_cell(12, 12, 3); // overrides static blocked inside BGA!
        obs.add_blocked_cell(50, 50, 5);

        for &(gx, gy) in &[(12, 12), (13, 13), (15, 15), (50, 50), (-5, -5)] {
            let probe = obs.cell_block_probe(gx, gy, !obs.bga_zones.is_empty());
            for l in 0..8 {
                let has_st = !obs.source_target_cells[l].is_empty();
                assert_eq!(
                    probe.is_blocked_at(&obs, l, has_st),
                    obs.is_blocked(gx, gy, l),
                    "CellBlockProbe mismatch at ({},{}) layer {}", gx, gy, l
                );
            }
        }
    }
}


/// Result of a fast 64x64 word-parallel bidirectional bitset reachability check
/// on hard `margin == 0` obstacles. Provably sound (zero false negatives):
/// `Unreachable` is returned ONLY when one frontier exhausts completely with
/// zero overlap with the opposite frontier.
pub(crate) enum BitsetReachability {
    Reachable,
    Unreachable(Vec<(i32, i32, u8)>),
    Unknown,
}

#[inline]
fn dilate_64x64_8conn(src: &[u64; 64]) -> [u64; 64] {
    let mut h = [0u64; 64];
    for y in 0..64 {
        let r = src[y];
        h[y] = r | (r << 1) | (r >> 1);
    }
    let mut out = [0u64; 64];
    out[0] = h[0] | h[1];
    for y in 1..63 {
        out[y] = h[y - 1] | h[y] | h[y + 1];
    }
    out[63] = h[62] | h[63];
    out
}

#[inline]
fn tiles_overlap(a: &[u64; 64], b: &[u64; 64]) -> bool {
    for y in 0..64 {
        if (a[y] & b[y]) != 0 {
            return true;
        }
    }
    false
}

impl GridObstacleMap {
    /// Word-parallel 64x64-tile bidirectional reachability check on hard
    /// `margin == 0` topology (`blocked_bitmap`, `static_blocked_bitmap`,
    /// `bga_zones`, `allowed_cells`, `source_target_cells`, `blocked_vias`,
    /// `static_via_bitmap`, `free_via_positions`, and `forbidden_layers`).
    ///
    /// Strictly conservative: never returns `Unreachable` unless one side's
    /// reachable component is proven finite and disjoint from the opposite side.
    pub(crate) fn check_bitset_reachability(
        &self,
        sources: &[(i32, i32, u8)],
        targets: &[(i32, i32, u8)],
        forbidden_layers_mask: u64,
        via_rung: usize,
        layer_margins: &[f64],
    ) -> BitsetReachability {
        use std::collections::VecDeque;

        const MAX_TILES_PER_SIDE: usize = 4096;
        const MAX_TILE_POPS: usize = 65_536;
        const MAX_VIEW_TILES: usize = 32_768;
        const MAX_PERIM_BLOCKED: usize = 512;

        if sources.is_empty()
            || targets.is_empty()
            || self.num_layers == 0
            || self.num_layers > 64
            || layer_margins.len() != self.num_layers
            || layer_margins.iter().any(|&r| r > 0.0 && (!r.is_finite() || r > 32.0))
        {
            return BitsetReachability::Unknown;
        }

        // Reject extreme coordinates where `tx << 6` or `tx + 1` could wrap i32.
        const COORD_LIM: u32 = 1 << 25;
        for &(x, y, l) in sources.iter().chain(targets.iter()) {
            if x.unsigned_abs() > COORD_LIM || y.unsigned_abs() > COORD_LIM || (l as usize) >= self.num_layers {
                return BitsetReachability::Unknown;
            }
        }

        let mut view = DilatedObstacleView::new(self);
        let bga_bbox = view.bga_bbox;
        let mut via_cache: FxHashMap<u64, [u64; 64]> = FxHashMap::default();
        let mut free_via_by_tile: FxHashMap<u64, Vec<(u8, u8)>> = FxHashMap::default();
        for &fv in &self.free_via_positions {
            let (vx, vy) = unpack_xy(fv);
            let tk = pack_xy(vx >> 6, vy >> 6);
            free_via_by_tile
                .entry(tk)
                .or_default()
                .push(((vx & 63) as u8, (vy & 63) as u8));
        }

        let active_via_mask: &TiledRefCount = self.active_via_mask(via_rung);

        let static_via_ovf_bb: Option<(i32, i32, i32, i32)> = {
            let mut ob: Option<(i32, i32, i32, i32)> = None;
            if !self.static_via_bitmap.overflow.is_empty() {
                for &okey in &self.static_via_bitmap.overflow[0] {
                    let (x, y) = unpack_xy(okey);
                    ob = Some(match ob {
                        None => (x, y, x, y),
                        Some((x0, y0, x1, y1)) => (x0.min(x), y0.min(y), x1.max(x), y1.max(y)),
                    });
                }
            }
            ob
        };

        let get_via_allowed = |tx: i32, ty: i32, via_cache: &mut FxHashMap<u64, [u64; 64]>| -> [u64; 64] {
            let tk = pack_xy(tx, ty);
            if let Some(m) = via_cache.get(&tk) {
                return *m;
            }
            let base_x = (tx as i64) << 6;
            let base_y = (ty as i64) << 6;
            let mut blocked = active_via_mask.extract_64x64_tile(tx, ty);
            for ly in 0..64 {
                blocked[ly] |= self.static_via_bitmap.extract_u64_row(0, base_y + ly as i64, base_x);
            }
            if DilatedObstacleView::bbox_overlaps_tile(static_via_ovf_bb, base_x, base_y) {
                for &okey in &self.static_via_bitmap.overflow[0] {
                    let (ox, oy) = unpack_xy(okey);
                    let dx = ox as i64 - base_x;
                    let dy = oy as i64 - base_y;
                    if (0..64).contains(&dx) && (0..64).contains(&dy) {
                        blocked[dy as usize] |= 1u64 << dx;
                    }
                }
            }
            if DilatedObstacleView::bbox_overlaps_tile(bga_bbox, base_x, base_y) {
                for &(zx0, zy0, zx1, zy1) in &self.bga_zones {
                    let ix0 = base_x.max(zx0 as i64);
                    let ix1 = (base_x + 63).min(zx1 as i64);
                    let iy0 = base_y.max(zy0 as i64);
                    let iy1 = (base_y + 63).min(zy1 as i64);
                    if ix0 <= ix1 && iy0 <= iy1 {
                        let lx0 = (ix0 - base_x) as u32;
                        let n = (ix1 - ix0 + 1) as u32;
                        let row_mask = (if n == 64 { !0u64 } else { (1u64 << n) - 1 }) << lx0;
                        for y in iy0..=iy1 {
                            let ly = (y - base_y) as usize;
                            let mut cand = row_mask & !blocked[ly];
                            let mut bga_b = cand;
                            while cand != 0 {
                                let lx = cand.trailing_zeros();
                                cand &= cand - 1;
                                if self.allowed_cells.contains(&pack_xy((base_x + lx as i64) as i32, y as i32)) {
                                    bga_b &= !(1u64 << lx);
                                }
                            }
                            blocked[ly] |= bga_b;
                        }
                    }
                }
            }
            if let Some(fvs) = free_via_by_tile.get(&tk) {
                for &(lx, ly) in fvs {
                    blocked[ly as usize] &= !(1u64 << lx);
                }
            }
            let mut allowed = [0u64; 64];
            for ly in 0..64 {
                allowed[ly] = !blocked[ly];
            }
            via_cache.insert(tk, allowed);
            allowed
        };

        #[inline]
        fn key3(tx: i32, ty: i32, l: u8) -> u64 {
            DilatedObstacleView::tile_key(tx, ty, l as usize)
        }

        let mut fwd_tiles: FxHashMap<u64, [u64; 64]> = FxHashMap::default();
        let mut bwd_tiles: FxHashMap<u64, [u64; 64]> = FxHashMap::default();
        let mut fwd_in_q: FxHashSet<u64> = FxHashSet::default();
        let mut bwd_in_q: FxHashSet<u64> = FxHashSet::default();
        let mut fwd_q: VecDeque<(i32, i32, u8)> = VecDeque::new();
        let mut bwd_q: VecDeque<(i32, i32, u8)> = VecDeque::new();
        let mut fwd_border_wall: Vec<(i32, i32, u8)> = Vec::new();
        let mut bwd_border_wall: Vec<(i32, i32, u8)> = Vec::new();
        let mut fwd_border_seen: FxHashSet<(i32, i32, u8)> = FxHashSet::default();
        let mut bwd_border_seen: FxHashSet<(i32, i32, u8)> = FxHashSet::default();

        // Seed forward with all sources (leaving a blocked or forbidden-layer source is allowed).
        for &(gx, gy, l) in sources {
            let tx = gx >> 6;
            let ty = gy >> 6;
            let k = key3(tx, ty, l);
            let entry = fwd_tiles.entry(k).or_insert([0u64; 64]);
            entry[(gy & 63) as usize] |= 1u64 << (gx & 63);
            if fwd_in_q.insert(k) {
                fwd_q.push_back((tx, ty, l));
            }
        }

        // Seed backward with all UNBLOCKED non-forbidden targets (plus any source == target).
        for &(gx, gy, l) in targets {
            let tx = gx >> 6;
            let ty = gy >> 6;
            let k = key3(tx, ty, l);
            let bit = 1u64 << (gx & 63);
            let ly = (gy & 63) as usize;
            if let Some(ft) = fwd_tiles.get(&k) {
                if (ft[ly] & bit) != 0 {
                    return BitsetReachability::Reachable;
                }
            }
            if ((forbidden_layers_mask >> l) & 1) != 0 {
                continue;
            }
            let t_rows = view.reachability_rows(self, tx, ty, l as usize, layer_margins[l as usize]);
            if (t_rows[ly] & bit) != 0 {
                continue;
            }
            let entry = bwd_tiles.entry(k).or_insert([0u64; 64]);
            entry[ly] |= bit;
            if bwd_in_q.insert(k) {
                bwd_q.push_back((tx, ty, l));
            }
        }

        if bwd_q.is_empty() {
            let blocked: Vec<(i32, i32, u8)> = targets.iter().copied().take(MAX_PERIM_BLOCKED).collect();
            return BitsetReachability::Unreachable(blocked);
        }

        let mut pops = 0usize;
        let routable_layers: Vec<u8> = (0..self.num_layers as u8)
            .filter(|&l| ((forbidden_layers_mask >> l) & 1) == 0)
            .collect();

        while !fwd_q.is_empty() && !bwd_q.is_empty() {
            if pops >= MAX_TILE_POPS
                || fwd_tiles.len() > MAX_TILES_PER_SIDE
                || bwd_tiles.len() > MAX_TILES_PER_SIDE
                || view.raw_tiles.len() + view.dil_tiles.len() > MAX_VIEW_TILES
                || via_cache.len() > MAX_VIEW_TILES
            {
                return BitsetReachability::Unknown;
            }
            pops += 1;

            let expand_fwd = fwd_q.len() <= bwd_q.len();
            let (tx, ty, l) = if expand_fwd {
                let item = fwd_q.pop_front().unwrap();
                fwd_in_q.remove(&key3(item.0, item.1, item.2));
                item
            } else {
                let item = bwd_q.pop_front().unwrap();
                bwd_in_q.remove(&key3(item.0, item.1, item.2));
                item
            };

            let k = key3(tx, ty, l);
            let layer_forb = ((forbidden_layers_mask >> l) & 1) != 0;
            let passable = if layer_forb {
                [0u64; 64]
            } else {
                let rows = view.reachability_rows(self, tx, ty, l as usize, layer_margins[l as usize]);
                let mut p = [0u64; 64];
                for y in 0..64 {
                    p[y] = !rows[y];
                }
                p
            };

            let mut cur = if expand_fwd {
                *fwd_tiles.get(&k).unwrap()
            } else {
                *bwd_tiles.get(&k).unwrap()
            };

            // 1. Intra-tile 8-connected fixpoint flood.
            if !layer_forb {
                loop {
                    let dil = dilate_64x64_8conn(&cur);
                    let mut changed = false;
                    for y in 0..64 {
                        let next = cur[y] | (dil[y] & passable[y]);
                        if next != cur[y] {
                            cur[y] = next;
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
                if expand_fwd {
                    fwd_tiles.insert(k, cur);
                    if let Some(other) = bwd_tiles.get(&k) {
                        if tiles_overlap(&cur, other) {
                            return BitsetReachability::Reachable;
                        }
                    }
                } else {
                    bwd_tiles.insert(k, cur);
                    if let Some(other) = fwd_tiles.get(&k) {
                        let dil = dilate_64x64_8conn(&cur);
                        if tiles_overlap(&cur, other) || tiles_overlap(&dil, other) {
                            return BitsetReachability::Reachable;
                        }
                    }
                }
            }

            let mut push_neighbor = |ntx: i32, nty: i32, nl: u8, inject: [u64; 64],
                                     view: &mut DilatedObstacleView,
                                     fwd_tiles: &mut FxHashMap<u64, [u64; 64]>,
                                     bwd_tiles: &mut FxHashMap<u64, [u64; 64]>,
                                     fwd_in_q: &mut FxHashSet<u64>,
                                     bwd_in_q: &mut FxHashSet<u64>,
                                     fwd_q: &mut VecDeque<(i32, i32, u8)>,
                                     bwd_q: &mut VecDeque<(i32, i32, u8)>| -> bool {
                if ((forbidden_layers_mask >> nl) & 1) != 0 {
                    return false;
                }
                let nk = key3(ntx, nty, nl);
                if !expand_fwd {
                    if let Some(ft) = fwd_tiles.get(&nk) {
                        if tiles_overlap(&inject, ft) {
                            return true;
                        }
                    }
                }
                let rows = *view.reachability_rows(self, ntx, nty, nl as usize, layer_margins[nl as usize]);
                let mut masked = [0u64; 64];
                let mut any = false;
                let (border_buf, border_seen) = if expand_fwd {
                    (&mut fwd_border_wall, &mut fwd_border_seen)
                } else {
                    (&mut bwd_border_wall, &mut bwd_border_seen)
                };
                let base_nx = ntx << 6;
                let base_ny = nty << 6;
                for y in 0..64 {
                    let raw = rows[y];
                    let m = inject[y] & !raw;
                    masked[y] = m;
                    if m != 0 {
                        any = true;
                    }
                    if border_buf.len() < MAX_PERIM_BLOCKED {
                        let mut wall = inject[y] & raw;
                        while wall != 0 && border_buf.len() < MAX_PERIM_BLOCKED {
                            let lx = wall.trailing_zeros() as i32;
                            wall &= wall - 1;
                            let cell = (base_nx + lx, base_ny + y as i32, nl);
                            if border_seen.insert(cell) {
                                border_buf.push(cell);
                            }
                        }
                    }
                }
                if !any {
                    return false;
                }
                if expand_fwd {
                    if let Some(bt) = bwd_tiles.get(&nk) {
                        if tiles_overlap(&masked, bt) {
                            return true;
                        }
                    }
                    let dest = fwd_tiles.entry(nk).or_insert([0u64; 64]);
                    let mut grew = false;
                    for y in 0..64 {
                        let next = dest[y] | masked[y];
                        if next != dest[y] {
                            dest[y] = next;
                            grew = true;
                        }
                    }
                    if grew && fwd_in_q.insert(nk) {
                        fwd_q.push_back((ntx, nty, nl));
                    }
                } else {
                    if let Some(ft) = fwd_tiles.get(&nk) {
                        if tiles_overlap(&masked, ft) {
                            return true;
                        }
                    }
                    let dest = bwd_tiles.entry(nk).or_insert([0u64; 64]);
                    let mut grew = false;
                    for y in 0..64 {
                        let next = dest[y] | masked[y];
                        if next != dest[y] {
                            dest[y] = next;
                            grew = true;
                        }
                    }
                    if grew && bwd_in_q.insert(nk) {
                        bwd_q.push_back((ntx, nty, nl));
                    }
                }
                false
            };

            // 2. Planar border propagation to the 8 adjacent tiles on the same layer.
            if !layer_forb {
                if cur[0] != 0 {
                    let mut inj = [0u64; 64];
                    inj[63] = cur[0] | (cur[0] << 1) | (cur[0] >> 1);
                    if push_neighbor(tx, ty - 1, l, inj, &mut view, &mut fwd_tiles, &mut bwd_tiles, &mut fwd_in_q, &mut bwd_in_q, &mut fwd_q, &mut bwd_q) {
                        return BitsetReachability::Reachable;
                    }
                }
                if cur[63] != 0 {
                    let mut inj = [0u64; 64];
                    inj[0] = cur[63] | (cur[63] << 1) | (cur[63] >> 1);
                    if push_neighbor(tx, ty + 1, l, inj, &mut view, &mut fwd_tiles, &mut bwd_tiles, &mut fwd_in_q, &mut bwd_in_q, &mut fwd_q, &mut bwd_q) {
                        return BitsetReachability::Reachable;
                    }
                }
                let mut west = [0u64; 64];
                let mut east = [0u64; 64];
                let mut any_w = false;
                let mut any_e = false;
                for y in 0..64 {
                    if (cur[y] & 1) != 0 {
                        any_w = true;
                        let bit63 = 1u64 << 63;
                        if y > 0 { west[y - 1] |= bit63; }
                        west[y] |= bit63;
                        if y < 63 { west[y + 1] |= bit63; }
                    }
                    if (cur[y] >> 63) != 0 {
                        any_e = true;
                        if y > 0 { east[y - 1] |= 1; }
                        east[y] |= 1;
                        if y < 63 { east[y + 1] |= 1; }
                    }
                }
                if any_w && push_neighbor(tx - 1, ty, l, west, &mut view, &mut fwd_tiles, &mut bwd_tiles, &mut fwd_in_q, &mut bwd_in_q, &mut fwd_q, &mut bwd_q) {
                    return BitsetReachability::Reachable;
                }
                if any_e && push_neighbor(tx + 1, ty, l, east, &mut view, &mut fwd_tiles, &mut bwd_tiles, &mut fwd_in_q, &mut bwd_in_q, &mut fwd_q, &mut bwd_q) {
                    return BitsetReachability::Reachable;
                }
                if (cur[0] & 1) != 0 {
                    let mut inj = [0u64; 64]; inj[63] = 1u64 << 63;
                    if push_neighbor(tx - 1, ty - 1, l, inj, &mut view, &mut fwd_tiles, &mut bwd_tiles, &mut fwd_in_q, &mut bwd_in_q, &mut fwd_q, &mut bwd_q) {
                        return BitsetReachability::Reachable;
                    }
                }
                if (cur[0] >> 63) != 0 {
                    let mut inj = [0u64; 64]; inj[63] = 1;
                    if push_neighbor(tx + 1, ty - 1, l, inj, &mut view, &mut fwd_tiles, &mut bwd_tiles, &mut fwd_in_q, &mut bwd_in_q, &mut fwd_q, &mut bwd_q) {
                        return BitsetReachability::Reachable;
                    }
                }
                if (cur[63] & 1) != 0 {
                    let mut inj = [0u64; 64]; inj[0] = 1u64 << 63;
                    if push_neighbor(tx - 1, ty + 1, l, inj, &mut view, &mut fwd_tiles, &mut bwd_tiles, &mut fwd_in_q, &mut bwd_in_q, &mut fwd_q, &mut bwd_q) {
                        return BitsetReachability::Reachable;
                    }
                }
                if (cur[63] >> 63) != 0 {
                    let mut inj = [0u64; 64]; inj[0] = 1;
                    if push_neighbor(tx + 1, ty + 1, l, inj, &mut view, &mut fwd_tiles, &mut bwd_tiles, &mut fwd_in_q, &mut bwd_in_q, &mut fwd_q, &mut bwd_q) {
                        return BitsetReachability::Reachable;
                    }
                }
            }

            // 3. Cross-layer via propagation.
            if self.num_layers > 1 {
                let via_ok = get_via_allowed(tx, ty, &mut via_cache);
                let mut via_bits = [0u64; 64];
                let mut any_via = false;
                for y in 0..64 {
                    let v = cur[y] & via_ok[y];
                    via_bits[y] = v;
                    if v != 0 {
                        any_via = true;
                    }
                }
                if any_via {
                    for &ol in &routable_layers {
                        if ol == l {
                            continue;
                        }
                        if push_neighbor(tx, ty, ol, via_bits, &mut view, &mut fwd_tiles, &mut bwd_tiles, &mut fwd_in_q, &mut bwd_in_q, &mut fwd_q, &mut bwd_q) {
                            return BitsetReachability::Reachable;
                        }
                    }
                    if !expand_fwd {
                        for ol in 0..self.num_layers as u8 {
                            if ol != l && ((forbidden_layers_mask >> ol) & 1) != 0 {
                                if let Some(ft) = fwd_tiles.get(&key3(tx, ty, ol)) {
                                    if tiles_overlap(&via_bits, ft) {
                                        return BitsetReachability::Reachable;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // One frontier exhausted with zero intersection -> provably unreachable!
        let fwd_exh = fwd_q.is_empty();
        let exhausted_tiles = if fwd_exh { &fwd_tiles } else { &bwd_tiles };
        let mut perim: Vec<(i32, i32, u8)> = Vec::new();
        let mut perim_seen: FxHashSet<(i32, i32, u8)> = FxHashSet::default();
        let border_wall = if fwd_exh { &fwd_border_wall } else { &bwd_border_wall };
        for &cell in border_wall {
            if perim_seen.insert(cell) {
                perim.push(cell);
                if perim.len() >= MAX_PERIM_BLOCKED {
                    break;
                }
            }
        }
        let mut keys: Vec<u64> = exhausted_tiles.keys().copied().collect();
        keys.sort_unstable();
        let mut done_perim = perim.len() >= MAX_PERIM_BLOCKED;
        for tk in keys {
            if done_perim {
                break;
            }
            let l = (tk & 0xFF) as u8;
            if ((forbidden_layers_mask >> l) & 1) != 0 {
                continue;
            }
            let raw_tx = ((tk >> 36) & 0x0FFF_FFFF) as i32;
            let tx = (raw_tx << 4) >> 4;
            let raw_ty = ((tk >> 8) & 0x0FFF_FFFF) as i32;
            let ty = (raw_ty << 4) >> 4;
            let cur = &exhausted_tiles[&tk];
            let dil = dilate_64x64_8conn(cur);
            let rows = *view.reachability_rows(self, tx, ty, l as usize, layer_margins[l as usize]);
            let base_x = tx << 6;
            let base_y = ty << 6;
            for y in 0..64 {
                let mut wall = dil[y] & rows[y];
                while wall != 0 {
                    let lx = wall.trailing_zeros() as i32;
                    wall &= wall - 1;
                    let c = (base_x + lx, base_y + y as i32, l);
                    if perim_seen.insert(c) {
                        perim.push(c);
                        if perim.len() >= MAX_PERIM_BLOCKED {
                            done_perim = true;
                            break;
                        }
                    }
                }
                if done_perim {
                    break;
                }
            }
        }
        BitsetReachability::Unreachable(perim)
    }
}

/// Fast exact Rust twin of `clearance_batch.py` keepout sampling check:
/// checks `n_samp = max(2, int(hypot(dx, dy) / 0.1) + 1)` samples along `(x1,y1)-(x2,y2)`
/// against `rings` (even-odd inside OR `point_to_polygon_edge_distance < margin`).
#[pyfunction]
pub fn segment_hits_keepout_rings(
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    margin: f64,
    rings: Vec<Vec<(f64, f64)>>,
) -> bool {
    if rings.is_empty() {
        return false;
    }
    let dx_s = x2 - x1;
    let dy_s = y2 - y1;
    let seg_len = dx_s.hypot(dy_s);
    let n_samp = (2usize).max((seg_len / 0.1) as usize + 1);
    let inv_n = 1.0 / (n_samp as f64);
    let margin_sq = if margin > 0.0 { margin * margin } else { -1.0 };

    // Precompute ring bounding boxes & edge data once per segment call
    let mut ring_info: Vec<(f64, f64, f64, f64, Vec<(f64, f64, f64, f64, f64, f64, f64, f64, f64)>)> =
        Vec::with_capacity(rings.len());
    for ring in &rings {
        let n = ring.len();
        if n < 3 {
            continue;
        }
        let mut rmin_x = f64::INFINITY;
        let mut rmax_x = f64::NEG_INFINITY;
        let mut rmin_y = f64::INFINITY;
        let mut rmax_y = f64::NEG_INFINITY;
        let mut edges = Vec::with_capacity(n);
        for i in 0..n {
            let (ax, ay) = ring[i];
            let (bx, by) = ring[(i + 1) % n];
            let edx = bx - ax;
            let edy = by - ay;
            let ex0 = ax.min(bx);
            let ex1 = ax.max(bx);
            let ey0 = ay.min(by);
            let ey1 = ay.max(by);
            if ex0 < rmin_x { rmin_x = ex0; }
            if ex1 > rmax_x { rmax_x = ex1; }
            if ey0 < rmin_y { rmin_y = ey0; }
            if ey1 > rmax_y { rmax_y = ey1; }
            edges.push((ax, ay, bx, by, edx, edy, edx * edx + edy * edy, ex0, ey0));
        }
        ring_info.push((rmin_x, rmax_x, rmin_y, rmax_y, edges));
    }
    if ring_info.is_empty() {
        return false;
    }

    for q in 0..=n_samp {
        let t = (q as f64) * inv_n;
        let px = x1 + t * dx_s;
        let py = y1 + t * dy_s;
        let mut inside = false;
        for (rmin_x, rmax_x, rmin_y, rmax_y, edges) in &ring_info {
            if px < *rmin_x || px > *rmax_x || py < *rmin_y || py > *rmax_y {
                continue;
            }
            let mut r_in = false;
            for &(ax, ay, _bx, by, edx, edy, _, _, _) in edges {
                if (ay > py) != (by > py) && px < ax + (py - ay) * edx / edy {
                    r_in = !r_in;
                }
            }
            if r_in {
                inside = !inside;
            }
        }
        if inside {
            return true;
        }
        if margin_sq > 0.0 {
            for (rmin_x, rmax_x, rmin_y, rmax_y, edges) in &ring_info {
                if px < *rmin_x - margin || px > *rmax_x + margin || py < *rmin_y - margin || py > *rmax_y + margin {
                    continue;
                }
                for &(ax, ay, bx, by, edx, edy, len_sq, ex0, ey0) in edges {
                    let ex1 = ax.max(bx);
                    let ey1 = ay.max(by);
                    if px < ex0 - margin || px > ex1 + margin || py < ey0 - margin || py > ey1 + margin {
                        continue;
                    }
                    let d2 = if len_sq < 1e-10 {
                        let rx = px - ax;
                        let ry = py - ay;
                        rx * rx + ry * ry
                    } else {
                        let u = (((px - ax) * edx + (py - ay) * edy) / len_sq).clamp(0.0, 1.0);
                        let rx = px - (ax + u * edx);
                        let ry = py - (ay + u * edy);
                        rx * rx + ry * ry
                    };
                    if d2 < margin_sq {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[inline]
pub(crate) fn pt_seg_dist_f64(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let l2 = dx * dx + dy * dy;
    if l2 < 1e-12 {
        return (px - ax).hypot(py - ay);
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0);
    (px - (ax + t * dx)).hypot(py - (ay + t * dy))
}

#[inline]
pub(crate) fn seg_seg_dist_f64(
    ax: f64, ay: f64, bx: f64, by: f64,
    cx: f64, cy: f64, dx: f64, dy: f64,
) -> f64 {
    let r1x = bx - ax;
    let r1y = by - ay;
    let r2x = dx - cx;
    let r2y = dy - cy;
    let denom = r1x * r2y - r1y * r2x;
    if denom.abs() > 1e-12 {
        let qpx = cx - ax;
        let qpy = cy - ay;
        let t = (qpx * r2y - qpy * r2x) / denom;
        let u = (qpx * r1y - qpy * r1x) / denom;
        if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
            return 0.0;
        }
    }
    let d1 = pt_seg_dist_f64(ax, ay, cx, cy, dx, dy);
    let d2 = pt_seg_dist_f64(bx, by, cx, cy, dx, dy);
    let d3 = pt_seg_dist_f64(cx, cy, ax, ay, bx, by);
    let d4 = pt_seg_dist_f64(dx, dy, ax, ay, bx, by);
    d1.min(d2).min(d3).min(d4)
}

#[inline]
pub(crate) fn seg_to_aabb_dist_f64(
    ax: f64, ay: f64, bx: f64, by: f64,
    cx: f64, cy: f64, hx: f64, hy: f64,
) -> f64 {
    let min_x = cx - hx;
    let max_x = cx + hx;
    let min_y = cy - hy;
    let max_y = cy + hy;
    let dx = bx - ax;
    let dy = by - ay;
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    let slabs = [(-dx, ax - min_x), (dx, max_x - ax), (-dy, ay - min_y), (dy, max_y - ay)];
    for &(p, q) in &slabs {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                t0 = 2.0;
                break;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 { t0 = 2.0; break; }
                if r > t0 { t0 = r; }
            } else {
                if r < t0 { t0 = 2.0; break; }
                if r < t1 { t1 = r; }
            }
        }
    }
    if t0 <= t1 {
        return 0.0;
    }
    let d_a = ((ax - cx).abs() - hx).max(0.0).hypot(((ay - cy).abs() - hy).max(0.0));
    let d_b = ((bx - cx).abs() - hx).max(0.0).hypot(((by - cy).abs() - hy).max(0.0));
    let mut best = d_a.min(d_b);
    let corners = [(min_x, min_y), (min_x, max_y), (max_x, min_y), (max_x, max_y)];
    for &(kx, ky) in &corners {
        let d = pt_seg_dist_f64(kx, ky, ax, ay, bx, by);
        if d < best { best = d; }
    }
    best
}

/// Exact analytical minimum edge distance from segment `(ax,ay)-(bx,by)` to an
/// analytic pad (`shape_code`: 0=rect, 1=circle, 2=oval, 3=roundrect).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn seg_pad_edge_dist_analytic(
    mut ax: f64,
    mut ay: f64,
    mut bx: f64,
    mut by: f64,
    gx: f64,
    gy: f64,
    sx: f64,
    sy: f64,
    shape_code: u8,
    rratio: f64,
    rot_deg: f64,
) -> f64 {
    if shape_code == 1 {
        let r = sx.min(sy) * 0.5;
        return (pt_seg_dist_f64(gx, gy, ax, ay, bx, by) - r).max(0.0);
    }
    if rot_deg != 0.0 {
        let rad = rot_deg.to_radians();
        let (s_r, c_r) = rad.sin_cos();
        let dax = ax - gx;
        let day = ay - gy;
        ax = gx + dax * c_r + day * s_r;
        ay = gy - dax * s_r + day * c_r;
        let dbx = bx - gx;
        let dby = by - gy;
        bx = gx + dbx * c_r + dby * s_r;
        by = gy - dbx * s_r + dby * c_r;
    }
    if shape_code == 2 {
        let r = sx.min(sy) * 0.5;
        let d_sp = if sx >= sy {
            let h = (sx - sy) * 0.5;
            seg_seg_dist_f64(ax, ay, bx, by, gx - h, gy, gx + h, gy)
        } else {
            let h = (sy - sx) * 0.5;
            seg_seg_dist_f64(ax, ay, bx, by, gx, gy - h, gx, gy + h)
        };
        return (d_sp - r).max(0.0);
    }
    if shape_code == 3 {
        let ms = sx.min(sy);
        let hx = sx * 0.5;
        let hy = sy * 0.5;
        let cr = (rratio * ms).min(hx).min(hy);
        let ihx = (hx - cr).max(0.0);
        let ihy = (hy - cr).max(0.0);
        return (seg_to_aabb_dist_f64(ax, ay, bx, by, gx, gy, ihx, ihy) - cr).max(0.0);
    }
    seg_to_aabb_dist_f64(ax, ay, bx, by, gx, gy, sx * 0.5, sy * 0.5)
}

/// Exact Rust twin of `si_enforce.py:_rasterize_layer_sources` for a single layer.
#[pyfunction]
pub fn rasterize_slot_field_rs<'py>(
    py: Python<'py>,
    lidx: i32,
    segs: Vec<(i32, i32, i32, i32, usize)>,
    offsets_list: Vec<Vec<(i32, i32, i32)>>,
    sample_every: usize,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let step_every = sample_every.max(1);
    let mut cell_max: rustc_hash::FxHashMap<u64, i32> = rustc_hash::FxHashMap::default();
    let mut est = 0usize;
    for &(gx1, gy1, gx2, gy2, bi) in &segs {
        if bi < offsets_list.len() {
            let steps = ((gx2 - gx1).abs().max((gy2 - gy1).abs()) as usize) / step_every + 1;
            est = est.saturating_add(steps.saturating_mul(offsets_list[bi].len()));
        }
    }
    cell_max.reserve((est / 2).min(2_000_000));

    for &(gx1, gy1, gx2, gy2, bi) in &segs {
        if bi >= offsets_list.len() {
            continue;
        }
        let offs = &offsets_list[bi];
        if offs.is_empty() {
            continue;
        }
        let dx = (gx2 - gx1).abs();
        let dy = (gy2 - gy1).abs();
        let sx = if gx1 < gx2 { 1 } else { -1 };
        let sy = if gy1 < gy2 { 1 } else { -1 };
        let mut err = dx - dy;
        let mut gx = gx1;
        let mut gy = gy1;
        let mut idx = 0usize;
        loop {
            if idx % step_every == 0 {
                for &(odx, ody, ov) in offs {
                    if ov <= 0 {
                        continue;
                    }
                    let cx = gx + odx;
                    let cy = gy + ody;
                    let k = (((cx as i64) & 0xFFFF_FFFF) as u64) << 32 | (((cy as i64) & 0xFFFF_FFFF) as u64);
                    cell_max
                        .entry(k)
                        .and_modify(|e| {
                            if ov > *e {
                                *e = ov;
                            }
                        })
                        .or_insert(ov);
                }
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
            idx += 1;
        }
    }
    let n = cell_max.len();
    let mut flat = Vec::with_capacity(n * 4);
    let mut items: Vec<(u64, i32)> = cell_max.into_iter().collect();
    items.sort_unstable_by_key(|&(k, _)| k);
    for (k, v) in items {
        let cx = ((k >> 32) as u32) as i32;
        let cy = (k as u32) as i32;
        flat.push(lidx);
        flat.push(cx);
        flat.push(cy);
        flat.push(v);
    }
    let arr = numpy::ndarray::Array2::from_shape_vec((n, 4), flat)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Pure-Rust core of `dedup_max_lxyc_rs`: reduces flat `[l, x, y, c]` rows to
/// sorted unique `(l, x, y)` keeping max `c`. Uses a dense column-major max-grid
/// per layer (O(N), zero hashing, zero quicksort) when the layer bbox is compact,
/// falling back to FxHashMap + sort for sparse/extreme coordinates.
fn dedup_max_lxyc_flat(rows: &[i32]) -> Vec<i32> {
    let nrows = rows.len() / 4;
    if nrows == 0 {
        return Vec::new();
    }
    struct LayerBBox {
        lidx: i32,
        count: usize,
        min_x: i32,
        max_x: i32,
        min_y: i32,
        max_y: i32,
    }
    let mut layers: Vec<LayerBBox> = Vec::with_capacity(4);
    let mut has_i32_min = false;
    for chunk in rows.chunks_exact(4) {
        let l = chunk[0];
        let x = chunk[1];
        let y = chunk[2];
        if chunk[3] == i32::MIN {
            has_i32_min = true;
        }
        if let Some(lb) = layers.iter_mut().find(|b| b.lidx == l) {
            lb.count += 1;
            if x < lb.min_x { lb.min_x = x; }
            if x > lb.max_x { lb.max_x = x; }
            if y < lb.min_y { lb.min_y = y; }
            if y > lb.max_y { lb.max_y = y; }
        } else {
            layers.push(LayerBBox {
                lidx: l,
                count: 1,
                min_x: x,
                max_x: x,
                min_y: y,
                max_y: y,
            });
        }
    }
    layers.sort_unstable_by_key(|b| b.lidx);

    const MAX_DENSE_CELLS: i64 = 8_000_000;
    let mut flat: Vec<i32> = Vec::with_capacity(nrows.min(1_000_000) * 4);
    let single_layer = layers.len() == 1;
    let mut fallback_layers: Vec<i32> = Vec::new();
    for lb in &layers {
        let w = lb.max_x as i64 - lb.min_x as i64 + 1;
        let h = lb.max_y as i64 - lb.min_y as i64 + 1;
        let area = w.saturating_mul(h);
        let density_limit = (lb.count as i64).saturating_mul(16).max(65_536);
        let use_dense = !has_i32_min && w > 0 && h > 0 && area <= MAX_DENSE_CELLS && area <= density_limit;
        if !use_dense {
            fallback_layers.push(lb.lidx);
            continue;
        }
        let wu = w as usize;
        let hu = h as usize;
        // Column-major [dx * hu + dy] so emitting dx=0..wu, dy=0..hu is exact (l, x, y) sorted order!
        let mut grid = vec![i32::MIN; wu * hu];
        let min_x = lb.min_x;
        let min_y = lb.min_y;
        let target_l = lb.lidx;
        if single_layer {
            for chunk in rows.chunks_exact(4) {
                let idx = ((chunk[1] as i64 - min_x as i64) as usize) * hu
                    + ((chunk[2] as i64 - min_y as i64) as usize);
                let c = chunk[3];
                if c > grid[idx] {
                    grid[idx] = c;
                }
            }
        } else {
            for chunk in rows.chunks_exact(4) {
                if chunk[0] == target_l {
                    let idx = ((chunk[1] as i64 - min_x as i64) as usize) * hu
                        + ((chunk[2] as i64 - min_y as i64) as usize);
                    let c = chunk[3];
                    if c > grid[idx] {
                        grid[idx] = c;
                    }
                }
            }
        }
        for dx in 0..wu {
            let x = (min_x as i64 + dx as i64) as i32;
            let col_base = dx * hu;
            for dy in 0..hu {
                let c = grid[col_base + dy];
                if c != i32::MIN {
                    flat.push(target_l);
                    flat.push(x);
                    flat.push((min_y as i64 + dy as i64) as i32);
                    flat.push(c);
                }
            }
        }
    }

    if !fallback_layers.is_empty() {
        if fallback_layers.len() == layers.len() {
            let mut map: rustc_hash::FxHashMap<(i32, i32, i32), i32> =
                rustc_hash::FxHashMap::default();
            map.reserve(nrows);
            for chunk in rows.chunks_exact(4) {
                let key = (chunk[0], chunk[1], chunk[2]);
                let cost = chunk[3];
                map.entry(key)
                    .and_modify(|c| {
                        if cost > *c {
                            *c = cost;
                        }
                    })
                    .or_insert(cost);
            }
            let mut items: Vec<((i32, i32, i32), i32)> = map.into_iter().collect();
            items.sort_unstable_by_key(|&(k, _)| k);
            flat.clear();
            flat.reserve(items.len() * 4);
            for ((l, x, y), c) in items {
                flat.push(l);
                flat.push(x);
                flat.push(y);
                flat.push(c);
            }
        } else {
            let mut by_layer: Vec<(i32, Vec<i32>)> = Vec::with_capacity(layers.len());
            let mut pos = 0usize;
            for lb in &layers {
                if fallback_layers.contains(&lb.lidx) {
                    let mut map: rustc_hash::FxHashMap<(i32, i32), i32> =
                        rustc_hash::FxHashMap::default();
                    map.reserve(lb.count);
                    for chunk in rows.chunks_exact(4) {
                        if chunk[0] == lb.lidx {
                            let cost = chunk[3];
                            map.entry((chunk[1], chunk[2]))
                                .and_modify(|c| {
                                    if cost > *c {
                                        *c = cost;
                                    }
                                })
                                .or_insert(cost);
                        }
                    }
                    let mut items: Vec<((i32, i32), i32)> = map.into_iter().collect();
                    items.sort_unstable_by_key(|&(k, _)| k);
                    let mut lf = Vec::with_capacity(items.len() * 4);
                    for ((x, y), c) in items {
                        lf.push(lb.lidx);
                        lf.push(x);
                        lf.push(y);
                        lf.push(c);
                    }
                    by_layer.push((lb.lidx, lf));
                } else {
                    let start = pos;
                    while pos < flat.len() && flat[pos] == lb.lidx {
                        pos += 4;
                    }
                    by_layer.push((lb.lidx, flat[start..pos].to_vec()));
                }
            }
            flat.clear();
            for (_, lf) in by_layer {
                flat.extend_from_slice(&lf);
            }
        }
    }
    flat
}

/// Fast Rust twin of `plane_fragility.py:_dedup_max`: reduces `(N, 4)` int32
/// `[layer, gx, gy, cost]` to one row per `(layer, gx, gy)` keeping max cost.
#[pyfunction]
pub fn dedup_max_lxyc_rs<'py>(
    py: Python<'py>,
    arr: PyReadonlyArray2<i32>,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let view = arr.as_array();
    let nrows = view.nrows();
    if nrows == 0 {
        let empty = numpy::ndarray::Array2::<i32>::zeros((0, 4));
        return Ok(empty.into_pyarray(py));
    }
    if view.ncols() != 4 {
        return Err(PyValueError::new_err(
            "dedup_max_lxyc_rs expects array of shape (N, 4)",
        ));
    }
    let flat = if let Some(sl) = view.as_slice() {
        dedup_max_lxyc_flat(sl)
    } else {
        let mut owned = Vec::with_capacity(nrows * 4);
        for row in view.rows() {
            owned.push(row[0]);
            owned.push(row[1]);
            owned.push(row[2]);
            owned.push(row[3]);
        }
        dedup_max_lxyc_flat(&owned)
    };
    let n = flat.len() / 4;
    let out = numpy::ndarray::Array2::from_shape_vec((n, 4), flat)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

/// Fast Rust twin of `si_enforce.py:_filter_own_pad_exempt`.
#[pyfunction]
pub fn filter_own_pad_exempt_rs<'py>(
    py: Python<'py>,
    arr: PyReadonlyArray2<i32>,
    exempt_by_layer: Vec<(i32, PyReadonlyArray2<i32>)>,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let view = arr.as_array();
    let nrows = view.nrows();
    if nrows == 0 || exempt_by_layer.is_empty() {
        return Ok(view.to_owned().into_pyarray(py));
    }
    if view.ncols() != 4 {
        return Err(PyValueError::new_err(
            "filter_own_pad_exempt_rs expects array of shape (N, 4)",
        ));
    }
    let ex_layers = build_layer_exempt(&exempt_by_layer)?;
    if ex_layers.is_empty() {
        return Ok(view.to_owned().into_pyarray(py));
    }
    let mut flat = Vec::with_capacity(nrows * 4);
    let mut kept = 0usize;
    if let Some(sl) = view.as_slice() {
        for chunk in sl.chunks_exact(4) {
            if !is_cell_exempt(&ex_layers, chunk[0], chunk[1], chunk[2]) {
                flat.extend_from_slice(chunk);
                kept += 1;
            }
        }
    } else {
        for row in view.rows() {
            if !is_cell_exempt(&ex_layers, row[0], row[1], row[2]) {
                flat.push(row[0]);
                flat.push(row[1]);
                flat.push(row[2]);
                flat.push(row[3]);
                kept += 1;
            }
        }
    }
    let out = numpy::ndarray::Array2::from_shape_vec((kept, 4), flat)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

/// Exact Rust twin of `beautify_jog.py:_poly_dir_dev_check`.
#[pyfunction]
pub fn poly_dir_dev_check_rs(
    src_poly: Vec<(f64, f64)>,
    tgt_segs: Vec<(f64, f64, f64, f64, f64)>,
    limit: f64,
    early_ok_sq: f64,
    skip_endpoints: bool,
) -> (bool, bool) {
    let limit_sq = limit * limit;
    let mut exceeds_early = false;
    let n_src = src_poly.len();
    let n_tgt = tgt_segs.len();
    if n_tgt == 0 {
        return (false, true);
    }
    let k0 = if skip_endpoints && n_src >= 2 { 1 } else { 0 };
    let k1 = if skip_endpoints && n_src >= 2 { n_src - 1 } else { n_src };

    #[inline]
    fn min_dist_sq(px: f64, py: f64, tgt: &[(f64, f64, f64, f64, f64)], early_ok_sq: f64) -> f64 {
        let mut best = f64::INFINITY;
        for &(ax, ay, dx, dy, inv) in tgt {
            let (rx, ry) = if inv == 0.0 {
                (px - ax, py - ay)
            } else {
                let t = ((px - ax) * dx + (py - ay) * dy) * inv;
                if t <= 0.0 {
                    (px - ax, py - ay)
                } else if t >= 1.0 {
                    (px - (ax + dx), py - (ay + dy))
                } else {
                    (px - (ax + t * dx), py - (ay + t * dy))
                }
            };
            let d2 = rx * rx + ry * ry;
            if d2 < best {
                best = d2;
                if best <= early_ok_sq {
                    break;
                }
            }
        }
        best
    }

    for k in k0..k1 {
        let (px, py) = src_poly[k];
        let d2 = min_dist_sq(px, py, &tgt_segs, early_ok_sq);
        if d2 > limit_sq {
            return (false, true);
        }
        if d2 > early_ok_sq {
            exceeds_early = true;
        }
    }
    if n_src >= 2 {
        for qi in 0..(n_src - 1) {
            let (x0s, y0s) = src_poly[qi];
            let (x1s, y1s) = src_poly[qi + 1];
            let sdx = x1s - x0s;
            let sdy = y1s - y0s;
            let ls = sdx.hypot(sdy);
            let n_sub = ((ls / 0.4) as usize + 1).min(16);
            if n_sub <= 1 {
                continue;
            }
            let inv_n = 1.0 / (n_sub as f64);
            for sk in 1..n_sub {
                let tf = (sk as f64) * inv_n;
                let px = x0s + tf * sdx;
                let py = y0s + tf * sdy;
                let d2 = min_dist_sq(px, py, &tgt_segs, early_ok_sq);
                if d2 > limit_sq {
                    return (false, true);
                }
                if d2 > early_ok_sq {
                    exceeds_early = true;
                }
            }
        }
    }
    (true, exceeds_early)
}

/// Fast Rust even-odd ray-cast `point_in_poly` for a batch of points against one polygon.
#[pyfunction]
pub fn points_in_poly_batch_rs(
    pts: Vec<(f64, f64)>,
    poly: Vec<(f64, f64)>,
) -> Vec<bool> {
    let n_pts = pts.len();
    let n = poly.len();
    if n_pts == 0 || n < 3 {
        return vec![false; n_pts];
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in &poly {
        if x < min_x { min_x = x; }
        if x > max_x { max_x = x; }
        if y < min_y { min_y = y; }
        if y > max_y { max_y = y; }
    }
    let mut out = vec![false; n_pts];
    for (pi, &(x, y)) in pts.iter().enumerate() {
        if x < min_x || x > max_x || y < min_y || y > max_y {
            continue;
        }
        let mut inside = false;
        for i in 0..n {
            let (x1, y1) = poly[i];
            let (x2, y2) = poly[(i + 1) % n];
            if (y1 > y) != (y2 > y) {
                let xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1);
                if x < xc {
                    inside = !inside;
                }
            }
        }
        out[pi] = inside;
    }
    out
}


/// Compute exact vertical `(gx, y_lo, y_hi)` spans for a polygon keepout (with
/// optional holes) using exact scanline ray-casting and banded edge distance.
/// Shared by `GridObstacleMap::stamp_keepout_polygon` and
/// `keepout_polygon_vertical_spans_rs`.
pub(crate) fn compute_keepout_polygon_spans(
    outer_poly: &[(f64, f64)],
    holes: &[Vec<(f64, f64)>],
    track_clear: f64,
    via_clear: f64,
    grid_step: f64,
    tie_eps: f64,
    block_tracks: bool,
    block_vias: bool,
    clip: Option<(f64, f64, f64, f64)>,
) -> (Vec<(i32, i32, i32)>, Vec<(i32, i32, i32)>) {
    if outer_poly.len() < 3 || grid_step <= 0.0 || (!block_tracks && !block_vias) {
        return (Vec::new(), Vec::new());
    }
    let margin = track_clear.max(via_clear) + grid_step;
    let mut o_min_x = f64::INFINITY;
    let mut o_max_x = f64::NEG_INFINITY;
    let mut o_min_y = f64::INFINITY;
    let mut o_max_y = f64::NEG_INFINITY;
    for &(x, y) in outer_poly {
        if x < o_min_x { o_min_x = x; }
        if x > o_max_x { o_max_x = x; }
        if y < o_min_y { o_min_y = y; }
        if y > o_max_y { o_max_y = y; }
    }
    let mut cmin_x = o_min_x - margin;
    let mut cmax_x = o_max_x + margin;
    let mut cmin_y = o_min_y - margin;
    let mut cmax_y = o_max_y + margin;
    if let Some((cx0, cy0, cx1, cy1)) = clip {
        if cx0 > cmin_x { cmin_x = cx0; }
        if cy0 > cmin_y { cmin_y = cy0; }
        if cx1 < cmax_x { cmax_x = cx1; }
        if cy1 < cmax_y { cmax_y = cy1; }
        if cmin_x > cmax_x || cmin_y > cmax_y {
            return (Vec::new(), Vec::new());
        }
    }
    let gx_lo = (cmin_x / grid_step).round_ties_even() as i32;
    let gx_hi = (cmax_x / grid_step).round_ties_even() as i32;
    let gy_lo = (cmin_y / grid_step).round_ties_even() as i32;
    let gy_hi = (cmax_y / grid_step).round_ties_even() as i32;
    if gx_hi < gx_lo || gy_hi < gy_lo {
        return (Vec::new(), Vec::new());
    }
    let Some(nx_span) = gx_hi.checked_sub(gx_lo).and_then(|d| d.checked_add(1)) else {
        return (Vec::new(), Vec::new());
    };
    if nx_span <= 0 || nx_span > 50_000_000 {
        return (Vec::new(), Vec::new());
    }
    let nx = nx_span as usize;
    let t_thr = track_clear - tie_eps;
    let v_thr = via_clear - tie_eps;
    let t_thr_sq = if t_thr > 0.0 { t_thr * t_thr } else { -1.0 };
    let v_thr_sq = if v_thr > 0.0 { v_thr * v_thr } else { -1.0 };
    let max_thr = t_thr.max(v_thr).max(0.0);

    struct Edge {
        x1: f64, y1: f64, _x2: f64, y2: f64,
        dx: f64, dy: f64, len_sq: f64,
        min_x: f64, max_x: f64, min_y: f64, max_y: f64,
    }
    fn build_edges(poly: &[(f64, f64)]) -> (Vec<Edge>, f64, f64, f64, f64) {
        let n = poly.len();
        let mut edges = Vec::with_capacity(n);
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..n {
            let (x1, y1) = poly[i];
            let (x2, y2) = poly[(i + 1) % n];
            let dx = x2 - x1;
            let dy = y2 - y1;
            let ex0 = x1.min(x2);
            let ex1 = x1.max(x2);
            let ey0 = y1.min(y2);
            let ey1 = y1.max(y2);
            if ex0 < min_x { min_x = ex0; }
            if ex1 > max_x { max_x = ex1; }
            if ey0 < min_y { min_y = ey0; }
            if ey1 > max_y { max_y = ey1; }
            edges.push(Edge {
                x1, y1, _x2: x2, y2, dx, dy,
                len_sq: dx * dx + dy * dy,
                min_x: ex0, max_x: ex1, min_y: ey0, max_y: ey1,
            });
        }
        (edges, min_x, max_x, min_y, max_y)
    }
    #[inline]
    fn pt_edge_dist_sq(px: f64, py: f64, e: &Edge) -> f64 {
        if e.len_sq < 1e-10 {
            let rx = px - e.x1;
            let ry = py - e.y1;
            return rx * rx + ry * ry;
        }
        let t = (((px - e.x1) * e.dx + (py - e.y1) * e.dy) / e.len_sq).clamp(0.0, 1.0);
        let cx = e.x1 + t * e.dx;
        let cy = e.y1 + t * e.dy;
        let rx = px - cx;
        let ry = py - cy;
        rx * rx + ry * ry
    }

    let (o_edges, _, _, _, _) = build_edges(outer_poly);
    let hole_data: Vec<(Vec<Edge>, f64, f64, f64, f64)> = holes
        .iter()
        .filter(|h| h.len() >= 3)
        .map(|h| build_edges(h))
        .collect();

    let mut t_run_lo: Vec<Option<i32>> = if block_tracks { vec![None; nx] } else { Vec::new() };
    let mut v_run_lo: Vec<Option<i32>> = if block_vias { vec![None; nx] } else { Vec::new() };
    let mut t_spans: Vec<(i32, i32, i32)> = Vec::new();
    let mut v_spans: Vec<(i32, i32, i32)> = Vec::new();
    let mut x_cross: Vec<f64> = Vec::with_capacity(16);
    let mut row_o_edges: Vec<usize> = Vec::with_capacity(o_edges.len());
    let mut h_cross: Vec<f64> = Vec::with_capacity(16);

    for gy in gy_lo..=gy_hi {
        let py = (gy as f64) * grid_step;
        x_cross.clear();
        row_o_edges.clear();
        for (ei, e) in o_edges.iter().enumerate() {
            if (e.y1 > py) != (e.y2 > py) {
                x_cross.push(e.x1 + (py - e.y1) * e.dx / e.dy);
            }
            if py >= e.min_y - max_thr && py <= e.max_y + max_thr {
                row_o_edges.push(ei);
            }
        }
        x_cross.sort_unstable_by(|a, b| a.total_cmp(b));
        let n_cross = x_cross.len();

        let mut active_holes: Vec<(usize, Vec<f64>, Vec<usize>)> = Vec::new();
        for (hi_idx, (he, _, _, hmin_y, hmax_y)) in hole_data.iter().enumerate() {
            if py < *hmin_y || py > *hmax_y {
                continue;
            }
            h_cross.clear();
            let mut h_row_edges = Vec::new();
            for (ei, e) in he.iter().enumerate() {
                if (e.y1 > py) != (e.y2 > py) {
                    h_cross.push(e.x1 + (py - e.y1) * e.dx / e.dy);
                }
                if py >= e.min_y - max_thr && py <= e.max_y + max_thr {
                    h_row_edges.push(ei);
                }
            }
            if !h_cross.is_empty() {
                h_cross.sort_unstable_by(|a, b| a.total_cmp(b));
                active_holes.push((hi_idx, h_cross.clone(), h_row_edges));
            }
        }

        let mut cidx = 0usize;
        for col in 0..nx {
            let gx = gx_lo + col as i32;
            let px = (gx as f64) * grid_step;
            while cidx < n_cross && x_cross[cidx] <= px {
                cidx += 1;
            }
            let inside = ((n_cross - cidx) & 1) == 1;
            let (mut tb, mut vb) = if inside {
                (block_tracks, block_vias)
            } else if row_o_edges.is_empty() {
                (false, false)
            } else {
                let mut min_d2 = f64::INFINITY;
                for &ei in &row_o_edges {
                    let e = &o_edges[ei];
                    if px < e.min_x - max_thr || px > e.max_x + max_thr {
                        continue;
                    }
                    let d2 = pt_edge_dist_sq(px, py, e);
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                }
                (block_tracks && min_d2 < t_thr_sq, block_vias && min_d2 < v_thr_sq)
            };

            if (tb || vb) && !active_holes.is_empty() {
                for (hi_idx, hc, hre) in &active_holes {
                    let (he, hmin_x, hmax_x, _, _) = &hole_data[*hi_idx];
                    if px < *hmin_x || px > *hmax_x {
                        continue;
                    }
                    let pos = hc.partition_point(|&xc| xc <= px);
                    if ((hc.len() - pos) & 1) == 1 {
                        let mut h_min_d2 = f64::INFINITY;
                        for &ei in hre {
                            let e = &he[ei];
                            if px < e.min_x - max_thr || px > e.max_x + max_thr {
                                continue;
                            }
                            let d2 = pt_edge_dist_sq(px, py, e);
                            if d2 < h_min_d2 {
                                h_min_d2 = d2;
                            }
                        }
                        if tb && h_min_d2 >= t_thr_sq {
                            tb = false;
                        }
                        if vb && h_min_d2 >= v_thr_sq {
                            vb = false;
                        }
                        if !tb && !vb {
                            break;
                        }
                    }
                }
            }

            if block_tracks {
                if tb {
                    if t_run_lo[col].is_none() {
                        t_run_lo[col] = Some(gy);
                    }
                } else if let Some(lo) = t_run_lo[col].take() {
                    t_spans.push((gx, lo, gy - 1));
                }
            }
            if block_vias {
                if vb {
                    if v_run_lo[col].is_none() {
                        v_run_lo[col] = Some(gy);
                    }
                } else if let Some(lo) = v_run_lo[col].take() {
                    v_spans.push((gx, lo, gy - 1));
                }
            }
        }
    }
    if block_tracks {
        for col in 0..nx {
            if let Some(lo) = t_run_lo[col].take() {
                t_spans.push((gx_lo + col as i32, lo, gy_hi));
            }
        }
    }
    if block_vias {
        for col in 0..nx {
            if let Some(lo) = v_run_lo[col].take() {
                v_spans.push((gx_lo + col as i32, lo, gy_hi));
            }
        }
    }
    (t_spans, v_spans)
}

#[pyfunction]
#[pyo3(signature = (outer_poly, holes, track_clear, via_clear, grid_step, tie_eps, layer_idxs, block_tracks, block_vias, clip=None))]
pub fn keepout_polygon_vertical_spans_rs<'py>(
    py: Python<'py>,
    outer_poly: Vec<(f64, f64)>,
    holes: Vec<Vec<(f64, f64)>>,
    track_clear: f64,
    via_clear: f64,
    grid_step: f64,
    tie_eps: f64,
    layer_idxs: Vec<i32>,
    block_tracks: bool,
    block_vias: bool,
    clip: Option<(f64, f64, f64, f64)>,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<i32>>)> {
    let (t_spans, v_spans) = compute_keepout_polygon_spans(
        &outer_poly, &holes, track_clear, via_clear, grid_step, tie_eps,
        block_tracks, block_vias, clip,
    );
    let mut c_flat: Vec<i32> = Vec::with_capacity(t_spans.len().saturating_mul(layer_idxs.len()).saturating_mul(4));
    if block_tracks && !t_spans.is_empty() && !layer_idxs.is_empty() {
        for &li in &layer_idxs {
            for &(gx, lo, hi) in &t_spans {
                c_flat.push(gx);
                c_flat.push(lo);
                c_flat.push(hi);
                c_flat.push(li);
            }
        }
    }
    let mut v_flat: Vec<i32> = Vec::with_capacity(v_spans.len().saturating_mul(3));
    if block_vias && !v_spans.is_empty() {
        for &(gx, lo, hi) in &v_spans {
            v_flat.push(gx);
            v_flat.push(lo);
            v_flat.push(hi);
        }
    }
    let cm = c_flat.len() / 4;
    let vm = v_flat.len() / 3;
    let c_arr = numpy::ndarray::Array2::from_shape_vec((cm, 4), c_flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let v_arr = numpy::ndarray::Array2::from_shape_vec((vm, 3), v_flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((c_arr.into_pyarray(py), v_arr.into_pyarray(py)))
}

/// Exact Rust twin of `obstacle_map.py:add_rule_area_keepout_obstacles` keep-in branch:
/// computes `(track_spans, via_spans)` as vertical `(gx, y_lo, y_hi)` runs for one or
/// more allowed polygons (each with optional holes), surrounded by a barrier band of
/// thickness `wall` and inward copper-clearance margins `in_track_clear` / `in_via_clear`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_keepin_polygon_spans(
    polys_with_holes: &[(Vec<(f64, f64)>, Vec<Vec<(f64, f64)>>)],
    in_track_clear: f64,
    in_via_clear: f64,
    wall: f64,
    grid_step: f64,
    tie_eps: f64,
    block_tracks: bool,
    block_vias: bool,
    clip: Option<(f64, f64, f64, f64)>,
) -> Result<(Vec<(i32, i32, i32)>, Vec<(i32, i32, i32)>), &'static str> {
    if grid_step <= 0.0 || (!block_tracks && !block_vias) {
        return Ok((Vec::new(), Vec::new()));
    }
    let inv_step = 1.0 / grid_step;
    struct KiEdge {
        x1: f64, y1: f64, y2: f64,
        dx: f64, dy: f64, len_sq: f64,
        min_x: f64, max_x: f64, min_y: f64, max_y: f64,
    }
    fn build_edges(poly: &[(f64, f64)]) -> (Vec<KiEdge>, f64, f64, f64, f64) {
        let n = poly.len();
        let mut edges = Vec::with_capacity(n);
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..n {
            let (x1, y1) = poly[i];
            let (x2, y2) = poly[(i + 1) % n];
            let dx = x2 - x1;
            let dy = y2 - y1;
            let ex0 = x1.min(x2);
            let ex1 = x1.max(x2);
            let ey0 = y1.min(y2);
            let ey1 = y1.max(y2);
            if ex0 < min_x { min_x = ex0; }
            if ex1 > max_x { max_x = ex1; }
            if ey0 < min_y { min_y = ey0; }
            if ey1 > max_y { max_y = ey1; }
            edges.push(KiEdge {
                x1, y1, y2, dx, dy,
                len_sq: dx * dx + dy * dy,
                min_x: ex0, max_x: ex1, min_y: ey0, max_y: ey1,
            });
        }
        (edges, min_x, max_x, min_y, max_y)
    }
    #[inline]
    fn pt_edge_dist_sq(px: f64, py: f64, e: &KiEdge) -> f64 {
        if e.len_sq < 1e-10 {
            let rx = px - e.x1;
            let ry = py - e.y1;
            return rx * rx + ry * ry;
        }
        let t = (((px - e.x1) * e.dx + (py - e.y1) * e.dy) / e.len_sq).clamp(0.0, 1.0);
        let cx = e.x1 + t * e.dx;
        let cy = e.y1 + t * e.dy;
        let rx = px - cx;
        let ry = py - cy;
        rx * rx + ry * ry
    }

    struct PolyData {
        edges: Vec<KiEdge>,
        r_gx_lo: i32,
        r_gx_hi: i32,
        r_gy_lo: i32,
        r_gy_hi: i32,
        holes: Vec<(Vec<KiEdge>, f64, f64, f64, f64)>,
    }

    let mut all_min_x = f64::INFINITY;
    let mut all_max_x = f64::NEG_INFINITY;
    let mut all_min_y = f64::INFINITY;
    let mut all_max_y = f64::NEG_INFINITY;
    let mut raw_polys: Vec<(&[(f64, f64)], &[Vec<(f64, f64)>])> = Vec::new();
    for (p, hs) in polys_with_holes {
        if p.len() < 3 {
            continue;
        }
        for &(x, y) in p {
            if x < all_min_x { all_min_x = x; }
            if x > all_max_x { all_max_x = x; }
            if y < all_min_y { all_min_y = y; }
            if y > all_max_y { all_max_y = y; }
        }
        raw_polys.push((p.as_slice(), hs.as_slice()));
    }
    if raw_polys.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let outer_margin = wall + grid_step;
    let mut ux0 = (all_min_x - wall) - grid_step;
    let mut uy0 = (all_min_y - wall) - grid_step;
    let mut ux1 = (all_max_x + wall) + grid_step;
    let mut uy1 = (all_max_y + wall) + grid_step;
    if let Some((cx0, cy0, cx1, cy1)) = clip {
        if cx0 > ux0 { ux0 = cx0; }
        if cy0 > uy0 { uy0 = cy0; }
        if cx1 < ux1 { ux1 = cx1; }
        if cy1 < uy1 { uy1 = cy1; }
        if ux0 > ux1 || uy0 > uy1 {
            let wgx0 = (cx0 * inv_step).round_ties_even() as i32;
            let wgy0 = (cy0 * inv_step).round_ties_even() as i32;
            let wgx1 = (cx1 * inv_step).round_ties_even() as i32;
            let wgy1 = (cy1 * inv_step).round_ties_even() as i32;
            if wgx1 < wgx0 || wgy1 < wgy0 {
                return Ok((Vec::new(), Vec::new()));
            }
            let Some(wnx) = wgx1.checked_sub(wgx0).and_then(|d| d.checked_add(1)) else {
                return Err("compute_keepin_polygon_spans: clip-outside span overflow");
            };
            if wnx <= 0 {
                return Ok((Vec::new(), Vec::new()));
            }
            if wnx > 50_000_000 {
                return Err("compute_keepin_polygon_spans: clip-outside span exceeds limit");
            }
            let mut spans = Vec::with_capacity(wnx as usize);
            for gx in wgx0..=wgx1 {
                spans.push((gx, wgy0, wgy1));
            }
            let t_sp = if block_tracks { spans.clone() } else { Vec::new() };
            let v_sp = if block_vias { spans } else { Vec::new() };
            return Ok((t_sp, v_sp));
        }
    }

    let u_gx_lo = (ux0 * inv_step).round_ties_even() as i32;
    let u_gy_lo = (uy0 * inv_step).round_ties_even() as i32;
    let u_gx_hi = (ux1 * inv_step).round_ties_even() as i32;
    let u_gy_hi = (uy1 * inv_step).round_ties_even() as i32;
    if u_gx_hi < u_gx_lo || u_gy_hi < u_gy_lo {
        return Ok((Vec::new(), Vec::new()));
    }
    let Some(nx_span) = u_gx_hi.checked_sub(u_gx_lo).and_then(|d| d.checked_add(1)) else {
        return Err("compute_keepin_polygon_spans: grid span overflow");
    };
    if nx_span <= 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if nx_span > 50_000_000 {
        return Err("compute_keepin_polygon_spans: grid span exceeds limit");
    }
    let nx = nx_span as usize;

    let mut poly_data: Vec<PolyData> = Vec::with_capacity(raw_polys.len());
    for (p_ring, p_holes) in &raw_polys {
        let (edges, pmin_x, pmax_x, pmin_y, pmax_y) = build_edges(p_ring);
        let px0 = (pmin_x - outer_margin).max(ux0);
        let py0 = (pmin_y - outer_margin).max(uy0);
        let px1 = (pmax_x + outer_margin).min(ux1);
        let py1 = (pmax_y + outer_margin).min(uy1);
        if px0 > px1 || py0 > py1 {
            continue;
        }
        let r_gx_lo = (px0 * inv_step).round_ties_even() as i32;
        let r_gy_lo = (py0 * inv_step).round_ties_even() as i32;
        let r_gx_hi = (px1 * inv_step).round_ties_even() as i32;
        let r_gy_hi = (py1 * inv_step).round_ties_even() as i32;
        if r_gx_hi < r_gx_lo || r_gy_hi < r_gy_lo {
            continue;
        }
        let holes: Vec<(Vec<KiEdge>, f64, f64, f64, f64)> = p_holes
            .iter()
            .filter(|h| h.len() >= 3)
            .map(|h| build_edges(h))
            .collect();
        poly_data.push(PolyData {
            edges, r_gx_lo, r_gx_hi, r_gy_lo, r_gy_hi, holes,
        });
    }
    if poly_data.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let t_thr = in_track_clear - tie_eps;
    let v_thr = in_via_clear - tie_eps;
    let t_thr_sq = if t_thr > 0.0 { t_thr * t_thr } else { -1.0 };
    let v_thr_sq = if v_thr > 0.0 { v_thr * v_thr } else { -1.0 };
    let wall_sq = if wall >= 0.0 { wall * wall } else { -1.0 };
    let inside_band = t_thr.max(v_thr).max(0.0);
    let hole_band = in_track_clear.max(in_via_clear).max(0.0);

    let mut t_run_lo: Vec<Option<i32>> = if block_tracks { vec![None; nx] } else { Vec::new() };
    let mut v_run_lo: Vec<Option<i32>> = if block_vias { vec![None; nx] } else { Vec::new() };
    let mut t_spans: Vec<(i32, i32, i32)> = Vec::new();
    let mut v_spans: Vec<(i32, i32, i32)> = Vec::new();

    // Wave 30B: Row-level bulk scanline span fill + per-edge X-banded stamping
    // with reused scratch buffers (zero per-row Vec allocations; skips 95%+ of
    // edge distance checks on interior/exterior cells, bit-exact with reference).
    let box_x0 = (u_gx_lo as f64) * grid_step;
    let box_x1 = ((u_gx_lo + (nx as i32) - 1) as f64) * grid_step;
    let mut row_near_or_in = vec![false; nx];
    let mut row_allow_t = if block_tracks { vec![false; nx] } else { Vec::new() };
    let mut row_allow_v = if block_vias { vec![false; nx] } else { Vec::new() };
    let mut poly_in = vec![false; nx];
    let mut poly_at = if block_tracks { vec![false; nx] } else { Vec::new() };
    let mut poly_av = if block_vias { vec![false; nx] } else { Vec::new() };
    let mut x_cross: Vec<f64> = Vec::with_capacity(32);
    let mut h_cross: Vec<f64> = Vec::with_capacity(16);

    for gy in u_gy_lo..=u_gy_hi {
        let py = (gy as f64) * grid_step;
        row_near_or_in.fill(false);
        if block_tracks {
            row_allow_t.fill(false);
        }
        if block_vias {
            row_allow_v.fill(false);
        }

        for pd in &poly_data {
            if gy < pd.r_gy_lo || gy > pd.r_gy_hi {
                continue;
            }
            let pc0 = ((pd.r_gx_lo as i64) - (u_gx_lo as i64)).clamp(0, nx as i64) as usize;
            let pc1 = ((pd.r_gx_hi as i64) - (u_gx_lo as i64) + 1).clamp(0, nx as i64) as usize;
            if pc0 >= pc1 {
                continue;
            }
            x_cross.clear();
            for e in &pd.edges {
                if (e.y1 > py) != (e.y2 > py) {
                    x_cross.push(e.x1 + (py - e.y1) * e.dx / e.dy);
                }
            }
            poly_in[pc0..pc1].fill(false);
            let nc = x_cross.len();
            if nc > 0 {
                x_cross.sort_unstable_by(|a, b| a.total_cmp(b));
                let mut idx = 0usize;
                if (nc & 1) == 1 {
                    let c_end = poly_first_col_ge(x_cross[0], u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                        .clamp(pc0, pc1);
                    if pc0 < c_end {
                        poly_in[pc0..c_end].fill(true);
                    }
                    idx = 1;
                }
                while idx + 1 < nc {
                    let c_lo = poly_first_col_ge(x_cross[idx], u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                        .clamp(pc0, pc1);
                    let c_hi = poly_first_col_ge(x_cross[idx + 1], u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                        .clamp(pc0, pc1);
                    if c_lo < c_hi {
                        poly_in[c_lo..c_hi].fill(true);
                    }
                    idx += 2;
                }
            }

            // Inside cells are near_or_in and tentatively allowed for tracks & vias.
            for col in pc0..pc1 {
                if poly_in[col] {
                    row_near_or_in[col] = true;
                }
            }
            if block_tracks {
                poly_at[pc0..pc1].copy_from_slice(&poly_in[pc0..pc1]);
            }
            if block_vias {
                poly_av[pc0..pc1].copy_from_slice(&poly_in[pc0..pc1]);
            }

            // Outer wall band (outside cells within `wall` of any polygon edge -> near_or_in)
            if wall >= 0.0 {
                for e in &pd.edges {
                    if py < e.min_y - wall || py > e.max_y + wall {
                        continue;
                    }
                    let c0 = poly_first_col_ge(e.min_x - wall, u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                        .max(pc0);
                    let c1 = poly_first_col_gt(e.max_x + wall, u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                        .min(pc1);
                    for col in c0..c1 {
                        if row_near_or_in[col] {
                            continue;
                        }
                        let px = ((u_gx_lo + col as i32) as f64) * grid_step;
                        if pt_edge_dist_sq(px, py, e) <= wall_sq {
                            row_near_or_in[col] = true;
                        }
                    }
                }
            }

            // Inward clearance band along polygon edges (disallows inside cells within t_thr / v_thr)
            if inside_band > 0.0 {
                for e in &pd.edges {
                    if py < e.min_y - inside_band || py > e.max_y + inside_band {
                        continue;
                    }
                    let c0 = poly_first_col_ge(e.min_x - inside_band, u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                        .max(pc0);
                    let c1 = poly_first_col_gt(e.max_x + inside_band, u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                        .min(pc1);
                    for col in c0..c1 {
                        let need_t = block_tracks && poly_at[col];
                        let need_v = block_vias && poly_av[col];
                        if !need_t && !need_v {
                            continue;
                        }
                        let px = ((u_gx_lo + col as i32) as f64) * grid_step;
                        let d2 = pt_edge_dist_sq(px, py, e);
                        if need_t && d2 < t_thr_sq {
                            poly_at[col] = false;
                        }
                        if need_v && d2 < v_thr_sq {
                            poly_av[col] = false;
                        }
                    }
                }
            }

            // Holes inside this polygon (disallows hole interior + clearance band)
            for (he, hmin_x, hmax_x, hmin_y, hmax_y) in &pd.holes {
                if py < *hmin_y - hole_band || py > *hmax_y + hole_band {
                    continue;
                }
                let hc0 = poly_first_col_ge(*hmin_x - hole_band, u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                    .max(pc0);
                let hc1 = poly_first_col_gt(*hmax_x + hole_band, u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                    .min(pc1);
                if hc0 >= hc1 {
                    continue;
                }
                h_cross.clear();
                for e in he {
                    if (e.y1 > py) != (e.y2 > py) {
                        h_cross.push(e.x1 + (py - e.y1) * e.dx / e.dy);
                    }
                }
                let nhc = h_cross.len();
                if nhc > 0 {
                    h_cross.sort_unstable_by(|a, b| a.total_cmp(b));
                    let mut idx = 0usize;
                    if (nhc & 1) == 1 {
                        let c_end = poly_first_col_ge(h_cross[0], u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                            .clamp(hc0, hc1);
                        if hc0 < c_end {
                            if block_tracks { poly_at[hc0..c_end].fill(false); }
                            if block_vias { poly_av[hc0..c_end].fill(false); }
                        }
                        idx = 1;
                    }
                    while idx + 1 < nhc {
                        let c_lo = poly_first_col_ge(h_cross[idx], u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                            .clamp(hc0, hc1);
                        let c_hi = poly_first_col_ge(h_cross[idx + 1], u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                            .clamp(hc0, hc1);
                        if c_lo < c_hi {
                            if block_tracks { poly_at[c_lo..c_hi].fill(false); }
                            if block_vias { poly_av[c_lo..c_hi].fill(false); }
                        }
                        idx += 2;
                    }
                }
                for e in he {
                    if py < e.min_y - hole_band || py > e.max_y + hole_band {
                        continue;
                    }
                    let c0 = poly_first_col_ge(e.min_x - hole_band, u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                        .max(hc0);
                    let c1 = poly_first_col_gt(e.max_x + hole_band, u_gx_lo, nx, grid_step, inv_step, box_x0, box_x1)
                        .min(hc1);
                    for col in c0..c1 {
                        let need_t = block_tracks && poly_at[col];
                        let need_v = block_vias && poly_av[col];
                        if !need_t && !need_v {
                            continue;
                        }
                        let px = ((u_gx_lo + col as i32) as f64) * grid_step;
                        let d2 = pt_edge_dist_sq(px, py, e);
                        if need_t && d2 < t_thr_sq {
                            poly_at[col] = false;
                        }
                        if need_v && d2 < v_thr_sq {
                            poly_av[col] = false;
                        }
                    }
                }
            }

            if block_tracks {
                for col in pc0..pc1 {
                    if poly_at[col] {
                        row_allow_t[col] = true;
                    }
                }
            }
            if block_vias {
                for col in pc0..pc1 {
                    if poly_av[col] {
                        row_allow_v[col] = true;
                    }
                }
            }
        }

        if block_tracks {
            for col in 0..nx {
                if row_near_or_in[col] && !row_allow_t[col] {
                    if t_run_lo[col].is_none() {
                        t_run_lo[col] = Some(gy);
                    }
                } else if let Some(lo) = t_run_lo[col].take() {
                    t_spans.push((u_gx_lo + col as i32, lo, gy - 1));
                }
            }
        }
        if block_vias {
            for col in 0..nx {
                if row_near_or_in[col] && !row_allow_v[col] {
                    if v_run_lo[col].is_none() {
                        v_run_lo[col] = Some(gy);
                    }
                } else if let Some(lo) = v_run_lo[col].take() {
                    v_spans.push((u_gx_lo + col as i32, lo, gy - 1));
                }
            }
        }
    }
    if block_tracks {
        for col in 0..nx {
            if let Some(lo) = t_run_lo[col].take() {
                t_spans.push((u_gx_lo + col as i32, lo, u_gy_hi));
            }
        }
    }
    if block_vias {
        for col in 0..nx {
            if let Some(lo) = v_run_lo[col].take() {
                v_spans.push((u_gx_lo + col as i32, lo, u_gy_hi));
            }
        }
    }
    t_spans.sort_unstable();
    v_spans.sort_unstable();
    Ok((t_spans, v_spans))
}

#[pyfunction]
#[pyo3(signature = (polys_with_holes, in_track_clear, in_via_clear, wall, grid_step, tie_eps, layer_idxs, block_tracks, block_vias, clip=None))]
#[allow(clippy::too_many_arguments)]
pub fn keepin_polygon_vertical_spans_rs<'py>(
    py: Python<'py>,
    polys_with_holes: Vec<(Vec<(f64, f64)>, Vec<Vec<(f64, f64)>>)>,
    in_track_clear: f64,
    in_via_clear: f64,
    wall: f64,
    grid_step: f64,
    tie_eps: f64,
    layer_idxs: Vec<i32>,
    block_tracks: bool,
    block_vias: bool,
    clip: Option<(f64, f64, f64, f64)>,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<i32>>)> {
    let (t_spans, v_spans) = compute_keepin_polygon_spans(
        &polys_with_holes, in_track_clear, in_via_clear, wall, grid_step, tie_eps,
        block_tracks, block_vias, clip,
    ).map_err(PyValueError::new_err)?;
    let mut c_flat: Vec<i32> = Vec::with_capacity(t_spans.len().saturating_mul(layer_idxs.len()).saturating_mul(4));
    if block_tracks && !t_spans.is_empty() && !layer_idxs.is_empty() {
        for &li in &layer_idxs {
            for &(gx, lo, hi) in &t_spans {
                c_flat.push(gx);
                c_flat.push(lo);
                c_flat.push(hi);
                c_flat.push(li);
            }
        }
    }
    let mut v_flat: Vec<i32> = Vec::with_capacity(v_spans.len().saturating_mul(3));
    if block_vias && !v_spans.is_empty() {
        for &(gx, lo, hi) in &v_spans {
            v_flat.push(gx);
            v_flat.push(lo);
            v_flat.push(hi);
        }
    }
    let cm = c_flat.len() / 4;
    let vm = v_flat.len() / 3;
    let c_arr = numpy::ndarray::Array2::from_shape_vec((cm, 4), c_flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let v_arr = numpy::ndarray::Array2::from_shape_vec((vm, 3), v_flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((c_arr.into_pyarray(py), v_arr.into_pyarray(py)))
}

/// Fast Rust twin of `pairwise_clearances.py` `_rasterize_polygon_box` for a single
/// zone polygon: computes compact clipped 2D boolean masks for tracks and/or vias
/// using exact scanline ray-cast + Y-banded edge distance.
#[pyfunction]
#[pyo3(signature = (poly, grid_step, t_clear, v_clear, tie_eps, need_t, need_v, clip=None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn rasterize_polygon_clear_masks_rs<'py>(
    py: Python<'py>,
    poly: Vec<(f64, f64)>,
    grid_step: f64,
    t_clear: f64,
    v_clear: f64,
    tie_eps: f64,
    need_t: bool,
    need_v: bool,
    clip: Option<(f64, f64, f64, f64)>,
) -> PyResult<Option<(i32, i32, Option<Bound<'py, PyArray2<bool>>>, Option<Bound<'py, PyArray2<bool>>>)>> {
    if poly.len() < 3 || grid_step <= 0.0 || (!need_t && !need_v) {
        return Ok(None);
    }
    let margin = (if need_t { t_clear } else { 0.0 }).max(if need_v { v_clear } else { 0.0 }) + grid_step;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in &poly {
        if x < min_x { min_x = x; }
        if x > max_x { max_x = x; }
        if y < min_y { min_y = y; }
        if y > max_y { max_y = y; }
    }
    let mut cmin_x = min_x - margin;
    let mut cmax_x = max_x + margin;
    let mut cmin_y = min_y - margin;
    let mut cmax_y = max_y + margin;
    if let Some((cx0, cy0, cx1, cy1)) = clip {
        if cx0 > cmin_x { cmin_x = cx0; }
        if cy0 > cmin_y { cmin_y = cy0; }
        if cx1 < cmax_x { cmax_x = cx1; }
        if cy1 < cmax_y { cmax_y = cy1; }
        if cmin_x > cmax_x || cmin_y > cmax_y {
            return Ok(None);
        }
    }
    let inv_step = 1.0 / grid_step;
    let gx_lo = (cmin_x * inv_step).round_ties_even() as i32;
    let gx_hi = (cmax_x * inv_step).round_ties_even() as i32;
    let gy_lo = (cmin_y * inv_step).round_ties_even() as i32;
    let gy_hi = (cmax_y * inv_step).round_ties_even() as i32;
    if gx_hi < gx_lo || gy_hi < gy_lo {
        return Ok(None);
    }
    let Some(nx_i32) = gx_hi.checked_sub(gx_lo).and_then(|d| d.checked_add(1)) else {
        return Err(PyValueError::new_err("rasterize_polygon_clear_masks_rs: x span overflow"));
    };
    let Some(ny_i32) = gy_hi.checked_sub(gy_lo).and_then(|d| d.checked_add(1)) else {
        return Err(PyValueError::new_err("rasterize_polygon_clear_masks_rs: y span overflow"));
    };
    if nx_i32 <= 0 || ny_i32 <= 0 {
        return Ok(None);
    }
    let nx = nx_i32 as usize;
    let ny = ny_i32 as usize;
    let Some(total) = nx.checked_mul(ny) else {
        return Err(PyValueError::new_err("rasterize_polygon_clear_masks_rs: cell count overflow"));
    };
    if total > 100_000_000 {
        return Err(PyValueError::new_err("rasterize_polygon_clear_masks_rs: cell count exceeds limit"));
    }

    struct ZEdge {
        x1: f64, y1: f64, y2: f64,
        dx: f64, dy: f64, len_sq: f64,
        min_x: f64, max_x: f64, min_y: f64, max_y: f64,
    }
    let n = poly.len();
    let mut edges = Vec::with_capacity(n);
    for i in 0..n {
        let (x1, y1) = poly[i];
        let (x2, y2) = poly[(i + 1) % n];
        let dx = x2 - x1;
        let dy = y2 - y1;
        edges.push(ZEdge {
            x1, y1, y2, dx, dy,
            len_sq: dx * dx + dy * dy,
            min_x: x1.min(x2), max_x: x1.max(x2),
            min_y: y1.min(y2), max_y: y1.max(y2),
        });
    }
    let t_thr = t_clear - tie_eps;
    let v_thr = v_clear - tie_eps;
    let t_thr_sq = if t_thr > 0.0 { t_thr * t_thr } else { -1.0 };
    let v_thr_sq = if v_thr > 0.0 { v_thr * v_thr } else { -1.0 };
    let max_thr = (if need_t { t_thr } else { 0.0 }).max(if need_v { v_thr } else { 0.0 }).max(0.0);

    let box_x0 = (gx_lo as f64) * grid_step;
    let box_x1 = (gx_hi as f64) * grid_step;
    let box_y0 = (gy_lo as f64) * grid_step;
    let box_y1 = (gy_hi as f64) * grid_step;

    let all_finite = box_x0.is_finite()
        && box_x1.is_finite()
        && box_y0.is_finite()
        && box_y1.is_finite()
        && max_thr.is_finite()
        && inv_step.is_finite()
        && poly.iter().all(|&(x, y)| x.is_finite() && y.is_finite());

    let mut t_vec;
    let mut v_vec;
    if !all_finite {
        // Exact original naive scanline fallback for NaN / Inf / malformed geometry (M5).
        t_vec = if need_t { vec![false; total] } else { Vec::new() };
        v_vec = if need_v { vec![false; total] } else { Vec::new() };
        let mut x_cross = Vec::with_capacity(16);
        let mut row_edges = Vec::with_capacity(n);
        for row in 0..ny {
            let gy = gy_lo + row as i32;
            let py = (gy as f64) * grid_step;
            x_cross.clear();
            row_edges.clear();
            for (ei, e) in edges.iter().enumerate() {
                if (e.y1 > py) != (e.y2 > py) {
                    x_cross.push(e.x1 + (py - e.y1) * e.dx / e.dy);
                }
                if py >= e.min_y - max_thr && py <= e.max_y + max_thr {
                    row_edges.push(ei);
                }
            }
            x_cross.sort_unstable_by(|a, b| a.total_cmp(b));
            let n_cross = x_cross.len();
            let row_off = row * nx;
            let mut cidx = 0usize;
            for col in 0..nx {
                let px = ((gx_lo + col as i32) as f64) * grid_step;
                while cidx < n_cross && x_cross[cidx] <= px {
                    cidx += 1;
                }
                let inside = ((n_cross - cidx) & 1) == 1;
                if inside {
                    if need_t { t_vec[row_off + col] = true; }
                    if need_v { v_vec[row_off + col] = true; }
                } else if !row_edges.is_empty() {
                    let mut min_d2 = f64::INFINITY;
                    for &ei in &row_edges {
                        let e = &edges[ei];
                        if px < e.min_x - max_thr || px > e.max_x + max_thr {
                            continue;
                        }
                        let d2 = if e.len_sq < 1e-10 {
                            let rx = px - e.x1;
                            let ry = py - e.y1;
                            rx * rx + ry * ry
                        } else {
                            let t = (((px - e.x1) * e.dx + (py - e.y1) * e.dy) / e.len_sq).clamp(0.0, 1.0);
                            let rx = px - (e.x1 + t * e.dx);
                            let ry = py - (e.y1 + t * e.dy);
                            rx * rx + ry * ry
                        };
                        if d2 < min_d2 {
                            min_d2 = d2;
                        }
                    }
                    if need_t && min_d2 < t_thr_sq {
                        t_vec[row_off + col] = true;
                    }
                    if need_v && min_d2 < v_thr_sq {
                        v_vec[row_off + col] = true;
                    }
                }
            }
        }
    } else {
        // Pass 0 (exact constant-region fast path): if no edge bbox overlaps the
        // clearance-expanded grid box AND every edge crossing [box_y0, box_y1] has
        // monotonically verified interpolated crossings strictly > box_x1 (right) or
        // <= box_x0 (left) — guarding against floating-point cancellation (M4) —
        // every pixel has identical inside parity and zero edge-distance hits.
        let mut is_const_region = true;
        let mut const_right_crossings: usize = 0;
        for e in &edges {
            let overlaps_x = e.max_x >= box_x0 - max_thr && e.min_x <= box_x1 + max_thr;
            let overlaps_y = e.max_y >= box_y0 - max_thr && e.min_y <= box_y1 + max_thr;
            if overlaps_x && overlaps_y {
                is_const_region = false;
                break;
            }
            let y1_above = e.y1 > box_y1;
            let y2_above = e.y2 > box_y1;
            let y1_below = e.y1 <= box_y0;
            let y2_below = e.y2 <= box_y0;
            if (y1_above && y2_above) || (y1_below && y2_below) {
                continue;
            }
            if e.min_x > box_x1 + max_thr {
                if (y1_above && y2_below) || (y2_above && y1_below) {
                    // Verify actual interpolated crossings at both y extremes stay > box_x1
                    let xc0 = e.x1 + (box_y0 - e.y1) * e.dx / e.dy;
                    let xc1 = e.x1 + (box_y1 - e.y1) * e.dx / e.dy;
                    let scale = e.x1.abs().max(e.dx.abs()).max(box_x1.abs()).max(1.0);
                    let safe_eps = 16.0 * f64::EPSILON * scale;
                    if xc0.is_finite() && xc1.is_finite()
                        && xc0 > box_x1 + safe_eps && xc1 > box_x1 + safe_eps
                    {
                        const_right_crossings += 1;
                        continue;
                    }
                }
                is_const_region = false;
                break;
            }
            // Left-of-box edge overlapping [box_y0, box_y1]: verify interpolated crossing <= box_x0
            if e.max_x < box_x0 - max_thr {
                let xc0 = e.x1 + (box_y0 - e.y1) * e.dx / e.dy;
                let xc1 = e.x1 + (box_y1 - e.y1) * e.dx / e.dy;
                let scale = e.x1.abs().max(e.dx.abs()).max(box_x0.abs()).max(1.0);
                let safe_eps = 16.0 * f64::EPSILON * scale;
                if !(xc0.is_finite() && xc1.is_finite()
                    && xc0 <= box_x0 - safe_eps && xc1 <= box_x0 - safe_eps)
                {
                    is_const_region = false;
                    break;
                }
            }
        }

        if is_const_region {
            let inside0 = (const_right_crossings & 1) == 1;
            t_vec = if need_t { vec![inside0; total] } else { Vec::new() };
            v_vec = if need_v { vec![inside0; total] } else { Vec::new() };
        } else {
            t_vec = if need_t { vec![false; total] } else { Vec::new() };
            v_vec = if need_v { vec![false; total] } else { Vec::new() };
            let mut x_cross = Vec::with_capacity(16);

            // Pass 1 (scanline interior span fill): overflow-safe f64 clamping before i64 cast (M5).
            #[inline]
            fn first_col_ge(
                x: f64,
                gx_lo: i32,
                nx: usize,
                grid_step: f64,
                inv_step: f64,
                box_x0: f64,
                box_x1: f64,
            ) -> usize {
                if !x.is_finite() {
                    return if x.is_sign_negative() { 0 } else { nx };
                }
                if x <= box_x0 {
                    return 0;
                }
                if x > box_x1 {
                    return nx;
                }
                let scaled = (x * inv_step).floor();
                let lo_f = gx_lo as f64;
                let hi_f = lo_f + (nx as f64);
                let mut col = if !scaled.is_finite() || scaled <= lo_f {
                    0usize
                } else if scaled >= hi_f {
                    nx
                } else {
                    (scaled - lo_f) as usize
                };
                while col > 0 && (((gx_lo + (col - 1) as i32) as f64) * grid_step) >= x {
                    col -= 1;
                }
                while col < nx && (((gx_lo + col as i32) as f64) * grid_step) < x {
                    col += 1;
                }
                col
            }

            #[inline]
            fn clamp_f64_to_idx(val_scaled: f64, base: i32, limit: usize) -> usize {
                let base_f = base as f64;
                let lim_f = base_f + (limit as f64);
                if !val_scaled.is_finite() {
                    return if val_scaled.is_sign_negative() { 0 } else { limit };
                }
                if val_scaled <= base_f {
                    0
                } else if val_scaled >= lim_f {
                    limit
                } else {
                    (val_scaled - base_f) as usize
                }
            }

            for row in 0..ny {
                let gy = gy_lo + row as i32;
                let py = (gy as f64) * grid_step;
                x_cross.clear();
                let mut has_nan = false;
                for e in &edges {
                    if (e.y1 > py) != (e.y2 > py) {
                        let xc = e.x1 + (py - e.y1) * e.dx / e.dy;
                        if xc.is_nan() {
                            has_nan = true;
                        }
                        x_cross.push(xc);
                    }
                }
                let n_cross = x_cross.len();
                if n_cross == 0 {
                    continue;
                }
                x_cross.sort_unstable_by(|a, b| a.total_cmp(b));
                let row_off = row * nx;
                if has_nan {
                    // Exact fallback for NaN crossings produced by 0/0 / inf-inf (M5)
                    let mut cidx = 0usize;
                    for col in 0..nx {
                        let px = ((gx_lo + col as i32) as f64) * grid_step;
                        while cidx < n_cross && x_cross[cidx] <= px {
                            cidx += 1;
                        }
                        if ((n_cross - cidx) & 1) == 1 {
                            if need_t { t_vec[row_off + col] = true; }
                            if need_v { v_vec[row_off + col] = true; }
                        }
                    }
                    continue;
                }
                if (n_cross & 1) == 1 {
                    let c_end = first_col_ge(x_cross[0], gx_lo, nx, grid_step, inv_step, box_x0, box_x1);
                    if c_end > 0 {
                        if need_t { t_vec[row_off..row_off + c_end].fill(true); }
                        if need_v { v_vec[row_off..row_off + c_end].fill(true); }
                    }
                    let mut k = 1usize;
                    while k + 1 < n_cross {
                        let lo_x = x_cross[k];
                        let hi_x = x_cross[k + 1];
                        if hi_x >= box_x0 && lo_x <= box_x1 {
                            let c0 = first_col_ge(lo_x, gx_lo, nx, grid_step, inv_step, box_x0, box_x1);
                            let c1 = first_col_ge(hi_x, gx_lo, nx, grid_step, inv_step, box_x0, box_x1);
                            if c0 < c1 {
                                if need_t { t_vec[row_off + c0..row_off + c1].fill(true); }
                                if need_v { v_vec[row_off + c0..row_off + c1].fill(true); }
                            }
                        }
                        k += 2;
                    }
                } else {
                    let mut k = 0usize;
                    while k + 1 < n_cross {
                        let lo_x = x_cross[k];
                        let hi_x = x_cross[k + 1];
                        if hi_x >= box_x0 && lo_x <= box_x1 {
                            let c0 = first_col_ge(lo_x, gx_lo, nx, grid_step, inv_step, box_x0, box_x1);
                            let c1 = first_col_ge(hi_x, gx_lo, nx, grid_step, inv_step, box_x0, box_x1);
                            if c0 < c1 {
                                if need_t { t_vec[row_off + c0..row_off + c1].fill(true); }
                                if need_v { v_vec[row_off + c0..row_off + c1].fill(true); }
                            }
                        }
                        k += 2;
                    }
                }
            }

            // Pass 2 (per-edge thin bounding-box halo): overflow-safe f64 bounds (M5).
            if max_thr > 0.0 {
                let max_r = max_thr;
                for e in &edges {
                    if e.max_x + max_r < box_x0 || e.min_x - max_r > box_x1
                        || e.max_y + max_r < box_y0 || e.min_y - max_r > box_y1
                    {
                        continue;
                    }
                    let r_lo = clamp_f64_to_idx(((e.min_y - max_r) * inv_step).floor() - 1.0, gy_lo, ny);
                    let r_hi_excl = clamp_f64_to_idx(((e.max_y + max_r) * inv_step).ceil() + 2.0, gy_lo, ny);
                    let c_lo = clamp_f64_to_idx(((e.min_x - max_r) * inv_step).floor() - 1.0, gx_lo, nx);
                    let c_hi_excl = clamp_f64_to_idx(((e.max_x + max_r) * inv_step).ceil() + 2.0, gx_lo, nx);
                    if r_lo >= r_hi_excl || c_lo >= c_hi_excl {
                        continue;
                    }
                    for row in r_lo..r_hi_excl {
                        let py = ((gy_lo + row as i32) as f64) * grid_step;
                        if py < e.min_y - max_r || py > e.max_y + max_r {
                            continue;
                        }
                        let row_off = row * nx;
                        for col in c_lo..c_hi_excl {
                            let idx = row_off + col;
                            let want_t = need_t && !t_vec[idx];
                            let want_v = need_v && !v_vec[idx];
                            if !want_t && !want_v {
                                continue;
                            }
                            let px = ((gx_lo + col as i32) as f64) * grid_step;
                            if px < e.min_x - max_r || px > e.max_x + max_r {
                                continue;
                            }
                            let d2 = if e.len_sq < 1e-10 {
                                let rx = px - e.x1;
                                let ry = py - e.y1;
                                rx * rx + ry * ry
                            } else {
                                let t = (((px - e.x1) * e.dx + (py - e.y1) * e.dy) / e.len_sq).clamp(0.0, 1.0);
                                let rx = px - (e.x1 + t * e.dx);
                                let ry = py - (e.y1 + t * e.dy);
                                rx * rx + ry * ry
                            };
                            if want_t && d2 < t_thr_sq {
                                t_vec[idx] = true;
                            }
                            if want_v && d2 < v_thr_sq {
                                v_vec[idx] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    let t_out = if need_t {
        Some(
            numpy::ndarray::Array2::from_shape_vec((ny, nx), t_vec)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    } else {
        None
    };
    let v_out = if need_v {
        Some(
            numpy::ndarray::Array2::from_shape_vec((ny, nx), v_vec)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    } else {
        None
    };
    Ok(Some((gx_lo, gy_lo, t_out, v_out)))
}

/// Fast Rust twin of `plane_fragility.py:DynamicPlaneFragility._regen_rows`.
/// Emits `(N, 4)` int32 `[li, gx0 + i, gy0 + j, cost]` in row-major `(j, i)` order
/// for all cells where `mask[j, i] && dist[j, i] > 0`.
#[pyfunction]
#[pyo3(signature = (mask, dist, li, gx0, gy0, depth, scaled_cost, layer_scale=None))]
#[allow(clippy::too_many_arguments)]
pub fn fragility_rows_from_dist_rs<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray2<bool>,
    dist: PyReadonlyArray2<i16>,
    li: i32,
    gx0: i32,
    gy0: i32,
    depth: i32,
    scaled_cost: f64,
    layer_scale: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let mv = mask.as_array();
    let dv = dist.as_array();
    if mv.shape() != dv.shape() {
        return Err(PyValueError::new_err(
            "fragility_rows_from_dist_rs: mask and dist shapes must match",
        ));
    }
    let ny = mv.nrows();
    let nx = mv.ncols();
    if ny == 0 || nx == 0 || depth <= 0 {
        let empty = numpy::ndarray::Array2::<i32>::zeros((0, 4));
        return Ok(empty.into_pyarray(py));
    }
    let max_j_off = i32::try_from(ny - 1).map_err(|_| {
        PyValueError::new_err("fragility_rows_from_dist_rs: y extent exceeds i32 range")
    })?;
    let max_i_off = i32::try_from(nx - 1).map_err(|_| {
        PyValueError::new_err("fragility_rows_from_dist_rs: x extent exceeds i32 range")
    })?;
    if gy0.checked_add(max_j_off).is_none() || gx0.checked_add(max_i_off).is_none() {
        return Err(PyValueError::new_err(
            "fragility_rows_from_dist_rs: grid coordinate overflow",
        ));
    }
    let depth_f = depth as f64;
    #[inline]
    fn compute_cost(d: i16, depth_f: f64, scaled_cost: f64, layer_scale: Option<f64>) -> i32 {
        let frag = 1.0 - ((d as f64) - 1.0) / depth_f;
        let raw = match layer_scale {
            Some(sc) => (frag * scaled_cost) * sc,
            None => frag * scaled_cost,
        };
        (raw as i32).max(1)
    }
    let lut_len = (depth as usize).min(4096) + 1;
    let mut cost_lut = vec![0i32; lut_len];
    for d in 1..lut_len {
        cost_lut[d] = compute_cost(d as i16, depth_f, scaled_cost, layer_scale);
    }
    let mut flat: Vec<i32>;
    if let (Some(ms), Some(ds)) = (mv.as_slice(), dv.as_slice()) {
        // Two-pass exact count -> single allocation (eliminates mimalloc realloc/memcpy/munmap)
        let mut count = 0usize;
        let total = ny * nx;
        for idx in 0..total {
            if ms[idx] && ds[idx] > 0 {
                count += 1;
            }
        }
        flat = Vec::with_capacity(count * 4);
        for j in 0..ny {
            let gy = gy0 + j as i32;
            let row_off = j * nx;
            for i in 0..nx {
                let idx = row_off + i;
                if ms[idx] {
                    let d = ds[idx];
                    if d > 0 {
                        let du = d as usize;
                        let c = if du < lut_len {
                            cost_lut[du]
                        } else {
                            compute_cost(d, depth_f, scaled_cost, layer_scale)
                        };
                        flat.push(li);
                        flat.push(gx0 + i as i32);
                        flat.push(gy);
                        flat.push(c);
                    }
                }
            }
        }
    } else {
        let mut count = 0usize;
        for j in 0..ny {
            for i in 0..nx {
                if mv[[j, i]] && dv[[j, i]] > 0 {
                    count += 1;
                }
            }
        }
        flat = Vec::with_capacity(count * 4);
        for j in 0..ny {
            let gy = gy0 + j as i32;
            for i in 0..nx {
                if mv[[j, i]] {
                    let d = dv[[j, i]];
                    if d > 0 {
                        let du = d as usize;
                        let c = if du < lut_len {
                            cost_lut[du]
                        } else {
                            compute_cost(d, depth_f, scaled_cost, layer_scale)
                        };
                        flat.push(li);
                        flat.push(gx0 + i as i32);
                        flat.push(gy);
                        flat.push(c);
                    }
                }
            }
        }
    }
    let n = flat.len() / 4;
    let out = numpy::ndarray::Array2::from_shape_vec((n, 4), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

/// Merge and deduplicate a list of vertical span arrays:
/// - `ncols == 4`: `(gx, y_lo, y_hi, layer)`
/// - `ncols == 3`: `(gx, y_lo, y_hi)`
/// Overlapping or adjacent spans on the same `(gx, layer)` (or `gx`) are coalesced.
#[pyfunction]
pub fn merge_vertical_spans_rs<'py>(
    py: Python<'py>,
    arrays: Vec<PyReadonlyArray2<'py, i32>>,
    ncols: usize,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    if ncols != 3 && ncols != 4 {
        return Err(PyValueError::new_err("merge_vertical_spans_rs expects ncols 3 or 4"));
    }
    if ncols == 4 {
        let mut spans: Vec<(i32, i32, i32, i32)> = Vec::new();
        for a in &arrays {
            let v = a.as_array();
            if v.ncols() != 4 {
                return Err(PyValueError::new_err("expected shape (N, 4)"));
            }
            for r in 0..v.nrows() {
                let gx = v[(r, 0)];
                let lo = v[(r, 1)];
                let hi = v[(r, 2)];
                let li = v[(r, 3)];
                if lo <= hi {
                    spans.push((li, gx, lo, hi));
                }
            }
        }
        spans.sort_unstable();
        let mut flat: Vec<i32> = Vec::with_capacity(spans.len() * 4);
        let mut i = 0usize;
        while i < spans.len() {
            let (li, gx, lo, mut hi) = spans[i];
            i += 1;
            while i < spans.len() && spans[i].0 == li && spans[i].1 == gx {
                if spans[i].2 <= hi.saturating_add(1) {
                    if spans[i].3 > hi {
                        hi = spans[i].3;
                    }
                    i += 1;
                } else {
                    break;
                }
            }
            flat.push(gx);
            flat.push(lo);
            flat.push(hi);
            flat.push(li);
        }
        let m = flat.len() / 4;
        let arr = numpy::ndarray::Array2::from_shape_vec((m, 4), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    } else {
        let mut spans: Vec<(i32, i32, i32)> = Vec::new();
        for a in &arrays {
            let v = a.as_array();
            if v.ncols() != 3 {
                return Err(PyValueError::new_err("expected shape (N, 3)"));
            }
            for r in 0..v.nrows() {
                let gx = v[(r, 0)];
                let lo = v[(r, 1)];
                let hi = v[(r, 2)];
                if lo <= hi {
                    spans.push((gx, lo, hi));
                }
            }
        }
        spans.sort_unstable();
        let mut flat: Vec<i32> = Vec::with_capacity(spans.len() * 3);
        let mut i = 0usize;
        while i < spans.len() {
            let (gx, lo, mut hi) = spans[i];
            i += 1;
            while i < spans.len() && spans[i].0 == gx {
                if spans[i].1 <= hi.saturating_add(1) {
                    if spans[i].2 > hi {
                        hi = spans[i].2;
                    }
                    i += 1;
                } else {
                    break;
                }
            }
            flat.push(gx);
            flat.push(lo);
            flat.push(hi);
        }
        let m = flat.len() / 3;
        let arr = numpy::ndarray::Array2::from_shape_vec((m, 3), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }
}



/// Shared internal scanline + per-edge banded distance helper for closed polygons.
/// Uses exact Python `_scanline_inside_rows` (`xi = (x2-x1)*(py-y1)/dy + x1`,
/// strict `xi > px`) and exact `_banded_edge_distance_rows` (`dist_sq.sqrt() < clr`).
#[inline]
fn poly_first_col_ge(
    x: f64,
    gx_lo: i32,
    nx: usize,
    grid_step: f64,
    inv_step: f64,
    box_x0: f64,
    box_x1: f64,
) -> usize {
    if !x.is_finite() {
        return if x.is_sign_negative() { 0 } else { nx };
    }
    if x <= box_x0 {
        return 0;
    }
    if x > box_x1 {
        return nx;
    }
    let scaled = (x * inv_step).floor();
    let lo_f = gx_lo as f64;
    let hi_f = lo_f + (nx as f64);
    let mut col = if !scaled.is_finite() || scaled <= lo_f {
        0usize
    } else if scaled >= hi_f {
        nx
    } else {
        (scaled - lo_f) as usize
    };
    while col > 0 && (((gx_lo + (col - 1) as i32) as f64) * grid_step) >= x {
        col -= 1;
    }
    while col < nx && (((gx_lo + col as i32) as f64) * grid_step) < x {
        col += 1;
    }
    col
}

#[inline]
fn poly_first_col_gt(
    x: f64,
    gx_lo: i32,
    nx: usize,
    grid_step: f64,
    inv_step: f64,
    box_x0: f64,
    box_x1: f64,
) -> usize {
    let mut col = poly_first_col_ge(x, gx_lo, nx, grid_step, inv_step, box_x0, box_x1);
    while col < nx && (((gx_lo + col as i32) as f64) * grid_step) <= x {
        col += 1;
    }
    col
}

struct PolyEdge2D {
    x1: f64,
    y1: f64,
    y2: f64,
    dx: f64,
    dy: f64,
    len_sq: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

fn build_poly_edges(ring: &[(f64, f64)]) -> Vec<PolyEdge2D> {
    let n = ring.len();
    let mut edges = Vec::with_capacity(n);
    for i in 0..n {
        let (x1, y1) = ring[i];
        let (x2, y2) = ring[(i + 1) % n];
        let dx = x2 - x1;
        let dy = y2 - y1;
        edges.push(PolyEdge2D {
            x1,
            y1,
            y2,
            dx,
            dy,
            len_sq: dx * dx + dy * dy,
            min_x: x1.min(x2),
            max_x: x1.max(x2),
            min_y: y1.min(y2),
            max_y: y1.max(y2),
        });
    }
    edges
}

/// OR even-odd interior of `edges` into row-major `inside[ny * nx]` (`gx` fastest).
fn or_ring_inside_mask(
    edges: &[PolyEdge2D],
    gx_lo: i32,
    gy_lo: i32,
    nx: usize,
    ny: usize,
    grid_step: f64,
    inv_step: f64,
    inside: &mut [bool],
) {
    if nx == 0 || ny == 0 || edges.is_empty() {
        return;
    }
    let box_x0 = (gx_lo as f64) * grid_step;
    let box_x1 = ((gx_lo + (nx as i32) - 1) as f64) * grid_step;
    let box_y0 = (gy_lo as f64) * grid_step;
    let box_y1 = ((gy_lo + (ny as i32) - 1) as f64) * grid_step;
    // Only edges whose y-span can cross some py in [box_y0, box_y1] can ever
    // satisfy `(e.y1 > py) != (e.y2 > py)`.
    let active: Vec<&PolyEdge2D> = edges
        .iter()
        .filter(|e| e.dy != 0.0 && e.min_y <= box_y1 && e.max_y > box_y0)
        .collect();
    if active.is_empty() {
        return;
    }
    let mut x_cross: Vec<f64> = Vec::with_capacity(16);
    for row in 0..ny {
        let py = ((gy_lo + row as i32) as f64) * grid_step;
        x_cross.clear();
        for e in &active {
            if (e.y1 > py) != (e.y2 > py) {
                // Exact expression from _scanline_inside_rows: (x2 - x1) * (py - y1) / dy + x1
                x_cross.push(e.dx * (py - e.y1) / e.dy + e.x1);
            }
        }
        let nc = x_cross.len();
        if nc == 0 {
            continue;
        }
        x_cross.sort_unstable_by(|a, b| a.total_cmp(b));
        let row_off = row * nx;
        // A point px is inside iff count of x_cross strictly > px is ODD.
        // With sorted crossings c[0] <= c[1] <= ... <= c[nc-1]:
        // - If nc is odd: px < c[0] has nc (odd) crossings > px -> inside [0 .. first_col_ge(c[0]))
        // - For pairs (c[k], c[k+1]) where (nc - 1 - k) is odd: c[k] <= px < c[k+1] -> inside!
        let mut idx = 0usize;
        if (nc & 1) == 1 {
            let c_end = poly_first_col_ge(x_cross[0], gx_lo, nx, grid_step, inv_step, box_x0, box_x1);
            if c_end > 0 {
                inside[row_off..row_off + c_end].fill(true);
            }
            idx = 1;
        }
        while idx + 1 < nc {
            let c_lo = poly_first_col_ge(x_cross[idx], gx_lo, nx, grid_step, inv_step, box_x0, box_x1);
            let c_hi = poly_first_col_ge(x_cross[idx + 1], gx_lo, nx, grid_step, inv_step, box_x0, box_x1);
            if c_lo < c_hi {
                inside[row_off + c_lo..row_off + c_hi].fill(true);
            }
            idx += 2;
        }
    }
}

/// Stamp `mask[idx] = true` for every cell within strict `dist < thr` of any edge
/// in `edges` (matching `_banded_edge_distance_rows` + `dist < clr`).
/// When `only_where_false` is true, skips cells where `mask[idx]` is already true.
#[allow(clippy::too_many_arguments)]
fn stamp_edges_band_mask(
    edges: &[PolyEdge2D],
    gx_lo: i32,
    gy_lo: i32,
    nx: usize,
    ny: usize,
    grid_step: f64,
    inv_step: f64,
    thr: f64,
    mask: &mut [bool],
) {
    if nx == 0 || ny == 0 || edges.is_empty() || !(thr > 0.0) {
        return;
    }
    let box_x0 = (gx_lo as f64) * grid_step;
    let box_x1 = ((gx_lo + (nx as i32) - 1) as f64) * grid_step;
    let box_y0 = (gy_lo as f64) * grid_step;
    let box_y1 = ((gy_lo + (ny as i32) - 1) as f64) * grid_step;
    // Slight pad on bbox query matches _banded_edge_distance_rows(threshold=clr+step)
    let pad = thr + grid_step;
    for e in edges {
        let r0 = poly_first_col_ge(e.min_y - pad, gy_lo, ny, grid_step, inv_step, box_y0, box_y1);
        let r1 = poly_first_col_gt(e.max_y + pad, gy_lo, ny, grid_step, inv_step, box_y0, box_y1);
        if r0 >= r1 {
            continue;
        }
        let c0 = poly_first_col_ge(e.min_x - pad, gx_lo, nx, grid_step, inv_step, box_x0, box_x1);
        let c1 = poly_first_col_gt(e.max_x + pad, gx_lo, nx, grid_step, inv_step, box_x0, box_x1);
        if c0 >= c1 {
            continue;
        }
        let short_seg = e.len_sq < 1e-10;
        for row in r0..r1 {
            let py = ((gy_lo + row as i32) as f64) * grid_step;
            let row_off = row * nx;
            if short_seg {
                let ry = py - e.y1;
                if ry.abs() >= thr {
                    continue;
                }
                let ry2 = ry * ry;
                for col in c0..c1 {
                    let idx = row_off + col;
                    if mask[idx] {
                        continue;
                    }
                    let px = ((gx_lo + col as i32) as f64) * grid_step;
                    let rx = px - e.x1;
                    let d2 = rx * rx + ry2;
                    if d2.sqrt() < thr {
                        mask[idx] = true;
                    }
                }
            } else {
                let py_m_y1 = py - e.y1;
                let py_dy = py_m_y1 * e.dy;
                for col in c0..c1 {
                    let idx = row_off + col;
                    if mask[idx] {
                        continue;
                    }
                    let px = ((gx_lo + col as i32) as f64) * grid_step;
                    // Exact expression from _banded_edge_distance_rows: divide by len_sq
                    let t = (((px - e.x1) * e.dx + py_dy) / e.len_sq).clamp(0.0, 1.0);
                    let cx = e.x1 + t * e.dx;
                    let cy = e.y1 + t * e.dy;
                    let rx = px - cx;
                    let ry = py - cy;
                    let d2 = rx * rx + ry * ry;
                    if d2.sqrt() < thr {
                        mask[idx] = true;
                    }
                }
            }
        }
    }
}

/// Bit-exact Rust kernel for `plane_obstacle_builder._rasterize_cutout_cached` (#24).
/// Returns `(K, 2) int32` array of `[gx, gy]` cells blocked by a cutout or milled
/// inner contour (`band_only=True`), or `None` when degenerate/clipped away.
#[pyfunction]
#[pyo3(signature = (poly, grid_step, clearance, tie_eps, band_only=false, clip=None))]
pub fn rasterize_cutout_cells_rs<'py>(
    py: Python<'py>,
    poly: Vec<(f64, f64)>,
    grid_step: f64,
    clearance: f64,
    tie_eps: f64,
    band_only: bool,
    clip: Option<(f64, f64, f64, f64)>,
) -> PyResult<Option<Bound<'py, PyArray2<i32>>>> {
    if poly.len() < 3 {
        return Ok(None);
    }
    if !(grid_step.is_finite() && grid_step > 0.0 && clearance.is_finite() && tie_eps.is_finite()) {
        return Err(PyValueError::new_err(
            "rasterize_cutout_cells_rs: non-finite scalar parameter",
        ));
    }
    let inv_step = 1.0 / grid_step;
    if !inv_step.is_finite() {
        return Err(PyValueError::new_err("rasterize_cutout_cells_rs: inv_step overflow"));
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in &poly {
        if !(x.is_finite() && y.is_finite()) {
            return Err(PyValueError::new_err(
                "rasterize_cutout_cells_rs: non-finite polygon vertex",
            ));
        }
        if x < min_x { min_x = x; }
        if x > max_x { max_x = x; }
        if y < min_y { min_y = y; }
        if y > max_y { max_y = y; }
    }
    // Match `_rasterize_polygon_box(cutout, coord, clearance, clip_bounds)` margin = clearance
    let mut cmin_x = min_x - clearance;
    let mut cmax_x = max_x + clearance;
    let mut cmin_y = min_y - clearance;
    let mut cmax_y = max_y + clearance;
    if let Some((cx0, cy0, cx1, cy1)) = clip {
        if !(cx0.is_finite() && cy0.is_finite() && cx1.is_finite() && cy1.is_finite()) {
            return Err(PyValueError::new_err("rasterize_cutout_cells_rs: non-finite clip"));
        }
        if cx0 > cmin_x { cmin_x = cx0; }
        if cy0 > cmin_y { cmin_y = cy0; }
        if cx1 < cmax_x { cmax_x = cx1; }
        if cy1 < cmax_y { cmax_y = cy1; }
        if cmin_x > cmax_x || cmin_y > cmax_y {
            return Ok(None);
        }
    }
    let gx_lo_f = (cmin_x * inv_step).round_ties_even();
    let gx_hi_f = (cmax_x * inv_step).round_ties_even();
    let gy_lo_f = (cmin_y * inv_step).round_ties_even();
    let gy_hi_f = (cmax_y * inv_step).round_ties_even();
    if !(gx_lo_f.is_finite() && gx_hi_f.is_finite() && gy_lo_f.is_finite() && gy_hi_f.is_finite())
        || gx_lo_f < (i32::MIN / 2) as f64 || gx_hi_f > (i32::MAX / 2) as f64
        || gy_lo_f < (i32::MIN / 2) as f64 || gy_hi_f > (i32::MAX / 2) as f64
    {
        return Err(PyValueError::new_err("rasterize_cutout_cells_rs: grid coord overflow"));
    }
    let gx_lo = gx_lo_f as i32;
    let gx_hi = gx_hi_f as i32;
    let gy_lo = gy_lo_f as i32;
    let gy_hi = gy_hi_f as i32;
    if gx_hi < gx_lo || gy_hi < gy_lo {
        return Ok(None);
    }
    let nx = (gx_hi as i64 - gx_lo as i64 + 1) as usize;
    let ny = (gy_hi as i64 - gy_lo as i64 + 1) as usize;
    let total = nx
        .checked_mul(ny)
        .ok_or_else(|| PyValueError::new_err("rasterize_cutout_cells_rs: cell count overflow"))?;
    if total > 100_000_000 {
        return Err(pyo3::exceptions::PyMemoryError::new_err(
            "rasterize_cutout_cells_rs: cell count exceeds limit",
        ));
    }

    let edges = build_poly_edges(&poly);
    let mut mask = vec![false; total];
    if !band_only {
        or_ring_inside_mask(&edges, gx_lo, gy_lo, nx, ny, grid_step, inv_step, &mut mask);
    }
    let thr = clearance - tie_eps;
    if thr > 0.0 {
        stamp_edges_band_mask(&edges, gx_lo, gy_lo, nx, ny, grid_step, inv_step, thr, &mut mask);
    }

    let count = mask.iter().filter(|&&b| b).count();
    let mut flat = Vec::with_capacity(count * 2);
    for row in 0..ny {
        let gy = gy_lo + row as i32;
        let row_sl = &mask[row * nx..(row + 1) * nx];
        for (col, &b) in row_sl.iter().enumerate() {
            if b {
                flat.push(gx_lo + col as i32);
                flat.push(gy);
            }
        }
    }
    let arr = numpy::ndarray::Array2::from_shape_vec((count, 2), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(Some(arr.into_pyarray(py)))
}

#[allow(clippy::too_many_arguments)]
fn compute_board_edge_mask_core(
    rings: &[Vec<(f64, f64)>],
    gmin_x: i32,
    gmin_y: i32,
    gmax_x: i32,
    gmax_y: i32,
    grid_margin: i32,
    grid_step: f64,
    edge_clearance: f64,
    tie_eps: f64,
) -> Result<(i32, i32, usize, usize, Vec<bool>), &'static str> {
    if !(grid_step.is_finite() && grid_step > 0.0 && edge_clearance.is_finite() && tie_eps.is_finite()) {
        return Err("board_edge_cell_mask_rs: non-finite scalar parameter");
    }
    if grid_margin < 0 {
        return Err("board_edge_cell_mask_rs: negative grid_margin");
    }
    let inv_step = 1.0 / grid_step;
    if !inv_step.is_finite() {
        return Err("board_edge_cell_mask_rs: inv_step overflow");
    }
    let gx_lo = gmin_x.checked_sub(grid_margin).ok_or("board_edge_cell_mask_rs: gx_lo overflow")?;
    let gx_hi = gmax_x.checked_add(grid_margin).ok_or("board_edge_cell_mask_rs: gx_hi overflow")?;
    let gy_lo = gmin_y.checked_sub(grid_margin).ok_or("board_edge_cell_mask_rs: gy_lo overflow")?;
    let gy_hi = gmax_y.checked_add(grid_margin).ok_or("board_edge_cell_mask_rs: gy_hi overflow")?;
    if gx_hi < gx_lo || gy_hi < gy_lo {
        return Ok((gx_lo, gy_lo, 0, 0, Vec::new()));
    }
    let nx = (gx_hi as i64 - gx_lo as i64 + 1) as usize;
    let ny = (gy_hi as i64 - gy_lo as i64 + 1) as usize;
    let total = nx.checked_mul(ny).ok_or("board_edge_cell_mask_rs: cell count overflow")?;
    if total > 100_000_000 {
        return Err("MEMORY_LIMIT: board_edge_cell_mask_rs: cell count exceeds limit");
    }

    let mut all_edges: Vec<PolyEdge2D> = Vec::new();
    let mut inside = vec![false; total];
    for ring in rings {
        if ring.len() < 3 {
            continue;
        }
        for &(x, y) in ring {
            if !(x.is_finite() && y.is_finite()) {
                return Err("board_edge_cell_mask_rs: non-finite outline vertex");
            }
        }
        let edges = build_poly_edges(ring);
        or_ring_inside_mask(&edges, gx_lo, gy_lo, nx, ny, grid_step, inv_step, &mut inside);
        all_edges.extend(edges);
    }

    // Invert in-place: outside any ring -> blocked (true); inside -> initially false,
    // then inside cells within edge_clearance - tie_eps of any edge become blocked (true).
    for b in &mut inside {
        *b = !*b;
    }
    let mut mask = inside;
    let thr = edge_clearance - tie_eps;
    if thr > 0.0 && !all_edges.is_empty() {
        stamp_edges_band_mask(&all_edges, gx_lo, gy_lo, nx, ny, grid_step, inv_step, thr, &mut mask);
    }
    Ok((gx_lo, gy_lo, nx, ny, mask))
}

/// Bit-exact Rust twin of `plane_obstacle_builder._board_edge_cell_mask` (#24).
/// Returns a flat 1D bool array in `(ny, nx)` row-major order (`gx` fastest).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn board_edge_cell_mask_rs<'py>(
    py: Python<'py>,
    rings: Vec<Vec<(f64, f64)>>,
    gmin_x: i32,
    gmin_y: i32,
    gmax_x: i32,
    gmax_y: i32,
    grid_margin: i32,
    grid_step: f64,
    edge_clearance: f64,
    tie_eps: f64,
) -> PyResult<Bound<'py, numpy::PyArray1<bool>>> {
    let (_gx_lo, _gy_lo, _nx, _ny, mask) = compute_board_edge_mask_core(
        &rings, gmin_x, gmin_y, gmax_x, gmax_y, grid_margin, grid_step, edge_clearance, tie_eps,
    )
    .map_err(|msg| {
        if msg.starts_with("MEMORY_LIMIT:") {
            pyo3::exceptions::PyMemoryError::new_err(msg)
        } else {
            PyValueError::new_err(msg)
        }
    })?;
    Ok(numpy::PyArray1::from_vec(py, mask))
}

/// Bit-exact Rust helper returning `(K, 2) int32` blocked `[gx, gy]` cells for a
/// polygon board outline (eliminates 96 MB meshgrid allocation in `_add_board_edge_via_obstacles`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn board_edge_blocked_cells_rs<'py>(
    py: Python<'py>,
    rings: Vec<Vec<(f64, f64)>>,
    gmin_x: i32,
    gmin_y: i32,
    gmax_x: i32,
    gmax_y: i32,
    grid_margin: i32,
    grid_step: f64,
    edge_clearance: f64,
    tie_eps: f64,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let (gx_lo, gy_lo, nx, ny, mask) = compute_board_edge_mask_core(
        &rings, gmin_x, gmin_y, gmax_x, gmax_y, grid_margin, grid_step, edge_clearance, tie_eps,
    )
    .map_err(|msg| {
        if msg.starts_with("MEMORY_LIMIT:") {
            pyo3::exceptions::PyMemoryError::new_err(msg)
        } else {
            PyValueError::new_err(msg)
        }
    })?;
    let count = mask.iter().filter(|&&b| b).count();
    let mut flat = Vec::with_capacity(count * 2);
    for row in 0..ny {
        let gy = gy_lo + row as i32;
        let row_sl = &mask[row * nx..(row + 1) * nx];
        for (col, &b) in row_sl.iter().enumerate() {
            if b {
                flat.push(gx_lo + col as i32);
                flat.push(gy);
            }
        }
    }
    let arr = numpy::ndarray::Array2::from_shape_vec((count, 2), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Wave 42A: Compute vertical spans `(gx, y_lo, y_hi)` for a polygon board-edge
/// obstacle box with optional local-window fence bits (`fence_mask`: bit0=left,
/// bit1=min_y, bit2=right, bit3=max_y). Includes an O(1) interior/exterior fast
/// path when no ring edge's clearance-expanded bbox intersects the window box.
#[allow(clippy::too_many_arguments)]
fn compute_board_edge_spans_core(
    rings: &[Vec<(f64, f64)>],
    gmin_x: i32,
    gmin_y: i32,
    gmax_x: i32,
    gmax_y: i32,
    grid_margin: i32,
    grid_step: f64,
    edge_clearance: f64,
    tie_eps: f64,
    fence_expand: i32,
    fence_mask: u8,
) -> Result<Vec<(i32, i32, i32)>, &'static str> {
    if !(grid_step.is_finite() && grid_step > 0.0 && edge_clearance.is_finite() && tie_eps.is_finite()) {
        return Err("board_edge_cell_mask_rs: non-finite scalar parameter");
    }
    if grid_margin < 0 {
        return Err("board_edge_cell_mask_rs: negative grid_margin");
    }
    let inv_step = 1.0 / grid_step;
    if !inv_step.is_finite() {
        return Err("board_edge_cell_mask_rs: inv_step overflow");
    }
    let gx_lo = gmin_x.checked_sub(grid_margin).ok_or("board_edge_cell_mask_rs: gx_lo overflow")?;
    let gx_hi = gmax_x.checked_add(grid_margin).ok_or("board_edge_cell_mask_rs: gx_hi overflow")?;
    let gy_lo = gmin_y.checked_sub(grid_margin).ok_or("board_edge_cell_mask_rs: gy_lo overflow")?;
    let gy_hi = gmax_y.checked_add(grid_margin).ok_or("board_edge_cell_mask_rs: gy_hi overflow")?;
    if gx_hi < gx_lo || gy_hi < gy_lo {
        return Ok(Vec::new());
    }
    let nx = (gx_hi as i64 - gx_lo as i64 + 1) as usize;
    let ny = (gy_hi as i64 - gy_lo as i64 + 1) as usize;
    let total = nx.checked_mul(ny).ok_or("board_edge_cell_mask_rs: cell count overflow")?;
    if total > 100_000_000 {
        return Err("MEMORY_LIMIT: board_edge_cell_mask_rs: cell count exceeds limit");
    }

    // Validate all vertices and check whether ANY ring edge's clearance-expanded
    // bbox intersects the window's coordinate box.
    let box_x0 = (gx_lo as f64) * grid_step;
    let box_x1 = (gx_hi as f64) * grid_step;
    let box_y0 = (gy_lo as f64) * grid_step;
    let box_y1 = (gy_hi as f64) * grid_step;
    let thr = edge_clearance - tie_eps;
    let coord_scale = box_x0.abs().max(box_x1.abs()).max(box_y0.abs()).max(box_y1.abs()).max(1.0);
    let thr_pad = thr.max(0.0) + 1e-6 * coord_scale;

    let mut any_edge_near = coord_scale > 1e7;
    let mut ring_edges_list: Vec<Vec<PolyEdge2D>> = Vec::with_capacity(rings.len());
    for ring in rings {
        if ring.len() < 3 {
            continue;
        }
        for &(x, y) in ring {
            if !(x.is_finite() && y.is_finite()) {
                return Err("board_edge_cell_mask_rs: non-finite outline vertex");
            }
            if x.abs() > 1e7 || y.abs() > 1e7 {
                any_edge_near = true;
            }
        }
        let edges = build_poly_edges(ring);
        if !any_edge_near {
            for e in &edges {
                if e.max_x + thr_pad >= box_x0
                    && e.min_x - thr_pad <= box_x1
                    && e.max_y + thr_pad >= box_y0
                    && e.min_y - thr_pad <= box_y1
                {
                    any_edge_near = true;
                    break;
                }
            }
        }
        ring_edges_list.push(edges);
    }

    let fm = fence_mask & 0x0F;
    if !any_edge_near {
        // Every cell in the window has identical inside/outside parity and is
        // strictly beyond `thr` from every ring edge. Evaluate exact ray-cast
        // parity at (box_x0, box_y0) once.
        let mut inside_any = false;
        for edges in &ring_edges_list {
            let mut crossings = 0usize;
            for e in edges {
                if e.dy != 0.0 && ((e.y1 > box_y0) != (e.y2 > box_y0)) {
                    let xi = e.dx * (box_y0 - e.y1) / e.dy + e.x1;
                    if xi > box_x0 {
                        crossings += 1;
                    }
                }
            }
            if (crossings & 1) == 1 {
                inside_any = true;
                break;
            }
        }
        if !inside_any {
            // Whole window outside polygon -> every column [gy_lo..=gy_hi] blocked.
            let mut spans = Vec::with_capacity(nx);
            for gx in gx_lo..=gx_hi {
                spans.push((gx, gy_lo, gy_hi));
            }
            return Ok(spans);
        }
        if fm == 0 {
            // Whole window strictly inside polygon and no parent fence -> zero cells blocked!
            return Ok(Vec::new());
        }
        // Whole window strictly inside polygon: emit ONLY the active parent fence strips.
        let fe = fence_expand as i64;
        let x_left_hi = if (fm & 1) != 0 {
            ((gmin_x as i64) + fe - 1).min(gx_hi as i64)
        } else {
            (gx_lo as i64) - 1
        };
        let x_right_lo = if (fm & 4) != 0 {
            ((gmax_x as i64) - fe + 1).max(gx_lo as i64)
        } else {
            (gx_hi as i64) + 1
        };
        let y_min_hi = if (fm & 2) != 0 {
            ((gmin_y as i64) + fe - 1).min(gy_hi as i64)
        } else {
            (gy_lo as i64) - 1
        };
        let y_max_lo = if (fm & 8) != 0 {
            ((gmax_y as i64) - fe + 1).max(gy_lo as i64)
        } else {
            (gy_hi as i64) + 1
        };
        let full_y = y_min_hi >= y_max_lo - 1;
        let mut spans = Vec::with_capacity(nx);
        for gx_i64 in (gx_lo as i64)..=(gx_hi as i64) {
            let gx = gx_i64 as i32;
            if gx_i64 <= x_left_hi || gx_i64 >= x_right_lo || full_y {
                spans.push((gx, gy_lo, gy_hi));
            } else {
                if y_min_hi >= (gy_lo as i64) {
                    spans.push((gx, gy_lo, y_min_hi as i32));
                }
                if y_max_lo <= (gy_hi as i64) {
                    spans.push((gx, y_max_lo as i32, gy_hi));
                }
            }
        }
        return Ok(spans);
    }

    // General path: outline edges cross or graze the window.
    let mut all_edges: Vec<PolyEdge2D> = Vec::new();
    let mut inside = vec![false; total];
    for edges in ring_edges_list {
        or_ring_inside_mask(&edges, gx_lo, gy_lo, nx, ny, grid_step, inv_step, &mut inside);
        all_edges.extend(edges);
    }
    for b in &mut inside {
        *b = !*b;
    }
    let mut mask = inside;
    if thr > 0.0 && !all_edges.is_empty() {
        stamp_edges_band_mask(&all_edges, gx_lo, gy_lo, nx, ny, grid_step, inv_step, thr, &mut mask);
    }
    if fm != 0 {
        let fe = fence_expand as i64;
        let x_left_hi = if (fm & 1) != 0 { ((gmin_x as i64) + fe - 1).min(gx_hi as i64) } else { (gx_lo as i64) - 1 };
        let x_right_lo = if (fm & 4) != 0 { ((gmax_x as i64) - fe + 1).max(gx_lo as i64) } else { (gx_hi as i64) + 1 };
        let y_min_hi = if (fm & 2) != 0 { ((gmin_y as i64) + fe - 1).min(gy_hi as i64) } else { (gy_lo as i64) - 1 };
        let y_max_lo = if (fm & 8) != 0 { ((gmax_y as i64) - fe + 1).max(gy_lo as i64) } else { (gy_hi as i64) + 1 };
        let c_left_end = if x_left_hi >= (gx_lo as i64) { ((x_left_hi - gx_lo as i64 + 1) as usize).min(nx) } else { 0 };
        let c_right_start = if x_right_lo <= (gx_hi as i64) { ((x_right_lo - gx_lo as i64) as usize).min(nx) } else { nx };
        for row in 0..ny {
            let gy_i64 = (gy_lo as i64) + (row as i64);
            let row_sl = &mut mask[row * nx..(row + 1) * nx];
            if gy_i64 <= y_min_hi || gy_i64 >= y_max_lo {
                row_sl.fill(true);
            } else {
                if c_left_end > 0 {
                    row_sl[..c_left_end].fill(true);
                }
                if c_right_start < nx {
                    row_sl[c_right_start..].fill(true);
                }
            }
        }
    }

    // Extract contiguous vertical spans `(gx, y_lo, y_hi)` in cache-friendly 64-col strips.
    // Use row-index sentinel `usize::MAX` so `gy_lo == i32::MIN` is handled exactly (F5).
    let mut spans: Vec<(i32, i32, i32)> = Vec::with_capacity(nx * 2);
    let mut run_start = [usize::MAX; 64];
    let mut col0 = 0usize;
    while col0 < nx {
        let strip_w = (nx - col0).min(64);
        run_start[..strip_w].fill(usize::MAX);
        for row in 0..ny {
            let base = row * nx + col0;
            for k in 0..strip_w {
                let b = mask[base + k];
                let rs = run_start[k];
                if b {
                    if rs == usize::MAX {
                        run_start[k] = row;
                    }
                } else if rs != usize::MAX {
                    let y_lo = (gy_lo as i64 + rs as i64) as i32;
                    let y_hi = (gy_lo as i64 + (row - 1) as i64) as i32;
                    spans.push(((gx_lo as i64 + (col0 + k) as i64) as i32, y_lo, y_hi));
                    run_start[k] = usize::MAX;
                }
            }
        }
        for k in 0..strip_w {
            let rs = run_start[k];
            if rs != usize::MAX {
                let y_lo = (gy_lo as i64 + rs as i64) as i32;
                spans.push(((gx_lo as i64 + (col0 + k) as i64) as i32, y_lo, gy_hi));
            }
        }
        col0 += strip_w;
    }
    Ok(spans)
}

/// Wave 42A: Bit-exact Rust helper returning `(S, 3) int32` vertical spans `[gx, y_lo, y_hi]`
/// for caching full-board polygon outlines (compact spans instead of `(K, 2)` pairs).
#[pyfunction]
#[pyo3(signature = (rings, gmin_x, gmin_y, gmax_x, gmax_y, grid_margin, grid_step, edge_clearance, tie_eps, fence_expand=0, fence_mask=0))]
#[allow(clippy::too_many_arguments)]
pub fn board_edge_blocked_spans_rs<'py>(
    py: Python<'py>,
    rings: Vec<Vec<(f64, f64)>>,
    gmin_x: i32,
    gmin_y: i32,
    gmax_x: i32,
    gmax_y: i32,
    grid_margin: i32,
    grid_step: f64,
    edge_clearance: f64,
    tie_eps: f64,
    fence_expand: i32,
    fence_mask: u8,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let spans = compute_board_edge_spans_core(
        &rings,
        gmin_x,
        gmin_y,
        gmax_x,
        gmax_y,
        grid_margin,
        grid_step,
        edge_clearance,
        tie_eps,
        fence_expand,
        fence_mask,
    )
    .map_err(|msg| {
        if msg.starts_with("MEMORY_LIMIT:") {
            pyo3::exceptions::PyMemoryError::new_err(msg)
        } else {
            PyValueError::new_err(msg)
        }
    })?;
    let m = spans.len();
    let mut flat = Vec::with_capacity(m * 3);
    for (gx, lo, hi) in spans {
        flat.push(gx);
        flat.push(lo);
        flat.push(hi);
    }
    let arr = numpy::ndarray::Array2::from_shape_vec((m, 3), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}


// ============================================================================
// Wave 60: Rust CopperDiffTracker & lossless edge_pads_sig_rs
// ============================================================================

#[derive(Clone, PartialEq)]
struct SegSnap {
    net_id: i64,
    start_x: f64,
    start_y: f64,
    end_x: f64,
    end_y: f64,
    width: f64,
    layer: String,
    graphic: bool,
    owner_ref: String,
    graphic_ring: Option<Vec<(f64, f64)>>,
    graphic_circle: Option<(f64, f64, f64)>,
}

#[derive(Clone, PartialEq)]
struct ViaSnap {
    net_id: i64,
    x: f64,
    y: f64,
    size: f64,
    drill: f64,
    layers: Option<Vec<String>>,
    via_type: String,
}

#[inline]
unsafe fn w60_getattr_req<'py>(
    py: Python<'py>,
    obj: *mut pyo3::ffi::PyObject,
    name: *mut pyo3::ffi::PyObject,
) -> PyResult<Bound<'py, pyo3::types::PyAny>> {
    let raw = pyo3::ffi::PyObject_GetAttr(obj, name);
    if raw.is_null() {
        return Err(PyErr::fetch(py));
    }
    Ok(Bound::from_owned_ptr(py, raw))
}

#[inline]
unsafe fn w60_getattr_opt<'py>(
    py: Python<'py>,
    obj: *mut pyo3::ffi::PyObject,
    name: *mut pyo3::ffi::PyObject,
) -> PyResult<Option<Bound<'py, pyo3::types::PyAny>>> {
    let raw = pyo3::ffi::PyObject_GetAttr(obj, name);
    if raw.is_null() {
        if pyo3::ffi::PyErr_ExceptionMatches(pyo3::ffi::PyExc_AttributeError) != 0 {
            pyo3::ffi::PyErr_Clear();
            return Ok(None);
        }
        return Err(PyErr::fetch(py));
    }
    Ok(Some(Bound::from_owned_ptr(py, raw)))
}

#[inline]
unsafe fn w60_extract_i64_exact(obj: &Bound<'_, pyo3::types::PyAny>) -> Option<i64> {
    let ptr = obj.as_ptr();
    if pyo3::ffi::PyLong_CheckExact(ptr) == 0 {
        return None;
    }
    let mut overflow: std::os::raw::c_int = 0;
    let v = pyo3::ffi::PyLong_AsLongLongAndOverflow(ptr, &mut overflow);
    if overflow != 0 || (v == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
        if !pyo3::ffi::PyErr_Occurred().is_null() {
            pyo3::ffi::PyErr_Clear();
        }
        return None;
    }
    Some(v as i64)
}

/// Exact float extraction: accepts exact PyFloat, or exact PyLong within the
/// lossless IEEE-754 double integer range [-2^53, 2^53] (Codex L4).
#[inline]
unsafe fn w60_extract_f64_exact(obj: &Bound<'_, pyo3::types::PyAny>) -> Option<f64> {
    let ptr = obj.as_ptr();
    if pyo3::ffi::PyFloat_CheckExact(ptr) != 0 {
        return Some(pyo3::ffi::PyFloat_AsDouble(ptr));
    }
    if pyo3::ffi::PyLong_CheckExact(ptr) != 0 {
        let mut overflow: std::os::raw::c_int = 0;
        let v = pyo3::ffi::PyLong_AsLongLongAndOverflow(ptr, &mut overflow);
        if overflow != 0 || (v == -1 && !pyo3::ffi::PyErr_Occurred().is_null()) {
            if !pyo3::ffi::PyErr_Occurred().is_null() {
                pyo3::ffi::PyErr_Clear();
            }
            return None;
        }
        const MAX_EXACT_INT: i64 = 1i64 << 53;
        if !(-MAX_EXACT_INT..=MAX_EXACT_INT).contains(&v) {
            return None;
        }
        return Some(v as f64);
    }
    None
}

#[inline]
unsafe fn w60_extract_str_cached(
    obj: &Bound<'_, pyo3::types::PyAny>,
    cache: &mut Vec<(crate::OwnedPyRef, String)>,
) -> PyResult<Option<String>> {
    let ptr = obj.as_ptr();
    if pyo3::ffi::PyUnicode_CheckExact(ptr) == 0 {
        return Ok(None);
    }
    for (k, v) in cache.iter() {
        if k.as_ptr() == ptr {
            return Ok(Some(v.clone()));
        }
    }
    let s = obj.extract::<String>()?;
    if cache.len() < 32 {
        pyo3::ffi::Py_INCREF(ptr);
        cache.push((crate::OwnedPyRef(ptr), s.clone()));
    }
    Ok(Some(s))
}

/// Snapshot an exact PyList into owned Py<PyAny> references in a single
/// callback-free C loop (Codex H1: zero borrowed pointers across callbacks).
#[inline]
unsafe fn w60_snapshot_list(py: Python<'_>, obj: &Bound<'_, pyo3::types::PyAny>) -> Option<Vec<Py<PyAny>>> {
    let ptr = obj.as_ptr();
    if pyo3::ffi::PyList_CheckExact(ptr) == 0 {
        return None;
    }
    let n = pyo3::ffi::PyList_Size(ptr);
    if n < 0 {
        pyo3::ffi::PyErr_Clear();
        return None;
    }
    let n = n as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let item = pyo3::ffi::PyList_GetItem(ptr, i as isize);
        if item.is_null() {
            pyo3::ffi::PyErr_Clear();
            return None;
        }
        pyo3::ffi::Py_INCREF(item);
        out.push(Py::from_owned_ptr(py, item));
    }
    Some(out)
}

/// Snapshot an exact PyList or PyTuple into owned Py<PyAny> references.
#[inline]
unsafe fn w60_snapshot_seq(py: Python<'_>, obj: &Bound<'_, pyo3::types::PyAny>) -> Option<Vec<Py<PyAny>>> {
    let ptr = obj.as_ptr();
    if pyo3::ffi::PyList_CheckExact(ptr) != 0 {
        let n = pyo3::ffi::PyList_Size(ptr);
        if n < 0 {
            pyo3::ffi::PyErr_Clear();
            return None;
        }
        let n = n as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let item = pyo3::ffi::PyList_GetItem(ptr, i as isize);
            if item.is_null() {
                pyo3::ffi::PyErr_Clear();
                return None;
            }
            pyo3::ffi::Py_INCREF(item);
            out.push(Py::from_owned_ptr(py, item));
        }
        return Some(out);
    }
    if pyo3::ffi::PyTuple_CheckExact(ptr) != 0 {
        let n = pyo3::ffi::PyTuple_Size(ptr);
        if n < 0 {
            pyo3::ffi::PyErr_Clear();
            return None;
        }
        let n = n as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let item = pyo3::ffi::PyTuple_GetItem(ptr, i as isize);
            if item.is_null() {
                pyo3::ffi::PyErr_Clear();
                return None;
            }
            pyo3::ffi::Py_INCREF(item);
            out.push(Py::from_owned_ptr(py, item));
        }
        return Some(out);
    }
    None
}

/// Extract exact graphic_ring (sequence of (x, y) pairs) or None if absent/empty.
/// Returns Ok(None) on unsupported/non-exact structure so caller falls back safely.
unsafe fn w60_extract_ring(
    py: Python<'_>,
    val: Option<Bound<'_, pyo3::types::PyAny>>,
) -> PyResult<Option<Option<Vec<(f64, f64)>>>> {
    let Some(v) = val else {
        return Ok(Some(None));
    };
    if v.is_none() {
        return Ok(Some(None));
    }
    let Some(items) = w60_snapshot_seq(py, &v) else {
        return Ok(None);
    };
    if items.is_empty() {
        return Ok(Some(None));
    }
    let mut pts = Vec::with_capacity(items.len());
    for pt in items {
        let Some(coords) = w60_snapshot_seq(py, pt.bind(py)) else {
            return Ok(None);
        };
        if coords.len() != 2 {
            return Ok(None);
        }
        let Some(x) = w60_extract_f64_exact(coords[0].bind(py)) else {
            return Ok(None);
        };
        let Some(y) = w60_extract_f64_exact(coords[1].bind(py)) else {
            return Ok(None);
        };
        pts.push((x, y));
    }
    Ok(Some(Some(pts)))
}

/// Extract exact graphic_circle (cx, cy, r) or None if absent/None.
unsafe fn w60_extract_circle(
    py: Python<'_>,
    val: Option<Bound<'_, pyo3::types::PyAny>>,
) -> PyResult<Option<Option<(f64, f64, f64)>>> {
    let Some(v) = val else {
        return Ok(Some(None));
    };
    if v.is_none() {
        return Ok(Some(None));
    }
    let Some(coords) = w60_snapshot_seq(py, &v) else {
        return Ok(None);
    };
    if coords.len() != 3 {
        return Ok(None);
    }
    let Some(cx) = w60_extract_f64_exact(coords[0].bind(py)) else {
        return Ok(None);
    };
    let Some(cy) = w60_extract_f64_exact(coords[1].bind(py)) else {
        return Ok(None);
    };
    let Some(r) = w60_extract_f64_exact(coords[2].bind(py)) else {
        return Ok(None);
    };
    Ok(Some(Some((cx, cy, r))))
}

struct SegInterns {
    nid: *mut pyo3::ffi::PyObject,
    sx: *mut pyo3::ffi::PyObject,
    sy: *mut pyo3::ffi::PyObject,
    ex: *mut pyo3::ffi::PyObject,
    ey: *mut pyo3::ffi::PyObject,
    w: *mut pyo3::ffi::PyObject,
    l: *mut pyo3::ffi::PyObject,
    g: *mut pyo3::ffi::PyObject,
    or: *mut pyo3::ffi::PyObject,
    gr: *mut pyo3::ffi::PyObject,
    gc: *mut pyo3::ffi::PyObject,
}

impl SegInterns {
    fn new(py: Python<'_>) -> Self {
        Self {
            nid: pyo3::intern!(py, "net_id").as_ptr(),
            sx: pyo3::intern!(py, "start_x").as_ptr(),
            sy: pyo3::intern!(py, "start_y").as_ptr(),
            ex: pyo3::intern!(py, "end_x").as_ptr(),
            ey: pyo3::intern!(py, "end_y").as_ptr(),
            w: pyo3::intern!(py, "width").as_ptr(),
            l: pyo3::intern!(py, "layer").as_ptr(),
            g: pyo3::intern!(py, "graphic").as_ptr(),
            or: pyo3::intern!(py, "owner_ref").as_ptr(),
            gr: pyo3::intern!(py, "graphic_ring").as_ptr(),
            gc: pyo3::intern!(py, "graphic_circle").as_ptr(),
        }
    }
}

struct ViaInterns {
    nid: *mut pyo3::ffi::PyObject,
    x: *mut pyo3::ffi::PyObject,
    y: *mut pyo3::ffi::PyObject,
    sz: *mut pyo3::ffi::PyObject,
    dr: *mut pyo3::ffi::PyObject,
    ly: *mut pyo3::ffi::PyObject,
    vt: *mut pyo3::ffi::PyObject,
}

impl ViaInterns {
    fn new(py: Python<'_>) -> Self {
        Self {
            nid: pyo3::intern!(py, "net_id").as_ptr(),
            x: pyo3::intern!(py, "x").as_ptr(),
            y: pyo3::intern!(py, "y").as_ptr(),
            sz: pyo3::intern!(py, "size").as_ptr(),
            dr: pyo3::intern!(py, "drill").as_ptr(),
            ly: pyo3::intern!(py, "layers").as_ptr(),
            vt: pyo3::intern!(py, "via_type").as_ptr(),
        }
    }
}

unsafe fn extract_seg_snap(
    py: Python<'_>,
    obj: &Py<PyAny>,
    k: &SegInterns,
    str_cache: &mut Vec<(crate::OwnedPyRef, String)>,
) -> PyResult<Option<SegSnap>> {
    let ptr = obj.as_ptr();
    let Some(net_id) = w60_extract_i64_exact(&w60_getattr_req(py, ptr, k.nid)?) else {
        return Ok(None);
    };
    let Some(start_x) = w60_extract_f64_exact(&w60_getattr_req(py, ptr, k.sx)?) else {
        return Ok(None);
    };
    let Some(start_y) = w60_extract_f64_exact(&w60_getattr_req(py, ptr, k.sy)?) else {
        return Ok(None);
    };
    let Some(end_x) = w60_extract_f64_exact(&w60_getattr_req(py, ptr, k.ex)?) else {
        return Ok(None);
    };
    let Some(end_y) = w60_extract_f64_exact(&w60_getattr_req(py, ptr, k.ey)?) else {
        return Ok(None);
    };
    let Some(width) = w60_extract_f64_exact(&w60_getattr_req(py, ptr, k.w)?) else {
        return Ok(None);
    };
    let Some(layer) = w60_extract_str_cached(&w60_getattr_req(py, ptr, k.l)?, str_cache)? else {
        return Ok(None);
    };
    let graphic = match w60_getattr_opt(py, ptr, k.g)? {
        Some(v) => v.is_truthy()?,
        None => false,
    };
    let owner_ref = match w60_getattr_opt(py, ptr, k.or)? {
        None => String::new(),
        Some(v) => {
            if v.is_none() {
                String::new()
            } else {
                let Some(s) = w60_extract_str_cached(&v, str_cache)? else {
                    return Ok(None);
                };
                s
            }
        }
    };
    let Some(graphic_ring) = w60_extract_ring(py, w60_getattr_opt(py, ptr, k.gr)?)? else {
        return Ok(None);
    };
    let Some(graphic_circle) = w60_extract_circle(py, w60_getattr_opt(py, ptr, k.gc)?)? else {
        return Ok(None);
    };
    Ok(Some(SegSnap {
        net_id,
        start_x,
        start_y,
        end_x,
        end_y,
        width,
        layer,
        graphic,
        owner_ref,
        graphic_ring,
        graphic_circle,
    }))
}

unsafe fn extract_via_snap(
    py: Python<'_>,
    obj: &Py<PyAny>,
    k: &ViaInterns,
    str_cache: &mut Vec<(crate::OwnedPyRef, String)>,
) -> PyResult<Option<ViaSnap>> {
    let ptr = obj.as_ptr();
    let Some(net_id) = w60_extract_i64_exact(&w60_getattr_req(py, ptr, k.nid)?) else {
        return Ok(None);
    };
    let Some(x) = w60_extract_f64_exact(&w60_getattr_req(py, ptr, k.x)?) else {
        return Ok(None);
    };
    let Some(y) = w60_extract_f64_exact(&w60_getattr_req(py, ptr, k.y)?) else {
        return Ok(None);
    };
    let Some(size) = w60_extract_f64_exact(&w60_getattr_req(py, ptr, k.sz)?) else {
        return Ok(None);
    };
    let Some(drill) = w60_extract_f64_exact(&w60_getattr_req(py, ptr, k.dr)?) else {
        return Ok(None);
    };
    let layers = match w60_getattr_opt(py, ptr, k.ly)? {
        None => None,
        Some(v) => {
            if v.is_none() {
                None
            } else {
                let Some(items) = w60_snapshot_seq(py, &v) else {
                    return Ok(None);
                };
                if items.is_empty() {
                    None
                } else {
                    let mut out = Vec::with_capacity(items.len());
                    for it in items {
                        let Some(s) = w60_extract_str_cached(it.bind(py), str_cache)? else {
                            return Ok(None);
                        };
                        out.push(s);
                    }
                    Some(out)
                }
            }
        }
    };
    let via_type = match w60_getattr_opt(py, ptr, k.vt)? {
        None => String::new(),
        Some(v) => {
            if v.is_none() {
                String::new()
            } else {
                let Some(s) = w60_extract_str_cached(&v, str_cache)? else {
                    return Ok(None);
                };
                s
            }
        }
    };
    Ok(Some(ViaSnap {
        net_id,
        x,
        y,
        size,
        drill,
        layers,
        via_type,
    }))
}

type SegSnapMap = FxHashMap<usize, (Py<PyAny>, SegSnap)>;
type ViaSnapMap = FxHashMap<usize, (Py<PyAny>, ViaSnap)>;

#[pyclass]
pub struct CopperDiffTracker {
    segs: SegSnapMap,
    vias: ViaSnapMap,
    pending: Option<(SegSnapMap, ViaSnapMap)>,
}

type CopperSyncOut = (
    Vec<Py<PyAny>>,
    Vec<Py<PyAny>>,
    Vec<i64>,
    Vec<Py<PyAny>>,
    Vec<Py<PyAny>>,
    Vec<i64>,
    bool,
    bool,
);

#[pymethods]
impl CopperDiffTracker {
    #[staticmethod]
    pub fn build(
        py: Python<'_>,
        segments: &Bound<'_, pyo3::types::PyAny>,
        vias: &Bound<'_, pyo3::types::PyAny>,
    ) -> PyResult<Option<Self>> {
        unsafe {
            let Some(seg_objs) = w60_snapshot_list(py, segments) else {
                return Ok(None);
            };
            let Some(via_objs) = w60_snapshot_list(py, vias) else {
                return Ok(None);
            };
            let sk = SegInterns::new(py);
            let vk = ViaInterns::new(py);
            let mut str_cache: Vec<(crate::OwnedPyRef, String)> = Vec::with_capacity(16);
            let mut seg_map: SegSnapMap =
                FxHashMap::with_capacity_and_hasher(seg_objs.len(), Default::default());
            for owned in seg_objs {
                let sid = owned.as_ptr() as usize;
                let Some(snap) = extract_seg_snap(py, &owned, &sk, &mut str_cache)? else {
                    return Ok(None);
                };
                if seg_map.insert(sid, (owned, snap)).is_some() {
                    return Ok(None);
                }
            }
            let mut via_map: ViaSnapMap =
                FxHashMap::with_capacity_and_hasher(via_objs.len(), Default::default());
            for owned in via_objs {
                let vid = owned.as_ptr() as usize;
                let Some(snap) = extract_via_snap(py, &owned, &vk, &mut str_cache)? else {
                    return Ok(None);
                };
                if via_map.insert(vid, (owned, snap)).is_some() {
                    return Ok(None);
                }
            }
            Ok(Some(Self {
                segs: seg_map,
                vias: via_map,
                pending: None,
            }))
        }
    }

    pub fn seg_count(&self) -> usize {
        self.segs.len()
    }

    pub fn via_count(&self) -> usize {
        self.vias.len()
    }

    /// Two-phase transactional delta computation (Codex H7): prepares the next
    /// snapshot in `self.pending` without advancing `self.segs`/`self.vias`.
    /// Call `commit_sync()` ONLY after all obstacle-map updates succeed.
    pub fn prepare_sync(
        &mut self,
        py: Python<'_>,
        segments: &Bound<'_, pyo3::types::PyAny>,
        vias: &Bound<'_, pyo3::types::PyAny>,
    ) -> PyResult<Option<CopperSyncOut>> {
        self.pending = None;
        unsafe {
            let Some(seg_objs) = w60_snapshot_list(py, segments) else {
                return Ok(None);
            };
            let Some(via_objs) = w60_snapshot_list(py, vias) else {
                return Ok(None);
            };
            let sk = SegInterns::new(py);
            let vk = ViaInterns::new(py);
            let mut str_cache: Vec<(crate::OwnedPyRef, String)> = Vec::with_capacity(16);

            let old_seg_len = self.segs.len();
            let mut new_segs: SegSnapMap =
                FxHashMap::with_capacity_and_hasher(seg_objs.len(), Default::default());
            let mut added_segs: Vec<Py<PyAny>> = Vec::new();
            let mut touched_seg_nets: FxHashSet<i64> = FxHashSet::default();
            let mut pure_append_segs = true;

            for (idx, owned) in seg_objs.into_iter().enumerate() {
                let sid = owned.as_ptr() as usize;
                let Some(snap) = extract_seg_snap(py, &owned, &sk, &mut str_cache)? else {
                    return Ok(None);
                };
                if let Some((prev_obj, prev_snap)) = self.segs.get(&sid) {
                    if snap != *prev_snap {
                        return Ok(None);
                    }
                    if new_segs
                        .insert(sid, (prev_obj.clone_ref(py), prev_snap.clone()))
                        .is_some()
                    {
                        return Ok(None);
                    }
                } else {
                    if snap.graphic || snap.graphic_ring.is_some() || snap.graphic_circle.is_some() {
                        return Ok(None);
                    }
                    if idx < old_seg_len {
                        pure_append_segs = false;
                    }
                    added_segs.push(owned.clone_ref(py));
                    touched_seg_nets.insert(snap.net_id);
                    if new_segs.insert(sid, (owned, snap)).is_some() {
                        return Ok(None);
                    }
                }
            }

            let mut removed_segs: Vec<Py<PyAny>> = Vec::new();
            if self.segs.len() + added_segs.len() != new_segs.len() {
                pure_append_segs = false;
                for (sid, (old_obj, old_snap)) in &self.segs {
                    if !new_segs.contains_key(sid) {
                        if old_snap.graphic
                            || old_snap.graphic_ring.is_some()
                            || old_snap.graphic_circle.is_some()
                        {
                            return Ok(None);
                        }
                        let Some(live) = extract_seg_snap(py, old_obj, &sk, &mut str_cache)? else {
                            return Ok(None);
                        };
                        if live != *old_snap {
                            return Ok(None);
                        }
                        removed_segs.push(old_obj.clone_ref(py));
                        touched_seg_nets.insert(old_snap.net_id);
                    }
                }
            }

            let old_via_len = self.vias.len();
            let mut new_vias: ViaSnapMap =
                FxHashMap::with_capacity_and_hasher(via_objs.len(), Default::default());
            let mut added_vias: Vec<Py<PyAny>> = Vec::new();
            let mut touched_via_nets: FxHashSet<i64> = FxHashSet::default();
            let mut pure_append_vias = true;

            for (idx, owned) in via_objs.into_iter().enumerate() {
                let vid = owned.as_ptr() as usize;
                let Some(snap) = extract_via_snap(py, &owned, &vk, &mut str_cache)? else {
                    return Ok(None);
                };
                if let Some((prev_obj, prev_snap)) = self.vias.get(&vid) {
                    if snap != *prev_snap {
                        return Ok(None);
                    }
                    if new_vias
                        .insert(vid, (prev_obj.clone_ref(py), prev_snap.clone()))
                        .is_some()
                    {
                        return Ok(None);
                    }
                } else {
                    if idx < old_via_len {
                        pure_append_vias = false;
                    }
                    added_vias.push(owned.clone_ref(py));
                    touched_via_nets.insert(snap.net_id);
                    if new_vias.insert(vid, (owned, snap)).is_some() {
                        return Ok(None);
                    }
                }
            }

            let mut removed_vias: Vec<Py<PyAny>> = Vec::new();
            if self.vias.len() + added_vias.len() != new_vias.len() {
                pure_append_vias = false;
                for (vid, (old_obj, old_snap)) in &self.vias {
                    if !new_vias.contains_key(vid) {
                        let Some(live) = extract_via_snap(py, old_obj, &vk, &mut str_cache)? else {
                            return Ok(None);
                        };
                        if live != *old_snap {
                            return Ok(None);
                        }
                        removed_vias.push(old_obj.clone_ref(py));
                        touched_via_nets.insert(old_snap.net_id);
                    }
                }
            }

            self.pending = Some((new_segs, new_vias));
            Ok(Some((
                added_segs,
                removed_segs,
                touched_seg_nets.into_iter().collect(),
                added_vias,
                removed_vias,
                touched_via_nets.into_iter().collect(),
                pure_append_segs,
                pure_append_vias,
            )))
        }
    }

    pub fn commit_sync(&mut self) -> bool {
        if let Some((new_segs, new_vias)) = self.pending.take() {
            self.segs = new_segs;
            self.vias = new_vias;
            true
        } else {
            false
        }
    }

    pub fn abort_sync(&mut self) {
        self.pending = None;
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        for (obj, _) in self.segs.values() {
            visit.call(obj)?;
        }
        for (obj, _) in self.vias.values() {
            visit.call(obj)?;
        }
        if let Some((ref ps, ref pv)) = self.pending {
            for (obj, _) in ps.values() {
                visit.call(obj)?;
            }
            for (obj, _) in pv.values() {
                visit.call(obj)?;
            }
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.segs.clear();
        self.vias.clear();
        self.pending = None;
    }
}

#[inline]
fn w60_push_f64_canon(buf: &mut Vec<u8>, v: f64) {
    let bits = if v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() };
    buf.extend_from_slice(&bits.to_le_bytes());
}

#[inline]
fn w60_push_str(buf: &mut Vec<u8>, s: &str) -> bool {
    let Ok(n) = u32::try_from(s.len()) else {
        return false;
    };
    buf.extend_from_slice(&n.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    true
}

/// Lossless canonical byte encoding of standard edge-band pads plus the exact
/// list of (ordinal, pad) pairs for custom/trapezoid/polygon pads so Python
/// computes pad_copper_polygons only for those rare pads. Returns None on
/// any non-standard container, non-finite value, or out-of-range integer so
/// Python falls back cleanly.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn edge_pads_sig_rs<'py>(
    py: Python<'py>,
    footprints: &Bound<'py, pyo3::types::PyAny>,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    edge_clr: f64,
    has_non_rect: bool,
) -> PyResult<Option<(Bound<'py, pyo3::types::PyBytes>, Vec<(u32, Py<PyAny>)>)>> {
    if !(min_x.is_finite()
        && min_y.is_finite()
        && max_x.is_finite()
        && max_y.is_finite()
        && edge_clr.is_finite())
    {
        return Ok(None);
    }
    let fp_ptr = footprints.as_ptr();
    unsafe {
        if pyo3::ffi::PyDict_CheckExact(fp_ptr) == 0 {
            return Ok(None);
        }
        // Snapshot footprint values into owned references BEFORE any Python callback (Codex H1).
        let n_fps = pyo3::ffi::PyDict_Size(fp_ptr);
        if n_fps < 0 {
            pyo3::ffi::PyErr_Clear();
            return Ok(None);
        }
        let mut fp_vals: Vec<Py<PyAny>> = Vec::with_capacity(n_fps as usize);
        let mut pos: pyo3::ffi::Py_ssize_t = 0;
        let mut key: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        let mut val: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        while pyo3::ffi::PyDict_Next(fp_ptr, &mut pos, &mut key, &mut val) != 0 {
            pyo3::ffi::Py_INCREF(val);
            fp_vals.push(Py::from_owned_ptr(py, val));
        }

        let k_pads = pyo3::intern!(py, "pads").as_ptr();
        let k_ptype = pyo3::intern!(py, "pad_type").as_ptr();
        let k_shape = pyo3::intern!(py, "shape").as_ptr();
        let k_polys = pyo3::intern!(py, "polygons").as_ptr();
        let k_tls = pyo3::intern!(py, "trapezoid_layer_specs").as_ptr();
        let k_tpolys = pyo3::intern!(py, "trapezoid_polygons").as_ptr();
        let k_gx = pyo3::intern!(py, "global_x").as_ptr();
        let k_gy = pyo3::intern!(py, "global_y").as_ptr();
        let k_sx = pyo3::intern!(py, "size_x").as_ptr();
        let k_sy = pyo3::intern!(py, "size_y").as_ptr();
        let k_layers = pyo3::intern!(py, "layers").as_ptr();
        let k_rot = pyo3::intern!(py, "rect_rotation").as_ptr();
        let k_rr = pyo3::intern!(py, "roundrect_rratio").as_ptr();

        let mut str_cache: Vec<(crate::OwnedPyRef, String)> = Vec::with_capacity(16);
        let mut buf: Vec<u8> = Vec::with_capacity(if has_non_rect { 4096 } else { 256 });
        let mut custom_pads: Vec<(u32, Py<PyAny>)> = Vec::new();
        let mut ord: u32 = 0;

        for fp_obj in fp_vals {
            let pads_obj = w60_getattr_req(py, fp_obj.as_ptr(), k_pads)?;
            let Some(pad_objs) = w60_snapshot_seq(py, &pads_obj) else {
                return Ok(None);
            };
            for pad_obj in pad_objs {
                let pad_ptr = pad_obj.as_ptr();
                if let Some(pt) = w60_getattr_opt(py, pad_ptr, k_ptype)? {
                    if !pt.is_none() {
                        let Some(pts) = w60_extract_str_cached(&pt, &mut str_cache)? else {
                            return Ok(None);
                        };
                        if pts == "np_thru_hole" {
                            continue;
                        }
                    }
                }
                let Some(next_ord) = ord.checked_add(1) else {
                    return Ok(None);
                };
                ord = next_ord;

                let shape_obj = w60_getattr_req(py, pad_ptr, k_shape)?;
                let Some(shape) = w60_extract_str_cached(&shape_obj, &mut str_cache)? else {
                    return Ok(None);
                };
                let has_polys = match w60_getattr_opt(py, pad_ptr, k_polys)? {
                    Some(pv) => pv.is_truthy()?,
                    None => false,
                };
                let has_tls = match w60_getattr_opt(py, pad_ptr, k_tls)? {
                    Some(tv) => tv.is_truthy()?,
                    None => false,
                };
                let has_tpolys = match w60_getattr_opt(py, pad_ptr, k_tpolys)? {
                    Some(tv) => tv.is_truthy()?,
                    None => false,
                };
                if shape == "custom" || shape == "trapezoid" || has_polys || has_tls || has_tpolys {
                    custom_pads.push((ord, pad_obj));
                    continue;
                }

                let Some(gx) = w60_extract_f64_exact(&w60_getattr_req(py, pad_ptr, k_gx)?) else {
                    return Ok(None);
                };
                let Some(gy) = w60_extract_f64_exact(&w60_getattr_req(py, pad_ptr, k_gy)?) else {
                    return Ok(None);
                };
                let Some(sx) = w60_extract_f64_exact(&w60_getattr_req(py, pad_ptr, k_sx)?) else {
                    return Ok(None);
                };
                let Some(sy) = w60_extract_f64_exact(&w60_getattr_req(py, pad_ptr, k_sy)?) else {
                    return Ok(None);
                };
                if !(gx.is_finite() && gy.is_finite() && sx.is_finite() && sy.is_finite()) {
                    return Ok(None);
                }

                if !has_non_rect {
                    // Conservative upper bound covering any 1-ULP libm vs Python math.hypot difference (Codex M1).
                    let half = (sx * 0.5).hypot(sy * 0.5) * (1.0 + 1e-12) + 1e-9;
                    if !(gx - half < min_x + edge_clr
                        || gx + half > max_x - edge_clr
                        || gy - half < min_y + edge_clr
                        || gy + half > max_y - edge_clr)
                    {
                        continue;
                    }
                }

                let Some(rot) = w60_extract_f64_exact(&w60_getattr_req(py, pad_ptr, k_rot)?) else {
                    return Ok(None);
                };
                let Some(rr) = w60_extract_f64_exact(&w60_getattr_req(py, pad_ptr, k_rr)?) else {
                    return Ok(None);
                };
                if !(rot.is_finite() && rr.is_finite()) {
                    return Ok(None);
                }

                let ly_obj = w60_getattr_req(py, pad_ptr, k_layers)?;
                let Some(ly_items) = w60_snapshot_seq(py, &ly_obj) else {
                    return Ok(None);
                };
                let Ok(nly_u32) = u32::try_from(ly_items.len()) else {
                    return Ok(None);
                };

                buf.extend_from_slice(&ord.to_le_bytes());
                w60_push_f64_canon(&mut buf, gx);
                w60_push_f64_canon(&mut buf, gy);
                w60_push_f64_canon(&mut buf, sx);
                w60_push_f64_canon(&mut buf, sy);
                w60_push_f64_canon(&mut buf, rot);
                w60_push_f64_canon(&mut buf, rr);
                if !w60_push_str(&mut buf, &shape) {
                    return Ok(None);
                }
                buf.extend_from_slice(&nly_u32.to_le_bytes());
                for ly_it in ly_items {
                    let Some(ls) = w60_extract_str_cached(ly_it.bind(py), &mut str_cache)? else {
                        return Ok(None);
                    };
                    if !w60_push_str(&mut buf, &ls) {
                        return Ok(None);
                    }
                }
            }
        }
        Ok(Some((pyo3::types::PyBytes::new(py, &buf), custom_pads)))
    }
}

#[cfg(test)]
mod wave12_tests {
    use super::*;

    #[test]
    fn test_wave12_keepout_and_seg_pad_and_local_2d() {
        let d_rect = seg_pad_edge_dist_analytic(2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0, 0.0, 0.0);
        assert!((d_rect - 1.0).abs() < 1e-9, "rect dist={}", d_rect);
        let d_circ = seg_pad_edge_dist_analytic(2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 2.0, 2.0, 1, 0.0, 0.0);
        assert!((d_circ - 1.0).abs() < 1e-9, "circ dist={}", d_circ);
        let d_hit = seg_pad_edge_dist_analytic(-0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 2.0, 1.0, 0, 0.0, 0.0);
        assert_eq!(d_hit, 0.0);

        let sq = vec![vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]];
        assert!(segment_hits_keepout_rings(0.5, 0.5, 1.5, 1.5, 0.1, sq.clone()));
        assert!(!segment_hits_keepout_rings(5.0, 5.0, 6.0, 6.0, 0.1, sq.clone()));
        assert!(segment_hits_keepout_rings(-0.05, 0.5, -0.05, 1.5, 0.1, sq));

        let mut om = GridObstacleMap::new(1);
        for gy in 0..8 {
            om.add_blocked_cell(5, gy, 0);
        }
        let path = om.route_local_2d_exact(2, 2, 8, 2, 12, 12, 50.0, 5000).expect("path");
        assert_eq!(path[0], (2, 2));
        assert_eq!(*path.last().unwrap(), (8, 2));
        for &(x, y) in &path {
            assert!(!om.is_blocked(x, y, 0), "hit wall at ({},{})", x, y);
        }

        let (ok, ex) = poly_dir_dev_check_rs(
            vec![(0.0, 0.0), (1.0, 0.1), (2.0, 0.0)],
            vec![(0.0, 0.0, 2.0, 0.0, 0.25)],
            0.2,
            0.0025,
            false,
        );
        assert!(ok && ex);
        let (ok2, _) = poly_dir_dev_check_rs(
            vec![(0.0, 0.0), (1.0, 0.5), (2.0, 0.0)],
            vec![(0.0, 0.0, 2.0, 0.0, 0.25)],
            0.2,
            0.0025,
            false,
        );
        assert!(!ok2);

        let res = points_in_poly_batch_rs(
            vec![(1.0, 1.0), (3.0, 1.0), (0.1, 0.1)],
            vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)],
        );
        assert_eq!(res, vec![true, false, true]);
    }

    #[test]
    fn test_wave23_keepin_spans_basic_and_clip_outside() {
        let poly = vec![(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)];
        let hole = vec![(1.5, 1.5), (2.5, 1.5), (2.5, 2.5), (1.5, 2.5)];
        let (ts, vs) = compute_keepin_polygon_spans(
            &[(poly.clone(), vec![hole])],
            0.25, 0.5, 1.0, 0.25, 1e-6, true, true, None,
        ).unwrap();
        assert!(!ts.is_empty());
        assert!(!vs.is_empty());
        // Center of hole (2.0, 2.0) -> (8, 8) must be blocked; interior (1.0, 1.0) -> (4, 4) allowed
        let has = |spans: &[(i32, i32, i32)], gx: i32, gy: i32| {
            spans.iter().any(|&(sx, lo, hi)| sx == gx && gy >= lo && gy <= hi)
        };
        assert!(has(&ts, 8, 8), "hole center must be blocked for tracks");
        assert!(has(&vs, 8, 8), "hole center must be blocked for vias");
        assert!(!has(&ts, 4, 4), "safe interior must be allowed for tracks");
        assert!(!has(&vs, 4, 4), "safe interior must be allowed for vias");

        // Clip completely outside -> entire clip window blocked
        let (ts_out, vs_out) = compute_keepin_polygon_spans(
            &[(poly, vec![])],
            0.25, 0.5, 1.0, 0.25, 1e-6, true, true, Some((10.0, 10.0, 11.0, 11.0)),
        ).unwrap();
        assert_eq!(ts_out.len(), 5);
        assert_eq!(vs_out.len(), 5);
    }

    #[test]
    fn test_issue24_cutout_and_board_edge_mask_cores() {
        // L-shaped concave polygon (non-convex, tests even-odd scanline + banded edge dist)
        let l_ring = vec![
            (0.0, 0.0), (4.0, 0.0), (4.0, 2.0),
            (2.0, 2.0), (2.0, 4.0), (0.0, 4.0),
        ];
        let (gx_lo, gy_lo, nx, ny, mask) = compute_board_edge_mask_core(
            &[l_ring.clone()], 0, 0, 16, 16, 2, 0.25, 0.5, 1e-6,
        ).unwrap();
        assert_eq!((gx_lo, gy_lo, nx, ny), (-2, -2, 21, 21));
        let at = |gx: i32, gy: i32| mask[((gy - gy_lo) as usize) * nx + ((gx - gx_lo) as usize)];
        // Deep interior of L bottom-left (1.0, 1.0) -> (4, 4): dist to all edges is 1.0 >= 0.5 -> OPEN
        assert!(!at(4, 4), "deep interior (1,1) should be open");
        // Concave cutout quadrant (3.0, 3.0) -> (12, 12): outside L -> BLOCKED
        assert!(at(12, 12), "concave exterior (3,3) should be blocked");
        // Inside near edge (0.25, 1.0) -> (1, 4): dist = 0.25 < 0.5 -> BLOCKED
        assert!(at(1, 4), "inside near edge should be blocked");
        // Exact boundary tie at (0.5, 1.0) -> (2, 4): dist = 0.5 >= 0.5 - 1e-6 -> OPEN
        assert!(!at(2, 4), "exact clearance tie should stay open");
        // Outside margin (-0.5, -0.5) -> (-2, -2): outside -> BLOCKED
        assert!(at(-2, -2), "outside margin should be blocked");

        // Multi-ring board outline: second island at (6..8, 0..2)
        let island2 = vec![(6.0, 0.0), (8.0, 0.0), (8.0, 2.0), (6.0, 2.0)];
        let (gx_lo2, gy_lo2, nx2, _ny2, mask2) = compute_board_edge_mask_core(
            &[l_ring, island2], 0, 0, 32, 16, 1, 0.25, 0.25, 1e-6,
        ).unwrap();
        let at2 = |gx: i32, gy: i32| mask2[((gy - gy_lo2) as usize) * nx2 + ((gx - gx_lo2) as usize)];
        // Center of island2 (7.0, 1.0) -> (28, 4): dist = 1.0 >= 0.25 -> OPEN
        assert!(!at2(28, 4), "second ring interior should be open");
        // Gap between islands (5.0, 1.0) -> (20, 4): outside both -> BLOCKED
        assert!(at2(20, 4), "gap between rings should be blocked");

        // Invalid parameters rejected cleanly
        assert!(compute_board_edge_mask_core(&[], 0, 0, 4, 4, -1, 0.25, 0.25, 1e-6).is_err());
        assert!(compute_board_edge_mask_core(&[], 0, 0, 4, 4, 0, 0.0, 0.25, 1e-6).is_err());
        assert!(compute_board_edge_mask_core(
            &[vec![(f64::NAN, 0.0), (1.0, 0.0), (0.0, 1.0)]], 0, 0, 4, 4, 0, 0.25, 0.25, 1e-6
        ).is_err());
    }

    #[test]
    fn test_wave30a_set_row_range_and_30b_keepin_parity() {
        // 30A: DenseBlockedBitmap::set_row_range bit-exact vs set_fast across word boundaries
        let mut bm_fast = BlockedBitmap::new(2);
        let mut bm_ref = BlockedBitmap::new(2);
        bm_fast.ensure_bounds(-20, -10, 200, 30);
        bm_ref.ensure_bounds(-20, -10, 200, 30);
        let ranges = [
            (-20, -20, -10, 0),
            (-19, 44, -9, 0),
            (-20, 200, 0, 1),
            (17, 18, 5, 0),
            (63, 128, 7, 1),
            (64, 127, 8, 1),
            (0, 199, 25, 0),
            // Out-of-bounds fallback test
            (-50, -40, 3, 0),
        ];
        for &(x0, x1, gy, li) in &ranges {
            bm_fast.set_row_range(x0, x1, gy, li);
            for gx in x0..=x1 {
                bm_ref.set_fast(gx, gy, li);
            }
        }
        assert_eq!(bm_fast.bits, bm_ref.bits);
        assert_eq!(bm_fast.overflow, bm_ref.overflow);

        // 30B: compute_keepin_polygon_spans with concave polygon + hole + second island
        let l_poly = vec![(0.0, 0.0), (5.0, 0.0), (5.0, 2.0), (2.5, 2.0), (2.5, 5.0), (0.0, 5.0)];
        let hole = vec![(0.75, 0.75), (1.75, 0.75), (1.75, 1.75), (0.75, 1.75)];
        let island = vec![(6.0, 1.0), (8.0, 1.0), (8.0, 3.0), (6.0, 3.0)];
        let (ts, vs) = compute_keepin_polygon_spans(
            &[(l_poly, vec![hole]), (island, vec![])],
            0.25, 0.5, 0.75, 0.25, 1e-6, true, true, None,
        ).unwrap();
        let has = |spans: &[(i32, i32, i32)], gx: i32, gy: i32| {
            spans.iter().any(|&(sx, lo, hi)| sx == gx && gy >= lo && gy <= hi)
        };
        // Hole center (1.25, 1.25) -> (5, 5): blocked for both
        assert!(has(&ts, 5, 5));
        assert!(has(&vs, 5, 5));
        // Safe interior of L top arm (1.25, 3.5) -> (5, 14): allowed for both
        assert!(!has(&ts, 5, 14));
        assert!(!has(&vs, 5, 14));
        // Safe interior of island (7.0, 2.0) -> (28, 8): allowed for both
        assert!(!has(&ts, 28, 8));
        assert!(!has(&vs, 28, 8));
        // Just outside L edge within wall (-0.5, 2.5) -> (-2, 10): blocked for both
        assert!(has(&ts, -2, 10));
        assert!(has(&vs, -2, 10));
        // Inside L at 0.25mm from edge (0.25, 3.5) -> (1, 14): track tie (0.25 >= 0.25-1e-6) allowed, via (< 0.5) blocked!
        assert!(!has(&ts, 1, 14));
        assert!(has(&vs, 1, 14));
    }

    #[test]
    fn test_wave31a_b_tiled_proximity_batch_stub_disk_and_stats_parity() {
        // 31A-1: tile-by-tile stub disk stamping bit-exact vs per-cell set_max
        let stubs = vec![(-17, -15), (0, 0), (15, 16), (31, -33), (16, 15)];
        for &radius in &[1i32, 8, 19, 37] {
            let mut obs_fast = GridObstacleMap::new(2);
            obs_fast.add_stub_proximity_costs_batch(stubs.clone(), radius, 5000);
            let mut ref_map = TiledI32Map::new();
            let radius_sq = (radius as i64) * (radius as i64);
            let radius_f = radius as f32;
            for &(gcx, gcy) in &stubs {
                for dy in -radius..=radius {
                    let dy2 = (dy as i64) * (dy as i64);
                    for dx in -radius..=radius {
                        let d2 = (dx as i64) * (dx as i64) + dy2;
                        if d2 <= radius_sq {
                            let cost = ((1.0 - (d2 as f32).sqrt() / radius_f) * 5000.0) as i32;
                            if cost > 0 {
                                ref_map.set_max(gcx + dx, gcy + dy, cost);
                            }
                        }
                    }
                }
            }
            assert_eq!(obs_fast.stub_proximity.len(), ref_map.len(), "len mismatch for r={radius}");
            ref_map.for_each_nonzero(|gx, gy, c| {
                assert_eq!(obs_fast.stub_proximity.get(gx, gy), c, "val mismatch at ({gx},{gy}) r={radius}");
            });
        }

        // 31A-2 + 31B: set_max_lxyc_slice + count_nonzero_not_in exact parity
        let mut fast_layers = vec![TiledI32Map::new(), TiledI32Map::new()];
        let mut ref_layers = vec![TiledI32Map::new(), TiledI32Map::new()];
        let mut rows: Vec<i32> = Vec::new();
        for i in 0..4000i32 {
            let l = (i & 1) as i32;
            let gx = ((i * 7) % 97) - 40;
            let gy = ((i * 13) % 89) - 35;
            let cost = ((i * 29) % 1000) - 50; // includes <= 0
            rows.extend_from_slice(&[l, gx, gy, cost]);
            if cost > 0 {
                ref_layers[l as usize].set_max(gx, gy, cost);
            }
        }
        TiledI32Map::set_max_lxyc_slice(&mut fast_layers, &rows);
        for l in 0..2 {
            assert_eq!(fast_layers[l].len(), ref_layers[l].len());
            ref_layers[l].for_each_nonzero(|gx, gy, c| {
                assert_eq!(fast_layers[l].get(gx, gy), c);
            });
        }
        // count_nonzero_not_in parity
        let extra = fast_layers[0].count_nonzero_not_in(&fast_layers[1]);
        let mut ref_extra = 0usize;
        fast_layers[0].for_each_nonzero(|gx, gy, _| {
            if fast_layers[1].get(gx, gy) == 0 {
                ref_extra += 1;
            }
        });
        assert_eq!(extra, ref_extra);
    }

    #[test]
    fn wave47_plane_arenas_and_tile_cache_exact_parity() {
        let mut m1 = GridObstacleMap::new(2);
        let mut m2 = GridObstacleMap::new(2);
        let segs = vec![
            (0.0, 0.0, 5.0, 0.0, 0.45),
            (1.2, 0.3, 4.7, 3.8, 0.55),
            (2.5, 1.0, 2.5, 6.0, 0.35),
        ];
        // Cold call vs hot cached call must produce identical blocked counts & digests
        m1.stamp_plane_seg_capsules_via_direct(segs.clone(), 0.1, 1e-6, None).unwrap();
        m2.stamp_plane_seg_capsules_via_direct(segs.clone(), 0.1, 1e-6, None).unwrap();
        assert_eq!(m1.blocked_vias.len(), m2.blocked_vias.len());
        assert_eq!(m1.content_digest(), m2.content_digest());

        m1.stamp_plane_seg_capsules_layer_direct(segs.clone(), 0.1, 1e-6, 0, None).unwrap();
        m2.stamp_plane_seg_capsules_layer_direct(segs.clone(), 0.1, 1e-6, 0, None).unwrap();
        assert_eq!(m1.blocked_cells[0].len(), m2.blocked_cells[0].len());
        assert_eq!(m1.content_digest(), m2.content_digest());

        let pads = vec![
            (10, 20, 0.5, 0.3, 0.4, 0.0, 0.01, -0.02, 0.0),
            (15, 25, 0.6, 0.4, 0.4, 0.1, 0.0, 0.0, 30.0),
            (22, 18, 0.4, 0.4, 0.35, 0.4, 0.02, 0.03, 0.0),
        ];
        m1.stamp_plane_pads_exact(pads.clone(), 0.1, None);
        m2.stamp_plane_pads_exact(pads.clone(), 0.1, None);
        assert_eq!(m1.blocked_vias.len(), m2.blocked_vias.len());
        assert_eq!(m1.content_digest(), m2.content_digest());

        m1.stamp_plane_pads_exact(pads.clone(), 0.1, Some(1));
        m2.stamp_plane_pads_exact(pads.clone(), 0.1, Some(1));
        assert_eq!(m1.blocked_cells[1].len(), m2.blocked_cells[1].len());
        assert_eq!(m1.content_digest(), m2.content_digest());
        assert!(m1.is_blocked(10, 20, 1));
    }

    #[test]
    fn wave55_layer0_can_reach_any_sealed_open_and_budget() {
        let mut m = GridObstacleMap::new(1);
        // Build a solid 5x5 wall ring around (10, 10) at radius 2 (x=8..=12, y=8..=12 border)
        for d in -2..=2 {
            m.add_blocked_cell(10 + d, 8, 0);
            m.add_blocked_cell(10 + d, 12, 0);
            m.add_blocked_cell(8, 10 + d, 0);
            m.add_blocked_cell(12, 10 + d, 0);
        }
        // Target outside the sealed ring -> proven unreachable!
        assert!(!m.layer0_can_reach_any(10, 10, vec![(15, 10, 0), (10, 15, 0)], 512));
        // Even if start cell itself is blocked (pad center is a source_target_cell), still works
        m.add_blocked_cell(10, 10, 0);
        assert!(!m.layer0_can_reach_any(10, 10, vec![(15, 10, 0)], 512));
        // Target inside the ring -> reachable
        assert!(m.layer0_can_reach_any(10, 10, vec![(11, 11, 0)], 512));
        // Target on the wall itself (source_target_cell target) -> reachable
        assert!(m.layer0_can_reach_any(10, 10, vec![(12, 10, 0)], 512));
        // Open a 1-cell diagonal gap in the ring -> reachable
        let mut m2 = GridObstacleMap::new(1);
        for d in -2..=2 {
            for (gx, gy) in [(10 + d, 8), (10 + d, 12), (8, 10 + d), (12, 10 + d)] {
                if (gx, gy) != (12, 12) {
                    m2.add_blocked_cell(gx, gy, 0);
                }
            }
        }
        assert!(m2.layer0_can_reach_any(10, 10, vec![(15, 15, 0)], 512));
        // Budget 0 is conservative (true)
        let m_empty = GridObstacleMap::new(1);
        assert!(m_empty.layer0_can_reach_any(0, 0, vec![(50, 50, 0)], 0));
        // Small budget hit on open grid is conservative (true)
        assert!(m_empty.layer0_can_reach_any(0, 0, vec![(50, 50, 0)], 10));
        // Empty target list -> false
        assert!(!m_empty.layer0_can_reach_any(0, 0, vec![], 512));
        // Multi-layer map returns conservative true even when layer 0 is sealed (Codex MEDIUM #4)
        let mut m2l = GridObstacleMap::new(2);
        for d in -2..=2 {
            m2l.add_blocked_cell(10 + d, 8, 0);
            m2l.add_blocked_cell(10 + d, 12, 0);
            m2l.add_blocked_cell(8, 10 + d, 0);
            m2l.add_blocked_cell(12, 10 + d, 0);
        }
        assert!(m2l.layer0_can_reach_any(10, 10, vec![(15, 10, 0)], 512));
        // Large coordinate >= 2^19 returns conservative true (Codex LOW #7)
        assert!(m.layer0_can_reach_any(10, 10, vec![(1 << 20, 10, 0)], 512));
        // Budget 1 counts the start cell and returns conservative true (Codex LOW #8)
        assert!(m.layer0_can_reach_any(10, 10, vec![(15, 10, 0)], 1));
    }

    #[test]
    fn wave48_via_rect_excl_center_and_batch_source_target_parity() {
        let mut m = GridObstacleMap::new(2);
        // Empty map: radius=0 -> false, radius>=1 -> true
        assert!(!m.has_unblocked_via_in_rect_excl_center(10, 10, 0));
        assert!(m.has_unblocked_via_in_rect_excl_center(10, 10, 1));
        assert!(m.has_unblocked_via_in_rect(10, 10, 10, 10));

        // Block entire 5x5 around (16, 16) (straddles tile boundary 15/16) EXCEPT center (16, 16)
        for gx in 14..=18 {
            for gy in 14..=18 {
                if gx == 16 && gy == 16 {
                    continue;
                }
                m.blocked_vias.add_span(gx, gy, gy);
            }
        }
        // Center is open -> has_unblocked_via_in_rect is true, but excl_center is false!
        assert!(m.has_unblocked_via_in_rect(14, 14, 18, 18));
        assert!(!m.has_unblocked_via_in_rect_excl_center(16, 16, 2));
        assert!(m.open_via_cells_within(16, 16, 2).is_empty());
        // Radius 3 reaches outside the 5x5 -> true
        assert!(m.has_unblocked_via_in_rect_excl_center(16, 16, 3));
        assert!(!m.open_via_cells_within(16, 16, 3).is_empty());

        // Verify add_source_target_cells_batch is additive
        m.add_source_target_cell(1, 2, 0);
        m.add_source_target_cells_batch(vec![(3, 4, 0), (5, 6, 1), (7, 8, 9)]);
        assert!(m.source_target_cells[0].contains(&pack_xy(1, 2)));
        assert!(m.source_target_cells[0].contains(&pack_xy(3, 4)));
        assert!(m.source_target_cells[1].contains(&pack_xy(5, 6)));
        // Empty batch must NOT bump mutation_rev
        let rev_before = m.mutation_rev;
        m.add_source_target_cells_batch(Vec::new());
        assert_eq!(m.mutation_rev, rev_before);
        // Large BGA-covered square (>1M cells) must still return exact false
        let mut m_bga = GridObstacleMap::new(1);
        m_bga.set_bga_zone(-500, -500, 500, 500);
        assert!(!m_bga.has_unblocked_via_in_rect_excl_center(0, 0, 500));
        // i32::MAX wraparound covered by full-domain BGA zone must return exact false
        let mut m_wrap = GridObstacleMap::new(1);
        m_wrap.set_bga_zone(i32::MIN, i32::MIN, i32::MAX, i32::MAX);
        assert!(!m_wrap.has_unblocked_via_in_rect_excl_center(i32::MAX, 0, 1));
    }

    #[test]
    fn wave50_simd_merge_max_and_exempt_parity() {
        let mut a = TiledI32Map::new();
        let mut b = TiledI32Map::new();
        for x in -20i32..36 {
            for y in -18..32 {
                if (x + y).rem_euclid(3) == 0 {
                    a.set_max(x, y, ((x * 7 + y * 13).abs() % 500) + 1);
                }
                if (x - y).rem_euclid(4) == 0 {
                    b.set_max(x, y, ((x * 11 + y * 5).abs() % 500) + 1);
                }
            }
        }
        // Fresh positive tile present only in b (exercises fresh-tile copy branch)
        b.set_max(305, 307, 421);
        b.set_max(306, 307, 17);
        // All-zero tile in b (cleared cell) must not inflate count
        b.set_max(200, 200, 99);
        b.set_exact(200, 200, 0);

        let mut expected = std::collections::HashMap::new();
        for x in -20i32..36 {
            for y in -18..32 {
                let m = a.get(x, y).max(b.get(x, y));
                if m > 0 {
                    expected.insert((x, y), m);
                }
            }
        }
        expected.insert((305, 307), 421);
        expected.insert((306, 307), 17);

        let mut a_ex = a.clone();
        let mut a_with_ex = a.clone();
        a.merge_max_from(&b);
        assert_eq!(a.len(), expected.len());
        for x in -20i32..36 {
            for y in -18..32 {
                assert_eq!(a.get(x, y), expected.get(&(x, y)).copied().unwrap_or(0));
            }
        }
        assert_eq!(a.get(305, 307), 421);
        assert_eq!(a.get(306, 307), 17);
        assert_eq!(a.get(200, 200), 0);

        // merge_max_from_exempt with None matches merge_max_from and returns exact nonzero count of b
        let stamped = a_ex.merge_max_from_exempt(&b, None);
        assert_eq!(stamped, b.len());
        assert_eq!(a_ex.len(), a.len());
        for x in -20i32..36 {
            for y in -18..32 {
                assert_eq!(a_ex.get(x, y), a.get(x, y));
            }
        }
        assert_eq!(a_ex.get(305, 307), 421);
        assert_eq!(a_ex.get(306, 307), 17);

        // merge_max_from_exempt with actual exemptions skips exempted cells in both existing & fresh tiles
        let orig_a_00 = a_with_ex.get(0, 0);
        b.set_max(0, 0, orig_a_00 + 999);
        let mut ex_set = rustc_hash::FxHashSet::default();
        ex_set.insert((305, 307));
        ex_set.insert((0, 0));
        let lex = LayerExempt {
            lidx: 0,
            min_x: 0,
            max_x: 305,
            min_y: 0,
            max_y: 307,
            set: ex_set,
        };
        let stamped_ex = a_with_ex.merge_max_from_exempt(&b, Some(&lex));
        let expected_exempted = ((b.get(305, 307) > 0) as usize) + ((b.get(0, 0) > 0) as usize);
        assert_eq!(stamped_ex, b.len() - expected_exempted);
        assert_eq!(a_with_ex.get(305, 307), 0);
        assert_eq!(a_with_ex.get(306, 307), 17);
        assert_eq!(a_with_ex.get(0, 0), orig_a_00);
    }
}

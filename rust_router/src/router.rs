//! Grid-based A* router implementation.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use crate::obstacle_map::{BitsetReachability, DilatedObstacleView, GridObstacleMap};
use crate::types::{pack_xy, GridState, OpenEntry, RouteStats, SearchSink, StatsSink, FrontierSink, DIRECTIONS, ORTHO_COST, DIAG_COST, DEFAULT_TURN_COST};

/// Pack `(f_score, counter)` into a single order-preserving `u64` key
/// (sign-bit flipped on `f_score`) so every heap compare is one unsigned `<`.
#[inline(always)]
fn pack_open_key(f_score: i32, counter: u32) -> u64 {
    let f_ord = (f_score as u32) ^ 0x8000_0000;
    ((f_ord as u64) << 32) | (counter as u64)
}

#[inline(always)]
fn unpack_open_f(key: u64) -> i32 {
    (((key >> 32) as u32) ^ 0x8000_0000) as i32
}

#[inline(always)]
fn pack_open_val(node_idx: u32, g_score: i32) -> u64 {
    ((node_idx as u64) << 32) | (g_score as u32 as u64)
}

#[inline(always)]
fn unpack_open_node_idx(val: u64) -> u32 {
    (val >> 32) as u32
}

#[inline(always)]
fn unpack_open_g(val: u64) -> i32 {
    (val as u32) as i32
}

#[inline(always)]
fn unpack_open_entry(key: u64, val: u64) -> OpenEntry {
    OpenEntry {
        f_score: unpack_open_f(key),
        g_score: unpack_open_g(val),
        node_idx: unpack_open_node_idx(val),
        counter: key as u32,
    }
}

const HEAP_ROOT: usize = 7;
const HEAP_SENTINEL_PAD: usize = 7;
const DUMMY_KEY: u64 = 0;
const MAX_SENTINEL_KEY: u64 = u64::MAX;
const DUMMY_VAL: u64 = 0;
/// Aggregate per-thread heap-pool capacity cap: 1,048,576 entries * 16B (8B key + 8B val)
/// = 16 MiB total across up to 4 retained buffer pairs per thread.
const HEAP_POOL_MAX_TOTAL_CAP: usize = 1_048_576;

std::thread_local! {
    static HEAP_VEC_POOL: std::cell::RefCell<Vec<(Vec<u64>, Vec<u64>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Wave 76A: SoA sentinel-padded 8-ary min-heap (`keys: Vec<u64>` + `vals: Vec<u64>`).
///
/// Splitting `keys` (`(f_ord << 32) | counter`) from `vals` (`(node_idx << 32) | g_score`)
/// packs all 8 children's keys into 64 contiguous bytes (one x86_64 cache line, half an
/// Apple Silicon cache line) so Floyd's Phase-1 8-way min tournament touches 2x less cache
/// bandwidth and loads only the single winning `vals[c0 + best_off]` per level.
///
/// Layout:
/// - `keys[0..7]`: dummy prefix (`0`), `keys[7..live_end]`: live keys,
///   `keys[live_end..live_end + 7]`: `u64::MAX` sentinel tail pad.
/// - `vals[0..7]`: dummy prefix (`0`), `vals[7..live_end]`: live `(node_idx, g_score)` vals.
/// - Root at `HEAP_ROOT = 7`, children of `idx` at `c0 = (idx - 6) << 3` (`c0..c0+8`),
///   parent at `(idx >> 3) + 6`.
///
/// Strict `<` in the 8-way tournament never selects a sentinel even if a live entry has
/// `key == u64::MAX` (`c0 < rem` guarantees slot 0 is live), preserving 100% bit-exact
/// pop order vs Wave 70's AoS 8-ary heap (and vs `BinaryHeap<OpenEntry>` for all
/// searches with unique packed `(f_score, counter)` keys — all production searches).
pub(crate) struct QuaternaryHeap {
    keys: Vec<u64>,
    vals: Vec<u64>,
    live_end: usize,
}

impl QuaternaryHeap {
    #[inline]
    pub(crate) fn new() -> Self {
        let (mut keys, mut vals) = HEAP_VEC_POOL
            .try_with(|pool| pool.try_borrow_mut().ok().and_then(|mut p| p.pop()))
            .ok()
            .flatten()
            .unwrap_or_else(|| (Vec::with_capacity(2048), Vec::with_capacity(2048)));
        keys.clear();
        vals.clear();
        keys.resize(HEAP_ROOT, DUMMY_KEY);
        keys.resize(HEAP_ROOT + HEAP_SENTINEL_PAD, MAX_SENTINEL_KEY);
        vals.resize(HEAP_ROOT, DUMMY_VAL);
        Self { keys, vals, live_end: HEAP_ROOT }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.live_end.saturating_sub(HEAP_ROOT)
    }

    #[inline(always)]
    pub(crate) fn peek_raw(&self) -> Option<(u64, u64)> {
        if self.live_end > HEAP_ROOT {
            unsafe {
                Some((*self.keys.get_unchecked(HEAP_ROOT), *self.vals.get_unchecked(HEAP_ROOT)))
            }
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn peek(&self) -> Option<OpenEntry> {
        self.peek_raw().map(|(k, v)| unpack_open_entry(k, v))
    }

    #[cold]
    #[inline(never)]
    fn grow_for_push(&mut self) {
        let need_k = self.live_end + 1 + HEAP_SENTINEL_PAD;
        if need_k > self.keys.capacity() {
            self.keys.reserve(need_k - self.keys.len());
        }
        let need_v = self.live_end + 1;
        if need_v > self.vals.capacity() {
            self.vals.reserve(need_v - self.vals.len());
        }
    }

    #[inline(always)]
    pub(crate) fn push_parts(&mut self, f_score: i32, g_score: i32, node_idx: u32, counter: u32) {
        let key = pack_open_key(f_score, counter);
        let val = pack_open_val(node_idx, g_score);
        let end = self.live_end;
        let new_klen = end + 1 + HEAP_SENTINEL_PAD;
        let new_vlen = end + 1;
        if new_klen > self.keys.capacity() || new_vlen > self.vals.capacity() {
            self.grow_for_push();
        }
        unsafe {
            let kptr = self.keys.as_mut_ptr();
            let vptr = self.vals.as_mut_ptr();
            *kptr.add(end + HEAP_SENTINEL_PAD) = MAX_SENTINEL_KEY;
            let mut idx = end;
            while idx > HEAP_ROOT {
                let parent = (idx >> 3) + 6;
                let p_key = *kptr.add(parent);
                if key < p_key {
                    *kptr.add(idx) = p_key;
                    *vptr.add(idx) = *vptr.add(parent);
                    idx = parent;
                } else {
                    break;
                }
            }
            *kptr.add(idx) = key;
            *vptr.add(idx) = val;
            // Codex H1: commit both vector lengths strictly AFTER every newly
            // exposed slot (including `vals[end]` and `keys[end + 7]`) is initialized.
            self.keys.set_len(new_klen);
            self.vals.set_len(new_vlen);
        }
        self.live_end = new_vlen;
    }

    #[inline]
    pub(crate) fn push(&mut self, item: OpenEntry) {
        self.push_parts(item.f_score, item.g_score, item.node_idx, item.counter);
    }

    /// Remove the root entry without unpacking it (for callers that already
    /// read it via `peek_raw()` / `peek()`).
    #[inline]
    pub(crate) fn pop_discard(&mut self) {
        let n = self.live_end;
        if n <= HEAP_ROOT {
            return;
        }
        let rem = n - 1;
        self.live_end = rem;
        let kptr = self.keys.as_mut_ptr();
        let vptr = self.vals.as_mut_ptr();
        let (last_key, last_val) = unsafe {
            let lk = *kptr.add(rem);
            let lv = *vptr.add(rem);
            // Overwrite vacated key slot with sentinel so `[rem..rem+7]` stays padded.
            *kptr.add(rem) = MAX_SENTINEL_KEY;
            self.keys.set_len(rem + HEAP_SENTINEL_PAD);
            self.vals.set_len(rem);
            (lk, lv)
        };
        if rem > HEAP_ROOT {
            let mut idx = HEAP_ROOT;
            // Phase 1 (Floyd bottom-up): single 64B cache-line 8-way min tournament
            // over `keys`, copying only the single winning `vals` slot per level.
            loop {
                let c0 = (idx - 6) << 3;
                if c0 >= rem {
                    break;
                }
                unsafe {
                    let kbase = kptr.add(c0);
                    let k0 = *kbase;
                    let k1 = *kbase.add(1);
                    let k2 = *kbase.add(2);
                    let k3 = *kbase.add(3);
                    let k4 = *kbase.add(4);
                    let k5 = *kbase.add(5);
                    let k6 = *kbase.add(6);
                    let k7 = *kbase.add(7);
                    let (a0, ka0) = if k1 < k0 { (1usize, k1) } else { (0usize, k0) };
                    let (a1, ka1) = if k3 < k2 { (3usize, k3) } else { (2usize, k2) };
                    let (a2, ka2) = if k5 < k4 { (5usize, k5) } else { (4usize, k4) };
                    let (a3, ka3) = if k7 < k6 { (7usize, k7) } else { (6usize, k6) };
                    let (b0, kb0) = if ka1 < ka0 { (a1, ka1) } else { (a0, ka0) };
                    let (b1, kb1) = if ka3 < ka2 { (a3, ka3) } else { (a2, ka2) };
                    let (best_off, best_key) = if kb1 < kb0 { (b1, kb1) } else { (b0, kb0) };
                    *kptr.add(idx) = best_key;
                    *vptr.add(idx) = *vptr.add(c0 + best_off);
                    idx = c0 + best_off;
                }
            }
            // Phase 2: sift `last` up from leaf `idx` (avg ~0.14 steps on 8-ary heap).
            // Use `<=` so identical packed keys place `last` above equal-key children.
            while idx > HEAP_ROOT {
                let parent = (idx >> 3) + 6;
                let p_key = unsafe { *kptr.add(parent) };
                if last_key <= p_key {
                    unsafe {
                        *kptr.add(idx) = p_key;
                        *vptr.add(idx) = *vptr.add(parent);
                    }
                    idx = parent;
                } else {
                    break;
                }
            }
            unsafe {
                *kptr.add(idx) = last_key;
                *vptr.add(idx) = last_val;
            }
        }
    }

    #[inline]
    pub(crate) fn pop(&mut self) -> Option<OpenEntry> {
        let (k, v) = self.peek_raw()?;
        self.pop_discard();
        Some(unpack_open_entry(k, v))
    }
}

impl Drop for QuaternaryHeap {
    fn drop(&mut self) {
        let cap = self.keys.capacity().max(self.vals.capacity());
        if cap > 0 && cap <= HEAP_POOL_MAX_TOTAL_CAP {
            let mut kv = std::mem::take(&mut self.keys);
            let mut vv = std::mem::take(&mut self.vals);
            kv.clear();
            vv.clear();
            let _ = HEAP_VEC_POOL.try_with(|pool| {
                if let Ok(mut p) = pool.try_borrow_mut() {
                    let total_cap: usize = p.iter().map(|(k, v)| k.capacity().max(v.capacity())).sum();
                    if p.len() < 4 && total_cap.saturating_add(cap) <= HEAP_POOL_MAX_TOTAL_CAP {
                        p.push((kv, vv));
                    }
                }
            });
        }
    }
}

/// Direction octant 0-7 for a unit step (soft-knobs N5: angle-proportional
/// turn cost -- octant delta * 45 degrees is the turn angle).
#[inline]
fn octant_index(dx: i32, dy: i32) -> i32 {
    match (dx.signum(), dy.signum()) {
        (1, 0) => 0,
        (1, 1) => 1,
        (0, 1) => 2,
        (-1, 1) => 3,
        (-1, 0) => 4,
        (-1, -1) => 5,
        (0, -1) => 6,
        (1, -1) => 7,
        _ => 0,
    }
}

const DIR_MASK3X3_BIT: [u8; 8] = [5, 2, 1, 0, 3, 6, 7, 8];

/// Wave 82B: Compile-time 512-byte LUT mapping a 9-bit `hoist_blocked_3x3` mask
/// directly to an 8-bit `DIRECTIONS` blocked bitmask in 1 cycle (replaces the
/// per-pop 8-iteration `blocked_dirs` loop).
const MASK3X3_TO_DIRS: [u8; 512] = {
    let mut tbl = [0u8; 512];
    let mut m = 0usize;
    while m < 512 {
        let mut bd = 0u8;
        let mut i = 0usize;
        while i < 8 {
            if (m & (1usize << DIR_MASK3X3_BIT[i])) != 0 {
                bd |= 1u8 << i;
            }
            i += 1;
        }
        tbl[m] = bd;
        m += 1;
    }
    tbl
};

/// Wave 70: 9-byte LUT mapping `(dx + 1) * 3 + (dy + 1)` for `dx, dy in {-1, 0, 1}`
/// directly to `prev_oct` (0..7 or 8 for zero/via delta), using wrapping arithmetic
/// so `i32::MIN`/`i32::MAX` safely fall back to `octant_index`.
const DIR_TO_OCT: [u8; 9] = [5, 4, 3, 6, 8, 2, 7, 0, 1];

#[inline(always)]
fn prev_oct_from_delta(pdx: i32, pdy: i32) -> usize {
    let ux = pdx.wrapping_add(1) as u32;
    let uy = pdy.wrapping_add(1) as u32;
    if ux <= 2 && uy <= 2 {
        DIR_TO_OCT[(ux * 3 + uy) as usize] as usize
    } else {
        octant_index(pdx, pdy) as usize
    }
}

/// S1-B (issue #384): tiled flat-array node store. Replaces the per-node
/// FxHashMap<u64, NodeState> (S1-A) with 64x64-cell tiles per layer: a node
/// lookup is one SMALL hashmap probe per tile plus direct array indexing, and
/// the per-node record is 12 bytes (g: i32, parent: u32 node index with the
/// S1-A closed bit folded into bit 31, steps: i32). Node index = tile index *
/// 4096 + slot, so a u32 addresses ~524k tiles (~2.1G cells) -- far beyond any
/// search. The store is fresh per search; memory scales with the explored
/// area (12B/node vs ~40-50B/node hashed) and is dropped when the call ends.
const TILE_BITS: i32 = 6;
const TILE_SIZE: i32 = 1 << TILE_BITS; // 64
const TILE_MASK: i32 = TILE_SIZE - 1;
const TILE_CELLS: u32 = (TILE_SIZE * TILE_SIZE) as u32; // 4096

/// Closed flag lives in bit 31 of NodeSlot.parent (S1-A fold, now on the u32).
const CLOSED_BIT32: u32 = 1 << 31;
const PARENT_MASK32: u32 = !CLOSED_BIT32;
/// Sentinel parent for source / unvisited nodes; max value inside PARENT_MASK32.
const NO_PARENT32: u32 = PARENT_MASK32;

#[derive(Clone, Copy)]
struct NodeSlot {
    g: i32,      // i32::MAX = unvisited
    parent: u32, // bit 31 = closed; low 31 bits = parent node index or NO_PARENT32
    steps: i32,
}

const EMPTY_SLOT: NodeSlot = NodeSlot { g: i32::MAX, parent: NO_PARENT32, steps: 0 };

const NO_LAST_VIA: (i32, i32) = (i32::MIN, i32::MIN);

struct Tile {
    base_x: i32, // cell coords of slot (0, 0)
    base_y: i32,
    layer: u8,
    slots: Box<[NodeSlot]>, // TILE_CELLS
    /// Optional per-node last non-free via coordinates; allocated ONLY when
    /// `via_min_span_cells > 0 && via_short_dip_penalty > 0` (0 bytes otherwise).
    last_via: Box<[(i32, i32)]>,
}

/// Per-search node store. Semantics identical to the previous NodeMap:
/// g()==MAX means unvisited, parent()==None means source-or-unvisited, the
/// closed bit is only ever set on popped nodes and never relaxed away
/// (call sites gate every relax on !closed).
pub(crate) struct NodeStore {
    tiles: Vec<Tile>,
    index: FxHashMap<u64, u32>, // tile key -> index into tiles
    closed_count: u32,
    track_last_via: bool,
    /// 1-entry last-tile cache for `ensure_index` / `g_closed_at` / `find_g_idx`.
    last_key: u64,
    last_tile: u32,
    /// Per-(tx, ty) 8-layer tile column cache: eliminates 7x FxHashMap probes
    /// on every via fan-out in 4L/8L searches while tile indices are append-only.
    col_tx: i32,
    col_ty: i32,
    col_tiles: [u32; 8],
}

const TILE_SLOTS_POOL_MAX: usize = 256; // 256 * 48KB = 12 MB max per thread
const TILE_LV_POOL_MAX: usize = 128;    // 128 * 32KB = 4 MB max per thread
const TILE_VEC_POOL_MAX_CAP: usize = 2048;
const TILE_INDEX_POOL_MAX_CAP: usize = 4096;

struct NodeScratchPool {
    slots: Vec<Box<[NodeSlot]>>,
    last_via: Vec<Box<[(i32, i32)]>>,
    tiles_vecs: Vec<Vec<Tile>>,
    index_maps: Vec<FxHashMap<u64, u32>>,
}

impl NodeScratchPool {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            last_via: Vec::new(),
            tiles_vecs: Vec::new(),
            index_maps: Vec::new(),
        }
    }
}

std::thread_local! {
    static NODE_SCRATCH_POOL: std::cell::RefCell<NodeScratchPool> =
        const { std::cell::RefCell::new(NodeScratchPool::new()) };
}

/// Drop thread-local A* heap and tile scratch pools at phase/reconcile boundaries (GitHub #42/#45).
pub(crate) fn clear_router_tls_caches() {
    let _ = HEAP_VEC_POOL.try_with(|pool| {
        if let Ok(mut p) = pool.try_borrow_mut() {
            *p = Vec::new();
        }
    });
    let _ = NODE_SCRATCH_POOL.try_with(|pool| {
        if let Ok(mut p) = pool.try_borrow_mut() {
            *p = NodeScratchPool::new();
        }
    });
}

impl Drop for NodeStore {
    fn drop(&mut self) {
        let mut tiles = std::mem::take(&mut self.tiles);
        let mut index = std::mem::take(&mut self.index);
        let _ = NODE_SCRATCH_POOL.try_with(|pool| {
            if let Ok(mut p) = pool.try_borrow_mut() {
                for t in tiles.drain(..) {
                    if t.slots.len() == TILE_CELLS as usize && p.slots.len() < TILE_SLOTS_POOL_MAX {
                        p.slots.push(t.slots);
                    }
                    if t.last_via.len() == TILE_CELLS as usize && p.last_via.len() < TILE_LV_POOL_MAX {
                        p.last_via.push(t.last_via);
                    }
                }
                if tiles.capacity() > 0 && tiles.capacity() <= TILE_VEC_POOL_MAX_CAP && p.tiles_vecs.len() < 4 {
                    p.tiles_vecs.push(tiles);
                }
                if index.capacity() > 0 && index.capacity() <= TILE_INDEX_POOL_MAX_CAP && p.index_maps.len() < 4 {
                    index.clear();
                    p.index_maps.push(index);
                }
            }
        });
    }
}

impl NodeStore {
    fn alloc_slots() -> Box<[NodeSlot]> {
        let reused = NODE_SCRATCH_POOL
            .try_with(|pool| pool.try_borrow_mut().ok().and_then(|mut p| p.slots.pop()))
            .ok()
            .flatten();
        match reused {
            Some(mut b) => {
                b.fill(EMPTY_SLOT);
                b
            }
            None => vec![EMPTY_SLOT; TILE_CELLS as usize].into_boxed_slice(),
        }
    }

    fn alloc_last_via(track_last_via: bool) -> Box<[(i32, i32)]> {
        if !track_last_via {
            return Vec::new().into_boxed_slice();
        }
        let reused = NODE_SCRATCH_POOL
            .try_with(|pool| pool.try_borrow_mut().ok().and_then(|mut p| p.last_via.pop()))
            .ok()
            .flatten();
        match reused {
            Some(mut b) => {
                b.fill(NO_LAST_VIA);
                b
            }
            None => vec![NO_LAST_VIA; TILE_CELLS as usize].into_boxed_slice(),
        }
    }

    fn new(track_last_via: bool) -> Self {
        let (tiles, index) = NODE_SCRATCH_POOL
            .try_with(|pool| {
                if let Ok(mut p) = pool.try_borrow_mut() {
                    let mut tv = p.tiles_vecs.pop().unwrap_or_default();
                    tv.clear();
                    let mut im = p.index_maps.pop().unwrap_or_default();
                    im.clear();
                    (tv, im)
                } else {
                    (Vec::new(), FxHashMap::default())
                }
            })
            .unwrap_or_else(|_| (Vec::new(), FxHashMap::default()));
        Self {
            tiles,
            index,
            closed_count: 0,
            track_last_via,
            last_key: u64::MAX,
            last_tile: u32::MAX,
            col_tx: i32::MIN,
            col_ty: i32::MIN,
            col_tiles: [u32::MAX; 8],
        }
    }

    /// Tile hash key: the tile coordinates reuse GridState's 20/20/8 packing
    /// (tile coords are cell coords >> 6, so they always fit).
    #[inline]
    fn tile_key(gx: i32, gy: i32, layer: u8) -> u64 {
        GridState::new(gx >> TILE_BITS, gy >> TILE_BITS, layer).as_key()
    }

    /// Slot within a tile (arithmetic shift + mask handle negatives: floor
    /// division semantics match between >> and &).
    #[inline]
    fn slot_of(gx: i32, gy: i32) -> u32 {
        (((gy & TILE_MASK) << TILE_BITS) | (gx & TILE_MASK)) as u32
    }

    /// Populate the 8-layer column tile cache for tile `(tx, ty)` once when
    /// moving into a new 64x64 tile; subsequent via fan-outs at any of the
    /// 4,096 cells in `(tx, ty)` read/write `col_tiles[l]` with zero hashing.
    #[inline(always)]
    fn prepare_col(&mut self, tx: i32, ty: i32, num_layers: usize) {
        if tx != self.col_tx || ty != self.col_ty {
            self.prepare_col_slow(tx, ty, num_layers);
        }
    }

    #[cold]
    #[inline(never)]
    fn prepare_col_slow(&mut self, tx: i32, ty: i32, num_layers: usize) {
        self.col_tx = tx;
        self.col_ty = ty;
        let lim = num_layers.min(8);
        for l in 0..lim {
            let k = GridState::new(tx, ty, l as u8).as_key();
            self.col_tiles[l] = self.index.get(&k).copied().unwrap_or(u32::MAX);
        }
        for l in lim..8 {
            self.col_tiles[l] = u32::MAX;
        }
    }

    /// Fast `(g, closed)` read for a layer in the currently prepared `(col_tx, col_ty)` column
    /// using the already-decoded in-tile `slot_idx = (current_idx & 4095) as usize` (Wave 76C).
    #[inline(always)]
    fn g_closed_in_col_slot(&self, slot_idx: usize, gx: i32, gy: i32, layer: u8) -> (i32, bool) {
        let lu = layer as usize;
        if lu < 8 {
            let t = self.col_tiles[lu];
            if t != u32::MAX {
                debug_assert_eq!(slot_idx, Self::slot_of(gx, gy) as usize);
                debug_assert!((t as usize) < self.tiles.len() && slot_idx < TILE_CELLS as usize);
                let s = unsafe { self.tiles.get_unchecked(t as usize).slots.get_unchecked(slot_idx) };
                return (s.g, s.parent & CLOSED_BIT32 != 0);
            }
            return (i32::MAX, false);
        }
        self.g_closed_at(gx, gy, layer)
    }

    /// Fast relax for a layer in the currently prepared `(col_tx, col_ty)` column
    /// using the already-decoded in-tile `slot_idx = (current_idx & 4095) as usize` (Wave 76C).
    #[inline(always)]
    fn relax_in_col_slot(&mut self, slot_idx: usize, gx: i32, gy: i32, layer: u8, g: i32, parent_idx: u32, steps: i32) -> u32 {
        let lu = layer as usize;
        if lu < 8 {
            let t = self.col_tiles[lu];
            if t != u32::MAX {
                debug_assert_eq!(slot_idx, Self::slot_of(gx, gy) as usize);
                debug_assert!((t as usize) < self.tiles.len() && slot_idx < TILE_CELLS as usize);
                let s = unsafe { self.tiles.get_unchecked_mut(t as usize).slots.get_unchecked_mut(slot_idx) };
                s.g = g;
                s.parent = parent_idx;
                s.steps = steps;
                return (t << 12) | (slot_idx as u32);
            }
            let idx = self.relax(gx, gy, layer, g, parent_idx, steps);
            self.col_tiles[lu] = idx >> 12;
            return idx;
        }
        self.relax(gx, gy, layer, g, parent_idx, steps)
    }

    /// Node index for a position, allocating (and default-filling) its tile on
    /// first touch.
    #[inline]
    fn ensure_index(&mut self, gx: i32, gy: i32, layer: u8) -> u32 {
        let tx = gx >> TILE_BITS;
        let ty = gy >> TILE_BITS;
        let key = GridState::new(tx, ty, layer).as_key();
        let tile_idx = if key == self.last_key && self.last_tile != u32::MAX {
            self.last_tile
        } else {
            let t = match self.index.get(&key) {
                Some(&t) => t,
                None => {
                    let t = self.tiles.len() as u32;
                    self.tiles.push(Tile {
                        base_x: tx << TILE_BITS,
                        base_y: ty << TILE_BITS,
                        layer,
                        slots: Self::alloc_slots(),
                        last_via: Self::alloc_last_via(self.track_last_via),
                    });
                    self.index.insert(key, t);
                    if (layer as usize) < 8 && tx == self.col_tx && ty == self.col_ty {
                        self.col_tiles[layer as usize] = t;
                    }
                    t
                }
            };
            self.last_key = key;
            self.last_tile = t;
            t
        };
        (tile_idx << 12) | Self::slot_of(gx, gy)
    }

    /// Fast in-tile `(g, closed)` read when `(gx, gy)` is known to reside in `tile_idx`.
    #[inline]
    fn g_closed_in_tile(&self, tile_idx: usize, gx: i32, gy: i32) -> (i32, bool) {
        let s = &self.tiles[tile_idx].slots[Self::slot_of(gx, gy) as usize];
        (s.g, s.parent & CLOSED_BIT32 != 0)
    }

    /// (g, closed) at a position; (i32::MAX, false) when unvisited. The one
    /// combined read the neighbor loops need (old: closed.contains + g_costs.get).
    #[inline]
    fn g_closed_at(&self, gx: i32, gy: i32, layer: u8) -> (i32, bool) {
        let key = Self::tile_key(gx, gy, layer);
        let t = if key == self.last_key && self.last_tile != u32::MAX {
            self.last_tile
        } else {
            match self.index.get(&key) {
                Some(&t) => t,
                None => return (i32::MAX, false),
            }
        };
        let s = &self.tiles[t as usize].slots[Self::slot_of(gx, gy) as usize];
        (s.g, s.parent & CLOSED_BIT32 != 0)
    }

    /// Look up `(g, node_idx)` if `(gx, gy, layer)` has been reached (g < i32::MAX).
    #[inline]
    fn find_g_idx(&self, gx: i32, gy: i32, layer: u8) -> Option<(i32, u32)> {
        let key = Self::tile_key(gx, gy, layer);
        let t = if key == self.last_key && self.last_tile != u32::MAX {
            self.last_tile
        } else {
            *self.index.get(&key)?
        };
        let slot = Self::slot_of(gx, gy);
        let g = self.tiles[t as usize].slots[slot as usize].g;
        if g != i32::MAX {
            Some((g, (t << 12) | slot))
        } else {
            None
        }
    }

    #[inline]
    fn slot(&self, idx: u32) -> &NodeSlot {
        &self.tiles[(idx >> 12) as usize].slots[(idx & 4095) as usize]
    }

    #[inline]
    fn slot_mut(&mut self, idx: u32) -> &mut NodeSlot {
        &mut self.tiles[(idx >> 12) as usize].slots[(idx & 4095) as usize]
    }

    #[inline]
    fn last_via_of(&self, idx: u32) -> (i32, i32) {
        if !self.track_last_via {
            return NO_LAST_VIA;
        }
        self.tiles[(idx >> 12) as usize].last_via[(idx & 4095) as usize]
    }

    #[inline]
    fn set_last_via(&mut self, idx: u32, pos: (i32, i32)) {
        if self.track_last_via {
            self.tiles[(idx >> 12) as usize].last_via[(idx & 4095) as usize] = pos;
        }
    }

    /// Cell coordinates of a node index (path reconstruction / parent walks).
    #[inline]
    fn coords(&self, idx: u32) -> (i32, i32, u8) {
        let tile = &self.tiles[(idx >> 12) as usize];
        let s = (idx & 4095) as i32;
        (tile.base_x + (s & TILE_MASK), tile.base_y + (s >> TILE_BITS), tile.layer)
    }

    /// The node's parent index, or None for a source / unvisited node.
    #[inline]
    fn parent(&self, idx: u32) -> Option<u32> {
        let p = self.slot(idx).parent & PARENT_MASK32;
        if p != NO_PARENT32 { Some(p) } else { None }
    }

    #[inline]
    fn steps_of(&self, idx: u32) -> i32 {
        self.slot(idx).steps
    }

    #[inline]
    fn is_closed(&self, idx: u32) -> bool {
        self.slot(idx).parent & CLOSED_BIT32 != 0
    }

    /// Wave 70: Read `(is_closed, gx, gy, layer)` in one tile lookup.
    #[inline(always)]
    fn is_closed_and_coords(&self, idx: u32) -> (bool, i32, i32, u8) {
        let tile = unsafe { self.tiles.get_unchecked((idx >> 12) as usize) };
        let pos = (idx & 4095) as usize;
        let closed = unsafe { tile.slots.get_unchecked(pos) }.parent & CLOSED_BIT32 != 0;
        let s = pos as i32;
        (closed, tile.base_x + (s & TILE_MASK), tile.base_y + (s >> TILE_BITS), tile.layer)
    }

    /// Wave 76C: Single-lookup check for `step()`: returns `None` immediately on
    /// closed stale duplicates without computing coordinates, or
    /// `Some((raw_parent, steps, gx, gy, layer))` for live nodes.
    #[inline(always)]
    fn peek_slot_if_open(&self, idx: u32) -> Option<(u32, i32, i32, i32, u8)> {
        let tile = unsafe { self.tiles.get_unchecked((idx >> 12) as usize) };
        let pos = (idx & 4095) as usize;
        let slot = unsafe { tile.slots.get_unchecked(pos) };
        if slot.parent & CLOSED_BIT32 != 0 {
            return None;
        }
        let s = pos as i32;
        Some((slot.parent, slot.steps, tile.base_x + (s & TILE_MASK), tile.base_y + (s >> TILE_BITS), tile.layer))
    }

    #[inline(always)]
    fn is_closed_unchecked(&self, idx: u32) -> bool {
        let tile = unsafe { self.tiles.get_unchecked((idx >> 12) as usize) };
        let pos = (idx & 4095) as usize;
        unsafe { tile.slots.get_unchecked(pos) }.parent & CLOSED_BIT32 != 0
    }

    /// Wave 71A: Mark `idx` closed and return `last_via` (only loaded when `track_last_via`).
    #[inline(always)]
    fn mark_closed_and_last_via(&mut self, idx: u32) -> (i32, i32) {
        let tile = unsafe { self.tiles.get_unchecked_mut((idx >> 12) as usize) };
        let pos = (idx & 4095) as usize;
        unsafe { tile.slots.get_unchecked_mut(pos) }.parent |= CLOSED_BIT32;
        self.closed_count += 1;
        if self.track_last_via {
            unsafe { *tile.last_via.get_unchecked(pos) }
        } else {
            NO_LAST_VIA
        }
    }

    /// Matches the old `closed.insert(key)`; count kept for RouteStats.
    #[inline]
    #[allow(dead_code)]
    fn set_closed(&mut self, idx: u32) {
        self.slot_mut(idx).parent |= CLOSED_BIT32;
        self.closed_count += 1;
    }

    /// Wave 43: Close `idx` and read `(parent, steps, last_via)` in one tile lookup.
    #[inline]
    fn close_and_read(&mut self, idx: u32) -> (Option<u32>, i32, (i32, i32)) {
        let tile = &mut self.tiles[(idx >> 12) as usize];
        let pos = (idx & 4095) as usize;
        let slot = &mut tile.slots[pos];
        let raw_p = slot.parent & PARENT_MASK32;
        slot.parent |= CLOSED_BIT32;
        let steps = slot.steps;
        let last_via = if self.track_last_via {
            tile.last_via[pos]
        } else {
            NO_LAST_VIA
        };
        self.closed_count += 1;
        let parent = if raw_p != NO_PARENT32 { Some(raw_p) } else { None };
        (parent, steps, last_via)
    }

    #[inline]
    pub(crate) fn closed_len(&self) -> u32 {
        self.closed_count
    }

    /// Source cell: g set, steps=0, no parent. Returns allocated node_idx.
    #[inline]
    fn set_source(&mut self, gx: i32, gy: i32, layer: u8, g: i32) -> u32 {
        let idx = self.ensure_index(gx, gy, layer);
        *self.slot_mut(idx) = NodeSlot { g, parent: NO_PARENT32, steps: 0 };
        self.set_last_via(idx, NO_LAST_VIA);
        idx
    }

    /// Fast in-tile relax when `(gx, gy)` is known to reside in `tile_idx`.
    #[inline]
    fn relax_in_tile(&mut self, tile_idx: usize, gx: i32, gy: i32, g: i32, parent_idx: u32, steps: i32) -> u32 {
        let slot = Self::slot_of(gx, gy);
        self.tiles[tile_idx].slots[slot as usize] = NodeSlot { g, parent: parent_idx, steps };
        ((tile_idx as u32) << 12) | slot
    }

    /// Relax a node: g + parent + steps written together. Never called on a
    /// closed node (call sites check the closed flag first). Returns node_idx.
    #[inline]
    fn relax(&mut self, gx: i32, gy: i32, layer: u8, g: i32, parent_idx: u32, steps: i32) -> u32 {
        let idx = self.ensure_index(gx, gy, layer);
        *self.slot_mut(idx) = NodeSlot { g, parent: parent_idx, steps };
        idx
    }

    /// Reconstruct the path by following parent indices back to the source
    /// (whose parent is NO_PARENT32 -> None -> loop terminates).
    pub(crate) fn reconstruct_path(&self, goal_idx: u32) -> Vec<(i32, i32, u8)> {
        let mut path = Vec::new();
        let mut idx = goal_idx;
        loop {
            path.push(self.coords(idx));
            match self.parent(idx) {
                Some(parent_idx) => idx = parent_idx,
                None => break,
            }
        }
        path.reverse();
        path
    }
}


/// Outcome of one GridSearch step (one open-set pop).
pub(crate) enum SearchStep {
    /// A node was expanded normally.
    Progress,
    /// The pop was a duplicate (already closed) or a target reached from a
    /// rejected arrival direction; nothing was expanded.
    Skipped,
    /// A target was reached: (goal node index, final g).
    Found(u32, i32),
    /// The iteration budget is exhausted (the popped entry is discarded,
    /// matching the historical pop-then-check loop shape).
    IterationCap,
    /// The open set ran dry.
    Exhausted,
}

/// Wide-track search margin (issue #156): the extra half-width, in FRACTIONAL
/// grid cells, that the swept-capsule check reserves beyond what the obstacle
/// map already stamped. Accepted from Python as a scalar (int/float, uniform
/// across layers -- power nets) or a per-layer list of floats (impedance
/// routing, where the layer stackup gives each layer its own width).
#[derive(FromPyObject, Clone)]
pub enum TrackMarginArg {
    Scalar(f64),
    PerLayer(Vec<f64>),
}

impl TrackMarginArg {
    /// Margin (grid cells) to reserve on `layer`. A per-layer list that is
    /// shorter than the layer count yields 0.0 for the missing layers.
    #[inline]
    pub(crate) fn at(&self, layer: usize) -> f64 {
        match self {
            TrackMarginArg::Scalar(m) => *m,
            TrackMarginArg::PerLayer(v) => v.get(layer).copied().unwrap_or(0.0),
        }
    }
}

/// Per-search options (route_multi's optional arguments, pre-normalized).
pub(crate) struct SearchOptions {
    collinear_vias: bool,
    via_exclusion_radius: i32,
    /// #568: which via-legality rung the search uses (0 = configured via,
    /// >=1 = small fab via when the map is populated). Set per search by
    /// the Python escalation retry; default 0 keeps baseline behaviour.
    pub via_rung: usize,
    norm_start_dir: Option<(i32, i32)>,
    norm_end_dir: Option<(f64, f64)>,
    direction_steps: i32,
    track_margin: TrackMarginArg,
    /// Pro-PCB primitive 1: soft short-dip via penalty when placing a 2nd via
    /// within `< via_min_span_cells` Euclidean grid cells of the prior via.
    via_min_span_cells: i32,
    via_short_dip_penalty: i32,
    /// Pro-PCB primitive 2: two-zone endpoint-only necking. When `neck_margin >= 0.0`
    /// and `neck_radius_cells > 0`, moves within `neck_radius_cells` of endpoint
    /// anchors use `min(track_margin, neck_margin)` while trunk interiors keep
    /// full `track_margin`.
    neck_margin: f64,
    neck_radius_cells: i32,
    /// Pro-PCB primitive 3: when > 0, `start_direction` and `end_direction`
    /// apply soft cost penalties instead of hard-blocking tight pad escapes.
    direction_soft_penalty: i32,
}

impl SearchOptions {
    fn reachability_margins(&self, num_layers: usize, neck: &NeckZone) -> Vec<f64> {
        (0..num_layers.min(64))
            .map(|l| {
                let r = self.track_margin.at(l);
                if !(r > 0.0) {
                    0.0
                } else if !r.is_finite() || r > 32.0 {
                    r
                } else if neck.active {
                    0.0
                } else {
                    r
                }
            })
            .collect()
    }

    pub(crate) fn new(
        collinear_vias: bool,
        via_exclusion_radius: i32,
        start_direction: Option<(i32, i32)>,
        end_direction: Option<(f64, f64)>,
        direction_steps: i32,
        track_margin: TrackMarginArg,
    ) -> Self {
        // Normalize start direction if provided (ignore zero-length vector)
        let norm_start_dir = start_direction.and_then(|(dx, dy)| {
            let sx = dx.signum();
            let sy = dy.signum();
            if sx == 0 && sy == 0 { None } else { Some((sx, sy)) }
        });
        // Normalize end direction if provided (direction we want to arrive FROM);
        // ignore zero-length / non-finite vectors so soft-direction mode never penalizes them.
        let norm_end_dir = end_direction.and_then(|(dx, dy)| {
            let len = dx.hypot(dy);
            if len > 0.0 && len.is_finite() { Some((dx / len, dy / len)) } else { None }
        });
        Self {
            collinear_vias,
            via_exclusion_radius,
            via_rung: 0,
            norm_start_dir,
            norm_end_dir,
            direction_steps,
            track_margin,
            via_min_span_cells: 0,
            via_short_dip_penalty: 0,
            neck_margin: -1.0,
            neck_radius_cells: 0,
            direction_soft_penalty: 0,
        }
    }
}

/// Endpoint neck-zone membership helper for two-zone wide-track routing.
struct NeckZone {
    active: bool,
    radius_sq: i64,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    anchors: Vec<(i32, i32)>,
}

impl NeckZone {
    fn build(
        sources: &[(i32, i32, u8)],
        targets: &[(i32, i32, u8)],
        neck_margin: f64,
        neck_radius_cells: i32,
        explicit_anchors: Option<Vec<(i32, i32)>>,
    ) -> Self {
        if !(neck_margin >= 0.0) || neck_radius_cells <= 0 {
            return Self {
                active: false,
                radius_sq: 0,
                min_x: 0, max_x: -1, min_y: 0, max_y: -1,
                anchors: Vec::new(),
            };
        }
        let anchors: Vec<(i32, i32)> = if let Some(v) = explicit_anchors {
            let mut uniq: FxHashSet<(i32, i32)> = FxHashSet::default();
            v.into_iter().filter(|p| uniq.insert(*p)).collect()
        } else {
            let mut s_set: FxHashSet<(i32, i32)> = FxHashSet::default();
            let mut src_xy: Vec<(i32, i32)> = Vec::new();
            for &(x, y, _) in sources {
                if s_set.insert((x, y)) { src_xy.push((x, y)); }
            }
            let mut t_set: FxHashSet<(i32, i32)> = FxHashSet::default();
            let mut tgt_xy: Vec<(i32, i32)> = Vec::new();
            for &(x, y, _) in targets {
                if t_set.insert((x, y)) { tgt_xy.push((x, y)); }
            }
            // On multipoint tap edges (hundreds of trunk cells on one side, 1 pad
            // on the other), neck ONLY around the pad side so the trunk stays full width.
            if src_xy.len() > 64 && tgt_xy.len() <= 32 {
                tgt_xy
            } else if tgt_xy.len() > 64 && src_xy.len() <= 32 {
                src_xy
            } else {
                for p in tgt_xy {
                    if s_set.insert(p) { src_xy.push(p); }
                }
                src_xy
            }
        };
        if anchors.is_empty() {
            return Self {
                active: false,
                radius_sq: 0,
                min_x: 0, max_x: -1, min_y: 0, max_y: -1,
                anchors,
            };
        }
        let r = neck_radius_cells;
        let mut min_x = i32::MAX;
        let mut max_x = i32::MIN;
        let mut min_y = i32::MAX;
        let mut max_y = i32::MIN;
        for &(ax, ay) in &anchors {
            min_x = min_x.min(ax.saturating_sub(r));
            max_x = max_x.max(ax.saturating_add(r));
            min_y = min_y.min(ay.saturating_sub(r));
            max_y = max_y.max(ay.saturating_add(r));
        }
        Self {
            active: true,
            radius_sq: (r as i64) * (r as i64),
            min_x, max_x, min_y, max_y,
            anchors,
        }
    }

    #[inline(always)]
    fn contains(&self, gx: i32, gy: i32) -> bool {
        if !self.active {
            return false;
        }
        self.contains_slow(gx, gy)
    }

    #[cold]
    #[inline(never)]
    fn contains_slow(&self, gx: i32, gy: i32) -> bool {
        if gx < self.min_x || gx > self.max_x || gy < self.min_y || gy > self.max_y {
            return false;
        }
        for &(ax, ay) in &self.anchors {
            let dx = gx as i64 - ax as i64;
            let dy = gy as i64 - ay as i64;
            if dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy)) <= self.radius_sq {
                return true;
            }
        }
        false
    }

    #[inline]
    fn contains_either(&self, gx1: i32, gy1: i32, gx2: i32, gy2: i32) -> bool {
        if !self.active {
            return false;
        }
        self.contains(gx1, gy1) || self.contains(gx2, gy2)
    }
}

/// Check if position (nx, ny) would violate via exclusion: true if blocked
/// (too close to one of the path's own vias and not moving away from it).
/// C1: was a closure duplicated verbatim in route_multi and route_with_frontier.
fn check_via_exclusion(nx: i32, ny: i32, current_gx: i32, current_gy: i32,
                       vias: &[(i32, i32)], radius: i32) -> bool {
    if radius <= 0 {
        return false;
    }
    for &(vx, vy) in vias {
        let dist_to_neighbor = (nx - vx).abs().max((ny - vy).abs());
        let dist_to_current = (current_gx - vx).abs().max((current_gy - vy).abs());
        // If we're outside the radius, block re-entry
        if dist_to_neighbor <= radius && dist_to_current > radius {
            return true;
        }
        // If we're inside the radius, only allow moves that increase distance from
        // the via - this prevents perpendicular drift within the exclusion zone
        if dist_to_current <= radius && dist_to_neighbor <= dist_to_current {
            if dist_to_neighbor < dist_to_current {
                // Moving closer to via - block
                return true;
            }
            // Same distance - block perpendicular moves deep inside the zone
            if dist_to_neighbor == dist_to_current && dist_to_current > 0 {
                let dx_from_via = (nx - vx).abs() - (current_gx - vx).abs();
                let dy_from_via = (ny - vy).abs() - (current_gy - vy).abs();
                if (dx_from_via > 0 && dy_from_via < 0) || (dx_from_via < 0 && dy_from_via > 0) {
                    if dist_to_current <= radius / 2 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// C1 (issue #387): THE grid A* search core. route_multi and
/// route_with_frontier drive this one step() loop with different sinks, so
/// there is exactly one copy of the expansion logic (a visualizer fork had
/// drifted -- B1 in #386). step() pops and processes ONE open-set entry;
/// run-to-completion callers just loop it.
/// S3-b (#385): O(1) admissible replacement for the O(targets) exact
/// heuristic when the target list is large. Precomputed once per search from
/// the target set: the target bounding box, the set of layers any target
/// lives on (bitmask), and the count. Distance-to-box <= distance-to-any-
/// target-in-box, min-via over the layer mask, and min-path-steps to the box
/// are each a lower bound on the corresponding exact-heuristic term, so the
/// summed bbox heuristic is admissible (never overestimates true cost) --
/// unlike the S3-a Python target cap it keeps the FULL goal set intact, so it
/// can never make a routable net unreachable.
/// Tight axis-aligned target cluster box on a single layer.
#[derive(Clone, Copy)]
struct TargetBox {
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    layer: u8,
}

/// Consistent, strictly admissible multi-box spatial KD-split target heuristic
/// for `targets.len() > BBOX_HEURISTIC_MIN_TARGETS`.
///
/// Replaces the single-bbox heuristic (which collapsed to `h = 0` everywhere
/// inside a board-spanning multipoint net's bbox) AND avoids supercell-boundary
/// inconsistency: each `TargetBox` yields an octile norm distance to a convex
/// box (1-Lipschitz), and the pointwise minimum over all boxes is guaranteed
/// BOTH strictly admissible (`<= exact min_t`) AND strictly consistent
/// (`|h(p) - h(q)| <= cost(p, q)`), preserving A* optimality with a closed set.
#[derive(Clone, Copy)]
struct LayerBoxSpan {
    layer: u8,
    start: u16,
    end: u16,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
}

#[derive(Clone)]
struct MultiBoxTargetHint {
    boxes: Vec<TargetBox>,
    layer_spans: Vec<LayerBoxSpan>,
}

/// Precomputed detour-aware, NON-TELEPORTING free-via lower bound for
/// cross-layer heuristic.
///
/// For any cross-layer target/box `B` (`state.layer != B.layer`), a legal path
/// must either:
///   (a) pay a real via: `octile(state, B) + (via_cost + dest_lc - cur_lc)+`, OR
///   (b) pass through ONE single free via `v`:
///       `octile(state, v) + octile(v, B) + (dest_lc - cur_lc)+`.
///
/// Because `octile(state, v) + octile(v, B) >= octile(state, B)` by the triangle
/// inequality, this NEVER teleports between distinct free vias and NEVER collapses
/// below `octile(state, B)`!
const MAX_EXACT_FREE_VIAS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
enum FreeViaMode {
    Inactive,
    ActiveEmpty,
    ActiveExact,
}

#[derive(Clone)]
struct FreeViaHint {
    mode: FreeViaMode,
    /// Exact free-via coordinates when `len <= MAX_EXACT_FREE_VIAS` (empty if `> MAX_EXACT_FREE_VIAS`).
    points: Vec<(i32, i32)>,
    /// Row-major `[target_idx * points.len() + fv_idx]` exact `octile(v, target_or_box)`.
    fv_to_target: Vec<i64>,
}

#[inline]
fn octile_cost_pts(ax: i32, ay: i32, bx: i32, by: i32, unit_diag: i64, unit_orth: i64) -> i64 {
    let dx = (ax as i64 - bx as i64).abs();
    let dy = (ay as i64 - by as i64).abs();
    let diag = dx.min(dy);
    let orth = (dx - dy).abs();
    diag.saturating_mul(unit_diag).saturating_add(orth.saturating_mul(unit_orth))
}

#[inline]
fn octile_cost_box(gx: i32, gy: i32, min_x: i32, max_x: i32, min_y: i32, max_y: i32,
                   unit_diag: i64, unit_orth: i64) -> i64 {
    let cx = (gx as i64).clamp(min_x as i64, max_x as i64);
    let cy = (gy as i64).clamp(min_y as i64, max_y as i64);
    let dx = (gx as i64 - cx).abs();
    let dy = (gy as i64 - cy).abs();
    let diag = dx.min(dy);
    let orth = (dx - dy).abs();
    diag.saturating_mul(unit_diag).saturating_add(orth.saturating_mul(unit_orth))
}

impl FreeViaHint {
    fn empty() -> Self {
        Self {
            mode: FreeViaMode::Inactive,
            points: Vec::new(),
            fv_to_target: Vec::new(),
        }
    }

    fn build(
        free_vias: &rustc_hash::FxHashSet<u64>,
        target_states: &[GridState],
        target_hint: &TargetHint,
        min_layer_cost: i32,
    ) -> Self {
        if free_vias.is_empty() || target_states.is_empty() {
            return Self::empty();
        }
        if free_vias.len() > MAX_EXACT_FREE_VIAS {
            // Too many free vias for per-via table: keep the hint active with
            // empty `points` so cross-layer targets fall back to `base + (dest_lc - cur_lc)+`
            // (which STILL preserves full `base = octile(state, B)`, never collapsing to 0!).
            return Self {
                mode: FreeViaMode::ActiveEmpty,
                points: Vec::new(),
                fv_to_target: Vec::new(),
            };
        }
        let min_lc = min_layer_cost as i64;
        let (unit_diag, unit_orth) = if min_lc == 1000 {
            (DIAG_COST as i64, ORTHO_COST as i64)
        } else {
            (
                (DIAG_COST as i64).saturating_mul(min_lc) / 1000,
                (ORTHO_COST as i64).saturating_mul(min_lc) / 1000,
            )
        };

        let mut points: Vec<(i32, i32)> = free_vias.iter().map(|&k| crate::types::unpack_xy(k)).collect();
        points.sort_unstable();
        let nf = points.len();

        let fv_to_target = if let Some(ref mb) = target_hint.multi_box {
            let mut tbl = Vec::with_capacity(mb.boxes.len() * nf);
            for b in &mb.boxes {
                for &(vx, vy) in &points {
                    tbl.push(octile_cost_box(vx, vy, b.min_x, b.max_x, b.min_y, b.max_y, unit_diag, unit_orth));
                }
            }
            tbl
        } else {
            let mut tbl = Vec::with_capacity(target_states.len() * nf);
            for t in target_states {
                for &(vx, vy) in &points {
                    tbl.push(octile_cost_pts(vx, vy, t.gx, t.gy, unit_diag, unit_orth));
                }
            }
            tbl
        };

        Self {
            mode: FreeViaMode::ActiveExact,
            points,
            fv_to_target,
        }
    }

    /// Best same-via detour cost `min_v [ octile(state, v) + octile(v, target_idx) ]`,
    /// guaranteed `>= base` by the triangle inequality.
    #[inline]
    fn best_detour_for_target(
        &self,
        gx: i32,
        gy: i32,
        target_idx: usize,
        base: i64,
        unit_diag: i64,
        unit_orth: i64,
        d_s_cache: &mut [i64; MAX_EXACT_FREE_VIAS],
        d_s_ready: &mut bool,
    ) -> i64 {
        let nf = self.points.len();
        if nf == 0 {
            return base;
        }
        if !*d_s_ready {
            for (vi, &(vx, vy)) in self.points.iter().enumerate() {
                d_s_cache[vi] = octile_cost_pts(gx, gy, vx, vy, unit_diag, unit_orth);
            }
            *d_s_ready = true;
        }
        let row = &self.fv_to_target[target_idx * nf..(target_idx + 1) * nf];
        let mut best = i64::MAX;
        for vi in 0..nf {
            let d = d_s_cache[vi].saturating_add(row[vi]);
            if d < best {
                best = d;
                if best == base {
                    break;
                }
            }
        }
        best.max(base)
    }
}

impl MultiBoxTargetHint {
    fn build(targets: &[GridState]) -> Self {
        const MAX_TOTAL_BOXES: usize = 32;
        // Group deduplicated (gx, gy) points per layer
        let mut by_layer: FxHashMap<u8, Vec<(i32, i32)>> = FxHashMap::default();
        for t in targets {
            by_layer.entry(t.layer).or_default().push((t.gx, t.gy));
        }
        let mut layers: Vec<u8> = by_layer.keys().copied().collect();
        layers.sort_unstable();

        // Each partition is (layer, points_slice, min_x, max_x, min_y, max_y)
        let mut parts: Vec<(u8, Vec<(i32, i32)>, i32, i32, i32, i32)> = Vec::new();
        for l in layers {
            let mut pts = by_layer.remove(&l).unwrap();
            pts.sort_unstable();
            pts.dedup();
            if pts.is_empty() {
                continue;
            }
            let (mut x0, mut x1, mut y0, mut y1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
            for &(x, y) in &pts {
                x0 = x0.min(x); x1 = x1.max(x);
                y0 = y0.min(y); y1 = y1.max(y);
            }
            parts.push((l, pts, x0, x1, y0, y1));
        }

        // Iteratively split the partition with the largest spatial span until
        // we reach MAX_TOTAL_BOXES or every partition is a single point.
        while parts.len() < MAX_TOTAL_BOXES {
            let mut best_i: Option<usize> = None;
            let mut best_span: i64 = 0;
            for (i, (_, pts, x0, x1, y0, y1)) in parts.iter().enumerate() {
                if pts.len() <= 1 {
                    continue;
                }
                let span = (*x1 as i64 - *x0 as i64).max(*y1 as i64 - *y0 as i64);
                if span > best_span {
                    best_span = span;
                    best_i = Some(i);
                }
            }
            let Some(idx) = best_i else { break };
            let (l, mut pts, x0, x1, y0, y1) = parts.swap_remove(idx);
            let split_x = (x1 as i64 - x0 as i64) >= (y1 as i64 - y0 as i64);
            let mid = pts.len() / 2;
            if split_x {
                pts.select_nth_unstable_by_key(mid, |&(x, y)| (x, y));
            } else {
                pts.select_nth_unstable_by_key(mid, |&(x, y)| (y, x));
            }
            let right = pts.split_off(mid);
            for sub in [pts, right] {
                if sub.is_empty() {
                    continue;
                }
                let (mut sx0, mut sx1, mut sy0, mut sy1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
                for &(x, y) in &sub {
                    sx0 = sx0.min(x); sx1 = sx1.max(x);
                    sy0 = sy0.min(y); sy1 = sy1.max(y);
                }
                parts.push((l, sub, sx0, sx1, sy0, sy1));
            }
        }

        let boxes: Vec<TargetBox> = parts
            .into_iter()
            .map(|(layer, _, min_x, max_x, min_y, max_y)| TargetBox {
                min_x, max_x, min_y, max_y, layer,
            })
            .collect();
        Self::from_boxes(boxes)
    }

    fn from_boxes(mut boxes: Vec<TargetBox>) -> Self {
        // Deterministic ordering across runs (grouped by layer)
        boxes.sort_unstable_by_key(|b| (b.layer, b.min_x, b.min_y, b.max_x, b.max_y));
        let mut layer_spans: Vec<LayerBoxSpan> = Vec::new();
        let mut idx = 0usize;
        while idx < boxes.len() {
            let l = boxes[idx].layer;
            let start = idx;
            let (mut x0, mut x1, mut y0, mut y1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
            while idx < boxes.len() && boxes[idx].layer == l {
                let b = &boxes[idx];
                x0 = x0.min(b.min_x);
                x1 = x1.max(b.max_x);
                y0 = y0.min(b.min_y);
                y1 = y1.max(b.max_y);
                idx += 1;
            }
            layer_spans.push(LayerBoxSpan {
                layer: l,
                start: start as u16,
                end: idx as u16,
                min_x: x0,
                max_x: x1,
                min_y: y0,
                max_y: y1,
            });
        }
        Self { boxes, layer_spans }
    }

    #[inline]
    fn heuristic(
        &self,
        state: &GridState,
        unit_diag: i64,
        unit_orth: i64,
        same_init_g: i64,
        bounds_for: impl Fn(usize, u8) -> (i64, ViaBounds),
        free_via_hint: &FreeViaHint,
        proximity_heuristic_cost: i32,
    ) -> i32 {
        let mut min_h = i64::MAX;
        let gx = state.gx as i64;
        let gy = state.gy as i64;
        let prox_h = if proximity_heuristic_cost > 0 {
            proximity_heuristic_cost as i64
        } else {
            0i64
        };
        let u_diag_p = unit_diag.saturating_add(prox_h);
        let u_orth_p = unit_orth.saturating_add(prox_h);

        // Pass 1: same-layer boxes directly via layer_spans so `min_h` is tight
        // before scanning cross-layer spans.
        for sp in &self.layer_spans {
            if sp.layer != state.layer {
                continue;
            }
            let init_g = same_init_g;
            for b in &self.boxes[sp.start as usize..sp.end as usize] {
                let dx = if gx < b.min_x as i64 {
                    b.min_x as i64 - gx
                } else if gx > b.max_x as i64 {
                    gx - b.max_x as i64
                } else {
                    0
                };
                let dy = if gy < b.min_y as i64 {
                    b.min_y as i64 - gy
                } else if gy > b.max_y as i64 {
                    gy - b.max_y as i64
                } else {
                    0
                };
                let (diag, max_d) = if dx < dy { (dx, dy) } else { (dy, dx) };
                let orth = max_d - diag;
                let h = init_g
                    .saturating_add(diag.saturating_mul(u_diag_p))
                    .saturating_add(orth.saturating_mul(u_orth_p));
                if h < min_h {
                    min_h = h;
                }
            }
            break;
        }

        // Fast Pass 2 when ActiveExact free-via detour table is NOT active (99%+
        // of calls): avoids zero-initializing d_s_cache[MAX_EXACT_FREE_VIAS] on
        // the stack and fuses prox_h into (u_diag_p, u_orth_p).
        if free_via_hint.mode != FreeViaMode::ActiveExact {
            for (i, sp) in self.layer_spans.iter().enumerate() {
                if sp.layer == state.layer {
                    continue;
                }
                let (init_g, bounds) = bounds_for(i, sp.layer);
                let vh = match free_via_hint.mode {
                    FreeViaMode::Inactive => bounds.paid,
                    FreeViaMode::ActiveEmpty => bounds.free,
                    FreeViaMode::ActiveExact => unreachable!(),
                };
                let base_off = init_g.saturating_add(vh);
                let ldx = if gx < sp.min_x as i64 {
                    sp.min_x as i64 - gx
                } else if gx > sp.max_x as i64 {
                    gx - sp.max_x as i64
                } else {
                    0
                };
                let ldy = if gy < sp.min_y as i64 {
                    sp.min_y as i64 - gy
                } else if gy > sp.max_y as i64 {
                    gy - sp.max_y as i64
                } else {
                    0
                };
                let (ldiag, lmax) = if ldx < ldy { (ldx, ldy) } else { (ldy, ldx) };
                let lorth = lmax - ldiag;
                if base_off
                    .saturating_add(ldiag.saturating_mul(u_diag_p))
                    .saturating_add(lorth.saturating_mul(u_orth_p))
                    >= min_h
                {
                    continue;
                }
                for b in &self.boxes[sp.start as usize..sp.end as usize] {
                    let dx = if gx < b.min_x as i64 {
                        b.min_x as i64 - gx
                    } else if gx > b.max_x as i64 {
                        gx - b.max_x as i64
                    } else {
                        0
                    };
                    let dy = if gy < b.min_y as i64 {
                        b.min_y as i64 - gy
                    } else if gy > b.max_y as i64 {
                        gy - b.max_y as i64
                    } else {
                        0
                    };
                    let (diag, max_d) = if dx < dy { (dx, dy) } else { (dy, dx) };
                    let orth = max_d - diag;
                    let h = base_off
                        .saturating_add(diag.saturating_mul(u_diag_p))
                        .saturating_add(orth.saturating_mul(u_orth_p));
                    if h < min_h {
                        min_h = h;
                    }
                }
            }
            return if min_h == i64::MAX { 0 } else { min_h.clamp(0, i32::MAX as i64) as i32 };
        }

        let mut d_s_cache = [0i64; MAX_EXACT_FREE_VIAS];
        let mut d_s_ready = false;

        // Pass 2 (ActiveExact): cross-layer spans with O(1) whole-layer bbox pruning + per-box pruning.
        for (i, sp) in self.layer_spans.iter().enumerate() {
            if sp.layer == state.layer {
                continue;
            }
            let (init_g, bounds) = bounds_for(i, sp.layer);
            let min_vh = bounds.minimum(free_via_hint.mode);

            // Whole-layer bounding box O(1) lower bound check
            let lcx = gx.clamp(sp.min_x as i64, sp.max_x as i64);
            let lcy = gy.clamp(sp.min_y as i64, sp.max_y as i64);
            let ldx = (gx - lcx).abs();
            let ldy = (gy - lcy).abs();
            let ldiag = ldx.min(ldy);
            let lorth = (ldx - ldy).abs();
            let lbase = ldiag.saturating_mul(unit_diag)
                .saturating_add(lorth.saturating_mul(unit_orth));
            let lprox = if prox_h > 0 {
                (ldiag.saturating_add(lorth)).saturating_mul(prox_h)
            } else {
                0
            };
            if init_g.saturating_add(lbase).saturating_add(min_vh).saturating_add(lprox) >= min_h {
                continue;
            }

            for bi in sp.start as usize..sp.end as usize {
                let b = &self.boxes[bi];
                let cx = gx.clamp(b.min_x as i64, b.max_x as i64);
                let cy = gy.clamp(b.min_y as i64, b.max_y as i64);
                let dx = (gx - cx).abs();
                let dy = (gy - cy).abs();
                let diag = dx.min(dy);
                let orth = (dx - dy).abs();
                let base = diag.saturating_mul(unit_diag)
                    .saturating_add(orth.saturating_mul(unit_orth));
                let prox_term = if prox_h > 0 {
                    (diag.saturating_add(orth)).saturating_mul(prox_h)
                } else {
                    0
                };
                if init_g.saturating_add(base).saturating_add(min_vh).saturating_add(prox_term) >= min_h {
                    continue;
                }
                let core_h = if free_via_hint.mode == FreeViaMode::ActiveExact {
                    let detour = free_via_hint.best_detour_for_target(
                        state.gx, state.gy, bi, base, unit_diag, unit_orth,
                        &mut d_s_cache, &mut d_s_ready,
                    );
                    base.saturating_add(bounds.paid).min(detour.saturating_add(bounds.free))
                } else {
                    base.saturating_add(min_vh)
                };
                let h = init_g.saturating_add(core_h).saturating_add(prox_term);
                if h < min_h {
                    min_h = h;
                }
            }
        }
        if min_h == i64::MAX {
            0
        } else {
            min_h.clamp(0, i32::MAX as i64) as i32
        }
    }
}

#[derive(Clone)]
pub(crate) struct TargetHint {
    count: usize,
    multi_box: Option<MultiBoxTargetHint>,
}

/// Above this many targets, use the O(1)-bounded multi-box spatial KD-split
/// heuristic; at or below, the exact O(targets) min is cheap and tight.
const BBOX_HEURISTIC_MIN_TARGETS: usize = 16;

impl TargetHint {
    fn from_states(targets: &[GridState]) -> Self {
        let count = targets.len();
        if count <= BBOX_HEURISTIC_MIN_TARGETS {
            return TargetHint { count, multi_box: None };
        }
        TargetHint {
            count,
            multi_box: Some(MultiBoxTargetHint::build(targets)),
        }
    }
}

// Unlike a real transition, the heuristic clamps the via price before adding
// the layer delta. Keep the two calculations distinct for negative via prices.
#[derive(Clone, Copy)]
struct ViaBounds {
    paid: i64,
    free: i64,
}

impl ViaBounds {
    fn new(delta: i64, paid: i64) -> Self {
        Self { paid: paid.saturating_add(delta).max(0), free: delta.max(0) }
    }

    #[inline]
    fn minimum(self, mode: FreeViaMode) -> i64 {
        if mode == FreeViaMode::Inactive { self.paid } else { self.free }
    }
}

struct SearchHeuristic {
    unit_diag: i64,
    unit_orth: i64,
    h_weight_f64: f64,
    is_unit_weight: bool,
    single: Option<GridState>,
    grouped: Option<MultiBoxTargetHint>,
    free_vias: FreeViaHint,
    // Row-major by current layer, then target layer span (one column for a single goal).
    bounds: Vec<ViaBounds>,
}

impl SearchHeuristic {
    fn new(router: &GridRouter, layers: usize, min_cost: i32, single: Option<GridState>,
           grouped: Option<MultiBoxTargetHint>, free_vias: FreeViaHint) -> Self {
        let mut bounds = Vec::new();
        for l in 0..layers {
            let current = router.layer_cost_or_default(l) as i64;
            let bound = |dest: u8| ViaBounds::new(
                router.layer_cost_or_default(dest as usize) as i64 - current,
                router.via_cost.max(0) as i64,
            );
            if let Some(t) = single {
                bounds.push(bound(t.layer));
            } else if let Some(ref groups) = grouped {
                bounds.extend(groups.layer_spans.iter().map(|span| bound(span.layer)));
            }
        }
        Self {
            unit_diag: DIAG_COST as i64 * min_cost as i64 / 1000,
            unit_orth: ORTHO_COST as i64 * min_cost as i64 / 1000,
            h_weight_f64: router.h_weight as f64,
            is_unit_weight: router.h_weight == 1.0,
            single, grouped, free_vias, bounds,
        }
    }

    /// Wave 43: Hoist layer/mode/bounds checks outside `expand_interior`'s
    /// 8-neighbor loop when a single target has a fixed layer bias (95%+ of searches).
    #[inline(always)]
    fn planar_fast(&self, router: &GridRouter, layer: u8) -> Option<PlanarHeuristic> {
        let t = self.single?;
        let layer_bias = if layer == t.layer {
            0
        } else {
            let bound = *self.bounds.get(layer as usize)?;
            match self.free_vias.mode {
                FreeViaMode::Inactive => bound.paid,
                FreeViaMode::ActiveEmpty => bound.free,
                FreeViaMode::ActiveExact => return None,
            }
        };
        Some(PlanarHeuristic {
            tx: t.gx as i64,
            ty: t.gy as i64,
            unit_diag: self.unit_diag,
            unit_orth: self.unit_orth,
            layer_bias,
            prox_h: router.proximity_heuristic_cost as i64,
            h_weight_f64: self.h_weight_f64,
            is_unit_weight: self.is_unit_weight,
        })
    }

    #[inline(always)]
    fn estimate(&self, router: &GridRouter, state: &GridState) -> i32 {
        if let Some(ph) = self.planar_fast(router, state.layer) {
            return ph.eval(state.gx, state.gy);
        }
        self.estimate_slow(router, state)
    }

    #[inline(never)]
    fn estimate_slow(&self, router: &GridRouter, state: &GridState) -> i32 {
        let layer = state.layer as usize;
        let raw = if let Some(t) = self.single {
            let dx = (state.gx as i64 - t.gx as i64).abs();
            let dy = (state.gy as i64 - t.gy as i64).abs();
            let base = dx.min(dy).saturating_mul(self.unit_diag)
                .saturating_add((dx - dy).abs().saturating_mul(self.unit_orth));
            let mut h = base;
            if state.layer != t.layer {
                let bound = self.bounds[layer];
                h = match self.free_vias.mode {
                    FreeViaMode::Inactive => base.saturating_add(bound.paid),
                    FreeViaMode::ActiveEmpty => base.saturating_add(bound.free),
                    FreeViaMode::ActiveExact => {
                        let mut detour = i64::MAX;
                        for (&(x, y), &tail) in self.free_vias.points.iter().zip(&self.free_vias.fv_to_target) {
                            let head = octile_cost_pts(state.gx, state.gy, x, y, self.unit_diag, self.unit_orth);
                            detour = detour.min(head.saturating_add(tail));
                            if detour == base { break; }
                        }
                        base.saturating_add(bound.paid).min(detour.max(base).saturating_add(bound.free))
                    }
                };
            }
            if router.proximity_heuristic_cost > 0 {
                h = h.saturating_add(dx.max(dy).saturating_mul(router.proximity_heuristic_cost as i64));
            }
            h.clamp(0, i32::MAX as i64) as i32
        } else if let Some(groups) = &self.grouped {
            let offset = layer * groups.layer_spans.len();
            groups.heuristic(
                state, self.unit_diag, self.unit_orth, 0,
                |i, _| (0, self.bounds[offset + i]),
                &self.free_vias, router.proximity_heuristic_cost,
            )
        } else {
            return 0;
        };
        if self.is_unit_weight {
            raw
        } else {
            (raw as f64 * self.h_weight_f64).clamp(0.0, i32::MAX as f64) as i32
        }
    }
}

#[derive(Clone, Copy)]
struct PlanarHeuristic {
    tx: i64,
    ty: i64,
    unit_diag: i64,
    unit_orth: i64,
    layer_bias: i64,
    prox_h: i64,
    h_weight_f64: f64,
    is_unit_weight: bool,
}

impl PlanarHeuristic {
    #[inline(always)]
    fn eval(self, gx: i32, gy: i32) -> i32 {
        let dx = (gx as i64 - self.tx).abs();
        let dy = (gy as i64 - self.ty).abs();
        let base = dx
            .min(dy)
            .saturating_mul(self.unit_diag)
            .saturating_add((dx - dy).abs().saturating_mul(self.unit_orth));
        let mut h = base.saturating_add(self.layer_bias);
        if self.prox_h > 0 {
            h = h.saturating_add(dx.max(dy).saturating_mul(self.prox_h));
        }
        let raw = h.clamp(0, i32::MAX as i64) as i32;
        if self.is_unit_weight {
            raw
        } else {
            (raw as f64 * self.h_weight_f64).clamp(0.0, i32::MAX as f64) as i32
        }
    }
}


/// Wave 61: Stack-allocated triangle-inequality active-box cache computed ONCE per
/// popped node `(cx, cy)` on `layer` for all 8 planar neighbors in `expand_interior`.
///
/// Exact Lipschitz proof: for `0 <= u_orth_p <= u_diag_p <= 2 * u_orth_p`, moving
/// 1 grid step `(dx, dy) in {-1, 0, 1}^2` changes any box's octile distance by at
/// most `u_diag_p`. Therefore any box `b` whose center cost `h_c(b)` exceeds
/// `min_c + 2 * u_diag_p` is strictly worse than the center-minimizing box for
/// EVERY one of the 8 neighbors and cannot affect the minimum. Bit-for-bit
/// identical to `MultiBoxTargetHint::heuristic` + `SearchHeuristic::estimate_slow`.
#[derive(Clone, Copy)]
struct ActiveBoxEntry {
    min_x: i64,
    max_x: i64,
    min_y: i64,
    max_y: i64,
    base_off: i64,
}

#[derive(Clone, Copy)]
struct PlanarMultiBoxCache {
    boxes: [ActiveBoxEntry; 8],
    len: usize,
    u_diag_p: i64,
    u_orth_p: i64,
    h_weight_f64: f64,
    is_unit_weight: bool,
}

impl PlanarMultiBoxCache {
    #[inline(always)]
    fn eval(&self, gx: i32, gy: i32) -> i32 {
        let gx = gx as i64;
        let gy = gy as i64;
        let u_diag_p = self.u_diag_p;
        let u_orth_p = self.u_orth_p;
        let mut min_h = i64::MAX;
        for b in &self.boxes[..self.len] {
            let dx = if gx < b.min_x {
                b.min_x - gx
            } else if gx > b.max_x {
                gx - b.max_x
            } else {
                0
            };
            let dy = if gy < b.min_y {
                b.min_y - gy
            } else if gy > b.max_y {
                gy - b.max_y
            } else {
                0
            };
            let (diag, max_d) = if dx < dy { (dx, dy) } else { (dy, dx) };
            let orth = max_d - diag;
            let h = b
                .base_off
                .saturating_add(diag.saturating_mul(u_diag_p))
                .saturating_add(orth.saturating_mul(u_orth_p));
            if h < min_h {
                min_h = h;
            }
        }
        if min_h == i64::MAX {
            return 0;
        }
        let raw = min_h.clamp(0, i32::MAX as i64) as i32;
        if self.is_unit_weight {
            raw
        } else {
            (raw as f64 * self.h_weight_f64).clamp(0.0, i32::MAX as f64) as i32
        }
    }
}

#[derive(Clone, Copy)]
enum InteriorHeuristic {
    Single(PlanarHeuristic),
    MultiBox(PlanarMultiBoxCache),
    Slow,
}

/// Wave 76E: Per-column `(gx, gy)` span-min geometric distance cache shared across
/// all via destinations `layer in destinations` for multi-box targets. Computes
/// each target layer-span's minimum geometric octile distance ONCE per pop instead
/// of repeating full `estimate_slow` box scans for every destination layer.
#[derive(Clone, Copy)]
struct ViaColHeuristic {
    span_min_d: [i64; 8],
    span_layers: [u8; 8],
    n_spans: usize,
}

impl ViaColHeuristic {
    #[inline]
    fn build(h: &SearchHeuristic, router: &GridRouter, gx: i32, gy: i32) -> Option<Self> {
        let groups = h.grouped.as_ref()?;
        if h.free_vias.mode == FreeViaMode::ActiveExact {
            return None;
        }
        let n_spans = groups.layer_spans.len();
        if n_spans == 0 || n_spans > 8 {
            return None;
        }
        let prox_h = if router.proximity_heuristic_cost > 0 {
            router.proximity_heuristic_cost as i64
        } else {
            0i64
        };
        let u_diag_p = h.unit_diag.saturating_add(prox_h);
        let u_orth_p = h.unit_orth.saturating_add(prox_h);
        if u_diag_p < 0 || u_orth_p < 0 {
            return None;
        }
        let gx64 = gx as i64;
        let gy64 = gy as i64;
        let mut span_min_d = [i64::MAX; 8];
        let mut span_layers = [0u8; 8];
        for (si, sp) in groups.layer_spans.iter().enumerate() {
            span_layers[si] = sp.layer;
            let mut best = i64::MAX;
            for bi in sp.start as usize..sp.end as usize {
                let b = &groups.boxes[bi];
                let dx = if gx64 < b.min_x as i64 {
                    b.min_x as i64 - gx64
                } else if gx64 > b.max_x as i64 {
                    gx64 - b.max_x as i64
                } else {
                    0
                };
                let dy = if gy64 < b.min_y as i64 {
                    b.min_y as i64 - gy64
                } else if gy64 > b.max_y as i64 {
                    gy64 - b.max_y as i64
                } else {
                    0
                };
                let (diag, max_d) = if dx < dy { (dx, dy) } else { (dy, dx) };
                let orth = max_d - diag;
                let d = diag
                    .saturating_mul(u_diag_p)
                    .saturating_add(orth.saturating_mul(u_orth_p));
                if d < best {
                    best = d;
                }
            }
            span_min_d[si] = best;
        }
        Some(Self { span_min_d, span_layers, n_spans })
    }

    #[inline(always)]
    fn eval_layer(self, h: &SearchHeuristic, layer: u8) -> Option<i32> {
        let offset = (layer as usize).saturating_mul(self.n_spans);
        if offset.saturating_add(self.n_spans) > h.bounds.len() {
            return None;
        }
        let mut min_h = i64::MAX;
        let inactive = h.free_vias.mode == FreeViaMode::Inactive;
        for si in 0..self.n_spans {
            let d = self.span_min_d[si];
            if d == i64::MAX {
                continue;
            }
            let base_off = if self.span_layers[si] == layer {
                0i64
            } else {
                let bnd = unsafe { *h.bounds.get_unchecked(offset + si) };
                if inactive { bnd.paid } else { bnd.free }
            };
            let cand = base_off.saturating_add(d);
            if cand < min_h {
                min_h = cand;
            }
        }
        let raw = if min_h == i64::MAX { 0 } else { min_h.clamp(0, i32::MAX as i64) as i32 };
        Some(if h.is_unit_weight {
            raw
        } else {
            (raw as f64 * h.h_weight_f64).clamp(0.0, i32::MAX as f64) as i32
        })
    }
}

impl SearchHeuristic {
    /// Build a per-pop inline heuristic evaluator for the 8 neighbors of `(cx, cy, layer)`.
    #[inline]
    fn interior_for_pop(&self, router: &GridRouter, cx: i32, cy: i32, layer: u8) -> InteriorHeuristic {
        if let Some(ph) = self.planar_fast(router, layer) {
            return InteriorHeuristic::Single(ph);
        }
        let Some(groups) = &self.grouped else {
            return InteriorHeuristic::Slow;
        };
        if self.free_vias.mode == FreeViaMode::ActiveExact {
            return InteriorHeuristic::Slow;
        }
        let prox_h = if router.proximity_heuristic_cost > 0 {
            router.proximity_heuristic_cost as i64
        } else {
            0i64
        };
        let u_diag_p = self.unit_diag.saturating_add(prox_h);
        let u_orth_p = self.unit_orth.saturating_add(prox_h);
        // Lipschitz condition: 0 <= u_orth_p <= u_diag_p <= 2 * u_orth_p, no overflow on 2*u_diag_p.
        if u_orth_p < 0
            || u_diag_p < u_orth_p
            || u_diag_p > u_orth_p.saturating_mul(2)
            || u_diag_p > (i64::MAX / 8)
        {
            return InteriorHeuristic::Slow;
        }
        let layer_u = layer as usize;
        let n_spans = groups.layer_spans.len();
        let offset = layer_u.saturating_mul(n_spans);
        if offset.saturating_add(n_spans) > self.bounds.len() {
            return InteriorHeuristic::Slow;
        }

        let cx64 = cx as i64;
        let cy64 = cy as i64;
        // Fast path: 1..=8 total boxes across all spans and no cross-layer span
        // (or few total boxes): skip two-pass pruning entirely if total boxes <= 4.
        let total_boxes = groups.boxes.len();
        if total_boxes == 0 {
            return InteriorHeuristic::Slow;
        }
        let dummy = ActiveBoxEntry { min_x: 0, max_x: 0, min_y: 0, max_y: 0, base_off: 0 };
        if total_boxes <= 4 {
            let mut active = [dummy; 8];
            let mut len = 0usize;
            for (si, sp) in groups.layer_spans.iter().enumerate() {
                let base_off = if sp.layer == layer {
                    0i64
                } else {
                    let bnd = self.bounds[offset + si];
                    match self.free_vias.mode {
                        FreeViaMode::Inactive => bnd.paid,
                        FreeViaMode::ActiveEmpty => bnd.free,
                        FreeViaMode::ActiveExact => unreachable!(),
                    }
                };
                for b in &groups.boxes[sp.start as usize..sp.end as usize] {
                    active[len] = ActiveBoxEntry {
                        min_x: b.min_x as i64,
                        max_x: b.max_x as i64,
                        min_y: b.min_y as i64,
                        max_y: b.max_y as i64,
                        base_off,
                    };
                    len += 1;
                }
            }
            return InteriorHeuristic::MultiBox(PlanarMultiBoxCache {
                boxes: active,
                len,
                u_diag_p,
                u_orth_p,
                h_weight_f64: self.h_weight_f64,
                is_unit_weight: self.is_unit_weight,
            });
        }

        // Wave 76F: Unlimited-box two-pass threshold scan for total_boxes > 32
        // (Phase 3 multi-point taps & large plane joins): avoids falling back to
        // 8x full box scans in `estimate_slow`.
        if total_boxes > 32 {
            let mut min_c = i64::MAX;
            for sp in &groups.layer_spans {
                if sp.layer != layer {
                    continue;
                }
                for bi in sp.start as usize..sp.end as usize {
                    let b = &groups.boxes[bi];
                    let dx = if cx64 < b.min_x as i64 {
                        b.min_x as i64 - cx64
                    } else if cx64 > b.max_x as i64 {
                        cx64 - b.max_x as i64
                    } else {
                        0
                    };
                    let dy = if cy64 < b.min_y as i64 {
                        b.min_y as i64 - cy64
                    } else if cy64 > b.max_y as i64 {
                        cy64 - b.max_y as i64
                    } else {
                        0
                    };
                    let (diag, max_d) = if dx < dy { (dx, dy) } else { (dy, dx) };
                    let orth = max_d - diag;
                    let h = diag
                        .saturating_mul(u_diag_p)
                        .saturating_add(orth.saturating_mul(u_orth_p));
                    if h < min_c {
                        min_c = h;
                    }
                }
                break;
            }
            for (si, sp) in groups.layer_spans.iter().enumerate() {
                if sp.layer == layer {
                    continue;
                }
                let bnd = self.bounds[offset + si];
                let base_off = match self.free_vias.mode {
                    FreeViaMode::Inactive => bnd.paid,
                    FreeViaMode::ActiveEmpty => bnd.free,
                    FreeViaMode::ActiveExact => unreachable!(),
                };
                if min_c < (i64::MAX / 2) {
                    if base_off > min_c + 2 * u_diag_p {
                        continue;
                    }
                    let ldx = if cx64 < sp.min_x as i64 {
                        sp.min_x as i64 - cx64
                    } else if cx64 > sp.max_x as i64 {
                        cx64 - sp.max_x as i64
                    } else {
                        0
                    };
                    let ldy = if cy64 < sp.min_y as i64 {
                        sp.min_y as i64 - cy64
                    } else if cy64 > sp.max_y as i64 {
                        cy64 - sp.max_y as i64
                    } else {
                        0
                    };
                    let (ldiag, lmax) = if ldx < ldy { (ldx, ldy) } else { (ldy, ldx) };
                    let lorth = lmax - ldiag;
                    let span_lb = base_off
                        .saturating_add(ldiag.saturating_mul(u_diag_p))
                        .saturating_add(lorth.saturating_mul(u_orth_p));
                    if span_lb > min_c + 2 * u_diag_p {
                        continue;
                    }
                }
                for bi in sp.start as usize..sp.end as usize {
                    let b = &groups.boxes[bi];
                    let dx = if cx64 < b.min_x as i64 {
                        b.min_x as i64 - cx64
                    } else if cx64 > b.max_x as i64 {
                        cx64 - b.max_x as i64
                    } else {
                        0
                    };
                    let dy = if cy64 < b.min_y as i64 {
                        b.min_y as i64 - cy64
                    } else if cy64 > b.max_y as i64 {
                        cy64 - b.max_y as i64
                    } else {
                        0
                    };
                    let (diag, max_d) = if dx < dy { (dx, dy) } else { (dy, dx) };
                    let orth = max_d - diag;
                    let h = base_off
                        .saturating_add(diag.saturating_mul(u_diag_p))
                        .saturating_add(orth.saturating_mul(u_orth_p));
                    if h < min_c {
                        min_c = h;
                    }
                }
            }
            if min_c >= (i64::MAX / 2) {
                return InteriorHeuristic::Slow;
            }
            let cutoff = min_c + 2 * u_diag_p;
            let mut active = [dummy; 8];
            let mut len = 0usize;
            for (si, sp) in groups.layer_spans.iter().enumerate() {
                let base_off = if sp.layer == layer {
                    0i64
                } else {
                    let bnd = self.bounds[offset + si];
                    match self.free_vias.mode {
                        FreeViaMode::Inactive => bnd.paid,
                        FreeViaMode::ActiveEmpty => bnd.free,
                        FreeViaMode::ActiveExact => unreachable!(),
                    }
                };
                if base_off > cutoff {
                    continue;
                }
                let ldx = if cx64 < sp.min_x as i64 {
                    sp.min_x as i64 - cx64
                } else if cx64 > sp.max_x as i64 {
                    cx64 - sp.max_x as i64
                } else {
                    0
                };
                let ldy = if cy64 < sp.min_y as i64 {
                    sp.min_y as i64 - cy64
                } else if cy64 > sp.max_y as i64 {
                    cy64 - sp.max_y as i64
                } else {
                    0
                };
                let (ldiag, lmax) = if ldx < ldy { (ldx, ldy) } else { (ldy, ldx) };
                let lorth = lmax - ldiag;
                let span_lb = base_off
                    .saturating_add(ldiag.saturating_mul(u_diag_p))
                    .saturating_add(lorth.saturating_mul(u_orth_p));
                if span_lb > cutoff {
                    continue;
                }
                for bi in sp.start as usize..sp.end as usize {
                    let b = &groups.boxes[bi];
                    let dx = if cx64 < b.min_x as i64 {
                        b.min_x as i64 - cx64
                    } else if cx64 > b.max_x as i64 {
                        cx64 - b.max_x as i64
                    } else {
                        0
                    };
                    let dy = if cy64 < b.min_y as i64 {
                        b.min_y as i64 - cy64
                    } else if cy64 > b.max_y as i64 {
                        cy64 - b.max_y as i64
                    } else {
                        0
                    };
                    let (diag, max_d) = if dx < dy { (dx, dy) } else { (dy, dx) };
                    let orth = max_d - diag;
                    let h = base_off
                        .saturating_add(diag.saturating_mul(u_diag_p))
                        .saturating_add(orth.saturating_mul(u_orth_p));
                    if h <= cutoff {
                        if len == 8 {
                            return InteriorHeuristic::Slow;
                        }
                        active[len] = ActiveBoxEntry {
                            min_x: b.min_x as i64,
                            max_x: b.max_x as i64,
                            min_y: b.min_y as i64,
                            max_y: b.max_y as i64,
                            base_off,
                        };
                        len += 1;
                    }
                }
            }
            if len == 0 {
                return InteriorHeuristic::Slow;
            }
            return InteriorHeuristic::MultiBox(PlanarMultiBoxCache {
                boxes: active,
                len,
                u_diag_p,
                u_orth_p,
                h_weight_f64: self.h_weight_f64,
                is_unit_weight: self.is_unit_weight,
            });
        }

        // General multi-box (5..=32 boxes): compute exact center cost once per box
        // and retain only boxes within `min_c + 2 * u_diag_p`.
        let mut center_h = [i64::MAX; 32];
        let mut box_base = [0i64; 32];
        let mut min_c = i64::MAX;
        // Pass 1: same-layer span first so min_c is tight before scanning cross-layer spans.
        for sp in &groups.layer_spans {
            if sp.layer != layer {
                continue;
            }
            for bi in sp.start as usize..sp.end as usize {
                let b = &groups.boxes[bi];
                let dx = if cx64 < b.min_x as i64 {
                    b.min_x as i64 - cx64
                } else if cx64 > b.max_x as i64 {
                    cx64 - b.max_x as i64
                } else {
                    0
                };
                let dy = if cy64 < b.min_y as i64 {
                    b.min_y as i64 - cy64
                } else if cy64 > b.max_y as i64 {
                    cy64 - b.max_y as i64
                } else {
                    0
                };
                let (diag, max_d) = if dx < dy { (dx, dy) } else { (dy, dx) };
                let orth = max_d - diag;
                let h = diag
                    .saturating_mul(u_diag_p)
                    .saturating_add(orth.saturating_mul(u_orth_p));
                center_h[bi] = h;
                box_base[bi] = 0;
                if h < min_c {
                    min_c = h;
                }
            }
            break;
        }
        // Pass 2: cross-layer spans with span-level lower-bound pruning.
        for (si, sp) in groups.layer_spans.iter().enumerate() {
            if sp.layer == layer {
                continue;
            }
            let bnd = self.bounds[offset + si];
            let base_off = match self.free_vias.mode {
                FreeViaMode::Inactive => bnd.paid,
                FreeViaMode::ActiveEmpty => bnd.free,
                FreeViaMode::ActiveExact => unreachable!(),
            };
            if min_c < (i64::MAX / 2) {
                if base_off > min_c + 2 * u_diag_p {
                    continue;
                }
                let ldx = if cx64 < sp.min_x as i64 {
                    sp.min_x as i64 - cx64
                } else if cx64 > sp.max_x as i64 {
                    cx64 - sp.max_x as i64
                } else {
                    0
                };
                let ldy = if cy64 < sp.min_y as i64 {
                    sp.min_y as i64 - cy64
                } else if cy64 > sp.max_y as i64 {
                    cy64 - sp.max_y as i64
                } else {
                    0
                };
                let (ldiag, lmax) = if ldx < ldy { (ldx, ldy) } else { (ldy, ldx) };
                let lorth = lmax - ldiag;
                let span_lb = base_off
                    .saturating_add(ldiag.saturating_mul(u_diag_p))
                    .saturating_add(lorth.saturating_mul(u_orth_p));
                if span_lb > min_c + 2 * u_diag_p {
                    continue;
                }
            }
            for bi in sp.start as usize..sp.end as usize {
                let b = &groups.boxes[bi];
                let dx = if cx64 < b.min_x as i64 {
                    b.min_x as i64 - cx64
                } else if cx64 > b.max_x as i64 {
                    cx64 - b.max_x as i64
                } else {
                    0
                };
                let dy = if cy64 < b.min_y as i64 {
                    b.min_y as i64 - cy64
                } else if cy64 > b.max_y as i64 {
                    cy64 - b.max_y as i64
                } else {
                    0
                };
                let (diag, max_d) = if dx < dy { (dx, dy) } else { (dy, dx) };
                let orth = max_d - diag;
                let h = base_off
                    .saturating_add(diag.saturating_mul(u_diag_p))
                    .saturating_add(orth.saturating_mul(u_orth_p));
                center_h[bi] = h;
                box_base[bi] = base_off;
                if h < min_c {
                    min_c = h;
                }
            }
        }
        if min_c >= (i64::MAX / 2) {
            return InteriorHeuristic::Slow;
        }
        let cutoff = min_c + 2 * u_diag_p;
        let mut active = [dummy; 8];
        let mut len = 0usize;
        for bi in 0..total_boxes {
            if center_h[bi] <= cutoff {
                if len == 8 {
                    return InteriorHeuristic::Slow;
                }
                let b = &groups.boxes[bi];
                active[len] = ActiveBoxEntry {
                    min_x: b.min_x as i64,
                    max_x: b.max_x as i64,
                    min_y: b.min_y as i64,
                    max_y: b.max_y as i64,
                    base_off: box_base[bi],
                };
                len += 1;
            }
        }
        if len == 0 {
            return InteriorHeuristic::Slow;
        }
        InteriorHeuristic::MultiBox(PlanarMultiBoxCache {
            boxes: active,
            len,
            u_diag_p,
            u_orth_p,
            h_weight_f64: self.h_weight_f64,
            is_unit_weight: self.is_unit_weight,
        })
    }
}

type ExHoist<'a> = ([(&'a [i32; 256], Option<&'a [u64; 4]>); 12], u8, bool);

/// Wave 43: Compact inline proximity evaluator for the common in-tile non-exempt
/// non-BGA case so LLVM inlines it directly into `expand_interior` with zero
/// extra monomorphizations and handles in-tile neighbors even on tile borders.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_prox_inline(
    obstacles: &GridObstacleMap,
    cur_stub_tile: Option<&[i32; 256]>,
    cur_lprox_tile: Option<&[i32; 256]>,
    cur_base_lprox_tile: Option<&[i32; 256]>,
    cur_bga_col_tile: Option<&[crate::obstacle_map::BgaColCell; 256]>,
    cur_ex_hoist: Option<&ExHoist<'_>>,
    prox_simple: bool,
    all_in_prox_tile: bool,
    p_tx: i32,
    p_ty: i32,
    cur_layer_u: usize,
    has_stub_prox: bool,
    has_stub_exempt: bool,
    has_lprox: bool,
    bga_exempt_net: i32,
    ngx: i32,
    ngy: i32,
) -> (i32, i64, bool, usize) {
    if prox_simple && (all_in_prox_tile || ((ngx >> 4) == p_tx && (ngy >> 4) == p_ty)) {
        let p_slot = (((ngy & 15) << 4) | (ngx & 15)) as usize;
        let stub_raw = cur_stub_tile.map_or(0, |t| t[p_slot]);
        let stub_cost = if stub_raw == 0 || !has_stub_exempt {
            stub_raw
        } else {
            obstacles.apply_stub_exempt(ngx, ngy, stub_raw)
        };
        let layer_prox = cur_lprox_tile
            .map_or(0, |t| t[p_slot])
            .max(cur_base_lprox_tile.map_or(0, |t| t[p_slot]));
        (stub_raw, (stub_cost as i64) + (layer_prox as i64), true, p_slot)
    } else {
        eval_prox_slow(
            obstacles,
            cur_stub_tile,
            cur_lprox_tile,
            cur_base_lprox_tile,
            cur_bga_col_tile,
            cur_ex_hoist,
            ngx,
            ngy,
            p_tx,
            p_ty,
            cur_layer_u,
            all_in_prox_tile,
            has_stub_prox,
            has_lprox,
            bga_exempt_net,
        )
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_prox_slow(
    obstacles: &GridObstacleMap,
    cur_stub_tile: Option<&[i32; 256]>,
    cur_lprox_tile: Option<&[i32; 256]>,
    cur_base_lprox_tile: Option<&[i32; 256]>,
    cur_bga_col_tile: Option<&[crate::obstacle_map::BgaColCell; 256]>,
    cur_ex_hoist: Option<&ExHoist<'_>>,
    ngx: i32,
    ngy: i32,
    p_tx: i32,
    p_ty: i32,
    cur_layer_u: usize,
    all_in_prox_tile: bool,
    has_stub_prox: bool,
    has_lprox: bool,
    bga_exempt_net: i32,
) -> (i32, i64, bool, usize) {
    let same_ptile = all_in_prox_tile || ((ngx >> 4) == p_tx && (ngy >> 4) == p_ty);
    let p_slot = (((ngy & 15) << 4) | (ngx & 15)) as usize;
    let stub_raw = if !has_stub_prox {
        0
    } else if same_ptile {
        cur_stub_tile.map_or(0, |t| t[p_slot])
    } else {
        obstacles.stub_proximity.get(ngx, ngy)
    };
    let stub_cost = if stub_raw == 0 {
        0
    } else {
        obstacles.apply_stub_exempt(ngx, ngy, stub_raw)
    };
    let layer_prox = if !has_lprox {
        0
    } else if same_ptile {
        let mut lp = cur_lprox_tile
            .map_or(0, |t| t[p_slot])
            .max(cur_base_lprox_tile.map_or(0, |t| t[p_slot]));
        if let Some(&(ref tiles, n, overflow)) = cur_ex_hoist {
            if overflow {
                lp = lp.max(obstacles.get_exempt_layer_proximity_cost(ngx, ngy, cur_layer_u));
            } else {
                for idx in 0..(n as usize) {
                    let (et, ex_m) = tiles[idx];
                    let v = et[p_slot];
                    if v > lp {
                        let is_ex = match ex_m {
                            Some(m) => ((m[p_slot >> 6] >> (p_slot & 63)) & 1) != 0,
                            None => false,
                        };
                        if !is_ex {
                            lp = v;
                        }
                    }
                }
            }
        }
        if let Some(bt) = cur_bga_col_tile {
            let bc = bt[p_slot];
            if bc.has_overflow != 0 {
                lp = lp.max(obstacles.get_layer_proximity_cost(ngx, ngy, cur_layer_u));
            } else if bc.applies_inline(bga_exempt_net, cur_layer_u) {
                lp = lp.max(bc.cost);
            }
        }
        lp
    } else {
        obstacles.get_layer_proximity_cost(ngx, ngy, cur_layer_u)
    };
    let proximity_cost = (stub_cost as i64) + (layer_prox as i64);
    (stub_raw, proximity_cost, same_ptile, p_slot)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlanarMode {
    Plain,
    Proximity,
    ProxAttr,
    General,
}

pub(crate) struct GridSearch {
    move_cost_tbl: Vec<[i64; 8]>,
    dir_pen_tbl: Vec<[i64; 8]>,
    turn_cost_tbl: [[i64; 8]; 9],
    planar_mode: Vec<PlanarMode>,
    via_destinations: Vec<Vec<u8>>,
    paid_via_trans: Vec<Vec<i64>>,
    free_via_trans: Vec<Vec<i64>>,
    open_set: QuaternaryHeap,
    store: NodeStore,
    obs_view: Option<DilatedObstacleView>,
    neck_zone: NeckZone,
    path_vias: FxHashMap<u64, Vec<(i32, i32)>>,
    counter: u32,
    pub(crate) iterations: u32,
    pub(crate) max_iterations: u32,
    /// Single-target fast path (`u64::MAX` when targets.len() != 1).
    single_target_key: u64,
    /// Bounding box of all target coordinates for O(1) is_target & end_dir guards.
    target_min_x: i32,
    target_max_x: i32,
    target_min_y: i32,
    target_max_y: i32,
    heuristic: SearchHeuristic,
    source_coords: Vec<(i32, i32, u8)>,
    target_coords: Vec<(i32, i32, u8)>,
    reachability_checked: bool,
    target_set: FxHashSet<u64>,
    opts: SearchOptions,
    has_stub_prox: bool,
    has_stub_exempt: bool,
    has_attr_field: bool,
    has_vert_attr: bool,
    has_bga: bool,
    has_static_blocked: bool,
    has_static_via: bool,
    has_free_vias: bool,
    layer_prox_mask: u64,
    st_cells_mask: u64,
    exempt_layer_mask: u64,
    /// Best heuristic over the sources (RouteStats.initial_h).
    pub(crate) initial_h: i32,
    /// #529 dynamic iterations -- closest approach: minimum cost-to-go
    /// (f - g at pop time) over all EXPANDED nodes so far. Seeded with
    /// initial_h (the sources are the initial frontier).
    pub(crate) best_h: i32,
    /// Absolute iteration ceiling for tranche extension. At or below
    /// max_iterations => the feature is disabled (the default).
    iteration_ceiling: u32,
    /// The base budget (max_iterations at construction); each earned
    /// tranche grants one more of these.
    base_iterations: u32,
    /// best_h reference the current tranche must beat by a quantum to earn
    /// the next tranche. i32::MAX until the first snapshot is taken.
    tranche_ref_h: i32,
    /// Iteration at which to take the FIRST reference snapshot (base/2:
    /// "improved vs iteration 0" is trivially satisfied, so the first grant
    /// must show improvement over the second half of the base budget).
    /// u32::MAX once taken; later tranches reference the grant point.
    snapshot_at: u32,
    /// One grid cell of approach in weighted-heuristic units.
    cell_h_unit: i32,
    /// Quantum floor in h units (quantum_cells * cell_h_unit).
    quantum_h: i32,
    /// Relative quantum: fraction (0.02 = 2%) of tranche-start best_h.
    quantum_frac: f32,
    /// Consecutive quantum-failing tranches tolerated before denial (#529
    /// plateau grace). 0 = deny on the first failing tranche.
    grace_tranches: u32,
    /// Failing tranches consumed in the CURRENT plateau (reset on progress).
    grace_used: u32,
    /// Extension tranches granted (RouteStats.iteration_tranches).
    pub(crate) tranches_granted: u32,
    rate_window: u32,
    /// C2 fixed-fraction fruitless cap (retained for A/B; default 0.0 = off).
    fruitless_pct: f32,
    /// Minimum cumulative best_h improvement over `rate_window` granted
    /// tranches required to keep earning -- grid-cell floor.
    rate_cells: f64,
    /// ... and relative floor (% of initial_h).
    rate_pct: f64,
    /// Ring buffer of best_h at each grant point (len = rate_window).
    rate_history: Vec<i32>,
    /// GRID_ROUTER_TRACE=1: emit one line per tranche grant/denial to stderr
    /// (iterations, best_h, initial_h, tranches, reason). Calibration-only;
    /// off by default and never affects search state.
    trace: bool,
}

impl GridSearch {
    pub(crate) fn new<S: SearchSink>(
        router: &GridRouter,
        obstacles: &GridObstacleMap,
        sources: Vec<(i32, i32, u8)>,
        targets: Vec<(i32, i32, u8)>,
        max_iterations: u32,
        opts: SearchOptions,
        neck_anchors: Option<Vec<(i32, i32)>>,
        sink: &mut S,
    ) -> Self {
        let neck_zone = NeckZone::build(
            &sources,
            &targets,
            opts.neck_margin,
            opts.neck_radius_cells,
            neck_anchors,
        );
        let obs_view: Option<DilatedObstacleView> = None;
        let target_set: FxHashSet<u64> = targets
            .iter()
            .map(|(gx, gy, layer)| GridState::new(*gx, *gy, *layer).as_key())
            .collect();
        let target_states: Vec<GridState> = targets
            .iter()
            .map(|(gx, gy, layer)| GridState::new(*gx, *gy, *layer))
            .collect();
        let (single_target, single_target_key) = if target_states.len() == 1 {
            let st = target_states[0];
            (Some(st), st.as_key())
        } else {
            (None, u64::MAX)
        };
        let (mut target_min_x, mut target_max_x, mut target_min_y, mut target_max_y) =
            (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
        for st in &target_states {
            if st.gx < target_min_x { target_min_x = st.gx; }
            if st.gx > target_max_x { target_max_x = st.gx; }
            if st.gy < target_min_y { target_min_y = st.gy; }
            if st.gy > target_max_y { target_max_y = st.gy; }
        }
        let mut target_hint = TargetHint::from_states(&target_states);
        // Small sets use exact point boxes. Group before building the free-via
        // table so each detour row stays paired with its sorted target.
        if target_states.len() > 1 && target_hint.multi_box.is_none() {
            target_hint.multi_box = Some(MultiBoxTargetHint::from_boxes(
                target_states.iter().map(|t| TargetBox {
                    min_x: t.gx, max_x: t.gx, min_y: t.gy, max_y: t.gy, layer: t.layer,
                }).collect(),
            ));
        }

        let mut open_set = QuaternaryHeap::new();
        let track_last_via = opts.via_min_span_cells > 0 && opts.via_short_dip_penalty > 0;
        let mut store = NodeStore::new(track_last_via);
        // Track via positions for each node's path (only if via_exclusion_radius > 0):
        // node key -> list of (gx, gy) via positions on the path to that node
        let mut path_vias: FxHashMap<u64, Vec<(i32, i32)>> = FxHashMap::default();
        let mut counter: u32 = 0;

        // Find minimum layer cost across all routable layers (including omitted
        // layers beyond `layer_costs.len()`, which default to 1000).
        let mut min_layer_cost = router.min_valid_layer_cost();
        if router.layer_costs.len() < obstacles.num_layers {
            min_layer_cost = min_layer_cost.min(1000);
        }
        // Detour-aware free-via lower bound guarantees strict admissibility &
        // optimality whenever admissible A* is requested (`h_weight <= 1.0`,
        // Codex #35 §3.5). In weighted greedy mode (`h_weight > 1.0`), keep
        // target-layer via guidance intact so boxed-in endpoints with a target
        // free via don't flood wrong layers before transitioning.
        let free_via_hint = if router.h_weight <= 1.0 {
            FreeViaHint::build(
                &obstacles.free_via_positions,
                &target_states,
                &target_hint,
                min_layer_cost,
            )
        } else {
            FreeViaHint::empty()
        };
        let has_stub_prox = !obstacles.stub_proximity.is_empty();
        let has_attr_field = !obstacles.attraction_field.is_empty();
        let has_vert_attr = router.vertical_attraction_radius > 0 && router.vertical_attraction_bonus > 0;
        let has_bga = !obstacles.bga_zones.is_empty();
        let mut layer_prox_mask = 0u64;
        for l in 0..obstacles.num_layers.min(64) {
            if obstacles.has_layer_proximity(l) {
                layer_prox_mask |= 1u64 << l;
            }
        }
        let mut st_cells_mask = 0u64;
        for (l, s) in obstacles.source_target_cells.iter().enumerate() {
            if l < 64 && !s.is_empty() {
                st_cells_mask |= 1u64 << l;
            }
        }
        // Include out-of-map source layers: they may still escape via a valid layer.
        let layers = obstacles.num_layers.min(256)
            .max(sources.iter().map(|s| s.2 as usize + 1).max().unwrap_or(0));
        let mut move_cost_tbl = Vec::with_capacity(layers);
        let mut dir_pen_tbl = Vec::with_capacity(layers);
        let mut planar_mode = Vec::with_capacity(layers);
        let mut via_destinations = Vec::with_capacity(layers);
        let mut paid_via_trans = Vec::with_capacity(layers);
        let mut free_via_trans = Vec::with_capacity(layers);
        // Wave 36: Unlock `expand_interior` for real-board routes!
        // `collinear_vias`, `norm_start_dir`, and `norm_end_dir` only apply to a tiny
        // fraction of popped nodes (guarded dynamically per popped node), and
        // `has_vert_attr` with prebuilt `attraction_field` & `!has_bga` runs inside
        // `PlanarMode::ProxAttr`.
        let general = opts.via_exclusion_radius > 0
            || !router.attraction_path.is_empty()
            || router.attraction_potential > 0
            || !router.lane_path.is_empty()
            || (has_vert_attr && (!has_attr_field || has_bga));
        for l in 0..layers {
            let lc = router.layer_cost_or_default(l) as i64;
            let pref = router.layer_direction_preferences.get(l).copied().unwrap_or(255);
            move_cost_tbl.push(DIRECTIONS.map(|(dx, dy)| {
                let base = if dx != 0 && dy != 0 { DIAG_COST } else { ORTHO_COST };
                base as i64 * lc / 1000
            }));
            dir_pen_tbl.push(DIRECTIONS.map(|(dx, dy)| {
                if (pref == 0 && dy != 0) || (pref == 1 && dx != 0) {
                    router.direction_preference_cost.max(0) as i64
                } else {
                    0
                }
            }));
            planar_mode.push(if general || opts.track_margin.at(l) > 0.0 || l >= obstacles.num_layers {
                PlanarMode::General
            } else if has_vert_attr {
                PlanarMode::ProxAttr
            } else if has_stub_prox || obstacles.has_layer_proximity(l) {
                PlanarMode::Proximity
            } else {
                PlanarMode::Plain
            });

            // Preserve ascending layer order and the original u8 range.
            let mut destinations = Vec::new();
            let mut paid = Vec::new();
            let mut free = Vec::new();
            for dest in 0..obstacles.num_layers as u8 {
                let d = dest as usize;
                if d != l && !router.layer_forbidden(d) {
                    destinations.push(dest);
                }
                let delta = router.layer_cost_or_default(d) as i64 - lc;
                paid.push((router.via_cost as i64 + delta).max(0));
                free.push(delta.max(0));
            }
            via_destinations.push(destinations);
            paid_via_trans.push(paid);
            free_via_trans.push(free);
        }
        // Row 8 is a source or a via arrival (no planar predecessor).
        let mut turn_cost_tbl = [[0i64; 8]; 9];
        for (prev, row) in turn_cost_tbl[..8].iter_mut().enumerate() {
            *row = DIRECTIONS.map(|(dx, dy)| {
                let delta = (octant_index(dx, dy) - prev as i32) & 7;
                router.turn_cost as i64 * delta.min(8 - delta) as i64 / 2
            });
        }
        let heuristic = SearchHeuristic::new(
            router, layers, min_layer_cost, single_target, target_hint.multi_box, free_via_hint,
        );
        let mut initial_h = i32::MAX;

        let source_coords = sources.clone();
        let target_coords: Vec<(i32, i32, u8)> = target_states.iter().map(|s| (s.gx, s.gy, s.layer)).collect();
        for (gx, gy, layer) in sources {
            let state = GridState::new(gx, gy, layer);
            let key = state.as_key();
            // Penalize starting on expensive layers
            let layer_cost = router.layer_cost_or_default(layer as usize);
            let initial_g = (layer_cost - min_layer_cost).max(0);
            let h = heuristic.estimate(router, &state);
            initial_h = initial_h.min(h);
            let node_idx = store.set_source(gx, gy, layer, initial_g);
            open_set.push(OpenEntry {
                f_score: initial_g.saturating_add(h),
                g_score: initial_g,
                node_idx,
                counter,
            });
            counter += 1;
            sink.on_push();
            // Source nodes start with no vias on their path
            if opts.via_exclusion_radius > 0 {
                path_vias.insert(key, Vec::new());
            }
        }

        // #529: one grid cell of orthogonal approach, expressed in the same
        // units as the stored f/g scores (min-layer-cost scaled, h_weight
        // multiplied -- uniform across all comparisons, so no un-weighting).
        let cell_h_unit = (((ORTHO_COST as i64 * min_layer_cost as i64 / 1000) as f32)
            * router.h_weight).max(1.0) as i32;

        let mut exempt_layer_mask = 0u64;
        if !obstacles.exempt_proximity_entries.is_empty() {
            let lim = obstacles.num_layers.min(64);
            for l in 0..lim {
                if obstacles.exempt_proximity_entries.iter().any(|e| {
                    !e.skips_layer(l) && e.layers.get(l).is_some_and(|m| !m.is_empty())
                }) {
                    exempt_layer_mask |= 1u64 << l;
                }
            }
        }

        Self {
            move_cost_tbl,
            dir_pen_tbl,
            turn_cost_tbl,
            planar_mode,
            via_destinations,
            paid_via_trans,
            free_via_trans,
            open_set,
            store,
            obs_view,
            neck_zone,
            path_vias,
            counter,
            iterations: 0,
            max_iterations,
            single_target_key,
            target_min_x,
            target_max_x,
            target_min_y,
            target_max_y,
            heuristic,
            source_coords,
            target_coords,
            reachability_checked: false,
            target_set,
            opts,
            has_stub_prox,
            has_stub_exempt: obstacles.has_stub_exempt(),
            has_attr_field,
            has_vert_attr,
            has_bga,
            has_static_blocked: obstacles.has_static_blocked(),
            has_static_via: obstacles.has_static_via(),
            has_free_vias: obstacles.has_free_vias(),
            layer_prox_mask,
            st_cells_mask,
            exempt_layer_mask,
            initial_h,
            best_h: initial_h,
            iteration_ceiling: max_iterations, // disabled unless raised
            base_iterations: max_iterations,
            tranche_ref_h: i32::MAX,
            snapshot_at: max_iterations / 2,
            cell_h_unit,
            quantum_h: cell_h_unit.saturating_mul(2),
            quantum_frac: 0.02,
            grace_tranches: 0,
            grace_used: 0,
            tranches_granted: 0,
            rate_window: 0,
            rate_cells: 0.0,
            rate_pct: 0.0,
            rate_history: Vec::new(),
            fruitless_pct: 0.0,
            trace: {
                static TRACE_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *TRACE_FLAG.get_or_init(|| {
                    std::env::var("GRID_ROUTER_TRACE").map(|v| v == "1").unwrap_or(false)
                })
            },
        }
    }

    /// #529: allow the search to earn extra +base_iterations tranches up to
    /// `ceiling` total iterations (see extend_budget). A ceiling at or below
    /// max_iterations (including the pyo3 default 0) leaves the static cap.
    /// quantum_cells / quantum_pct set the per-tranche improvement quantum:
    /// max(quantum_cells grid cells, quantum_pct% of tranche-start best_h).
    /// grace_tranches: consecutive quantum-failing tranches tolerated before
    /// denial (plateau tolerance -- A* contouring a wall stalls best_h for a
    /// stretch, then plunges; the reference does NOT advance during grace, so
    /// progress is judged cumulatively over the whole plateau window).
    pub(crate) fn set_iteration_ceiling(&mut self, ceiling: u32,
                                        quantum_cells: f64, quantum_pct: f64,
                                        grace_tranches: u32,
                                        fruitless_pct: f32,
                                        rate_window: u32,
                                        rate_cells: f64,
                                        rate_pct: f64) {
        self.iteration_ceiling = ceiling.max(self.max_iterations);
        self.quantum_h = ((self.cell_h_unit as f64 * quantum_cells).max(1.0)) as i32;
        self.quantum_frac = (quantum_pct / 100.0) as f32;
        self.grace_tranches = grace_tranches;
        // C2 fixed-fraction fruitless cap retained (env-gated, default 0.0 =
        // off) for A/B comparison; the lane-A adaptive rate rule below is the
        // replacement the gates exercise.
        self.fruitless_pct = fruitless_pct;
        self.rate_window = rate_window;
        self.rate_cells = rate_cells;
        self.rate_pct = rate_pct;
        if rate_window > 0 {
            self.rate_history.clear();
            self.rate_history.reserve(rate_window as usize);
        }
    }

    /// #529 tranche grant, called with the iteration cap reached: returns true
    /// (and raises the cap by one base budget) iff the tranche just completed
    /// improved best_h by at least a quantum -- max(2 grid cells, 2% of best_h
    /// at the tranche start). Each tranche must pay for the next, so a
    /// slow-creep flood cannot ride to the ceiling without genuinely
    /// approaching the targets. Pure search-internal state: deterministic.
    ///
    /// Lane A adaptive fruitless rule: on top of the per-tranche quantum, once
    /// `rate_window` tranches have been granted, extension is denied unless
    /// best_h has dropped by at least max(`rate_cells` * cell_h_unit,
    /// `rate_pct`% of initial_h) over that window -- sustained meaningful
    /// progress, not minimal creep. The window is a ring of best_h at each
    /// GRANT point, so a search that improved early and then decayed to creep
    /// is denied once its window no longer shows net progress.
    ///
    /// MEASURED (lane A): this rule is board-fragile -- carrier's grinders and
    /// genuine long detours have overlapping best_h decay rates (serpentine
    /// ~4%/tranche, carrier grinders ~1.6%, kitdev completers ~7-15%), so no
    /// threshold separates them cleanly. A grant-point-only check is inert on
    /// both corpus boards (searches that complete plunge before the next grant
    /// decision; searches that stall are already handled by grace). A
    /// mid-tranche check (window at every cap hit) cuts genuine detours AND,
    /// at a threshold that saves iterations on carrier (w2 p2: -1.6M iters),
    /// ships RTL_RXN broken (open_single) -- the rip-up ladder cannot recover
    /// the cut searches. Default OFF.
    fn extend_budget(&mut self) -> bool {
        if self.max_iterations >= self.iteration_ceiling || self.tranche_ref_h == i32::MAX {
            if self.trace {
                eprintln!("GRID_TRACE it={} best_h={} initial_h={} tranches={} reason=ceiling",
                          self.iterations, self.best_h, self.initial_h, self.tranches_granted);
            }
            return false;
        }
        // C2 cumulative fruitless check: once the first tranche has been
        // granted (the search has had a full base budget to approach), stop
        // extending if best_h is still above fruitless_pct * initial_h -- the
        // search is contouring a wall, not approaching the target. The
        // per-tranche quantum below only requires tiny (2-cell) improvements,
        // so without this a wall-contouring search rides to the ceiling.
        if self.fruitless_pct > 0.0 && self.tranches_granted >= 1 {
            let floor = (self.initial_h as f32 * self.fruitless_pct) as i32;
            if self.best_h > floor {
                if self.trace {
                    eprintln!("GRID_TRACE it={} best_h={} initial_h={} tranches={} reason=fruitless_pct floor={}",
                              self.iterations, self.best_h, self.initial_h, self.tranches_granted, floor);
                }
                return false;
            }
        }
        let quantum = self.quantum_h
            .max((self.tranche_ref_h as f32 * self.quantum_frac) as i32);
        if self.tranche_ref_h.saturating_sub(self.best_h) < quantum {
            // Plateau: tolerate up to grace_tranches consecutive failing
            // tranches, keeping the reference where real progress last stood
            // so the eventual grant is judged against the pre-plateau mark.
            if self.grace_used >= self.grace_tranches {
                if self.trace {
                    eprintln!("GRID_TRACE it={} best_h={} initial_h={} tranches={} reason=grace_exhausted",
                              self.iterations, self.best_h, self.initial_h, self.tranches_granted);
                }
                return false;
            }
            self.grace_used += 1;
        } else {
            self.tranche_ref_h = self.best_h;
            self.grace_used = 0;
            // Lane A rate-of-improvement gate: evaluated only on genuine
            // progress tranches. Once `rate_window` grants have been
            // recorded, extension is denied unless best_h has dropped by at
            // least max(rate_cells * cell_h_unit, rate_pct% of initial_h)
            // over that window -- sustained meaningful progress, not minimal
            // creep. The window is a ring of best_h at each grant point.
            if self.rate_window > 0 && self.tranches_granted >= self.rate_window {
                let window_start = self.rate_history[0];
                let min_drop = (self.cell_h_unit as f64 * self.rate_cells)
                    .max(self.initial_h as f64 * self.rate_pct / 100.0) as i32;
                if window_start.saturating_sub(self.best_h) < min_drop {
                    if self.trace {
                        eprintln!("GRID_TRACE it={} best_h={} initial_h={} tranches={} reason=rate window_start={} min_drop={}",
                                  self.iterations, self.best_h, self.initial_h,
                                  self.tranches_granted, window_start, min_drop);
                    }
                    return false;
                }
            }
        }
        self.max_iterations = self.max_iterations
            .saturating_add(self.base_iterations)
            .min(self.iteration_ceiling);
        self.tranches_granted += 1;
        if self.trace {
            eprintln!("GRID_TRACE it={} best_h={} initial_h={} tranches={} reason=grant",
                      self.iterations, self.best_h, self.initial_h, self.tranches_granted);
        }
        if self.rate_window > 0 {
            if self.rate_history.len() >= self.rate_window as usize {
                self.rate_history.remove(0);
            }
            self.rate_history.push(self.best_h);
        }
        true
    }

    // The caller guarantees a zero-margin 3x3 neighborhood wholly inside this
    // node tile. Wave 82A splits the 95% single-target path (register-resident
    // 64B PlanarHeuristic, zero 368B Option<InteriorHeuristic> spill, tzcnt open-dir
    // bitmask loop) from the outlined multi-box/slow path.
    #[inline]
    fn expand_interior<S: SearchSink, const NONNEG_PROX: bool, const IS_PLAIN: bool>(
        &mut self,
        router: &GridRouter,
        sink: &mut S,
        current: &GridState,
        current_idx: u32,
        g: i32,
        next_steps: i32,
        prev_oct: usize,
        blocked_dirs: u8,
        proximity: impl Fn(i32, i32) -> i64,
    ) {
        if let Some(ph) = self.heuristic.planar_fast(router, current.layer) {
            // Row-major 64x64 slots in DIRECTIONS order, including negative tiles.
            const OFFSETS: [i32; 8] = [1, -63, -64, -65, -1, 63, 64, 65];
            let layer = current.layer as usize;
            let moves = &self.move_cost_tbl[layer];
            let turns = &self.turn_cost_tbl[prev_oct];
            let penalties = &self.dir_pen_tbl[layer];
            let center = (current_idx & 4095) as i32;
            let base_idx = current_idx & !4095;
            let track_lv = self.store.track_last_via;
            let tile = unsafe { self.store.tiles.get_unchecked_mut((current_idx >> 12) as usize) };
            let center_last_via = if track_lv {
                unsafe { *tile.last_via.get_unchecked(center as usize) }
            } else {
                NO_LAST_VIA
            };
            let slots = &mut tile.slots;
            let steps = next_steps;
            if !S::RECORDS_BLOCKED {
                let mut open_m = !blocked_dirs;
                while open_m != 0 {
                    let i = open_m.trailing_zeros() as usize;
                    open_m &= open_m - 1;
                    let pos = (center + OFFSETS[i]) as usize;
                    debug_assert!(pos < TILE_CELLS as usize);
                    let slot = unsafe { slots.get_unchecked_mut(pos) };
                    if slot.parent & CLOSED_BIT32 != 0 {
                        continue;
                    }
                    let (dx, dy) = DIRECTIONS[i];
                    let x = current.gx + dx;
                    let y = current.gy + dy;
                    let base = moves[i] + turns[i] + penalties[i];
                    let floor_cost = moves[i] / 10;
                    let new_g = if IS_PLAIN {
                        if slot.g <= g {
                            continue;
                        }
                        let cost = base.clamp(floor_cost, i32::MAX as i64);
                        let ng = g.saturating_add(cost as i32);
                        if ng >= slot.g {
                            continue;
                        }
                        ng
                    } else {
                        let min_cost = if NONNEG_PROX {
                            base.clamp(floor_cost, i32::MAX as i64) as i32
                        } else {
                            floor_cost.clamp(0, i32::MAX as i64) as i32
                        };
                        if g.saturating_add(min_cost) >= slot.g {
                            continue;
                        }
                        let cost = (base + proximity(x, y)).clamp(floor_cost, i32::MAX as i64);
                        let ng = g.saturating_add(cost as i32);
                        if ng >= slot.g {
                            continue;
                        }
                        ng
                    };
                    if slot.g != i32::MAX {
                        sink.on_revisit();
                    }
                    *slot = NodeSlot { g: new_g, parent: current_idx, steps };
                    if track_lv {
                        unsafe { *tile.last_via.get_unchecked_mut(pos) = center_last_via; }
                    }
                    let h = ph.eval(x, y);
                    self.open_set.push_parts(
                        new_g.saturating_add(h),
                        new_g,
                        base_idx | pos as u32,
                        self.counter,
                    );
                    self.counter += 1;
                    sink.on_push();
                }
            } else {
                for (i, &(dx, dy)) in DIRECTIONS.iter().enumerate() {
                    let is_blk = (blocked_dirs & (1u8 << i)) != 0;
                    let pos = (center + OFFSETS[i]) as usize;
                    debug_assert!(pos < TILE_CELLS as usize);
                    let slot = unsafe { slots.get_unchecked_mut(pos) };
                    if slot.parent & CLOSED_BIT32 != 0 {
                        continue;
                    }
                    let x = current.gx + dx;
                    let y = current.gy + dy;
                    if is_blk {
                        sink.on_blocked(x, y, current.layer);
                        continue;
                    }
                    let base = moves[i] + turns[i] + penalties[i];
                    let floor_cost = moves[i] / 10;
                    let new_g = if IS_PLAIN {
                        if slot.g <= g {
                            continue;
                        }
                        let cost = base.clamp(floor_cost, i32::MAX as i64);
                        let ng = g.saturating_add(cost as i32);
                        if ng >= slot.g {
                            continue;
                        }
                        ng
                    } else {
                        let min_cost = if NONNEG_PROX {
                            base.clamp(floor_cost, i32::MAX as i64) as i32
                        } else {
                            floor_cost.clamp(0, i32::MAX as i64) as i32
                        };
                        if g.saturating_add(min_cost) >= slot.g {
                            continue;
                        }
                        let cost = (base + proximity(x, y)).clamp(floor_cost, i32::MAX as i64);
                        let ng = g.saturating_add(cost as i32);
                        if ng >= slot.g {
                            continue;
                        }
                        ng
                    };
                    if slot.g != i32::MAX {
                        sink.on_revisit();
                    }
                    *slot = NodeSlot { g: new_g, parent: current_idx, steps };
                    if track_lv {
                        unsafe { *tile.last_via.get_unchecked_mut(pos) = center_last_via; }
                    }
                    let h = ph.eval(x, y);
                    self.open_set.push_parts(
                        new_g.saturating_add(h),
                        new_g,
                        base_idx | pos as u32,
                        self.counter,
                    );
                    self.counter += 1;
                    sink.on_push();
                }
            }
        } else {
            self.expand_interior_multibox::<S, NONNEG_PROX, IS_PLAIN>(
                router, sink, current, current_idx, g, next_steps, prev_oct, blocked_dirs, proximity,
            );
        }
    }

    #[inline(never)]
    fn expand_interior_multibox<S: SearchSink, const NONNEG_PROX: bool, const IS_PLAIN: bool>(
        &mut self,
        router: &GridRouter,
        sink: &mut S,
        current: &GridState,
        current_idx: u32,
        g: i32,
        next_steps: i32,
        prev_oct: usize,
        blocked_dirs: u8,
        proximity: impl Fn(i32, i32) -> i64,
    ) {
        const OFFSETS: [i32; 8] = [1, -63, -64, -65, -1, 63, 64, 65];
        let layer = current.layer as usize;
        let moves = &self.move_cost_tbl[layer];
        let turns = &self.turn_cost_tbl[prev_oct];
        let penalties = &self.dir_pen_tbl[layer];
        let center = (current_idx & 4095) as i32;
        let base_idx = current_idx & !4095;
        let mut interior_h: Option<InteriorHeuristic> = None;
        let track_lv = self.store.track_last_via;
        let tile = unsafe { self.store.tiles.get_unchecked_mut((current_idx >> 12) as usize) };
        let center_last_via = if track_lv {
            unsafe { *tile.last_via.get_unchecked(center as usize) }
        } else {
            NO_LAST_VIA
        };
        let slots = &mut tile.slots;
        let steps = next_steps;
        for (i, &(dx, dy)) in DIRECTIONS.iter().enumerate() {
            let is_blk = (blocked_dirs & (1u8 << i)) != 0;
            if !S::RECORDS_BLOCKED && is_blk {
                continue;
            }
            let pos = (center + OFFSETS[i]) as usize;
            debug_assert!(pos < TILE_CELLS as usize);
            let slot = unsafe { slots.get_unchecked_mut(pos) };
            if slot.parent & CLOSED_BIT32 != 0 {
                continue;
            }
            let x = current.gx + dx;
            let y = current.gy + dy;
            if is_blk {
                sink.on_blocked(x, y, current.layer);
                continue;
            }
            let base = moves[i] + turns[i] + penalties[i];
            let floor_cost = moves[i] / 10;
            let new_g = if IS_PLAIN {
                if slot.g <= g {
                    continue;
                }
                let cost = base.clamp(floor_cost, i32::MAX as i64);
                let ng = g.saturating_add(cost as i32);
                if ng >= slot.g {
                    continue;
                }
                ng
            } else {
                let min_cost = if NONNEG_PROX {
                    base.clamp(floor_cost, i32::MAX as i64) as i32
                } else {
                    floor_cost.clamp(0, i32::MAX as i64) as i32
                };
                if g.saturating_add(min_cost) >= slot.g {
                    continue;
                }
                let cost = (base + proximity(x, y)).clamp(floor_cost, i32::MAX as i64);
                let ng = g.saturating_add(cost as i32);
                if ng >= slot.g {
                    continue;
                }
                ng
            };
            if slot.g != i32::MAX {
                sink.on_revisit();
            }
            *slot = NodeSlot { g: new_g, parent: current_idx, steps };
            if track_lv {
                unsafe { *tile.last_via.get_unchecked_mut(pos) = center_last_via; }
            }
            let ih = interior_h.get_or_insert_with(|| {
                self.heuristic.interior_for_pop(router, current.gx, current.gy, current.layer)
            });
            let h = match ih {
                InteriorHeuristic::Single(ph) => ph.eval(x, y),
                InteriorHeuristic::MultiBox(mb) => mb.eval(x, y),
                InteriorHeuristic::Slow => self.heuristic.estimate_slow(router, &GridState::new(x, y, current.layer)),
            };
            self.open_set.push_parts(
                new_g.saturating_add(h),
                new_g,
                base_idx | pos as u32,
                self.counter,
            );
            self.counter += 1;
            sink.on_push();
        }
    }

    /// Wave 61: Tight single-layer plain-mode loop for `route_path_only`.
    /// Handles 97% of pops (in-tile interior cells) directly without per-pop
    /// disabled-feature branches or enum dispatch, delegating tile-border pops
    /// to `self.step()` for 100% bit-exact path, iteration count, and exhaustion parity.
    fn try_run_plain_single_layer_only(
        &mut self,
        router: &GridRouter,
        obstacles: &GridObstacleMap,
    ) -> Option<(Option<Vec<(i32, i32, u8)>>, bool)> {
        if self.trace
            || self.base_iterations >= 30_000
            || self.iteration_ceiling > self.max_iterations
            || self.rate_window > 0
            || self.opts.collinear_vias
            || self.opts.via_exclusion_radius > 0
            || self.opts.norm_start_dir.is_some()
            || self.opts.norm_end_dir.is_some()
            || self.has_bga
            || self.neck_zone.active
            || self.source_coords.is_empty()
        {
            return None;
        }
        let only_layer = self.source_coords[0].2;
        let only_layer_u = only_layer as usize;
        if only_layer_u >= obstacles.num_layers
            || router.layer_forbidden(only_layer_u)
            || !self.via_destinations[only_layer_u].is_empty()
            || self.planar_mode[only_layer_u] != PlanarMode::Plain
            || self.opts.track_margin.at(only_layer_u) > 0.0
        {
            return None;
        }
        if !self.source_coords.iter().all(|&(_, _, l)| l == only_layer) {
            return None;
        }

        let has_st_here = if only_layer_u < 64 {
            (self.st_cells_mask >> only_layer_u) & 1 != 0
        } else {
            only_layer_u < obstacles.source_target_cells.len()
                && !obstacles.source_target_cells[only_layer_u].is_empty()
        };
        let mut sink = crate::types::NullSink;

        loop {
            let (_cur_k, cur_v) = match self.open_set.peek_raw() {
                Some(kv) => kv,
                None => return Some((None, true)),
            };
            let current_idx = unpack_open_node_idx(cur_v);
            if self.store.is_closed_unchecked(current_idx) {
                self.open_set.pop_discard();
                continue;
            }
            let (_, cgx, cgy, clayer) = self.store.is_closed_and_coords(current_idx);
            if self.iterations >= self.max_iterations {
                return Some((None, false));
            }
            let all_in_node_tile = ((cgx & 63) as u32).wrapping_sub(1) < 62
                && ((cgy & 63) as u32).wrapping_sub(1) < 62;
            if !all_in_node_tile {
                match self.step(router, obstacles, &mut sink) {
                    SearchStep::Found(goal_idx, _g) => {
                        return Some((Some(self.store.reconstruct_path(goal_idx)), false));
                    }
                    SearchStep::Exhausted => return Some((None, true)),
                    SearchStep::IterationCap => return Some((None, false)),
                    SearchStep::Progress | SearchStep::Skipped => continue,
                }
            }

            let Some(mask) = obstacles.hoist_blocked_3x3(cgx, cgy, only_layer_u) else {
                match self.step(router, obstacles, &mut sink) {
                    SearchStep::Found(goal_idx, _g) => {
                        return Some((Some(self.store.reconstruct_path(goal_idx)), false));
                    }
                    SearchStep::Exhausted => return Some((None, true)),
                    SearchStep::IterationCap => return Some((None, false)),
                    SearchStep::Progress | SearchStep::Skipped => continue,
                }
            };

            self.open_set.pop_discard();
            self.iterations += 1;

            let current = GridState::new(cgx, cgy, clayer);
            let current_key = current.as_key();
            let is_target = if self.single_target_key != u64::MAX {
                current_key == self.single_target_key
            } else {
                cgx >= self.target_min_x
                    && cgx <= self.target_max_x
                    && cgy >= self.target_min_y
                    && cgy <= self.target_max_y
                    && self.target_set.contains(&current_key)
            };
            if is_target {
                return Some((Some(self.store.reconstruct_path(current_idx)), false));
            }

            let g = unpack_open_g(cur_v);
            let (cur_parent, cur_steps, _last_via) = self.store.close_and_read(current_idx);
            let prev_oct = match cur_parent {
                Some(parent_idx) => {
                    let (pdx, pdy) = if (parent_idx >> 12) == (current_idx >> 12) {
                        (
                            ((current_idx & 63) as i32) - ((parent_idx & 63) as i32),
                            (((current_idx >> 6) & 63) as i32) - (((parent_idx >> 6) & 63) as i32),
                        )
                    } else {
                        let (px, py, _) = self.store.coords(parent_idx);
                        (cgx - px, cgy - py)
                    };
                    prev_oct_from_delta(pdx, pdy)
                }
                None => 8,
            };

            let mut blocked_dirs = 0u8;
            if mask != 0 {
                for (i, &(dx, dy)) in DIRECTIONS.iter().enumerate() {
                    if mask & (1 << DIR_MASK3X3_BIT[i]) != 0
                        && !(has_st_here
                            && obstacles.source_target_cells[only_layer_u]
                                .contains(&pack_xy(cgx + dx, cgy + dy)))
                    {
                        blocked_dirs |= 1 << i;
                    }
                }
            }
            self.expand_interior::<_, true, true>(router, &mut sink, &current, current_idx, g, cur_steps + 1, prev_oct, blocked_dirs, |_, _| 0);
        }
    }

    /// Pop and process one open-set entry.
    pub(crate) fn step<S: SearchSink>(
        &mut self,
        router: &GridRouter,
        obstacles: &GridObstacleMap,
        sink: &mut S,
    ) -> SearchStep {
        let (cur_raw_key, cur_raw_val) = match self.open_set.peek_raw() {
            Some(kv) => kv,
            None => return SearchStep::Exhausted,
        };
        let current_idx = unpack_open_node_idx(cur_raw_val);
        // Skip stale duplicate pops BEFORE decoding coords or spending iteration budget
        // so the iteration counter measures real expansions and a stale-only heap
        // drains cleanly to Exhausted instead of falsely reporting IterationCap.
        let Some((raw_parent, current_steps, cgx, cgy, clayer)) = self.store.peek_slot_if_open(current_idx) else {
            self.open_set.pop_discard();
            sink.on_duplicate_skip();
            return SearchStep::Skipped;
        };
        // Check iteration cap BEFORE popping the live entry so a paused probe
        // search can resume cleanly without losing any frontier node.
        if self.iterations >= self.max_iterations && !self.extend_budget() {
            return SearchStep::IterationCap;
        }
        self.open_set.pop_discard();
        self.iterations += 1;
        // Word-parallel 64x64 bidirectional reachability check once at >= 6,000 iters
        // (strictly after the 5,000-iter probe) on larger searches: provably detects
        // disconnected islands/halves (including dilated wide-net margins) instead of
        // burning 100k-1.5M A* iterations.
        if self.iterations >= 8_000
            && !self.reachability_checked
            && self.base_iterations >= 30_000
        {
            self.reachability_checked = true;
            let mut forb_mask = 0u64;
            for l in 0..obstacles.num_layers.min(64) {
                if router.layer_forbidden(l) {
                    forb_mask |= 1u64 << l;
                }
            }
            let margins = self.opts.reachability_margins(obstacles.num_layers, &self.neck_zone);
            if let BitsetReachability::Unreachable(perim) = obstacles.check_bitset_reachability(
                &self.source_coords,
                &self.target_coords,
                forb_mask,
                self.opts.via_rung,
                &margins,
            ) {
                for (bx, by, bl) in perim {
                    sink.on_blocked(bx, by, bl);
                }
                return SearchStep::Exhausted;
            }
        }
        // #529 first-tranche reference snapshot
        if self.iterations >= self.snapshot_at {
            self.tranche_ref_h = self.best_h;
            self.snapshot_at = u32::MAX;
        }

        let current = GridState::new(cgx, cgy, clayer);
        let current_key = current.as_key();
        let g = unpack_open_g(cur_raw_val);
        sink.on_expand();

        // #529 closest approach: h = f - g of the expanded node is its
        // estimated cost-to-go, free at pop time. Cost-to-go (not geometric
        // distance) so wrong-layer-over-the-target correctly reads as "not
        // there yet".
        let h_now = unpack_open_f(cur_raw_key).saturating_sub(g);
        if h_now < self.best_h {
            self.best_h = h_now;
        }

        // Check if reached target (zero-hash fast path for single-target & out-of-bbox)
        let is_target = if self.single_target_key != u64::MAX {
            current_key == self.single_target_key
        } else {
            current.gx >= self.target_min_x
                && current.gx <= self.target_max_x
                && current.gy >= self.target_min_y
                && current.gy <= self.target_max_y
                && self.target_set.contains(&current_key)
        };
        if is_target {
            // In soft-direction mode (direction_soft_penalty > 0), arrival is
            // always legal (direction mismatch was already priced on the edge).
            let arrival_ok = if self.opts.direction_soft_penalty > 0 {
                true
            } else if let Some((end_dx, end_dy)) = self.opts.norm_end_dir {
                if let Some(parent_idx) = self.store.parent(current_idx) {
                    let (px, py, _) = self.store.coords(parent_idx);
                    let arrive_dx = (current.gx as i64 - px as i64) as f64;
                    let arrive_dy = (current.gy as i64 - py as i64) as f64;
                    let arrive_len = arrive_dx.hypot(arrive_dy);
                    if arrive_len > 0.0 {
                        // Arrival direction must be within ±120° of the required end
                        // direction: cos(120°) = -0.5, so the dot must be >= -0.5
                        let dot = (arrive_dx / arrive_len) * end_dx + (arrive_dy / arrive_len) * end_dy;
                        dot >= -0.5
                    } else {
                        true // Same position as parent (via), allow it
                    }
                } else {
                    true // No parent (source is target), allow it
                }
            } else {
                true // No end direction constraint
            };

            if arrival_ok {
                return SearchStep::Found(current_idx, g);
            }
            // Arrival direction not ok - DON'T close, allow reaching from another direction
            return SearchStep::Skipped;
        }

        let cur_last_via = self.store.mark_closed_and_last_via(current_idx);
        let rp = raw_parent & PARENT_MASK32;
        let cur_parent = if rp != NO_PARENT32 { Some(rp) } else { None };

        // Via direction constraints for diff pair routing (collinear_vias mode):
        // 1. Just came through a via: must continue in the exact pre-via direction
        // 2. One step after a via exit: must stay within ±45° of the pre-via direction
        let (required_direction, allowed_45deg_from): (Option<(i32, i32)>, Option<(i32, i32)>) =
            if self.opts.collinear_vias {
                router.get_via_direction_constraints(&self.store, current_idx, &current)
            } else {
                (None, None)
            };

        // Current node's via list for exclusion checking
        let current_vias: Vec<(i32, i32)> = if self.opts.via_exclusion_radius > 0 {
            self.path_vias.get(&current_key).cloned().unwrap_or_default()
        } else {
            Vec::new()
        };

        let cur_tile_idx = (current_idx >> 12) as usize;
        let cur_tx = current.gx >> TILE_BITS;
        let cur_ty = current.gy >> TILE_BITS;

        // Previous direction (parent -> current) for turn cost calculation.
        // Wave 43: Same-tile parent (~97% of pops) derives (pdx, pdy) directly
        // from node indices without loading `self.store.tiles[parent_tile]`.
        let prev_oct_fast: usize = match cur_parent {
            Some(parent_idx) => {
                let (pdx, pdy) = if (parent_idx >> 12) == (current_idx >> 12) {
                    (
                        ((current_idx & 63) as i32) - ((parent_idx & 63) as i32),
                        (((current_idx >> 6) & 63) as i32) - (((parent_idx >> 6) & 63) as i32),
                    )
                } else {
                    let (px, py, _) = self.store.coords(parent_idx);
                    (current.gx - px, current.gy - py)
                };
                prev_oct_from_delta(pdx, pdy)
            }
            None => 8,
        };

        let cur_layer_u = current.layer as usize;
        let has_attr_pot = router.attraction_potential > 0;
        let cur_phi = if has_attr_pot {
            router.path_attraction_potential(current.gx, current.gy, current.layer) as i64
        } else {
            0
        };

        let p_tx = current.gx >> 4;
        let p_ty = current.gy >> 4;
        let cur_stub_tile = if self.has_stub_prox {
            obstacles.stub_proximity.tile_slice(p_tx, p_ty)
        } else {
            None
        };

        // Expand neighbors - 8 directions.
        // S6: the layer_forbidden(current.layer) test is hoisted out of the
        // direction loop (G2: no track on a forbidden source layer).
        'planar: {
            if router.layer_forbidden(cur_layer_u) {
                break 'planar;
            }
            let raw_layer_margin = self.opts.track_margin.at(cur_layer_u);
            let layer_margin = if raw_layer_margin > 0.0 { raw_layer_margin } else { 0.0 };
            let soft_dir_pen = self.opts.direction_soft_penalty as i64;
            let all_in_node_tile = ((current.gx & 63) as u32).wrapping_sub(1) < 62
                && ((current.gy & 63) as u32).wrapping_sub(1) < 62;
            let has_st_here = if cur_layer_u < 64 {
                (self.st_cells_mask >> cur_layer_u) & 1 != 0
            } else {
                cur_layer_u < obstacles.source_target_cells.len()
                    && !obstacles.source_target_cells[cur_layer_u].is_empty()
            };
            let mode = self.planar_mode[cur_layer_u];
            let has_valid_layer = cur_layer_u < obstacles.num_layers;
            let near_bga = self.has_bga && obstacles.is_near_bga_zone(current.gx, current.gy);
            let neck_near_cur = self.neck_zone.active
                && (current.gx as i64) >= (self.neck_zone.min_x as i64) - 1
                && (current.gx as i64) <= (self.neck_zone.max_x as i64) + 1
                && (current.gy as i64) >= (self.neck_zone.min_y as i64) - 1
                && (current.gy as i64) <= (self.neck_zone.max_y as i64) + 1;
            let end_dir_near_cur = self.opts.norm_end_dir.is_some()
                && self.target_min_x <= self.target_max_x
                && (current.gx as i64) >= (self.target_min_x as i64) - 1
                && (current.gx as i64) <= (self.target_max_x as i64) + 1
                && (current.gy as i64) >= (self.target_min_y as i64) - 1
                && (current.gy as i64) <= (self.target_max_y as i64) + 1;
            let start_dir_active = self.opts.norm_start_dir.is_some()
                && current_steps < self.opts.direction_steps;
            let hoisted_mask3x3: Option<u16> = if has_valid_layer
                && !near_bga
                && (!(layer_margin > 0.0) || (neck_near_cur && !(self.opts.neck_margin > 0.0)))
            {
                obstacles.hoist_blocked_3x3(current.gx, current.gy, cur_layer_u)
            } else {
                None
            };

            let all_in_prox_tile = ((current.gx & 15) as u32).wrapping_sub(1) < 14
                && ((current.gy & 15) as u32).wrapping_sub(1) < 14;
            let has_lprox = if cur_layer_u < 64 {
                (self.layer_prox_mask >> cur_layer_u) & 1 != 0
            } else {
                obstacles.has_layer_proximity(cur_layer_u)
            };
            let cur_lprox_tile = if has_lprox && cur_layer_u < obstacles.layer_proximity_costs.len() {
                obstacles.layer_proximity_costs[cur_layer_u].tile_slice(p_tx, p_ty)
            } else {
                None
            };
            let cur_base_lprox_tile = if has_lprox {
                obstacles.base_layer_proximity_tile(cur_layer_u, p_tx, p_ty)
            } else {
                None
            };
            let cur_bga_col_tile = if has_lprox {
                obstacles.bga_ball_column_tile(p_tx, p_ty)
            } else {
                None
            };
            let bga_exempt_net = obstacles.bga_ball_exempt_net;
            // Wave 76B: Gate on precomputed `exempt_layer_mask` AND defer the 192B
            // stack array initialization until the first entry hits `(p_tx, p_ty)`.
            let has_ex_here = if cur_layer_u < 64 {
                (self.exempt_layer_mask >> cur_layer_u) & 1 != 0
            } else {
                !obstacles.exempt_proximity_entries.is_empty()
            };
            let cur_ex_hoist: Option<([(&[i32; 256], Option<&[u64; 4]>); 12], u8, bool)> =
                if has_lprox && has_ex_here {
                    let mut out: Option<([(&[i32; 256], Option<&[u64; 4]>); 12], u8, bool)> = None;
                    let mut ptkey_opt: Option<u64> = None;
                    for entry in &obstacles.exempt_proximity_entries {
                        if entry.skips_layer(cur_layer_u) {
                            continue;
                        }
                        if let Some(tile) = entry
                            .layers
                            .get(cur_layer_u)
                            .and_then(|m| m.tile_slice(p_tx, p_ty))
                        {
                            let ptkey = *ptkey_opt.get_or_insert_with(|| pack_xy(p_tx, p_ty));
                            let (tiles, n, overflow) = out.get_or_insert_with(|| (
                                [(&crate::obstacle_map::EMPTY_PROX_TILE, None); 12],
                                0u8,
                                false,
                            ));
                            if (*n as usize) < 12 {
                                let ex_m = entry
                                    .exempt_tiles
                                    .get(cur_layer_u)
                                    .and_then(|em| em.get(&ptkey));
                                tiles[*n as usize] = (tile, ex_m);
                                *n += 1;
                            } else {
                                *overflow = true;
                                break;
                            }
                        }
                    }
                    out
                } else {
                    None
                };
            let has_lane_price = !router.lane_path.is_empty();
            let cur_attr_tile = if self.has_vert_attr && self.has_attr_field && !self.has_bga
                && cur_layer_u < obstacles.attraction_field.len()
            {
                obstacles.attraction_field[cur_layer_u].tile_slice(p_tx, p_ty)
            } else {
                None
            };
            let has_path_attr = !router.attraction_path.is_empty();
            let prev_oct = prev_oct_fast;
            let has_stub_prox = self.has_stub_prox;
            let prox_simple = cur_ex_hoist.is_none() && cur_bga_col_tile.is_none();
            let cur_ex_ref = cur_ex_hoist.as_ref();
            if all_in_node_tile
                && mode != PlanarMode::General
                && required_direction.is_none()
                && allowed_45deg_from.is_none()
                && !start_dir_active
                && !end_dir_near_cur
            {
                if let Some(mask) = hoisted_mask3x3 {
                    // Resolve exemptions once. Report blocks in the neighbor loop
                    // only after checking closed, just like the general path.
                    let mut blocked_dirs = MASK3X3_TO_DIRS[(mask & 0x1FF) as usize];
                    if has_st_here && blocked_dirs != 0 {
                        let st_set = &obstacles.source_target_cells[cur_layer_u];
                        let mut bm = blocked_dirs;
                        while bm != 0 {
                            let i = bm.trailing_zeros() as usize;
                            bm &= bm - 1;
                            let (dx, dy) = DIRECTIONS[i];
                            if st_set.contains(&pack_xy(current.gx + dx, current.gy + dy)) {
                                blocked_dirs &= !(1u8 << i);
                            }
                        }
                    }
                    let next_steps = current_steps + 1;
                    let has_stub_exempt = self.has_stub_exempt;
                    let empty_prox_tile = prox_simple
                        && all_in_prox_tile
                        && cur_stub_tile.is_none()
                        && cur_lprox_tile.is_none()
                        && cur_base_lprox_tile.is_none();
                    match mode {
                        PlanarMode::Plain => {
                            self.expand_interior::<_, true, true>(router, sink, &current, current_idx, g, next_steps, prev_oct,
                                                 blocked_dirs, |_, _| 0);
                        }
                        PlanarMode::Proximity => {
                            if empty_prox_tile {
                                self.expand_interior::<_, true, true>(router, sink, &current, current_idx, g, next_steps, prev_oct,
                                                     blocked_dirs, |_, _| 0);
                            } else if prox_simple && all_in_prox_tile && !has_stub_exempt {
                                let stub_t = cur_stub_tile.unwrap_or(&crate::obstacle_map::EMPTY_PROX_TILE);
                                let lprox_t = cur_lprox_tile.unwrap_or(&crate::obstacle_map::EMPTY_PROX_TILE);
                                let base_t = cur_base_lprox_tile.unwrap_or(&crate::obstacle_map::EMPTY_PROX_TILE);
                                self.expand_interior::<_, true, false>(router, sink, &current, current_idx, g, next_steps, prev_oct,
                                                     blocked_dirs, |x, y| {
                                    let ps = (((y & 15) << 4) | (x & 15)) as usize;
                                    (stub_t[ps] as i64) + (lprox_t[ps].max(base_t[ps]) as i64)
                                });
                            } else {
                                self.expand_interior::<_, true, false>(router, sink, &current, current_idx, g, next_steps, prev_oct,
                                                     blocked_dirs, |x, y| {
                                    eval_prox_inline(
                                        obstacles, cur_stub_tile, cur_lprox_tile, cur_base_lprox_tile,
                                        cur_bga_col_tile, cur_ex_ref, prox_simple, all_in_prox_tile,
                                        p_tx, p_ty, cur_layer_u, has_stub_prox, has_stub_exempt, has_lprox,
                                        bga_exempt_net, x, y,
                                    ).1
                                });
                            }
                        }
                        PlanarMode::ProxAttr => {
                            if empty_prox_tile && cur_attr_tile.is_none() {
                                self.expand_interior::<_, true, true>(router, sink, &current, current_idx, g, next_steps, prev_oct,
                                                     blocked_dirs, |_, _| 0);
                            } else if prox_simple && all_in_prox_tile && !has_stub_exempt {
                                let stub_t = cur_stub_tile.unwrap_or(&crate::obstacle_map::EMPTY_PROX_TILE);
                                let lprox_t = cur_lprox_tile.unwrap_or(&crate::obstacle_map::EMPTY_PROX_TILE);
                                let base_t = cur_base_lprox_tile.unwrap_or(&crate::obstacle_map::EMPTY_PROX_TILE);
                                if let Some(attr_t) = cur_attr_tile {
                                    self.expand_interior::<_, false, false>(router, sink, &current, current_idx, g, next_steps, prev_oct,
                                                         blocked_dirs, |x, y| {
                                        let ps = (((y & 15) << 4) | (x & 15)) as usize;
                                        let stub_raw = stub_t[ps];
                                        let prox = (stub_raw as i64) + (lprox_t[ps].max(base_t[ps]) as i64);
                                        let attr = if stub_raw > 0 { 0i64 } else { attr_t[ps] as i64 };
                                        prox - attr
                                    });
                                } else {
                                    self.expand_interior::<_, true, false>(router, sink, &current, current_idx, g, next_steps, prev_oct,
                                                         blocked_dirs, |x, y| {
                                        let ps = (((y & 15) << 4) | (x & 15)) as usize;
                                        (stub_t[ps] as i64) + (lprox_t[ps].max(base_t[ps]) as i64)
                                    });
                                }
                            } else {
                                self.expand_interior::<_, false, false>(router, sink, &current, current_idx, g, next_steps, prev_oct,
                                                     blocked_dirs, |x, y| {
                                    let (stub_raw, prox, same_ptile, p_slot) = eval_prox_inline(
                                        obstacles, cur_stub_tile, cur_lprox_tile, cur_base_lprox_tile,
                                        cur_bga_col_tile, cur_ex_ref, prox_simple, all_in_prox_tile,
                                        p_tx, p_ty, cur_layer_u, has_stub_prox, has_stub_exempt, has_lprox,
                                        bga_exempt_net, x, y,
                                    );
                                    let attr = if stub_raw > 0 {
                                        0i64
                                    } else if same_ptile {
                                        cur_attr_tile.map_or(0, |t| t[p_slot]) as i64
                                    } else if cur_layer_u < obstacles.attraction_field.len() {
                                        obstacles.attraction_field[cur_layer_u].get(x, y) as i64
                                    } else {
                                        0i64
                                    };
                                    prox - attr
                                });
                            }
                        }
                        PlanarMode::General => unreachable!(),
                    }
                    break 'planar;
                }
            }

            let move_costs = &self.move_cost_tbl[cur_layer_u];
            let direction_costs = &self.dir_pen_tbl[cur_layer_u];
            let turn_costs = &self.turn_cost_tbl[prev_oct];
            let hoisted_dil: Option<(usize, bool, Option<i32>)> = if has_valid_layer
                && layer_margin > 0.0
                && layer_margin.is_finite()
                && layer_margin <= 32.0
                && all_in_node_tile
                && !neck_near_cur
            {
                let view = self.obs_view.get_or_insert_with(|| DilatedObstacleView::new(obstacles));
                Some(view.hoist_tile_step(obstacles, current.gx, current.gy, cur_layer_u, layer_margin))
            } else {
                None
            };

            for (dir_idx, &(dx, dy)) in DIRECTIONS.iter().enumerate() {
                // Just came through a via: only the exact pre-via direction is allowed
                if let Some((req_dx, req_dy)) = required_direction {
                    if dx != req_dx || dy != req_dy {
                        continue;
                    }
                }
                // One step after a via exit: within ±45° of the pre-via direction
                else if let Some((base_dx, base_dy)) = allowed_45deg_from {
                    if !GridRouter::is_within_45_degrees(dx, dy, base_dx, base_dy) {
                        continue;
                    }
                }

                // Start direction constraint / soft guidance for the first N steps
                let mut start_end_dir_penalty = 0i64;
                if let Some((start_dx, start_dy)) = self.opts.norm_start_dir {
                    if current_steps < self.opts.direction_steps
                        && !GridRouter::is_within_45_degrees(dx, dy, start_dx, start_dy) {
                        if soft_dir_pen > 0 {
                            let dot_i = dx * start_dx + dy * start_dy;
                            start_end_dir_penalty += if dot_i >= 0 {
                                soft_dir_pen / 2
                            } else {
                                soft_dir_pen
                            };
                        } else {
                            continue;
                        }
                    }
                }

                let ngx = current.gx + dx;
                let ngy = current.gy + dy;

                // Check closed set BEFORE obstacle sweep (Codex #3.2): an already-
                // closed neighbor can never be relaxed, saving redundant clearance checks.
                let same_tile = all_in_node_tile
                    || ((ngx >> TILE_BITS) == cur_tx && (ngy >> TILE_BITS) == cur_ty);
                let (existing_g, neighbor_closed) = if same_tile {
                    self.store.g_closed_in_tile(cur_tile_idx, ngx, ngy)
                } else {
                    self.store.g_closed_at(ngx, ngy, current.layer)
                };
                if neighbor_closed {
                    continue;
                }

                let neighbor = GridState::new(ngx, ngy, current.layer);
                let neighbor_key = neighbor.as_key();

                // Fix Codex #4.1 directional-goal poisoning: validate arrival
                // direction BEFORE relaxing a target slot so a cheap illegal
                // approach never writes `g` into the target and blocks legal paths!
                if end_dir_near_cur {
                  if let Some((end_dx, end_dy)) = self.opts.norm_end_dir {
                    let nb_is_target = if self.single_target_key != u64::MAX {
                        neighbor_key == self.single_target_key
                    } else {
                        self.target_set.contains(&neighbor_key)
                    };
                    if nb_is_target {
                        let arrive_len = (dx as f64).hypot(dy as f64);
                        let dot = (dx as f64 / arrive_len) * end_dx + (dy as f64 / arrive_len) * end_dy;
                        if soft_dir_pen > 0 {
                            if dot < -0.5 {
                                start_end_dir_penalty += soft_dir_pen;
                            } else if dot < 0.707 {
                                start_end_dir_penalty += soft_dir_pen / 2;
                            }
                        } else if dot < -0.5 {
                            continue;
                        }
                    }
                  }
                }

                // Two-zone endpoint-only necking: use neck_margin near anchors,
                // full track_margin along the trunk interior.
                let eff_margin = if neck_near_cur
                    && self.neck_zone.contains_either(current.gx, current.gy, ngx, ngy)
                {
                    layer_margin.min(self.opts.neck_margin)
                } else {
                    layer_margin
                };

                // Hoisted 3x3 bitmap (margin == 0) / hoisted dilated tile (margin > 0)
                // eliminates per-neighbor bounds/tile/stencil/current-point lookups.
                let seg_blocked = if !(eff_margin > 0.0) {
                    if !has_valid_layer {
                        true
                    } else if let Some(m3) = hoisted_mask3x3 {
                        if ((m3 >> DIR_MASK3X3_BIT[dir_idx]) & 1) != 0 {
                            !(has_st_here
                                && obstacles.source_target_cells[cur_layer_u]
                                    .contains(&pack_xy(ngx, ngy)))
                        } else {
                            false
                        }
                    } else {
                        obstacles.is_blocked_hoisted(ngx, ngy, cur_layer_u, near_bga, has_st_here)
                    }
                } else if let Some((didx, cur_pt_blk, diag_m)) = hoisted_dil {
                    self.obs_view
                        .as_mut()
                        .unwrap()
                        .segment_blocked_hoisted(
                            obstacles,
                            didx,
                            cur_pt_blk,
                            diag_m,
                            current.gx,
                            current.gy,
                            dx,
                            dy,
                            cur_layer_u,
                            eff_margin,
                        )
                } else {
                    self.obs_view
                        .get_or_insert_with(|| DilatedObstacleView::new(obstacles))
                        .segment_blocked(
                            obstacles,
                            current.gx,
                            current.gy,
                            ngx,
                            ngy,
                            cur_layer_u,
                            eff_margin,
                        )
                };
                if seg_blocked {
                    sink.on_blocked(ngx, ngy, current.layer);
                    continue;
                }

                // All edge costs are clamped nonnegative. Record blocked cells first.
                if existing_g <= g {
                    continue;
                }

                // Via exclusion - can't approach our own vias once we've moved away
                if self.opts.via_exclusion_radius > 0
                    && check_via_exclusion(ngx, ngy, current.gx, current.gy,
                                           &current_vias, self.opts.via_exclusion_radius) {
                    continue;
                }

                let move_cost = move_costs[dir_idx];
                let turn_cost = turn_costs[dir_idx];
                // Hoisted 16x16 tile lookup for stub & layer proximity + attraction
                let (stub_raw, proximity_cost, same_ptile, p_slot) = eval_prox_inline(
                    obstacles, cur_stub_tile, cur_lprox_tile, cur_base_lprox_tile,
                    cur_bga_col_tile, cur_ex_ref, prox_simple, all_in_prox_tile,
                    p_tx, p_ty, cur_layer_u, has_stub_prox, self.has_stub_exempt, has_lprox,
                    bga_exempt_net, ngx, ngy,
                );
                // Attraction bonus for positions aligned with tracks on other layers
                let attraction_bonus = if !self.has_vert_attr || stub_raw > 0 {
                    0i64
                } else if self.has_attr_field && !self.has_bga {
                    if same_ptile {
                        cur_attr_tile.map_or(0, |t| t[p_slot]) as i64
                    } else if cur_layer_u < obstacles.attraction_field.len() {
                        obstacles.attraction_field[cur_layer_u].get(ngx, ngy) as i64
                    } else {
                        0i64
                    }
                } else {
                    obstacles.get_cross_layer_attraction(
                        ngx, ngy, cur_layer_u,
                        router.vertical_attraction_radius, router.vertical_attraction_bonus) as i64
                };
                let direction_penalty = direction_costs[dir_idx];
                let path_discount_pct = if has_path_attr {
                    router.get_path_attraction_bonus(ngx, ngy, current.layer, dx, dy)
                } else {
                    0
                };
                let base_step = move_cost
                    .saturating_add(turn_cost)
                    .saturating_add(proximity_cost)
                    .saturating_add(direction_penalty)
                    .saturating_add(start_end_dir_penalty);
                let floor_step = move_cost / 10;
                let after_vert = base_step.saturating_sub(attraction_bonus).max(floor_step);
                let step_cost_i64 = if path_discount_pct == 0 {
                    after_vert
                } else {
                    (after_vert.saturating_mul((100 - path_discount_pct) as i64) / 100)
                        .max(floor_step)
                };
                let step_cost_i64 = if has_attr_pot {
                    let d_phi = router.path_attraction_potential(ngx, ngy, current.layer) as i64
                        - cur_phi;
                    step_cost_i64.saturating_sub(d_phi).max(floor_step)
                } else { step_cost_i64 };
                let step_cost_i64 = if has_lane_price {
                    step_cost_i64.saturating_add(router.lane_price(ngx, ngy, current.layer) as i64)
                } else { step_cost_i64 };
                let step_cost = step_cost_i64.clamp(0, i32::MAX as i64) as i32;
                let new_g = g.saturating_add(step_cost);

                if new_g < existing_g {
                    if existing_g != i32::MAX {
                        sink.on_revisit();
                    }
                    let neighbor_idx = if same_tile {
                        self.store.relax_in_tile(cur_tile_idx, ngx, ngy, new_g, current_idx, current_steps + 1)
                    } else {
                        self.store.relax(ngx, ngy, current.layer, new_g, current_idx, current_steps + 1)
                    };
                    if self.store.track_last_via {
                        self.store.set_last_via(neighbor_idx, cur_last_via);
                    }
                    // Propagate via list to neighbor (same vias since no layer change)
                    if self.opts.via_exclusion_radius > 0 {
                        self.path_vias.insert(neighbor_key, current_vias.clone());
                    }
                    let h = self.heuristic.estimate(router, &neighbor);
                    self.open_set.push_parts(
                        new_g.saturating_add(h), // B4: no i32 wrap on huge h
                        new_g,
                        neighbor_idx,
                        self.counter,
                    );
                    self.counter += 1;
                    sink.on_push();
                }
            }
        }

        let destinations = &self.via_destinations[cur_layer_u];
        if destinations.is_empty() {
            return SearchStep::Progress;
        }

        // Try via to other layers.
        let can_place_via = if self.opts.collinear_vias {
            if let Some(parent_idx) = self.store.parent(current_idx) {
                if let Some(grandparent_idx) = self.store.parent(parent_idx) {
                    if self.store.parent(grandparent_idx).is_none() {
                        false // Only 1 step before via - need at least 2
                    } else {
                        let (parent_x, parent_y, _) = self.store.coords(parent_idx);
                        let (gp_x, gp_y, _) = self.store.coords(grandparent_idx);
                        let prev_dx = parent_x - gp_x;
                        let prev_dy = parent_y - gp_y;
                        let approach_dx = current.gx - parent_x;
                        let approach_dy = current.gy - parent_y;
                        if (prev_dx != 0 || prev_dy != 0) && (approach_dx != 0 || approach_dy != 0) {
                            GridRouter::is_within_45_degrees(
                                approach_dx.signum(), approach_dy.signum(),
                                prev_dx.signum(), prev_dy.signum())
                        } else {
                            false
                        }
                    }
                } else {
                    false // No grandparent - too close to start
                }
            } else {
                false // No parent at all - this is a source node
            }
        } else {
            true
        };

        // Would this via be too close to existing vias in the path?
        let via_too_close = if self.opts.via_exclusion_radius > 0 {
            current_vias.iter().any(|&(vx, vy)| {
                let dist = (current.gx - vx).abs().max((current.gy - vy).abs());
                dist <= self.opts.via_exclusion_radius * 2 // Need 2x radius for via-via clearance
            })
        } else {
            false
        };

        let free_here = self.has_free_vias && obstacles.is_free_via(current.gx, current.gy);
        if can_place_via && (!via_too_close || free_here)
            && (free_here || !obstacles.is_via_blocked_rung_fast(
                current.gx, current.gy, self.opts.via_rung, self.has_static_via, self.has_bga
            )) {
            let in_neck_here = self.neck_zone.contains(current.gx, current.gy);
            // Soft short-dip via penalty: tax a 2nd non-free via placed within
            // `via_min_span_cells` Euclidean distance of the previous via on this path.
            let short_dip_pen = if !free_here
                && self.opts.via_min_span_cells > 0
                && self.opts.via_short_dip_penalty > 0
                && cur_last_via != NO_LAST_VIA
            {
                let dvx = current.gx as i64 - cur_last_via.0 as i64;
                let dvy = current.gy as i64 - cur_last_via.1 as i64;
                let span = self.opts.via_min_span_cells as i64;
                if dvx.saturating_mul(dvx).saturating_add(dvy.saturating_mul(dvy)) < span.saturating_mul(span) {
                    self.opts.via_short_dip_penalty
                } else {
                    0
                }
            } else {
                0
            };

            let via_prox = router.via_proximity_cost as i64;
            let stub_prox_here = if via_prox != 0 {
                if let Some(t) = cur_stub_tile {
                    let cur_p_slot = (((current.gy & 15) << 4) | (current.gx & 15)) as usize;
                    let raw = t[cur_p_slot];
                    if raw == 0 {
                        0
                    } else {
                        obstacles.apply_stub_exempt(current.gx, current.gy, raw) as i64
                    }
                } else {
                    0
                }
            } else {
                0
            };
            let transitions = if free_here {
                &self.free_via_trans[cur_layer_u]
            } else {
                &self.paid_via_trans[cur_layer_u]
            };
            let mut cell_probe_opt: Option<crate::obstacle_map::CellBlockProbe> = None;
            let mut via_col_h_opt: Option<Option<ViaColHeuristic>> = None;
            let can_lb_via = !has_attr_pot && via_prox >= 0;
            self.store.prepare_col(cur_tx, cur_ty, obstacles.num_layers);
            let cur_slot = (current_idx & 4095) as usize;

            for &layer in destinations {
                let layer_u = layer as usize;
                // Check closed set BEFORE destination-layer obstacle check (Codex #3.2)
                let (existing_g, neighbor_closed) = self.store.g_closed_in_col_slot(cur_slot, current.gx, current.gy, layer);
                if neighbor_closed {
                    continue;
                }

                let combined_via_cost = transitions[layer_u];
                // Wave 71A: Exact lower-bound g prune for via transitions.
                let min_via_edge = if can_lb_via {
                    combined_via_cost
                        .saturating_add(short_dip_pen as i64)
                        .clamp(0, i32::MAX as i64) as i32
                } else {
                    0
                };
                if !S::RECORDS_BLOCKED && can_lb_via && g.saturating_add(min_via_edge) >= existing_g {
                    continue;
                }

                let raw_base_m = self.opts.track_margin.at(layer_u);
                let base_m = if raw_base_m > 0.0 { raw_base_m } else { 0.0 };
                let eff_m = if in_neck_here {
                    base_m.min(self.opts.neck_margin)
                } else {
                    base_m
                };

                // Check if destination layer is blocked at this position (lazy hoisted probe for eff_m <= 0)
                let via_dest_blocked = if !(eff_m > 0.0) {
                    let has_st_dest = if layer_u < 64 {
                        (self.st_cells_mask >> layer_u) & 1 != 0
                    } else {
                        layer_u < obstacles.source_target_cells.len()
                            && !obstacles.source_target_cells[layer_u].is_empty()
                    };
                    let cell_probe = cell_probe_opt.get_or_insert_with(|| {
                        obstacles.cell_block_probe_fast(
                            current.gx, current.gy, self.has_bga, self.has_static_blocked,
                        )
                    });
                    cell_probe.is_blocked_at(obstacles, layer_u, has_st_dest)
                } else {
                    self.obs_view
                        .get_or_insert_with(|| DilatedObstacleView::new(obstacles))
                        .segment_blocked(
                            obstacles,
                            current.gx,
                            current.gy,
                            current.gx,
                            current.gy,
                            layer_u,
                            eff_m,
                        )
                };
                if via_dest_blocked {
                    sink.on_blocked(current.gx, current.gy, layer);
                    continue;
                }

                if existing_g <= g || (can_lb_via && g.saturating_add(min_via_edge) >= existing_g) {
                    continue;
                }
                let proximity_cost = if via_prox == 0 {
                    0
                } else {
                    let has_prox = if layer_u < 64 {
                        (self.layer_prox_mask >> layer_u) & 1 != 0
                    } else {
                        obstacles.has_layer_proximity(layer_u)
                    };
                    let dest = if has_prox {
                        obstacles.get_layer_proximity_cost(current.gx, current.gy, layer_u) as i64
                    } else {
                        0
                    };
                    (stub_prox_here + dest).saturating_mul(via_prox)
                };
                let via_shaping = if has_attr_pot {
                    router.path_attraction_potential(current.gx, current.gy, layer) as i64 - cur_phi
                } else { 0 };
                let via_edge = combined_via_cost
                    .saturating_add(short_dip_pen as i64)
                    .saturating_add(proximity_cost)
                    .saturating_sub(via_shaping)
                    .clamp(0, i32::MAX as i64) as i32;
                let new_g = g.saturating_add(via_edge);

                if new_g < existing_g {
                    if existing_g != i32::MAX {
                        sink.on_revisit();
                    }
                    let neighbor = GridState::new(current.gx, current.gy, layer);
                    let neighbor_key = neighbor.as_key();
                    let neighbor_idx = self.store.relax_in_col_slot(cur_slot, current.gx, current.gy, layer, new_g, current_idx, current_steps);
                    if self.store.track_last_via {
                        let next_last_via = if free_here { cur_last_via } else { (current.gx, current.gy) };
                        self.store.set_last_via(neighbor_idx, next_last_via);
                    }
                    // Track via positions (only real vias, not free vias at through-holes)
                    if self.opts.via_exclusion_radius > 0 {
                        if free_here {
                            self.path_vias.insert(neighbor_key, current_vias.clone());
                        } else {
                            let mut new_vias = current_vias.clone();
                            new_vias.push((current.gx, current.gy));
                            self.path_vias.insert(neighbor_key, new_vias);
                        }
                    }
                    let h = if self.heuristic.single.is_none() {
                        let vch = *via_col_h_opt.get_or_insert_with(|| {
                            ViaColHeuristic::build(&self.heuristic, router, current.gx, current.gy)
                        });
                        if let Some(v) = vch.and_then(|c| c.eval_layer(&self.heuristic, layer)) {
                            v
                        } else {
                            self.heuristic.estimate(router, &neighbor)
                        }
                    } else {
                        self.heuristic.estimate(router, &neighbor)
                    };
                    self.open_set.push_parts(
                        new_g.saturating_add(h), // B4: no i32 wrap on huge h
                        new_g,
                        neighbor_idx,
                        self.counter,
                    );
                    self.counter += 1;
                    sink.on_push();
                }
            }
        }

        SearchStep::Progress
    }
}

/// Grid A* Router
#[pyclass]
pub struct GridRouter {
    via_cost: i32,
    h_weight: f32,
    turn_cost: i32,
    via_proximity_cost: i32,  // Multiplier on graded proximity cost when placing vias (0 = no extra cost)
    vertical_attraction_radius: i32,  // Grid units for cross-layer attraction lookup (0 = disabled)
    vertical_attraction_bonus: i32,   // Cost reduction for positions aligned with other-layer tracks
    layer_costs: Vec<i32>,  // Per-layer cost multipliers (1000 = 1.0x, 1500 = 1.5x penalty)
    proximity_heuristic_cost: i32,  // Expected proximity cost per grid step (added to heuristic)
    layer_direction_preferences: Vec<u8>,  // Per-layer direction preference (0=horizontal, 1=vertical, 255=none)
    direction_preference_cost: i32,  // Cost penalty for non-preferred direction moves
    // Bus routing: attraction to a previously routed path (same layer only)
    // Stores path with direction vectors: (gx, gy, layer, dx, dy) where dx,dy are normalized direction
    attraction_path: Vec<(i32, i32, u8, i8, i8)>,  // Path to attract to with direction
    attraction_radius: i32,  // Grid units for attraction (0 = disabled)
    attraction_bonus: i32,   // Cost reduction when moving parallel to path (same layer)
    // Fraction (percent) of the attraction bonus granted on layers OTHER
    // than the path point's layer (issue #296 R9 phase B: a bus corridor
    // must survive a via transition -- with 0 the river loses all guidance
    // the moment a member changes layer). 0 = same-layer only (legacy).
    attraction_cross_layer_pct: i32,
    // Spatial POINT index for the attraction path (soft-knobs P2): bucket
    // (bx, by, layer=254 wildcard) -> indices into attraction_path. The old
    // membership-only hash still forced a linear scan of the WHOLE path per
    // candidate move; the index bounds each lookup to the nearby points.
    attraction_path_buckets: FxHashMap<u64, Vec<u32>>,
    // #656 potential-based path attraction (0 = off / legacy discount
    // only). Strength in cost units of the potential's PEAK: a state on
    // the lane, on the lane's layer, holds potential `attraction_potential`;
    // it falls off quadratically to 0 at attraction_radius, and off-layer
    // states hold attraction_cross_layer_pct percent of the same-layer
    // value. Search edges are charged (cost - (phi(next) - phi(prev))),
    // floored positive -- so ANY cycle has strictly positive cost (loop
    // farming is impossible by construction, not by tuning), staying at
    // constant potential earns nothing per step (no meander reward), and
    // a via ONTO the lane's layer collects a one-time potential jump that
    // can genuinely compete with via_cost -- the capability no bounded
    // per-step discount has.
    attraction_potential: i32,
    /// Whether the most recent search terminated via open-set exhaustion (true)
    /// rather than Found or IterationCap (false). Exposed via `last_search_exhausted()`.
    last_exhausted: AtomicBool,
    /// Pro-PCB defaults (overridable per call via kwargs or via setter methods).
    via_min_span_cells: i32,
    via_short_dip_penalty: i32,
    neck_margin: f64,
    neck_radius_cells: i32,
    direction_soft_penalty: i32,
    /// Upstream off-lane pricing (`1bc3c0803`): scalar field penalizing steps
    /// outside `lane_free` (ramping over `lane_ramp` to `lane_prices[layer]`).
    lane_path: Vec<(i32, i32, u8)>,
    lane_free: i32,
    lane_ramp: i32,
    lane_prices: Vec<i32>,
    lane_buckets: FxHashMap<u64, Vec<u32>>,
}

impl GridRouter {
    /// Deterministic fingerprint of all routing-relevant `GridRouter` fields,
    /// used by `FrontierSearch::run` to reject resuming against a mutated or
    /// mismatched router instance.
    pub(crate) fn param_sig(&self) -> u64 {
        let mut h: u64 = 0x517C_C1B7_2722_0A95;
        #[inline]
        fn mix(h: &mut u64, v: u64) {
            *h ^= v;
            *h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            *h ^= *h >> 30;
        }
        mix(&mut h, self.via_cost as u64);
        mix(&mut h, self.h_weight.to_bits() as u64);
        mix(&mut h, self.turn_cost as u64);
        mix(&mut h, self.via_proximity_cost as u64);
        mix(&mut h, self.vertical_attraction_radius as u64);
        mix(&mut h, self.vertical_attraction_bonus as u64);
        mix(&mut h, self.layer_costs.len() as u64);
        for &c in &self.layer_costs {
            mix(&mut h, c as u64);
        }
        mix(&mut h, self.proximity_heuristic_cost as u64);
        mix(&mut h, self.layer_direction_preferences.len() as u64);
        for &d in &self.layer_direction_preferences {
            mix(&mut h, d as u64);
        }
        mix(&mut h, self.direction_preference_cost as u64);
        mix(&mut h, self.attraction_radius as u64);
        mix(&mut h, self.attraction_bonus as u64);
        mix(&mut h, self.attraction_cross_layer_pct as u64);
        mix(&mut h, self.attraction_potential as u64);
        mix(&mut h, self.attraction_path.len() as u64);
        for &(gx, gy, l, dx, dy) in &self.attraction_path {
            mix(&mut h, (gx as u32 as u64) | ((gy as u32 as u64) << 32));
            mix(&mut h, (l as u64) | (((dx as u8) as u64) << 8) | (((dy as u8) as u64) << 16));
        }
        mix(&mut h, self.via_min_span_cells as u64);
        mix(&mut h, self.via_short_dip_penalty as u64);
        mix(&mut h, self.neck_margin.to_bits());
        mix(&mut h, self.neck_radius_cells as u64);
        mix(&mut h, self.direction_soft_penalty as u64);
        mix(&mut h, self.lane_free as u64);
        mix(&mut h, self.lane_ramp as u64);
        mix(&mut h, self.lane_prices.len() as u64);
        for &p in &self.lane_prices {
            mix(&mut h, p as u64);
        }
        mix(&mut h, self.lane_path.len() as u64);
        for &(gx, gy, l) in &self.lane_path {
            mix(&mut h, (gx as u32 as u64) | ((gy as u32 as u64) << 32));
            mix(&mut h, l as u64);
        }
        h
    }
}

/// Resumable stateful frontier search handle (Wave 8B): lets probe-then-full
/// routing run a 5k probe, pause without discarding the top open-set entry or
/// NodeStore/DilatedObstacleView state, and resume to full budget with
/// bit-for-bit identical search order and zero repeated prefix expansions.
#[pyclass]
pub struct FrontierSearch {
    search: GridSearch,
    sink: FrontierSink,
    exhausted: bool,
    found: bool,
    cancelled: bool,
    obs_id: u64,
    obs_rev: u64,
    router_sig: u64,
}

impl FrontierSearch {
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn run_inner(
        &mut self,
        router: &GridRouter,
        obstacles: &GridObstacleMap,
        max_iterations: u32,
        max_iterations_ceiling: u32,
        quantum_cells: f64,
        quantum_pct: f64,
        grace_tranches: u32,
        fruitless_pct: f32,
        rate_window: u32,
        rate_cells: f64,
        rate_pct: f64,
        collect_blocked: bool,
    ) -> Result<(Option<Vec<(i32, i32, u8)>>, u32, u32, Vec<(i32, i32, u8)>, bool), &'static str> {
        if obstacles.obs_id != self.obs_id || obstacles.mutation_rev != self.obs_rev {
            return Err("FrontierSearch.run: obstacle map was mutated or replaced since start_frontier_search");
        }
        if router.param_sig() != self.router_sig {
            return Err("FrontierSearch.run: router parameters changed since start_frontier_search");
        }
        if self.cancelled {
            return Err("FrontierSearch.run: handle was cancelled by run_frontier_pair_parallel and cannot be resumed");
        }
        if self.found {
            return Ok((None, 0, self.search.iterations, Vec::new(), false));
        }
        if self.exhausted {
            router.last_exhausted.store(true, AtomicOrdering::Relaxed);
            let blocked = if collect_blocked { self.sink.tracker.get_blocked() } else { Vec::new() };
            return Ok((None, 0, self.search.iterations, blocked, true));
        }
        let prev_iters = self.search.iterations;
        self.search.max_iterations = max_iterations.max(prev_iters);
        // Preserve a pre-established full-budget tranche midpoint from
        // start_frontier_search (e.g. probe running under a larger full budget),
        // and only reschedule snapshot_at when raising base_iterations before
        // the new midpoint has been crossed.
        if max_iterations > self.search.base_iterations {
            self.search.base_iterations = max_iterations;
            let half = max_iterations / 2;
            if prev_iters < half {
                self.search.snapshot_at = half;
                self.search.tranche_ref_h = i32::MAX;
            } else {
                self.search.snapshot_at = u32::MAX;
                if self.search.tranche_ref_h == i32::MAX {
                    self.search.tranche_ref_h = self.search.best_h;
                }
            }
        }
        self.search.grace_used = 0;
        self.search.tranches_granted = 0;
        self.search.set_iteration_ceiling(
            max_iterations_ceiling,
            quantum_cells,
            quantum_pct,
            grace_tranches,
            fruitless_pct,
            rate_window,
            rate_cells,
            rate_pct,
        );

        let (res, _) = self.run_loop_with_cancel(
            router, obstacles, prev_iters, collect_blocked, None, true,
        );
        Ok(res)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn run_inner_with_cancel(
        &mut self,
        router: &GridRouter,
        obstacles: &GridObstacleMap,
        max_iterations: u32,
        max_iterations_ceiling: u32,
        quantum_cells: f64,
        quantum_pct: f64,
        grace_tranches: u32,
        fruitless_pct: f32,
        rate_window: u32,
        rate_cells: f64,
        rate_pct: f64,
        collect_blocked: bool,
        cancel: Option<&AtomicBool>,
        update_router_exhausted: bool,
    ) -> Result<((Option<Vec<(i32, i32, u8)>>, u32, u32, Vec<(i32, i32, u8)>, bool), bool), &'static str> {
        if obstacles.obs_id != self.obs_id || obstacles.mutation_rev != self.obs_rev {
            return Err("FrontierSearch.run: obstacle map was mutated or replaced since start_frontier_search");
        }
        if router.param_sig() != self.router_sig {
            return Err("FrontierSearch.run: router parameters changed since start_frontier_search");
        }
        if self.cancelled {
            return Err("FrontierSearch.run: handle was cancelled by run_frontier_pair_parallel and cannot be resumed");
        }
        if self.found {
            return Ok(((None, 0, self.search.iterations, Vec::new(), false), false));
        }
        if self.exhausted {
            if update_router_exhausted {
                router.last_exhausted.store(true, AtomicOrdering::Relaxed);
            }
            let blocked = if collect_blocked { self.sink.tracker.get_blocked() } else { Vec::new() };
            return Ok(((None, 0, self.search.iterations, blocked, true), false));
        }
        let prev_iters = self.search.iterations;
        self.search.max_iterations = max_iterations.max(prev_iters);
        if max_iterations > self.search.base_iterations {
            self.search.base_iterations = max_iterations;
            let half = max_iterations / 2;
            if prev_iters < half {
                self.search.snapshot_at = half;
                self.search.tranche_ref_h = i32::MAX;
            } else {
                self.search.snapshot_at = u32::MAX;
                if self.search.tranche_ref_h == i32::MAX {
                    self.search.tranche_ref_h = self.search.best_h;
                }
            }
        }
        self.search.grace_used = 0;
        self.search.tranches_granted = 0;
        self.search.set_iteration_ceiling(
            max_iterations_ceiling,
            quantum_cells,
            quantum_pct,
            grace_tranches,
            fruitless_pct,
            rate_window,
            rate_cells,
            rate_pct,
        );
        Ok(self.run_loop_with_cancel(
            router, obstacles, prev_iters, collect_blocked, cancel, update_router_exhausted,
        ))
    }

    #[allow(clippy::type_complexity)]
    fn run_loop_with_cancel(
        &mut self,
        router: &GridRouter,
        obstacles: &GridObstacleMap,
        prev_iters: u32,
        collect_blocked: bool,
        cancel: Option<&AtomicBool>,
        update_router_exhausted: bool,
    ) -> ((Option<Vec<(i32, i32, u8)>>, u32, u32, Vec<(i32, i32, u8)>, bool), bool) {
        let mut exhausted = false;
        let mut cancelled = false;
        let mut step_cnt: u32 = 0;
        loop {
            if let Some(flag) = cancel {
                if (step_cnt & 127) == 0 && flag.load(AtomicOrdering::Relaxed) {
                    cancelled = true;
                    break;
                }
                step_cnt = step_cnt.wrapping_add(1);
            }
            match self.search.step(router, obstacles, &mut self.sink) {
                SearchStep::Found(goal_idx, _g) => {
                    self.found = true;
                    if update_router_exhausted {
                        router.last_exhausted.store(false, AtomicOrdering::Relaxed);
                    }
                    let path = self.search.store.reconstruct_path(goal_idx);
                    let tot = self.search.iterations;
                    return ((Some(path), tot.saturating_sub(prev_iters), tot, Vec::new(), false), false);
                }
                SearchStep::Exhausted => {
                    exhausted = true;
                    self.exhausted = true;
                    break;
                }
                SearchStep::IterationCap => break,
                SearchStep::Progress | SearchStep::Skipped => {}
            }
        }
        if update_router_exhausted {
            router.last_exhausted.store(exhausted, AtomicOrdering::Relaxed);
        }
        let tot = self.search.iterations;
        let blocked = if !cancelled && (collect_blocked || exhausted) {
            self.sink.tracker.get_blocked()
        } else {
            Vec::new()
        };
        ((None, tot.saturating_sub(prev_iters), tot, blocked, exhausted), cancelled)
    }
}

/// Run forward and backward resumable `FrontierSearch` handles simultaneously on
/// two OS threads via `std::thread::scope` (GIL released), with deterministic
/// early cancellation of `bwd` when `fwd` finishes with Found or Exhausted.
///
/// Guarantees 100% bit-exact parity with sequential execution:
/// - `fwd` always runs to its exact deterministic outcome (never cancelled).
/// - If `fwd` wins or proves unreachable (`cancel_triggered`), `bwd`'s blocked
///   tracker is restored to its pre-call snapshot so `bwd.get_blocked()` is
///   identical to sequential execution.
#[pyfunction]
#[pyo3(signature = (
    fwd, bwd, router, obstacles,
    fwd_max_iterations, bwd_max_iterations,
    fwd_ceiling=0, bwd_ceiling=0,
    quantum_cells=2.0, quantum_pct=2.0, grace_tranches=0, fruitless_pct=0.0,
    rate_window=0, rate_cells=0.0, rate_pct=0.0,
    fwd_collect_blocked=true, bwd_collect_blocked=true,
    cancel_bwd_on_fwd_found=true, cancel_bwd_on_fwd_exhausted=false
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_frontier_pair_parallel(
    py: Python<'_>,
    mut fwd: PyRefMut<'_, FrontierSearch>,
    mut bwd: PyRefMut<'_, FrontierSearch>,
    router: &GridRouter,
    obstacles: &GridObstacleMap,
    fwd_max_iterations: u32,
    bwd_max_iterations: u32,
    fwd_ceiling: u32,
    bwd_ceiling: u32,
    quantum_cells: f64,
    quantum_pct: f64,
    grace_tranches: u32,
    fruitless_pct: f32,
    rate_window: u32,
    rate_cells: f64,
    rate_pct: f64,
    fwd_collect_blocked: bool,
    bwd_collect_blocked: bool,
    cancel_bwd_on_fwd_found: bool,
    cancel_bwd_on_fwd_exhausted: bool,
) -> PyResult<(
    (Option<Vec<(i32, i32, u8)>>, u32, u32, Vec<(i32, i32, u8)>, bool),
    (Option<Vec<(i32, i32, u8)>>, u32, u32, Vec<(i32, i32, u8)>, bool),
    bool,
)> {
    let rsig = router.param_sig();
    if obstacles.obs_id != fwd.obs_id
        || obstacles.mutation_rev != fwd.obs_rev
        || obstacles.obs_id != bwd.obs_id
        || obstacles.mutation_rev != bwd.obs_rev
    {
        return Err(PyValueError::new_err(
            "run_frontier_pair_parallel: obstacle map was mutated or replaced since start_frontier_search",
        ));
    }
    if rsig != fwd.router_sig || rsig != bwd.router_sig {
        return Err(PyValueError::new_err(
            "run_frontier_pair_parallel: router parameters changed since start_frontier_search",
        ));
    }
    if fwd.cancelled || bwd.cancelled {
        return Err(PyValueError::new_err(
            "run_frontier_pair_parallel: cannot resume a previously cancelled FrontierSearch handle",
        ));
    }

    let fwd_mut: &mut FrontierSearch = &mut fwd;
    let bwd_mut: &mut FrontierSearch = &mut bwd;
    let saved_bwd_tracker = bwd_mut.sink.tracker.clone();

    let (fwd_out, bwd_out, cancel_triggered) = py.allow_threads(|| {
        let cancel_bwd = AtomicBool::new(false);
        std::thread::scope(|s| {
            let cancel_ref = &cancel_bwd;
            let bwd_jh = s.spawn(move || {
                bwd_mut.run_inner_with_cancel(
                    router,
                    obstacles,
                    bwd_max_iterations,
                    bwd_ceiling,
                    quantum_cells,
                    quantum_pct,
                    grace_tranches,
                    fruitless_pct,
                    rate_window,
                    rate_cells,
                    rate_pct,
                    false,
                    Some(cancel_ref),
                    false,
                )
            });

            let fwd_res = fwd_mut.run_inner_with_cancel(
                router,
                obstacles,
                fwd_max_iterations,
                fwd_ceiling,
                quantum_cells,
                quantum_pct,
                grace_tranches,
                fruitless_pct,
                rate_window,
                rate_cells,
                rate_pct,
                fwd_collect_blocked,
                None,
                false,
            );

            let mut triggered = false;
            if let Ok(((ref path_opt, _, _, _, fwd_exh), _)) = fwd_res {
                if (path_opt.is_some() && cancel_bwd_on_fwd_found)
                    || (fwd_exh && cancel_bwd_on_fwd_exhausted)
                {
                    cancel_bwd.store(true, AtomicOrdering::Relaxed);
                    triggered = true;
                }
            } else {
                cancel_bwd.store(true, AtomicOrdering::Relaxed);
                triggered = true;
            }

            let bwd_res = bwd_jh
                .join()
                .unwrap_or(Err("run_frontier_pair_parallel: backward worker thread panicked"));
            (fwd_res, bwd_res, triggered)
        })
    });

    let (fwd_tuple, _) = match fwd_out {
        Ok(v) => v,
        Err(e) => {
            bwd.sink.tracker = saved_bwd_tracker;
            bwd.cancelled = true;
            router.last_exhausted.store(false, AtomicOrdering::Relaxed);
            return Err(PyValueError::new_err(e));
        }
    };
    let (mut bwd_tuple, bwd_cancelled) = match bwd_out {
        Ok(v) => v,
        Err(e) => {
            bwd.sink.tracker = saved_bwd_tracker;
            bwd.cancelled = true;
            router.last_exhausted.store(fwd_tuple.4, AtomicOrdering::Relaxed);
            return Err(PyValueError::new_err(e));
        }
    };
    if cancel_triggered {
        bwd.sink.tracker = saved_bwd_tracker;
        bwd.cancelled = true;
        router.last_exhausted.store(fwd_tuple.4, AtomicOrdering::Relaxed);
        return Ok((fwd_tuple, (None, 0, bwd_tuple.2, Vec::new(), false), true));
    }
    if bwd_tuple.0.is_none() && (bwd_collect_blocked || bwd_tuple.4) {
        bwd_tuple.3 = bwd.sink.tracker.get_blocked();
    }
    router.last_exhausted.store(bwd_tuple.4, AtomicOrdering::Relaxed);
    Ok((fwd_tuple, bwd_tuple, bwd_cancelled))
}

#[pymethods]
impl FrontierSearch {
    /// Run (or resume) the search up to `max_iterations` (with optional #529
    /// dynamic tranche ceiling). Returns `(path, delta_iters, total_iters, blocked, exhausted)`.
    /// Rejects resuming against a mutated/different `obstacles` map or modified `router`.
    /// When `collect_blocked` is false and the search hits `IterationCap`, skips
    /// sorting/materializing blocked cells (call `get_blocked()` later if needed).
    #[pyo3(signature = (router, obstacles, max_iterations, max_iterations_ceiling=0, quantum_cells=2.0, quantum_pct=2.0, grace_tranches=0, fruitless_pct=0.0, rate_window=0, rate_cells=0.0, rate_pct=0.0, collect_blocked=true))]
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        router: &GridRouter,
        obstacles: &GridObstacleMap,
        max_iterations: u32,
        max_iterations_ceiling: u32,
        quantum_cells: f64,
        quantum_pct: f64,
        grace_tranches: u32,
        fruitless_pct: f32,
        rate_window: u32,
        rate_cells: f64,
        rate_pct: f64,
        collect_blocked: bool,
    ) -> PyResult<(Option<Vec<(i32, i32, u8)>>, u32, u32, Vec<(i32, i32, u8)>, bool)> {
        self.run_inner(
            router, obstacles, max_iterations, max_iterations_ceiling,
            quantum_cells, quantum_pct, grace_tranches, fruitless_pct,
            rate_window, rate_cells, rate_pct, collect_blocked,
        ).map_err(PyValueError::new_err)
    }

    /// Materialize the accumulated blocked frontier cells on demand.
    pub fn get_blocked(&self) -> Vec<(i32, i32, u8)> {
        self.sink.tracker.get_blocked()
    }
}

#[pymethods]
impl GridRouter {
    #[new]
    #[pyo3(signature = (via_cost, h_weight, turn_cost=None, via_proximity_cost=1, vertical_attraction_radius=0, vertical_attraction_bonus=0, layer_costs=None, proximity_heuristic_cost=None, layer_direction_preferences=None, direction_preference_cost=0, attraction_radius=0, attraction_bonus=0, attraction_cross_layer_pct=0, attraction_potential=0, lane_free=0, lane_ramp=0, lane_prices=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(via_cost: i32, h_weight: f32, turn_cost: Option<i32>, via_proximity_cost: Option<i32>,
               vertical_attraction_radius: i32, vertical_attraction_bonus: i32,
               layer_costs: Option<Vec<i32>>, proximity_heuristic_cost: Option<i32>,
               layer_direction_preferences: Option<Vec<u8>>, direction_preference_cost: i32,
               attraction_radius: i32, attraction_bonus: i32,
               attraction_cross_layer_pct: i32, attraction_potential: i32,
               lane_free: i32, lane_ramp: i32, lane_prices: Option<Vec<i32>>) -> Self {
        Self {
            via_cost,
            h_weight,
            turn_cost: turn_cost.unwrap_or(DEFAULT_TURN_COST),
            via_proximity_cost: via_proximity_cost.unwrap_or(1),
            vertical_attraction_radius,
            vertical_attraction_bonus,
            layer_costs: layer_costs.unwrap_or_default(),
            proximity_heuristic_cost: proximity_heuristic_cost.unwrap_or(0),  // Default: no proximity estimate
            layer_direction_preferences: layer_direction_preferences.unwrap_or_default(),
            direction_preference_cost,
            attraction_path: Vec::new(),
            attraction_radius,
            attraction_bonus,
            attraction_cross_layer_pct,
            attraction_path_buckets: FxHashMap::default(),
            attraction_potential,
            last_exhausted: AtomicBool::new(false),
            via_min_span_cells: 0,
            via_short_dip_penalty: 0,
            neck_margin: -1.0,
            neck_radius_cells: 0,
            direction_soft_penalty: 0,
            lane_path: Vec::new(),
            lane_free: lane_free.max(0),
            lane_ramp: lane_ramp.max(1),
            lane_prices: lane_prices.unwrap_or_default(),
            lane_buckets: FxHashMap::default(),
        }
    }

    /// True iff the most recent `route_multi` or `route_with_frontier` call
    /// terminated because the open set ran dry (`Exhausted` -- provably
    /// unreachable in that direction), false on `Found` or `IterationCap`.
    pub fn last_search_exhausted(&self) -> bool {
        self.last_exhausted.load(AtomicOrdering::Relaxed)
    }

    /// Configure default soft short-dip via penalty (0/0 disables).
    pub fn set_via_dip_penalty(&mut self, min_span_cells: i32, penalty: i32) {
        self.via_min_span_cells = min_span_cells;
        self.via_short_dip_penalty = penalty;
    }

    /// Alias of `set_via_dip_penalty` (matches Track 3 `single_ended_routing.py` hook).
    pub fn set_via_short_dip_penalty(&mut self, min_span_cells: i32, penalty: i32) {
        self.set_via_dip_penalty(min_span_cells, penalty);
    }

    /// Configure default two-zone endpoint-only necking (`neck_margin < 0` or `radius <= 0` disables).
    pub fn set_neck_zone(&mut self, neck_margin: f64, neck_radius_cells: i32) {
        self.neck_margin = neck_margin;
        self.neck_radius_cells = neck_radius_cells;
    }

    /// Configure default soft pad-exit/entry direction penalty (0 = hard constraint mode).
    pub fn set_direction_soft_penalty(&mut self, penalty: i32) {
        self.direction_soft_penalty = penalty;
    }

    /// True iff an attraction path is currently armed via `set_attraction_path`
    /// (fixes Codex #35 §1.4: Python callers cannot attach ad-hoc attributes to
    /// a `#[pyclass]` without `__dict__`).
    #[getter]
    pub fn has_attraction_path(&self) -> bool {
        !self.attraction_path.is_empty()
    }

    /// True iff router-level two-zone endpoint necking is currently armed.
    #[getter]
    pub fn has_neck_zone(&self) -> bool {
        self.neck_margin >= 0.0 && self.neck_radius_cells > 0
    }

    /// True iff `route_bidirectional` implements the Wave 6 weighted stopping
    /// bound, exact non-uniform layer-cost backward heuristic, and bounded
    /// post-meet polish (enables bidir for weighted non-uniform & rescue searches).
    #[getter]
    pub fn supports_weighted_bidir(&self) -> bool {
        true
    }

    /// Set the proximity heuristic cost for subsequent routes.
    /// Call this before each route to adjust based on whether endpoints are in proximity zones.
    pub fn set_proximity_heuristic_cost(&mut self, cost: i32) {
        self.proximity_heuristic_cost = cost;
    }

    /// Set the attraction path for bus routing.
    /// The router will give a cost bonus for moving parallel to this path (same layer only).
    /// Direction-based attraction prevents spiraling by only rewarding moves in the same
    /// direction the neighbor was moving, not just proximity.
    /// Call this before routing each subsequent bus member with the previously routed path.
    /// Pass an empty Vec to clear the attraction.
    pub fn set_attraction_path(&mut self, path: Vec<(i32, i32, u8)>) {
        self.attraction_path_buckets.clear();
        self.attraction_path.clear();

        if path.is_empty() || self.attraction_radius <= 0 {
            return;
        }

        // Convert path to include direction vectors
        // Direction at each point is computed from the move to the next point
        // (or from previous point for the last point)
        let path_with_directions: Vec<(i32, i32, u8, i8, i8)> = path.iter().enumerate().map(|(i, &(gx, gy, layer))| {
            let (dx, dy) = if i < path.len() - 1 {
                // Direction to next point
                let (nx, ny, _) = path[i + 1];
                let raw_dx = nx - gx;
                let raw_dy = ny - gy;
                (raw_dx.signum() as i8, raw_dy.signum() as i8)
            } else if i > 0 {
                // Last point: use direction from previous point
                let (px, py, _) = path[i - 1];
                let raw_dx = gx - px;
                let raw_dy = gy - py;
                (raw_dx.signum() as i8, raw_dy.signum() as i8)
            } else {
                // Single point path - no direction
                (0, 0)
            };
            (gx, gy, layer, dx, dy)
        }).collect();

        // Build the spatial POINT index (soft-knobs P2): each point goes in
        // its OWN bucket; lookups scan the neighborhood of buckets within the
        // radius. Layer-blind (254 wildcard key) -- the lookup filters layers
        // itself for the cross-layer fraction (#296 R9 phase B).
        let bucket_size = (self.attraction_radius / 2).max(1);
        for (i, &(px, py, _layer, _, _)) in path_with_directions.iter().enumerate() {
            let key = Self::pack_bucket_key(px / bucket_size, py / bucket_size, 254);
            self.attraction_path_buckets.entry(key).or_default().push(i as u32);
        }

        self.attraction_path = path_with_directions;
    }

    /// Clear the attraction path
    pub fn clear_attraction_path(&mut self) {
        self.attraction_path.clear();
        self.attraction_path_buckets.clear();
    }

    /// Set the net's off-lane pricing path (`1bc3c0803`): a cell within
    /// `lane_free` of a lane point on its own layer is free; leaving ramps
    /// linearly over `lane_ramp` to `lane_prices[layer]`. Accepts optional
    /// per-call overrides for `lane_free`, `lane_ramp`, `lane_prices` (or
    /// uses the values passed to `GridRouter(...)`). Passing an empty path
    /// clears the lane.
    #[pyo3(signature = (path, lane_free=None, lane_ramp=None, lane_prices=None))]
    pub fn set_lane_path(
        &mut self,
        path: Vec<(i32, i32, u8)>,
        lane_free: Option<i32>,
        lane_ramp: Option<i32>,
        lane_prices: Option<Vec<i32>>,
    ) {
        if let Some(lf) = lane_free {
            self.lane_free = lf.max(0);
        }
        if let Some(lr) = lane_ramp {
            self.lane_ramp = lr.max(1);
        }
        if let Some(lp) = lane_prices {
            self.lane_prices = lp;
        }
        self.lane_buckets.clear();
        self.lane_path.clear();
        if path.is_empty() || self.lane_prices.is_empty() {
            return;
        }
        let reach: i64 = (self.lane_free as i64).saturating_add(self.lane_ramp as i64);
        let bucket_size: i64 = (reach / 2).max(1);
        for (i, &(px, py, _layer)) in path.iter().enumerate() {
            let bx = (px as i64).div_euclid(bucket_size);
            let by = (py as i64).div_euclid(bucket_size);
            let key = pack_xy(bx.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                              by.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
            self.lane_buckets.entry(key).or_default().push(i as u32);
        }
        self.lane_path = path;
    }

    /// Clear the net's off-lane pricing path.
    pub fn clear_lane_path(&mut self) {
        self.lane_path.clear();
        self.lane_buckets.clear();
    }

    /// True iff an off-lane pricing path is currently active.
    pub fn has_lane_path(&self) -> bool {
        !self.lane_path.is_empty()
    }

    /// Route from multiple source points to multiple target points.
    /// Returns (path, iterations, stats) where path is list of (gx, gy, layer) tuples,
    /// or (None, iterations, stats) if no path found. Stats is a dict with search statistics.
    ///
    /// collinear_vias: If true, after a via the route must continue in the same
    /// direction as before the via (for diff pair routing to ensure clean via geometry).
    /// via_exclusion_radius: Grid cells to exclude around placed vias during search.
    /// This prevents the route from passing too close to its own vias, which is
    /// important for diff pair routing where P/N tracks are offset from centerline.
    /// start_direction: Optional (dx, dy) direction for initial moves from source.
    /// If specified, first N moves must be within ±45° of this direction.
    /// end_direction: Optional (dx, dy) continuous direction for final moves to target.
    /// If specified, checks arrival direction is within ±60° of this direction.
    /// direction_steps: Number of steps to constrain at start (default 2).
    /// track_margin: Extra margin in FRACTIONAL grid cells for wide tracks
    /// (power nets / impedance-width nets). Scalar (uniform) or per-layer
    /// list of floats (#156). When > 0 on a layer, the swept-capsule check
    /// reserves that Euclidean radius along every move on that layer.
    ///
    /// max_iterations_ceiling: #529 dynamic iterations -- when above
    /// max_iterations, hitting the cap grants +1x max_iterations tranches
    /// while best_h keeps improving by a quantum per tranche, up to the
    /// ceiling. 0 (the default) disables: existing callers are unchanged.
    ///
    /// C1: thin wrapper over the shared GridSearch core with a StatsSink.
    #[pyo3(signature = (obstacles, sources, targets, max_iterations, collinear_vias=false, via_exclusion_radius=0, start_direction=None, end_direction=None, direction_steps=2, track_margin=TrackMarginArg::Scalar(0.0), max_iterations_ceiling=0, quantum_cells=2.0, quantum_pct=2.0, grace_tranches=0, fruitless_pct=0.0, rate_window=0, rate_cells=0.0, rate_pct=0.0, via_rung=0, via_min_span_cells=None, via_short_dip_penalty=None, neck_margin=None, neck_radius_cells=None, direction_soft_penalty=None, neck_anchors=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn route_multi(
        &self,
        obstacles: &GridObstacleMap,
        sources: Vec<(i32, i32, u8)>,
        targets: Vec<(i32, i32, u8)>,
        max_iterations: u32,
        collinear_vias: bool,
        via_exclusion_radius: i32,
        start_direction: Option<(i32, i32)>,
        end_direction: Option<(f64, f64)>,
        direction_steps: i32,
        track_margin: TrackMarginArg,
        max_iterations_ceiling: u32,
        quantum_cells: f64,
        quantum_pct: f64,
        grace_tranches: u32,
        fruitless_pct: f32,
        rate_window: u32,
        rate_cells: f64,
        rate_pct: f64,
        via_rung: usize,
        via_min_span_cells: Option<i32>,
        via_short_dip_penalty: Option<i32>,
        neck_margin: Option<f64>,
        neck_radius_cells: Option<i32>,
        direction_soft_penalty: Option<i32>,
        neck_anchors: Option<Vec<(i32, i32)>>,
    ) -> (Option<Vec<(i32, i32, u8)>>, u32, std::collections::HashMap<String, f64>) {
        let mut opts = SearchOptions::new(collinear_vias, via_exclusion_radius,
                                      start_direction, end_direction,
                                      direction_steps, track_margin);
        opts.via_rung = via_rung;
        opts.via_min_span_cells = via_min_span_cells.unwrap_or(self.via_min_span_cells);
        opts.via_short_dip_penalty = via_short_dip_penalty.unwrap_or(self.via_short_dip_penalty);
        opts.neck_margin = neck_margin.unwrap_or(self.neck_margin);
        opts.neck_radius_cells = neck_radius_cells.unwrap_or(self.neck_radius_cells);
        opts.direction_soft_penalty = direction_soft_penalty.unwrap_or(self.direction_soft_penalty);

        let mut sink = StatsSink::default();
        let mut search = GridSearch::new(self, obstacles, sources, targets, max_iterations, opts, neck_anchors, &mut sink);
        search.set_iteration_ceiling(max_iterations_ceiling, quantum_cells, quantum_pct, grace_tranches, fruitless_pct, rate_window, rate_cells, rate_pct);
        sink.stats.initial_h = search.initial_h;

        let mut exhausted = false;
        loop {
            match search.step(self, obstacles, &mut sink) {
                SearchStep::Found(goal_idx, g) => {
                    self.last_exhausted.store(false, AtomicOrdering::Relaxed);
                    let path = search.store.reconstruct_path(goal_idx);
                    let stats = &mut sink.stats;
                    stats.path_length = path.len() as u32;
                    stats.path_cost = g;
                    stats.final_g = g;
                    stats.best_h = search.best_h;
                    stats.iteration_tranches = search.tranches_granted;
                    stats.open_set_size = search.open_set.len() as u32;
                    stats.closed_set_size = search.store.closed_len();
                    // Count vias in path
                    for i in 1..path.len() {
                        if path[i].2 != path[i - 1].2 {
                            stats.via_count += 1;
                        }
                    }
                    let stats_dict = self.stats_to_dict(&sink.stats);
                    return (Some(path), search.iterations, stats_dict);
                }
                SearchStep::Exhausted => {
                    exhausted = true;
                    break;
                }
                SearchStep::IterationCap => break,
                SearchStep::Progress | SearchStep::Skipped => {}
            }
        }
        self.last_exhausted.store(exhausted, AtomicOrdering::Relaxed);

        // No path found - fill in final stats
        sink.stats.best_h = search.best_h;
        sink.stats.iteration_tranches = search.tranches_granted;
        sink.stats.open_set_size = search.open_set.len() as u32;
        sink.stats.closed_set_size = search.store.closed_len();
        let stats_dict = self.stats_to_dict(&sink.stats);
        (None, search.iterations, stats_dict)
    }

    /// Route with frontier analysis - returns blocked cells on failure.
    ///
    /// C1: thin wrapper over the shared GridSearch core with a FrontierSink.
    #[pyo3(signature = (obstacles, sources, targets, max_iterations, collinear_vias=false, via_exclusion_radius=0, start_direction=None, end_direction=None, direction_steps=2, track_margin=TrackMarginArg::Scalar(0.0), max_iterations_ceiling=0, quantum_cells=2.0, quantum_pct=2.0, grace_tranches=0, fruitless_pct=0.0, rate_window=0, rate_cells=0.0, rate_pct=0.0, via_rung=0, via_min_span_cells=None, via_short_dip_penalty=None, neck_margin=None, neck_radius_cells=None, direction_soft_penalty=None, neck_anchors=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn route_with_frontier(
        &self,
        obstacles: &GridObstacleMap,
        sources: Vec<(i32, i32, u8)>,
        targets: Vec<(i32, i32, u8)>,
        max_iterations: u32,
        collinear_vias: bool,
        via_exclusion_radius: i32,
        start_direction: Option<(i32, i32)>,
        end_direction: Option<(f64, f64)>,
        direction_steps: i32,
        track_margin: TrackMarginArg,
        max_iterations_ceiling: u32,
        quantum_cells: f64,
        quantum_pct: f64,
        grace_tranches: u32,
        fruitless_pct: f32,
        rate_window: u32,
        rate_cells: f64,
        rate_pct: f64,
        via_rung: usize,
        via_min_span_cells: Option<i32>,
        via_short_dip_penalty: Option<i32>,
        neck_margin: Option<f64>,
        neck_radius_cells: Option<i32>,
        direction_soft_penalty: Option<i32>,
        neck_anchors: Option<Vec<(i32, i32)>>,
    ) -> (Option<Vec<(i32, i32, u8)>>, u32, Vec<(i32, i32, u8)>) {
        let mut opts = SearchOptions::new(collinear_vias, via_exclusion_radius,
                                      start_direction, end_direction,
                                      direction_steps, track_margin);
        opts.via_rung = via_rung;
        opts.via_min_span_cells = via_min_span_cells.unwrap_or(self.via_min_span_cells);
        opts.via_short_dip_penalty = via_short_dip_penalty.unwrap_or(self.via_short_dip_penalty);
        opts.neck_margin = neck_margin.unwrap_or(self.neck_margin);
        opts.neck_radius_cells = neck_radius_cells.unwrap_or(self.neck_radius_cells);
        opts.direction_soft_penalty = direction_soft_penalty.unwrap_or(self.direction_soft_penalty);

        let mut sink = FrontierSink::new();
        let mut search = GridSearch::new(self, obstacles, sources, targets, max_iterations, opts, neck_anchors, &mut sink);
        search.set_iteration_ceiling(max_iterations_ceiling, quantum_cells, quantum_pct, grace_tranches, fruitless_pct, rate_window, rate_cells, rate_pct);

        let mut exhausted = false;
        loop {
            match search.step(self, obstacles, &mut sink) {
                SearchStep::Found(goal_idx, _g) => {
                    self.last_exhausted.store(false, AtomicOrdering::Relaxed);
                    let path = search.store.reconstruct_path(goal_idx);
                    return (Some(path), search.iterations, Vec::new());
                }
                SearchStep::Exhausted => {
                    exhausted = true;
                    break;
                }
                SearchStep::IterationCap => break,
                SearchStep::Progress | SearchStep::Skipped => {}
            }
        }
        self.last_exhausted.store(exhausted, AtomicOrdering::Relaxed);

        (None, search.iterations, sink.tracker.get_blocked())
    }

    /// Same as `route_with_frontier`, but uses `NullSink` so callers that discard
    /// blocked frontiers pay zero `BlockedCellTracker` allocation, sort, or dedup cost.
    #[pyo3(signature = (obstacles, sources, targets, max_iterations, collinear_vias=false, via_exclusion_radius=0, start_direction=None, end_direction=None, direction_steps=2, track_margin=TrackMarginArg::Scalar(0.0), max_iterations_ceiling=0, quantum_cells=2.0, quantum_pct=2.0, grace_tranches=0, fruitless_pct=0.0, rate_window=0, rate_cells=0.0, rate_pct=0.0, via_rung=0, via_min_span_cells=None, via_short_dip_penalty=None, neck_margin=None, neck_radius_cells=None, direction_soft_penalty=None, neck_anchors=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn route_path_only(
        &self,
        obstacles: &GridObstacleMap,
        sources: Vec<(i32, i32, u8)>,
        targets: Vec<(i32, i32, u8)>,
        max_iterations: u32,
        collinear_vias: bool,
        via_exclusion_radius: i32,
        start_direction: Option<(i32, i32)>,
        end_direction: Option<(f64, f64)>,
        direction_steps: i32,
        track_margin: TrackMarginArg,
        max_iterations_ceiling: u32,
        quantum_cells: f64,
        quantum_pct: f64,
        grace_tranches: u32,
        fruitless_pct: f32,
        rate_window: u32,
        rate_cells: f64,
        rate_pct: f64,
        via_rung: usize,
        via_min_span_cells: Option<i32>,
        via_short_dip_penalty: Option<i32>,
        neck_margin: Option<f64>,
        neck_radius_cells: Option<i32>,
        direction_soft_penalty: Option<i32>,
        neck_anchors: Option<Vec<(i32, i32)>>,
    ) -> (Option<Vec<(i32, i32, u8)>>, u32) {
        let mut opts = SearchOptions::new(collinear_vias, via_exclusion_radius,
                                      start_direction, end_direction,
                                      direction_steps, track_margin);
        opts.via_rung = via_rung;
        opts.via_min_span_cells = via_min_span_cells.unwrap_or(self.via_min_span_cells);
        opts.via_short_dip_penalty = via_short_dip_penalty.unwrap_or(self.via_short_dip_penalty);
        opts.neck_margin = neck_margin.unwrap_or(self.neck_margin);
        opts.neck_radius_cells = neck_radius_cells.unwrap_or(self.neck_radius_cells);
        opts.direction_soft_penalty = direction_soft_penalty.unwrap_or(self.direction_soft_penalty);

        let mut sink = crate::types::NullSink;
        let mut search = GridSearch::new(self, obstacles, sources, targets, max_iterations, opts, neck_anchors, &mut sink);
        search.set_iteration_ceiling(max_iterations_ceiling, quantum_cells, quantum_pct, grace_tranches, fruitless_pct, rate_window, rate_cells, rate_pct);

        if let Some((path_opt, ex)) = search.try_run_plain_single_layer_only(self, obstacles) {
            self.last_exhausted.store(ex, AtomicOrdering::Relaxed);
            return (path_opt, search.iterations);
        }
        let mut exhausted = false;
        loop {
            match search.step(self, obstacles, &mut sink) {
                SearchStep::Found(goal_idx, _g) => {
                    self.last_exhausted.store(false, AtomicOrdering::Relaxed);
                    let path = search.store.reconstruct_path(goal_idx);
                    return (Some(path), search.iterations);
                }
                SearchStep::Exhausted => {
                    exhausted = true;
                    break;
                }
                SearchStep::IterationCap => break,
                SearchStep::Progress | SearchStep::Skipped => {}
            }
        }
        self.last_exhausted.store(exhausted, AtomicOrdering::Relaxed);
        (None, search.iterations)
    }

    /// Create a resumable `FrontierSearch` handle without expanding any nodes yet.
    /// Call `.run(router, obstacles, probe_budget, ...)` for the initial probe and
    /// `.run(router, obstacles, full_budget, ...)` to resume seamlessly from where
    /// the probe paused.
    #[pyo3(signature = (obstacles, sources, targets, max_iterations, collinear_vias=false, via_exclusion_radius=0, start_direction=None, end_direction=None, direction_steps=2, track_margin=TrackMarginArg::Scalar(0.0), via_rung=0, via_min_span_cells=None, via_short_dip_penalty=None, neck_margin=None, neck_radius_cells=None, direction_soft_penalty=None, neck_anchors=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn start_frontier_search(
        &self,
        obstacles: &GridObstacleMap,
        sources: Vec<(i32, i32, u8)>,
        targets: Vec<(i32, i32, u8)>,
        max_iterations: u32,
        collinear_vias: bool,
        via_exclusion_radius: i32,
        start_direction: Option<(i32, i32)>,
        end_direction: Option<(f64, f64)>,
        direction_steps: i32,
        track_margin: TrackMarginArg,
        via_rung: usize,
        via_min_span_cells: Option<i32>,
        via_short_dip_penalty: Option<i32>,
        neck_margin: Option<f64>,
        neck_radius_cells: Option<i32>,
        direction_soft_penalty: Option<i32>,
        neck_anchors: Option<Vec<(i32, i32)>>,
    ) -> FrontierSearch {
        let mut opts = SearchOptions::new(
            collinear_vias,
            via_exclusion_radius,
            start_direction,
            end_direction,
            direction_steps,
            track_margin,
        );
        opts.via_rung = via_rung;
        opts.via_min_span_cells = via_min_span_cells.unwrap_or(self.via_min_span_cells);
        opts.via_short_dip_penalty = via_short_dip_penalty.unwrap_or(self.via_short_dip_penalty);
        opts.neck_margin = neck_margin.unwrap_or(self.neck_margin);
        opts.neck_radius_cells = neck_radius_cells.unwrap_or(self.neck_radius_cells);
        opts.direction_soft_penalty = direction_soft_penalty.unwrap_or(self.direction_soft_penalty);

        let mut sink = FrontierSink::new();
        let search = GridSearch::new(self, obstacles, sources, targets, max_iterations, opts, neck_anchors, &mut sink);
        FrontierSearch {
            search,
            sink,
            exhausted: false,
            found: false,
            cancelled: false,
            obs_id: obstacles.obs_id,
            obs_rev: obstacles.mutation_rev,
            router_sig: self.param_sig(),
        }
    }

    /// True deterministic meet-in-the-middle Bidirectional A* matching
    /// `route_with_frontier`'s exact PyO3 parameter order & return tuple
    /// `(path, iters, blocked_cells)` and updating `last_search_exhausted()`.
    ///
    /// Alternates expansions on the smaller frontier (deterministic cardinality
    /// criterion) using our admissible `MultiBoxTargetHint` in both directions.
    /// Terminates as soon as frontiers meet with the admissible optimality bound,
    /// OR immediately when EITHER frontier exhausts a closed pocket!
    #[pyo3(signature = (obstacles, sources, targets, max_iterations, collinear_vias=false, via_exclusion_radius=0, start_direction=None, end_direction=None, direction_steps=2, track_margin=TrackMarginArg::Scalar(0.0), max_iterations_ceiling=0, quantum_cells=2.0, quantum_pct=2.0, grace_tranches=0, fruitless_pct=0.0, rate_window=0, rate_cells=0.0, rate_pct=0.0, via_rung=0, via_min_span_cells=None, via_short_dip_penalty=None, neck_margin=None, neck_radius_cells=None, direction_soft_penalty=None, neck_anchors=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn route_bidirectional(
        &self,
        obstacles: &GridObstacleMap,
        sources: Vec<(i32, i32, u8)>,
        targets: Vec<(i32, i32, u8)>,
        max_iterations: u32,
        collinear_vias: bool,
        via_exclusion_radius: i32,
        start_direction: Option<(i32, i32)>,
        end_direction: Option<(f64, f64)>,
        direction_steps: i32,
        track_margin: TrackMarginArg,
        max_iterations_ceiling: u32,
        quantum_cells: f64,
        quantum_pct: f64,
        grace_tranches: u32,
        fruitless_pct: f32,
        rate_window: u32,
        rate_cells: f64,
        rate_pct: f64,
        via_rung: usize,
        via_min_span_cells: Option<i32>,
        via_short_dip_penalty: Option<i32>,
        neck_margin: Option<f64>,
        neck_radius_cells: Option<i32>,
        direction_soft_penalty: Option<i32>,
        neck_anchors: Option<Vec<(i32, i32)>>,
    ) -> (Option<Vec<(i32, i32, u8)>>, u32, Vec<(i32, i32, u8)>) {
        if sources.is_empty() || targets.is_empty() {
            self.last_exhausted.store(true, AtomicOrdering::Relaxed);
            return (None, 0, Vec::new());
        }
        // Diff-pair path-history via constraints and legacy direction-dependent
        // attraction discounts/potentials delegate cleanly to forward search.
        if collinear_vias
            || via_exclusion_radius > 0
            || !self.attraction_path.is_empty()
            || self.attraction_potential > 0
        {
            return self.route_with_frontier(
                obstacles, sources, targets, max_iterations,
                collinear_vias, via_exclusion_radius,
                start_direction, end_direction, direction_steps,
                track_margin, max_iterations_ceiling, quantum_cells, quantum_pct,
                grace_tranches, fruitless_pct, rate_window, rate_cells, rate_pct,
                via_rung, via_min_span_cells, via_short_dip_penalty,
                neck_margin, neck_radius_cells, direction_soft_penalty, neck_anchors,
            );
        }

        let mut opts = SearchOptions::new(
            false,
            0,
            start_direction,
            end_direction,
            direction_steps,
            track_margin,
        );
        opts.via_rung = via_rung;
        opts.via_min_span_cells = via_min_span_cells.unwrap_or(self.via_min_span_cells);
        opts.via_short_dip_penalty = via_short_dip_penalty.unwrap_or(self.via_short_dip_penalty);
        opts.neck_margin = neck_margin.unwrap_or(self.neck_margin);
        opts.neck_radius_cells = neck_radius_cells.unwrap_or(self.neck_radius_cells);
        opts.direction_soft_penalty = direction_soft_penalty.unwrap_or(self.direction_soft_penalty);

        let (min_layer_cost, non_uniform_layers) = {
            let mut mn = i32::MAX;
            let mut mx = i32::MIN;
            for l in 0..obstacles.num_layers {
                if !self.layer_forbidden(l) {
                    let c = self.layer_cost_or_default(l);
                    if c < mn { mn = c; }
                    if c > mx { mx = c; }
                }
            }
            if mn == i32::MAX { (1000, false) } else { (mn, mx > mn) }
        };
        let paid_via_h_cost = if self.via_cost > 0 { self.via_cost as i64 } else { 0 };
        let track_last_via = opts.via_min_span_cells > 0 && opts.via_short_dip_penalty > 0;
        let soft_dir_pen = opts.direction_soft_penalty.max(0) as i64;

        let neck_zone = NeckZone::build(
            &sources,
            &targets,
            opts.neck_margin,
            opts.neck_radius_cells,
            neck_anchors,
        );

        let mut obs_view: Option<DilatedObstacleView> = None;

        let source_states: Vec<GridState> = sources
            .iter()
            .map(|&(gx, gy, l)| GridState::new(gx, gy, l))
            .collect();
        let source_set: FxHashSet<u64> = source_states.iter().map(|s| s.as_key()).collect();
        let source_exact: FxHashSet<(i32, i32, u8)> = sources.iter().copied().collect();
        let target_states: Vec<GridState> = targets
            .iter()
            .map(|&(gx, gy, l)| GridState::new(gx, gy, l))
            .collect();
        let target_set: FxHashSet<u64> = target_states.iter().map(|s| s.as_key()).collect();
        let (mut bi_tgt_min_x, mut bi_tgt_max_x, mut bi_tgt_min_y, mut bi_tgt_max_y) =
            (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
        for st in &target_states {
            if st.gx < bi_tgt_min_x { bi_tgt_min_x = st.gx; }
            if st.gx > bi_tgt_max_x { bi_tgt_max_x = st.gx; }
            if st.gy < bi_tgt_min_y { bi_tgt_min_y = st.gy; }
            if st.gy > bi_tgt_max_y { bi_tgt_max_y = st.gy; }
        }
        let (mut bi_src_min_x, mut bi_src_max_x, mut bi_src_min_y, mut bi_src_max_y) =
            (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
        for st in &source_states {
            if st.gx < bi_src_min_x { bi_src_min_x = st.gx; }
            if st.gx > bi_src_max_x { bi_src_max_x = st.gx; }
            if st.gy < bi_src_min_y { bi_src_min_y = st.gy; }
            if st.gy > bi_src_max_y { bi_src_max_y = st.gy; }
        }

        let fwd_target_hint = TargetHint::from_states(&target_states);
        let bwd_target_hint = TargetHint::from_states(&source_states);
        let fwd_single_target = if target_states.len() == 1 { Some(target_states[0]) } else { None };
        let bwd_single_target = if source_states.len() == 1 { Some(source_states[0]) } else { None };

        // Always build exact free-via lower bound in admissible mode (h_weight <= 1.0),
        // and also in weighted mode when free vias fit the exact table so weighted
        // bidir stopping checks never overestimate across free-via layer hops.
        let use_fv_hint = self.h_weight <= 1.0
            || (!obstacles.free_via_positions.is_empty()
                && obstacles.free_via_positions.len() <= MAX_EXACT_FREE_VIAS);
        let fwd_free_via_hint = if use_fv_hint {
            FreeViaHint::build(
                &obstacles.free_via_positions,
                &target_states,
                &fwd_target_hint,
                min_layer_cost,
            )
        } else {
            FreeViaHint::empty()
        };
        let bwd_free_via_hint = if use_fv_hint {
            FreeViaHint::build(
                &obstacles.free_via_positions,
                &source_states,
                &bwd_target_hint,
                min_layer_cost,
            )
        } else {
            FreeViaHint::empty()
        };

        let has_stub_prox = !obstacles.stub_proximity.is_empty();
        let has_attr_field = !obstacles.attraction_field.is_empty();
        let has_vert_attr = self.vertical_attraction_radius > 0 && self.vertical_attraction_bonus > 0;
        let has_bga = !obstacles.bga_zones.is_empty();
        let has_path_attr = !self.attraction_path.is_empty();
        let has_attr_pot = self.attraction_potential > 0;
        let has_lane_price = !self.lane_path.is_empty();

        let mut layer_prox_mask = 0u64;
        for l in 0..obstacles.num_layers.min(64) {
            if obstacles.has_layer_proximity(l) {
                layer_prox_mask |= 1u64 << l;
            }
        }
        let mut st_cells_mask = 0u64;
        for (l, s) in obstacles.source_target_cells.iter().enumerate() {
            if l < 64 && !s.is_empty() {
                st_cells_mask |= 1u64 << l;
            }
        }

        let mut fwd_store = NodeStore::new(track_last_via);
        let mut bwd_store = NodeStore::new(track_last_via);
        let mut fwd_open = QuaternaryHeap::new();
        let mut bwd_open = QuaternaryHeap::new();
        let mut fwd_sink = FrontierSink::new();
        let mut bwd_sink = FrontierSink::new();
        let mut fwd_counter = 0u32;
        let mut bwd_counter = 0u32;

        let mut best_mu = i32::MAX;
        let mut best_path: Option<Vec<(i32, i32, u8)>> = None;

        for &st in &source_states {
            let layer_cost = self.layer_cost_or_default(st.layer as usize);
            let initial_g = (layer_cost - min_layer_cost).max(0);
            let h = self.heuristic_to_targets_fast(
                &st,
                &target_states,
                &fwd_target_hint,
                fwd_single_target,
                min_layer_cost,
                layer_cost as i64,
                paid_via_h_cost,
                &fwd_free_via_hint,
            );
            let idx = fwd_store.set_source(st.gx, st.gy, st.layer, initial_g);
            fwd_open.push(OpenEntry {
                f_score: initial_g.saturating_add(h),
                g_score: initial_g,
                node_idx: idx,
                counter: fwd_counter,
            });
            fwd_counter += 1;
        }

        for &st in &target_states {
            let cur_lc = self.layer_cost_or_default(st.layer as usize) as i64;
            let h = self.heuristic_to_targets_dir::<true>(
                &st,
                &source_states,
                &bwd_target_hint,
                bwd_single_target,
                min_layer_cost,
                cur_lc,
                paid_via_h_cost,
                &bwd_free_via_hint,
            );
            let idx = bwd_store.set_source(st.gx, st.gy, st.layer, 0);
            bwd_open.push(OpenEntry {
                f_score: h,
                g_score: 0,
                node_idx: idx,
                counter: bwd_counter,
            });
            bwd_counter += 1;
            // Immediate source == target overlap
            if let Some((fg, _)) = fwd_store.find_g_idx(st.gx, st.gy, st.layer) {
                if fg < best_mu {
                    best_mu = fg;
                    best_path = Some(vec![(st.gx, st.gy, st.layer)]);
                }
            }
        }

        if best_path.is_some() && best_mu == 0 {
            self.last_exhausted.store(false, AtomicOrdering::Relaxed);
            return (best_path, 0, Vec::new());
        }

        // Helper to evaluate and snapshot a candidate meeting at (fwd_idx, bwd_idx).
        let consider_meet = |fwd_store: &NodeStore,
                             bwd_store: &NodeStore,
                             fwd_idx: u32,
                             fwd_g: i32,
                             bwd_idx: u32,
                             bwd_g: i32,
                             best_mu: &mut i32,
                             best_path: &mut Option<Vec<(i32, i32, u8)>>| {
            let base_sum = (fwd_g as i64).saturating_add(bwd_g as i64);
            if base_sum >= (*best_mu as i64) {
                return;
            }
            let (mgx, mgy, ml) = fwd_store.coords(fwd_idx);

            // Junction turn cost if both sides meet via planar moves on the same layer.
            let mut j_turn = 0i64;
            let fwd_parent = fwd_store.parent(fwd_idx);
            let bwd_parent = bwd_store.parent(bwd_idx);
            if let (Some(fp), Some(bp)) = (fwd_parent, bwd_parent) {
                let (fpx, fpy, fpl) = fwd_store.coords(fp);
                let (bpx, bpy, bpl) = bwd_store.coords(bp);
                if fpl == ml && bpl == ml {
                    let pdx = mgx - fpx;
                    let pdy = mgy - fpy;
                    let dx = bpx - mgx;
                    let dy = bpy - mgy;
                    if (pdx != 0 || pdy != 0) && (dx != 0 || dy != 0) && (dx != pdx || dy != pdy) {
                        let di = octant_index(dx, dy);
                        let pi = octant_index(pdx, pdy);
                        let delta = (di - pi).rem_euclid(8);
                        let angle_units = delta.min(8 - delta);
                        j_turn = (self.turn_cost as i64 * angle_units as i64) / 2;
                    }
                }
            }

            // Cross-junction short-dip via penalty if both halves have a real via within min span.
            let mut j_dip = 0i64;
            if track_last_via {
                let flv = fwd_store.last_via_of(fwd_idx);
                let blv = bwd_store.last_via_of(bwd_idx);
                if flv != NO_LAST_VIA && blv != NO_LAST_VIA {
                    let vx = (flv.0 - blv.0) as i64;
                    let vy = (flv.1 - blv.1) as i64;
                    let r = opts.via_min_span_cells as i64;
                    if vx * vx + vy * vy < r * r {
                        j_dip = opts.via_short_dip_penalty as i64;
                    }
                }
            }

            // Direction legality across junction when meeting near source or at target.
            let mut j_dir = 0i64;
            let f_steps = fwd_store.steps_of(fwd_idx);
            if let Some((end_dx, end_dy)) = opts.norm_end_dir {
                if bwd_parent.is_none() {
                    if let Some(fp) = fwd_parent {
                        let (fpx, fpy, fpl) = fwd_store.coords(fp);
                        if fpl == ml {
                            let adx = (mgx - fpx) as f64;
                            let ady = (mgy - fpy) as f64;
                            let alen = adx.hypot(ady);
                            if alen > 0.0 {
                                let dot = (adx / alen) * end_dx + (ady / alen) * end_dy;
                                if soft_dir_pen > 0 {
                                    if dot < -0.5 {
                                        j_dir += soft_dir_pen;
                                    } else if dot < 0.707 {
                                        j_dir += soft_dir_pen / 2;
                                    }
                                } else if dot < -0.5 {
                                    return;
                                }
                            }
                        }
                    }
                }
            }

            let prelim = base_sum
                .saturating_add(j_turn)
                .saturating_add(j_dip)
                .saturating_add(j_dir);
            if prelim >= (*best_mu as i64) {
                return;
            }

            // Reconstruct stitched path to validate any start_direction steps that
            // crossed into the backward half when f_steps < direction_steps.
            let mut stitched = fwd_store.reconstruct_path(fwd_idx);
            let mut back_part = bwd_store.reconstruct_path(bwd_idx);
            // back_part is [target, ..., meet]; reverse gives [meet, ..., target]
            back_part.reverse();
            if back_part.len() > 1 {
                stitched.extend_from_slice(&back_part[1..]);
            }

            let mut extra_start_dir = 0i64;
            if let Some((start_dx, start_dy)) = opts.norm_start_dir {
                if f_steps < opts.direction_steps {
                    let mut step_idx = 0i32;
                    for w in stitched.windows(2) {
                        if w[0].2 == w[1].2 {
                            if step_idx >= f_steps && step_idx < opts.direction_steps {
                                let dx = (w[1].0 - w[0].0).signum();
                                let dy = (w[1].1 - w[0].1).signum();
                                if !GridRouter::is_within_45_degrees(dx, dy, start_dx, start_dy) {
                                    if soft_dir_pen > 0 {
                                        let dot_i = dx * start_dx + dy * start_dy;
                                        extra_start_dir += if dot_i >= 0 {
                                            soft_dir_pen / 2
                                        } else {
                                            soft_dir_pen
                                        };
                                    } else {
                                        return;
                                    }
                                }
                            }
                            step_idx += 1;
                            if step_idx >= opts.direction_steps {
                                break;
                            }
                        }
                    }
                }
            }

            let total_cost = prelim.saturating_add(extra_start_dir).clamp(0, i32::MAX as i64) as i32;
            if total_cost < *best_mu {
                *best_mu = total_cost;
                *best_path = Some(stitched);
            }
        };

        // Shared dynamic iteration budget matching GridSearch::extend_budget (#529):
        // includes initial_h, first-tranche snapshot, consecutive grace_left,
        // fruitless_pct floor, and sliding rate_window history.
        let mut total_iters = 0u32;
        let mut budget = max_iterations;
        let hard_ceiling = max_iterations_ceiling.max(max_iterations);
        let tranche_step = max_iterations.max(1);
        let cell_h_unit = (((ORTHO_COST as i64 * min_layer_cost as i64 / 1000) as f32)
            * self.h_weight)
            .max(1.0) as i32;
        let fwd_init_h = fwd_open
            .peek()
            .map(|e| e.f_score.saturating_sub(e.g_score))
            .unwrap_or(i32::MAX);
        let bwd_init_h = bwd_open
            .peek()
            .map(|e| e.f_score.saturating_sub(e.g_score))
            .unwrap_or(i32::MAX);
        let initial_h_combined = fwd_init_h.min(bwd_init_h);
        let mut best_h_combined = i32::MAX;
        let mut tranche_ref_h = initial_h_combined;
        let mut snapshot_at = if hard_ceiling > max_iterations {
            (max_iterations / 2).max(1)
        } else {
            u32::MAX
        };
        let mut tranches_granted = 0u32;
        let mut grace_left = grace_tranches;
        let mut rate_history: Vec<i32> = Vec::with_capacity(rate_window as usize);
        let strict_admissible = self.h_weight <= 1.0
            && self.proximity_heuristic_cost <= 0
            && !has_vert_attr;
        let weighted_mode = self.h_weight > 1.0;

        let mut first_meet_iter: Option<u32> = if best_path.is_some() { Some(0) } else { None };
        let mut post_meet_iters: u32 = 0;
        let mut iters_since_improve: u32 = 0;
        let mut last_sig_mu: i32 = best_mu;
        let mut reachability_checked = false;
        let mut forbidden_layers_mask = 0u64;
        for l in 0..obstacles.num_layers.min(64) {
            if self.layer_forbidden(l) {
                forbidden_layers_mask |= 1u64 << l;
            }
        }

        loop {
            // Track bounded post-meet polish state for weighted bidirectional A*
            // (prevents 1.5M-iter stalls on non-uniform layer-cost detours where
            // best_mu on a 3.5x layer exceeds min-layer-cost weighted f-bounds).
            if best_path.is_some() {
                if first_meet_iter.is_none() {
                    first_meet_iter = Some(total_iters);
                    last_sig_mu = best_mu;
                    iters_since_improve = 0;
                } else if (best_mu as i64) * 100 <= (last_sig_mu as i64) * 98 {
                    last_sig_mu = best_mu;
                    iters_since_improve = 0;
                }
            }

            // Drain stale closed entries at the top of both heaps.
            while let Some(e) = fwd_open.peek() {
                if fwd_store.is_closed(e.node_idx) {
                    fwd_open.pop();
                } else {
                    break;
                }
            }
            while let Some(e) = bwd_open.peek() {
                if bwd_store.is_closed(e.node_idx) {
                    bwd_open.pop();
                } else {
                    break;
                }
            }

            // Exhaustion of EITHER frontier terminates immediately!
            let fwd_empty = fwd_open.len() == 0;
            let bwd_empty = bwd_open.len() == 0;
            if fwd_empty || bwd_empty {
                if best_path.is_some() {
                    self.last_exhausted.store(false, AtomicOrdering::Relaxed);
                    return (best_path, total_iters, Vec::new());
                }
                self.last_exhausted.store(true, AtomicOrdering::Relaxed);
                let blocked = if fwd_empty {
                    fwd_sink.tracker.get_blocked()
                } else {
                    bwd_sink.tracker.get_blocked()
                };
                return (None, total_iters, blocked);
            }

            // Provably sound admissible (h_weight <= 1.0) and w-admissible
            // (h_weight > 1.0) meet-in-the-middle stopping bound:
            // any undiscovered optimal path P* has open nodes on both sides with
            // f_f <= w*C* and f_b <= w*C*, so best_mu <= max(top_f_f, top_f_b)
            // guarantees best_mu <= w * C* (exact C* when w <= 1.0).
            // In weighted greedy mode (h_weight > 1.0), also apply a bounded
            // post-meet polish window so high-cost-layer detours never stall.
            // Word-parallel 64x64 reachability check once at 6,000 iters if
            // frontiers have not met yet (including dilated wide-net margins).
            if total_iters == 6_000
                && !reachability_checked
                && best_path.is_none()
                && budget.max(hard_ceiling) > 8_000
            {
                reachability_checked = true;
                let margins = opts.reachability_margins(obstacles.num_layers, &neck_zone);
                if let BitsetReachability::Unreachable(perim) = obstacles.check_bitset_reachability(
                    &sources,
                    &targets,
                    forbidden_layers_mask,
                    opts.via_rung,
                    &margins,
                ) {
                    self.last_exhausted.store(true, AtomicOrdering::Relaxed);
                    let mut merged = fwd_sink.tracker.get_blocked();
                    let mut seen: FxHashSet<(i32, i32, u8)> = merged.iter().copied().collect();
                    for b in bwd_sink.tracker.get_blocked().into_iter().chain(perim.into_iter()) {
                        if seen.insert(b) {
                            merged.push(b);
                        }
                    }
                    return (None, total_iters, merged);
                }
            }

            let top_f_f = fwd_open.peek().unwrap().f_score;
            let top_f_b = bwd_open.peek().unwrap().f_score;
            if best_path.is_some() {
                if strict_admissible {
                    // Strictly admissible (h_weight <= 1, no proximity/attraction):
                    // exact optimal meet-in-the-middle termination.
                    if best_mu <= top_f_f.max(top_f_b) {
                        self.last_exhausted.store(false, AtomicOrdering::Relaxed);
                        return (best_path, total_iters, Vec::new());
                    }
                } else if !weighted_mode {
                    // h_weight <= 1 with non-admissible proximity/attraction terms:
                    // keep conservative Wave 4 min(top_f_f, top_f_b) bound.
                    if best_mu <= top_f_f.min(top_f_b) {
                        self.last_exhausted.store(false, AtomicOrdering::Relaxed);
                        return (best_path, total_iters, Vec::new());
                    }
                } else {
                    // Weighted greedy mode (h_weight > 1.0): preserve Wave 4/5's
                    // min(top_f_f, top_f_b) stopping bound on uniform layers
                    // (avoiding premature via jumps) while bounding post-meet
                    // polish so non-uniform 3.5x-layer detours never stall for
                    // 1.5M iterations.
                    if best_mu <= top_f_f.min(top_f_b) {
                        self.last_exhausted.store(false, AtomicOrdering::Relaxed);
                        return (best_path, total_iters, Vec::new());
                    }
                    if non_uniform_layers {
                        let meet_it = first_meet_iter.unwrap_or(0);
                        let polish_cap = (meet_it / 2).clamp(256, 3072);
                        if iters_since_improve >= polish_cap || post_meet_iters >= 6144 {
                            self.last_exhausted.store(false, AtomicOrdering::Relaxed);
                            return (best_path, total_iters, Vec::new());
                        }
                    } else if post_meet_iters >= 25_000 {
                        // Safety ceiling on uniform layers so weighted bidir can never burn 1.5M after meeting.
                        self.last_exhausted.store(false, AtomicOrdering::Relaxed);
                        return (best_path, total_iters, Vec::new());
                    }
                }
            }

            // Iteration cap with full #529 tranche controller (Codex #12).
            if total_iters >= budget {
                let mut extended = false;
                if weighted_mode && best_path.is_some() {
                    // Grant only the remaining bounded polish window (never a full
                    // 1.5M #529 extension) if the incumbent met right at tranche end.
                    let rem_polish = if non_uniform_layers {
                        let meet_it = first_meet_iter.unwrap_or(total_iters);
                        let polish_cap = (meet_it / 2).clamp(256, 3072);
                        polish_cap
                            .saturating_sub(iters_since_improve)
                            .min(6144u32.saturating_sub(post_meet_iters))
                    } else {
                        25_000u32.saturating_sub(post_meet_iters)
                    };
                    if rem_polish > 0 && budget < hard_ceiling {
                        budget = budget.saturating_add(rem_polish).min(hard_ceiling);
                        extended = true;
                    }
                } else if budget < hard_ceiling {
                    let mut allow = true;
                    // fruitless_pct gate after at least 1 granted tranche
                    if fruitless_pct > 0.0
                        && tranches_granted >= 1
                        && initial_h_combined < i32::MAX
                    {
                        let floor = ((initial_h_combined as f64) * (fruitless_pct as f64)) as i32;
                        if best_h_combined >= floor {
                            allow = false;
                        }
                    }
                    // Quantum progress / consecutive grace gate
                    let mut made_progress = false;
                    if allow {
                        let h_ref = tranche_ref_h;
                        let gain = h_ref.saturating_sub(best_h_combined);
                        let pct_req = ((h_ref as f64) * (quantum_pct / 100.0)).round() as i32;
                        let cell_req = ((cell_h_unit as f64) * quantum_cells).round() as i32;
                        let min_gain = pct_req.max(cell_req).max(1);
                        if h_ref < i32::MAX && gain >= min_gain {
                            made_progress = true;
                            grace_left = grace_tranches;
                        } else if grace_left > 0 {
                            grace_left -= 1;
                        } else {
                            allow = false;
                        }
                    }
                    // Sliding rate_window gate (applied only on genuine progress, not
                    // during grace tranches, with percentage relative to initial_h, Codex R2-P2).
                    if allow && made_progress && rate_window > 0 && tranches_granted >= rate_window && !rate_history.is_empty() {
                        let old_h = rate_history[0];
                        let w_gain = old_h.saturating_sub(best_h_combined);
                        let base_h = if initial_h_combined < i32::MAX { initial_h_combined } else { old_h };
                        let w_pct = ((base_h as f64) * (rate_pct / 100.0)).round() as i32;
                        let w_cell = ((cell_h_unit as f64) * rate_cells).round() as i32;
                        let w_req = w_pct.max(w_cell).max(1);
                        if w_gain < w_req {
                            allow = false;
                        }
                    }
                    if allow {
                        if rate_window > 0 {
                            if rate_history.len() >= rate_window as usize {
                                rate_history.remove(0);
                            }
                            rate_history.push(best_h_combined);
                        }
                        budget = budget.saturating_add(tranche_step).min(hard_ceiling);
                        if made_progress {
                            tranche_ref_h = best_h_combined;
                        }
                        tranches_granted += 1;
                        extended = true;
                    }
                }
                if !extended {
                    if best_path.is_some() {
                        self.last_exhausted.store(false, AtomicOrdering::Relaxed);
                        return (best_path, total_iters, Vec::new());
                    }
                    self.last_exhausted.store(false, AtomicOrdering::Relaxed);
                    let mut merged = fwd_sink.tracker.get_blocked();
                    let mut seen: FxHashSet<(i32, i32, u8)> = merged.iter().copied().collect();
                    for b in bwd_sink.tracker.get_blocked() {
                        if seen.insert(b) {
                            merged.push(b);
                        }
                    }
                    return (None, total_iters, merged);
                }
            }

            // Deterministic cardinality criterion: expand the smaller frontier.
            let expand_fwd = fwd_open.len() <= bwd_open.len();
            total_iters += 1;
            if weighted_mode && best_path.is_some() {
                post_meet_iters = post_meet_iters.saturating_add(1);
                iters_since_improve = iters_since_improve.saturating_add(1);
            }
            if total_iters >= snapshot_at {
                tranche_ref_h = best_h_combined;
                snapshot_at = u32::MAX;
            }

            if expand_fwd {
                let entry = fwd_open.pop().unwrap();
                let cur_idx = entry.node_idx;
                let g = entry.g_score;
                let h_now = entry.f_score.saturating_sub(g);
                if h_now < best_h_combined {
                    best_h_combined = h_now;
                    if tranche_ref_h == i32::MAX {
                        tranche_ref_h = h_now;
                    }
                }
                fwd_store.set_closed(cur_idx);
                let (cgx, cgy, clayer) = fwd_store.coords(cur_idx);
                let cur_layer_u = clayer as usize;

                if let Some((bg, bidx)) = bwd_store.find_g_idx(cgx, cgy, clayer) {
                    consider_meet(&fwd_store, &bwd_store, cur_idx, g, bidx, bg, &mut best_mu, &mut best_path);
                }
                // Never expand past a target cell in forward search (prevents routing
                // through the target and doubling back to satisfy end_direction, Codex R2-P1).
                if cgx >= bi_tgt_min_x
                    && cgx <= bi_tgt_max_x
                    && cgy >= bi_tgt_min_y
                    && cgy <= bi_tgt_max_y
                    && target_set.contains(&GridState::new(cgx, cgy, clayer).as_key())
                {
                    continue;
                }

                let cur_steps = fwd_store.steps_of(cur_idx);
                let cur_last_via = fwd_store.last_via_of(cur_idx);
                let cur_tile_idx = (cur_idx >> 12) as usize;
                let cur_tx = cgx >> TILE_BITS;
                let cur_ty = cgy >> TILE_BITS;

                let prev_dir: Option<(i32, i32)> = fwd_store.parent(cur_idx).and_then(|pidx| {
                    let (px, py, pl) = fwd_store.coords(pidx);
                    if pl == clayer {
                        Some((cgx - px, cgy - py))
                    } else {
                        None
                    }
                });

                let layer_mult = self.layer_cost_or_default(cur_layer_u);
                let pref_dir = self.layer_direction_preferences.get(cur_layer_u).copied().unwrap_or(255);
                let raw_lm = opts.track_margin.at(cur_layer_u);
                let layer_margin = if raw_lm > 0.0 { raw_lm } else { 0.0 };

                if !self.layer_forbidden(cur_layer_u) {
                    let all_in_node_tile = ((cgx & 63) as u32).wrapping_sub(1) < 62
                        && ((cgy & 63) as u32).wrapping_sub(1) < 62;
                    let p_tx = cgx >> 4;
                    let p_ty = cgy >> 4;
                    let all_in_prox_tile = ((cgx & 15) as u32).wrapping_sub(1) < 14
                        && ((cgy & 15) as u32).wrapping_sub(1) < 14;
                    let has_lprox = if cur_layer_u < 64 {
                        (layer_prox_mask >> cur_layer_u) & 1 != 0
                    } else {
                        obstacles.has_layer_proximity(cur_layer_u)
                    };
                    let has_st_here = if cur_layer_u < 64 {
                        (st_cells_mask >> cur_layer_u) & 1 != 0
                    } else {
                        cur_layer_u < obstacles.source_target_cells.len()
                            && !obstacles.source_target_cells[cur_layer_u].is_empty()
                    };
                    let cur_stub_tile = if has_stub_prox { obstacles.stub_proximity.tile_slice(p_tx, p_ty) } else { None };
                    let cur_lprox_tile = if has_lprox && cur_layer_u < obstacles.layer_proximity_costs.len() {
                        obstacles.layer_proximity_costs[cur_layer_u].tile_slice(p_tx, p_ty)
                    } else { None };
                    let cur_base_lprox_tile = if has_lprox {
                        obstacles.base_layer_proximity_tile(cur_layer_u, p_tx, p_ty)
                    } else { None };
                    let cur_bga_col_tile = if has_lprox {
                        obstacles.bga_ball_column_tile(p_tx, p_ty)
                    } else { None };
                    let bga_exempt_net = obstacles.bga_ball_exempt_net;
                    let cur_ex_hoist: Option<([(&[i32; 256], Option<&[u64; 4]>); 12], u8, bool)> =
                        if has_lprox && !obstacles.exempt_proximity_entries.is_empty() {
                            let ptkey = pack_xy(p_tx, p_ty);
                            let mut tiles: [(&[i32; 256], Option<&[u64; 4]>); 12] =
                                [(&crate::obstacle_map::EMPTY_PROX_TILE, None); 12];
                            let mut n: u8 = 0;
                            let mut overflow = false;
                            for entry in &obstacles.exempt_proximity_entries {
                                if entry.skips_layer(cur_layer_u) {
                                    continue;
                                }
                                if let Some(tile) = entry
                                    .layers
                                    .get(cur_layer_u)
                                    .and_then(|m| m.tile_slice(p_tx, p_ty))
                                {
                                    if (n as usize) < 12 {
                                        let ex_m = entry
                                            .exempt_tiles
                                            .get(cur_layer_u)
                                            .and_then(|em| em.get(&ptkey));
                                        tiles[n as usize] = (tile, ex_m);
                                        n += 1;
                                    } else {
                                        overflow = true;
                                        break;
                                    }
                                }
                            }
                            if n > 0 || overflow {
                                Some((tiles, n, overflow))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    let cur_attr_tile = if has_vert_attr && has_attr_field && !has_bga && cur_layer_u < obstacles.attraction_field.len() {
                        obstacles.attraction_field[cur_layer_u].tile_slice(p_tx, p_ty)
                    } else { None };
                    let has_valid_layer = cur_layer_u < obstacles.num_layers;
                    let cur_phi = if has_attr_pot {
                        self.path_attraction_potential(cgx, cgy, clayer) as i64
                    } else { 0 };
                    let bi_end_dir_near = opts.norm_end_dir.is_some()
                        && bi_tgt_min_x <= bi_tgt_max_x
                        && (cgx as i64) >= (bi_tgt_min_x as i64) - 1
                        && (cgx as i64) <= (bi_tgt_max_x as i64) + 1
                        && (cgy as i64) >= (bi_tgt_min_y as i64) - 1
                        && (cgy as i64) <= (bi_tgt_max_y as i64) + 1;
                    let bi_neck_near = neck_zone.active
                        && (cgx as i64) >= (neck_zone.min_x as i64) - 1
                        && (cgx as i64) <= (neck_zone.max_x as i64) + 1
                        && (cgy as i64) >= (neck_zone.min_y as i64) - 1
                        && (cgy as i64) <= (neck_zone.max_y as i64) + 1;
                    let bi_mask3x3: Option<u16> = if has_valid_layer
                        && !has_bga
                        && (!(layer_margin > 0.0) || (bi_neck_near && !(opts.neck_margin > 0.0)))
                    {
                        obstacles.hoist_blocked_3x3(cgx, cgy, cur_layer_u)
                    } else {
                        None
                    };

                    const DIR_MASK3X3_BIT: [u8; 8] = [5, 2, 1, 0, 3, 6, 7, 8];
                    for (dir_idx, &(dx, dy)) in DIRECTIONS.iter().enumerate() {
                        let mut dir_pen = 0i64;
                        if let Some((sdx, sdy)) = opts.norm_start_dir {
                            if cur_steps < opts.direction_steps
                                && !GridRouter::is_within_45_degrees(dx, dy, sdx, sdy)
                            {
                                if soft_dir_pen > 0 {
                                    dir_pen += if dx * sdx + dy * sdy >= 0 { soft_dir_pen / 2 } else { soft_dir_pen };
                                } else {
                                    continue;
                                }
                            }
                        }

                        let ngx = cgx + dx;
                        let ngy = cgy + dy;
                        let same_tile = all_in_node_tile || ((ngx >> TILE_BITS) == cur_tx && (ngy >> TILE_BITS) == cur_ty);
                        let (existing_g, nb_closed) = if same_tile {
                            fwd_store.g_closed_in_tile(cur_tile_idx, ngx, ngy)
                        } else {
                            fwd_store.g_closed_at(ngx, ngy, clayer)
                        };
                        if nb_closed {
                            continue;
                        }

                        // Validate end_direction BEFORE relaxing a target cell in forward search
                        // (prevents illegal arrival from poisoning target slot, Codex R2-P1).
                        if bi_end_dir_near {
                            if let Some((end_dx, end_dy)) = opts.norm_end_dir {
                                if target_set.contains(&GridState::new(ngx, ngy, clayer).as_key()) {
                                    let alen = (dx as f64).hypot(dy as f64);
                                    let dot = (dx as f64 / alen) * end_dx + (dy as f64 / alen) * end_dy;
                                    if soft_dir_pen > 0 {
                                        if dot < -0.5 {
                                            dir_pen += soft_dir_pen;
                                        } else if dot < 0.707 {
                                            dir_pen += soft_dir_pen / 2;
                                        }
                                    } else if dot < -0.5 {
                                        continue;
                                    }
                                }
                            }
                        }

                        let eff_margin = if bi_neck_near && neck_zone.contains_either(cgx, cgy, ngx, ngy) {
                            layer_margin.min(opts.neck_margin)
                        } else {
                            layer_margin
                        };
                        let seg_blocked = if !(eff_margin > 0.0) {
                            if !has_valid_layer {
                                true
                            } else if let Some(m3) = bi_mask3x3 {
                                if ((m3 >> DIR_MASK3X3_BIT[dir_idx]) & 1) != 0 {
                                    !(has_st_here
                                        && obstacles.source_target_cells[cur_layer_u]
                                            .contains(&pack_xy(ngx, ngy)))
                                } else {
                                    false
                                }
                            } else {
                                obstacles.is_blocked_hoisted(ngx, ngy, cur_layer_u, has_bga, has_st_here)
                            }
                        } else {
                            obs_view
                                .get_or_insert_with(|| DilatedObstacleView::new(obstacles))
                                .segment_blocked(obstacles, cgx, cgy, ngx, ngy, cur_layer_u, eff_margin)
                        };
                        if seg_blocked {
                            fwd_sink.on_blocked(ngx, ngy, clayer);
                            continue;
                        }
                        if existing_g <= g {
                            continue;
                        }

                        let base_move = if dx != 0 && dy != 0 { DIAG_COST } else { ORTHO_COST };
                        let move_cost = if layer_mult == 1000 {
                            base_move as i64
                        } else {
                            (base_move as i64 * layer_mult as i64) / 1000
                        };
                        let turn_cost = match prev_dir {
                            Some((pdx, pdy)) if (pdx != 0 || pdy != 0) && (dx != pdx || dy != pdy) => {
                                let delta = (octant_index(dx, dy) - octant_index(pdx, pdy)).rem_euclid(8);
                                (self.turn_cost as i64 * delta.min(8 - delta) as i64) / 2
                            }
                            _ => 0i64,
                        };
                        let same_ptile = all_in_prox_tile || ((ngx >> 4) == p_tx && (ngy >> 4) == p_ty);
                        let p_slot = (((ngy & 15) << 4) | (ngx & 15)) as usize;
                        let stub_raw = if !has_stub_prox {
                            0
                        } else if same_ptile {
                            cur_stub_tile.map_or(0, |t| t[p_slot])
                        } else {
                            obstacles.stub_proximity.get(ngx, ngy)
                        };
                        let stub_cost = if stub_raw == 0 { 0 } else { obstacles.apply_stub_exempt(ngx, ngy, stub_raw) };
                        let layer_prox = if !has_lprox {
                            0
                        } else if same_ptile {
                            let mut lp = cur_lprox_tile.map_or(0, |t| t[p_slot]).max(cur_base_lprox_tile.map_or(0, |t| t[p_slot]));
                            if let Some((ref tiles, n, overflow)) = cur_ex_hoist {
                                if overflow {
                                    lp = lp.max(obstacles.get_exempt_layer_proximity_cost(ngx, ngy, cur_layer_u));
                                } else {
                                    for idx in 0..(n as usize) {
                                        let (et, ex_m) = tiles[idx];
                                        let v = et[p_slot];
                                        if v > lp {
                                            let is_ex = match ex_m {
                                                Some(m) => ((m[p_slot >> 6] >> (p_slot & 63)) & 1) != 0,
                                                None => false,
                                            };
                                            if !is_ex {
                                                lp = v;
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(bt) = cur_bga_col_tile {
                                let bc = bt[p_slot];
                                if bc.has_overflow != 0 {
                                    lp = lp.max(obstacles.get_layer_proximity_cost(ngx, ngy, cur_layer_u));
                                } else if bc.applies_inline(bga_exempt_net, cur_layer_u) {
                                    lp = lp.max(bc.cost);
                                }
                            }
                            lp
                        } else {
                            obstacles.get_layer_proximity_cost(ngx, ngy, cur_layer_u)
                        };
                        let proximity_cost = (stub_cost as i64) + (layer_prox as i64);
                        let attraction_bonus = if !has_vert_attr || stub_raw > 0 {
                            0i64
                        } else if has_attr_field && !has_bga {
                            if same_ptile {
                                cur_attr_tile.map_or(0, |t| t[p_slot]) as i64
                            } else if cur_layer_u < obstacles.attraction_field.len() {
                                obstacles.attraction_field[cur_layer_u].get(ngx, ngy) as i64
                            } else {
                                0i64
                            }
                        } else {
                            obstacles.get_cross_layer_attraction(
                                ngx, ngy, cur_layer_u, self.vertical_attraction_radius, self.vertical_attraction_bonus,
                            ) as i64
                        };
                        let direction_penalty = match pref_dir {
                            0 => if dy != 0 { self.direction_preference_cost as i64 } else { 0 },
                            1 => if dx != 0 { self.direction_preference_cost as i64 } else { 0 },
                            _ => 0,
                        };
                        let path_discount_pct = if has_path_attr {
                            self.get_path_attraction_bonus(ngx, ngy, clayer, dx, dy)
                        } else { 0 };
                        let base_step = move_cost
                            .saturating_add(turn_cost)
                            .saturating_add(proximity_cost)
                            .saturating_add(direction_penalty)
                            .saturating_add(dir_pen);
                        let floor_step = move_cost / 10;
                        let after_vert = base_step.saturating_sub(attraction_bonus).max(floor_step);
                        let mut step_i64 = if path_discount_pct == 0 {
                            after_vert
                        } else {
                            (after_vert.saturating_mul((100 - path_discount_pct) as i64) / 100).max(floor_step)
                        };
                        if has_attr_pot {
                            let d_phi = self.path_attraction_potential(ngx, ngy, clayer) as i64 - cur_phi;
                            step_i64 = step_i64.saturating_sub(d_phi).max(floor_step);
                        }
                        if has_lane_price {
                            step_i64 = step_i64.saturating_add(self.lane_price(ngx, ngy, clayer) as i64);
                        }
                        let new_g = g.saturating_add(step_i64.clamp(0, i32::MAX as i64) as i32);

                        if new_g < existing_g {
                            let nb_idx = if same_tile {
                                fwd_store.relax_in_tile(cur_tile_idx, ngx, ngy, new_g, cur_idx, cur_steps + 1)
                            } else {
                                fwd_store.relax(ngx, ngy, clayer, new_g, cur_idx, cur_steps + 1)
                            };
                            if track_last_via {
                                fwd_store.set_last_via(nb_idx, cur_last_via);
                            }
                            if let Some((bg, bidx)) = bwd_store.find_g_idx(ngx, ngy, clayer) {
                                consider_meet(&fwd_store, &bwd_store, nb_idx, new_g, bidx, bg, &mut best_mu, &mut best_path);
                            }
                            let nb_state = GridState::new(ngx, ngy, clayer);
                            let h = self.heuristic_to_targets_fast(
                                &nb_state,
                                &target_states,
                                &fwd_target_hint,
                                fwd_single_target,
                                min_layer_cost,
                                layer_mult as i64,
                                paid_via_h_cost,
                                &fwd_free_via_hint,
                            );
                            fwd_open.push(OpenEntry {
                                f_score: new_g.saturating_add(h),
                                g_score: new_g,
                                node_idx: nb_idx,
                                counter: fwd_counter,
                            });
                            fwd_counter += 1;
                        }
                    }
                }

                // Forward via transitions: clayer -> dest_layer
                let free_here = obstacles.is_free_via(cgx, cgy);
                if !obstacles.is_via_blocked_rung(cgx, cgy, opts.via_rung) || free_here {
                    let in_neck_here = neck_zone.contains(cgx, cgy);
                    let short_dip_pen = if !free_here
                        && track_last_via
                        && cur_last_via != NO_LAST_VIA
                    {
                        let vx = (cgx - cur_last_via.0) as i64;
                        let vy = (cgy - cur_last_via.1) as i64;
                        let r = opts.via_min_span_cells as i64;
                        if vx * vx + vy * vy < r * r { opts.via_short_dip_penalty } else { 0 }
                    } else { 0 };
                    let via_cost = if free_here { 0 } else { self.via_cost };
                    let stub_prox_here = obstacles.get_stub_proximity_cost(cgx, cgy);
                    let cur_lc = self.layer_cost_or_default(cur_layer_u) as i64;
                    let cur_phi_v = if has_attr_pot {
                        self.path_attraction_potential(cgx, cgy, clayer) as i64
                    } else { 0 };
                    let cell_probe = obstacles.cell_block_probe(cgx, cgy, has_bga);
                    fwd_store.prepare_col(cur_tx, cur_ty, obstacles.num_layers);

                    for dl in 0..(obstacles.num_layers as u8) {
                        let dl_u = dl as usize;
                        if dl == clayer || self.layer_forbidden(dl_u) {
                            continue;
                        }
                        let (existing_g, nb_closed) = fwd_store.g_closed_in_col_slot((cur_idx & 4095) as usize, cgx, cgy, dl);
                        if nb_closed {
                            continue;
                        }
                        let raw_bm = opts.track_margin.at(dl_u);
                        let bm = if raw_bm > 0.0 { raw_bm } else { 0.0 };
                        let eff_m = if in_neck_here { bm.min(opts.neck_margin) } else { bm };
                        let blocked = if !(eff_m > 0.0) {
                            let has_st_dest = if dl_u < 64 {
                                (st_cells_mask >> dl_u) & 1 != 0
                            } else {
                                dl_u < obstacles.source_target_cells.len()
                                    && !obstacles.source_target_cells[dl_u].is_empty()
                            };
                            cell_probe.is_blocked_at(obstacles, dl_u, has_st_dest)
                        } else {
                            obs_view
                                .get_or_insert_with(|| DilatedObstacleView::new(obstacles))
                                .segment_blocked(obstacles, cgx, cgy, cgx, cgy, dl_u, eff_m)
                        };
                        if blocked {
                            fwd_sink.on_blocked(cgx, cgy, dl);
                            continue;
                        }
                        let has_lprox_dest = if dl_u < 64 {
                            (layer_prox_mask >> dl_u) & 1 != 0
                        } else {
                            obstacles.has_layer_proximity(dl_u)
                        };
                        let dest_lprox = if has_lprox_dest {
                            obstacles.get_layer_proximity_cost(cgx, cgy, dl_u) as i64
                        } else {
                            0i64
                        };
                        let prox_sum = (stub_prox_here as i64).saturating_add(dest_lprox);
                        let prox_cost = prox_sum.saturating_mul(self.via_proximity_cost as i64);
                        let dest_lc = self.layer_cost_or_default(dl_u) as i64;
                        let combined_via = ((via_cost as i64) + (dest_lc - cur_lc)).max(0);
                        let via_shaping = if has_attr_pot {
                            self.path_attraction_potential(cgx, cgy, dl) as i64 - cur_phi_v
                        } else { 0 };
                        let via_edge = combined_via
                            .saturating_add(short_dip_pen as i64)
                            .saturating_add(prox_cost)
                            .saturating_sub(via_shaping)
                            .clamp(0, i32::MAX as i64) as i32;
                        let new_g = g.saturating_add(via_edge);
                        if new_g < existing_g {
                            let nb_idx = fwd_store.relax_in_col_slot((cur_idx & 4095) as usize, cgx, cgy, dl, new_g, cur_idx, cur_steps);
                            if track_last_via {
                                fwd_store.set_last_via(nb_idx, if free_here { cur_last_via } else { (cgx, cgy) });
                            }
                            if let Some((bg, bidx)) = bwd_store.find_g_idx(cgx, cgy, dl) {
                                consider_meet(&fwd_store, &bwd_store, nb_idx, new_g, bidx, bg, &mut best_mu, &mut best_path);
                            }
                            let nb_state = GridState::new(cgx, cgy, dl);
                            let h = self.heuristic_to_targets_fast(
                                &nb_state,
                                &target_states,
                                &fwd_target_hint,
                                fwd_single_target,
                                min_layer_cost,
                                dest_lc,
                                paid_via_h_cost,
                                &fwd_free_via_hint,
                            );
                            fwd_open.push(OpenEntry {
                                f_score: new_g.saturating_add(h),
                                g_score: new_g,
                                node_idx: nb_idx,
                                counter: fwd_counter,
                            });
                            fwd_counter += 1;
                        }
                    }
                }
            } else {
                // BACKWARD expansion: expanding from `current` to `neighbor` represents
                // the exact forward edge `neighbor -> current`!
                let entry = bwd_open.pop().unwrap();
                let cur_idx = entry.node_idx;
                let g = entry.g_score;
                let h_now = entry.f_score.saturating_sub(g);
                if h_now < best_h_combined {
                    best_h_combined = h_now;
                    if tranche_ref_h == i32::MAX {
                        tranche_ref_h = h_now;
                    }
                }
                bwd_store.set_closed(cur_idx);
                let (cgx, cgy, clayer) = bwd_store.coords(cur_idx);
                let cur_layer_u = clayer as usize;

                if let Some((fg, fidx)) = fwd_store.find_g_idx(cgx, cgy, clayer) {
                    consider_meet(&fwd_store, &bwd_store, fidx, fg, cur_idx, g, &mut best_mu, &mut best_path);
                }
                if opts.norm_start_dir.is_none()
                    && cgx >= bi_src_min_x
                    && cgx <= bi_src_max_x
                    && cgy >= bi_src_min_y
                    && cgy <= bi_src_max_y
                    && source_exact.contains(&(cgx, cgy, clayer))
                {
                    continue;
                }

                let cur_steps = bwd_store.steps_of(cur_idx);
                let cur_last_via = bwd_store.last_via_of(cur_idx);
                let cur_tile_idx = (cur_idx >> 12) as usize;
                let cur_tx = cgx >> TILE_BITS;
                let cur_ty = cgy >> TILE_BITS;

                // Backward parent is the NEXT node in the forward path: `current -> parent`.
                // So forward outgoing direction after `current` is `(px - cgx, py - cgy)`.
                let next_fwd_dir: Option<(i32, i32)> = bwd_store.parent(cur_idx).and_then(|pidx| {
                    let (px, py, pl) = bwd_store.coords(pidx);
                    if pl == clayer {
                        Some((px - cgx, py - cgy))
                    } else {
                        None
                    }
                });

                let layer_mult = self.layer_cost_or_default(cur_layer_u);
                let pref_dir = self.layer_direction_preferences.get(cur_layer_u).copied().unwrap_or(255);
                let raw_lm = opts.track_margin.at(cur_layer_u);
                let layer_margin = if raw_lm > 0.0 { raw_lm } else { 0.0 };

                if !self.layer_forbidden(cur_layer_u) {
                    let all_in_node_tile = ((cgx & 63) as u32).wrapping_sub(1) < 62
                        && ((cgy & 63) as u32).wrapping_sub(1) < 62;
                    let has_st_here = if cur_layer_u < 64 {
                        (st_cells_mask >> cur_layer_u) & 1 != 0
                    } else {
                        cur_layer_u < obstacles.source_target_cells.len()
                            && !obstacles.source_target_cells[cur_layer_u].is_empty()
                    };
                    let has_valid_layer = cur_layer_u < obstacles.num_layers;
                    let cur_zero_blocked = !has_valid_layer
                        || obstacles.is_blocked_hoisted(cgx, cgy, cur_layer_u, has_bga, has_st_here);
                    let cur_is_target_seed = bwd_store.parent(cur_idx).is_none();

                    // Forward edge `neighbor -> current` enters `current`: hoist `current`'s
                    // cell costs ONCE outside the 8-neighbor loop!
                    let stub_raw_cur = if has_stub_prox { obstacles.stub_proximity.get(cgx, cgy) } else { 0 };
                    let stub_cost_cur = if stub_raw_cur == 0 { 0 } else { obstacles.apply_stub_exempt(cgx, cgy, stub_raw_cur) };
                    let layer_prox_cur = if (cur_layer_u < 64 && ((layer_prox_mask >> cur_layer_u) & 1 != 0))
                        || (cur_layer_u >= 64 && obstacles.has_layer_proximity(cur_layer_u))
                    {
                        obstacles.get_layer_proximity_cost(cgx, cgy, cur_layer_u)
                    } else { 0 };
                    let proximity_cost_cur = (stub_cost_cur as i64) + (layer_prox_cur as i64);
                    let attraction_bonus_cur = if !has_vert_attr || stub_raw_cur > 0 {
                        0i64
                    } else if has_attr_field && !has_bga && cur_layer_u < obstacles.attraction_field.len() {
                        obstacles.attraction_field[cur_layer_u].get(cgx, cgy) as i64
                    } else {
                        obstacles.get_cross_layer_attraction(
                            cgx, cgy, cur_layer_u, self.vertical_attraction_radius, self.vertical_attraction_bonus,
                        ) as i64
                    };
                    let lane_p_cur = if has_lane_price {
                        self.lane_price(cgx, cgy, clayer) as i64
                    } else { 0 };
                    let cur_phi = if has_attr_pot {
                        self.path_attraction_potential(cgx, cgy, clayer) as i64
                    } else { 0 };

                    for (bdx, bdy) in DIRECTIONS {
                        // Forward move is `neighbor -> current`, so forward delta is `(-bdx, -bdy)`.
                        let fdx = -bdx;
                        let fdy = -bdy;

                        let mut dir_pen = 0i64;
                        if let Some((end_dx, end_dy)) = opts.norm_end_dir {
                            if cur_is_target_seed {
                                let alen = (fdx as f64).hypot(fdy as f64);
                                let dot = (fdx as f64 / alen) * end_dx + (fdy as f64 / alen) * end_dy;
                                if soft_dir_pen > 0 {
                                    if dot < -0.5 {
                                        dir_pen += soft_dir_pen;
                                    } else if dot < 0.707 {
                                        dir_pen += soft_dir_pen / 2;
                                    }
                                } else if dot < -0.5 {
                                    continue;
                                }
                            }
                        }

                        let ngx = cgx + bdx;
                        let ngy = cgy + bdy;
                        let same_tile = all_in_node_tile || ((ngx >> TILE_BITS) == cur_tx && (ngy >> TILE_BITS) == cur_ty);
                        let (existing_g, nb_closed) = if same_tile {
                            bwd_store.g_closed_in_tile(cur_tile_idx, ngx, ngy)
                        } else {
                            bwd_store.g_closed_at(ngx, ngy, clayer)
                        };
                        if nb_closed {
                            continue;
                        }

                        let eff_margin = if neck_zone.contains_either(ngx, ngy, cgx, cgy) {
                            layer_margin.min(opts.neck_margin)
                        } else {
                            layer_margin
                        };
                        // Forward edge is (ngx, ngy) -> (cgx, cgy): validate forward
                        // destination (cgx, cgy) AND prune blocked non-source predecessors
                        // while allowing a source seeded on a blocked cell (Codex #2).
                        let seg_blocked = if !(eff_margin > 0.0) {
                            if cur_zero_blocked {
                                true
                            } else {
                                let nb_blocked = obstacles.is_blocked_hoisted(ngx, ngy, cur_layer_u, has_bga, has_st_here);
                                nb_blocked && !source_set.contains(&GridState::new(ngx, ngy, clayer).as_key())
                            }
                        } else {
                            obs_view
                                .get_or_insert_with(|| DilatedObstacleView::new(obstacles))
                                .segment_blocked(obstacles, ngx, ngy, cgx, cgy, cur_layer_u, eff_margin)
                        };
                        if seg_blocked {
                            if cur_zero_blocked && !(eff_margin > 0.0) {
                                bwd_sink.on_blocked(cgx, cgy, clayer);
                            } else {
                                bwd_sink.on_blocked(ngx, ngy, clayer);
                            }
                            continue;
                        }

                        let base_move = if fdx != 0 && fdy != 0 { DIAG_COST } else { ORTHO_COST };
                        let move_cost = if layer_mult == 1000 {
                            base_move as i64
                        } else {
                            (base_move as i64 * layer_mult as i64) / 1000
                        };
                        let turn_cost = match next_fwd_dir {
                            Some((ndx, ndy)) if (ndx != 0 || ndy != 0) && (ndx != fdx || ndy != fdy) => {
                                let delta = (octant_index(ndx, ndy) - octant_index(fdx, fdy)).rem_euclid(8);
                                (self.turn_cost as i64 * delta.min(8 - delta) as i64) / 2
                            }
                            _ => 0i64,
                        };
                        let direction_penalty = match pref_dir {
                            0 => if fdy != 0 { self.direction_preference_cost as i64 } else { 0 },
                            1 => if fdx != 0 { self.direction_preference_cost as i64 } else { 0 },
                            _ => 0,
                        };
                        let path_discount_pct = if has_path_attr {
                            self.get_path_attraction_bonus(cgx, cgy, clayer, fdx, fdy)
                        } else { 0 };
                        let base_step = move_cost
                            .saturating_add(turn_cost)
                            .saturating_add(proximity_cost_cur)
                            .saturating_add(direction_penalty)
                            .saturating_add(dir_pen);
                        let floor_step = move_cost / 10;
                        let after_vert = base_step.saturating_sub(attraction_bonus_cur).max(floor_step);
                        let mut step_i64 = if path_discount_pct == 0 {
                            after_vert
                        } else {
                            (after_vert.saturating_mul((100 - path_discount_pct) as i64) / 100).max(floor_step)
                        };
                        if has_attr_pot {
                            let d_phi = cur_phi - self.path_attraction_potential(ngx, ngy, clayer) as i64;
                            step_i64 = step_i64.saturating_sub(d_phi).max(floor_step);
                        }
                        if has_lane_price {
                            step_i64 = step_i64.saturating_add(lane_p_cur);
                        }
                        let new_g = g.saturating_add(step_i64.clamp(0, i32::MAX as i64) as i32);

                        if new_g < existing_g {
                            let nb_idx = if same_tile {
                                bwd_store.relax_in_tile(cur_tile_idx, ngx, ngy, new_g, cur_idx, cur_steps + 1)
                            } else {
                                bwd_store.relax(ngx, ngy, clayer, new_g, cur_idx, cur_steps + 1)
                            };
                            if track_last_via {
                                bwd_store.set_last_via(nb_idx, cur_last_via);
                            }
                            if let Some((fg, fidx)) = fwd_store.find_g_idx(ngx, ngy, clayer) {
                                consider_meet(&fwd_store, &bwd_store, fidx, fg, nb_idx, new_g, &mut best_mu, &mut best_path);
                            }
                            let nb_state = GridState::new(ngx, ngy, clayer);
                            let h = self.heuristic_to_targets_dir::<true>(
                                &nb_state,
                                &source_states,
                                &bwd_target_hint,
                                bwd_single_target,
                                min_layer_cost,
                                layer_mult as i64,
                                paid_via_h_cost,
                                &bwd_free_via_hint,
                            );
                            bwd_open.push(OpenEntry {
                                f_score: new_g.saturating_add(h),
                                g_score: new_g,
                                node_idx: nb_idx,
                                counter: bwd_counter,
                            });
                            bwd_counter += 1;
                        }
                    }
                }

                // Backward via transitions: clayer -> prev_layer (forward: prev_layer -> clayer)
                let free_here = obstacles.is_free_via(cgx, cgy);
                if !self.layer_forbidden(cur_layer_u)
                    && (!obstacles.is_via_blocked_rung(cgx, cgy, opts.via_rung) || free_here)
                {
                    let in_neck_here = neck_zone.contains(cgx, cgy);
                    let short_dip_pen = if !free_here
                        && track_last_via
                        && cur_last_via != NO_LAST_VIA
                    {
                        let vx = (cgx - cur_last_via.0) as i64;
                        let vy = (cgy - cur_last_via.1) as i64;
                        let r = opts.via_min_span_cells as i64;
                        if vx * vx + vy * vy < r * r { opts.via_short_dip_penalty } else { 0 }
                    } else { 0 };
                    let via_cost = if free_here { 0 } else { self.via_cost };
                    let stub_prox_here = obstacles.get_stub_proximity_cost(cgx, cgy);
                    let dest_lc = self.layer_cost_or_default(cur_layer_u) as i64;
                    let prox_sum = (stub_prox_here as i64)
                        .saturating_add(obstacles.get_layer_proximity_cost(cgx, cgy, cur_layer_u) as i64);
                    let prox_cost = prox_sum.saturating_mul(self.via_proximity_cost as i64);
                    let cur_phi_v = if has_attr_pot {
                        self.path_attraction_potential(cgx, cgy, clayer) as i64
                    } else { 0 };

                    // Forward via `pl -> clayer` lands on `clayer` with `clayer`'s margin (Codex #2).
                    let raw_dest_m = opts.track_margin.at(cur_layer_u);
                    let dest_bm = if raw_dest_m > 0.0 { raw_dest_m } else { 0.0 };
                    let dest_eff_m = if in_neck_here { dest_bm.min(opts.neck_margin) } else { dest_bm };
                    let dest_blocked = if !(dest_eff_m > 0.0) {
                        obstacles.is_blocked(cgx, cgy, cur_layer_u)
                    } else {
                        obs_view
                            .get_or_insert_with(|| DilatedObstacleView::new(obstacles))
                            .segment_blocked(obstacles, cgx, cgy, cgx, cgy, cur_layer_u, dest_eff_m)
                    };
                    if dest_blocked {
                        bwd_sink.on_blocked(cgx, cgy, clayer);
                    } else {
                    let cell_probe = obstacles.cell_block_probe(cgx, cgy, has_bga);
                    bwd_store.prepare_col(cur_tx, cur_ty, obstacles.num_layers);
                    for pl in 0..(obstacles.num_layers as u8) {
                        if pl == clayer {
                            continue;
                        }
                        let pl_u = pl as usize;
                        let is_src_seed = source_set.contains(&GridState::new(cgx, cgy, pl).as_key());
                        if self.layer_forbidden(pl_u) && !is_src_seed {
                            continue;
                        }
                        let (existing_g, nb_closed) = bwd_store.g_closed_in_col_slot((cur_idx & 4095) as usize, cgx, cgy, pl);
                        if nb_closed {
                            continue;
                        }
                        let has_st_pl = if pl_u < 64 {
                            (st_cells_mask >> pl_u) & 1 != 0
                        } else {
                            pl_u < obstacles.source_target_cells.len()
                                && !obstacles.source_target_cells[pl_u].is_empty()
                        };
                        let pl_blocked = cell_probe.is_blocked_at(obstacles, pl_u, has_st_pl);
                        if pl_blocked && !is_src_seed {
                            bwd_sink.on_blocked(cgx, cgy, pl);
                            continue;
                        }
                        let prev_lc = self.layer_cost_or_default(pl_u) as i64;
                        let combined_via = ((via_cost as i64) + (dest_lc - prev_lc)).max(0);
                        let via_shaping = if has_attr_pot {
                            cur_phi_v - self.path_attraction_potential(cgx, cgy, pl) as i64
                        } else { 0 };
                        let via_edge = combined_via
                            .saturating_add(short_dip_pen as i64)
                            .saturating_add(prox_cost)
                            .saturating_sub(via_shaping)
                            .clamp(0, i32::MAX as i64) as i32;
                        let new_g = g.saturating_add(via_edge);
                        if new_g < existing_g {
                            let nb_idx = bwd_store.relax_in_col_slot((cur_idx & 4095) as usize, cgx, cgy, pl, new_g, cur_idx, cur_steps);
                            if track_last_via {
                                bwd_store.set_last_via(nb_idx, if free_here { cur_last_via } else { (cgx, cgy) });
                            }
                            if let Some((fg, fidx)) = fwd_store.find_g_idx(cgx, cgy, pl) {
                                consider_meet(&fwd_store, &bwd_store, fidx, fg, nb_idx, new_g, &mut best_mu, &mut best_path);
                            }
                            let nb_state = GridState::new(cgx, cgy, pl);
                            let h = self.heuristic_to_targets_dir::<true>(
                                &nb_state,
                                &source_states,
                                &bwd_target_hint,
                                bwd_single_target,
                                min_layer_cost,
                                prev_lc,
                                paid_via_h_cost,
                                &bwd_free_via_hint,
                            );
                            bwd_open.push(OpenEntry {
                                f_score: new_g.saturating_add(h),
                                g_score: new_g,
                                node_idx: nb_idx,
                                counter: bwd_counter,
                            });
                            bwd_counter += 1;
                        }
                    }
                    }
                }
            }
        }
    }
}

impl GridRouter {
    /// FORBIDDEN LAYER (`--layer-costs -1` => a negative entry in `layer_costs`):
    /// the router never places a track on, nor ends a via on, such a layer. It
    /// still acts as an obstacle (its copper blocks via barrels) and through-vias
    /// may SPAN it (a via is one direct edge to its target layer).
    #[inline]
    fn layer_forbidden(&self, layer: usize) -> bool {
        self.layer_costs.get(layer).map_or(false, |&c| c < 0)
    }

    /// Cost to use in arithmetic; a forbidden/missing layer folds to the neutral
    /// 1.0x (1000) so the sentinel can never leak into a subtraction/multiply.
    #[inline]
    fn layer_cost_or_default(&self, layer: usize) -> i32 {
        match self.layer_costs.get(layer).copied() {
            Some(c) if c >= 0 => c,
            _ => 1000,
        }
    }

    /// Minimum non-forbidden layer cost (A1: exclude FORBIDDEN sentinels < 0 —
    /// else min() returns the sentinel and pollutes the start penalty + the
    /// admissibility-scaled heuristic). Shared by the source init + heuristic.
    #[inline]
    fn min_valid_layer_cost(&self) -> i32 {
        self.layer_costs.iter().copied().filter(|&c| c >= 0).min().unwrap_or(1000)
    }


    /// Upstream off-lane pricing (`1bc3c0803`): free within `lane_free` of a
    /// same-layer lane point, rising linearly over `lane_ramp` to
    /// `lane_prices[layer]` outside `lane_free + lane_ramp` (or off-layer).
    #[inline]
    fn lane_price(&self, x: i32, y: i32, layer: u8) -> i32 {
        if self.lane_path.is_empty() {
            return 0;
        }
        let full = match self.lane_prices.get(layer as usize) {
            Some(&p) if p > 0 => p,
            _ => return 0,
        };
        let reach: i64 = (self.lane_free as i64).saturating_add(self.lane_ramp as i64);
        let bucket_size: i64 = (reach / 2).max(1);
        let r2: i128 = (reach as i128) * (reach as i128);
        let x64 = x as i64;
        let y64 = y as i64;
        let bx0 = (x64 - reach).div_euclid(bucket_size);
        let bx1 = (x64 + reach).div_euclid(bucket_size);
        let by0 = (y64 - reach).div_euclid(bucket_size);
        let by1 = (y64 + reach).div_euclid(bucket_size);
        let mut best = i128::MAX;
        for bx in bx0..=bx1 {
            let bxi = bx.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            for by in by0..=by1 {
                let byi = by.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                let Some(idxs) = self.lane_buckets.get(&pack_xy(bxi, byi)) else {
                    continue;
                };
                for &i in idxs {
                    let (px, py, pl) = self.lane_path[i as usize];
                    if pl != layer {
                        continue;
                    }
                    let ddx = (x64 - px as i64) as i128;
                    let ddy = (y64 - py as i64) as i128;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 < best {
                        best = d2;
                    }
                }
            }
        }
        if best > r2 {
            return full;
        }
        let d = (best as f64).sqrt();
        let over = d - self.lane_free as f64;
        if over <= 0.0 {
            return 0;
        }
        ((full as f64) * (over / self.lane_ramp as f64).min(1.0)).round() as i32
    }

    /// Fast admissible + consistent octile heuristic to nearest target.
    /// Respects free through-hole vias via detour-aware `FreeViaHint` and unequal
    /// layer costs (`via_h = (via_cost + dest_lc - cur_lc).max(0)`), staying razor-tight
    /// when TH pads are distant while strictly optimal when free vias are nearby.
    #[inline]
    fn heuristic_to_targets_fast(
        &self,
        state: &GridState,
        targets: &[GridState],
        hint: &TargetHint,
        single_target: Option<GridState>,
        min_layer_cost: i32,
        cur_layer_cost: i64,
        paid_via_cost: i64,
        free_via_hint: &FreeViaHint,
    ) -> i32 {
        self.heuristic_to_targets_dir::<false>(
            state, targets, hint, single_target, min_layer_cost,
            cur_layer_cost, paid_via_cost, free_via_hint,
        )
    }

    fn heuristic_to_targets_dir<const BACKWARD: bool>(
        &self,
        state: &GridState,
        targets: &[GridState],
        hint: &TargetHint,
        single_target: Option<GridState>,
        min_layer_cost: i32,
        cur_layer_cost: i64,
        paid_via_cost: i64,
        free_via_hint: &FreeViaHint,
    ) -> i32 {
        if targets.is_empty() {
            return 0;
        }
        let min_lc = min_layer_cost as i64;
        let unit_diag = (DIAG_COST as i64).saturating_mul(min_lc) / 1000;
        let unit_orth = (ORTHO_COST as i64).saturating_mul(min_lc) / 1000;
        let prox_h = self.proximity_heuristic_cost as i64;

        let raw_h: i32 = if let Some(t) = single_target {
            let dx = (state.gx as i64 - t.gx as i64).abs();
            let dy = (state.gy as i64 - t.gy as i64).abs();
            let diag = dx.min(dy);
            let orth = (dx - dy).abs();
            let base = diag.saturating_mul(unit_diag)
                .saturating_add(orth.saturating_mul(unit_orth));
            let dest_lc = self.layer_cost_or_default(t.layer as usize) as i64;
            let init_g = if BACKWARD { (dest_lc - min_lc).max(0) } else { 0 };
            let mut h = if state.layer != t.layer {
                let (paid_vh, free_vh) = if BACKWARD {
                    (
                        paid_via_cost.saturating_add(cur_layer_cost - dest_lc).max(0),
                        (cur_layer_cost - dest_lc).max(0),
                    )
                } else {
                    (
                        paid_via_cost.saturating_add(dest_lc - cur_layer_cost).max(0),
                        (dest_lc - cur_layer_cost).max(0),
                    )
                };
                let paid_h = base.saturating_add(paid_vh);
                let core = if free_via_hint.mode != FreeViaMode::Inactive {
                    let mut d_s_cache = [0i64; MAX_EXACT_FREE_VIAS];
                    let mut d_s_ready = false;
                    let detour = free_via_hint.best_detour_for_target(
                        state.gx, state.gy, 0, base, unit_diag, unit_orth,
                        &mut d_s_cache, &mut d_s_ready,
                    );
                    paid_h.min(detour.saturating_add(free_vh))
                } else {
                    paid_h
                };
                init_g.saturating_add(core)
            } else {
                init_g.saturating_add(base)
            };
            if prox_h > 0 {
                h = h.saturating_add((diag.saturating_add(orth)).saturating_mul(prox_h));
            }
            h.clamp(0, i32::MAX as i64) as i32
        } else if hint.count > BBOX_HEURISTIC_MIN_TARGETS {
            if let Some(ref mb) = hint.multi_box {
                mb.heuristic(
                    state, unit_diag, unit_orth,
                    if BACKWARD { (cur_layer_cost - min_lc).max(0) } else { 0 },
                    |_, layer| {
                        let dest = self.layer_cost_or_default(layer as usize) as i64;
                        let init = if BACKWARD { (dest - min_lc).max(0) } else { 0 };
                        let delta = if BACKWARD { cur_layer_cost - dest } else { dest - cur_layer_cost };
                        (init, ViaBounds::new(delta, paid_via_cost))
                    },
                    free_via_hint, self.proximity_heuristic_cost,
                )
            } else {
                0
            }
        } else {
            let mut min_h = i64::MAX;
            let sgx = state.gx as i64;
            let sgy = state.gy as i64;
            let mut d_s_cache = [0i64; MAX_EXACT_FREE_VIAS];
            let mut d_s_ready = false;
            let same_init_g = if BACKWARD { (cur_layer_cost - min_lc).max(0) } else { 0 };
            // Same-layer targets first so triangle-inequality pruning skips
            // cross-layer free-via scans when a same-layer target is already closer.
            for target in targets {
                if state.layer != target.layer {
                    continue;
                }
                let dx = (sgx - target.gx as i64).abs();
                let dy = (sgy - target.gy as i64).abs();
                let diag = dx.min(dy);
                let orth = (dx - dy).abs();
                let mut h = same_init_g
                    .saturating_add(diag.saturating_mul(unit_diag))
                    .saturating_add(orth.saturating_mul(unit_orth));
                if prox_h > 0 {
                    h = h.saturating_add((diag.saturating_add(orth)).saturating_mul(prox_h));
                }
                if h < min_h {
                    min_h = h;
                }
            }
            for (ti, target) in targets.iter().enumerate() {
                if state.layer == target.layer {
                    continue;
                }
                let dx = (sgx - target.gx as i64).abs();
                let dy = (sgy - target.gy as i64).abs();
                let diag = dx.min(dy);
                let orth = (dx - dy).abs();
                let base = diag.saturating_mul(unit_diag)
                    .saturating_add(orth.saturating_mul(unit_orth));
                let prox_term = if prox_h > 0 {
                    (diag.saturating_add(orth)).saturating_mul(prox_h)
                } else {
                    0
                };
                let dest_lc = self.layer_cost_or_default(target.layer as usize) as i64;
                let (init_g, paid_vh, free_vh) = if BACKWARD {
                    (
                        (dest_lc - min_lc).max(0),
                        paid_via_cost.saturating_add(cur_layer_cost - dest_lc).max(0),
                        (cur_layer_cost - dest_lc).max(0),
                    )
                } else {
                    (
                        0,
                        paid_via_cost.saturating_add(dest_lc - cur_layer_cost).max(0),
                        (dest_lc - cur_layer_cost).max(0),
                    )
                };
                let min_vh = if free_via_hint.mode != FreeViaMode::Inactive { free_vh } else { paid_vh };
                if init_g.saturating_add(base).saturating_add(min_vh).saturating_add(prox_term) >= min_h {
                    continue;
                }
                let paid_h = base.saturating_add(paid_vh);
                let core_h = if free_via_hint.mode != FreeViaMode::Inactive {
                    let detour = free_via_hint.best_detour_for_target(
                        state.gx, state.gy, ti, base, unit_diag, unit_orth,
                        &mut d_s_cache, &mut d_s_ready,
                    );
                    paid_h.min(detour.saturating_add(free_vh))
                } else {
                    paid_h
                };
                let h = init_g.saturating_add(core_h).saturating_add(prox_term);
                if h < min_h {
                    min_h = h;
                }
            }
            min_h.clamp(0, i32::MAX as i64) as i32
        };

        if self.h_weight == 1.0 {
            raw_h
        } else {
            ((raw_h as f64) * (self.h_weight as f64)).clamp(0.0, i32::MAX as f64) as i32
        }
    }

    /// Octile distance heuristic to nearest target (convenience wrapper).
    #[inline]
    #[allow(dead_code)]
    fn heuristic_to_targets(&self, state: &GridState, targets: &[GridState],
                            hint: &TargetHint) -> i32 {
        let min_layer_cost = self.min_valid_layer_cost();
        let cur_lc = self.layer_cost_or_default(state.layer as usize) as i64;
        let single = if targets.len() == 1 { Some(targets[0]) } else { None };
        let empty_fv = FreeViaHint::empty();
        self.heuristic_to_targets_fast(
            state, targets, hint, single, min_layer_cost, cur_lc, self.via_cost.max(0) as i64, &empty_fv,
        )
    }

    /// Check if direction (dx, dy) is within ±45° of (base_dx, base_dy)
    /// For grid directions, this means the direction is either the same or one of the two adjacent directions
    #[inline]
    pub fn is_within_45_degrees(dx: i32, dy: i32, base_dx: i32, base_dy: i32) -> bool {
        // Same direction
        if dx == base_dx && dy == base_dy {
            return true;
        }
        // For each base direction, compute which directions are within 45°
        // The 8 directions in order: E(1,0), NE(1,-1), N(0,-1), NW(-1,-1), W(-1,0), SW(-1,1), S(0,1), SE(1,1)
        // Each direction is 45° apart, so "within 45°" means same or adjacent.
        // B5 (issue #386): a zero delta used to silently alias East, turning a
        // degenerate base direction into a real E/NE/SE constraint. A
        // degenerate BASE is no constraint at all (allow); a degenerate test
        // direction can never satisfy a real constraint (reject).
        let base_idx = match Self::direction_to_index(base_dx, base_dy) {
            Some(i) => i,
            None => return true,
        };
        let test_idx = match Self::direction_to_index(dx, dy) {
            Some(i) => i,
            None => return false,
        };

        // Check if indices are adjacent (with wraparound)
        let diff = (test_idx as i32 - base_idx as i32 + 8) % 8;
        diff == 0 || diff == 1 || diff == 7
    }

    /// Convert direction to index (0-7); None for a non-unit delta (B5).
    #[inline]
    fn direction_to_index(dx: i32, dy: i32) -> Option<usize> {
        match (dx, dy) {
            (1, 0) => Some(0),    // E
            (1, -1) => Some(1),   // NE
            (0, -1) => Some(2),   // N
            (-1, -1) => Some(3),  // NW
            (-1, 0) => Some(4),   // W
            (-1, 1) => Some(5),   // SW
            (0, 1) => Some(6),    // S
            (1, 1) => Some(7),    // SE
            _ => None,
        }
    }

    /// Get via direction constraints for the current position
    /// Returns (required_exact_direction, allowed_45deg_base_direction)
    fn get_via_direction_constraints(
        &self,
        store: &NodeStore,
        current_idx: u32,
        current: &GridState,
    ) -> (Option<(i32, i32)>, Option<(i32, i32)>) {
        // Get parent
        let parent_idx = match store.parent(current_idx) {
            Some(i) => i,
            None => return (None, None),
        };
        let (parent_x, parent_y, parent_layer) = store.coords(parent_idx);

        // Check if parent was a via (same position as current, different layer)
        let parent_is_via = parent_x == current.gx && parent_y == current.gy && parent_layer != current.layer;

        if parent_is_via {
            // We just came through a via - need exact same direction as before via
            if let Some(grandparent_idx) = store.parent(parent_idx) {
                let (gp_x, gp_y, _) = store.coords(grandparent_idx);
                let dx = parent_x - gp_x;
                let dy = parent_y - gp_y;
                if dx != 0 || dy != 0 {
                    let norm_dx = if dx != 0 { dx / dx.abs() } else { 0 };
                    let norm_dy = if dy != 0 { dy / dy.abs() } else { 0 };
                    return (Some((norm_dx, norm_dy)), None);
                }
            }
            return (None, None);
        }

        // Check if grandparent was a via (we're one step after via exit)
        // Still require exact same direction for symmetry when path is reversed
        let grandparent_idx = match store.parent(parent_idx) {
            Some(i) => i,
            None => return (None, None),
        };
        let (gp_x, gp_y, gp_layer) = store.coords(grandparent_idx);

        let grandparent_is_via = gp_x == parent_x && gp_y == parent_y && gp_layer != parent_layer;

        if grandparent_is_via {
            // We're one step after via exit - still require exact same direction
            // (This ensures 2 straight steps after via for symmetric geometry when reversed)
            if let Some(great_grandparent_idx) = store.parent(grandparent_idx) {
                let (ggp_x, ggp_y, _) = store.coords(great_grandparent_idx);
                let dx = gp_x - ggp_x;
                let dy = gp_y - ggp_y;
                if dx != 0 || dy != 0 {
                    let norm_dx = if dx != 0 { dx / dx.abs() } else { 0 };
                    let norm_dy = if dy != 0 { dy / dy.abs() } else { 0 };
                    return (Some((norm_dx, norm_dy)), None);
                }
            }
            return (None, None);
        }

        // Check if great-grandparent was a via (we're two steps after via exit)
        let great_grandparent_idx = match store.parent(grandparent_idx) {
            Some(i) => i,
            None => return (None, None),
        };
        let (ggp_x, ggp_y, ggp_layer) = store.coords(great_grandparent_idx);

        let great_grandparent_is_via = ggp_x == gp_x && ggp_y == gp_y && ggp_layer != gp_layer;

        if great_grandparent_is_via {
            // We're two steps after via exit - allow ±45° turn
            if let Some(gggp_idx) = store.parent(great_grandparent_idx) {
                let (gggp_x, gggp_y, _) = store.coords(gggp_idx);
                let dx = ggp_x - gggp_x;
                let dy = ggp_y - gggp_y;
                if dx != 0 || dy != 0 {
                    let norm_dx = if dx != 0 { dx / dx.abs() } else { 0 };
                    let norm_dy = if dy != 0 { dy / dy.abs() } else { 0 };
                    return (None, Some((norm_dx, norm_dy)));
                }
            }
        }

        (None, None)
    }

    /// Pack bucket coordinates into a key for spatial hash lookup
    /// (C2: the unused bucket_size parameter was dropped)
    #[inline]
    fn pack_bucket_key(bx: i32, by: i32, layer: u8) -> u64 {
        let layer_bits = layer as u64;
        let bx_bits = ((bx as u32) & 0xFFFFF) as u64;
        let by_bits = ((by as u32) & 0xFFFFF) as u64;
        layer_bits | (by_bits << 8) | (bx_bits << 28)
    }

    /// Calculate parallel-movement attraction bonus for bus routing.
    ///
    /// This rewards moving in the SAME DIRECTION as the neighbor path:
    /// 1. Find nearby path points on the same layer
    /// 2. Give bonus for moving in the same direction as the path at those points
    /// 3. No bonus for perpendicular or opposite movement
    ///
    /// This creates parallel tracks because:
    /// - Tracks are rewarded for moving the same direction as neighbor
    /// - Natural clearances keep them at appropriate spacing
    /// - No "pull toward" that would cause convergence
    ///
    /// Arguments:
    /// - x, y: Current position
    /// - layer: Current layer
    /// - move_dx, move_dy: Direction of the current move (normalized to -1, 0, 1)
    #[inline]
    /// #656: potential-based attraction. phi(x, y, layer) in cost units:
    /// peak `attraction_potential` on the lane on its layer, quadratic
    /// falloff to 0 at attraction_radius, cross-layer states hold
    /// attraction_cross_layer_pct percent. Directionless -- the shaping
    /// (phi(next) - phi(prev)) pulls TOWARD the lane and refunds on
    /// leaving; constant-potential travel earns nothing.
    fn path_attraction_potential(&self, x: i32, y: i32, layer: u8) -> i32 {
        if self.attraction_potential <= 0 || self.attraction_radius <= 0
            || self.attraction_path.is_empty() {
            return 0;
        }
        let bucket_size = (self.attraction_radius / 2).max(1);
        let r2 = self.attraction_radius * self.attraction_radius;
        let bx0 = (x - self.attraction_radius) / bucket_size - 1;
        let bx1 = (x + self.attraction_radius) / bucket_size + 1;
        let by0 = (y - self.attraction_radius) / bucket_size - 1;
        let by1 = (y + self.attraction_radius) / bucket_size + 1;
        let mut d2_same = i64::MAX;
        let mut d2_cross = i64::MAX;
        for bx in bx0..=bx1 {
            for by in by0..=by1 {
                let Some(idxs) = self.attraction_path_buckets
                    .get(&Self::pack_bucket_key(bx, by, 254)) else { continue };
                for &i in idxs {
                    let (px, py, pl, _dx, _dy) = self.attraction_path[i as usize];
                    let ddx = (x - px) as i64;
                    let ddy = (y - py) as i64;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 > r2 as i64 {
                        continue;
                    }
                    if pl == layer {
                        if d2 < d2_same { d2_same = d2; }
                    } else if d2 < d2_cross {
                        d2_cross = d2;
                    }
                }
            }
        }
        let phi_of = |d2: i64, layer_pct: i64| -> i64 {
            if d2 == i64::MAX { return 0; }
            let dist = (d2 as f32).sqrt() as i64;
            let ratio_num = (self.attraction_radius as i64 - dist).max(0);
            // quadratic falloff: peak * ((R - d) / R)^2, then layer percent
            self.attraction_potential as i64 * ratio_num * ratio_num
                / (self.attraction_radius as i64 * self.attraction_radius as i64)
                * layer_pct / 100
        };
        let same = phi_of(d2_same, 100);
        let cross = phi_of(d2_cross, self.attraction_cross_layer_pct.max(0) as i64);
        same.max(cross) as i32
    }

    fn get_path_attraction_bonus(&self, x: i32, y: i32, layer: u8, move_dx: i32, move_dy: i32) -> i32 {
        if self.attraction_bonus <= 0 || self.attraction_radius <= 0 || self.attraction_path.is_empty() {
            return 0;
        }

        // Scan only the point-index buckets within reach (soft-knobs P2: the
        // old membership hash still linear-scanned the WHOLE path per move).
        // Distance is EUCLIDEAN (soft-knobs N4: the old Manhattan test against
        // a Euclidean-derived radius halved the diagonal reach). Same-layer
        // points give the full bonus; when only OTHER-layer points are near,
        // grant attraction_cross_layer_pct of it (the corridor survives via
        // transitions instead of going silent, #296 R9 phase B).
        let bucket_size = (self.attraction_radius / 2).max(1);
        let r2 = self.attraction_radius * self.attraction_radius;
        let bx0 = (x - self.attraction_radius) / bucket_size - 1;
        let bx1 = (x + self.attraction_radius) / bucket_size + 1;
        let by0 = (y - self.attraction_radius) / bucket_size - 1;
        let by1 = (y + self.attraction_radius) / bucket_size + 1;

        let mut d2_same = i64::MAX;
        let mut dir_same: Option<(i8, i8)> = None;
        let mut d2_cross = i64::MAX;
        let mut dir_cross: Option<(i8, i8)> = None;

        for bx in bx0..=bx1 {
            for by in by0..=by1 {
                let Some(idxs) = self.attraction_path_buckets
                    .get(&Self::pack_bucket_key(bx, by, 254)) else { continue };
                for &i in idxs {
                    let (px, py, pl, path_dx, path_dy) = self.attraction_path[i as usize];
                    let ddx = (x - px) as i64;
                    let ddy = (y - py) as i64;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 > r2 as i64 {
                        continue;
                    }
                    if pl == layer {
                        if d2 < d2_same {
                            d2_same = d2;
                            dir_same = Some((path_dx, path_dy));
                        }
                    } else if self.attraction_cross_layer_pct > 0 && d2 < d2_cross {
                        d2_cross = d2;
                        dir_cross = Some((path_dx, path_dy));
                    }
                }
            }
        }

        let (nearest_d2, nearest_dir, layer_pct) = if dir_same.is_some() {
            (d2_same, dir_same, 100)
        } else {
            (d2_cross, dir_cross, self.attraction_cross_layer_pct)
        };
        let (path_dx, path_dy) = match nearest_dir {
            Some(d) => d,
            None => return 0,
        };
        let nearest_dist = (nearest_d2 as f32).sqrt() as i32;

        // Check direction alignment using dot product
        let dot = move_dx * (path_dx as i32) + move_dy * (path_dy as i32);

        // Only give bonus for moves in the same general direction
        // dot >= 2: same diagonal (perfect)
        // dot == 1: same orthogonal or 45° off (good)
        // dot <= 0: perpendicular or opposite (no bonus)
        if dot < 1 {
            return 0;
        }

        // Alignment factor: 100% for perfect match, 70% for 45° off
        let alignment = if dot >= 2 { 100 } else { 70 };

        // Proximity factor with quadratic falloff (stronger near path)
        let proximity_ratio = (self.attraction_radius - nearest_dist) as f32 / self.attraction_radius as f32;
        let proximity_pct = (proximity_ratio * proximity_ratio * 100.0) as i32;

        // Return a DISCOUNT PERCENT of the step cost (0-90), not cost units:
        // a subtractive bonus larger than the move cost saturates into a
        // negative/floored edge and every gradation (proximity, alignment,
        // layer) collapses -- the soft-knobs review's finding #2. Strength
        // mapping keeps legacy tuning meaningful: 50 bonus units = 1% max
        // discount, so the default 5000 = full strength, capped at 90%.
        let strength_pct = (self.attraction_bonus / 50).min(90);
        (strength_pct as i64 * proximity_pct as i64 * alignment as i64
            * layer_pct as i64 / 1_000_000) as i32
    }

    /// Convert RouteStats to a Python-friendly dictionary
    fn stats_to_dict(&self, stats: &RouteStats) -> std::collections::HashMap<String, f64> {
        let mut dict = std::collections::HashMap::new();
        dict.insert("cells_expanded".to_string(), stats.cells_expanded as f64);
        dict.insert("cells_pushed".to_string(), stats.cells_pushed as f64);
        dict.insert("cells_revisited".to_string(), stats.cells_revisited as f64);
        dict.insert("duplicate_skips".to_string(), stats.duplicate_skips as f64);
        dict.insert("path_length".to_string(), stats.path_length as f64);
        dict.insert("path_cost".to_string(), stats.path_cost as f64);
        dict.insert("initial_h".to_string(), stats.initial_h as f64);
        dict.insert("best_h".to_string(), stats.best_h as f64);
        dict.insert("iteration_tranches".to_string(), stats.iteration_tranches as f64);
        dict.insert("final_g".to_string(), stats.final_g as f64);
        dict.insert("open_set_size".to_string(), stats.open_set_size as f64);
        dict.insert("closed_set_size".to_string(), stats.closed_set_size as f64);
        dict.insert("via_count".to_string(), stats.via_count as f64);

        // Computed metrics
        if stats.initial_h > 0 && stats.final_g > 0 {
            // Heuristic efficiency: h/g ratio (1.0 = perfect, <1.0 = underestimate, >1.0 = inadmissible)
            dict.insert("heuristic_ratio".to_string(), stats.initial_h as f64 / stats.final_g as f64);
        }
        if stats.path_length > 0 {
            // Expansion ratio: cells expanded / path length (lower = more efficient)
            dict.insert("expansion_ratio".to_string(), stats.cells_expanded as f64 / stats.path_length as f64);
            // Revisit ratio: how often we improved paths
            dict.insert("revisit_ratio".to_string(), stats.cells_revisited as f64 / stats.cells_expanded as f64);
        }
        if stats.cells_expanded > 0 {
            // Skip ratio: duplicate pops from open set
            dict.insert("skip_ratio".to_string(), stats.duplicate_skips as f64 / (stats.cells_expanded + stats.duplicate_skips) as f64);
        }

        dict
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Capture the frontier even on success (route_with_frontier discards it).
    #[test]
    fn grid_search_bit_exact() {
        // Pre-optimization snapshots: iterations, goal g, pop sequence, path and frontier.
        let wall = vec![(16, 13, 0), (16, 14, 0), (16, 15, 0), (16, 16, 0)];
        let multi = vec![(14, 15, 1), (16, 13, 0), (16, 14, 0), (16, 15, 0), (16, 15, 2), (16, 16, 0)];
        let expected = [
            (26, 8654, 16283430648519994368u64,
                vec![(13, 15, 0), (14, 15, 0), (15, 16, 0), (16, 17, 0),
                     (17, 17, 0), (18, 16, 0), (19, 15, 0)],
                wall.clone()),
            (29, 9307, 1458529101015599739u64,
                vec![(13, 15, 0), (14, 14, 0), (15, 13, 0), (16, 12, 0),
                     (17, 13, 0), (18, 14, 0), (19, 15, 0)],
                wall.clone()),
            (7, 6100, 783584305933397899u64,
                vec![(13, 15, 0), (14, 15, 0), (15, 15, 0), (16, 15, 0),
                     (17, 15, 0), (18, 15, 0), (19, 15, 0)],
                vec![(16, 14, 0), (16, 16, 0)]),
            (11, 7060, 1497733590704821138u64,
                vec![(13, 15, 0), (14, 15, 0), (15, 14, 0), (15, 14, 2),
                     (16, 14, 2), (17, 14, 2), (18, 14, 2), (19, 15, 2)],
                multi.clone()),
            (14, 7960, 7613331319185710569u64,
                vec![(13, 15, 0), (14, 15, 0), (15, 14, 0), (15, 14, 2),
                     (16, 14, 2), (17, 14, 2), (18, 14, 2), (19, 14, 2),
                     (20, 15, 2)],
                multi.clone()),
            (90, 10419, 7226745190388411120u64,
                vec![(13, 15, 0), (13, 15, 2), (14, 15, 2), (15, 15, 2),
                     (16, 16, 2), (17, 17, 2), (18, 17, 2), (19, 17, 2),
                     (20, 17, 2)],
                multi.clone()),
        ];
        for (case, expected) in expected.into_iter().enumerate() {
            let layers = if case < 3 { 1 } else { 3 };
            let router = GridRouter::new(
                2801, 1.0, Some(501), Some(if case == 4 { 2 } else { 0 }),
                0, 0, Some(vec![1000, 1301, 900]), Some(11),
                Some(vec![0, 1, 0]), 37, 0, 0, 0, 0, 0, 0, None,
            );
            let mut obs = GridObstacleMap::new(layers);
            for y in 13..=16 {
                obs.add_blocked_cell(16, y, 0);
            }
            if case == 1 || case == 4 {
                obs.set_stub_proximity(15, 16, 1900);
                obs.set_layer_proximity(16, 17, 0, 2300);
            }
            if case == 2 {
                obs.add_source_target_cell(16, 15, 0);
            }
            if layers > 1 {
                obs.add_blocked_cell(14, 15, 1);
                obs.add_blocked_cell(16, 15, 2);
            }
            if case == 3 || case == 4 {
                obs.add_free_via(15, 14);
            }
            if case == 5 {
                for x in 0..=MAX_EXACT_FREE_VIAS {
                    obs.add_free_via(x as i32, 30);
                }
            }
            let targets = match case {
                0..=2 => vec![(19, 15, 0)],
                3 => vec![(19, 15, 2)],
                _ => vec![(20, 15, 2), (19, 16, 1), (20, 17, 2)],
            };
            let start = |sink: &mut FrontierSink| {
                let opts = SearchOptions::new(false, 0, None, None, 2, TrackMarginArg::Scalar(0.0));
                GridSearch::new(&router, &obs, vec![(13, 15, 0)], targets.clone(), 500, opts, None, sink)
            };
            let mut sink = FrontierSink::new();
            let mut reference_sink = FrontierSink::new();
            let mut search = start(&mut sink);
            let mut reference = start(&mut reference_sink);
            reference.planar_mode.fill(PlanarMode::General);
            assert!(search.planar_mode[0] != PlanarMode::General);
            assert!(obs.hoist_blocked_3x3(13, 15, 0).is_some());
            let mut trace = 0u64;
            loop {
                // Compare every pending (f, counter, g, node) before each pop,
                // including stale entries and nodes still open at the goal.
                let entries = |q: &QuaternaryHeap| q.keys[..q.live_end].iter()
                    .zip(&q.vals[..q.live_end])
                    .map(|(&k, &v)| (k, unpack_open_g(v), unpack_open_node_idx(v))).collect::<Vec<_>>();
                assert_eq!(entries(&search.open_set), entries(&reference.open_set), "case {case}");
                let reference_step = reference.step(&router, &obs, &mut reference_sink);
                let top = search.open_set.peek().unwrap();
                for word in [top.f_score as u32, top.g_score as u32, top.counter, top.node_idx] {
                    trace = trace.wrapping_mul(1_000_003).wrapping_add(word as u64);
                }
                match search.step(&router, &obs, &mut sink) {
                    SearchStep::Found(idx, g) => {
                        let path = search.store.reconstruct_path(idx);
                        let blocked = sink.tracker.get_blocked();
                        let SearchStep::Found(ref_idx, ref_g) = reference_step else {
                            panic!("case {case} reference did not finish on the same pop");
                        };
                        assert_eq!((search.iterations, g), (reference.iterations, ref_g));
                        assert_eq!(path, reference.store.reconstruct_path(ref_idx));
                        assert_eq!(blocked, reference_sink.tracker.get_blocked());
                        assert_eq!((search.iterations, g, trace, path, blocked), expected, "case {case}");
                        break;
                    }
                    SearchStep::Progress | SearchStep::Skipped => {}
                    _ => panic!("case {case} did not reach a target"),
                }
            }
        }
    }


    #[test]
    fn cached_heuristic_matches_uncached() {
        let mut obs = GridObstacleMap::new(4);
        for count in [0, 1, 3, 16, 17, 53] {
            let targets: Vec<_> = (0..count).map(|i|
                (i * 11 - 27, 44 - i * 7, ((i * 3 + 2) % 4) as u8)
            ).collect();
            let states: Vec<_> = targets.iter().map(|&(x, y, l)| GridState::new(x, y, l)).collect();
            let hint = TargetHint::from_states(&states);
            let single = if count == 1 { Some(states[0]) } else { None };
            for nf in [0, 1, 7, 33] {
                obs.clear_free_vias();
                for i in 0..nf {
                    obs.add_free_via(10 - i, i * 2);
                }
                for (weight, price) in [(1.0, 3210), (0.75, -100), (1.9, 500)] {
                    let router = GridRouter::new(
                        price, weight, None, None, 0, 0, Some(vec![1001, 731, 1220, -1]),
                        Some(123), None, 0, 0, 0, 0, 0, 0, 0, None,
                    );
                    let min = router.min_valid_layer_cost();
                    let free = if weight <= 1.0 {
                        FreeViaHint::build(&obs.free_via_positions, &states, &hint, min)
                    } else {
                        FreeViaHint::empty()
                    };
                    let opts = SearchOptions::new(false, 0, None, None, 2, TrackMarginArg::Scalar(0.0));
                    let search = GridSearch::new(
                        &router, &obs, vec![], targets.clone(), 1, opts, None, &mut FrontierSink::new(),
                    );
                    for layer in 0..4 {
                        for (x, y) in [(0, 0), (10, 0), (-27, 44), (64, -65), (i32::MAX, i32::MIN)] {
                            let state = GridState::new(x, y, layer);
                            let expected = router.heuristic_to_targets_fast(
                                &state, &states, &hint, single, min,
                                router.layer_cost_or_default(layer as usize) as i64,
                                price.max(0) as i64, &free,
                            );
                            assert_eq!(search.heuristic.estimate(&router, &state), expected,
                                       "targets={count} vias={nf} weight={weight} layer={layer} ({x},{y})");
                        }
                    }
                }
            }
        }
    }

    /// Build a router + a 2-layer obstacle map with a solid wall between
    /// source and target, so the search is genuinely blocked (fruitless).
    fn blocked_scenario() -> (GridRouter, GridObstacleMap) {
        let router = GridRouter::new(
            1000, 1.0, None, None, 0, 0, None, None, None, 0, 0, 0, 0, 0, 0, 0, None);
        let mut obs = GridObstacleMap::new(2);
        // Wall across the middle on layer 0.
        for gx in 0..40 {
            obs.add_blocked_cell(gx, 20, 0);
        }
        (router, obs)
    }

    /// Build a one-layer serpentine corridor (genuine long detour): the
    /// search must snake through every row to reach the target. best_h drops
    /// ~7%/tranche -- a rate rule must NOT cut it.
    fn serpentine_scenario(width: i32, walls: i32) -> (GridRouter, GridObstacleMap,
                                                       Vec<(i32, i32, u8)>, Vec<(i32, i32, u8)>) {
        let router = GridRouter::new(
            500, 1.9, None, None, 0, 0, None, None, None, 0, 0, 0, 0, 0, 0, 0, None);
        let mut obs = GridObstacleMap::new(1);
        let height = walls * 2 + 1;
        let mut blocked = Vec::new();
        for x in 0..width + 2 {
            blocked.push((x, 0, 0));
            blocked.push((x, height + 1, 0));
        }
        for y in 0..height + 2 {
            blocked.push((0, y, 0));
            blocked.push((width + 1, y, 0));
        }
        let mut wall_i = 0;
        let mut y = 2;
        while y < height + 1 {
            let gap_x = if wall_i % 2 == 0 { width } else { 1 };
            for x in 1..width + 1 {
                if x != gap_x {
                    blocked.push((x, y, 0));
                }
            }
            wall_i += 1;
            y += 2;
        }
        for (gx, gy, l) in blocked {
            obs.add_blocked_cell(gx, gy, l);
        }
        let source = (1, 1, 0);
        let target = if wall_i % 2 == 0 { (1, height, 0) } else { (width, height, 0) };
        (router, obs, vec![source], vec![target])
    }

    /// Build a double-wall scenario (fruitless creep): the flood creeps along
    /// the first wall to its far gap, then hits a solid second wall -- best_h
    /// decays slowly forever without completing. A rate rule should cut it.
    fn double_wall_scenario(size: i32) -> (GridRouter, GridObstacleMap,
                                           Vec<(i32, i32, u8)>, Vec<(i32, i32, u8)>) {
        let router = GridRouter::new(
            500, 1.9, None, None, 0, 0, None, None, None, 0, 0, 0, 0, 0, 0, 0, None);
        let mut obs = GridObstacleMap::new(1);
        for x in 0..size + 1 {
            obs.add_blocked_cell(x, 0, 0);
            obs.add_blocked_cell(x, size, 0);
        }
        for y in 0..size + 1 {
            obs.add_blocked_cell(0, y, 0);
            obs.add_blocked_cell(size, y, 0);
        }
        for x in 1..size {
            if x != size - 10 {
                obs.add_blocked_cell(x, size / 2, 0);
            }
        }
        for x in 1..size {
            obs.add_blocked_cell(x, size * 3 / 4, 0);
        }
        (router, obs, vec![(10, 10, 0)], vec![(size - 10, size - 10, 0)])
    }

    /// The rate rule must NOT cut a genuine long detour: the serpentine maze
    /// completes at the same iteration count with and without the rule.
    #[test]
    fn rate_rule_spares_genuine_detour() {
        let (router, obs, src, tgt) = serpentine_scenario(60, 100);
        let (_, iters_no_rate, _) = router.route_with_frontier(
            &obs, src.clone(), tgt.clone(), 300,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 10_000_000, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        let (_, iters_rate, _) = router.route_with_frontier(
            &obs, src.clone(), tgt.clone(), 300,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 10_000_000, 2.0, 2.0, 0,
            0.0, 3, 4.0, 10.0, 0,
            None, None, None, None, None, None);
        assert_eq!(iters_rate, iters_no_rate,
                   "rate rule cut a genuine detour: {} vs {}", iters_rate, iters_no_rate);
    }

    /// The rate rule MUST cut a fruitless creep: the double-wall search stops
    /// well short of the ungated iteration count.
    #[test]
    fn rate_rule_stops_fruitless_creep() {
        let (router, obs, src, tgt) = double_wall_scenario(800);
        let (_, iters_no_rate, _) = router.route_with_frontier(
            &obs, src.clone(), tgt.clone(), 3000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 10_000_000, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        let (_, iters_rate, _) = router.route_with_frontier(
            &obs, src.clone(), tgt.clone(), 3000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 10_000_000, 2.0, 2.0, 0,
            0.0, 3, 4.0, 10.0, 0,
            None, None, None, None, None, None);
        assert!(iters_rate < iters_no_rate,
                "rate rule did not cut fruitless creep: {} vs {}", iters_rate, iters_no_rate);
    }

    #[test]
    fn rate_rule_deterministic() {
        let (router, obs) = blocked_scenario();
        let sources = vec![(5, 5, 0)];
        let targets = vec![(35, 35, 0)];

        let run = |window: u32| -> u32 {
            router.route_with_frontier(
                &obs, sources.clone(), targets.clone(), 200000,
                false, 0, None, None, 2,
                TrackMarginArg::Scalar(0.0), 10_000_000, 2.0, 2.0, 0,
                0.0, window, 4.0, 10.0, 0,
                None, None, None, None, None, None).1
        };

        // Same params -> identical iteration counts (determinism).
        assert_eq!(run(3), run(3));
        assert_eq!(run(0), run(0));
    }

    /// Regression for Codex #4.1: in an open 5x5 interior, routing (-1,0) -> (0,0)
    /// with required westward arrival (-1.0, 0.0) previously failed after 27 pops
    /// because the cheap illegal eastward arrival wrote g=1000 into (0,0) and
    /// blocked legal longer approaches (e.g., around to (0,1) entering southward).
    #[test]
    fn directional_goal_rejection_does_not_poison_legal_approach() {
        let router = GridRouter::new(
            1000, 1.0, None, None, 0, 0, None, None, None, 0, 0, 0, 0, 0, 0, 0, None);
        let mut obs = GridObstacleMap::new(1);
        for c in -3..=3 {
            obs.add_blocked_cell(c, -3, 0);
            obs.add_blocked_cell(c, 3, 0);
            obs.add_blocked_cell(-3, c, 0);
            obs.add_blocked_cell(3, c, 0);
        }
        let (path, _iters, _) = router.route_with_frontier(
            &obs, vec![(-1, 0, 0)], vec![(0, 0, 0)], 1000,
            false, 0, None, Some((-1.0, 0.0)), 2,
            TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        let path = path.expect("legal approach to directional goal must succeed");
        assert_eq!(*path.first().unwrap(), (-1, 0, 0));
        assert_eq!(*path.last().unwrap(), (0, 0, 0));
        assert!(path.len() >= 3);
        let prev = path[path.len() - 2];
        let dx = (0 - prev.0) as f64;
        let dy = (0 - prev.1) as f64;
        let len = (dx * dx + dy * dy).sqrt();
        let dot = (dx / len) * (-1.0);
        assert!(dot >= -0.5, "arrival direction violated threshold: prev={:?} dot={}", prev, dot);
    }

    /// Verify MultiBoxTargetHint is 100% strictly admissible AND consistent
    /// across 50,000 random multi-layer states, matches Dijkstra optimality on
    /// Codex's (9,5) test, and does NOT collapse to h=0 for >16 targets!
    #[test]
    fn multi_box_heuristic_admissible_consistent_and_non_collapsing() {
        let router = GridRouter::new(
            7500, 1.0, None, None, 0, 0, Some(vec![1000, 1500, 1000, 2000]), Some(150),
            None, 0, 0, 0, 0, 0, 0, 0, None);
        // 1) Codex diagonal-target collapse reproducer: 17 targets along diagonal (0,0)..(160,160)
        let diag_targets: Vec<(i32, i32, u8)> = (0..17).map(|i| (i * 10, i * 10, 0)).collect();
        let obs = GridObstacleMap::new(1);
        let (path, iters, _) = router.route_with_frontier(
            &obs, vec![(0, 160, 0)], diag_targets.clone(), 50_000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        assert!(path.is_some());
        assert!(iters < 2500, "MultiBox heuristic expanded too many nodes ({} >= 2500)", iters);

        // 2) Codex consistency/optimality reproducer: (9,5) -> [(0,0)]*16 + [(15,15)]
        let r_dijk = GridRouter::new(1000, 0.0, Some(0), Some(0), 0, 0, None, None, None, 0, 0, 0, 0, 0, 0, 0, None);
        let r_astar = GridRouter::new(1000, 1.0, Some(0), Some(0), 0, 0, None, None, None, 0, 0, 0, 0, 0, 0, 0, None);
        let mut t17 = vec![(0, 0, 0); 16];
        t17.push((15, 15, 0));
        let (_, _, st_dijk) = r_dijk.route_multi(
            &obs, vec![(9, 5, 0)], t17.clone(), 10_000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0, None, None, None, None, None, None);
        let (_, _, st_astar) = r_astar.route_multi(
            &obs, vec![(9, 5, 0)], t17, 10_000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0, None, None, None, None, None, None);
        assert_eq!(st_dijk["path_cost"], st_astar["path_cost"],
                   "A* with MultiBox heuristic must match Dijkstra optimal cost");

        // 3) Admissibility + consistency fuzz across 50,000 random multi-layer queries
        let mut seed: u64 = 0xCAFE_BABE_1234_5678;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut targets = Vec::new();
        for _ in 0..80 {
            let gx = -200 + (next() % 401) as i32;
            let gy = -200 + (next() % 401) as i32;
            let layer = (next() % 4) as u8;
            targets.push(GridState::new(gx, gy, layer));
        }
        let hint = TargetHint::from_states(&targets);
        assert!(hint.multi_box.is_some());
        let min_layer_cost = router.min_valid_layer_cost();
        for _ in 0..50_000 {
            let gx = -300 + (next() % 601) as i32;
            let gy = -300 + (next() % 601) as i32;
            let layer = (next() % 4) as u8;
            let st = GridState::new(gx, gy, layer);
            let h_mb = router.heuristic_to_targets(&st, &targets, &hint);
            // Admissibility: h_mb <= exact min over all targets (including exact via layer delta)
            let cur_lc = router.layer_cost_or_default(st.layer as usize);
            let mut exact = i32::MAX;
            for t in &targets {
                let dx = (st.gx - t.gx).abs();
                let dy = (st.gy - t.gy).abs();
                let diag = dx.min(dy);
                let orth = (dx - dy).abs();
                let base = diag * DIAG_COST + orth * ORTHO_COST;
                let mut h = (base as i64 * min_layer_cost as i64 / 1000) as i32;
                if st.layer != t.layer {
                    let dest_lc = router.layer_cost_or_default(t.layer as usize);
                    h += (router.via_cost + dest_lc - cur_lc).max(0);
                }
                if router.proximity_heuristic_cost > 0 {
                    h += (diag + orth) * router.proximity_heuristic_cost;
                }
                exact = exact.min(h);
            }
            assert!(h_mb <= exact,
                "MultiBox overestimated! state=({},{},L{}) h_mb={} > exact={}", gx, gy, layer, h_mb, exact);

            // Consistency (planar): 1-step neighbor drop <= step_cost
            let (dx, dy) = DIRECTIONS[(next() % 8) as usize];
            let nb = GridState::new(gx + dx, gy + dy, layer);
            let h_nb = router.heuristic_to_targets(&nb, &targets, &hint);
            let step_c = (if dx != 0 && dy != 0 { DIAG_COST } else { ORTHO_COST })
                + router.proximity_heuristic_cost;
            assert!(h_mb - h_nb <= step_c,
                "MultiBox inconsistent (planar)! h({})={} -> h({})={} drop={} > {}",
                gx, h_mb, gx + dx, h_nb, h_mb - h_nb, step_c);

            // Consistency (via): layer-change drop <= (via_cost + dest_lc - cur_lc).max(0)
            let next_layer = ((layer as u64 + 1 + (next() % 3)) % 4) as u8;
            let via_nb = GridState::new(gx, gy, next_layer);
            let h_via = router.heuristic_to_targets(&via_nb, &targets, &hint);
            let via_c = (router.via_cost + router.layer_cost_or_default(next_layer as usize) - cur_lc).max(0);
            assert!(h_mb - h_via <= via_c,
                "MultiBox inconsistent (via L{}->L{})! drop={} > via_c={}",
                layer, next_layer, h_mb - h_via, via_c);
        }
    }

    /// Verify last_search_exhausted() distinguishes true open-set exhaustion from
    /// IterationCap and Found.
    #[test]
    fn exhaustion_reporting_accurate() {
        let router = GridRouter::new(
            1000, 1.0, None, None, 0, 0, None, None, None, 0, 0, 0, 0, 0, 0, 0, None);
        let mut obs = GridObstacleMap::new(1);
        for x in 3..=7 {
            obs.add_blocked_cell(x, 3, 0);
            obs.add_blocked_cell(x, 7, 0);
        }
        for y in 3..=7 {
            obs.add_blocked_cell(3, y, 0);
            obs.add_blocked_cell(7, y, 0);
        }
        let (path, _iters, _) = router.route_with_frontier(
            &obs, vec![(5, 5, 0)], vec![(20, 20, 0)], 1000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        assert!(path.is_none());
        assert!(router.last_search_exhausted(), "sealed pocket must report exhausted=true");

        let obs_open = GridObstacleMap::new(1);
        let (path2, _, _) = router.route_with_frontier(
            &obs_open, vec![(0, 0, 0)], vec![(100, 100, 0)], 5,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        assert!(path2.is_none());
        assert!(!router.last_search_exhausted(), "iteration cap must report exhausted=false");
    }

    /// Verify Pro-PCB primitives + Codex adversarial edge cases (NaN margin,
    /// i32::MAX tile wraparound, explicit Some(0) override, zero-length dir).
    #[test]
    fn pro_pcb_primitives_and_codex_edge_cases() {
        let router = GridRouter::new(
            1500, 1.0, Some(0), Some(0), 0, 0, None, None, None, 0, 0, 0, 0, 0, 0, 0, None);
        let mut obs = GridObstacleMap::new(2);
        for y in -3..=3 {
            obs.add_blocked_cell(5, y, 0);
        }
        let (p_no_pen, _, _) = router.route_with_frontier(
            &obs, vec![(0, 0, 0)], vec![(10, 0, 0)], 10_000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        let vias_no_pen = p_no_pen.unwrap().windows(2).filter(|w| w[0].2 != w[1].2).count();
        assert_eq!(vias_no_pen, 2, "baseline should dip via layer 1");

        let (p_pen, _, _) = router.route_with_frontier(
            &obs, vec![(0, 0, 0)], vec![(10, 0, 0)], 10_000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            Some(20), Some(20_000), None, None, None, None);
        let vias_pen = p_pen.unwrap().windows(2).filter(|w| w[0].2 != w[1].2).count();
        assert_eq!(vias_pen, 0, "short-dip penalty should keep route planar on layer 0");

        // 2) Two-zone endpoint necking
        let mut obs2 = GridObstacleMap::new(1);
        obs2.add_blocked_cell(30, 2, 0);
        obs2.add_blocked_cell(30, -2, 0);
        obs2.add_blocked_cell(15, 2, 0);
        let (p_wide_fail, _, _) = router.route_with_frontier(
            &obs2, vec![(0, 0, 0)], vec![(30, 0, 0)], 20_000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(3.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        assert!(p_wide_fail.is_none());

        let (p_neck, _, _) = router.route_with_frontier(
            &obs2, vec![(0, 0, 0)], vec![(30, 0, 0)], 20_000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(3.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, Some(0.0), Some(5), None, None);
        let p_neck = p_neck.expect("two-zone necking must enter pad gate");
        for &(x, y, _) in &p_neck {
            if x == 15 {
                assert!((y - 2) * (y - 2) > 9, "trunk interior violated full margin=3.0");
            }
        }

        // 3) Soft pad-exit direction + explicit Some(0) overriding router setter
        let mut r_soft = GridRouter::new(
            1000, 1.0, Some(0), Some(0), 0, 0, None, None, None, 0, 0, 0, 0, 0, 0, 0, None);
        r_soft.set_direction_soft_penalty(2000);
        let mut obs3 = GridObstacleMap::new(1);
        for y in -1..=1 {
            obs3.add_blocked_cell(1, y, 0);
        }
        let (p_soft, _, _) = r_soft.route_with_frontier(
            &obs3, vec![(0, 0, 0)], vec![(5, 0, 0)], 2000,
            false, 0, Some((1, 0)), None, 2,
            TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        assert!(p_soft.is_some(), "router-level soft start_direction must escape");

        let (p_hard_override, _, _) = r_soft.route_with_frontier(
            &obs3, vec![(0, 0, 0)], vec![(5, 0, 0)], 2000,
            false, 0, Some((1, 0)), None, 2,
            TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, Some(0), None);
        assert!(p_hard_override.is_none(), "explicit Some(0) must override soft setter back to hard mode");

        // 4) Codex edge cases: NaN margin, i32::MAX + distant i32::MIN BGA, zero end_direction, huge penalty
        let mut obs_edge = GridObstacleMap::new(1);
        obs_edge.set_bga_zone(i32::MIN, 0, i32::MIN, 0);
        let (p_edge, _, _) = router.route_with_frontier(
            &obs_edge, vec![(i32::MAX - 4, 0, 0)], vec![(i32::MAX - 2, 0, 0)], 50,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(2.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        assert!(p_edge.is_some(), "i32::MAX halo tile must not wrap into i32::MIN BGA");

        let (p_nan, _, _) = router.route_with_frontier(
            &GridObstacleMap::new(1), vec![(0, 0, 0)], vec![(2, 0, 0)], 50,
            false, 0, Some((-1, 0)), Some((0.0, 0.0)), 1,
            TrackMarginArg::Scalar(f64::NAN), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, Some(0.0), Some(1), Some(25_000_000), Some(vec![(i32::MIN, 0), (10, 0)]));
        assert!(p_nan.is_some(), "NaN margin + huge penalty + i32::MIN neck anchor must not panic");
    }

    /// Codex #35 §3.5 & §1.4 regression:
    /// 1) MultiBoxTargetHint MUST stay strictly admissible with free through-holes
    ///    and unequal layer costs (start (0,0,0) -> 16x(2,0,0) + (-1,0,1) with free
    ///    via at (-1,0), via_cost=10000, h_weight=1.0 must pick cost=1000 not 2000).
    /// 2) `GridRouter.has_attraction_path` reflects `set_attraction_path` accurately.
    #[test]
    fn multibox_free_via_admissibility_and_has_attraction_path() {
        let mut router = GridRouter::new(
            10_000, 1.0, Some(0), Some(0), 0, 0, None, None, None, 0, 5, 20, 0, 0, 0, 0, None);
        assert!(!router.has_attraction_path());
        router.set_attraction_path(vec![(0, 0, 0), (1, 0, 0)]);
        assert!(router.has_attraction_path());
        router.set_attraction_path(vec![]);
        assert!(!router.has_attraction_path());

        let mut obs = GridObstacleMap::new(2);
        obs.add_free_via(-1, 0);
        let mut targets = vec![(2, 0, 0); 16];
        targets.push((-1, 0, 1));
        let (path_opt, _iters, stats) = router.route_multi(
            &obs, vec![(0, 0, 0)], targets.clone(), 10_000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        let path = path_opt.expect("must find free-via route");
        assert_eq!(*path.last().unwrap(), (-1, 0, 1),
            "must choose cheaper free-via target (-1,0,1) at cost 1000, not (2,0,0) at cost 2000");
        assert_eq!(stats["path_cost"], 1000.0);

        // Unequal layer costs (F.Cu=1000, B.Cu=8000, via_cost=2600): returning
        // from B.Cu to F.Cu costs (2600 + 1000 - 8000).max(0) = 0, so A* with
        // h_weight=1.0 must match Dijkstra optimal cost across multi-layer targets.
        let r_unequal = GridRouter::new(
            2600, 1.0, Some(0), Some(0), 0, 0, Some(vec![1000, 8000]), None, None, 0, 0, 0, 0, 0, 0, 0, None);
        let r_dijk = GridRouter::new(
            2600, 0.0, Some(0), Some(0), 0, 0, Some(vec![1000, 8000]), None, None, 0, 0, 0, 0, 0, 0, 0, None);
        let obs_u = GridObstacleMap::new(2);
        let mut targets_u = vec![(10, 0, 1); 16];
        targets_u.push((2, 0, 0));
        let (pa, _, st_a) = r_unequal.route_multi(
            &obs_u, vec![(0, 0, 1)], targets_u.clone(), 50_000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        let (pd, _, st_d) = r_dijk.route_multi(
            &obs_u, vec![(0, 0, 1)], targets_u, 50_000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 0, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None);
        assert!(pa.is_some() && pd.is_some(), "unequal layer_costs test must find a route");
        assert_eq!(st_a["path_cost"], st_d["path_cost"],
            "unequal layer_costs MultiBox A* must match Dijkstra optimal cost");
    }

    #[test]
    fn wave43_hot_loop_inline_parity() {
        // Verify bit-exact parity of Wave 43 inline fast paths against independent slow/direct oracles:
        //   1. CellBlockProbe::is_blocked_at vs is_blocked_at_slow AND obs.is_blocked across
        //      static-present, static-absent, BGA zone, overflow cells, and source_target_cells
        //      exemptions sitting on genuinely blocked cells (x=-1).
        //   2. PlanarHeuristic & estimate vs estimate_slow across single + multi-target grouped,
        //      FreeViaMode::{Inactive, ActiveExact (1 free via), ActiveEmpty (33 free vias)},
        //      unit & non-unit h_weight, proximity_heuristic_cost, and negative coords.
        //   3. eval_prox_inline vs eval_prox_slow AND via cur_stub_tile reuse vs
        //      obs.get_stub_proximity_cost across tile borders (15/16, -1/0), negative coords,
        //      stub endpoint-exempt-to-zero, and BGA/exempt proximity.
        //   4. Full GridSearch::step parity across Plain, Proximity, ProxAttr vs forced General.
        use crate::types::StatsSink;

        let mut obs = GridObstacleMap::new(4);
        for x in -20..40 {
            if x % 5 != 0 {
                obs.add_blocked_cell(x, 4, 0);
            }
            if x % 7 != 0 {
                obs.add_static_blocked_cell(x, 12, 1);
            }
        }
        // Exemptions on genuinely blocked cells (x=-1: -1 % 5 != 0, -1 % 7 != 0).
        obs.add_source_target_cell(-1, 4, 0);
        obs.add_source_target_cell(-1, 12, 1);
        obs.bga_zones.push((20, 20, 24, 24));
        obs.add_allowed_cell(22, 22);

        // Stub proximity + endpoint exemption that zeroes stub_cost while stub_raw > 0.
        obs.add_stub_proximity_costs_batch(vec![(-2, 0), (15, 15), (16, 16), (25, 25)], 4, 1800);
        obs.set_endpoint_exempt(vec![(16, 16)], 2);

        // Layer proximity spanning tile borders (15/16, -1/0) and negative coords.
        for l in 0..4usize {
            for x in -18..36 {
                for y in -18..36 {
                    if (x + y + l as i32) % 3 == 0 {
                        obs.set_layer_proximity(x, y, l, 400 + ((x * 7 + y * 11).abs() % 900));
                    }
                }
            }
        }
        // Cross-layer attraction so PlanarMode::ProxAttr actually activates.
        for x in -18..36 {
            obs.add_cross_layer_track(x, 8, 0);
            obs.add_cross_layer_track(x, 16, 0);
        }
        obs.build_attraction_field(5, 600);

        // 1a. CellBlockProbe with static blocked + BGA + genuine source_target exemptions + out-of-window.
        assert!(obs.has_static_blocked());
        for x in [-20, -1, 0, 5, 15, 16, 21, 22, 39, 999] {
            for y in [-5, 4, 12, 16, 21, 22] {
                let probe = obs.cell_block_probe_fast(x, y, true, true);
                for l in 0..4usize {
                    let has_st = !obs.source_target_cells[l].is_empty();
                    let fast = probe.is_blocked_at(&obs, l, has_st);
                    let slow = probe.is_blocked_at_slow(&obs, l, has_st);
                    let direct = obs.is_blocked(x, y, l);
                    assert_eq!(fast, slow, "probe fast!=slow at ({x},{y},L{l})");
                    assert_eq!(fast, direct, "probe fast!=is_blocked at ({x},{y},L{l})");
                }
            }
        }
        // Verify the (-1, 4, L0) and (-1, 12, L1) exemptions actually unblocked cells.
        assert!(!obs.cell_block_probe_fast(-1, 4, true, true).is_blocked_at(&obs, 0, true));
        assert!(obs.cell_block_probe_fast(-2, 4, true, true).is_blocked_at(&obs, 0, true));
        assert!(!obs.cell_block_probe_fast(-1, 12, true, true).is_blocked_at(&obs, 1, true));
        assert!(obs.cell_block_probe_fast(-2, 12, true, true).is_blocked_at(&obs, 1, true));

        // 1b. CellBlockProbe with static-absent fixture.
        let mut obs_nostat = GridObstacleMap::new(4);
        obs_nostat.add_blocked_cell(-1, 4, 0);
        obs_nostat.add_blocked_cell(3, 4, 0);
        obs_nostat.add_source_target_cell(-1, 4, 0);
        assert!(!obs_nostat.has_static_blocked());
        for x in [-1, 0, 3, 500] {
            for y in [4, 5, 500] {
                let probe = obs_nostat.cell_block_probe_fast(x, y, false, false);
                for l in 0..4usize {
                    let has_st = !obs_nostat.source_target_cells[l].is_empty();
                    let fast = probe.is_blocked_at(&obs_nostat, l, has_st);
                    assert_eq!(fast, probe.is_blocked_at_slow(&obs_nostat, l, has_st));
                    assert_eq!(fast, obs_nostat.is_blocked(x, y, l));
                }
            }
        }

        // 2. Direct eval_prox_inline vs eval_prox_slow AND via cur_stub_tile reuse vs get_stub_proximity_cost.
        for &(cx, cy) in &[(-1, -1), (0, 0), (15, 15), (16, 16), (25, 25)] {
            let p_tx = cx >> 4;
            let p_ty = cy >> 4;
            let all_in = ((cx & 15) as u32).wrapping_sub(1) < 14
                && ((cy & 15) as u32).wrapping_sub(1) < 14;
            let stub_t = obs.stub_proximity.tile_slice(p_tx, p_ty);
            // Via stub_prox_here reuse check
            let reused_stub = stub_t.map_or(0, |t| {
                let raw = t[(((cy & 15) << 4) | (cx & 15)) as usize];
                if raw == 0 { 0 } else { obs.apply_stub_exempt(cx, cy, raw) }
            });
            assert_eq!(reused_stub, obs.get_stub_proximity_cost(cx, cy));
            for l in 0..4usize {
                let lprox_t = obs.layer_proximity_costs[l].tile_slice(p_tx, p_ty);
                let base_t = obs.base_layer_proximity_tile(l, p_tx, p_ty);
                let bga_t = obs.bga_ball_column_tile(p_tx, p_ty);
                let simple = bga_t.is_none();
                for &(dx, dy) in &DIRECTIONS {
                    let nx = cx + dx;
                    let ny = cy + dy;
                    let fast = eval_prox_inline(
                        &obs, stub_t, lprox_t, base_t, bga_t, None,
                        simple, all_in, p_tx, p_ty, l, true, obs.has_stub_exempt(), true, -1, nx, ny,
                    );
                    let slow = eval_prox_slow(
                        &obs, stub_t, lprox_t, base_t, bga_t, None,
                        nx, ny, p_tx, p_ty, l, all_in, true, true, -1,
                    );
                    assert_eq!(fast, slow, "eval_prox mismatch center=({cx},{cy}) nb=({nx},{ny}) L{l}");
                    assert_eq!(
                        fast.1,
                        (obs.get_stub_proximity_cost(nx, ny) as i64)
                            + (obs.get_layer_proximity_cost(nx, ny, l) as i64),
                        "eval_prox vs direct getters mismatch at ({nx},{ny},L{l})"
                    );
                }
            }
        }

        // 3. PlanarHeuristic & estimate vs estimate_slow across unit/non-unit h_weight,
        //    FreeViaMode::{Inactive, ActiveExact (1 free via), ActiveEmpty (33 free vias)},
        //    and multi-target grouped heuristics.
        obs.bga_zones.clear();
        let cases: &[(f32, i32, usize, bool, FreeViaMode)] = &[
            (1.0, 0, 0, false, FreeViaMode::Inactive),
            (1.25, 0, 0, false, FreeViaMode::Inactive),
            (1.1, 150, 0, false, FreeViaMode::Inactive),
            (1.0, 0, 1, false, FreeViaMode::ActiveExact),
            (1.0, 0, 33, false, FreeViaMode::ActiveEmpty),
            (1.0, 0, 1, true, FreeViaMode::ActiveExact),
            (1.15, 100, 0, true, FreeViaMode::Inactive),
        ];
        for &(hw, phc, n_fv, multi_tgt, expect_fv_mode) in cases {
            let mut r = GridRouter::new(
                4000, hw, None, None, 150, 0, Some(vec![1000, 1000, 1000, 1000]),
                None, None, 0, 0, 0, 0, 0, 0, 0, None,
            );
            r.proximity_heuristic_cost = phc;
            obs.clear_free_vias();
            if n_fv > 0 {
                obs.add_free_vias_batch((0..n_fv as i32).map(|k| (k, k)).collect());
            }
            let targets = if multi_tgt {
                vec![(30, 28, 2), (-10, 20, 0), (12, -8, 3)]
            } else {
                vec![(30, 28, 2)]
            };
            let search = GridSearch::new(
                &r, &obs,
                vec![(-16, -15, 0)],
                targets,
                100_000,
                SearchOptions::new(false, 0, None, None, 0, TrackMarginArg::Scalar(0.0)),
                None,
                &mut StatsSink::default(),
            );
            assert!(search.heuristic.free_vias.mode == expect_fv_mode);
            for l in 0..4u8 {
                let pf = search.heuristic.planar_fast(&r, l);
                if multi_tgt {
                    assert!(pf.is_none(), "grouped target must use slow path");
                } else if l != 2 && expect_fv_mode == FreeViaMode::ActiveExact {
                    assert!(pf.is_none(), "ActiveExact on diff layer must use slow path");
                } else {
                    assert!(pf.is_some(), "single-target non-ActiveExact must use PlanarHeuristic");
                }
                for gx in [-16, -1, 0, 8, 15, 16, 30] {
                    for gy in [-15, 0, 8, 15, 16, 28] {
                        let st = GridState::new(gx, gy, l);
                        let slow = search.heuristic.estimate_slow(&r, &st);
                        let fast = search.heuristic.estimate(&r, &st);
                        assert_eq!(fast, slow, "estimate mismatch hw={hw} phc={phc} n_fv={n_fv} multi={multi_tgt} ({gx},{gy},L{l})");
                        if let Some(ph) = pf {
                            assert_eq!(ph.eval(gx, gy), slow, "PlanarHeuristic mismatch");
                        }
                    }
                }
            }
        }
        obs.clear_free_vias();

        // 4. Full A* search parity across Plain, Proximity, ProxAttr vs forced PlanarMode::General.
        let run_pair = |router: &GridRouter, obs: &GridObstacleMap, src: GridState, dst: GridState, expect_mode: PlanarMode| {
            let opts = || SearchOptions::new(false, 0, None, None, 0, TrackMarginArg::Scalar(0.0));
            let mut s_fast = GridSearch::new(
                router, obs, vec![(src.gx, src.gy, src.layer)], vec![(dst.gx, dst.gy, dst.layer)],
                200_000, opts(), None, &mut StatsSink::default(),
            );
            assert_eq!(s_fast.planar_mode[src.layer as usize], expect_mode);
            let mut sink_f = StatsSink::default();
            let res_f = loop {
                match s_fast.step(router, obs, &mut sink_f) {
                    SearchStep::Progress | SearchStep::Skipped => {}
                    SearchStep::Found(idx, g) => break Some((s_fast.store.reconstruct_path(idx), g)),
                    SearchStep::Exhausted | SearchStep::IterationCap => break None,
                }
            };
            let mut s_gen = GridSearch::new(
                router, obs, vec![(src.gx, src.gy, src.layer)], vec![(dst.gx, dst.gy, dst.layer)],
                200_000, opts(), None, &mut StatsSink::default(),
            );
            for m in &mut s_gen.planar_mode {
                *m = PlanarMode::General;
            }
            let mut sink_g = StatsSink::default();
            let res_g = loop {
                match s_gen.step(router, obs, &mut sink_g) {
                    SearchStep::Progress | SearchStep::Skipped => {}
                    SearchStep::Found(idx, g) => break Some((s_gen.store.reconstruct_path(idx), g)),
                    SearchStep::Exhausted | SearchStep::IterationCap => break None,
                }
            };
            assert!(res_f.is_some(), "expected path");
            assert_eq!(res_f, res_g, "fast path diverged from PlanarMode::General");
            assert_eq!(s_fast.iterations, s_gen.iterations, "iteration count diverged");
        };

        let mut r_attr = GridRouter::new(
            4000, 1.1, None, None, 150, 0, Some(vec![1000, 1000, 1000, 1000]),
            None, None, 0, 0, 0, 0, 0, 0, 0, None,
        );
        r_attr.vertical_attraction_bonus = 500;
        r_attr.via_proximity_cost = 2;
        run_pair(&r_attr, &obs, GridState::new(-14, -12, 1), GridState::new(32, 30, 1), PlanarMode::ProxAttr);

        let r_prox = GridRouter::new(
            4000, 1.1, None, None, 150, 0, Some(vec![1000, 1000, 1000, 1000]),
            None, None, 0, 0, 0, 0, 0, 0, 0, None,
        );
        run_pair(&r_prox, &obs, GridState::new(-14, -12, 0), GridState::new(32, 30, 2), PlanarMode::Proximity);

        let mut obs_plain = GridObstacleMap::new(4);
        for x in 0..30 {
            if x != 15 {
                obs_plain.add_blocked_cell(x, 10, 0);
            }
        }
        run_pair(&r_prox, &obs_plain, GridState::new(2, 2, 0), GridState::new(26, 24, 0), PlanarMode::Plain);
    }

    #[test]
    fn route_bidirectional_parity_and_walled_in_speedup() {
        // 1. Walled-in target pocket: bidirectional exhausts the small target pocket
        //    in ~dozens of iterations while forward A* floods to max_iterations!
        let mut obs = GridObstacleMap::new(1);
        // Box around target (120, 0) with radius 3 -> ~25 reachable cells inside
        for x in 117..=123 {
            obs.add_blocked_cell(x, -3, 0);
            obs.add_blocked_cell(x, 3, 0);
        }
        for y in -3..=3 {
            obs.add_blocked_cell(117, y, 0);
            obs.add_blocked_cell(123, y, 0);
        }
        let router = GridRouter::new(5000, 1.0, Some(0), Some(0), 0, 0, None, Some(0), None, 0, 0, 0, 0, 0, 0, 0, None);
        let (pf, itf, _) = router.route_with_frontier(
            &obs, vec![(0, 0, 0)], vec![(120, 0, 0)], 5000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0),
            0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, 0, None, None, None, None, None, None,
        );
        assert!(pf.is_none());
        assert_eq!(itf, 5000);
        assert!(!router.last_search_exhausted());

        let (pb, itb, blk_b) = router.route_bidirectional(
            &obs, vec![(0, 0, 0)], vec![(120, 0, 0)], 5000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0),
            0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, 0, None, None, None, None, None, None,
        );
        assert!(pb.is_none());
        assert!(router.last_search_exhausted(), "walled-in target pocket must set last_search_exhausted");
        assert!(itb < 150, "expected massive speedup on walled-in pocket, got {} iters (vs 5000)", itb);
        assert!(!blk_b.is_empty(), "must report wall cells around exhausted pocket");

        // 2. Open detour with obstacle wall: exact optimal cost parity (h_weight = 1.0)
        let mut obs2 = GridObstacleMap::new(2);
        for y in -15..=15 {
            obs2.add_blocked_cell(25, y, 0);
        }
        let router2 = GridRouter::new(8000, 1.0, Some(1000), Some(1), 0, 0, Some(vec![1000, 2500]), Some(0), None, 0, 0, 0, 0, 0, 0, 0, None);
        let (p_uni, _, _) = router2.route_with_frontier(
            &obs2, vec![(0, 0, 0)], vec![(50, 0, 0)], 50_000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0),
            0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, 0, None, None, None, None, None, None,
        );
        let (p_bi, _, _) = router2.route_bidirectional(
            &obs2, vec![(0, 0, 0)], vec![(50, 0, 0)], 50_000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0),
            0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, 0, None, None, None, None, None, None,
        );
        let pu = p_uni.expect("unidirectional path");
        let pb = p_bi.expect("bidirectional path");
        assert_eq!(pu.first(), pb.first());
        assert_eq!(pu.last(), pb.last());
        // Verify every step in bidirectional path is contiguous & unblocked
        for w in pb.windows(2) {
            let dx = (w[1].0 - w[0].0).abs();
            let dy = (w[1].1 - w[0].1).abs();
            if w[0].2 == w[1].2 {
                assert!(dx <= 1 && dy <= 1 && (dx > 0 || dy > 0));
            } else {
                assert_eq!((dx, dy), (0, 0));
            }
            assert!(!obs2.is_blocked(w[1].0, w[1].1, w[1].2 as usize));
        }
    }

    #[test]
    fn set_lane_path_steers_detour_in_both_search_modes() {
        let obs = GridObstacleMap::new(2);
        let mut router = GridRouter::new(
            5000, 1.5, Some(500), Some(0), 0, 0,
            Some(vec![1000, 1000]), Some(0), None, 0,
            0, 0, 0, 0,
            1, 2, Some(vec![6000, 6000]),
        );
        // Build a bent lane from (0,0) up to (0,12) across to (20,12) down to (20,0)
        let mut lane = Vec::new();
        for y in 0..=12 { lane.push((0, y, 0u8)); }
        for x in 1..=20 { lane.push((x, 12, 0u8)); }
        for y in (0..12).rev() { lane.push((20, y, 0u8)); }
        router.set_lane_path(lane, None, None, None);
        assert!(router.has_lane_path());

        let (p_uni, _, _) = router.route_with_frontier(
            &obs, vec![(0, 0, 0)], vec![(20, 0, 0)], 50_000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0),
            0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, 0, None, None, None, None, None, None,
        );
        let (p_bi, _, _) = router.route_bidirectional(
            &obs, vec![(0, 0, 0)], vec![(20, 0, 0)], 50_000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0),
            0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, 0, None, None, None, None, None, None,
        );
        let max_y_uni = p_uni.expect("uni lane path").iter().map(|p| p.1).max().unwrap();
        let max_y_bi = p_bi.expect("bi lane path").iter().map(|p| p.1).max().unwrap();
        assert!(max_y_uni >= 9, "expected uni route to follow bent lane (y>=9), got max_y={}", max_y_uni);
        assert!(max_y_bi >= 9, "expected bi route to follow bent lane (y>=9), got max_y={}", max_y_bi);

        router.clear_lane_path();
        assert!(!router.has_lane_path());
    }

    #[test]
    fn bitset_reachability_sealed_and_multilayer_and_weighted_bidir() {
        // 1) Sealed rescue-window box split in half -> Unreachable with perimeter cells
        let mut obs = GridObstacleMap::new(2);
        for i in 0..=200 {
            for l in 0..2 {
                obs.add_blocked_cell(i, 0, l);
                obs.add_blocked_cell(i, 200, l);
                obs.add_blocked_cell(0, i, l);
                obs.add_blocked_cell(200, i, l);
                obs.add_blocked_cell(100, i, l); // wall dividing box in half
            }
        }
        match obs.check_bitset_reachability(&[(20, 100, 0)], &[(180, 100, 0)], 0, 0, &[0.0, 0.0]) {
            BitsetReachability::Unreachable(perim) => {
                assert!(!perim.is_empty(), "perimeter wall must be reported");
            }
            _ => panic!("sealed split box must be proven Unreachable"),
        }

        // Open a 1-cell gap on layer 1 via source_target override -> Reachable via via bridge!
        obs.add_source_target_cell(100, 100, 1);
        assert!(matches!(
            obs.check_bitset_reachability(&[(20, 100, 0)], &[(180, 100, 0)], 0, 0, &[0.0, 0.0]),
            BitsetReachability::Reachable
        ));
        // Dilated margin=2 closes the 1-cell gap -> provably Unreachable!
        assert!(matches!(
            obs.check_bitset_reachability(&[(20, 100, 0)], &[(180, 100, 0)], 0, 0, &[2.0, 2.0]),
            BitsetReachability::Unreachable(_)
        ));
        // Sub-2.0 f64 margin (1.99999999) keeps 2-cell clearance exact without f32 rounding.
        let mut obs_gap = GridObstacleMap::new(1);
        for i in -10i32..=10i32 {
            obs_gap.add_blocked_cell(i, -10, 0);
            obs_gap.add_blocked_cell(i, 10, 0);
            obs_gap.add_blocked_cell(-10, i, 0);
            obs_gap.add_blocked_cell(10, i, 0);
            if i.abs() >= 2 {
                obs_gap.add_blocked_cell(0, i, 0);
            }
        }
        assert!(matches!(
            obs_gap.check_bitset_reachability(&[(-5, 0, 0)], &[(5, 0, 0)], 0, 0, &[1.99999999]),
            BitsetReachability::Reachable
        ));
        assert!(matches!(
            obs_gap.check_bitset_reachability(&[(-5, 0, 0)], &[(5, 0, 0)], 0, 0, &[2.0]),
            BitsetReachability::Unreachable(_)
        ));
        // Window clone parity including negative coords and rung_has_outside preservation
        let mut obs_w = GridObstacleMap::new(2);
        obs_w.add_blocked_cell(-65, -17, 0);
        obs_w.add_blocked_cell(-16, -1, 0);
        obs_w.add_blocked_cell(500, 500, 0);
        obs_w.add_blocked_via(-10, -10);
        obs_w.add_blocked_via_rung(1, 500, 500);
        let win = obs_w.clone_window(-64, -16, 15, 15);
        assert!(!win.is_blocked(-65, -17, 0));
        assert!(win.is_blocked(-16, -1, 0));
        assert!(!win.is_blocked(500, 500, 0));
        assert!(win.is_via_blocked(-10, -10));
        // Rung 1 had occupancy at (500, 500) outside window -> must NOT fall back to rung 0 at (-10, -10)!
        assert!(!win.is_via_blocked_rung(-10, -10, 1));
        assert_eq!(win.rung_len(1), 0);
        assert!(win.rung_is_active(1));
        assert!(!win.rung_is_active(2));
        assert!(matches!(
            obs.check_bitset_reachability(&[(20, 100, 0)], &[(180, 100, 0)], 0, 0, &[0.0, 0.0]),
            BitsetReachability::Reachable
        ));

        // 2) Weighted bidirectional A* on non-uniform 4L costs stops well under 10k iters
        let mut obs4 = GridObstacleMap::new(4);
        for y in -50..=50 {
            obs4.add_blocked_cell(25, y, 0);
            obs4.add_blocked_cell(25, y, 3);
        }
        let r_w = GridRouter::new(
            1500, 1.9, Some(0), Some(0), 0, 0,
            Some(vec![1000, 3500, 3500, 1000]), None, None,
            0, 0, 0, 0, 0, 0, 0, None,
        );
        let (pw, itw, _) = r_w.route_bidirectional(
            &obs4, vec![(0, 0, 0)], vec![(50, 0, 0)], 100_000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 1_500_000, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None,
        );
        assert!(pw.is_some());
        assert!(itw < 10_000, "weighted non-uniform bidir took {} iters", itw);

        // 3) Disconnected split rescue window exhausts at 6,000 iters via bitset reachability!
        let mut obs_disc = GridObstacleMap::new(2);
        for i in 0..=200 {
            for l in 0..2 {
                obs_disc.add_blocked_cell(i, 0, l);
                obs_disc.add_blocked_cell(i, 200, l);
                obs_disc.add_blocked_cell(0, i, l);
                obs_disc.add_blocked_cell(200, i, l);
                obs_disc.add_blocked_cell(100, i, l);
            }
        }
        let r2 = GridRouter::new(
            1000, 1.9, Some(0), Some(0), 0, 0,
            Some(vec![1000, 1000]), None, None,
            0, 0, 0, 0, 0, 0, 0, None,
        );
        let (pd, itd, bd) = r2.route_bidirectional(
            &obs_disc, vec![(20, 100, 0)], vec![(180, 100, 0)], 200_000,
            false, 0, None, None, 2,
            TrackMarginArg::Scalar(0.0), 500_000, 2.0, 2.0, 0,
            0.0, 0, 0.0, 0.0, 0,
            None, None, None, None, None, None,
        );
        assert!(pd.is_none());
        assert!(r2.last_search_exhausted());
        assert!(itd <= 6_005, "bitset reachability should stop at 6k iters, got {}", itd);
        assert!(!bd.is_empty());
    }

    #[test]
    fn packed_quaternary_heap_matches_binary_heap_extremes_and_ties() {
        use std::collections::BinaryHeap;
        let mut qh = QuaternaryHeap::new();
        let mut bh = BinaryHeap::new();
        let mut s = 0x517C_C1B7_2722_0A95u64;
        let mut next_u64 = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let extremes = [i32::MIN, i32::MIN + 1, -100, -1, 0, 1, 100, i32::MAX - 1, i32::MAX];
        let mut ctr = 0u32;
        for &f in &extremes {
            for _ in 0..3 {
                let e = OpenEntry { f_score: f, g_score: f / 2, node_idx: ctr, counter: ctr };
                qh.push(e);
                bh.push(e);
                ctr = ctr.wrapping_add(1);
            }
        }
        for _ in 0..2_000 {
            if (next_u64() & 3) != 0 || qh.len() == 0 {
                let f = (next_u64() as i32) % 256;
                let e = OpenEntry { f_score: f, g_score: f.abs(), node_idx: ctr, counter: ctr };
                qh.push(e);
                bh.push(e);
                ctr = ctr.wrapping_add(1);
            } else {
                assert_eq!(qh.peek(), bh.peek().copied());
                assert_eq!(qh.pop(), bh.pop());
                assert_eq!(qh.len(), bh.len());
            }
        }
        while let Some(b) = bh.pop() {
            assert_eq!(qh.pop(), Some(b));
        }
        assert_eq!(qh.pop(), None);
    }

    #[test]
    fn wave39_quaternary_heap_duplicate_keys_and_boundaries() {
        // F1 regression: exact duplicate packed keys (identical f_score + counter, distinct payload)
        // must match the prior top-down 4-ary heap order: A, C, B.
        let mut h = QuaternaryHeap::new();
        let a = OpenEntry { f_score: 100, g_score: 10, node_idx: 0, counter: 7 };
        let b = OpenEntry { f_score: 100, g_score: 20, node_idx: 1, counter: 7 };
        let c = OpenEntry { f_score: 100, g_score: 30, node_idx: 2, counter: 7 };
        h.push(a);
        h.push(b);
        h.push(c);
        assert_eq!(h.pop().map(|e| e.node_idx), Some(0));
        assert_eq!(h.pop().map(|e| e.node_idx), Some(2));
        assert_eq!(h.pop().map(|e| e.node_idx), Some(1));
        assert_eq!(h.pop(), None);

        // Boundary sizes 0..=6, 16, 17, 21, 22 including u32::MAX counter
        for &sz in &[0usize, 1, 2, 3, 4, 5, 6, 16, 17, 21, 22] {
            let mut q = QuaternaryHeap::new();
            let mut expected = Vec::with_capacity(sz);
            for i in 0..sz {
                let ctr = if i == sz.saturating_sub(1) { u32::MAX } else { i as u32 };
                let f = ((sz - i) as i32) * 3 - 20;
                let e = OpenEntry { f_score: f, g_score: i as i32, node_idx: i as u32, counter: ctr };
                q.push(e);
                expected.push(e);
            }
            expected.sort_by_key(|e| pack_open_key(e.f_score, e.counter));
            let mut got = Vec::with_capacity(sz);
            while let Some(e) = q.pop() {
                got.push(e);
            }
            assert_eq!(got, expected, "mismatch at heap size {}", sz);
            assert_eq!(q.len(), 0);
            assert_eq!(q.live_end, HEAP_ROOT);
            assert_eq!(q.keys.len(), HEAP_ROOT + HEAP_SENTINEL_PAD);
            assert_eq!(q.vals.len(), HEAP_ROOT);
        }

        // Drop non-empty heap and verify recycled heap starts empty with dummy slots
        {
            let mut dirty = QuaternaryHeap::new();
            for i in 0..10u32 {
                dirty.push(OpenEntry { f_score: i as i32, g_score: 0, node_idx: i, counter: i });
            }
        }
        let fresh = QuaternaryHeap::new();
        assert_eq!(fresh.len(), 0);
        assert_eq!(fresh.live_end, HEAP_ROOT);
        assert_eq!(fresh.keys.len(), HEAP_ROOT + HEAP_SENTINEL_PAD);
        assert_eq!(fresh.vals.len(), HEAP_ROOT);
        assert_eq!(fresh.peek(), None);
        for (&k, &v) in fresh.keys[..HEAP_ROOT].iter().zip(&fresh.vals[..HEAP_ROOT]) {
            assert_eq!(k, DUMMY_KEY);
            assert_eq!(v, DUMMY_VAL);
        }
    }

    #[test]
    fn wave76_soa_octary_heap_exact() {
        use std::collections::BinaryHeap;
        let mut h = QuaternaryHeap::new();
        let mut ref_h = BinaryHeap::new();
        assert_eq!(h.len(), 0);
        assert!(h.peek().is_none());
        assert!(h.peek_raw().is_none());
        assert!(h.pop().is_none());

        // Extreme keys including i32::MIN, i32::MAX + u32::MAX (key == u64::MAX sentinel value!)
        let extremes = [
            OpenEntry { f_score: i32::MAX, g_score: 123, node_idx: 1, counter: u32::MAX },
            OpenEntry { f_score: i32::MIN, g_score: -5, node_idx: 2, counter: 0 },
            OpenEntry { f_score: 0, g_score: 0, node_idx: 3, counter: 1 },
            OpenEntry { f_score: i32::MAX, g_score: 99, node_idx: 4, counter: u32::MAX - 1 },
            OpenEntry { f_score: -1, g_score: 7, node_idx: 5, counter: 42 },
            OpenEntry { f_score: i32::MAX, g_score: 77, node_idx: 6, counter: u32::MAX },
        ];
        for e in extremes {
            h.push(e);
            ref_h.push(e);
        }
        assert_eq!(h.len(), extremes.len());
        while let Some(re) = ref_h.pop() {
            let pk = h.peek().unwrap();
            let (rk, rv) = h.peek_raw().unwrap();
            let pe = h.pop().unwrap();
            assert_eq!((pk.f_score, pk.counter), (re.f_score, re.counter));
            assert_eq!((pe.f_score, pe.counter), (re.f_score, re.counter));
            assert_eq!((unpack_open_f(rk), rk as u32), (pe.f_score, pe.counter));
            assert_eq!((unpack_open_node_idx(rv), unpack_open_g(rv)), (pe.node_idx, pe.g_score));
        }
        assert_eq!(h.len(), 0);
        assert!(h.pop().is_none());

        // Deterministic PRNG differential stress across 6,000 interleaved push/pop/pop_discard ops
        let mut seed: u64 = 0x5EED_76A0_1234_5678;
        let mut next_u32 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let mut counter: u32 = 0;
        for step in 0..6000u32 {
            let do_push = ref_h.is_empty() || (step < 4500 && (next_u32() % 3) != 0);
            if do_push {
                let f = (next_u32() % 500) as i32 - 100;
                let g = (next_u32() % 1000) as i32;
                let idx = next_u32();
                let e = OpenEntry { f_score: f, g_score: g, node_idx: idx, counter };
                counter += 1;
                if (step & 1) == 0 {
                    h.push(e);
                } else {
                    h.push_parts(f, g, idx, e.counter);
                }
                ref_h.push(e);
            } else {
                let re = ref_h.pop().unwrap();
                if (step & 1) == 0 {
                    let got = h.pop().unwrap();
                    assert_eq!((got.f_score, got.g_score, got.node_idx, got.counter),
                               (re.f_score, re.g_score, re.node_idx, re.counter));
                } else {
                    let got = h.peek().unwrap();
                    h.pop_discard();
                    assert_eq!((got.f_score, got.g_score, got.node_idx, got.counter),
                               (re.f_score, re.g_score, re.node_idx, re.counter));
                }
            }
            assert_eq!(h.len(), ref_h.len());
        }
        while let Some(re) = ref_h.pop() {
            let got = h.pop().unwrap();
            assert_eq!((got.f_score, got.g_score, got.node_idx, got.counter),
                       (re.f_score, re.g_score, re.node_idx, re.counter));
        }
        drop(h);
        let mut h2 = QuaternaryHeap::new();
        h2.push_parts(10, 5, 99, 0);
        let got = h2.pop().unwrap();
        assert_eq!((got.f_score, got.g_score, got.node_idx, got.counter), (10, 5, 99, 0));
    }

    #[test]
    fn wave76_multibox_gt32_via_col_and_blocked_tracker_exact() {
        let mut obs = GridObstacleMap::new(4);
        for y in 0..80 {
            if y != 70 {
                obs.add_blocked_cell(30, y, 0);
                obs.add_blocked_cell(30, y, 1);
            }
        }
        // Create 64 spread targets across 4 layers -> guaranteed >32 boxes in MultiBoxTargetHint
        let mut targets = Vec::new();
        for i in 0..64i32 {
            targets.push((50 + (i % 8) * 5, 5 + (i / 8) * 8, (i % 4) as u8));
        }
        let router = GridRouter::new(
            4500, 1.0, Some(350), Some(2), 2, 600,
            Some(vec![1000, 1050, 1100, 1000]), Some(0), None, 0,
            0, 0, 0, 0, 0, 0, None,
        );
        let sources = vec![(5, 10, 0u8)];
        let run = |force_general: bool| {
            let opts = SearchOptions::new(false, 0, None, None, 2, TrackMarginArg::Scalar(0.0));
            let mut sink = FrontierSink::new();
            let mut s = GridSearch::new(&router, &obs, sources.clone(), targets.clone(), 100_000, opts, None, &mut sink);
            // Verify ViaColHeuristic matches estimate_slow on all 4 layers at multiple points
            if !force_general {
                for &(gx, gy) in &[(5, 10), (25, 40), (65, 35)] {
                    let vch = ViaColHeuristic::build(&s.heuristic, &router, gx, gy).unwrap();
                    for l in 0..4u8 {
                        let got = vch.eval_layer(&s.heuristic, l).unwrap();
                        let exp = s.heuristic.estimate_slow(&router, &GridState::new(gx, gy, l));
                        assert_eq!(got, exp, "ViaColHeuristic mismatch at ({gx},{gy},{l})");
                    }
                }
            }
            if force_general {
                for m in &mut s.planar_mode {
                    *m = PlanarMode::General;
                }
            }
            let res = loop {
                match s.step(&router, &obs, &mut sink) {
                    SearchStep::Found(idx, g) => break Some((s.store.reconstruct_path(idx), g, s.iterations)),
                    SearchStep::Exhausted | SearchStep::IterationCap => break None,
                    SearchStep::Progress | SearchStep::Skipped => continue,
                }
            };
            let mut blk = sink.tracker.get_blocked();
            blk.sort_unstable();
            (res, blk)
        };
        let (fast, b_fast) = run(false);
        let (gen, b_gen) = run(true);
        assert!(fast.is_some());
        assert_eq!(fast, gen, "Wave 76 multi-box fast vs General mismatch");
        assert_eq!(b_fast, b_gen, "Wave 76 multi-box blocked cells mismatch");

        // Codex M2: Truly exercise the `total_boxes > 32` branch of `interior_for_pop`
        // (36 distinct target layers => 36 boxes > 32), assert `MultiBox` selection,
        // and verify all 8 planar neighbors match `estimate_slow` bit-for-bit.
        let obs36 = GridObstacleMap::new(36);
        let router36 = GridRouter::new(
            4500, 1.0, Some(350), Some(2), 0, 0,
            Some(vec![1000; 36]), Some(0), None, 0,
            0, 0, 0, 0, 0, 0, None,
        );
        let targets36: Vec<(i32, i32, u8)> = (0..36u8)
            .map(|l| (40 + (l as i32) * 3, 20 + ((l as i32) % 6) * 11, l))
            .collect();
        let mut sink36 = crate::types::NullSink;
        let opts36 = SearchOptions::new(false, 0, None, None, 2, TrackMarginArg::Scalar(0.0));
        let s36 = GridSearch::new(&router36, &obs36, vec![(10, 10, 0u8)], targets36, 10_000, opts36, None, &mut sink36);
        let groups36 = s36.heuristic.grouped.as_ref().expect("expected MultiBoxTargetHint");
        assert!(groups36.boxes.len() > 32, "expected >32 boxes, got {}", groups36.boxes.len());
        let mut saw_multibox = false;
        for &(cx, cy, cl) in &[(10, 10, 0u8), (45, 25, 3u8), (100, 50, 15u8), (140, 70, 35u8)] {
            let ih = s36.heuristic.interior_for_pop(&router36, cx, cy, cl);
            if let InteriorHeuristic::MultiBox(mb) = ih {
                saw_multibox = true;
                for &(dx, dy) in &DIRECTIONS {
                    let nx = cx + dx;
                    let ny = cy + dy;
                    let got = mb.eval(nx, ny);
                    let exp = s36.heuristic.estimate_slow(&router36, &GridState::new(nx, ny, cl));
                    assert_eq!(got, exp, "Wave 76F >32-box neighbor mismatch at ({nx},{ny},{cl})");
                }
            }
        }
        assert!(saw_multibox, "expected interior_for_pop to select MultiBox for >32 boxes");
    }

    #[test]
    fn wave76_exempt_mask_and_lazy_interior_exact() {
        use std::sync::Arc;
        use crate::obstacle_map::{ExemptProximityEntry, TiledI32Map};

        let mut obs = GridObstacleMap::new(4);
        for y in 0..40 {
            if y != 35 {
                obs.add_blocked_cell(20, y, 0);
                obs.add_blocked_cell(20, y, 1);
            }
        }
        for x in 10..30 {
            for y in 5..30 {
                obs.set_layer_proximity(x, y, 0, ((x + y) % 5) * 40);
                obs.set_layer_proximity(x, y, 1, ((x * 3 + y) % 7) * 30);
            }
        }
        // Add an exempt proximity entry touching layer 1 ONLY (so layers 0, 2, 3 have mask bit 0)
        let mut ex_layers = vec![TiledI32Map::new(); 4];
        for x in 15..25 {
            for y in 15..25 {
                ex_layers[1].set_max(x, y, 180);
            }
        }
        let mut ex_tiles: Vec<FxHashMap<u64, [u64; 4]>> = vec![FxHashMap::default(); 4];
        let tkey = pack_xy(18 >> 4, 18 >> 4);
        let slot = (((18 & 15) << 4) | (18 & 15)) as usize;
        ex_tiles[1].entry(tkey).or_insert([0u64; 4])[slot >> 6] |= 1u64 << (slot & 63);
        obs.exempt_proximity_entries.push(ExemptProximityEntry {
            layers: Arc::new(ex_layers),
            skip_mask: 0,
            skip_extra: Vec::new(),
            exempt_tiles: Arc::new(ex_tiles),
        });

        let router = GridRouter::new(
            4500, 1.0, Some(350), Some(2), 2, 600,
            Some(vec![1000, 1050, 1100, 1000]), Some(0), None, 0,
            0, 0, 0, 0, 0, 0, None,
        );
        let sources = vec![(5, 5, 0u8)];
        let targets = vec![(35, 20, 0u8), (35, 22, 1u8), (32, 30, 3u8)];

        let run = |force_general: bool| {
            let opts = SearchOptions::new(false, 0, None, None, 2, TrackMarginArg::Scalar(0.0));
            let mut sink = FrontierSink::new();
            let mut s = GridSearch::new(&router, &obs, sources.clone(), targets.clone(), 100_000, opts, None, &mut sink);
            assert_eq!(s.exempt_layer_mask, 1u64 << 1);
            if force_general {
                for m in &mut s.planar_mode {
                    *m = PlanarMode::General;
                }
            }
            let res = loop {
                match s.step(&router, &obs, &mut sink) {
                    SearchStep::Found(idx, g) => break Some((s.store.reconstruct_path(idx), g, s.iterations)),
                    SearchStep::Exhausted | SearchStep::IterationCap => break None,
                    SearchStep::Progress | SearchStep::Skipped => continue,
                }
            };
            let mut blk = sink.tracker.get_blocked();
            blk.sort_unstable();
            (res, blk)
        };

        let (fast, b_fast) = run(false);
        let (gen, b_gen) = run(true);
        assert!(fast.is_some());
        assert_eq!(fast, gen, "Wave 76 fast vs General mismatch");
        assert_eq!(b_fast, b_gen, "Wave 76 blocked cells mismatch");
    }

    #[test]
    fn wave71a_lower_bound_and_branchless_prox_parity() {
        // Independent parity check (Codex L2): compare Wave 71A fast interior paths
        // (Plain, Proximity, ProxAttr with empty-tile & branchless EMPTY_PROX_TILE
        // closures, plus endpoint_exempt fallback) against independent PlanarMode::General
        // (forced with `planar_mode = [General; 4]` directly on GridSearch) across BOTH
        // NullSink and FrontierSink (verifying exact path, g, iterations, and FULL
        // sorted blocked-cell set).
        let mut obs = GridObstacleMap::new(4);
        for y in 4..26 {
            if y != 15 {
                obs.add_blocked_cell(12, y, 0);
                obs.add_blocked_cell(18, y, 1);
            }
        }
        obs.add_blocked_via(10, 10);
        obs.add_blocked_via(14, 15);
        for x in 8..22 {
            obs.set_stub_proximity(x, 12, 1800);
            obs.set_layer_proximity(x, 14, 0, 900);
            obs.set_layer_proximity(x, 14, 1, 700);
            obs.add_cross_layer_track(x, 16, 2);
        }
        obs.build_attraction_field(2, 600);

        let run_case = |router: &GridRouter, obs: &GridObstacleMap, force_general: bool| {
            let mk_opts = || SearchOptions::new(false, 0, None, None, 0, TrackMarginArg::Scalar(0.0));
            let srcs = vec![(5, 5, 0u8)];
            let dsts = vec![(25, 25, 3u8)];

            let mut null_sink = crate::types::NullSink;
            let mut s_null = GridSearch::new(router, obs, srcs.clone(), dsts.clone(), 50_000, mk_opts(), None, &mut null_sink);
            if force_general {
                s_null.planar_mode.fill(PlanarMode::General);
            }
            let res_null = loop {
                match s_null.step(router, obs, &mut null_sink) {
                    SearchStep::Found(idx, g) => break Some((s_null.store.reconstruct_path(idx), g, s_null.iterations)),
                    SearchStep::Exhausted | SearchStep::IterationCap => break None,
                    SearchStep::Progress | SearchStep::Skipped => continue,
                }
            };

            let mut fr_sink = crate::types::FrontierSink::new();
            let mut s_fr = GridSearch::new(router, obs, srcs, dsts, 50_000, mk_opts(), None, &mut fr_sink);
            if force_general {
                s_fr.planar_mode.fill(PlanarMode::General);
            }
            let res_fr = loop {
                match s_fr.step(router, obs, &mut fr_sink) {
                    SearchStep::Found(idx, g) => break Some((s_fr.store.reconstruct_path(idx), g, s_fr.iterations)),
                    SearchStep::Exhausted | SearchStep::IterationCap => break None,
                    SearchStep::Progress | SearchStep::Skipped => continue,
                }
            };
            assert_eq!(res_null, res_fr, "NullSink vs FrontierSink mismatch (force_general={force_general})");
            let mut blk = fr_sink.tracker.get_blocked();
            blk.sort_unstable();
            (res_null, blk)
        };

        // 1. ProxAttr mode (exercises empty_prox_tile, branchless attr_t, branchless None attr_t)
        let router_attr = GridRouter::new(
            4500, 1.0, Some(350), Some(2), 2, 600,
            Some(vec![1000, 1050, 1100, 1000]), Some(0), None, 0,
            0, 0, 0, 0, 0, 0, None,
        );
        let (fast_a, blk_fast_a) = run_case(&router_attr, &obs, false);
        let (gen_a, blk_gen_a) = run_case(&router_attr, &obs, true);
        assert!(fast_a.is_some());
        assert_eq!(fast_a, gen_a, "ProxAttr fast vs General path/g/iters mismatch");
        assert_eq!(blk_fast_a, blk_gen_a, "ProxAttr fast vs General blocked-cell set mismatch");
        assert!(!blk_fast_a.is_empty());

        // 2. Proximity mode (no vertical attraction)
        let router_prox = GridRouter::new(
            4500, 1.0, Some(350), Some(2), 0, 0,
            Some(vec![1000, 1050, 1100, 1000]), Some(0), None, 0,
            0, 0, 0, 0, 0, 0, None,
        );
        let (fast_p, blk_fast_p) = run_case(&router_prox, &obs, false);
        let (gen_p, blk_gen_p) = run_case(&router_prox, &obs, true);
        assert_eq!(fast_p, gen_p, "Proximity fast vs General mismatch");
        assert_eq!(blk_fast_p, blk_gen_p, "Proximity blocked-cell set mismatch");

        // 3. endpoint_exempt enabled (exercises eval_prox_inline fallback + exemption parity)
        obs.set_endpoint_exempt(vec![(12, 12)], 3);
        let (fast_ex, blk_fast_ex) = run_case(&router_attr, &obs, false);
        let (gen_ex, blk_gen_ex) = run_case(&router_attr, &obs, true);
        assert_eq!(fast_ex, gen_ex, "endpoint_exempt fast vs General mismatch");
        assert_eq!(blk_fast_ex, blk_gen_ex, "endpoint_exempt blocked-cell set mismatch");
    }

    #[test]
    fn wave70_sentinel_octary_heap_and_luts_exact() {
        use std::collections::BinaryHeap;
        // 1. Verify u64::MAX live key (f_score == i32::MAX, counter == u32::MAX)
        //    never collides with MAX_SENTINEL_ENTRY across all boundary sizes 1..=65.
        for sz in 1usize..=65 {
            let mut h = QuaternaryHeap::new();
            let mut bh = BinaryHeap::new();
            for i in 0..sz {
                let e = if i == sz - 1 {
                    OpenEntry { f_score: i32::MAX, g_score: 999, node_idx: 777, counter: u32::MAX }
                } else {
                    OpenEntry { f_score: (i as i32) - 5, g_score: i as i32, node_idx: i as u32, counter: i as u32 }
                };
                h.push(e);
                bh.push(e);
            }
            while let Some(exp) = bh.pop() {
                assert_eq!(h.peek(), Some(exp));
                if exp.node_idx % 2 == 0 {
                    assert_eq!(h.pop(), Some(exp));
                } else {
                    h.pop_discard();
                }
            }
            assert_eq!(h.len(), 0);
            assert_eq!(h.peek(), None);
            assert_eq!(h.pop(), None);
        }

        // 2. All-u64::MAX live heap + growth past initial 2048 capacity
        {
            let mut h = QuaternaryHeap::new();
            for i in 0..25u32 {
                h.push(OpenEntry { f_score: i32::MAX, g_score: i as i32, node_idx: i, counter: u32::MAX });
            }
            for _ in 0..25 {
                let e = h.pop().expect("all-u64::MAX live entry must pop");
                assert_eq!(e.f_score, i32::MAX);
                assert_eq!(e.counter, u32::MAX);
            }
            assert_eq!(h.pop(), None);

            let mut bh = BinaryHeap::new();
            for i in 0..2_200u32 {
                let f = ((i.wrapping_mul(2654435761)) as i32) % 10_000;
                let e = OpenEntry { f_score: f, g_score: i as i32, node_idx: i, counter: i };
                h.push(e);
                bh.push(e);
            }
            while let Some(exp) = bh.pop() {
                assert_eq!(h.pop(), Some(exp));
            }
            assert_eq!(h.len(), 0);
        }

        // 3. Verify prev_oct_from_delta / DIR_TO_OCT across unit deltas + i32::MIN/MAX
        for &dx in &[i32::MIN, -2, -1, 0, 1, 2, i32::MAX] {
            for &dy in &[i32::MIN, -2, -1, 0, 1, 2, i32::MAX] {
                let exp = if dx == 0 && dy == 0 { 8 } else { octant_index(dx, dy) as usize };
                assert_eq!(prev_oct_from_delta(dx, dy), exp, "delta ({dx}, {dy})");
            }
        }
    }

    #[test]
    fn wave39_pool_cap_poison_unwind_and_reentrant_borrow() {
        // Run inside a dedicated worker thread to get an isolated TLS pool AND exercise thread teardown.
        let handle = std::thread::spawn(|| {
            // 1. Aggregate 16 MiB cap on HEAP_VEC_POOL across 4 simultaneously live heaps
            let mut heaps = Vec::new();
            for _ in 0..4 {
                let mut h = QuaternaryHeap::new();
                h.keys.reserve(600_000); // > 0.5 * HEAP_POOL_MAX_TOTAL_CAP each
                h.vals.reserve(600_000);
                heaps.push(h);
            }
            drop(heaps);
            HEAP_VEC_POOL.with(|pool| {
                let p = pool.borrow();
                let total_cap: usize = p.iter().map(|(k, v)| k.capacity().max(v.capacity())).sum();
                assert!(
                    total_cap <= HEAP_POOL_MAX_TOTAL_CAP,
                    "aggregate heap pool cap exceeded: {} > {}",
                    total_cap,
                    HEAP_POOL_MAX_TOTAL_CAP
                );
                assert!(p.len() <= 1, "at most 1 vec of >=600k cap fits in 1M aggregate cap");
            });

            // 2. Poison every NodeSlot + last_via field, drop, and verify recycled NodeStore is spotless
            {
                let mut ns = NodeStore::new(true);
                let idx = ns.relax(5, 7, 1, 123, NO_PARENT32, 9);
                ns.set_closed(idx);
                ns.set_last_via(idx, (42, -99));
                assert_eq!(ns.last_via_of(idx), (42, -99));
                assert!(ns.is_closed(idx));
            }
            {
                let mut ns2 = NodeStore::new(true);
                assert_eq!(ns2.closed_count, 0);
                assert_eq!(ns2.g_closed_at(5, 7, 1), (i32::MAX, false));
                let idx2 = ns2.relax(5, 7, 1, 50, NO_PARENT32, 1);
                assert!(!ns2.is_closed(idx2));
                assert_eq!(ns2.last_via_of(idx2), NO_LAST_VIA);
            }

            // 3. Re-entrant RefCell borrow during drop must never panic
            HEAP_VEC_POOL.with(|pool| {
                let _guard = pool.borrow_mut();
                let mut h = QuaternaryHeap::new();
                h.push(OpenEntry { f_score: 1, g_score: 1, node_idx: 1, counter: 1 });
                drop(h);
            });
            NODE_SCRATCH_POOL.with(|pool| {
                let _guard = pool.borrow_mut();
                let mut ns = NodeStore::new(true);
                ns.relax(1, 2, 0, 10, NO_PARENT32, 0);
                drop(ns);
            });

            // 4. Panic / unwind safety with populated heap and NodeStore
            let res = std::panic::catch_unwind(|| {
                let mut h = QuaternaryHeap::new();
                h.push(OpenEntry { f_score: 5, g_score: 2, node_idx: 3, counter: 1 });
                let mut ns = NodeStore::new(true);
                ns.relax(3, 4, 0, 20, NO_PARENT32, 1);
                panic!("simulated unwind");
            });
            assert!(res.is_err());
            let mut h_after = QuaternaryHeap::new();
            assert_eq!(h_after.len(), 0);
            h_after.push(OpenEntry { f_score: 9, g_score: 9, node_idx: 9, counter: 0 });
            assert_eq!(h_after.pop().map(|e| e.node_idx), Some(9));
        });
        handle.join().expect("worker thread panicked");
    }

    #[test]
    fn resumable_frontier_search_matches_uninterrupted_on_8l() {
        let mut obs = GridObstacleMap::new(8);
        // Wall blocking layers 0..=5 at x=25, leaving layer 6 & 7 open
        for y in -30..=30 {
            for l in 0..6 {
                obs.add_blocked_cell(25, y, l);
            }
        }
        let router = GridRouter::new(
            1200, 1.5, Some(500), Some(1), 0, 0,
            Some(vec![1000, 1200, 1500, 1200, 1500, 1200, 1100, 1000]),
            None, None, 0, 0, 0, 0, 0, 0, 0, None,
        );
        let (p_direct, it_direct, blk_direct) = router.route_with_frontier(
            &obs, vec![(0, 0, 0)], vec![(50, 0, 0)], 50_000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0),
            0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, 0, None, None, None, None, None, None,
        );
        assert!(p_direct.is_some());
        assert!(it_direct > 50, "expected nontrivial 8L detour, got {} iters", it_direct);

        // Pause at 40 iterations, then resume to 50_000: must match bit-for-bit!
        let mut handle = router.start_frontier_search(
            &obs, vec![(0, 0, 0)], vec![(50, 0, 0)], 50_000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0),
            0, None, None, None, None, None, None,
        );
        let (p1, d1, t1, _b1, ex1) = handle.run_inner(&router, &obs, 40, 0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, false).unwrap();
        assert!(p1.is_none());
        assert!(!ex1);
        assert_eq!(d1, 40);
        assert_eq!(t1, 40);

        let (p2, d2, t2, blk2, ex2) = handle.run_inner(&router, &obs, 50_000, 0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, true).unwrap();
        assert_eq!(p2, p_direct);
        assert_eq!(t2, it_direct);
        assert_eq!(d1 + d2, it_direct);
        assert_eq!(blk2, blk_direct);
        assert!(!ex2);

        // Mutating obs between pause and resume must fail loudly!
        let mut obs_mut = obs.py_clone();
        let mut h_mut = router.start_frontier_search(
            &obs_mut, vec![(0, 0, 0)], vec![(50, 0, 0)], 50_000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0),
            0, None, None, None, None, None, None,
        );
        let _ = h_mut.run_inner(&router, &obs_mut, 10, 0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, false).unwrap();
        obs_mut.add_blocked_cell(5, 5, 0);
        assert!(h_mut.run_inner(&router, &obs_mut, 50_000, 0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, true).is_err());
    }

    #[test]
    fn frontier_search_cancel_flag_stops_immediately() {
        let obs = GridObstacleMap::new(1);
        let router = GridRouter::new(2000, 1.0, None, None, 0, 0, Some(vec![1000]), None, None, 0, 0, 0, 0, 0, 0, 0, None);
        let mut h = router.start_frontier_search(
            &obs, vec![(0, 0, 0)], vec![(500, 500, 0)], 50_000,
            false, 0, None, None, 2, TrackMarginArg::Scalar(0.0),
            0, None, None, None, None, None, None,
        );
        let cancel = AtomicBool::new(true);
        let ((path, delta, tot, blk, exh), cancelled) = h
            .run_inner_with_cancel(
                &router, &obs, 50_000, 0, 2.0, 2.0, 0, 0.0, 0, 0.0, 0.0, true, Some(&cancel), false,
            )
            .unwrap();
        assert!(cancelled);
        assert!(path.is_none());
        assert_eq!(delta, 0);
        assert_eq!(tot, 0);
        assert!(blk.is_empty());
        assert!(!exh);
    }

    #[test]
    fn wave61_multibox_saturated_i64_max_returns_zero_codex_m1() {
        let router = GridRouter::new(
            10000, 1.0, Some(600), Some(0),
            0, 0, None, Some(i32::MAX),
            None, 0, 0, 0, 0, 0, 0, 0, None,
        );
        let obs = GridObstacleMap::new(1);
        let sources = vec![(-2_147_483_600, 12, 0u8), (2_147_483_499, 12, 0u8)];
        let targets = vec![(2_147_483_500, 12, 0u8), (2_147_483_501, 12, 0u8)];
        let target_states: Vec<GridState> = targets.iter().map(|&(x, y, l)| GridState::new(x, y, l)).collect();
        let hint = TargetHint::from_states(&target_states);
        let sh = SearchHeuristic::new(
            &router, 1, 1000, None, hint.multi_box,
            FreeViaHint { mode: FreeViaMode::Inactive, points: Vec::new(), fv_to_target: Vec::new() },
        );
        let ih = sh.interior_for_pop(&router, -2_147_483_600, 12, 0);
        for &(dx, dy) in &DIRECTIONS {
            let nx = -2_147_483_600 + dx;
            let ny = 12 + dy;
            let ref_h = sh.estimate_slow(&router, &GridState::new(nx, ny, 0));
            let fast_h = match ih {
                InteriorHeuristic::Single(ph) => ph.eval(nx, ny),
                InteriorHeuristic::MultiBox(ref mb) => mb.eval(nx, ny),
                InteriorHeuristic::Slow => sh.estimate_slow(&router, &GridState::new(nx, ny, 0)),
            };
            assert_eq!(fast_h, ref_h);
            assert_eq!(fast_h, 0);
        }
        let _ = (&obs, &sources);
    }

    #[test]
    fn wave61_interior_multibox_heuristic_10k_fuzz_parity() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut next_i = |lo: i32, hi: i32| -> i32 {
            let span = (hi - lo + 1) as u64;
            lo + (next_u() % span) as i32
        };

        for trial in 0..400 {
            let n_layers = next_i(1, 4) as usize;
            let n_targets = next_i(2, 48) as usize;
            let mut targets = Vec::with_capacity(n_targets);
            for _ in 0..n_targets {
                targets.push(GridState::new(
                    next_i(-200, 200),
                    next_i(-200, 200),
                    next_i(0, (n_layers - 1) as i32) as u8,
                ));
            }
            let h_weight = match trial % 3 {
                0 => 1.0f32,
                1 => 1.6f32,
                _ => 1.25f32,
            };
            let prox_h = if trial % 4 == 0 { 120 } else { 0 };
            let layer_costs: Vec<i32> = (0..n_layers).map(|l| 1000 + (l as i32) * 200).collect();
            let router = GridRouter::new(
                10000, h_weight, Some(600), Some(0),
                0, 0,
                Some(layer_costs), Some(prox_h),
                None, 0,
                0, 0,
                0, 0,
                0, 0, None,
            );
            let mut hint = TargetHint::from_states(&targets);
            if hint.multi_box.is_none() {
                hint.multi_box = Some(MultiBoxTargetHint::from_boxes(
                    targets.iter().map(|t| TargetBox {
                        min_x: t.gx, max_x: t.gx, min_y: t.gy, max_y: t.gy, layer: t.layer,
                    }).collect(),
                ));
            }
            let free_vias = FreeViaHint {
                mode: if trial % 2 == 0 { FreeViaMode::Inactive } else { FreeViaMode::ActiveEmpty },
                points: Vec::new(),
                fv_to_target: Vec::new(),
            };
            let sh = SearchHeuristic::new(&router, n_layers, 1000, None, hint.multi_box, free_vias);

            for _ in 0..25 {
                let cx = next_i(-220, 220);
                let cy = next_i(-220, 220);
                let lyr = next_i(0, (n_layers - 1) as i32) as u8;
                let ih = sh.interior_for_pop(&router, cx, cy, lyr);
                for &(dx, dy) in &DIRECTIONS {
                    let nx = cx + dx;
                    let ny = cy + dy;
                    let ref_h = sh.estimate_slow(&router, &GridState::new(nx, ny, lyr));
                    let fast_h = match ih {
                        InteriorHeuristic::Single(ph) => ph.eval(nx, ny),
                        InteriorHeuristic::MultiBox(ref mb) => mb.eval(nx, ny),
                        InteriorHeuristic::Slow => sh.estimate_slow(&router, &GridState::new(nx, ny, lyr)),
                    };
                    assert_eq!(fast_h, ref_h, "mismatch trial={} center=({},{},{}) nb=({},{})", trial, cx, cy, lyr, nx, ny);
                }
            }
        }
    }
}

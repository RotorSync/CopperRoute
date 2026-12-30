//! Pure-geometry kernels behind the Python hot loops.
//!
//! Each entry point replaces an inner Python / NumPy loop with bit-for-bit
//! identical math (or equivalent component labels):
//!
//! - `capsule_spans` / `capsule_cells`: routing_utils._capsule_mask rasterizer
//! - `point_segment_distances`: geometry_utils.point_to_segment_distance batch
//! - `poly_keepout_cells`: bga_fanout.underpad._Occ.block_poly cell loop
//! - `component_labels`: check_connected.analyze_conn_excluding union-find
//!
//! Every NumPy input checks empty-array status, rank/shape, alignment, and
//! C-contiguity before constructing a typed Rust view or slice, avoiding
//! unaligned-pointer UB even for zero-length NumPy views while keeping
//! ordinary aligned C-contiguous arrays zero-copy.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::mem::align_of;

use rustc_hash::{FxHashMap, FxHashSet};

use numpy::ndarray::Array2;
use numpy::npyffi::{NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS, NPY_ARRAY_WRITEABLE};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyAny;

/// Maximum candidate box area (`nx * ny`) scanned by `capsule_spans` /
/// `capsule_cells` before rejecting a pathological request so the GIL cannot
/// be held for billions of iterations.
const MAX_CAPSULE_BOX_CELLS: i64 = 100_000_000;

/// Check whether `untyped` has a pointer aligned to `align_of::<T>()`,
/// `NPY_ARRAY_ALIGNED`, and `NPY_ARRAY_C_CONTIGUOUS`.
#[inline(always)]
fn is_strictly_aligned_c<T>(untyped: &Bound<'_, PyUntypedArray>) -> bool {
    let ptr = untyped.as_array_ptr();
    let (flags, data) = unsafe { ((*ptr).flags, (*ptr).data as usize) };
    (flags & NPY_ARRAY_ALIGNED) != 0
        && (flags & NPY_ARRAY_C_CONTIGUOUS) != 0
        && (data % align_of::<T>()) == 0
}

/// Normalize `obj` into a strictly pointer-aligned C-contiguous 2D float64
/// NumPy array. Returns `Ok(None)` for empty `(0, expected_cols)` arrays
/// without constructing a typed Rust slice over a potentially unaligned
/// zero-length NumPy data pointer.
fn as_aligned_c_f64_2d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_cols: usize,
) -> PyResult<Option<PyReadonlyArray2<'py, f64>>> {
    if let Ok(untyped) = obj.downcast::<PyUntypedArray>() {
        if untyped.ndim() == 2 && untyped.shape()[0] == 0 {
            if untyped.shape()[1] != expected_cols {
                return Err(PyValueError::new_err(format!(
                    "{name}: expected shape (N, {expected_cols})"
                )));
            }
            return Ok(None);
        }
        if is_strictly_aligned_c::<f64>(untyped) {
            if let Ok(typed) = obj.downcast::<PyArray2<f64>>() {
                if typed.shape()[1] != expected_cols {
                    return Err(PyValueError::new_err(format!(
                        "{name}: expected shape (N, {expected_cols})"
                    )));
                }
                return Ok(Some(typed.readonly()));
            }
        }
    }
    let np = py.import("numpy")?;
    let arr = np.call_method1("require", (obj, np.getattr("float64")?, ("C", "A")))?;
    let untyped = arr
        .downcast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected a 2D float64 array")))?;
    if untyped.ndim() != 2 || untyped.shape()[1] != expected_cols {
        return Err(PyValueError::new_err(format!(
            "{name}: expected shape (N, {expected_cols})"
        )));
    }
    if untyped.shape()[0] == 0 {
        return Ok(None);
    }
    let arr_owned = if is_strictly_aligned_c::<f64>(untyped) {
        arr
    } else {
        arr.call_method0("copy")?
    };
    let typed = arr_owned
        .downcast::<PyArray2<f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected a 2D float64 array")))?;
    if !is_strictly_aligned_c::<f64>(typed.as_untyped()) {
        return Err(PyValueError::new_err(format!(
            "{name}: unable to materialize aligned float64 array"
        )));
    }
    Ok(Some(typed.readonly()))
}

/// Normalize `obj` into a strictly pointer-aligned C-contiguous 1D float64
/// NumPy array. Returns `Ok(None)` for empty `(0,)` arrays.
fn as_aligned_c_f64_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Option<PyReadonlyArray1<'py, f64>>> {
    if let Ok(untyped) = obj.downcast::<PyUntypedArray>() {
        if untyped.ndim() == 1 && untyped.shape()[0] == 0 {
            return Ok(None);
        }
        if is_strictly_aligned_c::<f64>(untyped) {
            if let Ok(typed) = obj.downcast::<PyArray1<f64>>() {
                return Ok(Some(typed.readonly()));
            }
        }
    }
    let np = py.import("numpy")?;
    let arr = np.call_method1("require", (obj, np.getattr("float64")?, ("C", "A")))?;
    let untyped = arr
        .downcast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected a 1D float64 array")))?;
    if untyped.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name}: expected a 1D float64 array"
        )));
    }
    if untyped.shape()[0] == 0 {
        return Ok(None);
    }
    let arr_owned = if is_strictly_aligned_c::<f64>(untyped) {
        arr
    } else {
        arr.call_method0("copy")?
    };
    let typed = arr_owned
        .downcast::<PyArray1<f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected a 1D float64 array")))?;
    if !is_strictly_aligned_c::<f64>(typed.as_untyped()) {
        return Err(PyValueError::new_err(format!(
            "{name}: unable to materialize aligned float64 array"
        )));
    }
    Ok(Some(typed.readonly()))
}

/// Normalize `obj` into a strictly pointer-aligned C-contiguous 1D int64
/// NumPy array. Returns `Ok(None)` for empty `(0,)` arrays without
/// constructing a Rust slice over a potentially unaligned zero-length pointer.
fn as_aligned_c_i64_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Option<PyReadonlyArray1<'py, i64>>> {
    if let Ok(untyped) = obj.downcast::<PyUntypedArray>() {
        if untyped.ndim() == 1 && untyped.shape()[0] == 0 {
            return Ok(None);
        }
        if is_strictly_aligned_c::<i64>(untyped) {
            if let Ok(typed) = obj.downcast::<PyArray1<i64>>() {
                return Ok(Some(typed.readonly()));
            }
        }
    }
    let np = py.import("numpy")?;
    let arr = np.call_method1("require", (obj, np.getattr("int64")?, ("C", "A")))?;
    let untyped = arr
        .downcast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected a 1D int64 array")))?;
    if untyped.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name}: expected a 1D int64 array"
        )));
    }
    if untyped.shape()[0] == 0 {
        return Ok(None);
    }
    let arr_owned = if is_strictly_aligned_c::<i64>(untyped) {
        arr
    } else {
        arr.call_method0("copy")?
    };
    let typed = arr_owned
        .downcast::<PyArray1<i64>>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected a 1D int64 array")))?;
    if !is_strictly_aligned_c::<i64>(typed.as_untyped()) {
        return Err(PyValueError::new_err(format!(
            "{name}: unable to materialize aligned int64 array"
        )));
    }
    Ok(Some(typed.readonly()))
}

/// Normalize `obj` into a strictly pointer-aligned C-contiguous 2D int64
/// NumPy array. Returns `Ok(None)` for empty `(0, expected_cols)` arrays.
fn as_aligned_c_i64_2d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_cols: usize,
) -> PyResult<Option<PyReadonlyArray2<'py, i64>>> {
    if let Ok(untyped) = obj.downcast::<PyUntypedArray>() {
        if untyped.ndim() == 2 && untyped.shape()[0] == 0 {
            if untyped.shape()[1] != expected_cols {
                return Err(PyValueError::new_err(format!(
                    "{name}: expected shape (E, {expected_cols})"
                )));
            }
            return Ok(None);
        }
        if is_strictly_aligned_c::<i64>(untyped) {
            if let Ok(typed) = obj.downcast::<PyArray2<i64>>() {
                if typed.shape()[1] != expected_cols {
                    return Err(PyValueError::new_err(format!(
                        "{name}: expected shape (E, {expected_cols})"
                    )));
                }
                return Ok(Some(typed.readonly()));
            }
        }
    }
    let np = py.import("numpy")?;
    let arr = np.call_method1("require", (obj, np.getattr("int64")?, ("C", "A")))?;
    let untyped = arr
        .downcast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected a 2D int64 array")))?;
    if untyped.ndim() != 2 || untyped.shape()[1] != expected_cols {
        return Err(PyValueError::new_err(format!(
            "{name}: expected shape (E, {expected_cols})"
        )));
    }
    if untyped.shape()[0] == 0 {
        return Ok(None);
    }
    let arr_owned = if is_strictly_aligned_c::<i64>(untyped) {
        arr
    } else {
        arr.call_method0("copy")?
    };
    let typed = arr_owned
        .downcast::<PyArray2<i64>>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected a 2D int64 array")))?;
    if !is_strictly_aligned_c::<i64>(typed.as_untyped()) {
        return Err(PyValueError::new_err(format!(
            "{name}: unable to materialize aligned int64 array"
        )));
    }
    Ok(Some(typed.readonly()))
}

// ---------------------------------------------------------------------------
// 1. Capsule rasterizer (routing_utils._capsule_mask)
// ---------------------------------------------------------------------------

struct CapsuleBox {
    gx_min: i64,
    gx_max: i64,
    gy_min: i64,
    gy_max: i64,
    dx: f64,
    dy: f64,
    l2: f64,
    m_eff_sq: f64,
    empty: bool,
}

#[allow(clippy::too_many_arguments)]
fn capsule_box(
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    margin: f64,
    grid_step: f64,
    tie_eps: f64,
) -> PyResult<CapsuleBox> {
    if !(x1.is_finite()
        && y1.is_finite()
        && x2.is_finite()
        && y2.is_finite()
        && margin.is_finite()
        && grid_step.is_finite()
        && tie_eps.is_finite())
    {
        return Err(PyValueError::new_err(
            "capsule: non-finite coordinate, margin, or grid_step",
        ));
    }
    if !(grid_step > 0.0) {
        return Err(PyValueError::new_err("capsule: grid_step must be > 0"));
    }
    let inv_step = 1.0 / grid_step;
    if !inv_step.is_finite() {
        return Err(PyValueError::new_err(
            "capsule: grid_step too small (1/grid_step overflows)",
        ));
    }
    let lo_lim = i32::MIN as f64;
    let hi_lim = i32::MAX as f64;
    let x_lo_f = ((x1.min(x2) - margin) * inv_step).floor();
    let x_hi_f = ((x1.max(x2) + margin) * inv_step).ceil();
    let y_lo_f = ((y1.min(y2) - margin) * inv_step).floor();
    let y_hi_f = ((y1.max(y2) + margin) * inv_step).ceil();
    if !(x_lo_f >= lo_lim
        && x_lo_f <= hi_lim
        && x_hi_f >= lo_lim
        && x_hi_f <= hi_lim
        && y_lo_f >= lo_lim
        && y_lo_f <= hi_lim
        && y_hi_f >= lo_lim
        && y_hi_f <= hi_lim)
    {
        return Err(PyValueError::new_err(
            "capsule: lattice box outside int32 index range",
        ));
    }
    // Exact bounds matching routing_utils._capsule_mask (no +-1 padding).
    let gx_min = x_lo_f as i64;
    let gx_max = x_hi_f as i64;
    let gy_min = y_lo_f as i64;
    let gy_max = y_hi_f as i64;

    let nx = gx_max - gx_min + 1;
    let ny = gy_max - gy_min + 1;
    let empty = nx <= 0 || ny <= 0;
    if !empty {
        let area = nx.checked_mul(ny);
        if area.map_or(true, |a| a > MAX_CAPSULE_BOX_CELLS) {
            return Err(PyValueError::new_err(
                "capsule: candidate lattice box exceeds maximum allowed area",
            ));
        }
    }

    let dx = x2 - x1;
    let dy = y2 - y1;
    let l2 = dx * dx + dy * dy;
    let m_eff = margin - tie_eps;
    Ok(CapsuleBox {
        gx_min,
        gx_max,
        gy_min,
        gy_max,
        dx,
        dy,
        l2,
        m_eff_sq: m_eff * m_eff,
        empty,
    })
}

/// Exact IEEE-754 operation order matching `routing_utils._capsule_mask`:
///   t = clip(((cx - x1) * dx + (cy - y1) * dy) / l2, 0.0, 1.0)
///   ddx = cx - (x1 + t * dx); ddy = cy - (y1 + t * dy)
///   ddx * ddx + ddy * ddy < m_eff_sq
#[inline(always)]
fn capsule_contains(b: &CapsuleBox, x1: f64, y1: f64, cx: f64, cy: f64) -> bool {
    let t = if b.l2 <= 0.0 {
        0.0
    } else {
        let mut t = ((cx - x1) * b.dx + (cy - y1) * b.dy) / b.l2;
        if t < 0.0 {
            t = 0.0;
        } else if t > 1.0 {
            t = 1.0;
        }
        t
    };
    let ddx = cx - (x1 + t * b.dx);
    let ddy = cy - (y1 + t * b.dy);
    ddx * ddx + ddy * ddy < b.m_eff_sq
}

/// Pre-validate capsule box parameters (finiteness, i32 bounds, 100M area cap)
/// without writing any cells. Enables atomic pre-validation in bulk stampers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_capsule_box(
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    margin: f64,
    grid_step: f64,
    tie_eps: f64,
) -> PyResult<Option<(i32, i32, i32, i32)>> {
    let b = capsule_box(x1, y1, x2, y2, margin, grid_step, tie_eps)?;
    if b.empty {
        Ok(None)
    } else {
        Ok(Some((b.gx_min as i32, b.gy_min as i32, b.gx_max as i32, b.gy_max as i32)))
    }
}

/// Visit every contiguous column span `(gx, gy_lo, gy_hi)` (inclusive) of grid
/// cells strictly within `margin - tie_eps` of float segment `(x1, y1)-(x2, y2)`.
/// Uses an analytical O(1)-per-column superset bracket shrunk with the exact
/// `capsule_contains` predicate -> 100% bit-identical to the full box scan,
/// without O(W*H) scanning on long diagonal segments.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn for_each_capsule_span<F: FnMut(i32, i32, i32)>(
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    margin: f64,
    grid_step: f64,
    tie_eps: f64,
    emit: F,
) -> PyResult<()> {
    for_each_capsule_span_clipped(x1, y1, x2, y2, margin, grid_step, tie_eps, None, emit)
}

#[allow(clippy::too_many_arguments)]
/// Pre-validate every capsule in a batch before mutating any obstacle map state
/// so a malformed entry mid-batch cannot leave partial refcounts (Wave 41 F3).
pub(crate) fn validate_capsule_batch(
    segs_xyr: &[(f64, f64, f64, f64, f64)],
    grid_step: f64,
    tie_eps: f64,
) -> PyResult<()> {
    for &(x1, y1, x2, y2, margin) in segs_xyr {
        let _ = capsule_box(x1, y1, x2, y2, margin, grid_step, tie_eps)?;
    }
    Ok(())
}

pub(crate) fn for_each_capsule_span_clipped<F: FnMut(i32, i32, i32)>(
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    margin: f64,
    grid_step: f64,
    tie_eps: f64,
    clip_box: Option<(i32, i32, i32, i32)>,
    mut emit: F,
) -> PyResult<()> {
    let b = capsule_box(x1, y1, x2, y2, margin, grid_step, tie_eps)?;
    if b.empty || !(b.m_eff_sq > 0.0) {
        return Ok(());
    }
    let (gx_start, gx_end, clip_y_lo, clip_y_hi) = if let Some((cx0, cy0, cx1, cy1)) = clip_box {
        if cx0 > cx1 || cy0 > cy1 {
            return Ok(());
        }
        let gs = b.gx_min.max(cx0 as i64);
        let ge = b.gx_max.min(cx1 as i64);
        if gs > ge || b.gy_max < (cy0 as i64) || b.gy_min > (cy1 as i64) {
            return Ok(());
        }
        (gs, ge, cy0, cy1)
    } else {
        (b.gx_min, b.gx_max, i32::MIN, i32::MAX)
    };
    let y_bound_lo = b.gy_min.max(clip_y_lo as i64);
    let y_bound_hi = b.gy_max.min(clip_y_hi as i64);
    if y_bound_lo > y_bound_hi {
        return Ok(());
    }
    let inv_step = 1.0 / grid_step;
    let m_eff_sq = b.m_eff_sq;
    let coord_scale = x1
        .abs()
        .max(y1.abs())
        .max(x2.abs())
        .max(y2.abs())
        .max(grid_step.abs())
        .max(1.0);

    // Wave 44A Fast Path 1: Horizontal segment or zero-length point (b.dy == 0.0).
    // Here `t` and `ddx` depend ONLY on `cx`, and `(cy - y1)^2` is provably
    // unimodal in IEEE-754 `gy`, so each column is a single exact interval with
    // O(1) prev-column reuse across interior columns (zero sqrt/scan per column).
    if b.dy == 0.0 {
        let mut prev_ddx2 = f64::NAN;
        let mut prev_span: Option<(i32, i32)> = None;
        let has_len = b.l2 > 0.0;
        let y_b_lo_f = y_bound_lo as f64;
        let y_b_hi_f = y_bound_hi as f64;
        for gx in gx_start..=gx_end {
            let cx = (gx as f64) * grid_step;
            let ddx = if has_len {
                let mut t = ((cx - x1) * b.dx) / b.l2;
                if t < 0.0 {
                    t = 0.0;
                } else if t > 1.0 {
                    t = 1.0;
                }
                cx - (x1 + t * b.dx)
            } else {
                cx - x1
            };
            let ddx2 = ddx * ddx;
            if !(ddx2 < m_eff_sq) {
                continue;
            }
            if ddx2 == prev_ddx2 {
                if let Some((plo, phi)) = prev_span {
                    emit(gx as i32, plo, phi);
                }
                continue;
            }
            let h = (m_eff_sq - ddx2).sqrt();
            let lo_raw = ((y1 - h) * inv_step).floor() - 1.0;
            let hi_raw = ((y1 + h) * inv_step).ceil() + 1.0;
            if hi_raw < y_b_lo_f || lo_raw > y_b_hi_f {
                prev_ddx2 = ddx2;
                prev_span = None;
                continue;
            }
            let mut lo = lo_raw.clamp(y_b_lo_f, y_b_hi_f) as i64;
            let mut hi = hi_raw.clamp(y_b_lo_f, y_b_hi_f) as i64;
            while lo <= hi {
                let ddy = (lo as f64) * grid_step - y1;
                if ddx2 + ddy * ddy < m_eff_sq {
                    break;
                }
                lo += 1;
            }
            if lo > hi {
                prev_ddx2 = ddx2;
                prev_span = None;
                continue;
            }
            while hi >= lo {
                let ddy = (hi as f64) * grid_step - y1;
                if ddx2 + ddy * ddy < m_eff_sq {
                    break;
                }
                hi -= 1;
            }
            while lo > y_bound_lo {
                let ddy = ((lo - 1) as f64) * grid_step - y1;
                if ddx2 + ddy * ddy < m_eff_sq {
                    lo -= 1;
                } else {
                    break;
                }
            }
            while hi < y_bound_hi {
                let ddy = ((hi + 1) as f64) * grid_step - y1;
                if ddx2 + ddy * ddy < m_eff_sq {
                    hi += 1;
                } else {
                    break;
                }
            }
            prev_ddx2 = ddx2;
            if lo <= hi {
                prev_span = Some((lo as i32, hi as i32));
                emit(gx as i32, lo as i32, hi as i32);
            } else {
                prev_span = None;
            }
        }
        return Ok(());
    }

    let grazing_eps = 1e-6 * coord_scale;
    let grazing_sq = grazing_eps * grazing_eps + 1e-12 * m_eff_sq;
    let y_b_lo_f = y_bound_lo as f64;
    let y_b_hi_f = y_bound_hi as f64;

    // Wave 44A Fast Path 2: Exact vertical segment (b.dx == 0.0, b.dy != 0.0).
    // `ddx = cx - x1` is constant across the column; only sub-ULP grazing columns
    // (`m_eff_sq - ddx^2 <= grazing_sq`) fall back to a per-cell run scan.
    if b.dx == 0.0 {
        let seg_y_lo = y1.min(y2);
        let seg_y_hi = y1.max(y2);
        for gx in gx_start..=gx_end {
            let cx = (gx as f64) * grid_step;
            let ddx = cx - x1;
            let ddx2 = ddx * ddx;
            let rem = m_eff_sq - ddx2;
            if !(rem > 0.0) {
                continue;
            }
            let h = rem.sqrt();
            let lo_raw = ((seg_y_lo - h) * inv_step).floor() - 1.0;
            let hi_raw = ((seg_y_hi + h) * inv_step).ceil() + 1.0;
            if hi_raw < y_b_lo_f || lo_raw > y_b_hi_f {
                continue;
            }
            let mut lo = lo_raw.clamp(y_b_lo_f, y_b_hi_f) as i64;
            let mut hi = hi_raw.clamp(y_b_lo_f, y_b_hi_f) as i64;
            if rem <= grazing_sq || (hi - lo) <= 4 {
                let mut cur_lo: Option<i64> = None;
                for gy in lo..=hi {
                    if capsule_contains(&b, x1, y1, cx, (gy as f64) * grid_step) {
                        if cur_lo.is_none() {
                            cur_lo = Some(gy);
                        }
                    } else if let Some(run_lo) = cur_lo.take() {
                        emit(gx as i32, run_lo as i32, (gy - 1) as i32);
                    }
                }
                if let Some(run_lo) = cur_lo {
                    emit(gx as i32, run_lo as i32, hi as i32);
                }
                continue;
            }
            while lo <= hi && !capsule_contains(&b, x1, y1, cx, (lo as f64) * grid_step) {
                lo += 1;
            }
            if lo > hi {
                continue;
            }
            while hi >= lo && !capsule_contains(&b, x1, y1, cx, (hi as f64) * grid_step) {
                hi -= 1;
            }
            while lo > y_bound_lo && capsule_contains(&b, x1, y1, cx, ((lo - 1) as f64) * grid_step) {
                lo -= 1;
            }
            while hi < y_bound_hi && capsule_contains(&b, x1, y1, cx, ((hi + 1) as f64) * grid_step) {
                hi += 1;
            }
            if lo <= hi {
                emit(gx as i32, lo as i32, hi as i32);
            }
        }
        return Ok(());
    }

    // General / 45° diagonal segment (b.dx != 0.0 && b.dy != 0.0).
    // Cover the ACTUAL squared predicate `ddx^2 + ddy^2 < (margin - tie_eps)^2`
    // even when `tie_eps > margin` (negative m_eff -> positive m_eff_sq).
    let m_base = margin.abs().max((margin - tie_eps).abs());
    let m = m_base * (1.0 + 1e-9) + 1e-12;
    let m_eff_abs = (margin - tie_eps).abs();
    let use_exact_runs_all = m_eff_abs <= 1e-6 * coord_scale;
    let seg_x_lo = x1.min(x2);
    let seg_x_hi = x1.max(x2);
    let m_sq = m * m;
    let abs_dx = b.dx.abs();
    let seg_len = b.l2.sqrt();
    let use_slope = abs_dx > 1e-9 && abs_dx >= 1e-6 * coord_scale;
    let inv_dx = if use_slope { 1.0 / b.dx } else { 0.0 };
    let slope = if use_slope { b.dy * inv_dx } else { 0.0 };
    let line_half = if use_slope { m * seg_len / abs_dx } else { 0.0 };
    let slope_ok = use_slope && slope.is_finite() && line_half.is_finite();
    let xmin_seg = seg_x_lo - m - grazing_eps;
    let xmax_seg = seg_x_hi + m + grazing_eps;
    let ymin_seg = y1.min(y2) - m - grazing_eps;
    let ymax_seg = y1.max(y2) + m + grazing_eps;

    for gx in gx_start..=gx_end {
        let cx = (gx as f64) * grid_step;
        let mut cy_lo = f64::INFINITY;
        let mut cy_hi = f64::NEG_INFINITY;

        // Endpoint 1 disk contribution
        let d1 = cx - x1;
        let rem1 = m_sq - d1 * d1;
        if rem1 >= 0.0 {
            let h = rem1.sqrt();
            cy_lo = cy_lo.min(y1 - h);
            cy_hi = cy_hi.max(y1 + h);
        }
        // Endpoint 2 disk contribution
        let d2 = cx - x2;
        let rem2 = m_sq - d2 * d2;
        if rem2 >= 0.0 {
            let h = rem2.sqrt();
            cy_lo = cy_lo.min(y2 - h);
            cy_hi = cy_hi.max(y2 + h);
        }
        // Segment interior slab contribution
        if slope_ok {
            let ta_raw = (cx - m - x1) * inv_dx;
            let tb_raw = (cx + m - x1) * inv_dx;
            let t0 = ta_raw.min(tb_raw).max(0.0);
            let t1 = ta_raw.max(tb_raw).min(1.0);
            if t0 <= t1 {
                let ya = y1 + t0 * b.dy;
                let yb = y1 + t1 * b.dy;
                let slab_lo = ya.min(yb) - m;
                let slab_hi = ya.max(yb) + m;
                let cy_mid = y1 + (cx - x1) * slope;
                let fp_pad = (coord_scale * slope.abs() + cy_mid.abs() + line_half.abs() + slab_lo.abs() + slab_hi.abs()) * 1e-9 + 1e-9;
                let inter_lo = slab_lo.max(cy_mid - line_half - fp_pad);
                let inter_hi = slab_hi.min(cy_mid + line_half + fp_pad);
                if inter_lo <= inter_hi {
                    cy_lo = cy_lo.min(inter_lo);
                    cy_hi = cy_hi.max(inter_hi);
                }
            }
        } else if cx >= xmin_seg && cx <= xmax_seg {
            cy_lo = cy_lo.min(ymin_seg);
            cy_hi = cy_hi.max(ymax_seg);
        }

        if !(cy_lo <= cy_hi) {
            continue;
        }
        let lo_raw = (cy_lo * inv_step).floor() - 2.0;
        let hi_raw = (cy_hi * inv_step).ceil() + 2.0;
        if hi_raw < y_b_lo_f || lo_raw > y_b_hi_f {
            continue;
        }
        let mut lo = lo_raw.clamp(y_b_lo_f, y_b_hi_f) as i64;
        let mut hi = hi_raw.clamp(y_b_lo_f, y_b_hi_f) as i64;
        let dx_col = if cx < seg_x_lo {
            seg_x_lo - cx
        } else if cx > seg_x_hi {
            cx - seg_x_hi
        } else {
            0.0
        };
        let is_grazing_col = !slope_ok
            || use_exact_runs_all
            || dx_col >= m_eff_abs - grazing_eps
            || (m_eff_sq - dx_col * dx_col) <= grazing_sq
            || (hi - lo) <= 4;
        if is_grazing_col {
            // Ill-conditioned or sub-ULP grazing columns must scan the complete clipped Y bounds
            // so analytical bracket rounding can never drop a valid row (Codex Wave 44 F2).
            if !slope_ok || use_exact_runs_all {
                lo = y_bound_lo;
                hi = y_bound_hi;
            }
            // Sub-ULP margin or tiny column: emit exact passing runs directly.
            let mut cur_lo: Option<i64> = None;
            for gy in lo..=hi {
                if capsule_contains(&b, x1, y1, cx, (gy as f64) * grid_step) {
                    if cur_lo.is_none() {
                        cur_lo = Some(gy);
                    }
                } else if let Some(run_lo) = cur_lo.take() {
                    emit(gx as i32, run_lo as i32, (gy - 1) as i32);
                }
            }
            if let Some(run_lo) = cur_lo {
                emit(gx as i32, run_lo as i32, hi as i32);
            }
            continue;
        }
        while lo <= hi && !capsule_contains(&b, x1, y1, cx, (lo as f64) * grid_step) {
            lo += 1;
        }
        if lo > hi {
            continue;
        }
        while hi >= lo && !capsule_contains(&b, x1, y1, cx, (hi as f64) * grid_step) {
            hi -= 1;
        }
        // Expand outward if float rounding pushed a boundary cell just outside bracket
        while lo > y_bound_lo && capsule_contains(&b, x1, y1, cx, ((lo - 1) as f64) * grid_step) {
            lo -= 1;
        }
        while hi < y_bound_hi && capsule_contains(&b, x1, y1, cx, ((hi + 1) as f64) * grid_step) {
            hi += 1;
        }
        if lo <= hi {
            emit(gx as i32, lo as i32, hi as i32);
        }
    }
    Ok(())
}

/// (M, 3) int32 column spans `(gx, gy_lo, gy_hi)` (inclusive) for all grid cells
/// strictly within `margin - tie_eps` of the float segment `(x1, y1)-(x2, y2)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn capsule_spans<'py>(
    py: Python<'py>,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    margin: f64,
    grid_step: f64,
    tie_eps: f64,
) -> PyResult<Py<PyArray2<i32>>> {
    let mut flat: Vec<i32> = Vec::new();
    for_each_capsule_span(x1, y1, x2, y2, margin, grid_step, tie_eps, |gx, lo, hi| {
        flat.push(gx);
        flat.push(lo);
        flat.push(hi);
    })?;
    let n = flat.len() / 3;
    let arr = Array2::from_shape_vec((n, 3), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py).unbind())
}

/// Convert an `(N, 2)` int32 array of unique relative `(dx, dy)` cells into
/// compact `(M, 3)` int32 vertical spans `(dx, dy_lo, dy_hi)` (inclusive),
/// preserving exact cell membership (including duplicate points if any).
#[pyfunction]
pub fn points_to_vertical_spans<'py>(
    py: Python<'py>,
    cells: PyReadonlyArray2<'_, i32>,
) -> PyResult<Py<PyArray2<i32>>> {
    let arr = cells.as_array();
    if arr.ncols() != 2 {
        return Err(PyValueError::new_err(
            "points_to_vertical_spans: expected shape (N, 2)",
        ));
    }
    let n = arr.nrows();
    if n == 0 {
        let out = Array2::<i32>::zeros((0, 3));
        return Ok(out.into_pyarray(py).unbind());
    }
    let mut pts: Vec<(i32, i32)> = Vec::with_capacity(n);
    if let Some(sl) = arr.as_slice() {
        for c in sl.chunks_exact(2) {
            pts.push((c[0], c[1]));
        }
    } else {
        for row in arr.rows() {
            pts.push((row[0], row[1]));
        }
    }
    pts.sort_unstable();
    let mut flat: Vec<i32> = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < pts.len() {
        let x = pts[i].0;
        let lo = pts[i].1;
        let mut hi = lo;
        i += 1;
        while i < pts.len() && pts[i].0 == x && hi.checked_add(1) == Some(pts[i].1) {
            hi = pts[i].1;
            i += 1;
        }
        flat.push(x);
        flat.push(lo);
        flat.push(hi);
    }
    let m = flat.len() / 3;
    let out = Array2::from_shape_vec((m, 3), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py).unbind())
}

/// (N, 2) int32 `(gx, gy)` cells ordered by `gx` then `gy` for the same capsule.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn capsule_cells<'py>(
    py: Python<'py>,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    margin: f64,
    grid_step: f64,
    tie_eps: f64,
) -> PyResult<Py<PyArray2<i32>>> {
    let b = capsule_box(x1, y1, x2, y2, margin, grid_step, tie_eps)?;
    if b.empty {
        let arr = Array2::<i32>::from_shape_vec((0, 2), Vec::new())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        return Ok(arr.into_pyarray(py).unbind());
    }
    let mut flat: Vec<i32> = Vec::new();
    for gx in b.gx_min..=b.gx_max {
        let cx = (gx as f64) * grid_step;
        for gy in b.gy_min..=b.gy_max {
            let cy = (gy as f64) * grid_step;
            if capsule_contains(&b, x1, y1, cx, cy) {
                flat.push(gx as i32);
                flat.push(gy as i32);
            }
        }
    }
    let n = flat.len() / 2;
    let arr = Array2::from_shape_vec((n, 2), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py).unbind())
}

// ---------------------------------------------------------------------------
// 2. Point-to-segment distance (geometry_utils.point_to_segment_distance)
// ---------------------------------------------------------------------------

#[inline(always)]
fn py_sq(v: f64) -> PyResult<f64> {
    // Match Python `v ** 2`: raises OverflowError when a finite float overflows
    // f64 on squaring, while addition `a**2 + b**2` naturally yields `inf`.
    let r = v.powf(std::hint::black_box(2.0));
    if v.is_finite() && !r.is_finite() {
        return Err(PyOverflowError::new_err(
            "point_segment_distances: float overflow in square",
        ));
    }
    Ok(r)
}

#[inline(always)]
fn py_clamp_01(t: f64) -> f64 {
    // Match Python `max(0.0, min(1.0, t))`:
    //   min(1.0, x) returns x only if x < 1.0, else 1.0 (so min(1.0, NaN) == 1.0)
    //   max(0.0, y) returns y only if y > 0.0, else 0.0
    let y = if t < 1.0 { t } else { 1.0 };
    if y > 0.0 {
        y
    } else {
        0.0
    }
}

#[inline(always)]
fn point_seg_dist(px: f64, py: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> PyResult<f64> {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let length_sq = dx * dx + dy * dy;
    if length_sq < 1e-10 {
        let a = px - x1;
        let b = py - y1;
        return Ok((py_sq(a)? + py_sq(b)?).sqrt());
    }
    let t = py_clamp_01(((px - x1) * dx + (py - y1) * dy) / length_sq);
    let proj_x = x1 + t * dx;
    let proj_y = y1 + t * dy;
    let a = px - proj_x;
    let b = py - proj_y;
    Ok((py_sq(a)? + py_sq(b)?).sqrt())
}

/// Fast non-overflow-throwing version used inside polygon keepout where
/// infinite distance simply fails `<= thr`.
#[inline(always)]
fn point_seg_dist_unchecked(px: f64, py: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let length_sq = dx * dx + dy * dy;
    if length_sq < 1e-10 {
        let a = px - x1;
        let b = py - y1;
        return (a.powf(std::hint::black_box(2.0)) + b.powf(std::hint::black_box(2.0))).sqrt();
    }
    let t = py_clamp_01(((px - x1) * dx + (py - y1) * dy) / length_sq);
    let proj_x = x1 + t * dx;
    let proj_y = y1 + t * dy;
    let a = px - proj_x;
    let b = py - proj_y;
    (a.powf(std::hint::black_box(2.0)) + b.powf(std::hint::black_box(2.0))).sqrt()
}

/// Batch `point_to_segment_distance`: `points` (N, 2), `segments` (N, 4) -> (N,) float64.
#[pyfunction]
pub fn point_segment_distances<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    segments: &Bound<'py, PyAny>,
) -> PyResult<Py<PyArray1<f64>>> {
    let p_opt = as_aligned_c_f64_2d(py, points, "points", 2)?;
    let s_opt = as_aligned_c_f64_2d(py, segments, "segments", 4)?;
    match (p_opt, s_opt) {
        (None, None) => Ok(Vec::<f64>::new().into_pyarray(py).unbind()),
        (Some(p_ro), Some(s_ro)) => {
            let p = p_ro.as_array();
            let s = s_ro.as_array();
            if p.nrows() != s.nrows() {
                return Err(PyValueError::new_err(
                    "point_segment_distances: expected equal row counts",
                ));
            }
            let n = p.nrows();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(point_seg_dist(
                    p[[i, 0]],
                    p[[i, 1]],
                    s[[i, 0]],
                    s[[i, 1]],
                    s[[i, 2]],
                    s[[i, 3]],
                )?);
            }
            Ok(out.into_pyarray(py).unbind())
        }
        _ => Err(PyValueError::new_err(
            "point_segment_distances: expected equal row counts",
        )),
    }
}

// ---------------------------------------------------------------------------
// 3. Polygon keepout rasterizer (bga_fanout.underpad._Occ.block_poly)
// ---------------------------------------------------------------------------

/// Exact ray-crossing predicate matching `check_drc._point_in_poly`.
#[inline(always)]
fn point_in_poly(x: f64, y: f64, poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    if n == 0 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Flat indices `a * ny + b` of every lattice cell `(x0 + a*res, y0 + b*res)`
/// in `[a_lo, a_hi) x [b_lo, b_hi)` lying inside or within `thr` of any polygon.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn poly_keepout_cells<'py>(
    py: Python<'py>,
    pts: &Bound<'py, PyAny>,
    offs: &Bound<'py, PyAny>,
    thr: f64,
    x0: f64,
    y0: f64,
    res: f64,
    a_lo: i64,
    a_hi: i64,
    b_lo: i64,
    b_hi: i64,
    ny: i64,
) -> PyResult<Py<PyArray1<i64>>> {
    let pts_opt = as_aligned_c_f64_2d(py, pts, "pts", 2)?;
    let offs_opt = as_aligned_c_i64_1d(py, offs, "offs")?;
    let o: &[i64] = match &offs_opt {
        None => &[],
        Some(ro) => ro
            .as_slice()
            .map_err(|_| PyValueError::new_err("poly_keepout_cells: offs must be contiguous"))?,
    };
    let n_pts = pts_opt.as_ref().map_or(0, |ro| ro.as_array().nrows() as i64);
    if o.is_empty() || o[0] != 0 || *o.last().unwrap() != n_pts {
        return Err(PyValueError::new_err(
            "poly_keepout_cells: offs must start at 0 and end at len(pts)",
        ));
    }
    if a_lo < 0 || b_lo < 0 || ny < 0 {
        return Err(PyValueError::new_err(
            "poly_keepout_cells: grid bounds and ny must be non-negative",
        ));
    }
    for w in o.windows(2) {
        if w[0] < 0 || w[1] < w[0] || w[1] > n_pts {
            return Err(PyValueError::new_err(
                "poly_keepout_cells: invalid polygon offsets",
            ));
        }
    }
    if a_lo >= a_hi || b_lo >= b_hi {
        return Ok(Vec::<i64>::new().into_pyarray(py).unbind());
    }
    if b_hi > ny {
        return Err(PyValueError::new_err(
            "poly_keepout_cells: b_hi must be <= ny",
        ));
    }
    if o.len() < 2 || n_pts == 0 {
        return Ok(Vec::<i64>::new().into_pyarray(py).unbind());
    }
    let max_idx = (a_hi - 1)
        .checked_mul(ny)
        .and_then(|v| v.checked_add(b_hi - 1));
    if max_idx.is_none() {
        return Err(PyValueError::new_err(
            "poly_keepout_cells: grid flat index overflows int64",
        ));
    }

    let p_ro = pts_opt.unwrap();
    let p = p_ro.as_array();

    struct Edge {
        bx0: f64,
        bx1: f64,
        by0: f64,
        by1: f64,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
    }
    let mut polys: Vec<(Vec<(f64, f64)>, Vec<Edge>)> = Vec::with_capacity(o.len() - 1);
    for w in o.windows(2) {
        let s = w[0] as usize;
        let e = w[1] as usize;
        let len = e - s;
        let mut verts = Vec::with_capacity(len);
        for i in s..e {
            verts.push((p[[i, 0]], p[[i, 1]]));
        }
        let mut edges = Vec::with_capacity(len);
        for i in 0..len {
            let (x1, y1) = verts[i];
            let (x2, y2) = verts[(i + 1) % len];
            edges.push(Edge {
                bx0: x1.min(x2) - thr,
                bx1: x1.max(x2) + thr,
                by0: y1.min(y2) - thr,
                by1: y1.max(y2) + thr,
                x1,
                y1,
                x2,
                y2,
            });
        }
        polys.push((verts, edges));
    }

    let mut hits: Vec<i64> = Vec::new();
    for a in a_lo..a_hi {
        let x = x0 + (a as f64) * res;
        let row_off = a * ny;
        for b in b_lo..b_hi {
            let y = y0 + (b as f64) * res;
            let mut hit = false;
            'polys: for (verts, edges) in &polys {
                if point_in_poly(x, y, verts) {
                    hit = true;
                    break;
                }
                for ed in edges {
                    if x < ed.bx0 || x > ed.bx1 || y < ed.by0 || y > ed.by1 {
                        continue;
                    }
                    if point_seg_dist_unchecked(x, y, ed.x1, ed.y1, ed.x2, ed.y2) <= thr {
                        hit = true;
                        break 'polys;
                    }
                }
            }
            if hit {
                hits.push(row_off + b);
            }
        }
    }
    Ok(hits.into_pyarray(py).unbind())
}

// ---------------------------------------------------------------------------
// 4. Connected-component labels (check_connected.analyze_conn_excluding)
// ---------------------------------------------------------------------------

#[inline(always)]
fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let gp = parent[parent[x as usize] as usize];
        parent[x as usize] = gp;
        x = gp;
    }
    x
}

/// Union-find component labels for `queries` in a graph on `0..num_points`
/// with all edges incident to any vertex in `excluded` dropped.
#[pyfunction]
pub fn component_labels<'py>(
    py: Python<'py>,
    num_points: i64,
    edges: &Bound<'py, PyAny>,
    excluded: &Bound<'py, PyAny>,
    queries: &Bound<'py, PyAny>,
) -> PyResult<Py<PyArray1<i64>>> {
    if num_points < 0 || num_points > (u32::MAX as i64) {
        return Err(PyValueError::new_err(
            "component_labels: num_points must be in [0, 2^32 - 1]",
        ));
    }
    let edges_opt = as_aligned_c_i64_2d(py, edges, "edges", 2)?;
    let excl_opt = as_aligned_c_i64_1d(py, excluded, "excluded")?;
    let queries_opt = as_aligned_c_i64_1d(py, queries, "queries")?;

    let ex_slice: &[i64] = match &excl_opt {
        None => &[],
        Some(ro) => ro
            .as_slice()
            .map_err(|_| PyValueError::new_err("component_labels: excluded must be contiguous"))?,
    };
    let q_slice: &[i64] = match &queries_opt {
        None => &[],
        Some(ro) => ro
            .as_slice()
            .map_err(|_| PyValueError::new_err("component_labels: queries must be contiguous"))?,
    };

    // Validate every ID up front before any large allocation.
    for &id in ex_slice {
        if id < 0 || id >= num_points {
            return Err(PyValueError::new_err(
                "component_labels: excluded id out of range",
            ));
        }
    }
    let n_edges = edges_opt.as_ref().map_or(0, |ro| ro.as_array().nrows());
    if let Some(edges_ro) = &edges_opt {
        let e_arr = edges_ro.as_array();
        for i in 0..n_edges {
            let a = e_arr[[i, 0]];
            let b = e_arr[[i, 1]];
            if a < 0 || a >= num_points || b < 0 || b >= num_points {
                return Err(PyValueError::new_err(
                    "component_labels: edge endpoint out of range",
                ));
            }
        }
    }
    for &q in q_slice {
        if q < 0 || q >= num_points {
            return Err(PyValueError::new_err(
                "component_labels: query id out of range",
            ));
        }
    }
    if q_slice.is_empty() {
        return Ok(Vec::<i64>::new().into_pyarray(py).unbind());
    }

    let n = num_points as usize;
    let sparse_threshold = 65_536usize.max(
        4usize.saturating_mul(n_edges.saturating_add(q_slice.len()).saturating_add(ex_slice.len()).saturating_add(1)),
    );
    if n > sparse_threshold {
        // Compress only the referenced vertices into 0..k so sparse direct
        // calls (e.g. num_points = 2^32 - 1 with a handful of edges/queries)
        // never allocate gigabytes.
        let mut id_map: FxHashMap<i64, u32> = FxHashMap::default();
        let mut get_or_insert = |id: i64| -> u32 {
            let next = id_map.len() as u32;
            *id_map.entry(id).or_insert(next)
        };
        let mut excl_mapped: Vec<u32> = Vec::with_capacity(ex_slice.len());
        for &id in ex_slice {
            excl_mapped.push(get_or_insert(id));
        }
        let mut mapped_edges: Vec<(u32, u32)> = Vec::with_capacity(n_edges);
        if let Some(edges_ro) = &edges_opt {
            let e_arr = edges_ro.as_array();
            for i in 0..n_edges {
                let a = get_or_insert(e_arr[[i, 0]]);
                let b = get_or_insert(e_arr[[i, 1]]);
                mapped_edges.push((a, b));
            }
        }
        let mut mapped_queries: Vec<u32> = Vec::with_capacity(q_slice.len());
        for &q in q_slice {
            mapped_queries.push(get_or_insert(q));
        }
        let k = id_map.len();
        let mut is_excl = vec![false; k];
        for idx in excl_mapped {
            is_excl[idx as usize] = true;
        }
        let mut parent: Vec<u32> = (0..k as u32).collect();
        let mut rank: Vec<u8> = vec![0; k];
        for (a, b) in mapped_edges {
            if is_excl[a as usize] || is_excl[b as usize] {
                continue;
            }
            let ra = uf_find(&mut parent, a);
            let rb = uf_find(&mut parent, b);
            if ra != rb {
                let rka = rank[ra as usize];
                let rkb = rank[rb as usize];
                if rka < rkb {
                    parent[ra as usize] = rb;
                } else if rka > rkb {
                    parent[rb as usize] = ra;
                } else {
                    parent[rb as usize] = ra;
                    rank[ra as usize] = rka + 1;
                }
            }
        }
        let mut out = Vec::with_capacity(mapped_queries.len());
        for q in mapped_queries {
            out.push(uf_find(&mut parent, q) as i64);
        }
        return Ok(out.into_pyarray(py).unbind());
    }

    let mut is_excl = vec![false; n];
    for &id in ex_slice {
        is_excl[id as usize] = true;
    }
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut rank: Vec<u8> = vec![0; n];
    if let Some(edges_ro) = &edges_opt {
        let e_arr = edges_ro.as_array();
        for i in 0..n_edges {
            let a = e_arr[[i, 0]];
            let b = e_arr[[i, 1]];
            if is_excl[a as usize] || is_excl[b as usize] {
                continue;
            }
            let ra = uf_find(&mut parent, a as u32);
            let rb = uf_find(&mut parent, b as u32);
            if ra != rb {
                let rka = rank[ra as usize];
                let rkb = rank[rb as usize];
                if rka < rkb {
                    parent[ra as usize] = rb;
                } else if rka > rkb {
                    parent[rb as usize] = ra;
                } else {
                    parent[rb as usize] = ra;
                    rank[ra as usize] = rka + 1;
                }
            }
        }
    }
    let mut out = Vec::with_capacity(q_slice.len());
    for &q in q_slice {
        out.push(uf_find(&mut parent, q as u32) as i64);
    }
    Ok(out.into_pyarray(py).unbind())
}


// ---------------------------------------------------------------------------
// Placement geometry kernels: airwire crossings, Prim MST, polylabel radius
// ---------------------------------------------------------------------------

#[inline(always)]
fn ccw_strict(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> bool {
    (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)
}

#[derive(Clone, Copy)]
struct BSeg {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    net: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    w: f64,
}

fn count_crossings_impl(
    a_slice: &[f64],
    n_a: usize,
    b_slice: &[f64],
    n_b: usize,
    net_w: Option<&[f64]>,
) -> Result<(usize, f64), String> {
    if n_a == 0 || n_b == 0 {
        return Ok((0, 0.0));
    }
    let has_w = net_w.is_some();
    let w_slice = net_w.unwrap_or(&[]);
    let w_len = w_slice.len();

    let mut b_segs = Vec::with_capacity(n_b);
    for j in 0..n_b {
        let base = j * 5;
        let x1 = b_slice[base];
        let y1 = b_slice[base + 1];
        let x2 = b_slice[base + 2];
        let y2 = b_slice[base + 3];
        let net = b_slice[base + 4];
        let w = if has_w {
            let idx = net as isize;
            if idx < 0 || (idx as usize) >= w_len {
                return Err(format!("net_w index {idx} out of bounds for length {w_len}"));
            }
            w_slice[idx as usize]
        } else {
            0.0
        };
        let (min_x, max_x) = if x1 <= x2 { (x1, x2) } else { (x2, x1) };
        let (min_y, max_y) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };
        b_segs.push(BSeg {
            x1,
            y1,
            x2,
            y2,
            net,
            min_x,
            max_x,
            min_y,
            max_y,
            w,
        });
    }

    let eps = 0.001_f64;
    let aabb_slack = 1e-9_f64;
    let mut count: usize = 0;
    let mut weighted: f64 = 0.0;

    for i in 0..n_a {
        let base = i * 5;
        let a1x = a_slice[base];
        let a1y = a_slice[base + 1];
        let a2x = a_slice[base + 2];
        let a2y = a_slice[base + 3];
        let a_net = a_slice[base + 4];
        let wa = if has_w {
            let idx = a_net as isize;
            if idx < 0 || (idx as usize) >= w_len {
                return Err(format!("net_w index {idx} out of bounds for length {w_len}"));
            }
            w_slice[idx as usize]
        } else {
            0.0
        };
        let (a_min_x, a_max_x) = if a1x <= a2x { (a1x, a2x) } else { (a2x, a1x) };
        let (a_min_y, a_max_y) = if a1y <= a2y { (a1y, a2y) } else { (a2y, a1y) };

        for bs in &b_segs {
            if a_max_x + aabb_slack < bs.min_x
                || bs.max_x + aabb_slack < a_min_x
                || a_max_y + aabb_slack < bs.min_y
                || bs.max_y + aabb_slack < a_min_y
            {
                continue;
            }
            if a_net == bs.net {
                continue;
            }
            if ((a1x - bs.x1).abs() < eps && (a1y - bs.y1).abs() < eps)
                || ((a1x - bs.x2).abs() < eps && (a1y - bs.y2).abs() < eps)
                || ((a2x - bs.x1).abs() < eps && (a2y - bs.y1).abs() < eps)
                || ((a2x - bs.x2).abs() < eps && (a2y - bs.y2).abs() < eps)
            {
                continue;
            }
            let inter = (ccw_strict(a1x, a1y, bs.x1, bs.y1, bs.x2, bs.y2)
                != ccw_strict(a2x, a2y, bs.x1, bs.y1, bs.x2, bs.y2))
                && (ccw_strict(a1x, a1y, a2x, a2y, bs.x1, bs.y1)
                    != ccw_strict(a1x, a1y, a2x, a2y, bs.x2, bs.y2));
            if inter {
                count += 1;
                if has_w {
                    let mw = if wa.is_nan() || bs.w.is_nan() {
                        f64::NAN
                    } else if wa >= bs.w {
                        wa
                    } else {
                        bs.w
                    };
                    weighted += mw;
                }
            }
        }
    }

    if has_w {
        Ok((count, weighted))
    } else {
        Ok((count, count as f64))
    }
}

/// Bit-exact Rust kernel for `placement.quench._count_crossings_np`.
///
/// Accepts (N, 5) and (M, 5) float64 arrays `[x1, y1, x2, y2, net_id]` and
/// optional 1D float64 `net_w` lookup, returning `(count, weighted)`.
#[pyfunction]
#[pyo3(signature = (a, b, net_w=None))]
pub fn count_crossings_rs<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    net_w: Option<&Bound<'py, PyAny>>,
) -> PyResult<(usize, f64)> {
    let a_opt = as_aligned_c_f64_2d(py, a, "a", 5)?;
    let b_opt = as_aligned_c_f64_2d(py, b, "b", 5)?;
    let (a_ro, b_ro) = match (a_opt, b_opt) {
        (Some(ar), Some(br)) => (ar, br),
        _ => return Ok((0, 0.0)),
    };
    let a_slice = a_ro
        .as_slice()
        .map_err(|_| PyValueError::new_err("a: expected C-contiguous float64 array"))?;
    let b_slice = b_ro
        .as_slice()
        .map_err(|_| PyValueError::new_err("b: expected C-contiguous float64 array"))?;
    let n_a = a_ro.shape()[0];
    let n_b = b_ro.shape()[0];
    let has_explicit_w = match net_w {
        Some(obj) => !obj.is_none(),
        None => false,
    };
    let w_opt = if has_explicit_w {
        as_aligned_c_f64_1d(py, net_w.unwrap(), "net_w")?
    } else {
        None
    };
    let w_slice: Option<&[f64]> = if has_explicit_w {
        match &w_opt {
            Some(ro) => Some(
                ro.as_slice()
                    .map_err(|_| PyValueError::new_err("net_w: expected C-contiguous float64 array"))?,
            ),
            // Explicitly passed empty 1D array: pass empty slice so non-empty
            // airwire lookups fail with out-of-bounds instead of silently unweighted.
            None => Some(&[]),
        }
    } else {
        None
    };
    count_crossings_impl(a_slice, n_a, b_slice, n_b, w_slice).map_err(PyValueError::new_err)
}

fn compute_mst_edges_impl(points: &[(f64, f64)], use_manhattan: bool) -> Vec<(usize, usize, f64)> {
    let n = points.len();
    if n < 2 {
        return Vec::new();
    }
    if n == 2 {
        let dx = points[0].0 - points[1].0;
        let dy = points[0].1 - points[1].1;
        let dist = if use_manhattan {
            dx.abs() + dy.abs()
        } else {
            (dx * dx + dy * dy).sqrt()
        };
        return vec![(0, 1, dist)];
    }

    let mut in_tree = vec![false; n];
    let mut nearest = vec![0usize; n];
    let mut min_dist = vec![f64::INFINITY; n];

    in_tree[0] = true;
    let (x0, y0) = points[0];
    for j in 1..n {
        let dx = points[j].0 - x0;
        let dy = points[j].1 - y0;
        min_dist[j] = if use_manhattan {
            dx.abs() + dy.abs()
        } else {
            (dx * dx + dy * dy).sqrt()
        };
    }

    let mut edges = Vec::with_capacity(n - 1);
    for _ in 0..(n - 1) {
        let mut best_j = 0usize;
        let mut best_dist = f64::INFINITY;
        let mut found_nan = false;
        for j in 1..n {
            if in_tree[j] {
                continue;
            }
            let d = min_dist[j];
            if d.is_nan() {
                best_j = j;
                best_dist = d;
                found_nan = true;
                break;
            }
            if d < best_dist {
                best_dist = d;
                best_j = j;
            }
        }
        if found_nan || !best_dist.is_finite() {
            break;
        }
        in_tree[best_j] = true;
        edges.push((nearest[best_j], best_j, best_dist));
        let (xb, yb) = points[best_j];
        for j in 1..n {
            if in_tree[j] {
                continue;
            }
            let dx = points[j].0 - xb;
            let dy = points[j].1 - yb;
            let d = if use_manhattan {
                dx.abs() + dy.abs()
            } else {
                (dx * dx + dy * dy).sqrt()
            };
            if d < min_dist[j] {
                min_dist[j] = d;
                nearest[j] = best_j;
            }
        }
    }
    edges
}

/// Bit-exact Prim MST kernel for `connectivity.compute_mst_edges`.
///
/// Strict-`<` tie-breaking matches NumPy `argmin` (first index wins).
#[pyfunction]
#[pyo3(signature = (points, use_manhattan=false))]
pub fn compute_mst_edges_rs(
    points: Vec<(f64, f64)>,
    use_manhattan: bool,
) -> Vec<(usize, usize, f64)> {
    compute_mst_edges_impl(&points, use_manhattan)
}

// --- Polylabel (pole of inaccessibility) inscribed-circle radius ------------

#[inline(always)]
fn point_seg_dist_sq(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let mut x = ax;
    let mut y = ay;
    let mut dx = bx - x;
    let mut dy = by - y;
    if dx != 0.0 || dy != 0.0 {
        let t = ((px - x) * dx + (py - y) * dy) / (dx * dx + dy * dy);
        if t > 1.0 {
            x = bx;
            y = by;
        } else if t > 0.0 {
            x += dx * t;
            y += dy * t;
        }
    }
    dx = px - x;
    dy = py - y;
    dx * dx + dy * dy
}

fn signed_poly_dist(px: f64, py: f64, rings: &[&[(f64, f64)]]) -> f64 {
    let mut inside = false;
    let mut min_dist_sq = f64::INFINITY;
    for ring in rings {
        let len = ring.len();
        if len < 2 {
            continue;
        }
        let mut j = len - 1;
        for i in 0..len {
            let (ax, ay) = ring[i];
            let (bx, by) = ring[j];
            if (ay > py) != (by > py)
                && px < (bx - ax) * (py - ay) / (by - ay) + ax
            {
                inside = !inside;
            }
            let d2 = point_seg_dist_sq(px, py, ax, ay, bx, by);
            if d2 < min_dist_sq {
                min_dist_sq = d2;
            }
            j = i;
        }
    }
    let d = if min_dist_sq.is_finite() {
        min_dist_sq.sqrt()
    } else {
        0.0
    };
    if inside { d } else { -d }
}

#[derive(Clone, Copy)]
struct PolyCell {
    x: f64,
    y: f64,
    h: f64,
    d: f64,
    max_d: f64,
}

impl PolyCell {
    #[inline]
    fn new(x: f64, y: f64, h: f64, rings: &[&[(f64, f64)]]) -> Self {
        let d = signed_poly_dist(x, y, rings);
        let max_d = d + h * std::f64::consts::SQRT_2;
        Self { x, y, h, d, max_d }
    }
}

impl PartialEq for PolyCell {
    fn eq(&self, other: &Self) -> bool {
        self.max_d.to_bits() == other.max_d.to_bits()
    }
}
impl Eq for PolyCell {}

impl PartialOrd for PolyCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PolyCell {
    fn cmp(&self, other: &Self) -> Ordering {
        self.max_d.total_cmp(&other.max_d)
    }
}

fn exterior_centroid(ring: &[(f64, f64)]) -> Option<(f64, f64)> {
    let len = ring.len();
    if len < 3 {
        return None;
    }
    let mut area2 = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut j = len - 1;
    for i in 0..len {
        let (ax, ay) = ring[j];
        let (bx, by) = ring[i];
        let f = ax * by - bx * ay;
        cx += (ax + bx) * f;
        cy += (ay + by) * f;
        area2 += f;
        j = i;
    }
    if area2.abs() < 1e-18 {
        None
    } else {
        Some((cx / (3.0 * area2), cy / (3.0 * area2)))
    }
}

fn polylabel_radius_impl(
    exterior: &[(f64, f64)],
    interiors: &[Vec<(f64, f64)>],
    tolerance: f64,
) -> f64 {
    if exterior.len() < 3 {
        return 0.0;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in exterior {
        if !x.is_finite() || !y.is_finite() {
            return 0.0;
        }
        if x < min_x { min_x = x; }
        if x > max_x { max_x = x; }
        if y < min_y { min_y = y; }
        if y > max_y { max_y = y; }
    }
    let width = max_x - min_x;
    let height = max_y - min_y;
    let cell_size = width.min(height);
    if cell_size <= 0.0 || !cell_size.is_finite() {
        return 0.0;
    }
    let tol = if tolerance.is_finite() && tolerance > 0.0 {
        tolerance
    } else {
        1e-4
    };

    let mut rings: Vec<&[(f64, f64)]> = Vec::with_capacity(1 + interiors.len());
    rings.push(exterior);
    for hole in interiors {
        if hole.len() >= 3 {
            if hole.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
                return 0.0;
            }
            rings.push(hole.as_slice());
        }
    }

    let h = cell_size / 2.0;
    let mut heap = BinaryHeap::new();

    let nx = (width / cell_size).ceil().max(1.0) as usize;
    let ny = (height / cell_size).ceil().max(1.0) as usize;
    if nx.saturating_mul(ny) <= 4096 {
        let mut x = min_x;
        for _ in 0..nx {
            let mut y = min_y;
            for _ in 0..ny {
                heap.push(PolyCell::new(x + h, y + h, h, &rings));
                y += cell_size;
            }
            x += cell_size;
        }
    } else {
        let big_h = width.max(height) / 2.0;
        heap.push(PolyCell::new(min_x + width / 2.0, min_y + height / 2.0, big_h, &rings));
    }

    let mut best = if let Some((cx, cy)) = exterior_centroid(exterior) {
        PolyCell::new(cx, cy, 0.0, &rings)
    } else {
        PolyCell::new(min_x + width / 2.0, min_y + height / 2.0, 0.0, &rings)
    };
    let bbox_cell = PolyCell::new(min_x + width / 2.0, min_y + height / 2.0, 0.0, &rings);
    if bbox_cell.d > best.d {
        best = bbox_cell;
    }

    let max_pops: usize = 500_000;
    let mut pops: usize = 0;
    while let Some(cell) = heap.pop() {
        if cell.d > best.d {
            best = cell;
        }
        if cell.max_d - best.d <= tol {
            break;
        }
        pops += 1;
        if pops >= max_pops {
            break;
        }
        let nh = cell.h / 2.0;
        if nh <= 0.0 {
            continue;
        }
        heap.push(PolyCell::new(cell.x - nh, cell.y - nh, nh, &rings));
        heap.push(PolyCell::new(cell.x + nh, cell.y - nh, nh, &rings));
        heap.push(PolyCell::new(cell.x - nh, cell.y + nh, nh, &rings));
        heap.push(PolyCell::new(cell.x + nh, cell.y + nh, nh, &rings));
    }

    if best.d > 0.0 { best.d } else { 0.0 }
}

/// Radius of the largest inscribed circle inside a polygon (exterior ring +
/// optional interior hole rings), to `tolerance` mm via Mapbox polylabel.
#[pyfunction]
#[pyo3(signature = (exterior, interiors, tolerance=1e-4))]
pub fn polylabel_radius_rs(
    exterior: Vec<(f64, f64)>,
    interiors: Vec<Vec<(f64, f64)>>,
    tolerance: f64,
) -> f64 {
    polylabel_radius_impl(&exterior, &interiors, tolerance)
}


// ============================================================================
// Wave 61: Exact Rust pad_blocked_offsets_rs & pad_blocked_spans_rel_rs
// ============================================================================

#[inline]
#[allow(clippy::too_many_arguments)]
fn pad_cell_blocked(
    ex: i32,
    ey: i32,
    half_width: f64,
    half_height: f64,
    grid_step: f64,
    corner_radius: f64,
    off_x: f64,
    off_y: f64,
    rotated: bool,
    cos_r: f64,
    sin_r: f64,
    inner_half_w: f64,
    inner_half_h: f64,
    margin_sq: f64,
    buffered_margin_sq: f64,
    cr_inner_w: f64,
    cr_inner_h: f64,
) -> bool {
    let mut cell_x = (ex as f64) * grid_step - off_x;
    let mut cell_y = (ey as f64) * grid_step - off_y;
    if rotated {
        let lx = cell_x * cos_r + cell_y * sin_r;
        let ly = -cell_x * sin_r + cell_y * cos_r;
        cell_x = lx;
        cell_y = ly;
    }
    let abs_x = cell_x.abs();
    let abs_y = cell_y.abs();
    let eff_margin_sq = if abs_x > inner_half_w && abs_y > inner_half_h {
        buffered_margin_sq
    } else {
        margin_sq
    };
    let dist_sq = if corner_radius > 0.0 && abs_x > cr_inner_w && abs_y > cr_inner_h {
        let dxc = abs_x - cr_inner_w;
        let dyc = abs_y - cr_inner_h;
        let dist = (dxc * dxc + dyc * dyc).sqrt() - corner_radius;
        if dist > 0.0 {
            dist * dist
        } else {
            0.0
        }
    } else {
        let closest_x = cell_x.min(half_width).max(-half_width);
        let closest_y = cell_y.min(half_height).max(-half_height);
        let dx = cell_x - closest_x;
        let dy = cell_y - closest_y;
        dx * dx + dy * dy
    };
    dist_sq < eff_margin_sq
}

#[allow(clippy::too_many_arguments)]
fn pad_blocked_validate(
    half_width: f64,
    half_height: f64,
    margin: f64,
    grid_step: f64,
    corner_radius: f64,
    corner_buffer: f64,
    off_x: f64,
    off_y: f64,
    cos_r: f64,
    sin_r: f64,
    expand_x: i64,
    expand_y: i64,
) -> bool {
    if !(half_width.is_finite()
        && half_height.is_finite()
        && margin.is_finite()
        && grid_step.is_finite()
        && grid_step > 0.0
        && corner_radius.is_finite()
        && corner_buffer.is_finite()
        && off_x.is_finite()
        && off_y.is_finite()
        && cos_r.is_finite()
        && sin_r.is_finite())
    {
        return false;
    }
    // Codex L2: avoid f64 overflow inside Rust (fall back to NumPy which honors np.errstate).
    if half_width.abs() > 1e150
        || half_height.abs() > 1e150
        || margin.abs() > 1e150
        || corner_radius.abs() > 1e150
        || corner_buffer.abs() > 1e150
        || grid_step > 1e150
        || off_x.abs() > 1e150
        || off_y.abs() > 1e150
    {
        return false;
    }
    if expand_x < 0 || expand_y < 0 || expand_x > 100_000 || expand_y > 100_000 {
        return false;
    }
    let cells = (2 * expand_x + 1).saturating_mul(2 * expand_y + 1);
    cells <= 20_000_000
}

/// Exact Rust port of `routing_utils.pad_blocked_cells_array` relative offsets
/// `(N, 2)` int32 `(ex, ey)` in exact `(ex outer, ey inner)` order.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn pad_blocked_offsets_rs<'py>(
    py: Python<'py>,
    half_width: f64,
    half_height: f64,
    margin: f64,
    grid_step: f64,
    corner_radius: f64,
    corner_buffer: f64,
    off_x: f64,
    off_y: f64,
    rotated: bool,
    cos_r: f64,
    sin_r: f64,
    expand_x: i64,
    expand_y: i64,
) -> PyResult<Option<Bound<'py, PyArray2<i32>>>> {
    if !pad_blocked_validate(
        half_width, half_height, margin, grid_step, corner_radius, corner_buffer,
        off_x, off_y, cos_r, sin_r, expand_x, expand_y,
    ) {
        return Ok(None);
    }
    let ex_lim = expand_x as i32;
    let ey_lim = expand_y as i32;
    let margin_sq = margin * margin;
    let buffered_margin_sq = (margin + corner_buffer) * (margin + corner_buffer);
    let corner_threshold = if corner_radius == 0.0 { grid_step / 2.0 } else { 0.0 };
    let inner_half_w = half_width - corner_radius - corner_threshold;
    let inner_half_h = half_height - corner_radius - corner_threshold;
    let cr_inner_w = half_width - corner_radius;
    let cr_inner_h = half_height - corner_radius;

    let mut out: Vec<i32> = Vec::with_capacity(((2 * expand_x + 1) * (2 * expand_y + 1)).min(4096) as usize * 2);
    for ex in -ex_lim..=ex_lim {
        for ey in -ey_lim..=ey_lim {
            if pad_cell_blocked(
                ex, ey, half_width, half_height, grid_step, corner_radius,
                off_x, off_y, rotated, cos_r, sin_r,
                inner_half_w, inner_half_h, margin_sq, buffered_margin_sq,
                cr_inner_w, cr_inner_h,
            ) {
                out.push(ex);
                out.push(ey);
            }
        }
    }
    out.shrink_to_fit();
    let n = out.len() / 2;
    let arr = Array2::from_shape_vec((n, 2), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(Some(arr.into_pyarray(py)))
}

/// Exact Rust vertical-span twin of `pad_blocked_cells_array(0, 0, ...)`:
/// returns `(M, 3)` int32 `(dx, dy_lo, dy_hi)` directly without materializing `(N, 2)` points.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn pad_blocked_spans_rel_rs<'py>(
    py: Python<'py>,
    half_width: f64,
    half_height: f64,
    margin: f64,
    grid_step: f64,
    corner_radius: f64,
    corner_buffer: f64,
    off_x: f64,
    off_y: f64,
    rotated: bool,
    cos_r: f64,
    sin_r: f64,
    expand_x: i64,
    expand_y: i64,
) -> PyResult<Option<Bound<'py, PyArray2<i32>>>> {
    if !pad_blocked_validate(
        half_width, half_height, margin, grid_step, corner_radius, corner_buffer,
        off_x, off_y, cos_r, sin_r, expand_x, expand_y,
    ) {
        return Ok(None);
    }
    let ex_lim = expand_x as i32;
    let ey_lim = expand_y as i32;
    let margin_sq = margin * margin;
    let buffered_margin_sq = (margin + corner_buffer) * (margin + corner_buffer);
    let corner_threshold = if corner_radius == 0.0 { grid_step / 2.0 } else { 0.0 };
    let inner_half_w = half_width - corner_radius - corner_threshold;
    let inner_half_h = half_height - corner_radius - corner_threshold;
    let cr_inner_w = half_width - corner_radius;
    let cr_inner_h = half_height - corner_radius;

    let mut out: Vec<i32> = Vec::with_capacity(((2 * expand_x + 1) as usize) * 3);
    for ex in -ex_lim..=ex_lim {
        let mut in_run = false;
        let mut run_lo = 0i32;
        for ey in -ey_lim..=ey_lim {
            let hit = pad_cell_blocked(
                ex, ey, half_width, half_height, grid_step, corner_radius,
                off_x, off_y, rotated, cos_r, sin_r,
                inner_half_w, inner_half_h, margin_sq, buffered_margin_sq,
                cr_inner_w, cr_inner_h,
            );
            if hit {
                if !in_run {
                    in_run = true;
                    run_lo = ey;
                }
            } else if in_run {
                out.push(ex);
                out.push(run_lo);
                out.push(ey - 1);
                in_run = false;
            }
        }
        if in_run {
            out.push(ex);
            out.push(run_lo);
            out.push(ey_lim);
        }
    }
    out.shrink_to_fit();
    let m = out.len() / 3;
    let arr = Array2::from_shape_vec((m, 3), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(Some(arr.into_pyarray(py)))
}


// ============================================================================
// Wave 63: Exact Rust kernels for via_reduce._build_net_topology
// ============================================================================

/// Wave 63 Codex H2: Exact `hypot(x, y) <= thr` with 16-ULP ambiguity bailout.
/// Returns `None` when `hypot(x, y)` is within 16 ULPs of `thr`, letting the
/// caller fall back to CPython's exact `math.hypot` across all Python versions/libms.
#[inline]
fn hypot_le_exact_or_ambiguous(x: f64, y: f64, thr: f64) -> Option<bool> {
    // Wave 79C: When x == 0 or y == 0, IEEE-754 hypot(x, y) is bit-exact abs(other)
    // with zero rounding error; avoids 35% Python fallbacks on grid-aligned segments.
    if !thr.is_finite() {
        return None;
    }
    if x == 0.0 {
        return if y.is_finite() { Some(y.abs() <= thr) } else { None };
    }
    if y == 0.0 {
        return if x.is_finite() { Some(x.abs() <= thr) } else { None };
    }
    let d = x.hypot(y);
    if !d.is_finite() {
        return None;
    }
    let eps = 16.0 * f64::EPSILON * thr.abs().max(d).max(1.0);
    if (d - thr).abs() <= eps {
        None
    } else {
        Some(d <= thr)
    }
}

#[inline]
fn seg_seg_intersection_t_rs(
    ax: f64, ay: f64, bx: f64, by: f64,
    cx: f64, cy: f64, dx: f64, dy: f64,
) -> Option<(f64, f64)> {
    let rx = bx - ax;
    let ry = by - ay;
    let sx = dx - cx;
    let sy = dy - cy;
    let denom = rx * sy - ry * sx;
    if denom.abs() < 1e-12 {
        return None;
    }
    let qpx = cx - ax;
    let qpy = cy - ay;
    let t = (qpx * sy - qpy * sx) / denom;
    let u = (qpx * ry - qpy * rx) / denom;
    if (-1e-6..=1.0 + 1e-6).contains(&t) && (-1e-6..=1.0 + 1e-6).contains(&u) {
        Some((t.clamp(0.0, 1.0), u.clamp(0.0, 1.0)))
    } else {
        None
    }
}

/// Exact Rust port of `via_reduce._build_net_topology` same-layer segment T-junction,
/// crossing, and via split detection. Returns `None` on non-finite or oversized inputs
/// so the caller falls back cleanly to Python.
#[pyfunction]
pub fn topology_split_layer_segs_rs(
    segs: Vec<(f64, f64, f64, f64, f64)>,
    vias: Vec<(f64, f64, f64)>,
    tol: f64,
) -> Option<Vec<Vec<f64>>> {
    if !tol.is_finite() || segs.len() > 200_000 || vias.len() > 200_000 {
        return None;
    }
    let n = segs.len();
    const SPLIT_CELL: f64 = 3.0;
    const INV_SPLIT_CELL: f64 = 1.0 / SPLIT_CELL;
    const MAX_BUCKET_CELLS: i64 = 2_000_000;

    let mut seg_geom: Vec<(f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)> =
        Vec::with_capacity(n);
    let mut seg_buckets: FxHashMap<(i64, i64), Vec<usize>> = FxHashMap::default();
    let mut total_cell_inserts: i64 = 0;

    for (i, &(sx0, sy0, sx1, sy1, hi)) in segs.iter().enumerate() {
        if !(sx0.is_finite() && sy0.is_finite() && sx1.is_finite() && sy1.is_finite() && hi.is_finite()) {
            return None;
        }
        let dxi = sx1 - sx0;
        let dyi = sy1 - sy0;
        let l2i = dxi * dxi + dyi * dyi;
        let minx = if sx0 <= sx1 { sx0 } else { sx1 };
        let maxx = if sx0 <= sx1 { sx1 } else { sx0 };
        let miny = if sy0 <= sy1 { sy0 } else { sy1 };
        let maxy = if sy0 <= sy1 { sy1 } else { sy0 };
        seg_geom.push((sx0, sy0, sx1, sy1, dxi, dyi, l2i, hi, minx, maxx, miny, maxy));
        if l2i >= 1e-12 {
            let exp = hi + tol;
            let gx0f = ((minx - exp) * INV_SPLIT_CELL).floor();
            let gx1f = ((maxx + exp) * INV_SPLIT_CELL).floor();
            let gy0f = ((miny - exp) * INV_SPLIT_CELL).floor();
            let gy1f = ((maxy + exp) * INV_SPLIT_CELL).floor();
            if !(gx0f.is_finite() && gx1f.is_finite() && gy0f.is_finite() && gy1f.is_finite())
                || gx0f.abs() > 1e12 || gx1f.abs() > 1e12 || gy0f.abs() > 1e12 || gy1f.abs() > 1e12
            {
                return None;
            }
            let gx0 = gx0f as i64;
            let gx1 = gx1f as i64;
            let gy0 = gy0f as i64;
            let gy1 = gy1f as i64;
            let span_x = gx1.saturating_sub(gx0).saturating_add(1).max(0);
            let span_y = gy1.saturating_sub(gy0).saturating_add(1).max(0);
            total_cell_inserts = total_cell_inserts.saturating_add(span_x.saturating_mul(span_y));
            if total_cell_inserts > MAX_BUCKET_CELLS {
                return None;
            }
            for gx in gx0..=gx1 {
                for gy in gy0..=gy1 {
                    seg_buckets.entry((gx, gy)).or_default().push(i);
                }
            }
        }
    }

    // Codex M3: incremental hash-set deduplication + bounded pair work budget
    const MAX_PAIR_PROBES: usize = 2_000_000;
    const MAX_UNIQUE_PAIRS: usize = 1_000_000;
    let mut cand_set: FxHashSet<(usize, usize)> = FxHashSet::default();
    let mut pair_probes: usize = 0;
    for bucket in seg_buckets.values() {
        let nb = bucket.len();
        if nb < 2 {
            continue;
        }
        let bucket_pairs = nb.saturating_mul(nb - 1) / 2;
        pair_probes = pair_probes.saturating_add(bucket_pairs);
        if pair_probes > MAX_PAIR_PROBES {
            return None;
        }
        for bi in 0..nb {
            let ii = bucket[bi];
            for bj in (bi + 1)..nb {
                let jj = bucket[bj];
                if ii < jj {
                    cand_set.insert((ii, jj));
                } else if jj < ii {
                    cand_set.insert((jj, ii));
                }
            }
        }
        if cand_set.len() > MAX_UNIQUE_PAIRS {
            return None;
        }
    }
    let mut cand_pairs: Vec<(usize, usize)> = cand_set.into_iter().collect();
    cand_pairs.sort_unstable();

    let mut splits: Vec<Vec<f64>> = (0..n).map(|_| vec![0.0, 1.0]).collect();

    for (i, j) in cand_pairs {
        let (sx0, sy0, sx1, sy1, dxi, dyi, l2i, hi, minxi, maxxi, minyi, maxyi) = seg_geom[i];
        let (tx0, ty0, tx1, ty1, dxj, dyj, l2j, hj, minxj, maxxj, minyj, maxyj) = seg_geom[j];
        let pad_m = hi + hj + tol;
        if maxxi + pad_m < minxj || maxxj + pad_m < minxi || maxyi + pad_m < minyj || maxyj + pad_m < minyi {
            continue;
        }
        let thr_i = if tol >= hi + 0.02 { tol } else { hi + 0.02 };
        for (px, py) in [(tx0, ty0), (tx1, ty1)] {
            let t = ((px - sx0) * dxi + (py - sy0) * dyi) / l2i;
            if t > 1e-4 && t < 1.0 - 1e-4 {
                let rx = px - (sx0 + t * dxi);
                let ry = py - (sy0 + t * dyi);
                if hypot_le_exact_or_ambiguous(rx, ry, thr_i)? {
                    splits[i].push(t);
                }
            }
        }
        let thr_j = if tol >= hj + 0.02 { tol } else { hj + 0.02 };
        for (px, py) in [(sx0, sy0), (sx1, sy1)] {
            let u = ((px - tx0) * dxj + (py - ty0) * dyj) / l2j;
            if u > 1e-4 && u < 1.0 - 1e-4 {
                let rx = px - (tx0 + u * dxj);
                let ry = py - (ty0 + u * dyj);
                if hypot_le_exact_or_ambiguous(rx, ry, thr_j)? {
                    splits[j].push(u);
                }
            }
        }
        if let Some((ti, uj)) = seg_seg_intersection_t_rs(sx0, sy0, sx1, sy1, tx0, ty0, tx1, ty1) {
            if ti > 1e-4 && ti < 1.0 - 1e-4 {
                splits[i].push(ti);
            }
            if uj > 1e-4 && uj < 1.0 - 1e-4 {
                splits[j].push(uj);
            }
        }
    }

    let mut seen_stamp: Vec<u32> = vec![0u32; n];
    let mut cur_stamp: u32 = 0;
    for &(vx, vy, vr) in &vias {
        if !(vx.is_finite() && vy.is_finite() && vr.is_finite()) {
            return None;
        }
        let q = vr + tol + 0.05;
        let gx0f = ((vx - q) * INV_SPLIT_CELL).floor();
        let gx1f = ((vx + q) * INV_SPLIT_CELL).floor();
        let gy0f = ((vy - q) * INV_SPLIT_CELL).floor();
        let gy1f = ((vy + q) * INV_SPLIT_CELL).floor();
        if !(gx0f.is_finite() && gx1f.is_finite() && gy0f.is_finite() && gy1f.is_finite())
            || gx0f.abs() > 1e12 || gx1f.abs() > 1e12 || gy0f.abs() > 1e12 || gy1f.abs() > 1e12
        {
            return None;
        }
        let gx0 = gx0f as i64;
        let gx1 = gx1f as i64;
        let gy0 = gy0f as i64;
        let gy1 = gy1f as i64;
        let span_x = gx1.saturating_sub(gx0).saturating_add(1).max(0);
        let span_y = gy1.saturating_sub(gy0).saturating_add(1).max(0);
        if span_x.saturating_mul(span_y) > 100_000 {
            return None;
        }
        cur_stamp = cur_stamp.wrapping_add(1);
        if cur_stamp == 0 {
            seen_stamp.fill(0);
            cur_stamp = 1;
        }
        for gx in gx0..=gx1 {
            for gy in gy0..=gy1 {
                if let Some(bkt) = seg_buckets.get(&(gx, gy)) {
                    for &i in bkt {
                        if seen_stamp[i] == cur_stamp {
                            continue;
                        }
                        seen_stamp[i] = cur_stamp;
                        let (sx0, sy0, _sx1, _sy1, dxi, dyi, l2i, hi, minxi, maxxi, minyi, maxyi) = seg_geom[i];
                        let r = vr + hi + tol;
                        if vx < minxi - r || vx > maxxi + r || vy < minyi - r || vy > maxyi + r {
                            continue;
                        }
                        let t = ((vx - sx0) * dxi + (vy - sy0) * dyi) / l2i;
                        if t > 1e-4 && t < 1.0 - 1e-4 {
                            let rx = vx - (sx0 + t * dxi);
                            let ry = vy - (sy0 + t * dyi);
                            if hypot_le_exact_or_ambiguous(rx, ry, r)? {
                                splits[i].push(t);
                            }
                        }
                    }
                }
            }
        }
    }

    Some(splits)
}

/// Exact Rust port of `via_reduce._build_net_topology` Pass 2a + Pass 2b endpoint
/// clustering (including immutable Pass-2a `exact_adj` and 32-pop LIFO DFS
/// `_close_in_exact_graph`). Returns final DSU root representative for each endpoint,
/// or `None` on non-finite/oversized inputs for Python fallback.
#[pyfunction]
pub fn topology_cluster_endpoints_rs(
    ep_x: Vec<f64>,
    ep_y: Vec<f64>,
    ep_layer: Vec<i32>,
    ep_hw: Vec<f64>,
    sub_len: Vec<f64>,
    tol: f64,
) -> Option<Vec<usize>> {
    let n_ep = ep_x.len();
    if n_ep != ep_y.len() || n_ep != ep_layer.len() || n_ep != ep_hw.len()
        || (n_ep & 1) != 0 || sub_len.len() != (n_ep >> 1)
        || !tol.is_finite() || n_ep > 400_000
    {
        return None;
    }
    let mut max_hw = 0.1f64;
    for i in 0..n_ep {
        if !(ep_x[i].is_finite() && ep_y[i].is_finite() && ep_hw[i].is_finite()) {
            return None;
        }
        if ep_hw[i] > max_hw {
            max_hw = ep_hw[i];
        }
    }
    for &sl in &sub_len {
        if !sl.is_finite() {
            return None;
        }
    }

    let cell = (tol * 2.0).max(max_hw * 2.0 + tol).max(0.25);
    if !cell.is_finite() || cell <= 0.0 {
        return None;
    }
    let inv_cell = 1.0 / cell;

    let mut ep_par: Vec<usize> = (0..n_ep).collect();
    #[inline]
    fn ep_find(par: &mut [usize], mut x: usize) -> usize {
        while par[x] != x {
            par[x] = par[par[x]];
            x = par[x];
        }
        x
    }
    #[inline]
    fn ep_union(par: &mut [usize], a: usize, b: usize) {
        let ra = ep_find(par, a);
        let rb = ep_find(par, b);
        if ra != rb {
            par[ra] = rb;
        }
    }

    let mut buckets: FxHashMap<(i32, i64, i64), Vec<usize>> = FxHashMap::default();
    let mut bx_arr: Vec<i64> = Vec::with_capacity(n_ep);
    let mut by_arr: Vec<i64> = Vec::with_capacity(n_ep);
    for idx in 0..n_ep {
        let bxf = (ep_x[idx] * inv_cell).floor();
        let byf = (ep_y[idx] * inv_cell).floor();
        if !(bxf.is_finite() && byf.is_finite()) || bxf.abs() > 1e12 || byf.abs() > 1e12 {
            return None;
        }
        let bx = bxf as i64;
        let by = byf as i64;
        bx_arr.push(bx);
        by_arr.push(by);
        buckets.entry((ep_layer[idx], bx, by)).or_default().push(idx);
    }

    for idx in 0..n_ep {
        let seg_i = idx >> 1;
        let px = ep_x[idx];
        let py = ep_y[idx];
        let pl = ep_layer[idx];
        let bx = bx_arr[idx];
        let by = by_arr[idx];
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bkt) = buckets.get(&(pl, bx + dx, by + dy)) {
                    for &j in bkt {
                        if j <= idx || (j >> 1) == seg_i {
                            continue;
                        }
                        if hypot_le_exact_or_ambiguous(px - ep_x[j], py - ep_y[j], tol)? {
                            let ra = ep_find(&mut ep_par, idx);
                            let rb = ep_find(&mut ep_par, j);
                            if ra == rb {
                                continue;
                            }
                            if ep_find(&mut ep_par, idx ^ 1) == rb || ep_find(&mut ep_par, j ^ 1) == ra {
                                continue;
                            }
                            ep_union(&mut ep_par, ra, rb);
                        }
                    }
                }
            }
        }
    }

    let mut p2a_rep: Vec<usize> = Vec::with_capacity(n_ep);
    for k in 0..n_ep {
        p2a_rep.push(ep_find(&mut ep_par, k));
    }
    let mut exact_adj: FxHashMap<usize, Vec<(usize, f64)>> = FxHashMap::default();
    for (si, &slen) in sub_len.iter().enumerate() {
        let u = p2a_rep[si << 1];
        let v = p2a_rep[(si << 1) | 1];
        if u != v {
            exact_adj.entry(u).or_default().push((v, slen));
            exact_adj.entry(v).or_default().push((u, slen));
        }
    }

    let close_in_exact_graph = |u0: usize, v0: usize, max_path_len: f64| -> bool {
        if u0 == v0 {
            return true;
        }
        if !exact_adj.contains_key(&u0) || !exact_adj.contains_key(&v0) {
            return false;
        }
        let mut best_d: FxHashMap<usize, f64> = FxHashMap::default();
        best_d.insert(u0, 0.0);
        let mut stack: Vec<(f64, usize)> = vec![(0.0, u0)];
        let mut pops = 0usize;
        while let Some((d_cur, cur)) = stack.pop() {
            if pops >= 32 {
                break;
            }
            pops += 1;
            let best_cur = best_d.get(&cur).copied().unwrap_or(1e18);
            if d_cur > best_cur + 1e-9 {
                continue;
            }
            if let Some(nbs) = exact_adj.get(&cur) {
                for &(nb, w_e) in nbs {
                    let nd = d_cur + w_e;
                    if nd > max_path_len + 1e-6 {
                        continue;
                    }
                    if nb == v0 {
                        return true;
                    }
                    let best_nb = best_d.get(&nb).copied().unwrap_or(1e18);
                    if nd + 1e-6 < best_nb {
                        best_d.insert(nb, nd);
                        stack.push((nd, nb));
                    }
                }
            }
        }
        false
    };

    for idx in 0..n_ep {
        let seg_i = idx >> 1;
        let px = ep_x[idx];
        let py = ep_y[idx];
        let pl = ep_layer[idx];
        let hwi = ep_hw[idx];
        let bx = bx_arr[idx];
        let by = by_arr[idx];
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bkt) = buckets.get(&(pl, bx + dx, by + dy)) {
                    for &j in bkt {
                        if j <= idx || (j >> 1) == seg_i {
                            continue;
                        }
                        let touch_r = tol.max(hwi + ep_hw[j]);
                        let dx_ep = px - ep_x[j];
                        let dy_ep = py - ep_y[j];
                        let gt_tol = !hypot_le_exact_or_ambiguous(dx_ep, dy_ep, tol)?;
                        if gt_tol && hypot_le_exact_or_ambiguous(dx_ep, dy_ep, touch_r)? {
                            let ra = ep_find(&mut ep_par, idx);
                            let rb = ep_find(&mut ep_par, j);
                            if ra == rb {
                                continue;
                            }
                            if ep_find(&mut ep_par, idx ^ 1) == rb || ep_find(&mut ep_par, j ^ 1) == ra {
                                continue;
                            }
                            if close_in_exact_graph(p2a_rep[idx], p2a_rep[j], (touch_r * 2.6).max(0.35)) {
                                continue;
                            }
                            ep_union(&mut ep_par, ra, rb);
                        }
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(n_ep);
    for k in 0..n_ep {
        out.push(ep_find(&mut ep_par, k));
    }
    Some(out)
}

#[cfg(test)]
mod wt9_capsule_tests {
    use super::*;

    #[test]
    fn analytical_capsule_spans_matches_bruteforce_1000_cases() {
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_f = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let steps = [0.025, 0.05, 0.1, 0.127];
        for case in 0..1000 {
            let x1 = (next_f() - 0.5) * 40.0;
            let y1 = (next_f() - 0.5) * 40.0;
            let (x2, y2) = match case % 5 {
                0 => (x1, y1), // degenerate point
                1 => (x1 + (next_f() - 0.5) * 8.0, y1), // horizontal
                2 => (x1, y1 + (next_f() - 0.5) * 8.0), // vertical
                3 => {
                    let d = (next_f() - 0.5) * 6.0;
                    (x1 + d, y1 + d) // 45 deg
                }
                _ => (x1 + (next_f() - 0.5) * 6.0, y1 + (next_f() - 0.5) * 6.0),
            };
            let margin = 0.05 + next_f() * 0.45;
            let step = steps[case % steps.len()];
            let tie_eps = 1e-6;
            let b = capsule_box(x1, y1, x2, y2, margin, step, tie_eps).unwrap();
            let mut ref_spans: Vec<[i32; 3]> = Vec::new();
            if !b.empty {
                for gx in b.gx_min..=b.gx_max {
                    let cx = (gx as f64) * step;
                    let mut found = false;
                    let mut lo = 0i64;
                    let mut hi = 0i64;
                    for gy in b.gy_min..=b.gy_max {
                        if capsule_contains(&b, x1, y1, cx, (gy as f64) * step) {
                            if !found { lo = gy; found = true; }
                            hi = gy;
                        }
                    }
                    if found {
                        ref_spans.push([gx as i32, lo as i32, hi as i32]);
                    }
                }
            }
            let mut got_spans: Vec<[i32; 3]> = Vec::new();
            for_each_capsule_span(x1, y1, x2, y2, margin, step, tie_eps, |gx, lo, hi| {
                got_spans.push([gx, lo, hi]);
            }).unwrap();
            assert_eq!(got_spans, ref_spans, "mismatch on case {}", case);
        }
    }

    #[test]
    fn analytical_capsule_spans_codex_steep_and_tie_eps_witnesses() {
        let cases = [
            // Steep near-vertical crossing x=0 with abs_dx = 8e-13 <= 1e-12
            (-4e-13_f64, -1.0_f64, 4e-13_f64, 1.0_f64, 1e-13_f64, 1.0_f64, 0.0_f64),
            // tie_eps > margin (negative m_eff -> positive m_eff_sq)
            (0.0, 0.0, 1.0, 0.0, 0.05, 0.1, 0.25),
            (0.0, 0.0, 0.0, 2.0, 0.0, 0.1, 0.15),
            // Steep tiny-dx diagonal just above 1e-9 and just below 1e-9
            (-5e-10, -2.0, 5e-10, 2.0, 0.05, 0.1, 1e-9),
            (-2e-9, -2.0, 2e-9, 2.0, 0.05, 0.1, 1e-9),
            // Sub-ULP margin where interior FP noise can punch a hole
            (0.0, 0.0, 0.0, 100.0, 1e-16, 1.0, 0.0),
            (0.0, 0.0, 10.0, 10.0, 1e-15, 0.1, 0.0),
            // Grazing vertical column 1 ULP below margin (Codex #343 witness)
            ((2.0_f64.powi(-31)) - f64::from_bits((2.0_f64.powi(-31)).to_bits() - 1) * 0.0 + (2.0_f64.powi(-31) - 1e-24), 0.0, (2.0_f64.powi(-31) - 1e-24), 4.0, 2.0_f64.powi(-31), 0.0625, 0.0),
            (0.0, 0.0, 0.0, 10.0, 1.0_f64 + 1e-14, 0.1, 0.0),
        ];
        for &(x1, y1, x2, y2, margin, grid_step, tie_eps) in &cases {
            let b = capsule_box(x1, y1, x2, y2, margin, grid_step, tie_eps).unwrap();
            let mut brute: Vec<(i32, i32)> = Vec::new();
            for gx in b.gx_min..=b.gx_max {
                let cx = (gx as f64) * grid_step;
                for gy in b.gy_min..=b.gy_max {
                    let cy = (gy as f64) * grid_step;
                    if capsule_contains(&b, x1, y1, cx, cy) {
                        brute.push((gx as i32, gy as i32));
                    }
                }
            }
            let mut fast: Vec<(i32, i32)> = Vec::new();
            for_each_capsule_span(x1, y1, x2, y2, margin, grid_step, tie_eps, |gx, lo, hi| {
                for gy in lo..=hi {
                    fast.push((gx, gy));
                }
            })
            .unwrap();
            assert_eq!(
                fast, brute,
                "mismatch for case ({x1}, {y1})->({x2}, {y2}), m={margin}, step={grid_step}, eps={tie_eps}"
            );
        }
    }

    #[test]
    fn count_crossings_matches_bruteforce_fuzz() {
        let mut seed: u64 = 0xCAFE_BABE_1234_5678;
        let mut next_f = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let eps = 0.001_f64;
        for trial in 0..50 {
            let na = (trial % 25) + 1;
            let nb = ((trial * 7) % 30) + 1;
            let mut a = Vec::with_capacity(na * 5);
            let mut b = Vec::with_capacity(nb * 5);
            for _ in 0..na {
                a.push(next_f() * 20.0);
                a.push(next_f() * 20.0);
                a.push(next_f() * 20.0);
                a.push(next_f() * 20.0);
                a.push(((next_f() * 8.0) as usize) as f64);
            }
            for _ in 0..nb {
                b.push(next_f() * 20.0);
                b.push(next_f() * 20.0);
                b.push(next_f() * 20.0);
                b.push(next_f() * 20.0);
                b.push(((next_f() * 8.0) as usize) as f64);
            }
            let weights: Vec<f64> = (0..10).map(|i| 1.0 + 0.5 * (i as f64)).collect();
            let (fc, fw) = count_crossings_impl(&a, na, &b, nb, Some(&weights)).unwrap();
            let mut bc = 0usize;
            let mut bw = 0.0_f64;
            for i in 0..na {
                let (a1x, a1y, a2x, a2y, an) = (a[i*5], a[i*5+1], a[i*5+2], a[i*5+3], a[i*5+4]);
                for j in 0..nb {
                    let (b1x, b1y, b2x, b2y, bn) = (b[j*5], b[j*5+1], b[j*5+2], b[j*5+3], b[j*5+4]);
                    if an == bn { continue; }
                    if ((a1x - b1x).abs() < eps && (a1y - b1y).abs() < eps)
                        || ((a1x - b2x).abs() < eps && (a1y - b2y).abs() < eps)
                        || ((a2x - b1x).abs() < eps && (a2y - b1y).abs() < eps)
                        || ((a2x - b2x).abs() < eps && (a2y - b2y).abs() < eps)
                    {
                        continue;
                    }
                    let inter = (ccw_strict(a1x, a1y, b1x, b1y, b2x, b2y)
                        != ccw_strict(a2x, a2y, b1x, b1y, b2x, b2y))
                        && (ccw_strict(a1x, a1y, a2x, a2y, b1x, b1y)
                            != ccw_strict(a1x, a1y, a2x, a2y, b2x, b2y));
                    if inter {
                        bc += 1;
                        bw += weights[an as usize].max(weights[bn as usize]);
                    }
                }
            }
            assert_eq!(fc, bc, "count mismatch on trial {trial}");
            assert!((fw - bw).abs() < 1e-12, "weight mismatch on trial {trial}: {fw} vs {bw}");
        }
    }

    #[test]
    fn compute_mst_edges_exact_tie_breaking_and_lengths() {
        let sq = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        let edges = compute_mst_edges_impl(&sq, false);
        assert_eq!(edges.len(), 3);
        assert_eq!(edges[0].0, 0);
        assert_eq!(edges[0].1, 1);
        assert!((edges[0].2 - 1.0).abs() < 1e-12);
        let total: f64 = edges.iter().map(|e| e.2).sum();
        assert!((total - 3.0).abs() < 1e-12);

        let m_edges = compute_mst_edges_impl(&[(0.0, 0.0), (1.0, 2.0), (3.0, 2.0)], true);
        assert_eq!(m_edges, vec![(0, 1, 3.0), (1, 2, 2.0)]);
    }

    #[test]
    fn polylabel_radius_matches_exact_shapes() {
        let rect = vec![(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0), (0.0, 0.0)];
        let r = polylabel_radius_impl(&rect, &[], 1e-4);
        assert!((r - 1.0).abs() <= 2e-4, "rect r={r}");

        let lshape = vec![
            (0.0, 0.0), (5.0, 0.0), (5.0, 1.0),
            (1.0, 1.0), (1.0, 5.0), (0.0, 5.0), (0.0, 0.0),
        ];
        let rl = polylabel_radius_impl(&lshape, &[], 1e-4);
        let expected_l = 2.0 - std::f64::consts::SQRT_2; assert!((rl - expected_l).abs() <= 2e-4, "L-shape r={rl}");

        let outer = vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)];
        let hole = vec![(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0), (3.0, 3.0)];
        let rh = polylabel_radius_impl(&outer, &[hole], 1e-4);
        let expected_h = 3.0 * (2.0 - std::f64::consts::SQRT_2); assert!((rh - expected_h).abs() <= 2e-4, "holed square r={rh}");
    }
}



/// Wave 78 (GitHub #56): Cropped in-place rasterizer for thermal isolated-island
/// obstacle/goal masks. Pre-validates every obstacle before mutating any cell (Codex M8),
/// uses pre-squared thresholds for bit-exact `r ** 2` parity (Codex M6), clamps float
/// grid bounds before integer conversion (Codex M4), and rejects subnormal steps (Codex L3).
pub fn stamp_thermal_box_obstacles_impl(
    data: &mut [u8],
    n: usize,
    gx: f64,
    gy: f64,
    step: f64,
    half_n: usize,
    segs: &[(f64, f64, f64, f64, f64, f64)],
    circles: &[(f64, f64, f64, f64)],
    strict_lt: bool,
) -> Result<bool, &'static str> {
    if !gx.is_finite() || !gy.is_finite() || !step.is_finite() || step < 1e-12 {
        return Err("non-finite or subnormal grid parameters");
    }
    let expected_n = half_n
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or("half_n overflow")?;
    let expected_len = n.checked_mul(n).ok_or("grid size overflow")?;
    if n != expected_n || data.len() != expected_len {
        return Err("mask shape mismatch");
    }
    // Codex M8: pre-validate ALL inputs before mutating any mask cell
    for &(x0, y0, x1, y1, r_eff, r2) in segs {
        if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()
             && r_eff.is_finite() && r2.is_finite())
        {
            return Err("non-finite segment parameter");
        }
    }
    for &(cx, cy, r_eff, r2) in circles {
        if !(cx.is_finite() && cy.is_finite() && r_eff.is_finite() && r2.is_finite()) {
            return Err("non-finite circle parameter");
        }
    }
    if n == 0 {
        return Ok(false);
    }
    let hn_i = half_n as isize;
    let hn_f = half_n as f64;
    let n_max_f = (n - 1) as f64;
    let mut ax = Vec::with_capacity(n);
    let mut ay = Vec::with_capacity(n);
    for k in 0..n {
        let d = (k as isize - hn_i) as f64 * step;
        let xv = gx + d;
        let yv = gy + d;
        if !(xv.is_finite() && yv.is_finite()) {
            return Err("non-finite grid coordinate");
        }
        ax.push(xv);
        ay.push(yv);
    }
    let x_lo_grid = ax[0] - step;
    let x_hi_grid = ax[n - 1] + step;
    let y_lo_grid = ay[0] - step;
    let y_hi_grid = ay[n - 1] + step;
    let inv_step = 1.0 / step;
    if !inv_step.is_finite() {
        return Err("non-finite inverse step");
    }
    let mut any_new = false;

    for &(x0, y0, x1, y1, r_eff, r2) in segs {
        if r_eff < 0.0 || r2 < 0.0 || (strict_lt && r2 == 0.0) {
            continue;
        }
        let min_x = x0.min(x1) - r_eff;
        let max_x = x0.max(x1) + r_eff;
        let min_y = y0.min(y1) - r_eff;
        let max_y = y0.max(y1) + r_eff;
        if max_x < x_lo_grid || min_x > x_hi_grid || max_y < y_lo_grid || min_y > y_hi_grid {
            continue;
        }
        // Codex M4: clamp float bounds before casting to usize (immune to 1e20 overflow)
        let fi0 = ((min_x - gx) * inv_step).floor() + hn_f - 1.0;
        let fi1 = ((max_x - gx) * inv_step).ceil() + hn_f + 1.0;
        let fj0 = ((min_y - gy) * inv_step).floor() + hn_f - 1.0;
        let fj1 = ((max_y - gy) * inv_step).ceil() + hn_f + 1.0;
        let i0 = if fi0.is_nan() { 0 } else { fi0.clamp(0.0, n_max_f) as usize };
        let i1 = if fi1.is_nan() { n - 1 } else { fi1.clamp(0.0, n_max_f) as usize };
        let j0 = if fj0.is_nan() { 0 } else { fj0.clamp(0.0, n_max_f) as usize };
        let j1 = if fj1.is_nan() { n - 1 } else { fj1.clamp(0.0, n_max_f) as usize };
        let vx = x1 - x0;
        let vy = y1 - y0;
        let l2 = vx * vx + vy * vy;
        if l2 <= 1e-18 {
            for j in j0..=j1 {
                let dy = ay[j] - y0;
                let dy2 = dy * dy;
                let row = j * n;
                for i in i0..=i1 {
                    if data[row + i] != 0 {
                        continue;
                    }
                    let dx = ax[i] - x0;
                    let d2 = dx * dx + dy2;
                    let hit = if strict_lt { d2 < r2 } else { d2 <= r2 };
                    if hit {
                        data[row + i] = 1;
                        any_new = true;
                    }
                }
            }
        } else {
            for j in j0..=j1 {
                let y = ay[j];
                let dy0 = y - y0;
                let row = j * n;
                for i in i0..=i1 {
                    if data[row + i] != 0 {
                        continue;
                    }
                    let x = ax[i];
                    let mut t = ((x - x0) * vx + dy0 * vy) / l2;
                    if t < 0.0 {
                        t = 0.0;
                    } else if t > 1.0 {
                        t = 1.0;
                    }
                    let ex = x - (x0 + t * vx);
                    let ey = y - (y0 + t * vy);
                    let d2 = ex * ex + ey * ey;
                    let hit = if strict_lt { d2 < r2 } else { d2 <= r2 };
                    if hit {
                        data[row + i] = 1;
                        any_new = true;
                    }
                }
            }
        }
    }

    for &(cx, cy, r_eff, r2) in circles {
        if r_eff < 0.0 || r2 < 0.0 || (strict_lt && r2 == 0.0) {
            continue;
        }
        let min_x = cx - r_eff;
        let max_x = cx + r_eff;
        let min_y = cy - r_eff;
        let max_y = cy + r_eff;
        if max_x < x_lo_grid || min_x > x_hi_grid || max_y < y_lo_grid || min_y > y_hi_grid {
            continue;
        }
        let fi0 = ((min_x - gx) * inv_step).floor() + hn_f - 1.0;
        let fi1 = ((max_x - gx) * inv_step).ceil() + hn_f + 1.0;
        let fj0 = ((min_y - gy) * inv_step).floor() + hn_f - 1.0;
        let fj1 = ((max_y - gy) * inv_step).ceil() + hn_f + 1.0;
        let i0 = if fi0.is_nan() { 0 } else { fi0.clamp(0.0, n_max_f) as usize };
        let i1 = if fi1.is_nan() { n - 1 } else { fi1.clamp(0.0, n_max_f) as usize };
        let j0 = if fj0.is_nan() { 0 } else { fj0.clamp(0.0, n_max_f) as usize };
        let j1 = if fj1.is_nan() { n - 1 } else { fj1.clamp(0.0, n_max_f) as usize };
        for j in j0..=j1 {
            let dy = ay[j] - cy;
            let dy2 = dy * dy;
            let row = j * n;
            for i in i0..=i1 {
                if data[row + i] != 0 {
                    continue;
                }
                let dx = ax[i] - cx;
                let d2 = dx * dx + dy2;
                let hit = if strict_lt { d2 < r2 } else { d2 <= r2 };
                if hit {
                    data[row + i] = 1;
                    any_new = true;
                }
            }
        }
    }

    Ok(any_new)
}

#[pyfunction]
pub fn stamp_thermal_box_obstacles_rs(
    mask: &Bound<'_, PyAny>,
    gx: f64,
    gy: f64,
    step: f64,
    half_n: usize,
    segs: Vec<(f64, f64, f64, f64, f64, f64)>,
    circles: Vec<(f64, f64, f64, f64)>,
    strict_lt: bool,
) -> PyResult<bool> {
    // Codex H1/M5/L1: validate C-contiguity, alignment, writeability, and shape via
    // untyped NumPy flags BEFORE creating any Rust mutable slice (never panics on read-only).
    let untyped = mask
        .downcast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err("mask must be a 2D uint8 numpy array"))?;
    let n = half_n
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| PyValueError::new_err("half_n overflow"))?;
    if untyped.ndim() != 2 || untyped.shape() != [n, n] {
        return Err(PyValueError::new_err("mask must have shape (2*half_n+1, 2*half_n+1)"));
    }
    if !is_strictly_aligned_c::<u8>(untyped) {
        return Err(PyValueError::new_err("mask must be aligned C-contiguous"));
    }
    let flags = unsafe { (*untyped.as_array_ptr()).flags };
    if (flags & NPY_ARRAY_WRITEABLE) == 0 {
        return Err(PyValueError::new_err("mask must be writeable"));
    }
    let typed = mask
        .downcast::<PyArray2<u8>>()
        .map_err(|_| PyValueError::new_err("mask must have dtype uint8"))?;
    let total = n.checked_mul(n).ok_or_else(|| PyValueError::new_err("grid size overflow"))?;
    if total == 0 {
        return Ok(false);
    }
    let mut rw = typed
        .try_readwrite()
        .map_err(|_| PyValueError::new_err("mask cannot be borrowed mutably"))?;
    let slice = rw
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("mask must be C-contiguous"))?;
    stamp_thermal_box_obstacles_impl(slice, n, gx, gy, step, half_n, &segs, &circles, strict_lt)
        .map_err(PyValueError::new_err)
}

/// Wave 78 (GitHub #56): Fast Rust 4-neighbor BFS for `_pad_spokes_on_isolated_island`.
/// Bit-for-bit identical semantics to the Python deque BFS (shared `comp_id_grid`,
/// early join to previously-escaped component, `goal` hit, boundary escape with
/// optional `fm_grid_comp` + `_bc == 0` 8-neighbor fine-region check).
pub fn thermal_island_bfs_impl(
    n: usize,
    blocked: &[u8],
    foreign_blocked: &[u8],
    goal: &[u8],
    fm_grid_comp: Option<&[i32]>,
    connected_comps: Option<&FxHashSet<i32>>,
    seeds: &[(usize, usize)],
) -> usize {
    let Some(total) = n.checked_mul(n) else {
        return 0;
    };
    if n == 0 || blocked.len() != total || foreign_blocked.len() != total || goal.len() != total {
        return 0;
    }
    if let Some(fm) = fm_grid_comp {
        if fm.len() != total {
            return 0;
        }
    }
    let mut comp_id_grid: Vec<u32> = vec![0; total];
    let mut comp_escaped: Vec<bool> = vec![false]; // 1-indexed
    let mut next_comp: u32 = 1;
    let mut q: VecDeque<(usize, usize)> = VecDeque::new();
    let mut escaped_cnt: usize = 0;

    for &(sj, si) in seeds {
        if sj >= n || si >= n {
            continue;
        }
        let sidx = sj * n + si;
        let existing = comp_id_grid[sidx];
        if existing > 0 {
            if comp_escaped.get(existing as usize).copied().unwrap_or(false) {
                escaped_cnt += 1;
            }
            continue;
        }
        let cid = next_comp;
        next_comp += 1;
        comp_id_grid[sidx] = cid;
        q.clear();
        q.push_back((sj, si));
        let mut escaped = false;

        while let Some((rj, ri)) = q.pop_front() {
            let ridx = rj * n + ri;
            if goal[ridx] != 0 {
                escaped = true;
                break;
            }
            if rj == 0 || rj + 1 == n || ri == 0 || ri + 1 == n {
                match (fm_grid_comp, connected_comps) {
                    (Some(fm), Some(conn)) => {
                        let bc = fm[ridx];
                        if conn.contains(&bc) {
                            escaped = true;
                            break;
                        }
                        if bc == 0 {
                            let mut adj_ok = false;
                            let j_lo = rj.saturating_sub(1);
                            let j_hi = (rj + 1).min(n - 1);
                            let i_lo = ri.saturating_sub(1);
                            let i_hi = (ri + 1).min(n - 1);
                            'adj: for nj in j_lo..=j_hi {
                                let nrow = nj * n;
                                for ni in i_lo..=i_hi {
                                    if nj == rj && ni == ri {
                                        continue;
                                    }
                                    if foreign_blocked[nrow + ni] == 0
                                        && conn.contains(&fm[nrow + ni])
                                    {
                                        adj_ok = true;
                                        break 'adj;
                                    }
                                }
                            }
                            if adj_ok {
                                escaped = true;
                                break;
                            }
                        }
                    }
                    _ => {
                        escaped = true;
                        break;
                    }
                }
            }
            let nbs: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
            for (dj, di) in nbs {
                let nj_i = rj as isize + dj;
                let ni_i = ri as isize + di;
                if nj_i < 0 || nj_i >= n as isize || ni_i < 0 || ni_i >= n as isize {
                    continue;
                }
                let nj = nj_i as usize;
                let ni = ni_i as usize;
                let nidx = nj * n + ni;
                if blocked[nidx] != 0 {
                    continue;
                }
                let ncid = comp_id_grid[nidx];
                if ncid != 0 {
                    if ncid != cid && comp_escaped.get(ncid as usize).copied().unwrap_or(false) {
                        escaped = true;
                        break;
                    }
                    continue;
                }
                comp_id_grid[nidx] = cid;
                q.push_back((nj, ni));
            }
            if escaped {
                break;
            }
        }
        comp_escaped.push(escaped);
        if escaped {
            escaped_cnt += 1;
        }
    }
    escaped_cnt
}

fn as_strict_c_u8_2d<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_n: usize,
) -> PyResult<Option<PyReadonlyArray2<'py, u8>>> {
    let untyped = obj
        .downcast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected 2D uint8 array")))?;
    if untyped.ndim() != 2 || untyped.shape() != [expected_n, expected_n] {
        return Err(PyValueError::new_err(format!("{name}: shape mismatch")));
    }
    if expected_n == 0 {
        return Ok(None);
    }
    if !is_strictly_aligned_c::<u8>(untyped) {
        return Err(PyValueError::new_err(format!("{name}: must be aligned C-contiguous")));
    }
    let typed = obj
        .downcast::<PyArray2<u8>>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected dtype uint8")))?;
    Ok(Some(typed.readonly()))
}

fn as_strict_c_i32_2d<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_n: usize,
) -> PyResult<Option<PyReadonlyArray2<'py, i32>>> {
    let untyped = obj
        .downcast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected 2D int32 array")))?;
    if untyped.ndim() != 2 || untyped.shape() != [expected_n, expected_n] {
        return Err(PyValueError::new_err(format!("{name}: shape mismatch")));
    }
    if expected_n == 0 {
        return Ok(None);
    }
    if !is_strictly_aligned_c::<i32>(untyped) {
        return Err(PyValueError::new_err(format!("{name}: must be strictly aligned C-contiguous")));
    }
    let typed = obj
        .downcast::<PyArray2<i32>>()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected dtype int32")))?;
    Ok(Some(typed.readonly()))
}

#[pyfunction]
#[pyo3(signature = (blocked, foreign_blocked, goal, seeds, fm_grid_comp=None, connected_comps=None))]
pub fn thermal_island_bfs_rs(
    blocked: &Bound<'_, PyAny>,
    foreign_blocked: &Bound<'_, PyAny>,
    goal: &Bound<'_, PyAny>,
    seeds: Vec<(usize, usize)>,
    fm_grid_comp: Option<&Bound<'_, PyAny>>,
    connected_comps: Option<Vec<i32>>,
) -> PyResult<usize> {
    // Codex H1/M5: strictly check pointer alignment + C-contiguity + handle n==0 before slice construction.
    let blk_u = blocked
        .downcast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err("blocked must be a 2D uint8 array"))?;
    let sh = blk_u.shape();
    if sh.len() != 2 || sh[0] != sh[1] {
        return Err(PyValueError::new_err("blocked must be a square 2D uint8 array"));
    }
    let n = sh[0];
    let blk_ro = as_strict_c_u8_2d(blocked, "blocked", n)?;
    let fblk_ro = as_strict_c_u8_2d(foreign_blocked, "foreign_blocked", n)?;
    let goal_ro = as_strict_c_u8_2d(goal, "goal", n)?;
    let fm_ro = match fm_grid_comp {
        Some(obj) => as_strict_c_i32_2d(obj, "fm_grid_comp", n)?,
        None => None,
    };
    if n == 0 {
        return Ok(0);
    }
    let blk_s = blk_ro
        .as_ref()
        .unwrap()
        .as_slice()
        .map_err(|_| PyValueError::new_err("blocked must be C-contiguous"))?;
    let fblk_s = fblk_ro
        .as_ref()
        .unwrap()
        .as_slice()
        .map_err(|_| PyValueError::new_err("foreign_blocked must be C-contiguous"))?;
    let goal_s = goal_ro
        .as_ref()
        .unwrap()
        .as_slice()
        .map_err(|_| PyValueError::new_err("goal must be C-contiguous"))?;
    let fm_s = match fm_ro.as_ref() {
        Some(arr) => Some(
            arr.as_slice()
                .map_err(|_| PyValueError::new_err("fm_grid_comp must be C-contiguous"))?,
        ),
        None => None,
    };
    let conn_set: Option<FxHashSet<i32>> = connected_comps.map(|v| v.into_iter().collect());
    Ok(thermal_island_bfs_impl(
        n,
        blk_s,
        fblk_s,
        goal_s,
        fm_s,
        conn_set.as_ref(),
        &seeds,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_capsule_cells(
        x1: f64, y1: f64, x2: f64, y2: f64,
        margin: f64, grid_step: f64, tie_eps: f64,
        clip_box: Option<(i32, i32, i32, i32)>,
    ) -> Vec<(i32, i32)> {
        let b = capsule_box(x1, y1, x2, y2, margin, grid_step, tie_eps).unwrap();
        if b.empty || !(b.m_eff_sq > 0.0) {
            return Vec::new();
        }
        let (xlo, xhi, ylo, yhi) = match clip_box {
            Some((cx0, cy0, cx1, cy1)) => {
                if cx0 > cx1 || cy0 > cy1 { return Vec::new(); }
                (b.gx_min.max(cx0 as i64), b.gx_max.min(cx1 as i64),
                 b.gy_min.max(cy0 as i64), b.gy_max.min(cy1 as i64))
            }
            None => (b.gx_min, b.gx_max, b.gy_min, b.gy_max),
        };
        let mut out = Vec::new();
        for gx in xlo..=xhi {
            let cx = (gx as f64) * grid_step;
            for gy in ylo..=yhi {
                let cy = (gy as f64) * grid_step;
                if capsule_contains(&b, x1, y1, cx, cy) {
                    out.push((gx as i32, gy as i32));
                }
            }
        }
        out
    }

    #[test]
    fn wave44_capsule_spans_fast_vs_bruteforce_parity() {
        let cases: &[(f64, f64, f64, f64, f64, f64, f64)] = &[
            // Horizontal (positive, negative, fractional, exact-grid)
            (10.0, 20.0, 25.0, 20.0, 0.45, 0.05, 1e-6),
            (-12.345, -4.567, 8.912, -4.567, 0.3125, 0.05, 1e-6),
            (100.0, -0.0, 108.5, -0.0, 0.50, 0.1, 1e-6),
            // Vertical (exact, negative, grazing, large)
            (15.0, 5.0, 15.0, 18.0, 0.45, 0.05, 1e-6),
            (15.0, 18.0, 15.0, 5.0, 0.45, 0.05, 1e-6),
            (10.0, -5.0, 10.0, 5.0, 0.25 + 1e-6, 0.05, 1e-6), // exact tie at dx=0.25!
            (10.0, -5.0, 10.0, 5.0, 0.25 + 1e-6 + 1e-13, 0.05, 1e-6), // sub-ULP vertical grazing!
            // Zero-length / point
            (3.123, -7.456, 3.123, -7.456, 0.42, 0.05, 1e-6),
            (0.0, 0.0, 0.0, 0.0, 0.20, 0.05, 1e-6),
            // 45-degree and arbitrary diagonal
            (0.0, 0.0, 8.0, 8.0, 0.48, 0.05, 1e-6),
            (-3.2, 7.1, 4.9, -2.3, 0.53, 0.05, 1e-6),
            // Steep near-vertical (dx << dy)
            (10.0, 0.0, 10.0 + 1e-4, 6.0, 0.40, 0.05, 1e-6),
            (10.0, 0.0, 10.0 + 1e-10, 6.0, 0.40, 0.05, 1e-6),
            (10.0, 0.0, 10.0 + 2e-5, 5.0, 0.25 + 1e-6 + 1e-12, 0.05, 1e-6),
            // Shallow near-horizontal (dy << dx)
            (0.0, 10.0, 6.0, 10.0 + 1e-5, 0.40, 0.05, 1e-6),
            // tie_eps > margin (negative m_eff -> positive m_eff_sq)
            (1.0, 1.0, 4.0, 3.0, 0.0, 0.05, 0.12),
            // Codex Wave 44 F2: ill-conditioned high-coord steep grazing (normal + tie_eps > margin)
            (10000000.25, 0.0, 10000000.250000002, 6.0, 0.250000000001, 1.0, 0.0),
            (10000000.25, 0.0, 10000000.250000002, 8.0, 0.250000000001, 1.0, 0.0),
            (100.0, 0.0, 100.49, 500.0, 0.2, 0.025, 1e-6),
            (10000000.25, 0.0, 10000000.250000002, 6.0, 0.0, 1.0, 0.250000000001),
            (0.25, 0.25, 0.25, 0.25, 0.0, 1.0, 1.0),
            // Sub-cell tiny margin
            (1.02, 2.03, 3.07, 2.03, 0.03, 0.05, 1e-6),
            (1.02, 2.03, 1.02, 4.07, 0.03, 0.05, 1e-6),
        ];
        for &(x1, y1, x2, y2, margin, step, teps) in cases {
            let b = capsule_box(x1, y1, x2, y2, margin, step, teps).unwrap();
            let mid_x = ((b.gx_min + b.gx_max) / 2) as i32;
            let mid_y = ((b.gy_min + b.gy_max) / 2) as i32;
            let clips = [
                None,
                Some((mid_x - 3, mid_y - 3, mid_x + 4, mid_y + 4)),
                Some((mid_x, mid_y, mid_x, mid_y)),
                Some((mid_x + 2, mid_y - 100, mid_x + 50, mid_y + 1)),
                Some((b.gx_max as i32 + 5, b.gy_max as i32 + 5, b.gx_max as i32 + 10, b.gy_max as i32 + 10)),
            ];
            for clip in clips {
                let expected = brute_force_capsule_cells(x1, y1, x2, y2, margin, step, teps, clip);
                let mut got = Vec::new();
                for_each_capsule_span_clipped(x1, y1, x2, y2, margin, step, teps, clip, |gx, lo, hi| {
                    assert!(lo <= hi, "inverted span");
                    for gy in lo..=hi {
                        got.push((gx, gy));
                    }
                }).unwrap();
                assert_eq!(
                    got, expected,
                    "capsule parity mismatch for ({x1},{y1})-({x2},{y2}) m={margin} step={step} teps={teps} clip={clip:?}"
                );
            }
        }
    }

    #[test]
    fn wave78_stamp_thermal_box_and_bfs_parity() {
        let half_n = 20usize;
        let n = 2 * half_n + 1;
        let step = 0.05;
        let gx = 10.0;
        let gy = 20.0;
        let mut mask = vec![0u8; n * n];
        // Stamp a vertical wall segment at x=10.25 from y=19.0..21.0 with r=0.10
        let changed1 = stamp_thermal_box_obstacles_impl(
            &mut mask, n, gx, gy, step, half_n,
            &[(10.25, 19.0, 10.25, 21.0, 0.10, 0.10 * 0.10)],
            &[(9.6, 20.0, 0.15, 0.15 * 0.15)],
            true,
        ).unwrap();
        assert!(changed1);
        // Re-stamping identical obstacles must report any_new == false
        let changed2 = stamp_thermal_box_obstacles_impl(
            &mut mask, n, gx, gy, step, half_n,
            &[(10.25, 19.0, 10.25, 21.0, 0.10, 0.10 * 0.10)],
            &[(9.6, 20.0, 0.15, 0.15 * 0.15)],
            true,
        ).unwrap();
        // Codex M4: extreme finite coord 1e20 must not overflow or drop cells
        let mut mask_big = vec![0u8; 9];
        let ch_big = stamp_thermal_box_obstacles_impl(
            &mut mask_big, 3, 0.0, 0.0, 1.0, 1,
            &[(0.0, 0.0, 1e20, 0.0, 0.1, 0.01)],
            &[],
            true,
        ).unwrap();
        assert!(ch_big && mask_big[1 * 3 + 1] == 1 && mask_big[1 * 3 + 2] == 1);
        // Codex M8: non-finite second obstacle must NOT partially mutate mask
        let mut mask_m8 = vec![0u8; 9];
        let err_m8 = stamp_thermal_box_obstacles_impl(
            &mut mask_m8, 3, 0.0, 0.0, 1.0, 1,
            &[(0.0, 0.0, 1.0, 0.0, 0.2, 0.04), (0.0, 0.0, f64::NAN, 1.0, 0.2, 0.04)],
            &[],
            true,
        );
        assert!(err_m8.is_err());
        assert!(mask_m8.iter().all(|&b| b == 0));
        assert!(!changed2);
        // Verify exact match against brute-force scan
        let mut brute = vec![0u8; n * n];
        for j in 0..n {
            let y = gy + (j as isize - half_n as isize) as f64 * step;
            for i in 0..n {
                let x = gx + (i as isize - half_n as isize) as f64 * step;
                let dy_c = y - 20.0;
                let dx_c = x - 9.6;
                let hit_c = dx_c * dx_c + dy_c * dy_c < 0.15 * 0.15;
                let vy = 2.0;
                let t = ((y - 19.0) * vy / 4.0).clamp(0.0, 1.0);
                let ex = x - 10.25;
                let ey = y - (19.0 + t * vy);
                let hit_s = ex * ex + ey * ey < 0.10 * 0.10;
                if hit_c || hit_s {
                    brute[j * n + i] = 1;
                }
            }
        }
        assert_eq!(mask, brute);

        // BFS test: box fully encloses center seed (half_n, half_n) -> 0 escaped
        let mut blk = vec![0u8; n * n];
        for k in 15..=25 {
            blk[15 * n + k] = 1;
            blk[25 * n + k] = 1;
            blk[k * n + 15] = 1;
            blk[k * n + 25] = 1;
        }
        let goal = vec![0u8; n * n];
        let esc0 = thermal_island_bfs_impl(n, &blk, &blk, &goal, None, None, &[(20, 20), (21, 20)]);
        assert_eq!(esc0, 0);
        // Open one cell in wall -> both seeds escape via shared component
        blk[15 * n + 20] = 0;
        let esc2 = thermal_island_bfs_impl(n, &blk, &blk, &goal, None, None, &[(20, 20), (21, 20)]);
        assert_eq!(esc2, 2);
        // With fm_grid_comp rejecting boundary (comp 9 not in {1}) -> 0 escaped
        let fm_rej = vec![9i32; n * n];
        let mut conn = FxHashSet::default();
        conn.insert(1i32);
        let esc_fm0 = thermal_island_bfs_impl(n, &blk, &blk, &goal, Some(&fm_rej), Some(&conn), &[(20, 20)]);
        assert_eq!(esc_fm0, 0);
        // With boundary cell == 0 and unblocked 8-neighbor == 1 -> 1 escaped
        let mut fm_edge = vec![9i32; n * n];
        fm_edge[0 * n + 20] = 0;
        fm_edge[1 * n + 20] = 1;
        let esc_fm1 = thermal_island_bfs_impl(n, &blk, &blk, &goal, Some(&fm_edge), Some(&conn), &[(20, 20)]);
        assert_eq!(esc_fm1, 1);
    }

}

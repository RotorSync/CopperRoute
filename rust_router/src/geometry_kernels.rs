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

use std::mem::align_of;

use rustc_hash::FxHashMap;

use numpy::ndarray::Array2;
use numpy::npyffi::{NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS};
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
    mut emit: F,
) -> PyResult<()> {
    let b = capsule_box(x1, y1, x2, y2, margin, grid_step, tie_eps)?;
    if b.empty || !(b.m_eff_sq > 0.0) {
        return Ok(());
    }
    let inv_step = 1.0 / grid_step;
    // Cover the ACTUAL squared predicate `ddx^2 + ddy^2 < (margin - tie_eps)^2`
    // even when `tie_eps > margin` (negative m_eff -> positive m_eff_sq).
    let m_base = margin.abs().max((margin - tie_eps).abs());
    let m = m_base * (1.0 + 1e-9) + 1e-12;
    let coord_scale = x1
        .abs()
        .max(y1.abs())
        .max(x2.abs())
        .max(y2.abs())
        .max(grid_step.abs())
        .max(1.0);
    let m_eff_abs = (margin - tie_eps).abs();
    let grazing_eps = 1e-8 * coord_scale;
    let grazing_sq = grazing_eps * grazing_eps;
    let use_exact_runs_all = m_eff_abs <= 1e-6 * coord_scale;
    let seg_x_lo = x1.min(x2);
    let seg_x_hi = x1.max(x2);
    let m_sq = m * m;
    let abs_dx = b.dx.abs();
    let seg_len = b.l2.sqrt();
    let use_slope = abs_dx > 1e-9;
    let slope = if use_slope { b.dy / b.dx } else { 0.0 };
    let line_half = if use_slope { m * seg_len / abs_dx } else { 0.0 };
    let slope_ok = use_slope && slope.is_finite() && line_half.is_finite();
    let xmin_seg = x1.min(x2) - m;
    let xmax_seg = x1.max(x2) + m;
    let ymin_seg = y1.min(y2) - m;
    let ymax_seg = y1.max(y2) + m;

    for gx in b.gx_min..=b.gx_max {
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
            let inv_dx = 1.0 / b.dx;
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
                let fp_pad = (cy_mid.abs() + line_half.abs() + slab_lo.abs() + slab_hi.abs()) * 1e-9 + 1e-9;
                let inter_lo = slab_lo.max(cy_mid - line_half - fp_pad);
                let inter_hi = slab_hi.min(cy_mid + line_half + fp_pad);
                if inter_lo <= inter_hi {
                    cy_lo = cy_lo.min(inter_lo);
                    cy_hi = cy_hi.max(inter_hi);
                }
            }
        } else if cx >= xmin_seg && cx <= xmax_seg {
            // Near-vertical segment (including steep tiny-dx segments passing through cx):
            // conservatively bracket the full segment Y span.
            cy_lo = cy_lo.min(ymin_seg);
            cy_hi = cy_hi.max(ymax_seg);
        }

        if !(cy_lo <= cy_hi) {
            continue;
        }
        let lo_f = ((cy_lo * inv_step).floor() - 2.0).clamp(b.gy_min as f64, b.gy_max as f64);
        let hi_f = ((cy_hi * inv_step).ceil() + 2.0).clamp(b.gy_min as f64, b.gy_max as f64);
        let mut lo = lo_f as i64;
        let mut hi = hi_f as i64;
        let dx_col = if cx < seg_x_lo {
            seg_x_lo - cx
        } else if cx > seg_x_hi {
            cx - seg_x_hi
        } else {
            0.0
        };
        let is_grazing_col = use_exact_runs_all
            || dx_col >= m_eff_abs - grazing_eps
            || (b.m_eff_sq - dx_col * dx_col) <= grazing_sq
            || (hi - lo) <= 64;
        if is_grazing_col {
            // Sub-ULP margin: FP rounding in `cx - (x1 + t*dx)` can leave interior
            // cells false while endpoints pass, so emit exact passing runs directly.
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
        while lo > b.gy_min && capsule_contains(&b, x1, y1, cx, ((lo - 1) as f64) * grid_step) {
            lo -= 1;
        }
        while hi < b.gy_max && capsule_contains(&b, x1, y1, cx, ((hi + 1) as f64) * grid_step) {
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
}

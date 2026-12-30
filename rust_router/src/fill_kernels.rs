//! Bit-exact Rust kernels for `py_router/plane_fill_model.py` (`ZoneFillModel`).
//!
//! Safety invariants (Wave 8/9/10 Codex rules):
//! - Every NumPy array validates ndim, shape, dtype, C-contiguity, alignment,
//!   writability, non-empty status, and pointer non-overlap BEFORE creating
//!   any Rust slice.
//! - NumPy `bool` buffers are read/written as `&[u8]` / `&mut [u8]` (testing
//!   `!= 0` and writing `0u8`/`1u8`), avoiding Rust `bool` validity UB even if
//!   a caller passes an unusual view.
//! - All scalar and array inputs are validated finite/in-range atomically
//!   before any in-place mutation occurs.

use std::mem::align_of;

use numpy::ndarray::Array2;
use numpy::npyffi::{NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS, NPY_ARRAY_WRITEABLE};
use numpy::{
    IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use numpy::{dtype, PyArrayDescrMethods};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyIterator, PyList, PyString};
use rustc_hash::{FxHashMap, FxHashSet};

#[inline(always)]
fn is_strictly_aligned_c<T>(untyped: &Bound<'_, PyUntypedArray>) -> bool {
    let ptr = untyped.as_array_ptr();
    let (flags, data) = unsafe { ((*ptr).flags, (*ptr).data as usize) };
    (flags & NPY_ARRAY_ALIGNED) != 0
        && (flags & NPY_ARRAY_C_CONTIGUOUS) != 0
        && (data % align_of::<T>()) == 0
}

#[inline(always)]
fn is_c_writable_bool_2d(untyped: &Bound<'_, PyUntypedArray>) -> bool {
    if untyped.ndim() != 2 {
        return false;
    }
    let ptr = untyped.as_array_ptr();
    let flags = unsafe { (*ptr).flags };
    (flags & NPY_ARRAY_C_CONTIGUOUS) != 0 && (flags & NPY_ARRAY_WRITEABLE) != 0
}

#[inline(always)]
fn is_c_readonly_bool_2d(untyped: &Bound<'_, PyUntypedArray>) -> bool {
    if untyped.ndim() != 2 {
        return false;
    }
    let ptr = untyped.as_array_ptr();
    let flags = unsafe { (*ptr).flags };
    (flags & NPY_ARRAY_C_CONTIGUOUS) != 0
}

#[inline(always)]
fn ptr_ranges_overlap(p1: usize, n1: usize, p2: usize, n2: usize) -> bool {
    if n1 == 0 || n2 == 0 {
        return false;
    }
    let e1 = p1.saturating_add(n1);
    let e2 = p2.saturating_add(n2);
    p1 < e2 && p2 < e1
}

/// Extract an aligned, C-contiguous `(N, expected_cols)` f64 array into an owned
/// Vec of rows (zero aliasing with any mutable array arguments).
fn extract_f64_2d_vec(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
    expected_cols: usize,
) -> PyResult<Vec<f64>> {
    let ro_opt: Option<PyReadonlyArray2<'_, f64>> = 'blk: {
        if let Ok(untyped) = obj.downcast::<PyUntypedArray>() {
            if untyped.ndim() == 2 && untyped.shape()[0] == 0 {
                if untyped.shape()[1] != expected_cols {
                    return Err(PyValueError::new_err(format!(
                        "{name}: expected shape (N, {expected_cols})"
                    )));
                }
                break 'blk None;
            }
            if is_strictly_aligned_c::<f64>(untyped) {
                if let Ok(typed) = obj.downcast::<PyArray2<f64>>() {
                    if typed.shape()[1] != expected_cols {
                        return Err(PyValueError::new_err(format!(
                            "{name}: expected shape (N, {expected_cols})"
                        )));
                    }
                    break 'blk Some(typed.readonly());
                }
            }
        }
        let np = py.import("numpy")?;
        let arr = np.call_method1("require", (obj, np.getattr("float64")?, ("C", "A")))?;
        let untyped = arr
            .downcast::<PyUntypedArray>()
            .map_err(|_| PyValueError::new_err(format!("{name}: expected 2D float64 array")))?;
        if untyped.ndim() != 2 || untyped.shape()[1] != expected_cols {
            return Err(PyValueError::new_err(format!(
                "{name}: expected shape (N, {expected_cols})"
            )));
        }
        if untyped.shape()[0] == 0 {
            break 'blk None;
        }
        let arr_owned = if is_strictly_aligned_c::<f64>(untyped) {
            arr
        } else {
            arr.call_method0("copy")?
        };
        let typed = arr_owned
            .downcast::<PyArray2<f64>>()
            .map_err(|_| PyValueError::new_err(format!("{name}: expected 2D float64 array")))?;
        if !is_strictly_aligned_c::<f64>(typed.as_untyped()) {
            return Err(PyValueError::new_err(format!(
                "{name}: unable to materialize aligned float64 array"
            )));
        }
        Some(typed.readonly())
    };
    let Some(ro) = ro_opt else {
        return Ok(Vec::new());
    };
    let sl = ro
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name}: expected contiguous float64 array")))?;
    for &v in sl {
        if !v.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{name}: non-finite float value"
            )));
        }
    }
    Ok(sl.to_vec())
}

/// Match Python `ZoneFillModel._win`:
/// `(max(0, int((lo - origin) / step)), min(n, int((hi - origin) / step) + 2))`
#[inline(always)]
fn win_1d(lo: f64, hi: f64, origin: f64, step: f64, n: usize) -> (usize, usize) {
    let a = ((lo - origin) / step).trunc();
    let b = ((hi - origin) / step).trunc();
    let nf = n as f64;
    let i0 = if !(a > 0.0) {
        0
    } else if a >= nf {
        n
    } else {
        a as usize
    };
    let i1_f = b + 2.0;
    let i1 = if !(i1_f > 0.0) {
        0
    } else if i1_f >= nf {
        n
    } else {
        i1_f as usize
    };
    (i0, i1)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn carve_segs_core(
    free: &mut [u8],
    nx: usize,
    ny: usize,
    mut core: Option<(&mut [u8], usize, usize)>,
    x0: f64,
    y0: f64,
    cell: f64,
    sub: usize,
    er: f64,
    segs: &[f64],
) {
    let cxs: Vec<f64> = (0..nx).map(|i| x0 + (i as f64 + 0.5) * cell).collect();
    let cys: Vec<f64> = (0..ny).map(|j| y0 + (j as f64 + 0.5) * cell).collect();
    let fc = cell / (sub as f64);
    let (fxs, fys) = if let Some((_, fnx, fny)) = &core {
        let fxs: Vec<f64> = (0..*fnx).map(|i| x0 + (i as f64 + 0.5) * fc).collect();
        let fys: Vec<f64> = (0..*fny).map(|j| y0 + (j as f64 + 0.5) * fc).collect();
        (fxs, fys)
    } else {
        (Vec::new(), Vec::new())
    };

    for row in segs.chunks_exact(5) {
        let ax = row[0];
        let ay = row[1];
        let bx = row[2];
        let by = row[3];
        let r = row[4];
        let bx0 = ax.min(bx);
        let bx1 = ax.max(bx);
        let by0 = ay.min(by);
        let by1 = ay.max(by);
        let ux = bx - ax;
        let uy = by - ay;
        let l2 = ux * ux + uy * uy;
        let r2 = r * r;

        if core.is_none() || sub > 1 {
            let (i0, i1) = win_1d(bx0 - r, bx1 + r, x0, cell, nx);
            let (j0, j1) = win_1d(by0 - r, by1 + r, y0, cell, ny);
            if i0 < i1 && j0 < j1 {
                if l2 > 0.0 {
                    for i in i0..i1 {
                        let dx0 = cxs[i] - ax;
                        let dx0_ux = dx0 * ux;
                        let row_off = i * ny;
                        for j in j0..j1 {
                            let idx = row_off + j;
                            if free[idx] == 0 {
                                continue;
                            }
                            let dy0 = cys[j] - ay;
                            let mut t = (dx0_ux + dy0 * uy) / l2;
                            if t < 0.0 {
                                t = 0.0;
                            } else if t > 1.0 {
                                t = 1.0;
                            }
                            let dx = dx0 - t * ux;
                            let dy = dy0 - t * uy;
                            if !(dx * dx + dy * dy >= r2) {
                                free[idx] = 0;
                            }
                        }
                    }
                } else {
                    for i in i0..i1 {
                        let dx0 = cxs[i] - ax;
                        let dx2 = dx0 * dx0;
                        let row_off = i * ny;
                        for j in j0..j1 {
                            let idx = row_off + j;
                            if free[idx] == 0 {
                                continue;
                            }
                            let dy0 = cys[j] - ay;
                            if !(dx2 + dy0 * dy0 >= r2) {
                                free[idx] = 0;
                            }
                        }
                    }
                }
            }
        }

        if let Some((ref mut cbuf, fnx, fny)) = core {
            let rc = r + er;
            let rc2 = rc * rc;
            let (i0, i1) = win_1d(bx0 - rc, bx1 + rc, x0, fc, fnx);
            let (j0, j1) = win_1d(by0 - rc, by1 + rc, y0, fc, fny);
            if i0 < i1 && j0 < j1 {
                let also_free = sub == 1;
                if l2 > 0.0 {
                    for i in i0..i1 {
                        let dx0 = fxs[i] - ax;
                        let dx0_ux = dx0 * ux;
                        let row_off = i * fny;
                        for j in j0..j1 {
                            let idx = row_off + j;
                            if cbuf[idx] == 0 && (!also_free || free[idx] == 0) {
                                continue;
                            }
                            let dy0 = fys[j] - ay;
                            let mut t = (dx0_ux + dy0 * uy) / l2;
                            if t < 0.0 {
                                t = 0.0;
                            } else if t > 1.0 {
                                t = 1.0;
                            }
                            let dx = dx0 - t * ux;
                            let dy = dy0 - t * uy;
                            let d2 = dx * dx + dy * dy;
                            if !(d2 >= rc2) {
                                cbuf[idx] = 0;
                            }
                            if also_free && !(d2 >= r2) {
                                free[idx] = 0;
                            }
                        }
                    }
                } else {
                    for i in i0..i1 {
                        let dx0 = fxs[i] - ax;
                        let dx2 = dx0 * dx0;
                        let row_off = i * fny;
                        for j in j0..j1 {
                            let idx = row_off + j;
                            if cbuf[idx] == 0 && (!also_free || free[idx] == 0) {
                                continue;
                            }
                            let dy0 = fys[j] - ay;
                            let d2 = dx2 + dy0 * dy0;
                            if !(d2 >= rc2) {
                                cbuf[idx] = 0;
                            }
                            if also_free && !(d2 >= r2) {
                                free[idx] = 0;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Bit-exact Rust replacement for `ZoneFillModel._carve_many` segment knock-outs.
///
/// Mutates `free` (and `core` if provided) in place.
/// `segs`: `(N, 5)` float64 `[ax, ay, bx, by, R]`.
#[pyfunction]
#[pyo3(signature = (free, core, x0, y0, cell, sub, er, segs))]
#[allow(clippy::too_many_arguments)]
pub fn fill_carve_segments(
    py: Python<'_>,
    free: &Bound<'_, PyAny>,
    core: Option<&Bound<'_, PyAny>>,
    x0: f64,
    y0: f64,
    cell: f64,
    sub: usize,
    er: f64,
    segs: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if !x0.is_finite()
        || !y0.is_finite()
        || !cell.is_finite()
        || cell <= 0.0
        || !(1.0 / cell).is_finite()
        || sub == 0
        || sub > 16
        || !er.is_finite()
        || er < 0.0
    {
        return Err(PyValueError::new_err(
            "fill_carve_segments: invalid grid parameters",
        ));
    }
    let seg_vec = extract_f64_2d_vec(py, segs, "segs", 5)?;
    let fc_chk = cell / (sub as f64);
    for row in seg_vec.chunks_exact(5) {
        let (ax, ay, bx, by, r) = (row[0], row[1], row[2], row[3], row[4]);
        if r < 0.0 {
            return Err(PyValueError::new_err(
                "fill_carve_segments: negative segment radius",
            ));
        }
        let (bx0, bx1) = if ax <= bx { (ax, bx) } else { (bx, ax) };
        let (by0, by1) = if ay <= by { (ay, by) } else { (by, ay) };
        if core.is_none() || sub > 1 {
            check_win_1d_finite(bx0 - r, bx1 + r, x0, cell)
                .map_err(|_| PyValueError::new_err("fill_carve_segments: window overflow"))?;
            check_win_1d_finite(by0 - r, by1 + r, y0, cell)
                .map_err(|_| PyValueError::new_err("fill_carve_segments: window overflow"))?;
        }
        if core.is_some() {
            let rc = r + er;
            if !rc.is_finite() {
                return Err(PyValueError::new_err(
                    "fill_carve_segments: eroded radius overflow",
                ));
            }
            check_win_1d_finite(bx0 - rc, bx1 + rc, x0, fc_chk)
                .map_err(|_| PyValueError::new_err("fill_carve_segments: fine window overflow"))?;
            check_win_1d_finite(by0 - rc, by1 + rc, y0, fc_chk)
                .map_err(|_| PyValueError::new_err("fill_carve_segments: fine window overflow"))?;
        }
    }

    let free_typed = free
        .downcast::<PyArray2<bool>>()
        .map_err(|_| PyValueError::new_err("free: expected 2D bool NumPy array"))?;
    if !is_c_writable_bool_2d(free_typed.as_untyped()) {
        return Err(PyValueError::new_err(
            "free: must be C-contiguous writable 2D bool array",
        ));
    }
    let nx = free_typed.shape()[0];
    let ny = free_typed.shape()[1];
    let free_len = nx
        .checked_mul(ny)
        .ok_or_else(|| PyValueError::new_err("free: shape overflow"))?;
    let free_ptr = unsafe { (*free_typed.as_array_ptr()).data as *mut u8 };

    let core_info = if let Some(c_obj) = core {
        let c_typed = c_obj
            .downcast::<PyArray2<bool>>()
            .map_err(|_| PyValueError::new_err("core: expected 2D bool NumPy array"))?;
        if !is_c_writable_bool_2d(c_typed.as_untyped()) {
            return Err(PyValueError::new_err(
                "core: must be C-contiguous writable 2D bool array",
            ));
        }
        let fnx = nx
            .checked_mul(sub)
            .ok_or_else(|| PyValueError::new_err("core: shape overflow"))?;
        let fny = ny
            .checked_mul(sub)
            .ok_or_else(|| PyValueError::new_err("core: shape overflow"))?;
        if c_typed.shape()[0] != fnx || c_typed.shape()[1] != fny {
            return Err(PyValueError::new_err(format!(
                "core: expected shape ({fnx}, {fny})"
            )));
        }
        let core_len = fnx
            .checked_mul(fny)
            .ok_or_else(|| PyValueError::new_err("core: shape overflow"))?;
        let core_ptr = unsafe { (*c_typed.as_array_ptr()).data as *mut u8 };
        if ptr_ranges_overlap(free_ptr as usize, free_len, core_ptr as usize, core_len) {
            return Err(PyValueError::new_err(
                "fill_carve_segments: free and core buffers must not alias",
            ));
        }
        Some((core_ptr, core_len, fnx, fny))
    } else {
        None
    };

    if seg_vec.is_empty() || free_len == 0 {
        return Ok(());
    }

    let free_slice = unsafe { std::slice::from_raw_parts_mut(free_ptr, free_len) };
    let core_arg = core_info.map(|(p, l, fnx, fny)| {
        let s = unsafe { std::slice::from_raw_parts_mut(p, l) };
        (s, fnx, fny)
    });
    carve_segs_core(
        free_slice, nx, ny, core_arg, x0, y0, cell, sub, er, &seg_vec,
    );
    Ok(())
}

/// Bit-exact Rust replacement for `ZoneFillModel._and_fine(mask, i0, j0)`.
///
/// Clears `core[i*sub+a, j*sub+b]` wherever `mask[i - i0, j - j0]` is false.
#[pyfunction]
#[pyo3(signature = (core, mask, i0, j0, sub))]
pub fn fill_and_fine(
    core: &Bound<'_, PyAny>,
    mask: &Bound<'_, PyAny>,
    i0: usize,
    j0: usize,
    sub: usize,
) -> PyResult<()> {
    if sub == 0 || sub > 16 {
        return Err(PyValueError::new_err("fill_and_fine: invalid sub"));
    }
    let c_typed = core
        .downcast::<PyArray2<bool>>()
        .map_err(|_| PyValueError::new_err("core: expected 2D bool NumPy array"))?;
    if !is_c_writable_bool_2d(c_typed.as_untyped()) {
        return Err(PyValueError::new_err(
            "core: must be C-contiguous writable 2D bool array",
        ));
    }
    let m_typed = mask
        .downcast::<PyArray2<bool>>()
        .map_err(|_| PyValueError::new_err("mask: expected 2D bool NumPy array"))?;
    if !is_c_readonly_bool_2d(m_typed.as_untyped()) {
        return Err(PyValueError::new_err(
            "mask: must be C-contiguous 2D bool array",
        ));
    }
    let fnx = c_typed.shape()[0];
    let fny = c_typed.shape()[1];
    let ni = m_typed.shape()[0];
    let nj = m_typed.shape()[1];
    let i_end = i0
        .checked_add(ni)
        .and_then(|v| v.checked_mul(sub))
        .ok_or_else(|| PyValueError::new_err("fill_and_fine: index overflow"))?;
    let j_end = j0
        .checked_add(nj)
        .and_then(|v| v.checked_mul(sub))
        .ok_or_else(|| PyValueError::new_err("fill_and_fine: index overflow"))?;
    if i_end > fnx || j_end > fny {
        return Err(PyValueError::new_err(
            "fill_and_fine: mask window exceeds core bounds",
        ));
    }
    let c_len = fnx
        .checked_mul(fny)
        .ok_or_else(|| PyValueError::new_err("core: shape overflow"))?;
    let m_len = ni
        .checked_mul(nj)
        .ok_or_else(|| PyValueError::new_err("mask: shape overflow"))?;
    let c_ptr = unsafe { (*c_typed.as_array_ptr()).data as *mut u8 };
    let m_ptr = unsafe { (*m_typed.as_array_ptr()).data as *const u8 };
    if ptr_ranges_overlap(c_ptr as usize, c_len, m_ptr as usize, m_len) {
        return Err(PyValueError::new_err(
            "fill_and_fine: core and mask buffers must not alias",
        ));
    }
    if m_len == 0 || c_len == 0 {
        return Ok(());
    }
    let c_buf = unsafe { std::slice::from_raw_parts_mut(c_ptr, c_len) };
    let m_buf = unsafe { std::slice::from_raw_parts(m_ptr, m_len) };

    if sub == 2 {
        let j_base = j0 * 2;
        for i in 0..ni {
            let m_row = &m_buf[i * nj..(i + 1) * nj];
            let r0 = (i0 + i) * 2 * fny + j_base;
            let r1 = r0 + fny;
            for j in 0..nj {
                if m_row[j] == 0 {
                    let jj = j * 2;
                    c_buf[r0 + jj] = 0;
                    c_buf[r0 + jj + 1] = 0;
                    c_buf[r1 + jj] = 0;
                    c_buf[r1 + jj + 1] = 0;
                }
            }
        }
    } else {
        let j_base = j0 * sub;
        for i in 0..ni {
            let m_row = &m_buf[i * nj..(i + 1) * nj];
            for a in 0..sub {
                let c_row_off = ((i0 + i) * sub + a) * fny + j_base;
                for j in 0..nj {
                    if m_row[j] == 0 {
                        let jj = c_row_off + j * sub;
                        for b in 0..sub {
                            c_buf[jj + b] = 0;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn disc_offsets(radius_cells: f64) -> PyResult<Vec<(isize, isize)>> {
    if !radius_cells.is_finite() || radius_cells < 0.0 || radius_cells > 128.0 {
        return Err(PyValueError::new_err("radius_cells out of valid range [0, 128]"));
    }
    let k = radius_cells.floor() as isize;
    let r2 = radius_cells * radius_cells;
    let mut offsets = Vec::new();
    for di in -k..=k {
        for dj in -k..=k {
            if (di == 0 && dj == 0) || ((di * di + dj * dj) as f64) > r2 {
                continue;
            }
            offsets.push((di, dj));
        }
    }
    Ok(offsets)
}

/// Group disc offsets by `di` into `(di, max_abs_dj)` pairs.
fn disc_row_spans(radius_cells: f64) -> PyResult<Vec<(isize, usize)>> {
    let offsets = disc_offsets(radius_cells)?;
    if offsets.is_empty() {
        return Ok(Vec::new());
    }
    let r = radius_cells.floor() as isize;
    let mut spans = Vec::with_capacity((2 * r + 1) as usize);
    for di in -r..=r {
        let mut max_dj: Option<usize> = None;
        for &(odi, odj) in &offsets {
            if odi == di {
                let a = odj.unsigned_abs();
                max_dj = Some(match max_dj {
                    Some(prev) => prev.max(a),
                    None => a,
                });
            }
        }
        if let Some(hw) = max_dj {
            spans.push((di, hw));
        }
    }
    Ok(spans)
}

/// Bit-packed `u64` horizontal smear of a single row by `+/- hw` bits.
#[inline]
fn smear_row_u64(src: &[u64], dst: &mut [u64], hw: usize, tail_mask: u64) {
    let n_words = src.len();
    if n_words == 0 {
        return;
    }
    if hw == 0 {
        dst.copy_from_slice(src);
        return;
    }
    if hw < 64 {
        let h = hw as u32;
        for w in 0..n_words {
            let cur = src[w];
            let prev = if w > 0 { src[w - 1] } else { 0 };
            let next = if w + 1 < n_words { src[w + 1] } else { 0 };
            if (cur | prev | next) == 0 {
                dst[w] = 0;
                continue;
            }
            let mut left_acc = ((cur as u128) << 64) | (prev as u128);
            let mut right_acc = ((next as u128) << 64) | (cur as u128);
            let mut rem = h;
            let mut step = 1u32;
            while rem > 0 {
                let s = step.min(rem);
                left_acc |= left_acc << s;
                right_acc |= right_acc >> s;
                rem -= s;
                step <<= 1;
            }
            dst[w] = ((left_acc >> 64) as u64) | (right_acc as u64);
        }
        dst[n_words - 1] &= tail_mask;
    } else {
        let n_bits = (n_words - 1) * 64
            + (if tail_mask == u64::MAX {
                64
            } else {
                tail_mask.count_ones() as usize
            });
        dst.fill(0);
        let mut last_end = 0usize;
        for w in 0..n_words {
            let mut bits = src[w];
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let j = (w << 6) + b;
                let lo = j.saturating_sub(hw).max(last_end);
                let hi = (j + hw + 1).min(n_bits);
                if lo < hi {
                    let mut p = lo;
                    while p < hi {
                        let pw = p >> 6;
                        let pb = p & 63;
                        let end_in_w = (hi - (pw << 6)).min(64);
                        let count = end_in_w - pb;
                        let m = if count == 64 {
                            u64::MAX
                        } else {
                            ((1u64 << count) - 1) << pb
                        };
                        dst[pw] |= m;
                        p = (pw << 6) + end_in_w;
                    }
                    last_end = hi;
                }
            }
        }
        dst[n_words - 1] &= tail_mask;
    }
}

fn dilate_disc_core(src: &[u8], nx: usize, ny: usize, spans: &[(isize, usize)]) -> Vec<bool> {
    let len = nx * ny;
    if len == 0 {
        return Vec::new();
    }
    if spans.is_empty() {
        return src.iter().map(|&b| b != 0).collect();
    }
    let n_words = (ny + 63) >> 6;
    let rem_bits = ny & 63;
    let tail_mask = if rem_bits == 0 {
        u64::MAX
    } else {
        (1u64 << rem_bits) - 1
    };

    let mut packed = vec![0u64; nx * n_words];
    for i in 0..nx {
        let s_row = &src[i * ny..(i + 1) * ny];
        let p_row = &mut packed[i * n_words..(i + 1) * n_words];
        let full_words = ny >> 6;
        for w in 0..full_words {
            let base = w << 6;
            let mut acc = 0u64;
            for b in 0..64 {
                if s_row[base + b] != 0 {
                    acc |= 1u64 << b;
                }
            }
            p_row[w] = acc;
        }
        if rem_bits > 0 {
            let base = full_words << 6;
            let mut acc = 0u64;
            for b in 0..rem_bits {
                if s_row[base + b] != 0 {
                    acc |= 1u64 << b;
                }
            }
            p_row[full_words] = acc;
        }
    }

    let mut out_packed = packed.clone();
    let mut distinct_hws: Vec<(usize, Vec<isize>)> = Vec::new();
    for &(di, hw) in spans {
        if let Some(entry) = distinct_hws.iter_mut().find(|e| e.0 == hw) {
            entry.1.push(di);
        } else {
            distinct_hws.push((hw, vec![di]));
        }
    }
    let mut tmp_row = vec![0u64; n_words];
    for (hw, dis) in &distinct_hws {
        for r in 0..nx {
            let s_row = &packed[r * n_words..(r + 1) * n_words];
            smear_row_u64(s_row, &mut tmp_row, *hw, tail_mask);
            for &di in dis {
                let d_r = r as isize - di;
                if d_r >= 0 && (d_r as usize) < nx {
                    let d_row =
                        &mut out_packed[(d_r as usize) * n_words..(d_r as usize + 1) * n_words];
                    for w in 0..n_words {
                        d_row[w] |= tmp_row[w];
                    }
                }
            }
        }
    }

    let mut out_bool = vec![false; len];
    for i in 0..nx {
        let p_row = &out_packed[i * n_words..(i + 1) * n_words];
        let d_row = &mut out_bool[i * ny..(i + 1) * ny];
        let full_words = ny >> 6;
        for w in 0..full_words {
            let mut bits = p_row[w];
            let base = w << 6;
            if bits == u64::MAX {
                d_row[base..base + 64].fill(true);
            } else {
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    d_row[base + b] = true;
                    bits &= bits - 1;
                }
            }
        }
        if rem_bits > 0 {
            let mut bits = p_row[full_words] & tail_mask;
            let base = full_words << 6;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                d_row[base + b] = true;
                bits &= bits - 1;
            }
        }
    }
    out_bool
}

/// Bit-exact fused Rust kernel for `plane_fill_model.py:near` (Wave 27A):
/// Resamples `kept` (on `om` grid) onto padded `(n_x + 2*pad, n_y + 2*pad)` bitpacked
/// rows, dilates by disc `rad`, crops `[pad..pad+n_x, pad..pad+n_y]`, and masks with
/// `ring_in` in a single pass with zero intermediate bool arrays or NumPy fancy indexing.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn fill_near_resample_dilate_and_rs<'py>(
    py: Python<'py>,
    kept: &Bound<'py, PyAny>,
    om_x0: f64,
    om_y0: f64,
    om_cell: f64,
    xs0: f64,
    ys0: f64,
    step: f64,
    n_x: usize,
    n_y: usize,
    rad: f64,
    ring_in: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    if !om_x0.is_finite()
        || !om_y0.is_finite()
        || !om_cell.is_finite()
        || om_cell <= 0.0
        || !xs0.is_finite()
        || !ys0.is_finite()
        || !step.is_finite()
        || step <= 0.0
        || !rad.is_finite()
        || !(0.0..=128.0).contains(&rad)
    {
        return Err(PyValueError::new_err(
            "fill_near_resample_dilate_and_rs: invalid non-finite or out-of-range scalar",
        ));
    }
    let spans = disc_row_spans(rad)?;
    let k_typed = kept
        .downcast::<PyArray2<bool>>()
        .map_err(|_| PyValueError::new_err("kept: expected 2D bool NumPy array"))?;
    if !is_c_readonly_bool_2d(k_typed.as_untyped()) {
        return Err(PyValueError::new_err("kept: must be C-contiguous 2D bool array"));
    }
    let r_typed = ring_in
        .downcast::<PyArray2<bool>>()
        .map_err(|_| PyValueError::new_err("ring_in: expected 2D bool NumPy array"))?;
    if !is_c_readonly_bool_2d(r_typed.as_untyped()) {
        return Err(PyValueError::new_err("ring_in: must be C-contiguous 2D bool array"));
    }
    let om_nx = k_typed.shape()[0];
    let om_ny = k_typed.shape()[1];
    if r_typed.shape()[0] != n_x || r_typed.shape()[1] != n_y {
        return Err(PyValueError::new_err("ring_in: shape mismatch with (n_x, n_y)"));
    }
    let out_len = n_x
        .checked_mul(n_y)
        .ok_or_else(|| PyValueError::new_err("output shape overflow"))?;
    if out_len == 0 || om_nx == 0 || om_ny == 0 {
        let arr = Array2::from_shape_vec((n_x, n_y), vec![false; out_len])
            .map_err(|_| PyValueError::new_err("shape error"))?;
        return Ok(arr.into_pyarray(py));
    }
    let k_len = om_nx
        .checked_mul(om_ny)
        .ok_or_else(|| PyValueError::new_err("kept shape overflow"))?;
    let kept_src =
        unsafe { std::slice::from_raw_parts((*k_typed.as_array_ptr()).data as *const u8, k_len) };
    let ring_src =
        unsafe { std::slice::from_raw_parts((*r_typed.as_array_ptr()).data as *const u8, out_len) };

    let pad = (rad.floor() as usize) + 1;
    let px = n_x
        .checked_add(2 * pad)
        .ok_or_else(|| PyValueError::new_err("px overflow"))?;
    let py_dim = n_y
        .checked_add(2 * pad)
        .ok_or_else(|| PyValueError::new_err("py overflow"))?;
    let pad_isize = pad as isize;
    let om_nx_i64 = om_nx as i64;
    let om_ny_i64 = om_ny as i64;

    // Exact same coordinate mapping as Python:
    // xp = xs0 + step * np.arange(-pad, n_x + pad)
    // io = np.floor((xp - om_x0) / om_cell).astype(np.int64)
    let mut io_map: Vec<i32> = Vec::with_capacity(px);
    let mut any_vi = false;
    for r in 0..px {
        let xp = xs0 + step * ((r as isize - pad_isize) as f64);
        let f = ((xp - om_x0) / om_cell).floor();
        if f.is_finite() && f >= 0.0 && f < (om_nx_i64 as f64) {
            io_map.push(f as i32);
            any_vi = true;
        } else {
            io_map.push(-1);
        }
    }
    let mut jo_map: Vec<i32> = Vec::with_capacity(py_dim);
    let mut any_vj = false;
    for c in 0..py_dim {
        let yp = ys0 + step * ((c as isize - pad_isize) as f64);
        let f = ((yp - om_y0) / om_cell).floor();
        if f.is_finite() && f >= 0.0 && f < (om_ny_i64 as f64) {
            jo_map.push(f as i32);
            any_vj = true;
        } else {
            jo_map.push(-1);
        }
    }
    if !any_vi || !any_vj {
        let arr = Array2::from_shape_vec((n_x, n_y), vec![false; out_len])
            .map_err(|_| PyValueError::new_err("shape error"))?;
        return Ok(arr.into_pyarray(py));
    }

    // Collect valid jo columns once so packing each row skips out-of-bounds columns
    let valid_cols: Vec<(usize, usize)> = jo_map
        .iter()
        .enumerate()
        .filter_map(|(c, &jv)| if jv >= 0 { Some((c, jv as usize)) } else { None })
        .collect();

    let n_words = py_dim
        .checked_add(63)
        .ok_or_else(|| PyValueError::new_err("n_words overflow"))?
        >> 6;
    let rem_bits = py_dim & 63;
    let tail_mask: u64 = if rem_bits == 0 {
        u64::MAX
    } else {
        (1u64 << rem_bits) - 1
    };
    let packed_len = px
        .checked_mul(n_words)
        .ok_or_else(|| PyValueError::new_err("packed_len overflow"))?;
    let mut packed = vec![0u64; packed_len];
    let mut prev_iv: i32 = -2;
    let mut prev_r: usize = 0;
    for r in 0..px {
        let iv = io_map[r];
        if iv < 0 {
            continue;
        }
        if iv == prev_iv {
            // Identical source row (happens 50% of the time on fine core grids!)
            let (left, right) = packed.split_at_mut(r * n_words);
            right[..n_words].copy_from_slice(&left[prev_r * n_words..(prev_r + 1) * n_words]);
            continue;
        }
        let src_row = &kept_src[(iv as usize) * om_ny..(iv as usize + 1) * om_ny];
        let p_row = &mut packed[r * n_words..(r + 1) * n_words];
        for &(c, jc) in &valid_cols {
            if src_row[jc] != 0 {
                p_row[c >> 6] |= 1u64 << (c & 63);
            }
        }
        prev_iv = iv;
        prev_r = r;
    }

    // Group disc row spans by half-width (same exact decomposition as dilate_disc_core),
    // writing ONLY into the cropped [pad .. pad + n_x] output rows!
    let out_packed_len = n_x
        .checked_mul(n_words)
        .ok_or_else(|| PyValueError::new_err("out_packed_len overflow"))?;
    let mut out_packed = vec![0u64; out_packed_len];
    // Copy center identity (di = 0, dj = 0) first
    for i in 0..n_x {
        let src_r = i + pad;
        out_packed[i * n_words..(i + 1) * n_words]
            .copy_from_slice(&packed[src_r * n_words..(src_r + 1) * n_words]);
    }
    if !spans.is_empty() {
        let mut distinct_hws: Vec<(usize, Vec<isize>)> = Vec::new();
        for &(di, hw) in &spans {
            if let Some(entry) = distinct_hws.iter_mut().find(|(h, _)| *h == hw) {
                entry.1.push(di);
            } else {
                distinct_hws.push((hw, vec![di]));
            }
        }
        let mut tmp_row = vec![0u64; n_words];
        for (hw, dis) in &distinct_hws {
            for r in 0..px {
                let s_row = &packed[r * n_words..(r + 1) * n_words];
                // Skip completely empty rows in O(n_words) without smearing
                if s_row.iter().all(|&w| w == 0) {
                    continue;
                }
                // Check if ANY target row d_r = r - di lands in [pad .. pad + n_x)
                let mut any_dst = false;
                for &di in dis {
                    let d_r = r as isize - di;
                    if d_r >= pad_isize && (d_r - pad_isize) < (n_x as isize) {
                        any_dst = true;
                        break;
                    }
                }
                if !any_dst {
                    continue;
                }
                smear_row_u64(s_row, &mut tmp_row, *hw, tail_mask);
                for &di in dis {
                    let d_r = r as isize - di;
                    if d_r >= pad_isize && (d_r - pad_isize) < (n_x as isize) {
                        let oi = (d_r - pad_isize) as usize;
                        let d_row = &mut out_packed[oi * n_words..(oi + 1) * n_words];
                        for w in 0..n_words {
                            d_row[w] |= tmp_row[w];
                        }
                    }
                }
            }
        }
    }

    // Unpack cropped [pad .. pad + n_y] bits directly masked with ring_in
    let mut out_bool = vec![false; out_len];
    for i in 0..n_x {
        let p_row = &out_packed[i * n_words..(i + 1) * n_words];
        let r_row = &ring_src[i * n_y..(i + 1) * n_y];
        let d_row = &mut out_bool[i * n_y..(i + 1) * n_y];
        for j in 0..n_y {
            if r_row[j] != 0 {
                let c = j + pad;
                if ((p_row[c >> 6] >> (c & 63)) & 1) != 0 {
                    d_row[j] = true;
                }
            }
        }
    }
    let arr = Array2::from_shape_vec((n_x, n_y), out_bool)
        .map_err(|_| PyValueError::new_err("shape error"))?;
    Ok(arr.into_pyarray(py))
}

/// Bit-exact Rust replacement for `plane_fill_model._dilate_disc`.
#[pyfunction]
pub fn fill_dilate_disc<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    radius_cells: f64,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let spans = disc_row_spans(radius_cells)?;
    let m_typed = mask
        .downcast::<PyArray2<bool>>()
        .map_err(|_| PyValueError::new_err("mask: expected 2D bool NumPy array"))?;
    if !is_c_readonly_bool_2d(m_typed.as_untyped()) {
        return Err(PyValueError::new_err(
            "mask: must be C-contiguous 2D bool array",
        ));
    }
    let nx = m_typed.shape()[0];
    let ny = m_typed.shape()[1];
    let len = nx
        .checked_mul(ny)
        .ok_or_else(|| PyValueError::new_err("mask: shape overflow"))?;
    if len == 0 {
        let out = Array2::from_shape_vec((nx, ny), Vec::<bool>::new())
            .map_err(|_| PyValueError::new_err("shape error"))?;
        return Ok(out.into_pyarray(py));
    }
    let src = unsafe { std::slice::from_raw_parts((*m_typed.as_array_ptr()).data as *const u8, len) };
    let out_bool = dilate_disc_core(src, nx, ny, &spans);
    let arr = Array2::from_shape_vec((nx, ny), out_bool)
        .map_err(|_| PyValueError::new_err("shape error"))?;
    Ok(arr.into_pyarray(py))
}

fn spread_labels_core(src: &[i32], nx: usize, ny: usize, spans: &[(isize, usize)]) -> Vec<i32> {
    let mut out = src.to_vec();
    if spans.is_empty() || nx == 0 || ny == 0 {
        return out;
    }
    let has_neg = src.iter().any(|&v| v < 0);
    if !has_neg {
        for i in 0..nx {
            let d_row = &mut out[i * ny..(i + 1) * ny];
            for &(di, hw) in spans {
                let s_r = i as isize + di;
                if s_r < 0 || (s_r as usize) >= nx {
                    continue;
                }
                let s_row = &src[(s_r as usize) * ny..(s_r as usize + 1) * ny];
                let mut j = 0usize;
                while j < ny {
                    let v = s_row[j];
                    if v == 0 {
                        j += 1;
                        continue;
                    }
                    let j0 = j;
                    j += 1;
                    while j < ny && s_row[j] == v {
                        j += 1;
                    }
                    let lo = j0.saturating_sub(hw);
                    let hi = (j + hw).min(ny);
                    for c in lo..hi {
                        if v > d_row[c] {
                            d_row[c] = v;
                        }
                    }
                }
            }
        }
    } else {
        for i in 0..nx {
            let d_row = &mut out[i * ny..(i + 1) * ny];
            for &(di, hw) in spans {
                let s_r = i as isize + di;
                if s_r < 0 || (s_r as usize) >= nx {
                    continue;
                }
                let s_row = &src[(s_r as usize) * ny..(s_r as usize + 1) * ny];
                let mut j = 0usize;
                while j < ny {
                    let v = s_row[j];
                    let j0 = j;
                    j += 1;
                    while j < ny && s_row[j] == v {
                        j += 1;
                    }
                    let lo = j0.saturating_sub(hw);
                    let hi = (j + hw).min(ny);
                    for c in lo..hi {
                        if v > d_row[c] {
                            d_row[c] = v;
                        }
                    }
                }
            }
        }
    }
    out
}

/// Bit-exact Rust replacement for `plane_fill_model._spread_labels`.
#[pyfunction]
pub fn fill_spread_labels<'py>(
    py: Python<'py>,
    labels: &Bound<'py, PyAny>,
    radius_cells: f64,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let spans = disc_row_spans(radius_cells)?;
    let untyped = labels
        .downcast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err("labels: expected 2D int32 NumPy array"))?;
    if untyped.ndim() != 2 {
        return Err(PyValueError::new_err("labels: expected 2D int32 array"));
    }
    let nx = untyped.shape()[0];
    let ny = untyped.shape()[1];
    let len = nx
        .checked_mul(ny)
        .ok_or_else(|| PyValueError::new_err("labels: shape overflow"))?;
    if len == 0 {
        let out = Array2::from_shape_vec((nx, ny), Vec::<i32>::new())
            .map_err(|_| PyValueError::new_err("shape error"))?;
        return Ok(out.into_pyarray(py));
    }
    if !is_strictly_aligned_c::<i32>(untyped) {
        return Err(PyValueError::new_err(
            "labels: must be aligned C-contiguous int32 array",
        ));
    }
    let l_typed = labels
        .downcast::<PyArray2<i32>>()
        .map_err(|_| PyValueError::new_err("labels: expected 2D int32 NumPy array"))?;
    let ro = l_typed.readonly();
    let src = ro
        .as_slice()
        .map_err(|_| PyValueError::new_err("labels: expected contiguous int32 array"))?;
    let out = spread_labels_core(src, nx, ny, &spans);
    let arr = Array2::from_shape_vec((nx, ny), out)
        .map_err(|_| PyValueError::new_err("shape error"))?;
    Ok(arr.into_pyarray(py))
}

#[inline(always)]
fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        let gp = parent[p as usize];
        parent[x as usize] = gp;
        x = gp;
    }
    x
}

#[inline(always)]
fn uf_union(parent: &mut [u32], a: u32, b: u32) -> u32 {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra == rb {
        return ra;
    }
    if ra < rb {
        parent[rb as usize] = ra;
        ra
    } else {
        parent[ra as usize] = rb;
        rb
    }
}

#[derive(Clone, Copy)]
struct CclRun {
    row: u32,
    j0: u32,
    j1: u32,
    lbl: u32,
}

fn label_components_core_ds(
    src: &[u8],
    nx: usize,
    ny: usize,
    eight: bool,
    downsample: usize,
) -> Result<(Vec<i32>, usize, usize, usize), &'static str> {
    if nx > i32::MAX as usize || ny >= i32::MAX as usize {
        return Err("fill_label_components: dimensions exceed i32::MAX");
    }
    let out_nx = nx / downsample;
    let out_ny = ny / downsample;
    let out_len = out_nx
        .checked_mul(out_ny)
        .ok_or("fill_label_components: output size overflow")?;
    if nx == 0 || ny == 0 {
        return Ok((Vec::new(), out_nx, out_ny, 0));
    }

    let mut runs: Vec<CclRun> = Vec::with_capacity(nx * 8);
    let mut parent: Vec<u32> = Vec::with_capacity(4096);
    parent.push(0);

    let mut prev_start = 0usize;
    let mut prev_end = 0usize;
    let adj_pad: u32 = if eight { 1 } else { 0 };

    for i in 0..nx {
        let row = &src[i * ny..(i + 1) * ny];
        let cur_start = runs.len();
        let mut p_idx = prev_start;
        let mut j = 0usize;
        while j < ny {
            if row[j] == 0 {
                j += 1;
                continue;
            }
            let j0 = j as u32;
            j += 1;
            while j < ny && row[j] != 0 {
                j += 1;
            }
            let j1 = j as u32;

            while p_idx < prev_end && runs[p_idx].j1 + adj_pad <= j0 {
                p_idx += 1;
            }
            let mut lbl = 0u32;
            let mut k = p_idx;
            while k < prev_end && runs[k].j0 < j1 + adj_pad {
                let pl = runs[k].lbl;
                lbl = if lbl == 0 {
                    pl
                } else {
                    uf_union(&mut parent, lbl, pl)
                };
                if runs[k].j1 <= j1 {
                    p_idx = k + 1;
                }
                k += 1;
            }
            if lbl == 0 {
                let new_id = u32::try_from(parent.len())
                    .map_err(|_| "fill_label_components: label table overflow")?;
                parent.push(new_id);
                lbl = new_id;
            }
            runs.push(CclRun {
                row: i as u32,
                j0,
                j1,
                lbl,
            });
        }
        prev_start = cur_start;
        prev_end = runs.len();
    }

    if runs.is_empty() {
        return Ok((vec![0i32; out_len], out_nx, out_ny, 0));
    }

    let mut remap = vec![0i32; parent.len()];
    let mut next_id: i32 = 0;
    for r in &mut runs {
        let root = uf_find(&mut parent, r.lbl) as usize;
        let mut mapped = remap[root];
        if mapped == 0 {
            next_id = next_id
                .checked_add(1)
                .ok_or("fill_label_components: component count overflow")?;
            mapped = next_id;
            remap[root] = mapped;
        }
        r.lbl = mapped as u32;
    }

    let mut out = vec![0i32; out_len];
    if downsample == 1 {
        for r in &runs {
            let val = r.lbl as i32;
            let base = (r.row as usize) * out_ny;
            out[base + r.j0 as usize..base + r.j1 as usize].fill(val);
        }
    } else {
        for r in &runs {
            let val = r.lbl as i32;
            let oi = (r.row as usize) / downsample;
            let oj0 = (r.j0 as usize) / downsample;
            let oj1 = ((r.j1 as usize) - 1) / downsample;
            let d_row = &mut out[oi * out_ny..(oi + 1) * out_ny];
            for oj in oj0..=oj1 {
                if val > d_row[oj] {
                    d_row[oj] = val;
                }
            }
        }
    }

    Ok((out, out_nx, out_ny, next_id as usize))
}

#[cfg(test)]
fn label_components_core(src: &[u8], nx: usize, ny: usize, eight: bool) -> (Vec<i32>, usize) {
    let (out, _, _, n) = label_components_core_ds(src, nx, ny, eight, 1).unwrap();
    (out, n)
}

/// Fast scanline-run 4- or 8-connected component labeling matching `scipy.ndimage.label`.
/// Optional `downsample > 1` fuses `sub x sub` max-pooling into the output grid.
#[pyfunction]
#[pyo3(signature = (mask, eight = false, downsample = 1))]
pub fn fill_label_components<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    eight: bool,
    downsample: usize,
) -> PyResult<(Bound<'py, PyArray2<i32>>, usize)> {
    if downsample == 0 || downsample > 16 {
        return Err(PyValueError::new_err(
            "fill_label_components: downsample must be in 1..=16",
        ));
    }
    let m_typed = mask
        .downcast::<PyArray2<bool>>()
        .map_err(|_| PyValueError::new_err("mask: expected 2D bool NumPy array"))?;
    if !is_c_readonly_bool_2d(m_typed.as_untyped()) {
        return Err(PyValueError::new_err(
            "mask: must be C-contiguous 2D bool array",
        ));
    }
    let nx = m_typed.shape()[0];
    let ny = m_typed.shape()[1];
    if downsample > 1 && (nx % downsample != 0 || ny % downsample != 0) {
        return Err(PyValueError::new_err(
            "fill_label_components: shape must be divisible by downsample",
        ));
    }
    let len = nx
        .checked_mul(ny)
        .ok_or_else(|| PyValueError::new_err("mask: shape overflow"))?;
    if len == 0 {
        let arr = Array2::from_shape_vec((nx / downsample, ny / downsample), Vec::<i32>::new())
            .map_err(|_| PyValueError::new_err("shape error"))?;
        return Ok((arr.into_pyarray(py), 0));
    }
    let src = unsafe { std::slice::from_raw_parts((*m_typed.as_array_ptr()).data as *const u8, len) };
    let (out, out_nx, out_ny, n_comp) = label_components_core_ds(src, nx, ny, eight, downsample)
        .map_err(PyValueError::new_err)?;
    let arr = Array2::from_shape_vec((out_nx, out_ny), out)
        .map_err(|_| PyValueError::new_err("shape error"))?;
    Ok((arr.into_pyarray(py), n_comp))
}

#[inline(always)]
fn round6(v: f64) -> f64 {
    (v * 1e6).round_ties_even() * 1e-6
}

#[inline(always)]
fn round6_key(v: f64) -> i64 {
    (v * 1e6).round_ties_even() as i64
}

#[inline(always)]
fn seg_dist(ax: f64, ay: f64, bx: f64, by: f64, x: f64, y: f64) -> f64 {
    let ux = bx - ax;
    let uy = by - ay;
    let l2 = ux * ux + uy * uy;
    let dx0 = x - ax;
    let dy0 = y - ay;
    if l2 > 0.0 {
        let mut t = (dx0 * ux + dy0 * uy) / l2;
        if t < 0.0 {
            t = 0.0;
        } else if t > 1.0 {
            t = 1.0;
        }
        (dx0 - t * ux).hypot(dy0 - t * uy)
    } else {
        dx0.hypot(dy0)
    }
}

#[inline(always)]
fn rect_dist(px: f64, py: f64, hx: f64, hy: f64, ca: f64, sa: f64, x: f64, y: f64) -> f64 {
    let dx = x - px;
    let dy = y - py;
    let lx = dx * ca + dy * sa;
    let ly = -dx * sa + dy * ca;
    let ox = (lx.abs() - hx).max(0.0);
    let oy = (ly.abs() - hy).max(0.0);
    ox.hypot(oy)
}

#[derive(Clone, Copy)]
enum CarveItem {
    Seg {
        ax: f64,
        ay: f64,
        bx: f64,
        by: f64,
        round_ends: bool,
        r: f64,
    },
    Rect {
        px: f64,
        py: f64,
        hx: f64,
        hy: f64,
        ca: f64,
        sa: f64,
        r: f64,
    },
}

/// Bit-exact Rust candidate finder for `plane_fill_model._bridge_round_pinches`.
///
/// `seg_carves`: `(Ns, 6)` float64 `[ax, ay, bx, by, round_ends(0/1), R]`.
/// `rect_carves`: `(Nr, 7)` float64 `[px, py, hx, hy, ca, sa, R]`.
/// Returns `Vec<(px, py, ux, uy, reach)>` for all pinches passing the slack test.
#[pyfunction]
#[pyo3(signature = (seg_carves, rect_carves, er, pinch_band, pinch_reach, arc_surplus))]
pub fn fill_find_round_pinch_bridges(
    py: Python<'_>,
    seg_carves: &Bound<'_, PyAny>,
    rect_carves: &Bound<'_, PyAny>,
    er: f64,
    pinch_band: f64,
    pinch_reach: f64,
    arc_surplus: f64,
) -> PyResult<Vec<(f64, f64, f64, f64, f64)>> {
    const MAX_COORD_ABS: f64 = 1e9;
    const MAX_GRID_COORD: f64 = 1e12;
    const MAX_CELLS_PER_ITEM: i128 = 262_144;
    const MAX_TOTAL_INDEX_INSERTS: usize = 8_000_000;

    #[inline]
    fn checked_grid_floor(v: f64) -> PyResult<i64> {
        if !v.is_finite() || v.abs() > MAX_GRID_COORD {
            return Err(PyValueError::new_err(
                "fill_find_round_pinch_bridges: grid coordinate out of range",
            ));
        }
        Ok(v.floor() as i64)
    }

    if !er.is_finite()
        || !pinch_band.is_finite()
        || !pinch_reach.is_finite()
        || !arc_surplus.is_finite()
        || er < 0.0
        || pinch_band < 0.0
        || pinch_reach <= 0.0
        || er > MAX_COORD_ABS
        || pinch_band > MAX_COORD_ABS
        || pinch_reach > MAX_COORD_ABS
        || arc_surplus.abs() > MAX_COORD_ABS
    {
        return Err(PyValueError::new_err(
            "fill_find_round_pinch_bridges: invalid scalar parameter",
        ));
    }
    let seg_vec = extract_f64_2d_vec(py, seg_carves, "seg_carves", 6)?;
    let rect_vec = extract_f64_2d_vec(py, rect_carves, "rect_carves", 7)?;

    for row in seg_vec.chunks_exact(6) {
        if row[5] < 0.0
            || row[0].abs() > MAX_COORD_ABS
            || row[1].abs() > MAX_COORD_ABS
            || row[2].abs() > MAX_COORD_ABS
            || row[3].abs() > MAX_COORD_ABS
            || row[5] > MAX_COORD_ABS
        {
            return Err(PyValueError::new_err(
                "fill_find_round_pinch_bridges: invalid segment carve coordinate or radius",
            ));
        }
    }
    for row in rect_vec.chunks_exact(7) {
        if row[2] < 0.0
            || row[3] < 0.0
            || row[6] < 0.0
            || row[0].abs() > MAX_COORD_ABS
            || row[1].abs() > MAX_COORD_ABS
            || row[2] > MAX_COORD_ABS
            || row[3] > MAX_COORD_ABS
            || row[6] > MAX_COORD_ABS
        {
            return Err(PyValueError::new_err(
                "fill_find_round_pinch_bridges: invalid rect carve coordinate, halfsize, or radius",
            ));
        }
    }

    let mut discs: FxHashMap<(i64, i64), (f64, f64, f64)> = FxHashMap::default();
    let mut disc_order: Vec<(i64, i64)> = Vec::new();
    let mut pieces: FxHashSet<((i64, i64), (i64, i64))> = FxHashSet::default();

    for row in seg_vec.chunks_exact(6) {
        let (ax, ay, bx, by, re, r) = (row[0], row[1], row[2], row[3], row[4] != 0.0, row[5]);
        if !re {
            continue;
        }
        let ka = (round6_key(ax), round6_key(ay));
        let kb = (round6_key(bx), round6_key(by));
        let pa = (round6(ax), round6(ay));
        let pb = (round6(bx), round6(by));
        for (key, pt) in [(ka, pa), (kb, pb)] {
            match discs.get_mut(&key) {
                Some(entry) => {
                    if r > entry.2 {
                        entry.2 = r;
                    }
                }
                None => {
                    discs.insert(key, (pt.0, pt.1, r));
                    disc_order.push(key);
                }
            }
        }
        if ka != kb {
            pieces.insert((ka, kb));
            pieces.insert((kb, ka));
        }
    }

    if disc_order.len() < 2 {
        return Ok(Vec::new());
    }

    let n_discs = disc_order.len();
    let mut keys_xy: Vec<(f64, f64)> = Vec::with_capacity(n_discs);
    let mut rad: Vec<f64> = Vec::with_capacity(n_discs);
    for &k in &disc_order {
        let (x, y, r) = discs[&k];
        keys_xy.push((x, y));
        rad.push(r + er + arc_surplus);
    }

    // 90th percentile radius (same partition as numpy.percentile(rad, 90))
    let mut rad_sorted = rad.clone();
    rad_sorted.sort_by(|a, b| a.total_cmp(b));
    let idx_f = 0.90 * ((n_discs - 1) as f64);
    let lo_i = idx_f.floor() as usize;
    let hi_i = idx_f.ceil() as usize;
    let frac = idx_f - (lo_i as f64);
    let rcut = rad_sorted[lo_i] + frac * (rad_sorted[hi_i] - rad_sorted[lo_i]);
    let rmax = rad_sorted[n_discs - 1];

    let g_cell = (2.0 * rcut + pinch_band).max(1e-6);
    let inv_g = 1.0 / g_cell;
    let mut grid: FxHashMap<(i64, i64), Vec<usize>> = FxHashMap::default();
    let mut big: Vec<usize> = Vec::new();
    for n in 0..n_discs {
        if rad[n] > rcut {
            big.push(n);
        } else {
            let (x, y) = keys_xy[n];
            let gx = checked_grid_floor(x * inv_g)?;
            let gy = checked_grid_floor(y * inv_g)?;
            grid.entry((gx, gy)).or_default().push(n);
        }
    }

    let mut cands: Vec<(usize, usize, f64, f64, f64)> = Vec::new();
    let mut push_pair = |a: usize, b: usize| {
        let (xa, ya) = keys_xy[a];
        let (xb, yb) = keys_xy[b];
        let ra = rad[a];
        let rb = rad[b];
        let d = (xb - xa).hypot(yb - ya);
        if d <= (ra - rb).abs() || d >= ra + rb + pinch_band {
            return;
        }
        if pieces.contains(&(disc_order[a], disc_order[b])) {
            return;
        }
        let (xs, ys) = if d >= ra + rb {
            (ra + (d - ra - rb) * 0.5, 0.0)
        } else {
            let xs = (d * d + ra * ra - rb * rb) / (2.0 * d);
            let ys = (ra * ra - xs * xs).max(0.0).sqrt();
            if ys >= er {
                return;
            }
            (xs, ys)
        };
        cands.push((a, b, d, xs, ys));
    };

    for (&(gx, gy), members) in &grid {
        for &(dx, dy) in &[(0i64, 0i64), (1, -1), (1, 0), (1, 1), (0, 1)] {
            if let (Some(nx), Some(ny)) = (gx.checked_add(dx), gy.checked_add(dy)) {
                if let Some(others) = grid.get(&(nx, ny)) {
                    for &a in members {
                        for &b in others {
                            if (dx, dy) != (0, 0) || b > a {
                                push_pair(a, b);
                            }
                        }
                    }
                }
            }
        }
    }

    let gb_cell = (2.0 * rmax + pinch_band).max(1e-6);
    let inv_gb = 1.0 / gb_cell;
    let mut bgrid: FxHashMap<(i64, i64), Vec<usize>> = FxHashMap::default();
    for (j, &b) in big.iter().enumerate() {
        let (x, y) = keys_xy[b];
        let bx = checked_grid_floor(x * inv_gb)?;
        let by = checked_grid_floor(y * inv_gb)?;
        bgrid.entry((bx, by)).or_default().push(j);
    }
    for (i, &a) in big.iter().enumerate() {
        let (xa, ya) = keys_xy[a];
        let k_f = ((rad[a] + rcut + pinch_band) * inv_g).ceil();
        let gx = checked_grid_floor(xa * inv_g)?;
        let gy = checked_grid_floor(ya * inv_g)?;
        let side_cells = if k_f.is_finite() && k_f >= 0.0 && k_f <= 1024.0 {
            let k = k_f as i64;
            let side = (2 * k + 1) as usize;
            if side.saturating_mul(side) <= grid.len() {
                Some(k)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(k) = side_cells {
            if let (Some(ix0), Some(ix1), Some(iy0), Some(iy1)) = (
                gx.checked_sub(k),
                gx.checked_add(k),
                gy.checked_sub(k),
                gy.checked_add(k),
            ) {
                for ix in ix0..=ix1 {
                    for iy in iy0..=iy1 {
                        if let Some(bucket) = grid.get(&(ix, iy)) {
                            for &b in bucket {
                                push_pair(a, b);
                            }
                        }
                    }
                }
            }
        } else {
            // Bounded O(|grid|) scan when a single giant disc spans more cells than occupied buckets
            let k_lim = if k_f.is_finite() && k_f >= 0.0 && k_f <= MAX_GRID_COORD {
                k_f as i64
            } else {
                i64::MAX / 2
            };
            for (&(ix, iy), bucket) in &grid {
                if (ix - gx).abs() <= k_lim && (iy - gy).abs() <= k_lim {
                    for &b in bucket {
                        push_pair(a, b);
                    }
                }
            }
        }
        let bx = checked_grid_floor(xa * inv_gb)?;
        let by = checked_grid_floor(ya * inv_gb)?;
        for dx in -1i64..=1 {
            for dy in -1i64..=1 {
                if let (Some(ix), Some(iy)) = (bx.checked_add(dx), by.checked_add(dy)) {
                    if let Some(bucket) = bgrid.get(&(ix, iy)) {
                        for &j in bucket {
                            if j > i {
                                let b = big[j];
                                let (xb, yb) = keys_xy[b];
                                if (xb - xa).hypot(yb - ya) < rad[a] + rmax + pinch_band {
                                    push_pair(a, b);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if cands.is_empty() {
        return Ok(Vec::new());
    }

    // Build 1.0mm spatial index over all carves with checked i64 bounds & span caps
    let total_carves = seg_vec.len() / 6 + rect_vec.len() / 7;
    if total_carves > u32::MAX as usize {
        return Err(PyValueError::new_err(
            "fill_find_round_pinch_bridges: too many carve items",
        ));
    }
    let mut items: Vec<CarveItem> = Vec::with_capacity(total_carves);
    let mut index: FxHashMap<(i64, i64), Vec<u32>> = FxHashMap::default();
    let mut total_inserts: usize = 0;

    for row in seg_vec.chunks_exact(6) {
        let (ax, ay, bx, by, re, r) = (row[0], row[1], row[2], row[3], row[4] != 0.0, row[5]);
        let idx = items.len() as u32;
        items.push(CarveItem::Seg {
            ax,
            ay,
            bx,
            by,
            round_ends: re,
            r,
        });
        let m = r + er + pinch_reach;
        let ix0 = checked_grid_floor(ax.min(bx) - m)?;
        let ix1 = checked_grid_floor(ax.max(bx) + m)?;
        let iy0 = checked_grid_floor(ay.min(by) - m)?;
        let iy1 = checked_grid_floor(ay.max(by) + m)?;
        let span_x = (ix1 as i128) - (ix0 as i128) + 1;
        let span_y = (iy1 as i128) - (iy0 as i128) + 1;
        let n_cells = span_x.saturating_mul(span_y);
        if n_cells > MAX_CELLS_PER_ITEM
            || total_inserts.saturating_add(n_cells as usize) > MAX_TOTAL_INDEX_INSERTS
        {
            return Err(PyValueError::new_err(
                "fill_find_round_pinch_bridges: carve spatial index span exceeds limit",
            ));
        }
        total_inserts += n_cells as usize;
        for ix in ix0..=ix1 {
            for iy in iy0..=iy1 {
                index.entry((ix, iy)).or_default().push(idx);
            }
        }
    }
    for row in rect_vec.chunks_exact(7) {
        let (px, py, hx, hy, ca, sa, r) =
            (row[0], row[1], row[2], row[3], row[4], row[5], row[6]);
        let idx = items.len() as u32;
        items.push(CarveItem::Rect {
            px,
            py,
            hx,
            hy,
            ca,
            sa,
            r,
        });
        let (bx0, by0, bx1, by1) = if ca == 1.0 && sa == 0.0 {
            (px - hx, py - hy, px + hx, py + hy)
        } else {
            let reach = hx.hypot(hy);
            (px - reach, py - reach, px + reach, py + reach)
        };
        let m = r + er + pinch_reach;
        let ix0 = checked_grid_floor(bx0 - m)?;
        let ix1 = checked_grid_floor(bx1 + m)?;
        let iy0 = checked_grid_floor(by0 - m)?;
        let iy1 = checked_grid_floor(by1 + m)?;
        let span_x = (ix1 as i128) - (ix0 as i128) + 1;
        let span_y = (iy1 as i128) - (iy0 as i128) + 1;
        let n_cells = span_x.saturating_mul(span_y);
        if n_cells > MAX_CELLS_PER_ITEM
            || total_inserts.saturating_add(n_cells as usize) > MAX_TOTAL_INDEX_INSERTS
        {
            return Err(PyValueError::new_err(
                "fill_find_round_pinch_bridges: carve spatial index span exceeds limit",
            ));
        }
        total_inserts += n_cells as usize;
        for ix in ix0..=ix1 {
            for iy in iy0..=iy1 {
                index.entry((ix, iy)).or_default().push(idx);
            }
        }
    }

    let mut out: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    for (a, b, d, xs, ys) in cands {
        let (xa, ya) = keys_xy[a];
        let (xb, yb) = keys_xy[b];
        let ux = (xb - xa) / d;
        let uy = (yb - ya) / d;
        let px = xa + ux * xs;
        let py = ya + uy * xs;
        let da = (px - xa).hypot(py - ya);
        let db = (px - xb).hypot(py - yb);
        let mut slack = pinch_reach;
        let qx = checked_grid_floor(px)?;
        let qy = checked_grid_floor(py)?;
        if let Some(bucket) = index.get(&(qx, qy)) {
            for &k in bucket {
                match items[k as usize] {
                    CarveItem::Seg {
                        ax,
                        ay,
                        bx,
                        by,
                        round_ends,
                        r,
                    } => {
                        let gd = seg_dist(ax, ay, bx, by, px, py);
                        let sk = gd - r - er;
                        if sk >= slack {
                            continue;
                        }
                        if round_ends {
                            let ea = ((ax - xa).abs() < 1e-6 && (ay - ya).abs() < 1e-6)
                                || ((bx - xa).abs() < 1e-6 && (by - ya).abs() < 1e-6);
                            let eb = ((ax - xb).abs() < 1e-6 && (ay - yb).abs() < 1e-6)
                                || ((bx - xb).abs() < 1e-6 && (by - yb).abs() < 1e-6);
                            if (ea && gd >= da - 1e-9) || (eb && gd >= db - 1e-9) {
                                continue;
                            }
                        }
                        slack = sk;
                        if slack <= ys {
                            break;
                        }
                    }
                    CarveItem::Rect {
                        px: rpx,
                        py: rpy,
                        hx,
                        hy,
                        ca,
                        sa,
                        r,
                    } => {
                        let sk = rect_dist(rpx, rpy, hx, hy, ca, sa, px, py) - r - er;
                        if sk < slack {
                            slack = sk;
                            if slack <= ys {
                                break;
                            }
                        }
                    }
                }
            }
        }
        if slack > ys {
            out.push((px, py, ux, uy, slack));
        }
    }
    Ok(out)
}


/// Safely read an arbitrary (possibly strided/sliced) 2D NumPy `bool` array
/// into a dense row-major `Vec<u8>` of `0u8`/`1u8` (never creating `&bool` over
/// raw NumPy buffers, preventing Rust bool validity UB).
fn read_bool_2d_strided_u8(
    py: Python<'_>,
    arr: &Bound<'_, PyUntypedArray>,
    name: &str,
) -> PyResult<(usize, usize, Vec<u8>)> {
    if arr.ndim() != 2 {
        return Err(PyValueError::new_err(format!("{name}: expected 2D bool array")));
    }
    if !arr.dtype().is_equiv_to(&dtype::<bool>(py)) {
        return Err(PyValueError::new_err(format!("{name}: expected bool dtype")));
    }
    let shape = arr.shape();
    let (h, w) = (shape[0], shape[1]);
    let total = h
        .checked_mul(w)
        .ok_or_else(|| PyValueError::new_err(format!("{name}: shape overflow")))?;
    let mut out = vec![0u8; total];
    if total == 0 {
        return Ok((h, w, out));
    }
    let raw = arr.as_array_ptr();
    let (base_ptr, s0, s1) = unsafe {
        let p = (*raw).data as *const u8;
        let strides = (*raw).strides;
        (p, *strides.offset(0), *strides.offset(1))
    };
    if base_ptr.is_null() {
        return Err(PyValueError::new_err(format!("{name}: null data pointer")));
    }
    if s1 == 1 {
        // Common case: C-order array or 2D slice of C-order array (rows are contiguous).
        for r in 0..h {
            let row_ptr = unsafe { base_ptr.offset((r as isize) * s0) };
            let src = unsafe { std::slice::from_raw_parts(row_ptr, w) };
            let dst = &mut out[r * w..(r + 1) * w];
            for c in 0..w {
                dst[c] = u8::from(src[c] != 0);
            }
        }
    } else {
        for r in 0..h {
            let row_off = (r as isize) * s0;
            let dst = &mut out[r * w..(r + 1) * w];
            for c in 0..w {
                let v = unsafe { *base_ptr.offset(row_off + (c as isize) * s1) };
                dst[c] = u8::from(v != 0);
            }
        }
    }
    Ok((h, w, out))
}

/// Core bitpacked 4-neighbour capped erosion matching `plane_fragility._erode_depth`
/// bit-for-bit, including border cells (row 0 / H-1 / col 0 / W-1 do not erode
/// against out-of-bounds).
fn erode_depth_core(mask_u8: &[u8], h: usize, w: usize, depth: usize) -> Vec<i16> {
    let mut dist = vec![0i16; h * w];
    if h == 0 || w == 0 || depth == 0 {
        return dist;
    }
    let words = (w + 63) >> 6;
    let mut cur = vec![0u64; h * words];
    let mut next = vec![0u64; h * words];
    for r in 0..h {
        let row = &mask_u8[r * w..(r + 1) * w];
        let c_row = &mut cur[r * words..(r + 1) * words];
        for (c, &v) in row.iter().enumerate() {
            if v != 0 {
                c_row[c >> 6] |= 1u64 << (c & 63);
            }
        }
    }
    let last_word_idx = words - 1;
    let last_bit_mask = 1u64 << ((w - 1) & 63);

    for d in 1..=depth {
        let d_val = d as i16;
        let mut any_inner = 0u64;
        for r in 0..h {
            let r_off = r * words;
            let up_off = if r > 0 { (r - 1) * words } else { 0 };
            let dn_off = if r + 1 < h { (r + 1) * words } else { 0 };
            let has_up = r > 0;
            let has_dn = r + 1 < h;
            let mut prev_word = 0u64;
            for wi in 0..words {
                let cw = cur[r_off + wi];
                let up = if has_up { cur[up_off + wi] } else { !0u64 };
                let dn = if has_dn { cur[dn_off + wi] } else { !0u64 };
                let left = if wi == 0 {
                    (cw << 1) | 1u64
                } else {
                    (cw << 1) | (prev_word >> 63)
                };
                let right = if wi < last_word_idx {
                    (cw >> 1) | (cur[r_off + wi + 1] << 63)
                } else {
                    (cw >> 1) | last_bit_mask
                };
                prev_word = cw;
                let inner_w = cw & up & dn & left & right;
                next[r_off + wi] = inner_w;
                any_inner |= inner_w;
                let mut band_w = cw & !inner_w;
                if band_w != 0 {
                    let base_col = (wi << 6) + r * w;
                    while band_w != 0 {
                        let bit = band_w.trailing_zeros() as usize;
                        dist[base_col + bit] = d_val;
                        band_w &= band_w - 1;
                    }
                }
            }
        }
        std::mem::swap(&mut cur, &mut next);
        if any_inner == 0 {
            break;
        }
    }
    dist
}

/// Bitpacked 4-neighbour capped erosion distance (`int16`), bit-exact with
/// `plane_fragility._erode_depth`. Accepts any 2D bool array or strided slice.
#[pyfunction]
pub fn erode_depth_rs<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyUntypedArray>,
    depth: isize,
) -> PyResult<Bound<'py, PyArray2<i16>>> {
    if depth < 0 {
        let (h, w, _) = read_bool_2d_strided_u8(py, mask, "erode_depth_rs.mask")?;
        let arr = Array2::<i16>::zeros((h, w));
        return Ok(arr.into_pyarray(py));
    }
    let depth_u = depth as usize;
    if depth_u > i16::MAX as usize {
        return Err(PyValueError::new_err(
            "erode_depth_rs: depth exceeds i16::MAX",
        ));
    }
    let (h, w, mask_u8) = read_bool_2d_strided_u8(py, mask, "erode_depth_rs.mask")?;
    let dist = erode_depth_core(&mask_u8, h, w, depth_u);
    let arr = Array2::from_shape_vec((h, w), dist)
        .map_err(|_| PyValueError::new_err("erode_depth_rs: shape mismatch"))?;
    Ok(arr.into_pyarray(py))
}

/// Exact integer floor-sqrt of `r^2 - dj^2` (matching `dj^2 + di^2 <= r^2`).
#[inline(always)]
fn disc_row_half_width(r2: i64, dj: i64) -> i64 {
    let rem = r2 - dj * dj;
    if rem <= 0 {
        return 0;
    }
    let mut di = (rem as f64).sqrt() as i64;
    while (di + 1).saturating_mul(di + 1) <= rem {
        di += 1;
    }
    while di.saturating_mul(di) > rem {
        di -= 1;
    }
    di
}

const DISC_CACHE_MAX_R: i32 = 4096;

#[inline]
fn disc_half_widths(r: i32, cache: &mut FxHashMap<i32, Vec<i32>>) -> &[i32] {
    cache.entry(r).or_insert_with(|| {
        let r64 = r as i64;
        let r2 = r64 * r64;
        let len = (2 * r + 1) as usize;
        let mut hw = Vec::with_capacity(len);
        for dj in -r64..=r64 {
            hw.push(disc_row_half_width(r2, dj) as i32);
        }
        hw
    })
}

/// CPython 3.9 `math.hypot(x, y)` bit-exact 2-arg norm (`max * sqrt(1 + (min/max)^2)`),
/// avoiding 1-ULP discrepancies against platform `libm::hypot`.
#[inline]
fn py_hypot_2(x: f64, y: f64) -> f64 {
    let mut a = x.abs();
    let mut b = y.abs();
    if a < b {
        std::mem::swap(&mut a, &mut b);
    }
    if a == 0.0 {
        return 0.0;
    }
    let r = b / a;
    a * (1.0 + r * r).sqrt()
}

#[inline]
fn stamp_disc_u8(
    win: &mut [u8],
    h: usize,
    w: usize,
    j: i64,
    i: i64,
    r: i32,
    disc_cache: &mut FxHashMap<i32, Vec<i32>>,
) {
    let r64 = r as i64;
    let h64 = h as i64;
    let w64 = w as i64;
    let j0 = (j - r64).max(0);
    let j1 = (j + r64 + 1).min(h64);
    let i0_clip = (i - r64).max(0);
    let i1_clip = (i + r64 + 1).min(w64);
    if j0 >= j1 || i0_clip >= i1_clip {
        return;
    }
    if r <= DISC_CACHE_MAX_R {
        let hw = disc_half_widths(r, disc_cache);
        for jj in j0..j1 {
            let dj = jj - j;
            let di_max = hw[(dj + r64) as usize] as i64;
            let c0 = (i - di_max).max(0);
            let c1 = (i + di_max + 1).min(w64);
            if c0 < c1 {
                let row_base = (jj as usize) * w;
                win[row_base + (c0 as usize)..row_base + (c1 as usize)].fill(0);
            }
        }
    } else {
        // M3: O(window_height) zero-allocation path for huge radii (no 2r+1 Vec OOM)
        let r2 = r64 * r64;
        for jj in j0..j1 {
            let dj = jj - j;
            let di_max = disc_row_half_width(r2, dj);
            let c0 = (i - di_max).max(0);
            let c1 = (i + di_max + 1).min(w64);
            if c0 < c1 {
                let row_base = (jj as usize) * w;
                win[row_base + (c0 as usize)..row_base + (c1 as usize)].fill(0);
            }
        }
    }
}

/// Core disc-carving routine matching `FragilityField._carve_window` bit-for-bit.
#[allow(clippy::too_many_arguments)]
fn carve_fragility_window_core(
    win: &mut [u8],
    h: usize,
    w: usize,
    segs: &[(f64, f64, f64, f64, f64)], // (start_x, start_y, end_x, end_y, width)
    vias: &[(f64, f64, f64)],           // (x, y, size)
    gx_off: i32,
    gy_off: i32,
    step: f64,
    carve_r_mm: f64,
    mx0: f64,
    mx1: f64,
    my0: f64,
    my1: f64,
) -> Result<(), &'static str> {
    if !step.is_finite()
        || step <= 0.0
        || !carve_r_mm.is_finite()
        || !mx0.is_finite()
        || !mx1.is_finite()
        || !my0.is_finite()
        || !my1.is_finite()
    {
        return Err("carve_fragility_window_rs: non-finite scalar parameter");
    }
    let inv_step = 1.0 / step;
    if !inv_step.is_finite() {
        return Err("carve_fragility_window_rs: inv_step overflow");
    }
    if h == 0 || w == 0 {
        return Ok(());
    }
    let gx_off_64 = gx_off as i64;
    let gy_off_64 = gy_off as i64;
    let mut disc_cache: FxHashMap<i32, Vec<i32>> = FxHashMap::default();

    for &(start_x, start_y, end_x, end_y, width) in segs {
        if !start_x.is_finite()
            || !start_y.is_finite()
            || !end_x.is_finite()
            || !end_y.is_finite()
            || !width.is_finite()
        {
            return Err("carve_fragility_window_rs: non-finite segment field");
        }
        let (sx0, sx1) = if start_x <= end_x {
            (start_x, end_x)
        } else {
            (end_x, start_x)
        };
        if sx1 < mx0 || sx0 > mx1 {
            continue;
        }
        let (sy0, sy1) = if start_y <= end_y {
            (start_y, end_y)
        } else {
            (end_y, start_y)
        };
        if sy1 < my0 || sy0 > my1 {
            continue;
        }
        let r_f = ((width / 2.0 + carve_r_mm) / step).round_ties_even();
        if !r_f.is_finite() || r_f > (i32::MAX / 2) as f64 || r_f < (i32::MIN / 2) as f64 {
            return Err("carve_fragility_window_rs: invalid segment carve radius");
        }
        let r = (r_f as i32).max(1);
        let dx = end_x - start_x;
        let dy = end_y - start_y;
        let n_f = py_hypot_2(dx, dy) / step;
        if !n_f.is_finite() || n_f < 0.0 || n_f > 10_000_000.0 {
            return Err("carve_fragility_window_rs: invalid segment sample count");
        }
        let n = (n_f as usize).max(1);
        let n_f64 = n as f64;
        let mut prev: Option<(i64, i64)> = None;
        for t in 0..=n {
            let tf = t as f64;
            let px = start_x + dx * tf / n_f64;
            let py = start_y + dy * tf / n_f64;
            let gi_f = (px * inv_step).round_ties_even();
            let gj_f = (py * inv_step).round_ties_even();
            if !gi_f.is_finite()
                || !gj_f.is_finite()
                || gi_f < (i64::MIN / 4) as f64
                || gi_f > (i64::MAX / 4) as f64
                || gj_f < (i64::MIN / 4) as f64
                || gj_f > (i64::MAX / 4) as f64
            {
                return Err("carve_fragility_window_rs: segment grid coord overflow");
            }
            let gi = gi_f as i64;
            let gj = gj_f as i64;
            if prev == Some((gi, gj)) {
                continue;
            }
            prev = Some((gi, gj));
            stamp_disc_u8(win, h, w, gj - gy_off_64, gi - gx_off_64, r, &mut disc_cache);
        }
    }

    for &(vx, vy, vsize) in vias {
        if !vx.is_finite() || !vy.is_finite() || !vsize.is_finite() {
            return Err("carve_fragility_window_rs: non-finite via field");
        }
        if !(mx0 <= vx && vx <= mx1 && my0 <= vy && vy <= my1) {
            continue;
        }
        let r_f = ((vsize / 2.0 + carve_r_mm) / step).round_ties_even();
        if !r_f.is_finite() || r_f > (i32::MAX / 2) as f64 || r_f < (i32::MIN / 2) as f64 {
            return Err("carve_fragility_window_rs: invalid via carve radius");
        }
        let r = (r_f as i32).max(1);
        let gi_f = (vx * inv_step).round_ties_even();
        let gj_f = (vy * inv_step).round_ties_even();
        if !gi_f.is_finite()
            || !gj_f.is_finite()
            || gi_f < (i64::MIN / 4) as f64
            || gi_f > (i64::MAX / 4) as f64
            || gj_f < (i64::MIN / 4) as f64
            || gj_f > (i64::MAX / 4) as f64
        {
            return Err("carve_fragility_window_rs: via grid coord overflow");
        }
        stamp_disc_u8(
            win,
            h,
            w,
            (gj_f as i64) - gy_off_64,
            (gi_f as i64) - gx_off_64,
            r,
            &mut disc_cache,
        );
    }

    Ok(())
}

/// Bit-exact Rust implementation of `FragilityField._carve_window`: clones the
/// (possibly strided) 2D bool `orig_win` slice and carves all foreign segments
/// and vias intersecting `[mx0..mx1] x [my0..my1]`.
#[pyfunction]
#[pyo3(signature = (orig_win, segs, vias, st_net_id, filter_layer, gx_off, gy_off, step, carve_r_mm, mx0, mx1, my0, my1))]
#[allow(clippy::too_many_arguments)]
pub fn carve_fragility_window_rs<'py>(
    py: Python<'py>,
    orig_win: &Bound<'py, PyUntypedArray>,
    segs: &Bound<'py, PyAny>,
    vias: &Bound<'py, PyAny>,
    st_net_id: i64,
    filter_layer: Option<&str>,
    gx_off: i32,
    gy_off: i32,
    step: f64,
    carve_r_mm: f64,
    mx0: f64,
    mx1: f64,
    my0: f64,
    my1: f64,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    if !step.is_finite()
        || step <= 0.0
        || !carve_r_mm.is_finite()
        || !mx0.is_finite()
        || !mx1.is_finite()
        || !my0.is_finite()
        || !my1.is_finite()
    {
        return Err(PyValueError::new_err(
            "carve_fragility_window_rs: non-finite scalar parameter",
        ));
    }
    let (h, w, mut win) =
        read_bool_2d_strided_u8(py, orig_win, "carve_fragility_window_rs.orig_win")?;
    if h == 0 || w == 0 {
        let arr = Array2::from_shape_vec((h, w), Vec::new())
            .map_err(|_| PyValueError::new_err("carve_fragility_window_rs: empty shape"))?;
        return Ok(arr.into_pyarray(py));
    }

    let k_nid = pyo3::intern!(py, "net_id");
    let k_layer = pyo3::intern!(py, "layer");
    let k_sx = pyo3::intern!(py, "start_x");
    let k_sy = pyo3::intern!(py, "start_y");
    let k_ex = pyo3::intern!(py, "end_x");
    let k_ey = pyo3::intern!(py, "end_y");
    let k_w = pyo3::intern!(py, "width");
    let k_x = pyo3::intern!(py, "x");
    let k_y = pyo3::intern!(py, "y");
    let k_sz = pyo3::intern!(py, "size");

    let mut seg_rows: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    let extract_seg = |item: &Bound<'py, PyAny>,
                       out: &mut Vec<(f64, f64, f64, f64, f64)>|
     -> PyResult<()> {
        let nid: i64 = item.getattr(k_nid)?.extract()?;
        if nid == st_net_id {
            return Ok(());
        }
        if let Some(fl) = filter_layer {
            let lay_obj = item.getattr(k_layer)?;
            let lay = lay_obj.downcast::<PyString>()?.to_cow()?;
            if lay.as_ref() != fl {
                return Ok(());
            }
        }
        let sx: f64 = item.getattr(k_sx)?.extract()?;
        let ex: f64 = item.getattr(k_ex)?.extract()?;
        if !sx.is_finite() || !ex.is_finite() {
            return Err(PyValueError::new_err("non-finite seg x"));
        }
        let (sx0, sx1) = if sx <= ex { (sx, ex) } else { (ex, sx) };
        if sx1 < mx0 || sx0 > mx1 {
            return Ok(());
        }
        let sy: f64 = item.getattr(k_sy)?.extract()?;
        let ey: f64 = item.getattr(k_ey)?.extract()?;
        if !sy.is_finite() || !ey.is_finite() {
            return Err(PyValueError::new_err("non-finite seg y"));
        }
        let (sy0, sy1) = if sy <= ey { (sy, ey) } else { (ey, sy) };
        if sy1 < my0 || sy0 > my1 {
            return Ok(());
        }
        let sw: f64 = item.getattr(k_w)?.extract()?;
        if !sw.is_finite() {
            return Err(PyValueError::new_err("non-finite seg width"));
        }
        out.push((sx, sy, ex, ey, sw));
        Ok(())
    };
    if let Ok(lst) = segs.downcast::<PyList>() {
        seg_rows.reserve(lst.len().min(64));
        for item in lst.iter() {
            extract_seg(&item, &mut seg_rows)?;
        }
    } else {
        for item_res in PyIterator::from_object(segs)? {
            let item = item_res?;
            extract_seg(&item, &mut seg_rows)?;
        }
    }

    let mut via_rows: Vec<(f64, f64, f64)> = Vec::new();
    let extract_via = |item: &Bound<'py, PyAny>, out: &mut Vec<(f64, f64, f64)>| -> PyResult<()> {
        let nid: i64 = item.getattr(k_nid)?.extract()?;
        if nid == st_net_id {
            return Ok(());
        }
        let vx: f64 = item.getattr(k_x)?.extract()?;
        let vy: f64 = item.getattr(k_y)?.extract()?;
        if !vx.is_finite() || !vy.is_finite() {
            return Err(PyValueError::new_err("non-finite via coord"));
        }
        if !(mx0 <= vx && vx <= mx1 && my0 <= vy && vy <= my1) {
            return Ok(());
        }
        let vsz: f64 = item.getattr(k_sz)?.extract()?;
        if !vsz.is_finite() {
            return Err(PyValueError::new_err("non-finite via size"));
        }
        out.push((vx, vy, vsz));
        Ok(())
    };
    if let Ok(lst) = vias.downcast::<PyList>() {
        via_rows.reserve(lst.len().min(64));
        for item in lst.iter() {
            extract_via(&item, &mut via_rows)?;
        }
    } else {
        for item_res in PyIterator::from_object(vias)? {
            let item = item_res?;
            extract_via(&item, &mut via_rows)?;
        }
    }

    carve_fragility_window_core(
        &mut win,
        h,
        w,
        &seg_rows,
        &via_rows,
        gx_off,
        gy_off,
        step,
        carve_r_mm,
        mx0,
        mx1,
        my0,
        my1,
    )
    .map_err(PyValueError::new_err)?;

    let out_bool: Vec<bool> = win.into_iter().map(|v| v != 0).collect();
    let arr = Array2::from_shape_vec((h, w), out_bool)
        .map_err(|_| PyValueError::new_err("carve_fragility_window_rs: shape mismatch"))?;
    Ok(arr.into_pyarray(py))
}


/// Wave 32A-1: Bit-exact Rust even-odd point-in-polygon mask matching
/// `check_connected.points_in_polygon_mask`.
#[pyfunction]
pub fn points_in_polygon_mask_rs<'py>(
    py: Python<'py>,
    xs: numpy::PyReadonlyArray1<'py, f64>,
    ys: numpy::PyReadonlyArray1<'py, f64>,
    poly: numpy::PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, numpy::PyArray1<bool>>> {
    let x_sl = xs.as_slice()?;
    let y_sl = ys.as_slice()?;
    let n_pts = x_sl.len().min(y_sl.len());
    let p_arr = poly.as_array();
    let n_poly = p_arr.nrows();
    let mut out = vec![false; n_pts];
    if n_poly < 3 || n_pts == 0 || p_arr.ncols() < 2 {
        return Ok(numpy::PyArray1::from_vec(py, out));
    }
    let mut px_v = Vec::with_capacity(n_poly);
    let mut py_v = Vec::with_capacity(n_poly);
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut all_finite = true;
    for i in 0..n_poly {
        let vx = p_arr[[i, 0]];
        let vy = p_arr[[i, 1]];
        px_v.push(vx);
        py_v.push(vy);
        if vx.is_finite() && vy.is_finite() {
            if vx < min_x { min_x = vx; }
            if vx > max_x { max_x = vx; }
            if vy < min_y { min_y = vy; }
            if vy > max_y { max_y = vy; }
        } else {
            all_finite = false;
        }
    }
    // Precompute rolled predecessor arrays (xj, yj) matching np.roll(P, 1)
    let mut xj_v = Vec::with_capacity(n_poly);
    let mut yj_v = Vec::with_capacity(n_poly);
    xj_v.push(px_v[n_poly - 1]);
    yj_v.push(py_v[n_poly - 1]);
    for i in 1..n_poly {
        xj_v.push(px_v[i - 1]);
        yj_v.push(py_v[i - 1]);
    }
    for k in 0..n_pts {
        let px = x_sl[k];
        let py_c = y_sl[k];
        if all_finite && px.is_finite() && py_c.is_finite()
            && (px < min_x || px > max_x || py_c < min_y || py_c > max_y)
        {
            continue;
        }
        let mut inside = false;
        for i in 0..n_poly {
            let yi = py_v[i];
            let yj = yj_v[i];
            if (yi > py_c) != (yj > py_c) {
                let xi = px_v[i];
                let xj = xj_v[i];
                let xint = (xj - xi) * (py_c - yi) / (yj - yi) + xi;
                if px < xint {
                    inside = !inside;
                }
            }
        }
        out[k] = inside;
    }
    Ok(numpy::PyArray1::from_vec(py, out))
}

/// Wave 32A-2: Batch Rust implementation of `ZoneFillModel.query_component`.
///
/// Returns `i32` array of length `xs.len()`:
///   - `-1`: masked out OR outside model coverage (maps to Python `None`)
///   - `0`:  in coverage, no fill component at/within probe radius
///   - `>0`: component label of nearest nonzero cell (ties to smallest label)
#[pyfunction]
#[pyo3(signature = (labels, x0, y0, cell, conservative, xs, ys, sizes, mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn query_zone_components_batch_rs<'py>(
    py: Python<'py>,
    labels: numpy::PyReadonlyArray2<'py, i32>,
    x0: f64,
    y0: f64,
    cell: f64,
    conservative: bool,
    xs: numpy::PyReadonlyArray1<'py, f64>,
    ys: numpy::PyReadonlyArray1<'py, f64>,
    sizes: numpy::PyReadonlyArray1<'py, f64>,
    mask: Option<numpy::PyReadonlyArray1<'py, bool>>,
) -> PyResult<Bound<'py, numpy::PyArray1<i32>>> {
    let x_sl = xs.as_slice()?;
    let y_sl = ys.as_slice()?;
    let sz_sl = sizes.as_slice()?;
    let n = x_sl.len().min(y_sl.len()).min(sz_sl.len());
    let mut out = vec![-1i32; n];
    let lbl = labels.as_array();
    let nx = lbl.nrows() as isize;
    let ny = lbl.ncols() as isize;
    if n == 0 || nx <= 0 || ny <= 0 || !cell.is_finite() || cell <= 0.0
        || !x0.is_finite() || !y0.is_finite()
    {
        return Ok(numpy::PyArray1::from_vec(py, out));
    }
    let mask_sl = match mask.as_ref() {
        Some(m) => Some(m.as_slice()?),
        None => None,
    };
    let lbl_contig = lbl.as_slice();
    let ny_u = ny as usize;

    for k in 0..n {
        if let Some(ms) = mask_sl {
            if k >= ms.len() || !ms[k] {
                continue;
            }
        }
        let fi = (x_sl[k] - x0) / cell;
        let fj = (y_sl[k] - y0) / cell;
        // Match Python `int((x - x0) / cell)` (truncation toward zero):
        // -0.99 -> 0 (in bounds), -1.0 -> -1 (out of bounds).
        if !fi.is_finite() || !fj.is_finite()
            || fi <= -1.0 || fj <= -1.0
            || fi >= (nx as f64) || fj >= (ny as f64)
        {
            continue;
        }
        let i = fi as isize;
        let j = fj as isize;
        if i < 0 || i >= nx || j < 0 || j >= ny {
            continue;
        }
        let own = if let Some(sl) = lbl_contig {
            sl[(i as usize) * ny_u + (j as usize)]
        } else {
            lbl[[i as usize, j as usize]]
        };
        let sz = if conservative { 0.0 } else { sz_sl[k] };
        let r: isize = if sz > 0.0 && sz.is_finite() {
            let rf = ((sz / 2.0) / cell).ceil();
            if rf >= (nx.max(ny) as f64) {
                nx.max(ny)
            } else {
                (rf as isize) + 1
            }
        } else {
            0
        };
        if r == 0 || own != 0 {
            out[k] = own;
            continue;
        }
        let i0 = (i - r).max(0);
        let i1 = (i + r + 1).min(nx);
        let j0 = (j - r).max(0);
        let j1 = (j + r + 1).min(ny);
        let mut best_d2: i64 = i64::MAX;
        let mut best_lbl: i32 = 0;
        if let Some(sl) = lbl_contig {
            for ii in i0..i1 {
                let di = (ii - i) as i64;
                let di2 = di * di;
                if di2 > best_d2 {
                    continue;
                }
                let row = &sl[(ii as usize) * ny_u..];
                for jj in j0..j1 {
                    let v = row[jj as usize];
                    if v != 0 {
                        let dj = (jj - j) as i64;
                        let d2 = di2 + dj * dj;
                        if d2 < best_d2 || (d2 == best_d2 && v < best_lbl) {
                            best_d2 = d2;
                            best_lbl = v;
                        }
                    }
                }
            }
        } else {
            for ii in i0..i1 {
                let di = (ii - i) as i64;
                let di2 = di * di;
                if di2 > best_d2 {
                    continue;
                }
                for jj in j0..j1 {
                    let v = lbl[[ii as usize, jj as usize]];
                    if v != 0 {
                        let dj = (jj - j) as i64;
                        let d2 = di2 + dj * dj;
                        if d2 < best_d2 || (d2 == best_d2 && v < best_lbl) {
                            best_d2 = d2;
                            best_lbl = v;
                        }
                    }
                }
            }
        }
        out[k] = best_lbl;
    }
    Ok(numpy::PyArray1::from_vec(py, out))
}



#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FillKernelErr {
    Value(&'static str),
    Memory(&'static str),
}

impl FillKernelErr {
    fn into_py(self) -> PyErr {
        match self {
            FillKernelErr::Value(m) => PyValueError::new_err(m),
            FillKernelErr::Memory(m) => PyMemoryError::new_err(m),
        }
    }
}

/// Upper bound (4 GiB) on any single Cartesian-grid allocation in fill kernels
/// so pathological axes raise `MemoryError` immediately instead of triggering
/// OS overcommit + OOM-killer during initialization.
const MAX_KERNEL_ALLOC_BYTES: usize = 4 * 1024 * 1024 * 1024;

#[inline]
fn try_alloc_vec<T: Clone>(len: usize, val: T) -> Result<Vec<T>, FillKernelErr> {
    let elem_sz = std::mem::size_of::<T>();
    if elem_sz > 0 {
        let bytes = len
            .checked_mul(elem_sz)
            .ok_or(FillKernelErr::Memory("allocation size overflow"))?;
        if bytes > MAX_KERNEL_ALLOC_BYTES || bytes > isize::MAX as usize {
            return Err(FillKernelErr::Memory("allocation exceeds safe kernel memory limit"));
        }
    }
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| FillKernelErr::Memory("out of memory allocating kernel buffer"))?;
    v.resize(len, val);
    Ok(v)
}

#[inline]
fn try_alloc_coords(len: usize, origin: f64, step: f64) -> Result<Vec<f64>, FillKernelErr> {
    let bytes = len
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or(FillKernelErr::Memory("coordinate buffer size overflow"))?;
    if bytes > MAX_KERNEL_ALLOC_BYTES || bytes > isize::MAX as usize {
        return Err(FillKernelErr::Memory("coordinate buffer exceeds safe kernel memory limit"));
    }
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| FillKernelErr::Memory("out of memory allocating coordinate buffer"))?;
    for i in 0..len {
        v.push(origin + (i as f64 + 0.5) * step);
    }
    Ok(v)
}

#[inline(always)]
fn check_win_1d_finite(lo: f64, hi: f64, origin: f64, step: f64) -> Result<(), FillKernelErr> {
    if lo.is_finite()
        && hi.is_finite()
        && ((lo - origin) / step).is_finite()
        && ((hi - origin) / step).is_finite()
    {
        Ok(())
    } else {
        Err(FillKernelErr::Value("window bound overflow"))
    }
}

/// IEEE-754 `np.maximum(v, 0.0)` equivalent that propagates NaN.
#[inline(always)]
fn nan_max0(v: f64) -> f64 {
    if v > 0.0 || v.is_nan() {
        v
    } else {
        0.0
    }
}

/// Core bit-exact rect/rotated-rect knock-out kernel matching `ZoneFillModel._stamp_ko` + `_geom_d2('r', ...)`.
/// Each row in `rects` is 11 f64s: `[px, py, hx, hy, ca, sa, bx0, by0, bx1, by1, R]`.
#[allow(clippy::too_many_arguments)]
fn fill_carve_rects_core(
    free: &mut [u8],
    nx: usize,
    ny: usize,
    mut core: Option<(&mut [u8], usize, usize)>,
    x0: f64,
    y0: f64,
    cell: f64,
    sub: usize,
    er: f64,
    rects: &[f64],
) -> Result<(), FillKernelErr> {
    let cxs = try_alloc_coords(nx, x0, cell)?;
    let cys = try_alloc_coords(ny, y0, cell)?;
    let fc = cell / (sub as f64);
    let (fxs, fys) = if let Some((_, fnx, fny)) = &core {
        (
            try_alloc_coords(*fnx, x0, fc)?,
            try_alloc_coords(*fny, y0, fc)?,
        )
    } else {
        (Vec::new(), Vec::new())
    };

    for row in rects.chunks_exact(11) {
        let (px, py, hx, hy, ca, sa) = (row[0], row[1], row[2], row[3], row[4], row[5]);
        let (bx0, by0, bx1, by1, r) = (row[6], row[7], row[8], row[9], row[10]);
        let r2 = r * r;
        let axis_aligned = ca == 1.0 && sa == 0.0;

        if core.is_none() || sub > 1 {
            let (i0, i1) = win_1d(bx0 - r, bx1 + r, x0, cell, nx);
            let (j0, j1) = win_1d(by0 - r, by1 + r, y0, cell, ny);
            if i0 < i1 && j0 < j1 {
                if axis_aligned {
                    for i in i0..i1 {
                        let ox = nan_max0((cxs[i] - px).abs() - hx);
                        let ox2 = ox * ox;
                        let row_off = i * ny;
                        for j in j0..j1 {
                            let idx = row_off + j;
                            if free[idx] == 0 {
                                continue;
                            }
                            let oy = nan_max0((cys[j] - py).abs() - hy);
                            if !(ox2 + oy * oy >= r2) {
                                free[idx] = 0;
                            }
                        }
                    }
                } else {
                    for i in i0..i1 {
                        let dx = cxs[i] - px;
                        let dx_ca = dx * ca;
                        let neg_dx_sa = -dx * sa;
                        let row_off = i * ny;
                        for j in j0..j1 {
                            let idx = row_off + j;
                            if free[idx] == 0 {
                                continue;
                            }
                            let dy = cys[j] - py;
                            let ox = nan_max0((dx_ca + dy * sa).abs() - hx);
                            let oy = nan_max0((neg_dx_sa + dy * ca).abs() - hy);
                            if !(ox * ox + oy * oy >= r2) {
                                free[idx] = 0;
                            }
                        }
                    }
                }
            }
        }

        if let Some((ref mut cbuf, fnx, fny)) = core {
            let rc = r + er;
            let rc2 = rc * rc;
            let (i0, i1) = win_1d(bx0 - rc, bx1 + rc, x0, fc, fnx);
            let (j0, j1) = win_1d(by0 - rc, by1 + rc, y0, fc, fny);
            if i0 < i1 && j0 < j1 {
                let also_free = sub == 1;
                if axis_aligned {
                    for i in i0..i1 {
                        let ox = nan_max0((fxs[i] - px).abs() - hx);
                        let ox2 = ox * ox;
                        let row_off = i * fny;
                        for j in j0..j1 {
                            let idx = row_off + j;
                            if cbuf[idx] == 0 && (!also_free || free[idx] == 0) {
                                continue;
                            }
                            let oy = nan_max0((fys[j] - py).abs() - hy);
                            let d2 = ox2 + oy * oy;
                            if !(d2 >= rc2) {
                                cbuf[idx] = 0;
                            }
                            if also_free && !(d2 >= r2) {
                                free[idx] = 0;
                            }
                        }
                    }
                } else {
                    for i in i0..i1 {
                        let dx = fxs[i] - px;
                        let dx_ca = dx * ca;
                        let neg_dx_sa = -dx * sa;
                        let row_off = i * fny;
                        for j in j0..j1 {
                            let idx = row_off + j;
                            if cbuf[idx] == 0 && (!also_free || free[idx] == 0) {
                                continue;
                            }
                            let dy = fys[j] - py;
                            let ox = nan_max0((dx_ca + dy * sa).abs() - hx);
                            let oy = nan_max0((neg_dx_sa + dy * ca).abs() - hy);
                            let d2 = ox * ox + oy * oy;
                            if !(d2 >= rc2) {
                                cbuf[idx] = 0;
                            }
                            if also_free && !(d2 >= r2) {
                                free[idx] = 0;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Bit-exact Rust batch knock-out for rectangular / rotated-rectangular pads & keepouts.
///
/// Mutates `free` (and `core` if provided) in place.
/// `rects`: `(N, 11)` float64 `[px, py, hx, hy, ca, sa, bx0, by0, bx1, by1, R]`.
/// Contract: `hx >= 0`, `hy >= 0`, `bx0 <= bx1`, `by0 <= by1`, `R >= 0`, all finite,
/// and all expanded window coordinates / normalized grid indices must be finite.
#[pyfunction]
#[pyo3(signature = (free, core, x0, y0, cell, sub, er, rects))]
#[allow(clippy::too_many_arguments)]
pub fn fill_carve_rects(
    py: Python<'_>,
    free: &Bound<'_, PyAny>,
    core: Option<&Bound<'_, PyAny>>,
    x0: f64,
    y0: f64,
    cell: f64,
    sub: usize,
    er: f64,
    rects: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if !x0.is_finite()
        || !y0.is_finite()
        || !cell.is_finite()
        || cell <= 0.0
        || !(1.0 / cell).is_finite()
        || sub == 0
        || sub > 16
        || !er.is_finite()
        || er < 0.0
    {
        return Err(PyValueError::new_err(
            "fill_carve_rects: invalid grid parameters",
        ));
    }
    let rect_vec = extract_f64_2d_vec(py, rects, "rects", 11)?;
    let fc_chk = cell / (sub as f64);
    for row in rect_vec.chunks_exact(11) {
        let (hx, hy, bx0, by0, bx1, by1, r) =
            (row[2], row[3], row[6], row[7], row[8], row[9], row[10]);
        if hx < 0.0 || hy < 0.0 {
            return Err(PyValueError::new_err(
                "fill_carve_rects: negative rectangle half-extent",
            ));
        }
        if bx0 > bx1 || by0 > by1 {
            return Err(PyValueError::new_err(
                "fill_carve_rects: inverted rectangle bounding box",
            ));
        }
        if r < 0.0 {
            return Err(PyValueError::new_err(
                "fill_carve_rects: negative rectangle radius",
            ));
        }
        if core.is_none() || sub > 1 {
            check_win_1d_finite(bx0 - r, bx1 + r, x0, cell).map_err(FillKernelErr::into_py)?;
            check_win_1d_finite(by0 - r, by1 + r, y0, cell).map_err(FillKernelErr::into_py)?;
        }
        if core.is_some() {
            let rc = r + er;
            if !rc.is_finite() {
                return Err(PyValueError::new_err(
                    "fill_carve_rects: eroded radius overflow",
                ));
            }
            check_win_1d_finite(bx0 - rc, bx1 + rc, x0, fc_chk).map_err(FillKernelErr::into_py)?;
            check_win_1d_finite(by0 - rc, by1 + rc, y0, fc_chk).map_err(FillKernelErr::into_py)?;
        }
    }

    let free_typed = free
        .downcast::<PyArray2<bool>>()
        .map_err(|_| PyValueError::new_err("free: expected 2D bool NumPy array"))?;
    if !is_c_writable_bool_2d(free_typed.as_untyped()) {
        return Err(PyValueError::new_err(
            "free: must be C-contiguous writable 2D bool array",
        ));
    }
    let nx = free_typed.shape()[0];
    let ny = free_typed.shape()[1];
    let free_len = nx
        .checked_mul(ny)
        .ok_or_else(|| PyValueError::new_err("free: shape overflow"))?;
    let free_ptr = unsafe { (*free_typed.as_array_ptr()).data as *mut u8 };

    let core_info = if let Some(c_obj) = core {
        let c_typed = c_obj
            .downcast::<PyArray2<bool>>()
            .map_err(|_| PyValueError::new_err("core: expected 2D bool NumPy array"))?;
        if !is_c_writable_bool_2d(c_typed.as_untyped()) {
            return Err(PyValueError::new_err(
                "core: must be C-contiguous writable 2D bool array",
            ));
        }
        let fnx = nx
            .checked_mul(sub)
            .ok_or_else(|| PyValueError::new_err("core: shape overflow"))?;
        let fny = ny
            .checked_mul(sub)
            .ok_or_else(|| PyValueError::new_err("core: shape overflow"))?;
        if c_typed.shape()[0] != fnx || c_typed.shape()[1] != fny {
            return Err(PyValueError::new_err(format!(
                "core: expected shape ({fnx}, {fny}), got ({}, {})",
                c_typed.shape()[0],
                c_typed.shape()[1]
            )));
        }
        let c_len = fnx
            .checked_mul(fny)
            .ok_or_else(|| PyValueError::new_err("core: length overflow"))?;
        let c_ptr = unsafe { (*c_typed.as_array_ptr()).data as *mut u8 };
        if ptr_ranges_overlap(free_ptr as usize, free_len, c_ptr as usize, c_len) {
            return Err(PyValueError::new_err(
                "free and core must not alias overlapping memory",
            ));
        }
        Some((c_ptr, fnx, fny, c_len))
    } else {
        None
    };

    if rect_vec.is_empty() || free_len == 0 {
        return Ok(());
    }

    unsafe {
        let free_slice = std::slice::from_raw_parts_mut(free_ptr, free_len);
        let core_arg = core_info.map(|(cp, fnx, fny, c_len)| {
            (std::slice::from_raw_parts_mut(cp, c_len), fnx, fny)
        });
        fill_carve_rects_core(
            free_slice,
            nx,
            ny,
            core_arg,
            x0,
            y0,
            cell,
            sub,
            er,
            &rect_vec,
        )
        .map_err(FillKernelErr::into_py)?;
    }
    Ok(())
}

/// Validate a 1D f64 NumPy array is strictly C-contiguous, aligned, and finite, returning its slice.
fn read_1d_f64_finite<'a>(
    arr: &'a PyReadonlyArray1<'_, f64>,
    name: &str,
) -> PyResult<&'a [f64]> {
    let untyped = arr.as_untyped();
    if !is_strictly_aligned_c::<f64>(untyped) {
        return Err(PyValueError::new_err(format!("{name}: must be C-contiguous aligned float64")));
    }
    let sl = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name}: non-contiguous float64")))?;
    for &v in sl {
        if !v.is_finite() {
            return Err(PyValueError::new_err(format!("{name}: contains non-finite value")));
        }
    }
    Ok(sl)
}

/// Core bit-exact scanline even-odd polygon-inside test matching `obstacle_map._scanline_inside_rows`.
fn scanline_inside_rows_core(
    px_axis: &[f64],
    py_axis: &[f64],
    x1: &[f64],
    y1: &[f64],
    x2: &[f64],
    y2: &[f64],
) -> Result<Vec<bool>, FillKernelErr> {
    let nx = px_axis.len();
    let ny = py_axis.len();
    let n_edges = x1.len();
    let total = ny
        .checked_mul(nx)
        .ok_or(FillKernelErr::Memory("grid size overflow"))?;
    let mut out = try_alloc_vec(total, false)?;
    if nx == 0 || ny == 0 || n_edges == 0 {
        return Ok(out);
    }

    let mut px_asc = true;
    for i in 1..nx {
        if px_axis[i] < px_axis[i - 1] {
            px_asc = false;
            break;
        }
    }

    let mut safe_dy = Vec::new();
    safe_dy
        .try_reserve_exact(n_edges)
        .map_err(|_| FillKernelErr::Memory("out of memory allocating edge deltas"))?;
    let mut dx_arr = Vec::new();
    dx_arr
        .try_reserve_exact(n_edges)
        .map_err(|_| FillKernelErr::Memory("out of memory allocating edge deltas"))?;
    for e in 0..n_edges {
        let dy = y2[e] - y1[e];
        let sdy = if dy == 0.0 { 1.0 } else { dy };
        let dx = x2[e] - x1[e];
        if !sdy.is_finite() || !dx.is_finite() {
            return Err(FillKernelErr::Value("non-finite edge delta"));
        }
        safe_dy.push(sdy);
        dx_arr.push(dx);
    }

    let mut xi: Vec<f64> = Vec::with_capacity(32);
    for j in 0..ny {
        let py = py_axis[j];
        xi.clear();
        for e in 0..n_edges {
            if (y1[e] > py) != (y2[e] > py) {
                let x = dx_arr[e] * (py - y1[e]) / safe_dy[e] + x1[e];
                if !x.is_finite() {
                    return Err(FillKernelErr::Value("non-finite scanline intercept"));
                }
                xi.push(x);
            }
        }
        let m = xi.len();
        if m == 0 {
            continue;
        }
        xi.sort_unstable_by(f64::total_cmp);
        let row = &mut out[j * nx..(j + 1) * nx];
        if px_asc {
            let mut k = 0usize;
            for i in 0..nx {
                let px = px_axis[i];
                while k < m && xi[k] <= px {
                    k += 1;
                }
                row[i] = ((m - k) & 1) != 0;
            }
        } else {
            for i in 0..nx {
                let px = px_axis[i];
                let k = xi.partition_point(|&v| v <= px);
                row[i] = ((m - k) & 1) != 0;
            }
        }
    }
    Ok(out)
}

/// Wave 72B: Bit-exact Rust twin of `obstacle_map._scanline_inside_rows`.
#[pyfunction]
pub fn fill_scanline_inside_rows<'py>(
    py: Python<'py>,
    px_axis: PyReadonlyArray1<'py, f64>,
    py_axis: PyReadonlyArray1<'py, f64>,
    x1: PyReadonlyArray1<'py, f64>,
    y1: PyReadonlyArray1<'py, f64>,
    x2: PyReadonlyArray1<'py, f64>,
    y2: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray2<bool>>> {
    let pxs = read_1d_f64_finite(&px_axis, "px_axis")?;
    let pys = read_1d_f64_finite(&py_axis, "py_axis")?;
    let x1s = read_1d_f64_finite(&x1, "x1")?;
    let y1s = read_1d_f64_finite(&y1, "y1")?;
    let x2s = read_1d_f64_finite(&x2, "x2")?;
    let y2s = read_1d_f64_finite(&y2, "y2")?;
    let n = x1s.len();
    if y1s.len() != n || x2s.len() != n || y2s.len() != n {
        return Err(PyValueError::new_err("edge arrays must have equal length"));
    }
    let ny = pys.len();
    let nx = pxs.len();
    let out = scanline_inside_rows_core(pxs, pys, x1s, y1s, x2s, y2s)
        .map_err(FillKernelErr::into_py)?;
    let arr = Array2::from_shape_vec((ny, nx), out)
        .map_err(|e| PyValueError::new_err(format!("shape error: {e}")))?;
    Ok(arr.into_pyarray(py).unbind())
}

/// Core bit-exact banded edge-distance kernel matching `obstacle_map._banded_edge_distance_rows`.
fn banded_edge_distance_rows_core(
    px_axis: &[f64],
    py_axis: &[f64],
    x1: &[f64],
    y1: &[f64],
    x2: &[f64],
    y2: &[f64],
    threshold: f64,
) -> Result<Vec<f64>, FillKernelErr> {
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(FillKernelErr::Value(
            "threshold must be finite and non-negative",
        ));
    }
    let nx = px_axis.len();
    let ny = py_axis.len();
    let n_edges = x1.len();
    let total = ny
        .checked_mul(nx)
        .ok_or(FillKernelErr::Memory("grid size overflow"))?;
    // Require ascending axes (caller contract in _banded_edge_distance_rows).
    for i in 1..nx {
        if px_axis[i] < px_axis[i - 1] {
            return Err(FillKernelErr::Value("px_axis must be ascending"));
        }
    }
    for j in 1..ny {
        if py_axis[j] < py_axis[j - 1] {
            return Err(FillKernelErr::Value("py_axis must be ascending"));
        }
    }
    let mut out_sq = try_alloc_vec(total, f64::INFINITY)?;
    if nx == 0 || ny == 0 || n_edges == 0 {
        return Ok(out_sq);
    }

    for k in 0..n_edges {
        let (ex1, ey1, ex2, ey2) = (x1[k], y1[k], x2[k], y2[k]);
        let lo_x = ex1.min(ex2) - threshold;
        let hi_x = ex1.max(ex2) + threshold;
        let lo_y = ey1.min(ey2) - threshold;
        let hi_y = ey1.max(ey2) + threshold;
        if !(lo_x.is_finite() && hi_x.is_finite() && lo_y.is_finite() && hi_y.is_finite()) {
            return Err(FillKernelErr::Value("edge band overflow"));
        }
        let i0 = px_axis.partition_point(|&v| v < lo_x);
        let i1 = px_axis.partition_point(|&v| v <= hi_x);
        let j0 = py_axis.partition_point(|&v| v < lo_y);
        let j1 = py_axis.partition_point(|&v| v <= hi_y);
        if i0 >= i1 || j0 >= j1 {
            continue;
        }
        let dx_e = ex2 - ex1;
        let dy_e = ey2 - ey1;
        let seg_len_sq = dx_e * dx_e + dy_e * dy_e;
        if !seg_len_sq.is_finite() {
            return Err(FillKernelErr::Value("seg_len_sq overflow"));
        }
        if seg_len_sq < 1e-10 {
            for j in j0..j1 {
                let ddy = py_axis[j] - ey1;
                let ddy2 = ddy * ddy;
                let row = &mut out_sq[j * nx..j * nx + nx];
                for i in i0..i1 {
                    let ddx = px_axis[i] - ex1;
                    let d2 = ddx * ddx + ddy2;
                    if d2.is_nan() {
                        return Err(FillKernelErr::Value("distance produced NaN"));
                    }
                    if d2 < row[i] {
                        row[i] = d2;
                    }
                }
            }
        } else {
            for j in j0..j1 {
                let py = py_axis[j];
                let py_m = py - ey1;
                let py_dot = py_m * dy_e;
                let row = &mut out_sq[j * nx..j * nx + nx];
                for i in i0..i1 {
                    let px = px_axis[i];
                    let t_raw = ((px - ex1) * dx_e + py_dot) / seg_len_sq;
                    let t = if t_raw < 0.0 {
                        0.0
                    } else if t_raw > 1.0 {
                        1.0
                    } else {
                        t_raw
                    };
                    let cx = ex1 + t * dx_e;
                    let cy = ey1 + t * dy_e;
                    let ddx = px - cx;
                    let ddy = py - cy;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2.is_nan() {
                        return Err(FillKernelErr::Value("projection/distance produced NaN"));
                    }
                    if d2 < row[i] {
                        row[i] = d2;
                    }
                }
            }
        }
    }
    for v in &mut out_sq {
        if v.is_finite() {
            *v = v.sqrt();
        }
    }
    Ok(out_sq)
}

/// Wave 72B: Bit-exact Rust twin of `obstacle_map._banded_edge_distance_rows`.
#[pyfunction]
pub fn fill_banded_edge_distance_rows<'py>(
    py: Python<'py>,
    px_axis: PyReadonlyArray1<'py, f64>,
    py_axis: PyReadonlyArray1<'py, f64>,
    x1: PyReadonlyArray1<'py, f64>,
    y1: PyReadonlyArray1<'py, f64>,
    x2: PyReadonlyArray1<'py, f64>,
    y2: PyReadonlyArray1<'py, f64>,
    threshold: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let pxs = read_1d_f64_finite(&px_axis, "px_axis")?;
    let pys = read_1d_f64_finite(&py_axis, "py_axis")?;
    let x1s = read_1d_f64_finite(&x1, "x1")?;
    let y1s = read_1d_f64_finite(&y1, "y1")?;
    let x2s = read_1d_f64_finite(&x2, "x2")?;
    let y2s = read_1d_f64_finite(&y2, "y2")?;
    let n = x1s.len();
    if y1s.len() != n || x2s.len() != n || y2s.len() != n {
        return Err(PyValueError::new_err("edge arrays must have equal length"));
    }
    let ny = pys.len();
    let nx = pxs.len();
    let out = banded_edge_distance_rows_core(pxs, pys, x1s, y1s, x2s, y2s, threshold)
        .map_err(FillKernelErr::into_py)?;
    let arr = Array2::from_shape_vec((ny, nx), out)
        .map_err(|e| PyValueError::new_err(format!("shape error: {e}")))?;
    Ok(arr.into_pyarray(py).unbind())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_components_4_and_8_conn() {
        let mask = [
            1, 0, 0, 1,
            0, 1, 0, 1,
            0, 0, 0, 0,
            1, 1, 0, 1,
        ];
        let (l4, n4) = label_components_core(&mask, 4, 4, false);
        assert_eq!(n4, 5);
        assert_eq!(l4[0], 1);
        assert_eq!(l4[3], 2);
        assert_eq!(l4[5], 3);
        assert_eq!(l4[7], 2);
        assert_eq!(l4[12], 4);
        assert_eq!(l4[13], 4);
        assert_eq!(l4[15], 5);

        let (l8, n8) = label_components_core(&mask, 4, 4, true);
        assert_eq!(n8, 4);
        assert_eq!(l8[0], 1);
        assert_eq!(l8[5], 1);
        assert_eq!(l8[3], 2);
        assert_eq!(l8[7], 2);
    }

    #[test]
    fn carve_segs_matches_reference() {
        let (nx, ny, sub) = (24usize, 20usize, 2usize);
        let (x0, y0, cell, er) = (-1.0, 2.0, 0.05, 0.0495);
        let segs = [
            -0.5, 2.3, 0.1, 2.7, 0.18,
            -0.2, 2.5, -0.2, 2.5, 0.22,
        ];
        let mut free = vec![1u8; nx * ny];
        let mut core = vec![1u8; nx * sub * ny * sub];
        carve_segs_core(
            &mut free,
            nx,
            ny,
            Some((&mut core, nx * sub, ny * sub)),
            x0,
            y0,
            cell,
            sub,
            er,
            &segs,
        );
        let fc = cell / (sub as f64);
        for i in 0..nx {
            let x = x0 + (i as f64 + 0.5) * cell;
            for j in 0..ny {
                let y = y0 + (j as f64 + 0.5) * cell;
                let mut ok = true;
                for row in segs.chunks_exact(5) {
                    let d = seg_dist(row[0], row[1], row[2], row[3], x, y);
                    if !(d * d >= row[4] * row[4]) {
                        ok = false;
                    }
                }
                assert_eq!(free[i * ny + j] != 0, ok, "free mismatch at ({i},{j})");
            }
        }
        for i in 0..(nx * sub) {
            let x = x0 + (i as f64 + 0.5) * fc;
            for j in 0..(ny * sub) {
                let y = y0 + (j as f64 + 0.5) * fc;
                let mut ok = true;
                for row in segs.chunks_exact(5) {
                    let d = seg_dist(row[0], row[1], row[2], row[3], x, y);
                    let rc = row[4] + er;
                    if !(d * d >= rc * rc) {
                        ok = false;
                    }
                }
                assert_eq!(
                    core[i * ny * sub + j] != 0,
                    ok,
                    "core mismatch at ({i},{j})"
                );
            }
        }
    }

    #[test]
    fn wave29b_erode_depth_matches_reference_various_shapes() {
        let mut seed: u64 = 0x517C_C1B7_2722_0A95;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for &(h, w, depth) in &[
            (0usize, 0usize, 5usize),
            (1, 1, 5),
            (1, 65, 4),
            (5, 1, 4),
            (17, 63, 8),
            (19, 64, 10),
            (21, 65, 12),
            (23, 128, 15),
            (25, 131, 20),
            (15, 70, 0),
        ] {
            let mut mask = vec![0u8; h * w];
            for m in &mut mask {
                *m = u8::from((next_u64() % 100) < 78);
            }
            let got = erode_depth_core(&mask, h, w, depth);
            let mut exp = vec![0i16; h * w];
            let mut cur = mask.clone();
            for d in 1..=depth {
                let mut inner = cur.clone();
                for r in 0..h {
                    for c in 0..w {
                        let mut v = cur[r * w + c];
                        if r > 0 { v &= cur[(r - 1) * w + c]; }
                        if r + 1 < h { v &= cur[(r + 1) * w + c]; }
                        if c > 0 { v &= cur[r * w + (c - 1)]; }
                        if c + 1 < w { v &= cur[r * w + (c + 1)]; }
                        inner[r * w + c] = v;
                    }
                }
                let mut any = false;
                for idx in 0..h * w {
                    if cur[idx] != 0 && inner[idx] == 0 {
                        exp[idx] = d as i16;
                    }
                    if inner[idx] != 0 {
                        any = true;
                    }
                }
                cur = inner;
                if !any {
                    break;
                }
            }
            assert_eq!(got, exp, "erode_depth mismatch for ({h}, {w}, depth={depth})");
        }
    }

    #[test]
    fn wave29b_carve_fragility_window_matches_reference() {
        let (h, w) = (45usize, 52usize);
        let (gx_off, gy_off) = (100i32, 200i32);
        let step = 0.1f64;
        let inv_step = 1.0 / step;
        let carve_r_mm = 0.25f64;
        let mx0 = (gx_off as f64) * step - (carve_r_mm + 1.0);
        let mx1 = ((gx_off + w as i32) as f64) * step + (carve_r_mm + 1.0);
        let my0 = (gy_off as f64) * step - (carve_r_mm + 1.0);
        let my1 = ((gy_off + h as i32) as f64) * step + (carve_r_mm + 1.0);
        let segs = [
            (10.5, 20.5, 14.2, 23.8, 0.20),
            (12.0, 21.0, 12.0, 21.0, 0.15),
            (9.2, 22.0, 15.8, 22.0, 0.40),
            (50.0, 50.0, 55.0, 55.0, 0.20),
        ];
        let vias = [
            (11.35, 22.45, 0.45),
            (10.0, 20.0, 0.60),
            (80.0, 80.0, 0.45),
        ];
        let mut got = vec![1u8; h * w];
        carve_fragility_window_core(
            &mut got, h, w, &segs, &vias, gx_off, gy_off, step, carve_r_mm, mx0, mx1, my0, my1,
        ).unwrap();

        let mut exp = vec![1u8; h * w];
        let stamp_ref = |m: &mut [u8], j: i32, i: i32, r: i32| {
            let j0 = (j - r).max(0);
            let j1 = (j + r + 1).min(h as i32);
            let i0 = (i - r).max(0);
            let i1 = (i + r + 1).min(w as i32);
            for jj in j0..j1 {
                for ii in i0..i1 {
                    let dj = jj - j;
                    let di = ii - i;
                    if dj * dj + di * di <= r * r {
                        m[(jj as usize) * w + (ii as usize)] = 0;
                    }
                }
            }
        };
        for &(sx, sy, ex, ey, sw) in &segs {
            let (sx0, sx1) = if sx <= ex { (sx, ex) } else { (ex, sx) };
            if sx1 < mx0 || sx0 > mx1 { continue; }
            let (sy0, sy1) = if sy <= ey { (sy, ey) } else { (ey, sy) };
            if sy1 < my0 || sy0 > my1 { continue; }
            let r = (((sw / 2.0 + carve_r_mm) / step).round_ties_even() as i32).max(1);
            let dx = ex - sx;
            let dy = ey - sy;
            let n = ((dx.hypot(dy) / step) as usize).max(1);
            for t in 0..=n {
                let gi = ((sx + dx * (t as f64) / (n as f64)) * inv_step).round_ties_even() as i32;
                let gj = ((sy + dy * (t as f64) / (n as f64)) * inv_step).round_ties_even() as i32;
                stamp_ref(&mut exp, gj - gy_off, gi - gx_off, r);
            }
        }
        for &(vx, vy, vsz) in &vias {
            if !(mx0 <= vx && vx <= mx1 && my0 <= vy && vy <= my1) { continue; }
            let r = (((vsz / 2.0 + carve_r_mm) / step).round_ties_even() as i32).max(1);
            let gi = (vx * inv_step).round_ties_even() as i32;
            let gj = (vy * inv_step).round_ties_even() as i32;
            stamp_ref(&mut exp, gj - gy_off, gi - gx_off, r);
        }
        assert_eq!(got, exp);
    }

    #[test]
    fn wave72b_scanline_and_banded_edge_distance_exact() {
        // Concave polygon with horizontal, vertical, genuine diagonal, and zero-length edge
        let poly = [
            (0.0, 0.0), (10.0, 0.0), (10.0, 3.0), (6.0, 5.5), (4.0, 4.0),
            (4.0, 4.0), // degenerate zero-length edge
            (4.0, 10.0), (0.0, 10.0),
        ];
        let mut x1 = Vec::new();
        let mut y1 = Vec::new();
        let mut x2 = Vec::new();
        let mut y2 = Vec::new();
        for i in 0..poly.len() {
            let (ax, ay) = poly[i];
            let (bx, by) = poly[(i + 1) % poly.len()];
            x1.push(ax); y1.push(ay); x2.push(bx); y2.push(by);
        }
        let pxs: Vec<f64> = (-10..=60).map(|k| k as f64 * 0.25).collect();
        let pys: Vec<f64> = (-10..=60).map(|k| k as f64 * 0.25).collect();
        let inside = scanline_inside_rows_core(&pxs, &pys, &x1, &y1, &x2, &y2).unwrap();
        let nx = pxs.len();
        // Exact reference check across all grid points (including across diagonal edges)
        for (j, &py) in pys.iter().enumerate() {
            for (i, &px) in pxs.iter().enumerate() {
                let mut crossings = 0usize;
                for e in 0..x1.len() {
                    if (y1[e] > py) != (y2[e] > py) {
                        let xi = (x2[e] - x1[e]) * (py - y1[e]) / (y2[e] - y1[e]) + x1[e];
                        if px < xi {
                            crossings += 1;
                        }
                    }
                }
                assert_eq!(inside[j * nx + i], (crossings & 1) == 1);
            }
        }
        // Non-ascending px_axis matches ascending bit-for-bit
        let pxs_rev: Vec<f64> = pxs.iter().copied().rev().collect();
        let inside_rev = scanline_inside_rows_core(&pxs_rev, &pys, &x1, &y1, &x2, &y2).unwrap();
        for j in 0..pys.len() {
            for i in 0..nx {
                assert_eq!(inside[j * nx + i], inside_rev[j * nx + (nx - 1 - i)]);
            }
        }
        // Banded edge distance exact bit parity vs dense reference within threshold
        let thr = 1.5;
        let dist = banded_edge_distance_rows_core(&pxs, &pys, &x1, &y1, &x2, &y2, thr).unwrap();
        for (j, &py) in pys.iter().enumerate() {
            for (i, &px) in pxs.iter().enumerate() {
                let mut best_sq = f64::INFINITY;
                for e in 0..x1.len() {
                    let (ex1, ey1, ex2, ey2) = (x1[e], y1[e], x2[e], y2[e]);
                    let lo_x = ex1.min(ex2) - thr;
                    let hi_x = ex1.max(ex2) + thr;
                    let lo_y = ey1.min(ey2) - thr;
                    let hi_y = ey1.max(ey2) + thr;
                    if px < lo_x || px > hi_x || py < lo_y || py > hi_y {
                        continue;
                    }
                    let (dx_e, dy_e) = (ex2 - ex1, ey2 - ey1);
                    let sl2 = dx_e * dx_e + dy_e * dy_e;
                    let d2 = if sl2 < 1e-10 {
                        (px - ex1) * (px - ex1) + (py - ey1) * (py - ey1)
                    } else {
                        let t = (((px - ex1) * dx_e + (py - ey1) * dy_e) / sl2).clamp(0.0, 1.0);
                        let (ddx, ddy) = (px - (ex1 + t * dx_e), py - (ey1 + t * dy_e));
                        ddx * ddx + ddy * ddy
                    };
                    if d2 < best_sq {
                        best_sq = d2;
                    }
                }
                let exp = if best_sq.is_finite() { best_sq.sqrt() } else { f64::INFINITY };
                assert_eq!(dist[j * nx + i].to_bits(), exp.to_bits());
            }
        }
        // M3 witness: finite segment + extreme coords producing NaN projection returns Err
        let err = banded_edge_distance_rows_core(
            &[1e160], &[-1e160], &[0.0], &[0.0], &[1e150], &[1e150], 2e160,
        );
        assert_eq!(err, Err(FillKernelErr::Value("projection/distance produced NaN")));
        // H1 witness: impossible allocation fails cleanly with FillKernelErr::Memory
        assert_eq!(
            try_alloc_vec::<f64>(usize::MAX / 4, 0.0),
            Err(FillKernelErr::Memory("allocation size overflow"))
        );
    }

    #[test]
    fn wave72b_carve_rects_matches_reference() {
        let (nx, ny) = (32usize, 28usize);
        let (x0, y0, cell, er) = (-2.0f64, -1.5f64, 0.2f64, 0.1f64);
        let ang = 33.0f64.to_radians();
        let (ca, sa) = (ang.cos(), ang.sin());
        let reach = 0.8f64.hypot(0.4f64);
        let rects: Vec<f64> = vec![
            1.0, 1.0, 0.6, 0.4, 1.0, 0.0, 0.4, 0.6, 1.6, 1.4, 0.25,
            2.5, 2.0, 0.8, 0.4, ca, sa, 2.5 - reach, 2.0 - reach, 2.5 + reach, 2.0 + reach, 0.2,
        ];
        // Test all 3 grid modes: core=None (conservative), sub=1, sub=2
        for (mode_sub, has_core) in [(1usize, false), (1usize, true), (2usize, true)] {
            let mut free_rs = vec![1u8; nx * ny];
            let mut core_rs = vec![1u8; nx * mode_sub * ny * mode_sub];
            if has_core {
                fill_carve_rects_core(
                    &mut free_rs, nx, ny, Some((&mut core_rs, nx * mode_sub, ny * mode_sub)),
                    x0, y0, cell, mode_sub, er, &rects,
                ).unwrap();
            } else {
                fill_carve_rects_core(
                    &mut free_rs, nx, ny, None,
                    x0, y0, cell, mode_sub, er, &rects,
                ).unwrap();
            }
            let mut free_ref = vec![1u8; nx * ny];
            let mut core_ref = vec![1u8; nx * mode_sub * ny * mode_sub];
            let fc = cell / mode_sub as f64;
            for row in rects.chunks_exact(11) {
                let (px, py, hx, hy, ca, sa, r) = (row[0], row[1], row[2], row[3], row[4], row[5], row[10]);
                let rc = r + er;
                for i in 0..nx {
                    let x = x0 + (i as f64 + 0.5) * cell;
                    for j in 0..ny {
                        let y = y0 + (j as f64 + 0.5) * cell;
                        let dx = x - px;
                        let dy = y - py;
                        let (ox, oy) = if ca == 1.0 && sa == 0.0 {
                            (nan_max0(dx.abs() - hx), nan_max0(dy.abs() - hy))
                        } else {
                            (nan_max0((dx * ca + dy * sa).abs() - hx), nan_max0((-dx * sa + dy * ca).abs() - hy))
                        };
                        if !(ox * ox + oy * oy >= r * r) {
                            free_ref[i * ny + j] = 0;
                        }
                    }
                }
                if has_core {
                    for i in 0..(nx * mode_sub) {
                        let x = x0 + (i as f64 + 0.5) * fc;
                        for j in 0..(ny * mode_sub) {
                            let y = y0 + (j as f64 + 0.5) * fc;
                            let dx = x - px;
                            let dy = y - py;
                            let (ox, oy) = if ca == 1.0 && sa == 0.0 {
                                (nan_max0(dx.abs() - hx), nan_max0(dy.abs() - hy))
                            } else {
                                (nan_max0((dx * ca + dy * sa).abs() - hx), nan_max0((-dx * sa + dy * ca).abs() - hy))
                            };
                            if !(ox * ox + oy * oy >= rc * rc) {
                                core_ref[i * (ny * mode_sub) + j] = 0;
                            }
                        }
                    }
                }
            }
            assert_eq!(free_rs, free_ref);
            if has_core {
                assert_eq!(core_rs, core_ref);
            }
        }
        // L2 witness: NaN in rotated rectangle component clears cell via nan_max0
        let c45 = std::f64::consts::FRAC_1_SQRT_2;
        let mut f_nan = vec![1u8; 4];
        let r_nan = vec![
            -5e307, -5e307, 7e307, 7e307, c45, c45, -1e308, -1e308, 1e308, 1e308, 1.0,
        ];
        fill_carve_rects_core(&mut f_nan, 2, 2, None, 0.0, 0.0, 9e307, 1, 0.0, &r_nan).unwrap();
        // Cell (1, 1) has dx = dy = 1.35e308 + 5e307 -> +inf -> (-dx*sa + dy*ca) = NaN -> cleared (0)
        assert_eq!(f_nan[3], 0);
    }
}

//! Fast byte-level KiCad S-expression balance checker and bulk segment/via stripper.
//!
//! Replaces O(N) Python regex/char-by-char loops in `py_router/kicad_writer.py`
//! with a proper quote-, escape-, and depth-aware S-expression tokenizer,
//! tagged numeric/name net keys, and exact binary64 decimal banker's rounding
//! matching Python's `round(v, decimals)`.

use pyo3::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::HashMap;

/// Quote- and escape-aware S-expression paren balance check (#523 backstop).
///
/// Returns `(is_balanced, final_depth, in_string)`:
/// - `(true, 0, false)` when balanced at EOF and never negative at any prefix.
/// - `(false, depth, false)` when depth drops `< 0` or ends `!= 0`.
/// - `(false, depth, true)` when an unclosed string reaches EOF.
#[pyfunction]
pub fn assert_balanced_sexpr_fast(text: &str) -> (bool, i64, bool) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut depth: i64 = 0;
    let mut in_string = false;
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        if in_string {
            if b == b'\\' {
                i += 2;
                continue;
            } else if b == b'"' {
                in_string = false;
            }
        } else {
            match b {
                b'"' => in_string = true,
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth < 0 {
                        return (false, depth, false);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    if in_string {
        return (false, depth, true);
    }
    (depth == 0, depth, false)
}

/// Exact binary64 decimal round-half-to-even `round(v, decimals) * 10^decimals`
/// as an `i64` bucket, matching Python's `round(v, decimals)` on exact decimal
/// midpoints like `0.0005` (`round(0.0005, 3) == 0.001`, NOT `0.0`!).
#[inline]
pub(crate) fn quantize_coord(v: f64, decimals: i32) -> i64 {
    if !v.is_finite() || v == 0.0 {
        return 0;
    }
    if !(0..=6).contains(&decimals) {
        let scale = 10f64.powi(decimals);
        return (v * scale).round_ties_even() as i64;
    }
    let bits = v.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mant, exp2): (u64, i32) = if exp_bits == 0 {
        (frac, 1 - 1023 - 52)
    } else {
        ((1u64 << 52) | frac, exp_bits - 1023 - 52)
    };
    let pow10: u128 = 10u128.pow(decimals as u32);
    // Exact value is |v| * 10^decimals = (mant * pow10) * 2^exp2.
    let num: u128 = (mant as u128) * pow10;
    let q: u128 = if exp2 >= 0 {
        let sh = exp2 as u32;
        if sh >= 64 {
            return if neg { i64::MIN } else { i64::MAX };
        }
        num.checked_shl(sh).unwrap_or(u128::MAX)
    } else {
        let sh = (-exp2) as u32;
        if sh >= 128 {
            // Strictly between 0 and 0.5 (since mant * 10^6 < 2^73 << 2^127)
            0
        } else {
            let quot = num >> sh;
            let mask = (1u128 << sh) - 1;
            let rem = num & mask;
            let half = 1u128 << (sh - 1);
            if rem > half || (rem == half && (quot & 1) != 0) {
                quot + 1
            } else {
                quot
            }
        }
    };
    if neg {
        if q >= (i64::MAX as u128) + 1 {
            i64::MIN
        } else {
            -(q as i64)
        }
    } else if q >= i64::MAX as u128 {
        i64::MAX
    } else {
        q as i64
    }
}

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
fn is_atom_delim(b: u8) -> bool {
    is_ws(b) || b == b'(' || b == b')' || b == b'"'
}

#[inline]
fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && is_ws(bytes[i]) {
        i += 1;
    }
    i
}

/// Skip a quoted string starting at `start` (`bytes[start] == b'"'`),
/// returning the byte index immediately AFTER the closing `"` (or `bytes.len()`).
#[inline]
fn skip_quoted(bytes: &[u8], start: usize) -> usize {
    let mut i = start + 1;
    let n = bytes.len();
    while i < n {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            return i + 1;
        }
        i += 1;
    }
    n
}

/// Find the end offset (exclusive) of the S-expression list starting at `start` (`bytes[start] == b'('`).
#[inline]
fn scan_block_end(bytes: &[u8], start: usize) -> usize {
    let n = bytes.len();
    let mut depth: i32 = 0;
    let mut i = start;
    while i < n {
        match bytes[i] {
            b'"' => {
                i = skip_quoted(bytes, i);
                continue;
            }
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    n
}

/// Unescape KiCad S-expression string (`\\` -> `\`, `\"` -> `"`).
fn unescape_kicad_string(raw: &str) -> String {
    if !raw.contains('\\') {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

#[derive(Hash, PartialEq, Eq, Clone, Debug)]
enum NetToken {
    Unconnected,
    Name(String),
    Id(i64),
}

impl NetToken {
    fn from_quoted(raw: &str) -> Self {
        let s = unescape_kicad_string(raw);
        if s.is_empty() {
            NetToken::Unconnected
        } else {
            NetToken::Name(s)
        }
    }

    fn from_py_pair(
        name: Option<String>,
        id: Option<i64>,
        net_id_to_name: Option<&HashMap<i64, String>>,
    ) -> Option<Self> {
        if let Some(nm) = name {
            return Some(if nm.is_empty() {
                NetToken::Unconnected
            } else {
                NetToken::Name(nm)
            });
        }
        let nid = id?;
        if let Some(map) = net_id_to_name {
            if let Some(nm) = map.get(&nid) {
                return Some(if nm.is_empty() {
                    NetToken::Unconnected
                } else {
                    NetToken::Name(nm.clone())
                });
            }
        }
        if nid == 0 {
            return Some(NetToken::Unconnected);
        }
        Some(NetToken::Id(nid))
    }
}

/// Read next token (atom or quoted string) inside `slice` starting at `pos`.
/// Returns `(is_quoted, raw_inner_bytes, next_pos)`.
fn next_token(slice: &[u8], pos: usize) -> Option<(bool, &[u8], usize)> {
    let i = skip_ws(slice, pos);
    if i >= slice.len() || slice[i] == b')' || slice[i] == b'(' {
        return None;
    }
    if slice[i] == b'"' {
        let end = skip_quoted(slice, i);
        if end > i + 1 && slice[end - 1] == b'"' {
            return Some((true, &slice[i + 1..end - 1], end));
        }
        return None;
    }
    let mut j = i;
    while j < slice.len() && !is_atom_delim(slice[j]) {
        j += 1;
    }
    if j > i {
        Some((false, &slice[i..j], j))
    } else {
        None
    }
}

struct ParsedSegment {
    start: Option<(f64, f64)>,
    end: Option<(f64, f64)>,
    layer: Option<String>,
    net: Option<NetToken>,
}

struct ParsedVia {
    at: Option<(f64, f64)>,
    net: Option<NetToken>,
}

/// Parse ONLY direct-child S-expression fields of a `(segment ...)` block.
fn parse_segment_fields(
    block: &[u8],
    net_map: Option<&HashMap<i64, String>>,
) -> ParsedSegment {
    let mut out = ParsedSegment {
        start: None,
        end: None,
        layer: None,
        net: None,
    };
    let n = block.len();
    if n < 10 || block[0] != b'(' {
        return out;
    }
    // Skip "(segment"
    let mut i = skip_ws(block, 1);
    while i < n && !is_atom_delim(block[i]) {
        i += 1;
    }
    while i < n {
        i = skip_ws(block, i);
        if i >= n || block[i] == b')' {
            break;
        }
        if block[i] == b'"' {
            i = skip_quoted(block, i);
            continue;
        }
        if block[i] != b'(' {
            while i < n && !is_atom_delim(block[i]) {
                i += 1;
            }
            continue;
        }
        let child_end = scan_block_end(block, i);
        let child = &block[i..child_end];
        if let Some((false, head, p0)) = next_token(child, 1) {
            match head {
                b"start" | b"end" => {
                    if let (Some((false, xb, _p1)), Some((false, yb, p2))) =
                        (next_token(child, p0), next_token(child, p0).and_then(|(_, _, p1)| next_token(child, p1)))
                    {
                        let p3 = skip_ws(child, p2);
                        if p3 < child.len() && child[p3] == b')' {
                            if let (Ok(xs), Ok(ys)) = (std::str::from_utf8(xb), std::str::from_utf8(yb)) {
                                if let (Ok(x), Ok(y)) = (xs.parse::<f64>(), ys.parse::<f64>()) {
                                    if head == b"start" {
                                        out.start = Some((x, y));
                                    } else {
                                        out.end = Some((x, y));
                                    }
                                }
                            }
                        }
                    }
                }
                b"layer" => {
                    if let Some((_, lb, p1)) = next_token(child, p0) {
                        let p2 = skip_ws(child, p1);
                        if p2 < child.len() && child[p2] == b')' {
                            if let Ok(ls) = std::str::from_utf8(lb) {
                                out.layer = Some(ls.to_string());
                            }
                        }
                    }
                }
                b"layers" => {
                    // KiCad 9 mask-exposed segment: (layers "F.Cu" "F.Mask")
                    let mut cur = p0;
                    while let Some((_, lb, nxt)) = next_token(child, cur) {
                        if let Ok(ls) = std::str::from_utf8(lb) {
                            if ls.ends_with(".Cu") {
                                out.layer = Some(ls.to_string());
                                break;
                            }
                        }
                        cur = nxt;
                    }
                }
                b"net" => {
                    if let Some((quoted, nb, p1)) = next_token(child, p0) {
                        let p2 = skip_ws(child, p1);
                        if p2 < child.len() && child[p2] == b')' {
                            if quoted {
                                if let Ok(raw) = std::str::from_utf8(nb) {
                                    out.net = Some(NetToken::from_quoted(raw));
                                }
                            } else if let Ok(ds) = std::str::from_utf8(nb) {
                                if let Ok(nid) = ds.parse::<i64>() {
                                    out.net = NetToken::from_py_pair(None, Some(nid), net_map);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        i = child_end;
    }
    out
}

/// Parse ONLY direct-child S-expression fields of a `(via ...)` block.
fn parse_via_fields(
    block: &[u8],
    net_map: Option<&HashMap<i64, String>>,
) -> ParsedVia {
    let mut out = ParsedVia {
        at: None,
        net: None,
    };
    let n = block.len();
    if n < 6 || block[0] != b'(' {
        return out;
    }
    let mut i = skip_ws(block, 1);
    while i < n && !is_atom_delim(block[i]) {
        i += 1;
    }
    while i < n {
        i = skip_ws(block, i);
        if i >= n || block[i] == b')' {
            break;
        }
        if block[i] == b'"' {
            i = skip_quoted(block, i);
            continue;
        }
        if block[i] != b'(' {
            while i < n && !is_atom_delim(block[i]) {
                i += 1;
            }
            continue;
        }
        let child_end = scan_block_end(block, i);
        let child = &block[i..child_end];
        if let Some((false, head, p0)) = next_token(child, 1) {
            match head {
                b"at" => {
                    if let Some((false, xb, p1)) = next_token(child, p0) {
                        if let Some((false, yb, p2)) = next_token(child, p1) {
                            let p3 = skip_ws(child, p2);
                            if p3 < child.len() && child[p3] == b')' {
                                if let (Ok(xs), Ok(ys)) = (std::str::from_utf8(xb), std::str::from_utf8(yb)) {
                                    if let (Ok(x), Ok(y)) = (xs.parse::<f64>(), ys.parse::<f64>()) {
                                        out.at = Some((x, y));
                                    }
                                }
                            }
                        }
                    }
                }
                b"net" => {
                    if let Some((quoted, nb, p1)) = next_token(child, p0) {
                        let p2 = skip_ws(child, p1);
                        if p2 < child.len() && child[p2] == b')' {
                            if quoted {
                                if let Ok(raw) = std::str::from_utf8(nb) {
                                    out.net = Some(NetToken::from_quoted(raw));
                                }
                            } else if let Ok(ds) = std::str::from_utf8(nb) {
                                if let Ok(nid) = ds.parse::<i64>() {
                                    out.net = NetToken::from_py_pair(None, Some(nid), net_map);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        i = child_end;
    }
    out
}

/// Walk direct-child blocks of the top-level `(kicad_pcb ...)` list (depth == 1),
/// skipping all quoted strings and nested lists cleanly. Calls `cb(start, end, head_atom)`
/// for every depth-1 list whose head atom matches `want_head`.
fn for_each_top_level_block<F: FnMut(usize, usize)>(
    bytes: &[u8],
    want_head: &[u8],
    mut cb: F,
) {
    let n = bytes.len();
    let mut depth: i32 = 0;
    let mut i = 0usize;
    while i < n {
        match bytes[i] {
            b'"' => {
                i = skip_quoted(bytes, i);
                continue;
            }
            b'(' => {
                if depth == 1 {
                    let atom_start = skip_ws(bytes, i + 1);
                    let mut atom_end = atom_start;
                    while atom_end < n && !is_atom_delim(bytes[atom_end]) {
                        atom_end += 1;
                    }
                    let block_end = scan_block_end(bytes, i);
                    if &bytes[atom_start..atom_end] == want_head {
                        cb(i, block_end);
                    }
                    i = block_end;
                    continue;
                }
                depth += 1;
            }
            b')' => {
                depth -= 1;
            }
            _ => {}
        }
        i += 1;
    }
}

#[derive(Hash, PartialEq, Eq, Clone)]
struct SegKey {
    p1: (i64, i64),
    p2: (i64, i64),
    layer: String,
    net_tok: NetToken,
}

impl SegKey {
    fn new(a: (i64, i64), b: (i64, i64), layer: String, net_tok: NetToken) -> Self {
        let (p1, p2) = if a <= b { (a, b) } else { (b, a) };
        Self { p1, p2, layer, net_tok }
    }
}

/// Fast Rust bulk `(segment ...)` block stripper matching `kicad_writer.remove_segments_from_content`.
///
/// `targets`: list of `(x1, y1, x2, y2, layer, net_name_opt, net_id_opt)` so numeric
/// net IDs and quoted net names (e.g. `"#0"`) live in distinct tagged key variants.
/// Returns `(modified_content, count_removed, unmatched_indices)`.
#[pyfunction]
#[pyo3(signature = (content, targets, net_id_to_name=None, decimals=3))]
pub fn strip_segments_fast(
    content: &str,
    targets: Vec<(f64, f64, f64, f64, String, Option<String>, Option<i64>)>,
    net_id_to_name: Option<HashMap<i64, String>>,
    decimals: i32,
) -> (String, usize, Vec<usize>) {
    if targets.is_empty() {
        return (content.to_string(), 0, Vec::new());
    }
    let net_map_ref = net_id_to_name.as_ref();
    let mut buckets: FxHashMap<SegKey, Vec<usize>> = FxHashMap::default();
    let mut unkeyed: Vec<usize> = Vec::new();
    for (idx, (x1, y1, x2, y2, layer, net_name, net_id)) in targets.into_iter().enumerate() {
        if let Some(net_tok) = NetToken::from_py_pair(net_name, net_id, net_map_ref) {
            let key = SegKey::new(
                (quantize_coord(x1, decimals), quantize_coord(y1, decimals)),
                (quantize_coord(x2, decimals), quantize_coord(y2, decimals)),
                layer,
                net_tok,
            );
            buckets.entry(key).or_default().push(idx);
        } else {
            unkeyed.push(idx);
        }
    }
    for v in buckets.values_mut() {
        v.reverse();
    }

    let bytes = content.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut pos = 0usize;
    let mut removed = 0usize;

    for_each_top_level_block(bytes, b"segment", |j, k| {
        let parsed = parse_segment_fields(&bytes[j..k], net_map_ref);
        let mut drop_block = false;
        if let (Some((sx, sy)), Some((ex, ey)), Some(layer), Some(net_tok)) =
            (parsed.start, parsed.end, parsed.layer, parsed.net)
        {
            let key = SegKey::new(
                (quantize_coord(sx, decimals), quantize_coord(sy, decimals)),
                (quantize_coord(ex, decimals), quantize_coord(ey, decimals)),
                layer,
                net_tok,
            );
            if let Some(list) = buckets.get_mut(&key) {
                if list.pop().is_some() {
                    drop_block = true;
                    removed += 1;
                }
            }
        }
        if drop_block {
            out.push_str(&content[pos..j]);
            pos = k;
        }
    });
    out.push_str(&content[pos..]);

    let mut unmatched = unkeyed;
    for v in buckets.into_values() {
        unmatched.extend(v);
    }
    unmatched.sort_unstable();
    (out, removed, unmatched)
}

/// Fast Rust bulk `(via ...)` block stripper matching `kicad_writer.remove_vias_from_content`.
///
/// `targets`: list of `(x, y, net_name_opt, net_id_opt)`.
/// Returns `(modified_content, count_removed, unmatched_indices)`.
#[pyfunction]
#[pyo3(signature = (content, targets, net_id_to_name=None, decimals=3))]
pub fn strip_vias_fast(
    content: &str,
    targets: Vec<(f64, f64, Option<String>, Option<i64>)>,
    net_id_to_name: Option<HashMap<i64, String>>,
    decimals: i32,
) -> (String, usize, Vec<usize>) {
    if targets.is_empty() {
        return (content.to_string(), 0, Vec::new());
    }
    let net_map_ref = net_id_to_name.as_ref();
    let mut buckets: FxHashMap<((i64, i64), NetToken), Vec<usize>> = FxHashMap::default();
    let mut unkeyed: Vec<usize> = Vec::new();
    for (idx, (x, y, net_name, net_id)) in targets.into_iter().enumerate() {
        if let Some(net_tok) = NetToken::from_py_pair(net_name, net_id, net_map_ref) {
            let key = ((quantize_coord(x, decimals), quantize_coord(y, decimals)), net_tok);
            buckets.entry(key).or_default().push(idx);
        } else {
            unkeyed.push(idx);
        }
    }
    for v in buckets.values_mut() {
        v.reverse();
    }

    let bytes = content.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut pos = 0usize;
    let mut removed = 0usize;

    for_each_top_level_block(bytes, b"via", |j, k| {
        let parsed = parse_via_fields(&bytes[j..k], net_map_ref);
        let mut drop_block = false;
        if let (Some((vx, vy)), Some(net_tok)) = (parsed.at, parsed.net) {
            let key = ((quantize_coord(vx, decimals), quantize_coord(vy, decimals)), net_tok);
            if let Some(list) = buckets.get_mut(&key) {
                if list.pop().is_some() {
                    drop_block = true;
                    removed += 1;
                }
            }
        }
        if drop_block {
            out.push_str(&content[pos..j]);
            pos = k;
        }
    });
    out.push_str(&content[pos..]);

    let mut unmatched = unkeyed;
    for v in buckets.into_values() {
        unmatched.extend(v);
    }
    unmatched.sort_unstable();
    (out, removed, unmatched)
}

/// Wave 63: Fast zero-copy quote- and escape-aware paren matcher on a UTF-32-LE
/// `bytes` buffer (4 bytes per Python `str` codepoint index). Enables native Rust
/// matching on KiCad PCBs containing non-ASCII characters (e.g. `µF`, `Ω`, `°`,
/// emoji) while remaining 100% bit-exact with Python `find_matching_paren`.
#[pyfunction]
pub fn find_matching_paren_utf32le_bytes(data: &[u8], open_idx: usize) -> PyResult<usize> {
    if (data.len() & 3) != 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "find_matching_paren_utf32le_bytes requires a UTF-32-LE buffer with byte length % 4 == 0",
        ));
    }
    let n = data.len() >> 2;
    if open_idx >= n {
        return Ok(n);
    }
    #[inline(always)]
    fn cp_at(data: &[u8], idx: usize) -> u32 {
        let off = idx << 2;
        u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
    }
    let mut depth: isize = 0;
    let mut i = open_idx;
    while i < n {
        match cp_at(data, i) {
            0x28 => {
                depth = depth.checked_add(1).ok_or_else(|| {
                    pyo3::exceptions::PyOverflowError::new_err("paren nesting depth overflow")
                })?;
                i += 1;
            }
            0x29 => {
                depth -= 1;
                if depth == 0 {
                    return Ok(i + 1);
                }
                i += 1;
            }
            0x22 => {
                i += 1;
                while i < n {
                    if cp_at(data, i) == 0x22 {
                        let mut nb = 0usize;
                        let mut k = i;
                        while k > 0 && cp_at(data, k - 1) == 0x5C {
                            nb += 1;
                            k -= 1;
                        }
                        i += 1;
                        if (nb & 1) == 0 {
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    Ok(n)
}

/// Zero-copy string-aware matching-paren finder over ASCII `bytes`.
/// Semantics match Python `kicad_parser.find_matching_paren(content, open_idx)`
/// byte-for-byte on ASCII buffers without copying the whole buffer under
/// `abi3-py39`. Rejects non-ASCII bytes with `ValueError` and uses `isize`
/// nesting depth.
#[pyfunction]
pub fn find_matching_paren_ascii_bytes(data: &[u8], open_idx: usize) -> PyResult<usize> {
    if !data.is_ascii() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "find_matching_paren_ascii_bytes requires an ASCII bytes buffer",
        ));
    }
    let n = data.len();
    if open_idx >= n {
        return Ok(n);
    }
    let mut depth: isize = 0;
    let mut i = open_idx;
    while i < n {
        match data[i] {
            b'(' => {
                depth = depth.checked_add(1).ok_or_else(|| {
                    pyo3::exceptions::PyOverflowError::new_err("paren nesting depth overflow")
                })?;
                i += 1;
            }
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(i + 1);
                }
                i += 1;
            }
            b'"' => {
                i += 1;
                while i < n {
                    if data[i] == b'"' {
                        let mut nb = 0usize;
                        let mut k = i;
                        while k > 0 && data[k - 1] == b'\\' {
                            nb += 1;
                            k -= 1;
                        }
                        i += 1;
                        if (nb & 1) == 0 {
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    Ok(n)
}


/// Zero-copy ASCII paren matcher WITHOUT re-scanning byte 0..len for ASCII:
/// caller MUST pass bytes already guaranteed ASCII (e.g. from `str.encode("ascii")`).
/// Strictly O(block_len), avoiding the O(num_blocks * file_len) quadratic blowup.
#[pyfunction]
pub fn find_matching_paren_ascii_unchecked(data: &[u8], open_idx: usize) -> PyResult<usize> {
    let n = data.len();
    if open_idx >= n {
        return Ok(n);
    }
    let mut depth: isize = 0;
    let mut i = open_idx;
    while i < n {
        match data[i] {
            b'(' => {
                depth = depth.checked_add(1).ok_or_else(|| {
                    pyo3::exceptions::PyOverflowError::new_err("paren nesting depth overflow")
                })?;
                i += 1;
            }
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(i + 1);
                }
                i += 1;
            }
            b'"' => {
                i += 1;
                while i < n {
                    if data[i] == b'"' {
                        let mut nb = 0usize;
                        let mut k = i;
                        while k > 0 && data[k - 1] == b'\\' {
                            nb += 1;
                            k -= 1;
                        }
                        i += 1;
                        if (nb & 1) == 0 {
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_matching_paren_utf32le_handles_non_ascii_escapes_and_errors() {
        let sample = "(module \"10µF ±5% \\\"(Ω)\\\"\" (pad \"A°\" (at 1 2)))";
        let buf: Vec<u8> = sample.chars().flat_map(|c| (c as u32).to_le_bytes()).collect();
        let n_chars = sample.chars().count();
        assert_eq!(find_matching_paren_utf32le_bytes(&buf, 0).unwrap(), n_chars);
        let pad_idx = sample.chars().collect::<Vec<_>>().windows(4)
            .position(|w| w == ['(', 'p', 'a', 'd']).unwrap();
        assert_eq!(find_matching_paren_utf32le_bytes(&buf, pad_idx).unwrap(), n_chars - 1);
        assert_eq!(find_matching_paren_utf32le_bytes(&buf, n_chars + 5).unwrap(), n_chars);
        assert!(find_matching_paren_utf32le_bytes(&[1, 2, 3], 0).is_err());
    }


    #[test]
    fn find_matching_paren_ascii_bytes_handles_strings_escapes_non_ascii() {
        assert_eq!(find_matching_paren_ascii_bytes(b"(a (b) c)", 0).unwrap(), 9);
        assert_eq!(find_matching_paren_ascii_bytes(b"(a (b) c)", 3).unwrap(), 6);
        let s1 = b"(fp \"MPN(1\" (pad))";
        assert_eq!(find_matching_paren_ascii_bytes(s1, 0).unwrap(), s1.len());
        let s2 = b"(fp \"a\\\")\" (pad))";
        assert_eq!(find_matching_paren_ascii_bytes(s2, 0).unwrap(), s2.len());
        let s3 = b"(fp \"a\\\\\" (pad))";
        assert_eq!(find_matching_paren_ascii_bytes(s3, 0).unwrap(), s3.len());
        let s4 = b"(unterminated \"abc\\\"";
        assert_eq!(find_matching_paren_ascii_bytes(s4, 0).unwrap(), s4.len());
        assert_eq!(find_matching_paren_ascii_bytes(b"a)b", 0).unwrap(), 3);
        assert_eq!(find_matching_paren_ascii_bytes(b"()", 5).unwrap(), 2);
        assert!(find_matching_paren_ascii_bytes("(unicode \"ÂµF\")".as_bytes(), 0).is_err());
    }

    #[test]
    fn balance_checker_handles_strings_escapes_and_errors() {
        assert_eq!(assert_balanced_sexpr_fast("(kicad_pcb (net \"Net-(R1-Pad1)\") (net \"A\\\\B\\\"C\"))"), (true, 0, false));
        assert_eq!(assert_balanced_sexpr_fast("(a (b)"), (false, 1, false));
        assert_eq!(assert_balanced_sexpr_fast("(a))"), (false, -1, false));
        assert_eq!(assert_balanced_sexpr_fast("(a \"unclosed)"), (false, 1, true));
        assert_eq!(assert_balanced_sexpr_fast("(a \"trail\\"), (false, 1, true));
    }

    #[test]
    fn quantize_coord_matches_python_decimal_round_midpoints() {
        // Codex #5: binary64 0.0005 is slightly > 5e-4, so Python round(0.0005, 3) == 0.001
        assert_eq!(quantize_coord(0.0005, 3), 1);
        assert_eq!(quantize_coord(-0.0005, 3), -1);
        assert_eq!(quantize_coord(0.0, 3), 0);
        assert_eq!(quantize_coord(1.125, 2), 112); // exact binary64 1.125 ties-to-even -> 1.12
        assert_eq!(quantize_coord(1.375, 2), 138); // exact binary64 1.375 ties-to-even -> 1.38
    }

    #[test]
    fn strip_ignores_quoted_text_and_keeps_numeric_vs_named_nets_distinct() {
        let board = r##"(kicad_pcb
  (gr_text "example (via (at 10.0 20.0) (net 3)) and (segment (start 1 2) (end 3 4) (layer F.Cu) (net 0))" (at 0 0))
  (segment (start 1.0 2.0) (end 3.0 4.0) (width 0.2) (layer "F.Cu") (net "Net-(R1-Pad1)") (uuid "u1"))
  (segment (start 3.0 4.0) (end 1.0 2.0) (width 0.2) (layer "F.Cu") (net "Net-(R1-Pad1)") (uuid "u2"))
  (segment (start 5.0 6.0) (end 7.0 8.0) (width 0.2) (layers "B.Cu" "B.Mask") (net 3) (uuid "u3"))
  (segment (start 9.0 10.0) (end 11.0 12.0) (width 0.2) (layer "F.Cu") (net "GPIO\\0") (uuid "u4"))
  (segment (start 1.0 2.0) (end 3.0 4.0) (width 0.2) (layer "F.Cu") (net "#0") (uuid "u_hash0"))
  (segment (start 1.0 2.0) (end 3.0 4.0) (width 0.2) (layer "F.Cu") (net 0) (uuid "u_id0"))
  (rule_area (vias allowed))
  (via (at 10.0 20.0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 3) (uuid "v1"))
  (via (at 10.0 20.0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net "SIG3") (uuid "v2"))
)"##;
        let mut nmap = HashMap::new();
        nmap.insert(3i64, "SIG3".to_string());

        // Remove numeric net 0 (must NOT touch quoted net "#0"!) + 1 of 2 u1/u2 + u3 + u4 + 1 missing
        let seg_targets = vec![
            (1.0, 2.0, 3.0, 4.0, "F.Cu".to_string(), Some("Net-(R1-Pad1)".to_string()), None),
            (5.0, 6.0, 7.0, 8.0, "B.Cu".to_string(), Some("SIG3".to_string()), Some(3)),
            (9.0, 10.0, 11.0, 12.0, "F.Cu".to_string(), Some("GPIO\\0".to_string()), None),
            (1.0, 2.0, 3.0, 4.0, "F.Cu".to_string(), None, Some(0)),
            (99.0, 99.0, 100.0, 100.0, "F.Cu".to_string(), Some("MISS".to_string()), None),
        ];
        let (out1, cnt1, unm1) = strip_segments_fast(board, seg_targets, Some(nmap.clone()), 3);
        assert_eq!(cnt1, 4);
        assert_eq!(unm1, vec![4]);
        assert!(out1.contains("u_hash0"), "quoted net \"#0\" must NOT collide with numeric net 0");
        assert!(!out1.contains("u_id0"), "numeric net 0 must be stripped");
        assert!(out1.contains("u2"), "keeper duplicate must remain");
        assert!(out1.contains("example (via (at 10.0 20.0)"), "gr_text string must stay untouched");

        // Remove 1 real via at (10,20) net 3 -> must NOT consume the quoted text inside gr_text!
        let via_targets = vec![(10.0, 20.0, Some("SIG3".to_string()), Some(3))];
        let (out2, cnt2, unm2) = strip_vias_fast(&out1, via_targets, Some(nmap), 3);
        assert_eq!(cnt2, 1);
        assert!(unm2.is_empty());
        assert!(out2.contains("example (via (at 10.0 20.0) (net 3))"));
        assert!(out2.contains("(vias allowed)"));
        assert!(out2.contains("v2"));
        assert!(!out2.contains("v1"));
        assert!(assert_balanced_sexpr_fast(&out2).0);
    }
}


/// Fast `find_matching_paren(content: str, open_idx: int) -> int` for Python `str`.
/// Uses the zero-copy byte scanner directly on ASCII strings (99.99% of KiCad files)
/// and handles UTF-8 char-index conversion cleanly on non-ASCII strings.
#[pyfunction]
pub fn find_matching_paren_str(content: &str, open_idx: usize) -> PyResult<usize> {
    if content.is_ascii() {
        return find_matching_paren_ascii_bytes(content.as_bytes(), open_idx);
    }
    let bytes = content.as_bytes();
    let n_bytes = bytes.len();
    // Convert Python char index `open_idx` -> UTF-8 byte offset.
    let mut byte_idx = n_bytes;
    let mut char_idx = 0usize;
    for (bi, _) in content.char_indices() {
        if char_idx == open_idx {
            byte_idx = bi;
            break;
        }
        char_idx += 1;
    }
    if byte_idx >= n_bytes {
        return Ok(content.chars().count());
    }
    let mut depth: isize = 0;
    let mut i = byte_idx;
    while i < n_bytes {
        match bytes[i] {
            b'(' => {
                depth = depth.checked_add(1).ok_or_else(|| {
                    pyo3::exceptions::PyOverflowError::new_err("paren nesting depth overflow")
                })?;
                i += 1;
            }
            b')' => {
                depth -= 1;
                if depth == 0 {
                    let end_byte = i + 1;
                    // Count chars in [byte_idx..end_byte] and add open_idx
                    let delta = content[byte_idx..end_byte].chars().count();
                    return Ok(open_idx + delta);
                }
                i += 1;
            }
            b'"' => {
                i += 1;
                while i < n_bytes {
                    if bytes[i] == b'"' {
                        let mut nb = 0usize;
                        let mut k = i;
                        while k > 0 && bytes[k - 1] == b'\\' {
                            nb += 1;
                            k -= 1;
                        }
                        i += 1;
                        if (nb & 1) == 0 {
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    Ok(content.chars().count())
}

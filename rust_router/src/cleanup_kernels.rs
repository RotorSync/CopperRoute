//! Exact cleanup kernels. Layer expansion and padstack policy stay in Python.
use pyo3::exceptions::PyValueError;
use rustc_hash::FxHashMap;
use pyo3::prelude::*;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use rustc_hash::{FxHashMap as Map, FxHashSet as Set};

type Pt = (f64, f64);
type Rect = (f64, f64, f64, f64);
type Segment = (Pt, Pt, usize, f64);
// None denotes the older cyclomatic check's strict, all-layer reach.
type Via = (Pt, f64, Option<Vec<usize>>);
type Drill = (Pt, Pt, f64);
type Pad = (Pt, Pt, u8, f64, f64, Rect, Vec<usize>, Option<Drill>);

// CPython 3.9 uses a compensated, scaled sum. System hypot can differ
// by an ulp, changing nearest-first merges and 0.4 mm sample counts.
// On other interpreters defer to the runtime for its own rounding.
struct Norm<'py>(Option<Bound<'py, PyAny>>);
impl<'py> Norm<'py> {
    fn new(py: Python<'py>) -> PyResult<Self> {
        let version = py.version_info();
        Ok(Self(if (version.major, version.minor) == (3, 9) {
            None
        } else {
            Some(py.import("math")?.getattr("hypot")?)
        }))
    }
    #[inline]
    fn length(&self, x: f64, y: f64) -> PyResult<f64> {
        if let Some(f) = &self.0 {
            return f.call1((x, y))?.extract();
        }
        let m = x.abs().max(y.abs());
        if m == 0.0 {
            return Ok(0.0);
        }
        let mut sum = 1.0;
        let mut err = 0.0;
        for a in [x, y] {
            let z = a / m;
            let sq = z * z;
            let old = sum;
            sum += sq;
            err += (old - sum) + sq;
        }
        Ok(m * (sum - 1.0 + err).sqrt())
    }
}

#[inline]
fn delta(a: Pt, b: Pt) -> Pt {
    (b.0 - a.0, b.1 - a.1)
}
#[inline]
fn dot(a: Pt, b: Pt) -> f64 {
    a.0 * b.0 + a.1 * b.1
}
#[inline]
fn sq(v: Pt) -> f64 {
    dot(v, v)
}
fn bounds(a: Pt, b: Pt) -> Rect {
    (a.0.min(b.0), a.1.min(b.1), a.0.max(b.0), a.1.max(b.1))
}
fn expand((x, y, u, v): Rect, r: f64) -> Rect {
    (x - r, y - r, u + r, v + r)
}
fn overlaps(a: Rect, b: Rect) -> bool {
    a.0 <= b.2 && b.0 <= a.2 && a.1 <= b.3 && b.1 <= a.3
}
fn contains(r: Rect, p: Pt) -> bool {
    r.0 <= p.0 && p.0 <= r.2 && r.1 <= p.1 && p.1 <= r.3
}
type Cell = (i64, i64);
fn cell(p: Pt, inv: f64) -> Cell {
    ((p.0 * inv).floor() as i64, (p.1 * inv).floor() as i64)
}
fn cell_range(r: Rect, inv: f64) -> (Cell, Cell) {
    (cell((r.0, r.1), inv), cell((r.2, r.3), inv))
}
fn cells(((x, y), (u, v)): (Cell, Cell)) -> impl Iterator<Item = Cell> {
    (x..=u).flat_map(move |i| (y..=v).map(move |j| (i, j)))
}
fn area(((x, y), (u, v)): (Cell, Cell)) -> usize {
    (u - x + 1) as usize * (v - y + 1) as usize
}
struct Components(Vec<usize>);
impl Components {
    fn new(n: usize) -> Self {
        Self((0..n).collect())
    }
    fn root(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }
    fn join(&mut self, a: usize, b: usize) -> bool {
        let (u, v) = (self.root(a), self.root(b));
        self.0[u] = v;
        u != v
    }
    fn contact(&mut self, first: &mut Option<usize>, i: usize) {
        self.join(i, *first.get_or_insert(i));
    }
}

fn cluster(pts: &[Pt], segs: &[Segment], tol: f64, norm: &Norm) -> PyResult<Components> {
    let mut uf = Components::new(pts.len());
    let mut grid: Map<(usize, Cell), Vec<usize>> = Map::default();
    let inv = 1.0 / (2.0 * tol).max(0.04);
    let mut near = Vec::new();
    for (b, &p) in pts.iter().enumerate() {
        let (s, e, l, _) = segs[b / 2];
        let (x, y) = cell(p, inv);
        for c in cells(((x - 1, y - 1), (x + 1, y + 1))) {
            let Some(bucket) = grid.get(&(l, c)) else {
                continue;
            };
            for &a in bucket {
                let (dx, dy) = delta(pts[a], p);
                // points_match uses strict per-axis bounds, not a disk.
                if dx.abs() >= tol || dy.abs() >= tol {
                    continue;
                }
                let d = norm.length(dx, dy)?;
                if d <= 1e-4 {
                    if a ^ 1 != b || sq(delta(s, e)).sqrt() <= 1e-6 {
                        uf.join(a, b);
                    }
                } else {
                    near.push((d, a, b));
                }
            }
        }
        grid.entry((l, (x, y))).or_default().push(b);
    }
    if near.is_empty() {
        return Ok(uf);
    }
    near.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    // A tolerance merge must never collapse an existing nonzero edge.
    let mut adj = vec![Set::default(); pts.len()];
    for (i, &(s, e, _, _)) in segs.iter().enumerate() {
        if sq(delta(s, e)).sqrt() <= 1e-6 {
            continue;
        }
        let (a, b) = (uf.root(2 * i), uf.root(2 * i + 1));
        if a != b {
            adj[a].insert(b);
            adj[b].insert(a);
        }
    }
    for (_, a, b) in near {
        let (mut u, mut v) = (uf.root(a), uf.root(b));
        if u == v || adj[u].contains(&v) {
            continue;
        }
        if adj[u].len() > adj[v].len() {
            std::mem::swap(&mut u, &mut v);
        }
        uf.join(u, v);
        for w in std::mem::take(&mut adj[u]) {
            adj[w].remove(&u);
            adj[w].insert(v);
            adj[v].insert(w);
        }
    }
    Ok(uf)
}

// check_drc.point_to_pad_distance uses a rounded rectangle even for ovals.
// Keep the global-frame translations in the same order for rotated pads.
fn point_pad(p: Pt, pad: &Pad) -> f64 {
    let &((x, y), (w, h), shape, ratio, rot, _, _, _) = pad;
    let (mut dx, mut dy) = delta((x, y), p);
    if rot != 0.0 {
        let rad = rot.to_radians();
        let (s, c) = (rad.sin(), rad.cos());
        (dx, dy) = ((x + dx * c + dy * s) - x, (y - dx * s + dy * c) - y);
    }
    let (dx, dy) = (dx.abs(), dy.abs());
    let r = match shape {
        1 | 2 => w.min(h) * 0.5,
        3 => w.min(h) * ratio,
        _ => 0.0,
    };
    let (ix, iy) = (w * 0.5 - r, h * 0.5 - r);
    if r > 0.0 && dx > ix && dy > iy {
        return (sq((dx - ix, dy - iy)).sqrt() - r).max(0.0);
    }
    sq(((dx - 0.5 * w).max(0.0), (dy - 0.5 * h).max(0.0))).sqrt()
}

fn drill_hit(p: Pt, (a, b, r): Drill, tol: f64, norm: &Norm) -> PyResult<bool> {
    if r <= 0.0 {
        return Ok(false);
    }
    let d = delta(a, b);
    let t = if sq(d) < 1e-12 {
        0.0
    } else {
        (dot(delta(a, p), d) / sq(d)).clamp(0.0, 1.0)
    };
    Ok((norm.length(p.0 - (a.0 + t * d.0), p.1 - (a.1 + t * d.1))? - r).max(0.0) <= tol)
}

fn contacts(
    uf: &mut Components,
    pts: &[Pt],
    segs: &[Segment],
    vias: &[Via],
    pads: &[Pad],
    tol: f64,
    norm: &Norm,
    special: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let mut points: Map<Cell, Vec<usize>> = Map::default();
    for (i, &p) in pts.iter().enumerate() {
        points.entry(cell(p, 0.5)).or_default().push(i);
    }
    let endpoints =
        |r| cells(cell_range(r, 0.5)).flat_map(|c| points.get(&c).into_iter().flatten().copied());
    for &(center, r, ref layers) in vias {
        let mut first = None;
        for i in endpoints(expand(bounds(center, center), r)) {
            let d2 = sq(delta(center, pts[i]));
            let hit = match layers {
                Some(ls) => ls.contains(&segs[i / 2].2) && d2 <= r * r,
                None => d2 < r * r,
            };
            if hit {
                uf.contact(&mut first, i);
            }
        }
    }
    let mut lines: Map<(usize, Cell), Vec<usize>> = Map::default();
    let mut long: Map<usize, Vec<usize>> = Map::default();
    if pads.iter().any(|p| p.7.is_none()) {
        for (i, &(a, b, l, hw)) in segs.iter().enumerate() {
            let range = cell_range(expand(bounds(a, b), hw + tol), 0.5);
            if area(range) > 64 {
                long.entry(l).or_default().push(i);
            } else {
                for c in cells(range) {
                    lines.entry((l, c)).or_default().push(i);
                }
            }
        }
    }
    let max_hw = segs.iter().map(|s| s.3).fold(0.0, f64::max) + tol;
    for (index, pad) in pads.iter().enumerate() {
        let &((x, y), (w, h), shape, ratio, rot, bb, ref layers, drill) = pad;
        let special_distance = |seg: usize, point: Option<Pt>| -> PyResult<f64> {
            let f = special.ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("missing polygon distance callback")
            })?;
            f.call1((index, seg, point))?.extract()
        };
        let point_hit = |i: usize| -> PyResult<bool> {
            let d = if shape == 4 {
                special_distance(i / 2, Some(pts[i]))?
            } else {
                point_pad(pts[i], pad)
            };
            Ok(d <= tol)
        };
        let r = expand(bb, tol);
        if let Some(cap) = drill {
            let mut first = None;
            for i in endpoints(r) {
                if !contains(r, pts[i]) {
                    continue;
                }
                let hit = if layers.contains(&segs[i / 2].2) {
                    point_hit(i)?
                } else {
                    drill_hit(pts[i], cap, tol, norm)?
                };
                if hit {
                    uf.contact(&mut first, i);
                }
            }
            continue;
        }
        for &l in layers {
            let mut first = None;
            for i in endpoints(r) {
                if segs[i / 2].2 == l && contains(r, pts[i]) && point_hit(i)? {
                    uf.contact(&mut first, i);
                }
            }
            // Segment cells already include half-width + tol. Test the original
            // bbox with the reference's rounding before the analytic distance.
            let mut seen = Set::default();
            let nearby = cells(cell_range(expand(bb, max_hw), 0.5))
                .flat_map(|c| lines.get(&(l, c)).into_iter().flatten());
            for &i in nearby.chain(long.get(&l).into_iter().flatten()) {
                if !seen.insert(i) {
                    continue;
                }
                let (a, b, _, hw) = segs[i];
                if !overlaps(bounds(a, b), expand(bb, hw + tol)) {
                    continue;
                }
                let d = if shape == 4 {
                    special_distance(i, None)?
                } else {
                    crate::obstacle_map::seg_pad_edge_dist_analytic(
                        a.0, a.1, b.0, b.1, x, y, w, h, shape, ratio, rot,
                    )
                };
                if d <= hw + tol {
                    // A centerline contact attaches the START vertex, even
                    // if only the far end passes through the SMD pad.
                    uf.contact(&mut first, 2 * i);
                }
            }
        }
    }
    Ok(())
}

// Interior split order is immaterial to E and C. Every hit adds one edge
// and joins that vertex to the same component as the two endpoints.
fn graph_rank(
    mut uf: Components,
    pts: &[Pt],
    segs: &[Segment],
    tol: f64,
    norm: &Norm,
    count_degenerate: bool,
) -> PyResult<usize> {
    let mut reps: Map<(usize, Cell), Vec<usize>> = Map::default();
    let mut by_layer: Map<usize, Vec<usize>> = Map::default();
    let mut seen = Set::default();
    let mut first = vec![None; pts.len()];
    let mut roots = Vec::with_capacity(pts.len());
    let mut vertices = 0;
    for i in 0..pts.len() {
        let root = uf.root(i);
        let l = segs[i / 2].2;
        if first[root].is_none() {
            vertices += 1;
        }
        // First endpoint position represents the whole vertex on ALL its layers.
        let j = *first[root].get_or_insert(i);
        roots.push(j);
        if seen.insert((j, l)) {
            reps.entry((l, cell(pts[j], 1.0))).or_default().push(j);
            by_layer.entry(l).or_default().push(j);
        }
    }
    let mut graph = Components::new(pts.len());
    let mut components = vertices;
    let mut edges = 0;
    for (i, &(a, b, l, _)) in segs.iter().enumerate() {
        let d = delta(a, b);
        let l2 = sq(d);
        if !count_degenerate && l2 <= 1e-12 {
            continue;
        }
        let (u, v) = (roots[2 * i], roots[2 * i + 1]);
        // Count parallel edges and self-loops, even if already connected.
        edges += 1;
        components -= graph.join(u, v) as usize;
        let len = if count_degenerate {
            l2.sqrt()
        } else {
            norm.length(d.0, d.1)?
        };
        if len <= 1e-6 || l2 < 1e-10 {
            continue;
        }
        let t = tol.min(0.45 * len);
        let end = t.max(1e-4);
        let bb = expand(bounds(a, b), t);
        let at_end = |p: Pt, q: Pt| (p.0 - q.0).abs() < end && (p.1 - q.1).abs() < end;
        let mut split = |&j: &usize| {
            let p = pts[j];
            if j == u || j == v || !contains(bb, p) || at_end(p, a) || at_end(p, b) {
                return;
            }
            let k = (dot(delta(a, p), d) / l2).clamp(0.0, 1.0);
            let (dx, dy) = delta((a.0 + k * d.0, a.1 + k * d.1), p);
            // check_connected.point_on_segment uses Python ** 2 (libm pow).
            let two = std::hint::black_box(2.0);
            if dx.powf(two) + dy.powf(two) <= t * t {
                edges += 1;
                components -= graph.join(u, j) as usize;
            }
        };
        let range = cell_range(bb, 1.0);
        if area(range) > by_layer[&l].len() {
            by_layer[&l].iter().for_each(split);
        } else {
            for c in cells(range) {
                if let Some(ids) = reps.get(&(l, c)) {
                    ids.iter().for_each(&mut split);
                }
            }
        }
    }
    Ok(edges + components - vertices)
}

#[pyfunction(signature=(segs,vias,pads,tol,special=None))]
pub fn fast_net_cycle_rank(
    py: Python<'_>,
    segs: Vec<Segment>,
    vias: Vec<Via>,
    pads: Vec<Pad>,
    tol: f64,
    special: Option<&Bound<'_, PyAny>>,
) -> PyResult<usize> {
    let norm = Norm::new(py)?;
    let pts: Vec<_> = segs.iter().flat_map(|s| [s.0, s.1]).collect();
    let mut uf = cluster(&pts, &segs, tol, &norm)?;
    if !pads.is_empty() || !vias.is_empty() {
        contacts(&mut uf, &pts, &segs, &vias, &pads, tol, &norm, special)?;
    }
    graph_rank(uf, &pts, &segs, tol, &norm, false)
}

// Reuse Python-compatible tie ordering in the older cleanup check too.
// Its caller already supplies quarter-size radii, with no SMD contacts.
#[pyfunction]
pub fn cleanup_cyclomatic(
    py: Python<'_>,
    segs: Vec<(f64, f64, f64, f64, usize)>,
    bridges: Vec<(f64, f64, f64)>,
    tol: f64,
) -> PyResult<usize> {
    let norm = Norm::new(py)?;
    let segs: Vec<_> = segs
        .into_iter()
        .map(|(x, y, u, v, l)| ((x, y), (u, v), l, 0.0))
        .collect();
    let pts: Vec<_> = segs.iter().flat_map(|s| [s.0, s.1]).collect();
    let mut uf = cluster(&pts, &segs, tol, &norm)?;
    if !bridges.is_empty() {
        let vias: Vec<_> = bridges
            .into_iter()
            .map(|(x, y, r)| ((x, y), r, None))
            .collect();
        contacts(&mut uf, &pts, &segs, &vias, &[], tol, &norm, None)?;
    }
    graph_rank(uf, &pts, &segs, tol, &norm, true)
}

// Directional checks share the same sampling path in scalar and batch mode.
type Target = (f64, f64, f64, f64, f64);
fn vectors(pts: &[Pt]) -> Vec<Target> {
    pts.windows(2)
        .map(|w| {
            let (x, y) = w[0];
            let d = delta(w[0], w[1]);
            let l2 = sq(d);
            (x, y, d.0, d.1, if l2 >= 1e-12 { 1.0 / l2 } else { 0.0 })
        })
        .collect()
}

fn deviation(
    norm: &Norm,
    src: &[Pt],
    target: &[Target],
    limit: f64,
    early: f64,
    skip: bool,
) -> PyResult<(bool, bool)> {
    let mut exceeds = false;
    let mut within = |p: Pt| {
        let mut best = f64::INFINITY;
        for &(x, y, dx, dy, inv) in target {
            let t = dot(delta((x, y), p), (dx, dy)) * inv;
            let foot = if inv == 0.0 || t <= 0.0 {
                (x, y)
            } else if t >= 1.0 {
                (x + dx, y + dy)
            } else {
                (x + t * dx, y + t * dy)
            };
            best = best.min(sq(delta(foot, p)));
            if best <= early {
                break;
            }
        }
        exceeds |= best > early;
        best <= limit * limit
    };
    let trim = usize::from(skip && src.len() >= 2);
    for &p in &src[trim..src.len() - trim] {
        if !within(p) {
            return Ok((false, true));
        }
    }
    for w in src.windows(2) {
        let (dx, dy) = delta(w[0], w[1]);
        let count = (norm.length(dx, dy)? / 0.4).min(15.0) as usize + 1;
        let inv = 1.0 / count as f64;
        for k in 1..count {
            let t = k as f64 * inv;
            if !within((w[0].0 + t * dx, w[0].1 + t * dy)) {
                return Ok((false, true));
            }
        }
    }
    Ok((true, exceeds))
}

#[pyfunction]
pub fn jog_direction(
    py: Python<'_>,
    src: Vec<Pt>,
    target: Vec<Target>,
    limit: f64,
    early: f64,
    skip: bool,
) -> PyResult<(bool, bool)> {
    deviation(&Norm::new(py)?, &src, &target, limit, early, skip)
}

#[pyfunction]
pub fn jog_deviations(
    py: Python<'_>,
    span: Vec<Pt>,
    batch: Vec<(Vec<Pt>, f64, f64)>,
) -> PyResult<Vec<(bool, bool)>> {
    let norm = Norm::new(py)?;
    let orig = vectors(&span);
    batch
        .into_iter()
        .map(|(pts, limit, early)| {
            let cand = vectors(&pts);
            let (a, b) = if orig.len() > cand.len() {
                ((&span, &cand), (&pts, &orig))
            } else {
                ((&pts, &orig), (&span, &cand))
            };
            let (ok, ex) = deviation(&norm, a.0, a.1, limit, early, true)?;
            if !ok {
                return Ok((false, true));
            }
            let (ok2, ex2) = deviation(&norm, b.0, b.1, limit, early, true)?;
            Ok((ok2, ex || ex2))
        })
        .collect()
}

// (dx, dy, length, angle modulo 180). Missing boundary edges have length 0.
type Leg = (f64, f64, f64, f64);
type Metrics = (usize, bool, usize, f64, bool);
#[inline]
fn py_round4(v: f64) -> f64 {
    if !v.is_finite() {
        return v;
    }
    let q = crate::sexpr_fast::quantize_coord(v, 4);
    if q == 0 {
        if v.is_sign_negative() { -0.0 } else { 0.0 }
    } else {
        (q as f64) / 10000.0
    }
}

#[inline]
fn add_key_coord(v: f64) -> i64 {
    (v * 10000.0 + if v >= 0.0 { 0.5 } else { -0.5 }) as i64
}

fn eval_cand_metrics(
    norm: &Norm<'_>,
    pts: &[Pt],
    prev: Leg,
    next: Leg,
) -> PyResult<Metrics> {
    let mut bends = 0usize;
    let mut hook = false;
    let mut off = 0usize;
    let mut turn = |a: Leg, b: Leg| {
        let da = (a.3 - b.3).abs() % 180.0;
        let da = da.min(180.0 - da);
        bends += usize::from(da > 2.0);
        let rem = da % 45.0;
        off += usize::from(rem.min(45.0 - rem) > 1.0);
        if a.2 > 1e-6 && b.2 > 1e-6 {
            hook |= (a.0 * b.0 + a.1 * b.1) / (a.2 * b.2) < -0.10;
        }
    };
    let mut first = prev;
    let mut last = prev;
    let mut length = 0.0;
    for (k, w) in pts.windows(2).enumerate() {
        let (dx, dy) = delta(w[0], w[1]);
        let len = norm.length(dx, dy)?;
        let leg = (dx, dy, len, dy.atan2(dx).to_degrees().rem_euclid(180.0));
        length += len;
        if k == 0 {
            first = leg;
        }
        if k > 0 || (prev.2 > 1e-6 && len > 1e-6) {
            turn(last, leg);
        }
        last = leg;
    }
    if next.2 > 1e-6 && last.2 > 1e-6 {
        turn(last, next);
    }
    let right = pts.len() == 3
        && (first.0 * last.0 + first.1 * last.1).abs() < 1e-4 * first.2 * last.2;
    Ok((bends, hook, off, length, right))
}

#[inline]
fn sum_py_compat(vals: impl Iterator<Item = f64>, compensated: bool) -> f64 {
    if !compensated {
        return vals.sum();
    }
    // Neumaier compensated summation matching CPython 3.12+ float sum()
    let mut sum = 0.0f64;
    let mut c = 0.0f64;
    for x in vals {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            c += (sum - t) + x;
        } else {
            c += (x - t) + sum;
        }
        sum = t;
    }
    sum + c
}

#[inline]
fn dedup_sorted_round4_preserving_sign(vals: impl Iterator<Item = f64>) -> Vec<f64> {
    // Matches Python `sorted({round(v, 4) for v in vals})` including preserving
    // the sign of the first-seen zero (-0.0 vs +0.0).
    let mut uniq: Vec<f64> = Vec::new();
    for v in vals {
        let r = py_round4(v);
        if !uniq.iter().any(|&u| u == r) {
            uniq.push(r);
        }
    }
    uniq.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    uniq
}

fn generate_pro_octolinear_inter(
    norm: &Norm<'_>,
    a: Pt,
    b: Pt,
    span_poly: &[Pt],
    cur_bends: usize,
    max_dev: f64,
    prefer_face_corners: bool,
    allow_micro_90: bool,
    conservative: bool,
    compensated_sum: bool,
) -> PyResult<Vec<Vec<Pt>>> {
    let (ax, ay) = a;
    let (bx, by) = b;
    let dx = bx - ax;
    let dy = by - ay;
    let adx = dx.abs();
    let ady = dy.abs();
    let sx = if dx >= 0.0 { 1.0 } else { -1.0 };
    let sy = if dy >= 0.0 { 1.0 } else { -1.0 };

    let mut out: Vec<Vec<Pt>> = Vec::with_capacity(16);
    let mut seen: Vec<Vec<(i64, i64)>> = Vec::with_capacity(16);

    let mut add = |pts_inter: Vec<Pt>| {
        let key: Vec<(i64, i64)> = pts_inter
            .iter()
            .map(|p| (add_key_coord(p.0), add_key_coord(p.1)))
            .collect();
        if seen.iter().any(|k| *k == key) {
            return;
        }
        let mut px0 = ax;
        let mut py0 = ay;
        for &(px1, py1) in &pts_inter {
            let ddx = px1 - px0;
            let ddy = py1 - py0;
            if ddx * ddx + ddy * ddy < 1e-8 {
                return;
            }
            px0 = px1;
            py0 = py1;
        }
        let ddx = bx - px0;
        let ddy = by - py0;
        if ddx * ddx + ddy * ddy < 1e-8 {
            return;
        }
        seen.push(key);
        out.push(pts_inter);
    };

    // 0-bend & 1-bend candidates (_octolinear_intermediates)
    if adx < 1e-9 || ady < 1e-9 || (adx - ady).abs() < 1e-6 {
        add(Vec::new());
    }
    if adx >= ady {
        add(vec![(py_round4(ax + sx * ady), py_round4(by))]);
        add(vec![(py_round4(bx - sx * ady), py_round4(ay))]);
    } else {
        add(vec![(py_round4(bx), py_round4(ay + sy * adx))]);
        add(vec![(py_round4(ax), py_round4(by - sy * adx))]);
    }

    // _poly_has_hook(span_poly)
    let mut has_hook = false;
    if span_poly.len() >= 3 {
        for q in 1..(span_poly.len() - 1) {
            let vx1 = span_poly[q].0 - span_poly[q - 1].0;
            let vy1 = span_poly[q].1 - span_poly[q - 1].1;
            let vx2 = span_poly[q + 1].0 - span_poly[q].0;
            let vy2 = span_poly[q + 1].1 - span_poly[q].1;
            let l1 = norm.length(vx1, vy1)?;
            let l2 = norm.length(vx2, vy2)?;
            if l1 > 1e-6 && l2 > 1e-6 && (vx1 * vx2 + vy1 * vy2) / (l1 * l2) < -0.10 {
                has_hook = true;
                break;
            }
        }
    }

    let mut has_micro_leg = false;
    if allow_micro_90 && cur_bends >= 2 && !prefer_face_corners && !has_hook {
        for qi in 0..span_poly.len().saturating_sub(1) {
            let ldx = span_poly[qi + 1].0 - span_poly[qi].0;
            let ldy = span_poly[qi + 1].1 - span_poly[qi].1;
            if ldx * ldx + ldy * ldy < 0.2025 {
                has_micro_leg = true;
                break;
            }
        }
    }
    if (prefer_face_corners || has_hook || has_micro_leg)
        && cur_bends >= 2
        && adx > 0.04
        && ady > 0.04
    {
        add(vec![(py_round4(ax), py_round4(by))]);
        add(vec![(py_round4(bx), py_round4(ay))]);
    }
    if (cur_bends < 2 && !has_hook) || span_poly.len() < 4 {
        return Ok(out);
    }

    let inter_verts = &span_poly[1..(span_poly.len() - 1)];

    // A. Parallel-offset 45-chamfered trunk
    let par_cap = if conservative { 0.30 } else if max_dev < 0.85 { max_dev } else { 0.85 };
    if adx > 0.12 && ady <= par_cap && ady < 0.35 * adx {
        if !inter_verts.is_empty() {
            let mut mn = inter_verts[0].1;
            let mut mx = mn;
            for p in &inter_verts[1..] {
                if p.1 < mn { mn = p.1; }
                if p.1 > mx { mx = p.1; }
            }
            let mut yt_cands = Vec::with_capacity(4);
            yt_cands.push(mn);
            yt_cands.push(mx);
            yt_cands.push(0.5 * (mn + mx));
            if cur_bends >= 3 && inter_verts.len() >= 3 {
                let s_ys = dedup_sorted_round4_preserving_sign(inter_verts.iter().map(|p| p.1));
                if s_ys.len() >= 3 {
                    yt_cands.push(s_ys[s_ys.len() / 2]);
                }
            }
            for yt in yt_cands {
                let d1 = (yt - ay).abs();
                let d2 = (yt - by).abs();
                if d1.max(d2) > max_dev || d1 + d2 >= adx - 0.02 {
                    continue;
                }
                let mut inter_pts = Vec::with_capacity(2);
                if d1 > 1e-4 {
                    inter_pts.push((py_round4(ax + sx * d1), py_round4(yt)));
                }
                if d2 > 1e-4 {
                    inter_pts.push((py_round4(bx - sx * d2), py_round4(yt)));
                }
                if !inter_pts.is_empty() {
                    add(inter_pts);
                }
            }
        }
    } else if ady > 0.12 && adx <= par_cap && adx < 0.35 * ady {
        if !inter_verts.is_empty() {
            let mut mn = inter_verts[0].0;
            let mut mx = mn;
            for p in &inter_verts[1..] {
                if p.0 < mn { mn = p.0; }
                if p.0 > mx { mx = p.0; }
            }
            let mut xt_cands = Vec::with_capacity(4);
            xt_cands.push(mn);
            xt_cands.push(mx);
            xt_cands.push(0.5 * (mn + mx));
            if cur_bends >= 3 && inter_verts.len() >= 3 {
                let s_xs = dedup_sorted_round4_preserving_sign(inter_verts.iter().map(|p| p.0));
                if s_xs.len() >= 3 {
                    xt_cands.push(s_xs[s_xs.len() / 2]);
                }
            }
            for xt in xt_cands {
                let d1 = (xt - ax).abs();
                let d2 = (xt - bx).abs();
                if d1.max(d2) > max_dev || d1 + d2 >= ady - 0.02 {
                    continue;
                }
                let mut inter_pts = Vec::with_capacity(2);
                if d1 > 1e-4 {
                    inter_pts.push((py_round4(xt), py_round4(ay + sy * d1)));
                }
                if d2 > 1e-4 {
                    inter_pts.push((py_round4(xt), py_round4(by - sy * d2)));
                }
                if !inter_pts.is_empty() {
                    add(inter_pts);
                }
            }
        }
    } else if (adx - ady).abs() < 1e-3 && adx > 0.12 {
        let inv_s2 = 0.7071067811865475f64;
        let nx_v = -sy * inv_s2;
        let ny_v = sx * inv_s2;
        if !inter_verts.is_empty() {
            let mut mn = (inter_verts[0].0 - ax) * nx_v + (inter_verts[0].1 - ay) * ny_v;
            let mut mx = mn;
            for p in &inter_verts[1..] {
                let off = (p.0 - ax) * nx_v + (p.1 - ay) * ny_v;
                if off < mn { mn = off; }
                if off > mx { mx = off; }
            }
            for d in [mn, mx, 0.5 * (mn + mx)] {
                if !(0.015 <= d.abs() && d.abs() <= max_dev) {
                    continue;
                }
                let step = d.abs() * 1.4142135623730951f64;
                if 2.0 * step >= adx - 0.02 {
                    continue;
                }
                let (m1, m2) = if -sx * sy * d > 0.0 {
                    (
                        (py_round4(ax + sx * step), py_round4(ay)),
                        (py_round4(bx), py_round4(by - sy * step)),
                    )
                } else {
                    (
                        (py_round4(ax), py_round4(ay + sy * step)),
                        (py_round4(bx - sx * step), py_round4(by)),
                    )
                };
                add(vec![m1, m2]);
            }
        }
    }

    // B. Midpoint & extreme-corridor Z-chords
    if adx > 0.04 && ady > 0.04 && (adx - ady).abs() > 0.01 {
        let mut mid_pts: Vec<Pt> = Vec::with_capacity(6);
        mid_pts.push(span_poly[span_poly.len() / 2]);
        if inter_verts.len() >= 2 {
            let n_iv = inter_verts.len() as f64;
            let cx = sum_py_compat(inter_verts.iter().map(|p| p.0), compensated_sum) / n_iv;
            let cy = sum_py_compat(inter_verts.iter().map(|p| p.1), compensated_sum) / n_iv;
            mid_pts.push((cx, cy));
            let lo_x = ax.min(bx);
            let hi_x = ax.max(bx);
            let lo_y = ay.min(by);
            let hi_y = ay.max(by);
            let in_xs = dedup_sorted_round4_preserving_sign(
                inter_verts
                    .iter()
                    .filter(|p| p.0 > lo_x + 0.015 && p.0 < hi_x - 0.015)
                    .map(|p| p.0),
            );
            let in_ys = dedup_sorted_round4_preserving_sign(
                inter_verts
                    .iter()
                    .filter(|p| p.1 > lo_y + 0.015 && p.1 < hi_y - 0.015)
                    .map(|p| p.1),
            );
            if !in_xs.is_empty() {
                mid_pts.push((in_xs[0], cy));
                if in_xs.len() > 1 {
                    mid_pts.push((*in_xs.last().unwrap(), cy));
                }
            }
            if !in_ys.is_empty() {
                mid_pts.push((cx, in_ys[0]));
                if in_ys.len() > 1 {
                    mid_pts.push((cx, *in_ys.last().unwrap()));
                }
            }
        }
        for (mx, my) in mid_pts {
            if adx > ady {
                let x1 = mx - sx * ady * 0.5;
                let x2 = mx + sx * ady * 0.5;
                if (x1 - ax) * sx > 0.02 && (bx - x2) * sx > 0.02 {
                    add(vec![(py_round4(x1), py_round4(ay)), (py_round4(x2), py_round4(by))]);
                }
                let dy1 = my - ay;
                let dy2 = by - my;
                if dy1 * sy > 0.02 && dy2 * sy > 0.02 {
                    let x1 = ax + sx * dy1.abs();
                    let x2 = bx - sx * dy2.abs();
                    if (x2 - x1) * sx > 0.02 {
                        add(vec![(py_round4(x1), py_round4(my)), (py_round4(x2), py_round4(my))]);
                    }
                }
            } else {
                let y1 = my - sy * adx * 0.5;
                let y2 = my + sy * adx * 0.5;
                if (y1 - ay) * sy > 0.02 && (by - y2) * sy > 0.02 {
                    add(vec![(py_round4(ax), py_round4(y1)), (py_round4(bx), py_round4(y2))]);
                }
                let dx1 = mx - ax;
                let dx2 = bx - mx;
                if dx1 * sx > 0.02 && dx2 * sx > 0.02 {
                    let y1 = ay + sy * dx1.abs();
                    let y2 = by - sy * dx2.abs();
                    if (y2 - y1) * sy > 0.02 {
                        add(vec![(py_round4(mx), py_round4(y1)), (py_round4(mx), py_round4(y2))]);
                    }
                }
            }
        }
    }

    Ok(out)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn jog_pro_candidates_and_metrics(
    py: Python<'_>,
    span_poly: Vec<Pt>,
    cur_bends: usize,
    max_dev: f64,
    prefer_face_corners: bool,
    allow_micro_90: bool,
    conservative: bool,
    straight_only: bool,
    prev: Leg,
    next: Leg,
    orig_eff_bends: usize,
    orig_has_hook: bool,
) -> PyResult<Option<Vec<(Vec<Pt>, Metrics)>>> {
    if span_poly.len() < 2 {
        return Ok(Some(Vec::new()));
    }
    // Codex Low #1/#2/#4: cleanly defer nonfinite or astronomical coordinates
    // to Python so exact NaN/Inf/Overflow/arbitrary-precision semantics hold.
    const COORD_BOUND: f64 = 1e8;
    if !max_dev.is_finite()
        || !prev.0.is_finite() || !prev.1.is_finite() || !prev.2.is_finite() || !prev.3.is_finite()
        || !next.0.is_finite() || !next.1.is_finite() || !next.2.is_finite() || !next.3.is_finite()
        || span_poly.iter().any(|p| {
            !p.0.is_finite() || !p.1.is_finite()
                || p.0.abs() > COORD_BOUND || p.1.abs() > COORD_BOUND
        })
    {
        return Ok(None);
    }
    let version = py.version_info();
    let compensated_sum = (version.major, version.minor) >= (3, 12);
    let norm = Norm::new(py)?;
    let a = span_poly[0];
    let b = *span_poly.last().unwrap();
    let inters = generate_pro_octolinear_inter(
        &norm,
        a,
        b,
        &span_poly,
        cur_bends,
        max_dev,
        prefer_face_corners,
        allow_micro_90,
        conservative,
        compensated_sum,
    )?;
    let mut results: Vec<(Vec<Pt>, Metrics)> = Vec::with_capacity(inters.len());
    for inter in inters {
        if straight_only && !inter.is_empty() {
            continue;
        }
        let mut pts = Vec::with_capacity(inter.len() + 2);
        pts.push(a);
        pts.extend_from_slice(&inter);
        pts.push(b);
        let metric = eval_cand_metrics(&norm, &pts, prev, next)?;
        let (cand_eff_bends, new_has_hook, _, _, _) = metric;
        if cand_eff_bends > orig_eff_bends {
            continue;
        }
        if new_has_hook && !(orig_has_hook && cand_eff_bends < orig_eff_bends) {
            continue;
        }
        results.push((pts, metric));
    }
    Ok(Some(results))
}

#[pyfunction]
pub fn jog_metrics(
    py: Python<'_>,
    batch: Vec<Vec<Pt>>,
    prev: Leg,
    next: Leg,
) -> PyResult<Vec<Metrics>> {
    let norm = Norm::new(py)?;
    batch
        .iter()
        .map(|pts| {
            let mut bends = 0;
            let mut hook = false;
            let mut off = 0;
            let mut turn = |a: Leg, b: Leg| {
                let da = (a.3 - b.3).abs() % 180.0;
                let da = da.min(180.0 - da);
                bends += usize::from(da > 2.0);
                let rem = da % 45.0;
                off += usize::from(rem.min(45.0 - rem) > 1.0);
                if a.2 > 1e-6 && b.2 > 1e-6 {
                    hook |= (a.0 * b.0 + a.1 * b.1) / (a.2 * b.2) < -0.10;
                }
            };
            let mut first = prev;
            let mut last = prev;
            let mut length = 0.0;
            for (k, w) in pts.windows(2).enumerate() {
                let (dx, dy) = delta(w[0], w[1]);
                let len = norm.length(dx, dy)?;
                let leg = (dx, dy, len, dy.atan2(dx).to_degrees().rem_euclid(180.0));
                length += len;
                if k == 0 {
                    first = leg;
                }
                if k > 0 || (prev.2 > 1e-6 && len > 1e-6) {
                    turn(last, leg);
                }
                last = leg;
            }
            if next.2 > 1e-6 && last.2 > 1e-6 {
                turn(last, next);
            }
            let right = pts.len() == 3
                && (first.0 * last.0 + first.1 * last.1).abs() < 1e-4 * first.2 * last.2;
            Ok((bends, hook, off, length, right))
        })
        .collect()
}

// Mirror _ForeignGrid's incremental splice and 1 mm cells. IDs distinguish
// coincident segments so removing one never removes its neighbours.
type Record = (usize, i64, f64, f64, f64, f64, f64, f64, f64, f64, f64);
#[pyclass]
#[derive(Default)]
pub struct JogForeignIndex {
    grid: Map<Cell, Vec<usize>>,
    records: Map<usize, Record>,
}
fn occupied(rec: &Record) -> impl Iterator<Item = Cell> {
    let ((x, y), (u, v)) = cell_range((rec.6, rec.7, rec.8, rec.9), 1.0);
    cells(((x - 1, y - 1), (u + 1, v + 1)))
}
fn seg_distance_sq(a: Pt, b: Pt, c: Pt, d: Pt) -> f64 {
    let cross = |u: Pt, v: Pt| u.0 * v.1 - u.1 * v.0;
    let (u, v) = (delta(a, b), delta(c, d));
    let denom = cross(u, v);
    if denom.abs() > 1e-12 {
        let q = delta(a, c);
        if (0.0..=1.0).contains(&(cross(q, v) / denom))
            && (0.0..=1.0).contains(&(cross(q, u) / denom))
        {
            return 0.0;
        }
    }
    let dist = |p: Pt, s: Pt, e: Pt| {
        let leg = delta(s, e);
        if sq(leg) < 1e-12 {
            return sq(delta(s, p));
        }
        let t = dot(delta(s, p), leg) / sq(leg);
        let foot = if t <= 0.0 {
            s
        } else if t >= 1.0 {
            e
        } else {
            (s.0 + t * leg.0, s.1 + t * leg.1)
        };
        sq(delta(foot, p))
    };
    dist(a, c, d)
        .min(dist(b, c, d))
        .min(dist(c, a, b))
        .min(dist(d, a, b))
}

#[pymethods]
impl JogForeignIndex {
    #[new]
    fn new(records: Vec<Record>) -> Self {
        let mut index = Self::default();
        index.splice(vec![], records);
        index
    }
    fn splice(&mut self, removed: Vec<usize>, added: Vec<Record>) {
        for id in removed {
            if let Some(rec) = self.records.remove(&id) {
                for c in occupied(&rec) {
                    if let Some(ids) = self.grid.get_mut(&c) {
                        ids.retain(|&i| i != id);
                    }
                }
            }
        }
        for rec in added {
            for c in occupied(&rec) {
                self.grid.entry(c).or_default().push(rec.0);
            }
            self.records.insert(rec.0, rec);
        }
    }
    fn near(&self, net: i64, a: Pt, b: Pt, len: f64, ang: f64, guard: f64) -> bool {
        let (dx, dy) = delta(a, b);
        let unit = (dx / len, dy / len);
        let bb = bounds(a, b);
        let r = expand(bb, guard);
        let ((x, y), (u, v)) = cell_range(bb, 1.0);
        let pad = guard.ceil().max(1.0) as i64;
        let mut seen = Set::default();
        for c in cells(((x - pad, y - pad), (u + pad, v + pad))) {
            let Some(ids) = self.grid.get(&c) else {
                continue;
            };
            for &id in ids {
                if !seen.insert(id) {
                    continue;
                }
                let (_, other, sx, sy, ex, ey, x0, y0, x1, y1, angle) = self.records[&id];
                if net == other || !overlaps(r, (x0, y0, x1, y1)) {
                    continue;
                }
                let da = (ang - angle).abs();
                if da.min(180.0 - da) > 10.0 {
                    continue;
                }
                let (s, e) = ((sx, sy), (ex, ey));
                let t0 = dot(delta(a, s), unit);
                let t1 = dot(delta(a, e), unit);
                if t0.max(t1).min(len) - t0.min(t1).max(0.0) < 0.8 {
                    continue;
                }
                if seg_distance_sq(a, b, s, e) < guard * guard {
                    return true;
                }
            }
        }
        false
    }
}


/// Reusable zero-allocation connectivity evaluator for repeated
/// `analyze_conn_excluding(graph, excluded_segs, excluded_vias)` calls
/// (e.g. StrictRemovalModel.trial, 100k+ calls per big board).
#[pyclass]
pub struct ConnGraphFast {
    num_points: usize,
    num_segments: usize,
    edges: Vec<(u32, u32)>,
    pad_ids: Vec<u32>,
    via_index_repr: Vec<(i64, u32)>,
    via_point_ids: FxHashMap<i64, Vec<u32>>,
    // Reusable scratch buffers (zero heap allocation per eval call)
    parent: Vec<u32>,
    excl_stamp: Vec<u32>,
    root_count_stamp: Vec<u32>,
    root_counts: Vec<u32>,
    copper_stamp: Vec<u32>,
    unique_pad_roots: Vec<u32>,
    pad_roots: Vec<u32>,
    stamp_gen: u32,
}

#[inline]
fn find_root(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        let gp = parent[p as usize];
        parent[x as usize] = gp;
        x = gp;
    }
    x
}

#[pymethods]
impl ConnGraphFast {
    #[new]
    pub fn new(
        num_points: usize,
        edges: Vec<(i64, i64)>,
        pad_ids: Vec<i64>,
        via_index_repr: Vec<(i64, i64)>,
        via_point_ids: Vec<(i64, Vec<i64>)>,
        num_segments: usize,
    ) -> PyResult<Self> {
        if num_points > (u32::MAX as usize) {
            return Err(PyValueError::new_err("ConnGraphFast: num_points overflow"));
        }
        let np_i64 = num_points as i64;
        let mut e_vec = Vec::with_capacity(edges.len());
        for (a, b) in edges {
            if a < 0 || a >= np_i64 || b < 0 || b >= np_i64 {
                return Err(PyValueError::new_err("ConnGraphFast: edge out of range"));
            }
            e_vec.push((a as u32, b as u32));
        }
        let mut p_vec = Vec::with_capacity(pad_ids.len());
        for p in pad_ids {
            if p < 0 || p >= np_i64 {
                return Err(PyValueError::new_err("ConnGraphFast: pad_id out of range"));
            }
            p_vec.push(p as u32);
        }
        let mut vr_vec = Vec::with_capacity(via_index_repr.len());
        for (j, vid) in via_index_repr {
            if vid < 0 || vid >= np_i64 {
                return Err(PyValueError::new_err("ConnGraphFast: via_repr out of range"));
            }
            vr_vec.push((j, vid as u32));
        }
        let mut vp_map: FxHashMap<i64, Vec<u32>> = FxHashMap::default();
        for (j, pts) in via_point_ids {
            let mut vpts = Vec::with_capacity(pts.len());
            for pt in pts {
                if pt >= 0 && pt < np_i64 {
                    vpts.push(pt as u32);
                }
            }
            vp_map.insert(j, vpts);
        }
        let n_pads = p_vec.len();
        Ok(Self {
            num_points,
            num_segments,
            edges: e_vec,
            pad_ids: p_vec,
            via_index_repr: vr_vec,
            via_point_ids: vp_map,
            parent: vec![0u32; num_points],
            excl_stamp: vec![0u32; num_points],
            root_count_stamp: vec![0u32; num_points],
            root_counts: vec![0u32; num_points],
            copper_stamp: vec![0u32; num_points],
            unique_pad_roots: Vec::with_capacity(n_pads),
            pad_roots: vec![0u32; n_pads],
            stamp_gen: 0,
        })
    }

    /// Evaluate connectivity excluding `excluded_segs` and `excluded_vias`.
    /// Returns `(num_pad_components, num_copper_components, disconnected_pad_indices)`.
    pub fn eval(
        &mut self,
        excluded_segs: Vec<i64>,
        excluded_vias: Vec<i64>,
    ) -> (usize, usize, Vec<usize>) {
        if self.pad_ids.is_empty() {
            return (0, 0, Vec::new());
        }
        let np = self.num_points;
        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.excl_stamp.fill(0);
            self.root_count_stamp.fill(0);
            self.copper_stamp.fill(0);
            self.stamp_gen = 1;
        }
        let gen = self.stamp_gen;

        for (i, slot) in self.parent.iter_mut().enumerate() {
            *slot = i as u32;
        }

        // Mark excluded segment endpoints (2*i, 2*i+1)
        for &s in &excluded_segs {
            if s >= 0 {
                let p0 = (s as usize).saturating_mul(2);
                if p0 < np {
                    self.excl_stamp[p0] = gen;
                }
                if p0 + 1 < np {
                    self.excl_stamp[p0 + 1] = gen;
                }
            }
        }
        // Mark excluded via points
        let has_excl_vias = !excluded_vias.is_empty();
        if has_excl_vias {
            for &vj in &excluded_vias {
                if let Some(pts) = self.via_point_ids.get(&vj) {
                    for &pt in pts {
                        self.excl_stamp[pt as usize] = gen;
                    }
                }
            }
        }

        // Union all non-excluded edges
        for &(a, b) in &self.edges {
            if self.excl_stamp[a as usize] == gen || self.excl_stamp[b as usize] == gen {
                continue;
            }
            let ra = find_root(&mut self.parent, a);
            let rb = find_root(&mut self.parent, b);
            if ra != rb {
                self.parent[rb as usize] = ra;
            }
        }

        // Count pad roots in first-seen pad order (matches Python defaultdict + max tie-break)
        self.unique_pad_roots.clear();
        let mut num_copper: usize = 0;
        for (idx, &pid) in self.pad_ids.iter().enumerate() {
            let r = find_root(&mut self.parent, pid);
            self.pad_roots[idx] = r;
            let ru = r as usize;
            if self.root_count_stamp[ru] != gen {
                self.root_count_stamp[ru] = gen;
                self.root_counts[ru] = 1;
                self.unique_pad_roots.push(r);
            } else {
                self.root_counts[ru] += 1;
            }
            if self.copper_stamp[ru] != gen {
                self.copper_stamp[ru] = gen;
                num_copper += 1;
            }
        }

        let num_pad_comps = self.unique_pad_roots.len();
        let mut main_root = self.unique_pad_roots[0];
        let mut best_cnt = self.root_counts[main_root as usize];
        for &r in &self.unique_pad_roots[1..] {
            let c = self.root_counts[r as usize];
            if c > best_cnt {
                best_cnt = c;
                main_root = r;
            }
        }

        // Count copper components across non-excluded vias and segments
        for &(j, vid) in &self.via_index_repr {
            if has_excl_vias && excluded_vias.contains(&j) {
                continue;
            }
            let r = find_root(&mut self.parent, vid) as usize;
            if self.copper_stamp[r] != gen {
                self.copper_stamp[r] = gen;
                num_copper += 1;
            }
        }
        for i in 0..self.num_segments {
            let p0 = 2 * i;
            if p0 < np && self.excl_stamp[p0] == gen {
                continue;
            }
            if p0 < np {
                let r = find_root(&mut self.parent, p0 as u32) as usize;
                if self.copper_stamp[r] != gen {
                    self.copper_stamp[r] = gen;
                    num_copper += 1;
                }
            }
        }

        let mut disconn = Vec::new();
        if num_pad_comps > 1 {
            for (idx, &r) in self.pad_roots.iter().enumerate() {
                if r != main_root {
                    disconn.push(idx);
                }
            }
        }
        (num_pad_comps, num_copper, disconn)
    }

    /// Wave 59: Fast strict-removal gate check without constructing disconnected-pad lists.
    /// Returns:
    ///   0 => REJECT (num_pad_comps > max_pad_comps or check_copper && num_copper > max_cu_comps)
    ///   1 => PASS (passes count limits AND num_pad_comps <= 1 so disconnected_pads is empty)
    ///   2 => NEED_DISC_CHECK (1 < num_pad_comps <= max_pad_comps; caller checks base_disc superset)
    pub fn eval_strict_ok(
        &mut self,
        excluded_segs: Vec<i64>,
        excluded_vias: Vec<i64>,
        max_pad_comps: usize,
        max_cu_comps: usize,
        check_copper: bool,
    ) -> u8 {
        if self.pad_ids.is_empty() {
            return 1;
        }
        let np = self.num_points;
        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.excl_stamp.fill(0);
            self.root_count_stamp.fill(0);
            self.copper_stamp.fill(0);
            self.stamp_gen = 1;
        }
        let gen = self.stamp_gen;

        for (i, slot) in self.parent.iter_mut().enumerate() {
            *slot = i as u32;
        }

        for &s in &excluded_segs {
            if s >= 0 {
                let p0 = (s as usize).saturating_mul(2);
                if p0 < np {
                    self.excl_stamp[p0] = gen;
                }
                if p0 + 1 < np {
                    self.excl_stamp[p0 + 1] = gen;
                }
            }
        }
        let has_excl_vias = !excluded_vias.is_empty();
        if has_excl_vias {
            for &vj in &excluded_vias {
                if let Some(pts) = self.via_point_ids.get(&vj) {
                    for &pt in pts {
                        self.excl_stamp[pt as usize] = gen;
                    }
                }
            }
        }

        for &(a, b) in &self.edges {
            if self.excl_stamp[a as usize] == gen || self.excl_stamp[b as usize] == gen {
                continue;
            }
            let ra = find_root(&mut self.parent, a);
            let rb = find_root(&mut self.parent, b);
            if ra != rb {
                self.parent[rb as usize] = ra;
            }
        }

        let mut num_pad_comps: usize = 0;
        let mut num_copper: usize = 0;
        for &pid in &self.pad_ids {
            let ru = find_root(&mut self.parent, pid) as usize;
            if self.root_count_stamp[ru] != gen {
                self.root_count_stamp[ru] = gen;
                num_pad_comps += 1;
                if num_pad_comps > max_pad_comps {
                    return 0;
                }
            }
            if check_copper && self.copper_stamp[ru] != gen {
                self.copper_stamp[ru] = gen;
                num_copper += 1;
                if num_copper > max_cu_comps {
                    return 0;
                }
            }
        }

        if check_copper {
            for &(j, vid) in &self.via_index_repr {
                if has_excl_vias && excluded_vias.contains(&j) {
                    continue;
                }
                let r = find_root(&mut self.parent, vid) as usize;
                if self.copper_stamp[r] != gen {
                    self.copper_stamp[r] = gen;
                    num_copper += 1;
                    if num_copper > max_cu_comps {
                        return 0;
                    }
                }
            }
            for i in 0..self.num_segments {
                let p0 = 2 * i;
                if p0 < np && self.excl_stamp[p0] == gen {
                    continue;
                }
                if p0 < np {
                    let r = find_root(&mut self.parent, p0 as u32) as usize;
                    if self.copper_stamp[r] != gen {
                        self.copper_stamp[r] = gen;
                        num_copper += 1;
                        if num_copper > max_cu_comps {
                            return 0;
                        }
                    }
                }
            }
        }

        if num_pad_comps <= 1 { 1 } else { 2 }
    }

    /// Wave 59: O(V + E) iterative Tarjan articulation-point prefilter over the
    /// segment-contracted active graph G_c(prev_segs, prev_vias).
    /// Returns `reject[i] == 1` ONLY when removing single segment `i` alone
    /// (on top of prev_segs, prev_vias with no additional dropped vias) is
    /// mathematically proven to exceed `max_pad_comps` or `max_cu_comps`.
    pub fn prepare_single_seg_cut_reject(
        &mut self,
        prev_segs: Vec<i64>,
        prev_vias: Vec<i64>,
        max_pad_comps: usize,
        max_cu_comps: usize,
    ) -> Vec<u8> {
        let ns = self.num_segments;
        let mut reject = vec![0u8; ns];
        if ns == 0 || self.pad_ids.is_empty() {
            return reject;
        }
        let np = self.num_points;

        // Mark excluded points from prev_segs and prev_vias
        let mut excl = vec![false; np];
        let mut seg_excl = vec![false; ns];
        for &s in &prev_segs {
            if s >= 0 {
                let su = s as usize;
                if su < ns {
                    seg_excl[su] = true;
                }
                let p0 = su.saturating_mul(2);
                if p0 < np {
                    excl[p0] = true;
                }
                if p0 + 1 < np {
                    excl[p0 + 1] = true;
                }
            }
        }
        let mut via_excl_set: Set<i64> = Set::default();
        for &vj in &prev_vias {
            via_excl_set.insert(vj);
            if let Some(pts) = self.via_point_ids.get(&vj) {
                for &pt in pts {
                    excl[pt as usize] = true;
                }
            }
        }

        // Identify non-segment point IDs (pads, via points, via reprs).
        // If any pad or non-excluded via repr is already marked excluded (synthetic
        // overlapping IDs), bail conservatively so exact eval() handles it.
        let mut non_seg_pt = vec![false; np];
        for &pid in &self.pad_ids {
            let pu = pid as usize;
            if excl[pu] {
                return reject;
            }
            non_seg_pt[pu] = true;
        }
        for &(j, vid) in &self.via_index_repr {
            let vu = vid as usize;
            if !via_excl_set.contains(&j) && excl[vu] {
                return reject;
            }
            non_seg_pt[vu] = true;
        }
        for pts in self.via_point_ids.values() {
            for &pt in pts {
                non_seg_pt[pt as usize] = true;
            }
        }

        // Segment i is contractible iff active, 2*i+1 < np, neither endpoint is a
        // pad/via point, and edge (2*i, 2*i+1) exists in self.edges.
        let mut has_self_edge = vec![false; ns];
        for &(a, b) in &self.edges {
            let au = a as usize;
            let bu = b as usize;
            if (au ^ 1) == bu {
                let si = au >> 1;
                if si < ns {
                    has_self_edge[si] = true;
                }
            }
        }
        let mut contractible = vec![false; ns];
        let mut node_of = vec![u32::MAX; np];
        let mut n_nodes: usize = 0;
        for i in 0..ns {
            let p0 = 2 * i;
            let p1 = p0 + 1;
            if !seg_excl[i]
                && p1 < np
                && !excl[p0]
                && !excl[p1]
                && has_self_edge[i]
                && !non_seg_pt[p0]
                && !non_seg_pt[p1]
            {
                contractible[i] = true;
                let nid = n_nodes as u32;
                n_nodes += 1;
                node_of[p0] = nid;
                node_of[p1] = nid;
            }
        }
        for p in 0..np {
            if !excl[p] && node_of[p] == u32::MAX {
                node_of[p] = n_nodes as u32;
                n_nodes += 1;
            }
        }
        if n_nodes == 0 {
            return reject;
        }

        // Mark copper and pad flags on contracted vertices
        let mut is_copper = vec![0u32; n_nodes];
        let mut has_pad = vec![0u32; n_nodes];
        for &pid in &self.pad_ids {
            let u = node_of[pid as usize] as usize;
            is_copper[u] = 1;
            has_pad[u] = 1;
        }
        for &(j, vid) in &self.via_index_repr {
            if !via_excl_set.contains(&j) {
                let u = node_of[vid as usize] as usize;
                is_copper[u] = 1;
            }
        }
        for i in 0..ns {
            let p0 = 2 * i;
            if p0 < np && !excl[p0] {
                let u = node_of[p0] as usize;
                is_copper[u] = 1;
            }
        }

        // Map contracted node -> contractible segment index (if any)
        let mut node_to_seg = vec![u32::MAX; n_nodes];
        for i in 0..ns {
            if contractible[i] {
                node_to_seg[node_of[2 * i] as usize] = i as u32;
            }
        }

        // Build CSR adjacency list of G_c
        let mut deg = vec![0usize; n_nodes];
        for &(a, b) in &self.edges {
            let au = a as usize;
            let bu = b as usize;
            if excl[au] || excl[bu] {
                continue;
            }
            let na = node_of[au] as usize;
            let nb = node_of[bu] as usize;
            if na != nb {
                deg[na] += 1;
                deg[nb] += 1;
            }
        }
        let mut head = vec![0usize; n_nodes + 1];
        for u in 0..n_nodes {
            head[u + 1] = head[u] + deg[u];
        }
        let mut adj = vec![0u32; head[n_nodes]];
        let mut cur = head[..n_nodes].to_vec();
        for &(a, b) in &self.edges {
            let au = a as usize;
            let bu = b as usize;
            if excl[au] || excl[bu] {
                continue;
            }
            let na = node_of[au] as usize;
            let nb = node_of[bu] as usize;
            if na != nb {
                adj[cur[na]] = nb as u32;
                cur[na] += 1;
                adj[cur[nb]] = na as u32;
                cur[nb] += 1;
            }
        }

        // Iterative Tarjan articulation-point DFS over all components of G_c
        let mut tin = vec![0u32; n_nodes];
        let mut low = vec![0u32; n_nodes];
        let mut sub_cu = vec![0u32; n_nodes];
        let mut sub_pad = vec![0u32; n_nodes];
        let mut cut_cu_pieces = vec![0u32; n_nodes];
        let mut cut_cu_total = vec![0u32; n_nodes];
        let mut cut_pad_pieces = vec![0u32; n_nodes];
        let mut cut_pad_total = vec![0u32; n_nodes];
        let mut seg_stats: Vec<(usize, usize, usize, bool)> = Vec::new();
        let mut cur_copper_comps: usize = 0;
        let mut cur_pad_comps: usize = 0;
        let mut timer: u32 = 0;
        let mut comp_nodes: Vec<usize> = Vec::new();
        let mut stack: Vec<(usize, usize, usize)> = Vec::new();
        const NONE_PARENT: usize = usize::MAX;

        for start in 0..n_nodes {
            if tin[start] != 0 {
                continue;
            }
            comp_nodes.clear();
            timer += 1;
            tin[start] = timer;
            low[start] = timer;
            sub_cu[start] = is_copper[start];
            sub_pad[start] = has_pad[start];
            comp_nodes.push(start);
            stack.push((start, NONE_PARENT, head[start]));

            while let Some((u, parent, mut ei)) = stack.pop() {
                let end_e = head[u + 1];
                let mut pushed_child = false;
                while ei < end_e {
                    let v = adj[ei] as usize;
                    ei += 1;
                    if v == parent {
                        continue;
                    }
                    if tin[v] == 0 {
                        stack.push((u, parent, ei));
                        timer += 1;
                        tin[v] = timer;
                        low[v] = timer;
                        sub_cu[v] = is_copper[v];
                        sub_pad[v] = has_pad[v];
                        comp_nodes.push(v);
                        stack.push((v, u, head[v]));
                        pushed_child = true;
                        break;
                    } else if tin[v] < low[u] {
                        low[u] = tin[v];
                    }
                }
                if !pushed_child && parent != NONE_PARENT {
                    if low[u] < low[parent] {
                        low[parent] = low[u];
                    }
                    sub_cu[parent] += sub_cu[u];
                    sub_pad[parent] += sub_pad[u];
                    if parent == start || low[u] >= tin[parent] {
                        if sub_cu[u] > 0 {
                            cut_cu_pieces[parent] += 1;
                            cut_cu_total[parent] += sub_cu[u];
                        }
                        if sub_pad[u] > 0 {
                            cut_pad_pieces[parent] += 1;
                            cut_pad_total[parent] += sub_pad[u];
                        }
                    }
                }
            }

            let comp_cu = sub_cu[start];
            let comp_pad = sub_pad[start];
            if comp_cu > 0 {
                cur_copper_comps += 1;
            }
            if comp_pad > 0 {
                cur_pad_comps += 1;
            }
            let comp_has_pad = comp_pad > 0;
            for &u in &comp_nodes {
                let si_u32 = node_to_seg[u];
                if si_u32 == u32::MAX {
                    continue;
                }
                let (m_cu, m_pad) = if u == start {
                    (cut_cu_pieces[u] as usize, cut_pad_pieces[u] as usize)
                } else {
                    let parent_cu = comp_cu.saturating_sub(cut_cu_total[u] + is_copper[u]);
                    let parent_pad = comp_pad.saturating_sub(cut_pad_total[u] + has_pad[u]);
                    (
                        cut_cu_pieces[u] as usize + usize::from(parent_cu > 0),
                        cut_pad_pieces[u] as usize + usize::from(parent_pad > 0),
                    )
                };
                seg_stats.push((si_u32 as usize, m_cu, m_pad, comp_has_pad));
            }
        }

        for (si, m_cu, m_pad, comp_has_pad) in seg_stats {
            let new_cu = cur_copper_comps - 1 + m_cu;
            let new_pad = cur_pad_comps - usize::from(comp_has_pad) + m_pad;
            if new_cu > max_cu_comps || new_pad > max_pad_comps {
                reject[si] = 1;
            }
        }
        reject
    }
}


/// Concatenate a list of 2D int32 arrays (each N_i x cols, cols in {2, 3})
/// and return lexicographically sorted unique rows — exact bit-for-bit match
/// to `np.unique(np.concatenate(arrays), axis=0)`, ~150x faster than NumPy's
/// void-struct sort on large keepout cell arrays.
#[pyfunction]
pub fn concat_dedup_i32_rows_rs<'py>(
    py: Python<'py>,
    arrays: Vec<PyReadonlyArray2<'py, i32>>,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    if cols != 2 && cols != 3 {
        return Err(PyValueError::new_err("cols must be 2 or 3"));
    }
    let total_rows: usize = arrays.iter().map(|a| a.shape()[0]).sum();
    if total_rows == 0 {
        let empty = numpy::ndarray::Array2::<i32>::zeros((0, cols));
        return Ok(empty.into_pyarray(py));
    }
    if cols == 3 {
        let mut rows: Vec<[i32; 3]> = Vec::with_capacity(total_rows);
        for arr in &arrays {
            let v = arr.as_array();
            if v.ncols() != 3 {
                return Err(PyValueError::new_err("expected array with 3 columns"));
            }
            if let Some(sl) = v.as_slice() {
                for ch in sl.chunks_exact(3) {
                    rows.push([ch[0], ch[1], ch[2]]);
                }
            } else {
                for r in 0..v.nrows() {
                    rows.push([v[(r, 0)], v[(r, 1)], v[(r, 2)]]);
                }
            }
        }
        rows.sort_unstable();
        rows.dedup();
        let n = rows.len();
        let mut flat = Vec::with_capacity(n * 3);
        for r in rows {
            flat.push(r[0]);
            flat.push(r[1]);
            flat.push(r[2]);
        }
        let out = numpy::ndarray::Array2::from_shape_vec((n, 3), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    } else {
        let mut rows: Vec<[i32; 2]> = Vec::with_capacity(total_rows);
        for arr in &arrays {
            let v = arr.as_array();
            if v.ncols() != 2 {
                return Err(PyValueError::new_err("expected array with 2 columns"));
            }
            if let Some(sl) = v.as_slice() {
                for ch in sl.chunks_exact(2) {
                    rows.push([ch[0], ch[1]]);
                }
            } else {
                for r in 0..v.nrows() {
                    rows.push([v[(r, 0)], v[(r, 1)]]);
                }
            }
        }
        rows.sort_unstable();
        rows.dedup();
        let n = rows.len();
        let mut flat = Vec::with_capacity(n * 2);
        for r in rows {
            flat.push(r[0]);
            flat.push(r[1]);
        }
        let out = numpy::ndarray::Array2::from_shape_vec((n, 2), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    }
}

#[inline]
fn py_round_i32(v: f64) -> i32 {
    let f = v.floor();
    let diff = v - f;
    if diff < 0.5 {
        f as i32
    } else if diff > 0.5 {
        (f + 1.0) as i32
    } else {
        let fi = f as i64;
        if (fi & 1) == 0 { fi as i32 } else { (fi + 1) as i32 }
    }
}

#[inline]
fn seg_dist_sq_pt(fx: f64, fy: f64, x1: f64, y1: f64, vx: f64, vy: f64, inv_len2: f64) -> f64 {
    let t = (((fx - x1) * vx + (fy - y1) * vy) * inv_len2).clamp(0.0, 1.0);
    let dx = fx - (x1 + t * vx);
    let dy = fy - (y1 + t * vy);
    dx * dx + dy * dy
}

fn paint_domain_halo_into(
    mask: &mut [bool],
    ny: usize,
    nx: usize,
    gx0: i32,
    gy0: i32,
    bx0: f64,
    by0: f64,
    bx1: f64,
    by1: f64,
    step: f64,
    circles: &[(f64, f64, f64)],
    capsules: &[(f64, f64, f64, f64, f64)],
) {
    if ny == 0 || nx == 0 || step <= 0.0 || mask.len() < ny * nx {
        return;
    }
    if nx > (i32::MAX as usize) || ny > (i32::MAX as usize) {
        return;
    }
    let Some(gx1) = gx0.checked_add((nx as i32) - 1) else {
        return;
    };
    let Some(gy1) = gy0.checked_add((ny as i32) - 1) else {
        return;
    };
    let inv_step = 1.0 / step;

    // Track per-row unpainted [row_lo[r], row_hi[r]) bounds and saturated row count.
    // Whenever a paint span trims row_lo/row_hi until empty, mark row saturated;
    // when all rows are saturated, stop immediately without touching remaining objects.
    let mut row_lo: Vec<usize> = vec![0; ny];
    let mut row_hi: Vec<usize> = vec![nx; ny];
    let mut full_rows: usize = 0;

    #[inline]
    fn fill_row_span(
        mask: &mut [bool],
        nx: usize,
        row: usize,
        lx0: usize,
        lx1: usize,
        row_lo: &mut [usize],
        row_hi: &mut [usize],
        full_rows: &mut usize,
    ) {
        let rlo = row_lo[row];
        let rhi = row_hi[row];
        if rlo >= rhi {
            return;
        }
        let fl0 = lx0.max(rlo);
        let fl1_excl = (lx1 + 1).min(rhi);
        if fl0 >= fl1_excl {
            return;
        }
        let row_off = row * nx;
        mask[row_off + fl0..row_off + fl1_excl].fill(true);
        let mut nlo = rlo;
        let mut nhi = rhi;
        if fl0 == rlo {
            nlo = fl1_excl;
        }
        if fl1_excl == rhi {
            nhi = fl0;
        }
        if nlo >= nhi {
            row_lo[row] = nx;
            row_hi[row] = 0;
            *full_rows += 1;
        } else {
            row_lo[row] = nlo;
            row_hi[row] = nhi;
        }
    }

    for &(cx, cy, r_mm) in circles {
        if full_rows == ny {
            return;
        }
        let gx = py_round_i32(cx * inv_step);
        let gy = py_round_i32(cy * inv_step);
        let rc = (r_mm / step).ceil() as i32;
        if gx + rc < gx0 || gx - rc > gx1 || gy + rc < gy0 || gy - rc > gy1 {
            continue;
        }
        if rc <= 0 {
            let lx = gx - gx0;
            let ly = gy - gy0;
            if lx >= 0 && lx < (nx as i32) && ly >= 0 && ly < (ny as i32) {
                fill_row_span(
                    mask, nx, ly as usize, lx as usize, lx as usize,
                    &mut row_lo, &mut row_hi, &mut full_rows,
                );
            }
            continue;
        }
        let r2 = (rc as i64) * (rc as i64);
        let dy_lo = (-rc).max(gy0 - gy);
        let dy_hi = rc.min(gy1 - gy);
        for dy in dy_lo..=dy_hi {
            let row = (gy + dy - gy0) as usize;
            if row_lo[row] >= row_hi[row] {
                continue;
            }
            let rem = r2 - (dy as i64) * (dy as i64);
            let mut dx_max = (rem as f64).sqrt().floor() as i32;
            while ((dx_max as i64) + 1) * ((dx_max as i64) + 1) <= rem {
                dx_max += 1;
            }
            while (dx_max as i64) * (dx_max as i64) > rem {
                dx_max -= 1;
            }
            let lx0 = (gx - dx_max - gx0).max(0) as usize;
            let lx1 = (gx + dx_max - gx0).min((nx as i32) - 1);
            if lx1 < (lx0 as i32) {
                continue;
            }
            fill_row_span(
                mask, nx, row, lx0, lx1 as usize,
                &mut row_lo, &mut row_hi, &mut full_rows,
            );
            if full_rows == ny {
                return;
            }
        }
    }

    for &(x1, y1, x2, y2, r_mm) in capsules {
        if full_rows == ny {
            return;
        }
        let sx0 = bx0.max(x1.min(x2) - r_mm);
        let sx1 = bx1.min(x1.max(x2) + r_mm);
        let sy0 = by0.max(y1.min(y2) - r_mm);
        let sy1 = by1.min(y1.max(y2) + r_mm);
        if sx0 > sx1 || sy0 > sy1 {
            continue;
        }
        let cg0 = py_round_i32(sx0 * inv_step).max(gx0);
        let cg1 = py_round_i32(sx1 * inv_step).min(gx1);
        let rg0 = py_round_i32(sy0 * inv_step).max(gy0);
        let rg1 = py_round_i32(sy1 * inv_step).min(gy1);
        if cg1 < cg0 || rg1 < rg0 {
            continue;
        }
        let vx = x2 - x1;
        let vy = y2 - y1;
        let len2 = vx * vx + vy * vy;
        let r_lim = r_mm + 1e-6;
        let r_lim2 = r_lim * r_lim;
        if len2 > 1e-12 {
            let inv_len2 = 1.0 / len2;
            let len = len2.sqrt();
            let nx_off = -vy * (r_lim / len);
            let ny_off = vx * (r_lim / len);
            let vy_abs_ok = vy.abs() > 1e-12;
            let inv_vy = if vy_abs_ok { 1.0 / vy } else { 0.0 };
            for rg in rg0..=rg1 {
                let row = (rg - gy0) as usize;
                if row_lo[row] >= row_hi[row] {
                    continue;
                }
                let fy = (rg as f64) * step;
                let mut x_min = f64::INFINITY;
                let mut x_max = f64::NEG_INFINITY;
                let dy1 = fy - y1;
                let rem1 = r_lim2 - dy1 * dy1;
                if rem1 >= 0.0 {
                    let dx = rem1.sqrt();
                    let lo = x1 - dx;
                    let hi = x1 + dx;
                    if lo < x_min { x_min = lo; }
                    if hi > x_max { x_max = hi; }
                }
                let dy2 = fy - y2;
                let rem2 = r_lim2 - dy2 * dy2;
                if rem2 >= 0.0 {
                    let dx = rem2.sqrt();
                    let lo = x2 - dx;
                    let hi = x2 + dx;
                    if lo < x_min { x_min = lo; }
                    if hi > x_max { x_max = hi; }
                }
                if vy_abs_ok {
                    // Two parallel offset edges: (p1 +- n_off) -> (p2 +- n_off)
                    for sign in [-1.0_f64, 1.0_f64] {
                        let ay = y1 + sign * ny_off;
                        let t = (fy - ay) * inv_vy;
                        if t >= 0.0 && t <= 1.0 {
                            let xh = (x1 + sign * nx_off) + t * vx;
                            if xh < x_min { x_min = xh; }
                            if xh > x_max { x_max = xh; }
                        }
                    }
                }
                if !x_min.is_finite() || !x_max.is_finite() {
                    continue;
                }
                let mut c_lo = ((x_min * inv_step).floor() as i32).max(cg0);
                let mut c_hi = ((x_max * inv_step).ceil() as i32).min(cg1);
                if c_lo > c_hi {
                    continue;
                }
                // Exact 1-2 cell boundary snap to match pixelwise `<= r_lim2` bit-for-bit.
                while c_lo > cg0
                    && seg_dist_sq_pt(((c_lo - 1) as f64) * step, fy, x1, y1, vx, vy, inv_len2)
                        <= r_lim2
                {
                    c_lo -= 1;
                }
                while c_lo <= c_hi
                    && seg_dist_sq_pt((c_lo as f64) * step, fy, x1, y1, vx, vy, inv_len2)
                        > r_lim2
                {
                    c_lo += 1;
                }
                if c_lo > c_hi {
                    continue;
                }
                while c_hi < cg1
                    && seg_dist_sq_pt(((c_hi + 1) as f64) * step, fy, x1, y1, vx, vy, inv_len2)
                        <= r_lim2
                {
                    c_hi += 1;
                }
                while c_hi >= c_lo
                    && seg_dist_sq_pt((c_hi as f64) * step, fy, x1, y1, vx, vy, inv_len2)
                        > r_lim2
                {
                    c_hi -= 1;
                }
                if c_lo <= c_hi {
                    fill_row_span(
                        mask, nx, row, (c_lo - gx0) as usize, (c_hi - gx0) as usize,
                        &mut row_lo, &mut row_hi, &mut full_rows,
                    );
                    if full_rows == ny {
                        return;
                    }
                }
            }
        } else {
            for rg in rg0..=rg1 {
                let row = (rg - gy0) as usize;
                if row_lo[row] >= row_hi[row] {
                    continue;
                }
                let fy = (rg as f64) * step;
                let dy = fy - y1;
                let dy2 = dy * dy;
                if dy2 > r_lim2 {
                    continue;
                }
                let dx = (r_lim2 - dy2).sqrt();
                let mut c_lo = (((x1 - dx) * inv_step).floor() as i32).max(cg0);
                let mut c_hi = (((x1 + dx) * inv_step).ceil() as i32).min(cg1);
                if c_lo > c_hi {
                    continue;
                }
                while c_lo > cg0 {
                    let fx = ((c_lo - 1) as f64) * step - x1;
                    if fx * fx + dy2 <= r_lim2 { c_lo -= 1; } else { break; }
                }
                while c_lo <= c_hi {
                    let fx = (c_lo as f64) * step - x1;
                    if fx * fx + dy2 > r_lim2 { c_lo += 1; } else { break; }
                }
                if c_lo > c_hi {
                    continue;
                }
                while c_hi < cg1 {
                    let fx = ((c_hi + 1) as f64) * step - x1;
                    if fx * fx + dy2 <= r_lim2 { c_hi += 1; } else { break; }
                }
                while c_hi >= c_lo {
                    let fx = (c_hi as f64) * step - x1;
                    if fx * fx + dy2 > r_lim2 { c_hi -= 1; } else { break; }
                }
                if c_lo <= c_hi {
                    fill_row_span(
                        mask, nx, row, (c_lo - gx0) as usize, (c_hi - gx0) as usize,
                        &mut row_lo, &mut row_hi, &mut full_rows,
                    );
                    if full_rows == ny {
                        return;
                    }
                }
            }
        }
    }
}

fn paint_domain_halo_impl(
    ny: usize,
    nx: usize,
    gx0: i32,
    gy0: i32,
    bx0: f64,
    by0: f64,
    bx1: f64,
    by1: f64,
    step: f64,
    circles: &[(f64, f64, f64)],
    capsules: &[(f64, f64, f64, f64, f64)],
) -> Vec<bool> {
    let mut mask = vec![false; ny * nx];
    paint_domain_halo_into(&mut mask, ny, nx, gx0, gy0, bx0, by0, bx1, by1, step, circles, capsules);
    mask
}

/// Clone `base_mask` and OR-paint additional circles and capsules directly into it.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn paint_domain_halo_or_rs<'py>(
    py: Python<'py>,
    base_mask: PyReadonlyArray2<'py, bool>,
    gx0: i32,
    gy0: i32,
    bx0: f64,
    by0: f64,
    bx1: f64,
    by1: f64,
    step: f64,
    circles: Vec<(f64, f64, f64)>,
    capsules: Vec<(f64, f64, f64, f64, f64)>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let v = base_mask.as_array();
    let ny = v.nrows();
    let nx = v.ncols();
    let mut flat = if let Some(sl) = v.as_slice() {
        sl.to_vec()
    } else {
        let mut buf = Vec::with_capacity(ny * nx);
        for r in 0..ny {
            for c in 0..nx {
                buf.push(v[(r, c)]);
            }
        }
        buf
    };
    paint_domain_halo_into(&mut flat, ny, nx, gx0, gy0, bx0, by0, bx1, by1, step, &circles, &capsules);
    let out = numpy::ndarray::Array2::from_shape_vec((ny, nx), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

/// Concatenate a list of (N_i, cols) int32 arrays (cols=2 or 3), sort+dedup once,
/// and emit vertical spans (M, cols+1) directly (skips intermediate concat+dedup copy).
#[pyfunction]
pub fn concat_cells_to_vertical_spans_rs<'py>(
    py: Python<'py>,
    arrays: Vec<PyReadonlyArray2<'py, i32>>,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    if cols != 2 && cols != 3 {
        return Err(PyValueError::new_err("concat_cells_to_vertical_spans_rs: expected cols 2 or 3"));
    }
    let total_rows: usize = arrays.iter().map(|a| a.as_array().nrows()).sum();
    if total_rows == 0 {
        let empty = numpy::ndarray::Array2::<i32>::zeros((0, cols + 1));
        return Ok(empty.into_pyarray(py));
    }
    if cols == 3 {
        let mut pts: Vec<(i32, i32, i32)> = Vec::with_capacity(total_rows);
        for arr in &arrays {
            let v = arr.as_array();
            if v.ncols() != 3 {
                return Err(PyValueError::new_err("expected array with 3 columns"));
            }
            if let Some(sl) = v.as_slice() {
                for ch in sl.chunks_exact(3) {
                    pts.push((ch[2], ch[0], ch[1]));
                }
            } else {
                for r in 0..v.nrows() {
                    pts.push((v[(r, 2)], v[(r, 0)], v[(r, 1)]));
                }
            }
        }
        pts.sort_unstable();
        pts.dedup();
        let mut flat: Vec<i32> = Vec::with_capacity(pts.len().min(65536) * 4);
        let mut i = 0usize;
        while i < pts.len() {
            let (layer, gx, lo) = pts[i];
            let mut hi = lo;
            i += 1;
            while i < pts.len() && pts[i].0 == layer && pts[i].1 == gx && hi.checked_add(1) == Some(pts[i].2) {
                hi = pts[i].2;
                i += 1;
            }
            flat.push(gx);
            flat.push(lo);
            flat.push(hi);
            flat.push(layer);
        }
        let m = flat.len() / 4;
        let out = numpy::ndarray::Array2::from_shape_vec((m, 4), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    } else {
        let mut pts: Vec<(i32, i32)> = Vec::with_capacity(total_rows);
        for arr in &arrays {
            let v = arr.as_array();
            if v.ncols() != 2 {
                return Err(PyValueError::new_err("expected array with 2 columns"));
            }
            if let Some(sl) = v.as_slice() {
                for ch in sl.chunks_exact(2) {
                    pts.push((ch[0], ch[1]));
                }
            } else {
                for r in 0..v.nrows() {
                    pts.push((v[(r, 0)], v[(r, 1)]));
                }
            }
        }
        pts.sort_unstable();
        pts.dedup();
        let mut flat: Vec<i32> = Vec::with_capacity(pts.len().min(65536) * 3);
        let mut i = 0usize;
        while i < pts.len() {
            let (gx, lo) = pts[i];
            let mut hi = lo;
            i += 1;
            while i < pts.len() && pts[i].0 == gx && hi.checked_add(1) == Some(pts[i].1) {
                hi = pts[i].1;
                i += 1;
            }
            flat.push(gx);
            flat.push(lo);
            flat.push(hi);
        }
        let m = flat.len() / 3;
        let out = numpy::ndarray::Array2::from_shape_vec((m, 3), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    }
}

/// Convert deduplicated or arbitrary (N, 3) [gx, gy, layer] -> (M, 4) [gx, y_lo, y_hi, layer]
/// or (N, 2) [gx, gy] -> (M, 3) [gx, y_lo, y_hi] vertical spans for GridObstacleMap span batch APIs.
#[pyfunction]
pub fn cells_to_vertical_spans_rs<'py>(
    py: Python<'py>,
    cells: PyReadonlyArray2<'py, i32>,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let v = cells.as_array();
    let n = v.nrows();
    let cols = v.ncols();
    if cols != 2 && cols != 3 {
        return Err(PyValueError::new_err("cells_to_vertical_spans_rs: expected 2 or 3 columns"));
    }
    if n == 0 {
        let empty = numpy::ndarray::Array2::<i32>::zeros((0, cols + 1));
        return Ok(empty.into_pyarray(py));
    }
    if cols == 3 {
        let mut pts: Vec<(i32, i32, i32)> = Vec::with_capacity(n);
        if let Some(sl) = v.as_slice() {
            for ch in sl.chunks_exact(3) {
                pts.push((ch[2], ch[0], ch[1]));
            }
        } else {
            for r in 0..n {
                pts.push((v[(r, 2)], v[(r, 0)], v[(r, 1)]));
            }
        }
        pts.sort_unstable();
        pts.dedup();
        let mut flat: Vec<i32> = Vec::with_capacity(pts.len().min(65536) * 4);
        let mut i = 0usize;
        while i < pts.len() {
            let (layer, gx, lo) = pts[i];
            let mut hi = lo;
            i += 1;
            while i < pts.len() && pts[i].0 == layer && pts[i].1 == gx && hi.checked_add(1) == Some(pts[i].2) {
                hi = pts[i].2;
                i += 1;
            }
            flat.push(gx);
            flat.push(lo);
            flat.push(hi);
            flat.push(layer);
        }
        let m = flat.len() / 4;
        let out = numpy::ndarray::Array2::from_shape_vec((m, 4), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    } else {
        let mut pts: Vec<(i32, i32)> = Vec::with_capacity(n);
        if let Some(sl) = v.as_slice() {
            for ch in sl.chunks_exact(2) {
                pts.push((ch[0], ch[1]));
            }
        } else {
            for r in 0..n {
                pts.push((v[(r, 0)], v[(r, 1)]));
            }
        }
        pts.sort_unstable();
        pts.dedup();
        let mut flat: Vec<i32> = Vec::with_capacity(pts.len().min(65536) * 3);
        let mut i = 0usize;
        while i < pts.len() {
            let (gx, lo) = pts[i];
            let mut hi = lo;
            i += 1;
            while i < pts.len() && pts[i].0 == gx && hi.checked_add(1) == Some(pts[i].1) {
                hi = pts[i].1;
                i += 1;
            }
            flat.push(gx);
            flat.push(lo);
            flat.push(hi);
        }
        let m = flat.len() / 3;
        let out = numpy::ndarray::Array2::from_shape_vec((m, 3), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    }
}


/// Wave 46: Bit-exact channel-centering side-clearance evaluator mirroring
/// `py_router/beautify.py::_side_clearances_obs` + `_run_asymmetry`.
#[pyclass]
pub struct CorridorObsFast {
    /// Segment records: [ax, ay, dx, dy, inv_l2, hw, x0, y0, x1, y1]
    segs: Vec<[f64; 10]>,
    /// Via records: [vx, vy, vr]
    vias: Vec<[f64; 3]>,
}

impl CorridorObsFast {
    #[inline]
    fn eval_sample_impl(
        &self,
        px: f64,
        py: f64,
        nx: f64,
        ny: f64,
        max_ch_dist: f64,
        max_ch_dist_sq: f64,
    ) -> (Option<f64>, Option<f64>) {
        let mut d_pos: Option<f64> = None;
        let mut d_neg: Option<f64> = None;
        let px_lo = px - max_ch_dist;
        let px_hi = px + max_ch_dist;
        let py_lo = py - max_ch_dist;
        let py_hi = py + max_ch_dist;

        for s in &self.segs {
            if s[8] < px_lo || s[6] > px_hi || s[9] < py_lo || s[7] > py_hi {
                continue;
            }
            let ax = s[0];
            let ay = s[1];
            let dx = s[2];
            let dy = s[3];
            let inv_l2 = s[4];
            let (vx, vy) = if inv_l2 == 0.0 {
                (ax - px, ay - py)
            } else {
                let t = ((px - ax) * dx + (py - ay) * dy) * inv_l2;
                if t <= 0.0 {
                    (ax - px, ay - py)
                } else if t >= 1.0 {
                    (ax + dx - px, ay + dy - py)
                } else {
                    (ax + t * dx - px, ay + t * dy - py)
                }
            };
            let d2 = vx * vx + vy * vy;
            if d2 > max_ch_dist_sq || d2 < 1e-12 {
                continue;
            }
            let proj = vx * nx + vy * ny;
            if proj * proj < 0.1225 * d2 {
                continue;
            }
            let mut eff_d = d2.sqrt() - s[5];
            if eff_d < 0.0 {
                eff_d = 0.0;
            }
            if proj > 0.0 {
                if match d_pos {
                    None => true,
                    Some(cur) => eff_d < cur,
                } {
                    d_pos = Some(eff_d);
                }
            } else if match d_neg {
                None => true,
                Some(cur) => eff_d < cur,
            } {
                d_neg = Some(eff_d);
            }
        }

        for v in &self.vias {
            let vx = v[0] - px;
            let vy = v[1] - py;
            let d2 = vx * vx + vy * vy;
            if d2 > max_ch_dist_sq || d2 < 1e-12 {
                continue;
            }
            let proj = vx * nx + vy * ny;
            if proj * proj < 0.1225 * d2 {
                continue;
            }
            let mut eff_d = d2.sqrt() - v[2];
            if eff_d < 0.0 {
                eff_d = 0.0;
            }
            if proj > 0.0 {
                if match d_pos {
                    None => true,
                    Some(cur) => eff_d < cur,
                } {
                    d_pos = Some(eff_d);
                }
            } else if match d_neg {
                None => true,
                Some(cur) => eff_d < cur,
            } {
                d_neg = Some(eff_d);
            }
        }

        (d_pos, d_neg)
    }
}

#[pymethods]
impl CorridorObsFast {
    #[new]
    fn new(
        segs: Vec<(f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)>,
        vias: Vec<(f64, f64, f64)>,
    ) -> Self {
        let mut s_out = Vec::with_capacity(segs.len());
        for (ax, ay, dx, dy, inv_l2, hw, x0, y0, x1, y1) in segs {
            s_out.push([ax, ay, dx, dy, inv_l2, hw, x0, y0, x1, y1]);
        }
        let mut v_out = Vec::with_capacity(vias.len());
        for (vx, vy, vr) in vias {
            v_out.push([vx, vy, vr]);
        }
        Self {
            segs: s_out,
            vias: v_out,
        }
    }

    fn is_empty(&self) -> bool {
        self.segs.is_empty() && self.vias.is_empty()
    }

    fn __bool__(&self) -> bool {
        !self.is_empty()
    }

    fn __len__(&self) -> usize {
        self.segs.len() + self.vias.len()
    }

    fn eval_run_samples(
        &self,
        ax: f64,
        ay: f64,
        bx: f64,
        by: f64,
        nx: f64,
        ny: f64,
        n_s: usize,
        max_ch_dist: f64,
    ) -> PyResult<Vec<(Option<f64>, Option<f64>)>> {
        if n_s > 1_000_000 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "CorridorObsFast.eval_run_samples: n_s exceeds maximum (1_000_000)",
            ));
        }
        let max_ch_dist_sq = max_ch_dist * max_ch_dist;
        let denom = n_s.saturating_sub(1).max(1) as f64;
        let dx_ab = bx - ax;
        let dy_ab = by - ay;
        let mut out = Vec::with_capacity(n_s);
        for k in 0..n_s {
            let t = 0.15 + 0.70 * ((k as f64) / denom);
            let px = ax + t * dx_ab;
            let py = ay + t * dy_ab;
            out.push(self.eval_sample_impl(px, py, nx, ny, max_ch_dist, max_ch_dist_sq));
        }
        Ok(out)
    }
}

#[cfg(test)]
fn mask2d_shell_impl(src: &[bool], ny: usize, nx: usize, shell_wall: i32) -> Vec<bool> {
    if shell_wall <= 0 {
        return src.to_vec();
    }
    let k = shell_wall as usize;
    let w = 2 * k + 1;
    if ny < w || nx < w {
        return src.to_vec();
    }
    // Exact O(1)-per-pixel single-pass row-major streaming box erosion:
    // Eliminates two full-mask allocations (h_ok, eroded) and all column-strided
    // cache misses by keeping an L1-sized v_run[nx] vector across sequential rows.
    let mut out = src.to_vec();
    let mut v_run = vec![0u32; nx];
    let w_u32 = w as u32;
    let c_start = w - 1;
    for r in 0..ny {
        let row_src = &src[r * nx..(r + 1) * nx];
        let mut hrun = 0usize;
        // First w-1 columns only build up horizontal run; c >= w-1 emits center cc = c - k
        for c in 0..c_start {
            if row_src[c] {
                hrun += 1;
            } else {
                hrun = 0;
            }
        }
        if r >= k {
            let out_row = &mut out[(r - k) * nx..(r - k + 1) * nx];
            for c in c_start..nx {
                let cc = c - k;
                if row_src[c] {
                    hrun += 1;
                    if hrun >= w {
                        let vr = v_run[cc] + 1;
                        v_run[cc] = vr;
                        if vr >= w_u32 {
                            out_row[cc] = false;
                        }
                    } else {
                        v_run[cc] = 0;
                    }
                } else {
                    hrun = 0;
                    v_run[cc] = 0;
                }
            }
        } else {
            for c in c_start..nx {
                let cc = c - k;
                if row_src[c] {
                    hrun += 1;
                    if hrun >= w {
                        v_run[cc] += 1;
                    } else {
                        v_run[cc] = 0;
                    }
                } else {
                    hrun = 0;
                    v_run[cc] = 0;
                }
            }
        }
    }
    out
}

/// Extract vertical spans directly from a (ny, nx) boolean mask, optionally
/// applying an exact `shell_wall`-pass 3x3 erosion shell (`_shell_of_mask`).
/// When `layer >= 0`, emits (M, 4) [gx, y_lo, y_hi, layer]; when `layer < 0`,
/// emits (M, 3) [gx, y_lo, y_hi].

/// Wave 30C: Fast 8-byte word scan for first/last `true` and popcount on `&[bool]`.
#[inline]
fn row_first_true(row: &[bool]) -> Option<usize> {
    let n = row.len();
    let ptr = row.as_ptr() as *const u8;
    let mut i = 0usize;
    while i + 8 <= n {
        let w = unsafe { std::ptr::read_unaligned(ptr.add(i) as *const u64) };
        if w != 0 {
            for k in 0..8 {
                if row[i + k] {
                    return Some(i + k);
                }
            }
        }
        i += 8;
    }
    while i < n {
        if row[i] {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn row_last_true(row: &[bool]) -> Option<usize> {
    let mut i = row.len();
    let ptr = row.as_ptr() as *const u8;
    while i >= 8 {
        i -= 8;
        let w = unsafe { std::ptr::read_unaligned(ptr.add(i) as *const u64) };
        if w != 0 {
            for k in (0..8).rev() {
                if row[i + k] {
                    return Some(i + k);
                }
            }
        }
    }
    while i > 0 {
        i -= 1;
        if row[i] {
            return Some(i);
        }
    }
    None
}

#[inline]
fn slice_all_true(sl: &[bool]) -> bool {
    const ONES: u64 = 0x0101_0101_0101_0101;
    let n = sl.len();
    let ptr = sl.as_ptr() as *const u8;
    let mut i = 0usize;
    while i + 8 <= n {
        let w = unsafe { std::ptr::read_unaligned(ptr.add(i) as *const u64) };
        if w != ONES {
            return false;
        }
        i += 8;
    }
    while i < n {
        if !sl[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
fn slice_count_true(sl: &[bool]) -> usize {
    let n = sl.len();
    let ptr = sl.as_ptr() as *const u8;
    let mut i = 0usize;
    let mut total = 0usize;
    // Accumulate up to 255 8-byte words into 8 parallel byte lanes before folding
    while i + 8 <= n {
        let mut acc = 0u64;
        let chunk_end = (i + 255 * 8).min(n & !7);
        while i < chunk_end {
            acc += unsafe { std::ptr::read_unaligned(ptr.add(i) as *const u64) };
            i += 8;
        }
        total += (acc & 0xFF) as usize
            + ((acc >> 8) & 0xFF) as usize
            + ((acc >> 16) & 0xFF) as usize
            + ((acc >> 24) & 0xFF) as usize
            + ((acc >> 32) & 0xFF) as usize
            + ((acc >> 40) & 0xFF) as usize
            + ((acc >> 48) & 0xFF) as usize
            + ((acc >> 56) & 0xFF) as usize;
    }
    while i < n {
        total += sl[i] as usize;
        i += 1;
    }
    total
}

/// Bitpacked `u64` separable box-erosion shell (`orig & !erode_{2k+1}(orig)`)
/// using binary-doubling horizontal shift-AND + Van Herk 3-op vertical AND,
/// followed by direct 64-column XOR vertical-span extraction.
/// 100% bit-exact with `mask2d_shell_impl` + `extract_spans_strip_mined`.
#[allow(clippy::too_many_arguments)]
fn extract_shell_spans_bitpacked(
    src_slice: &[bool],
    stride: usize,
    sr0: usize,
    sny: usize,
    sc0: usize,
    snx: usize,
    shell_wall: i32,
    gx_base: i32,
    gy_base: i32,
    layer: i32,
    flat: &mut Vec<i32>,
) {
    let k = shell_wall as usize;
    let w = 2 * k + 1;
    let words = (snx + 63) >> 6;
    let rem_bits = snx & 63;
    let last_mask = if rem_bits == 0 { !0u64 } else { (1u64 << rem_bits) - 1 };

    // 1. Pack (sny, snx) bool sub-rectangle directly into bitpacked u64 rows
    let mut orig_bits = vec![0u64; sny * words];
    for r in 0..sny {
        let src_row = &src_slice[(sr0 + r) * stride + sc0..(sr0 + r) * stride + sc0 + snx];
        let dst_row = &mut orig_bits[r * words..(r + 1) * words];
        let ptr = src_row.as_ptr() as *const u8;
        for wi in 0..words {
            let c_base = wi << 6;
            let c_len = (snx - c_base).min(64);
            let mut word = 0u64;
            let full8 = c_len >> 3;
            for b8 in 0..full8 {
                let v8 = unsafe { std::ptr::read_unaligned(ptr.add(c_base + (b8 << 3)) as *const u64) }.to_le();
                if v8 != 0 {
                    // Each bool byte is guaranteed 0x00 or 0x01; SWAR multiply packs
                    // all 8 bytes into 8 contiguous LSB-first bits in 2 cycles with zero carry.
                    let m8 = (v8.wrapping_mul(0x0102_0408_1020_4080) >> 56) & 0xFF;
                    word |= m8 << (b8 << 3);
                }
            }
            for c in (full8 << 3)..c_len {
                if src_row[c_base + c] {
                    word |= 1u64 << c;
                }
            }
            dst_row[wi] = word;
        }
    }

    // 2. If sub-rect is smaller than w in either dimension, nothing erodes -> shell == orig
    let shell_bits: Vec<u64> = if k == 0 || sny < w || snx < w {
        orig_bits
    } else {
        // Horizontal erosion: h_eroded[r][c] = AND_{d=-k..=k} orig[r][c+d] (0 on border)
        let mut h_eroded = vec![0u64; sny * words];
        let mut acc = vec![0u64; words];
        let mut pow = vec![0u64; words];
        let mut tmp = vec![0u64; words];

        #[inline]
        fn and_shifted_right(dst: &mut [u64], src: &[u64], shift: usize) {
            let n = dst.len();
            let ws = shift >> 6;
            let bs = shift & 63;
            if bs == 0 {
                for i in 0..n {
                    let s = if i + ws < n { src[i + ws] } else { 0 };
                    dst[i] &= s;
                }
            } else {
                let inv = 64 - bs;
                for i in 0..n {
                    let lo = if i + ws < n { src[i + ws] } else { 0 };
                    let hi = if i + ws + 1 < n { src[i + ws + 1] } else { 0 };
                    dst[i] &= (lo >> bs) | (hi << inv);
                }
            }
        }
        #[inline]
        fn copy_and_shifted_right(dst: &mut [u64], src: &[u64], shift: usize) {
            let n = dst.len();
            let ws = shift >> 6;
            let bs = shift & 63;
            if bs == 0 {
                for i in 0..n {
                    let s = if i + ws < n { src[i + ws] } else { 0 };
                    dst[i] = src[i] & s;
                }
            } else {
                let inv = 64 - bs;
                for i in 0..n {
                    let lo = if i + ws < n { src[i + ws] } else { 0 };
                    let hi = if i + ws + 1 < n { src[i + ws + 1] } else { 0 };
                    dst[i] = src[i] & ((lo >> bs) | (hi << inv));
                }
            }
        }

        for r in 0..sny {
            let src_r = &orig_bits[r * words..(r + 1) * words];
            acc.copy_from_slice(src_r);
            pow.copy_from_slice(src_r);
            let mut acc_len = 1usize;
            let mut pow_len = 1usize;
            let mut rem = w - 1;
            while rem > 0 {
                if (rem & 1) != 0 {
                    and_shifted_right(&mut acc, &pow, acc_len);
                    acc_len += pow_len;
                }
                rem >>= 1;
                if rem > 0 {
                    copy_and_shifted_right(&mut tmp, &pow, pow_len);
                    std::mem::swap(&mut pow, &mut tmp);
                    pow_len <<= 1;
                }
            }
            // Shift left by k into h_eroded[r] so bit c = acc[c - k] (0 for c < k)
            let dst_r = &mut h_eroded[r * words..(r + 1) * words];
            let ws = k >> 6;
            let bs = k & 63;
            if bs == 0 {
                for i in ws..words {
                    dst_r[i] = acc[i - ws];
                }
            } else {
                let inv = 64 - bs;
                for i in ws..words {
                    let hi = acc[i - ws] << bs;
                    let lo = if i > ws { acc[i - ws - 1] >> inv } else { 0 };
                    dst_r[i] = hi | lo;
                }
            }
            dst_r[words - 1] &= last_mask;
        }

        // Van Herk vertical erosion (3 ops per word regardless of k!)
        let mut v_pref = vec![0u64; sny * words];
        let mut v_suff = vec![0u64; sny * words];
        let mut b0 = 0usize;
        while b0 < sny {
            let b1 = (b0 + w).min(sny);
            // Prefix forward in [b0..b1)
            v_pref[b0 * words..(b0 + 1) * words]
                .copy_from_slice(&h_eroded[b0 * words..(b0 + 1) * words]);
            for r in (b0 + 1)..b1 {
                let prev_off = (r - 1) * words;
                let cur_off = r * words;
                for wi in 0..words {
                    v_pref[cur_off + wi] = v_pref[prev_off + wi] & h_eroded[cur_off + wi];
                }
            }
            // Suffix backward in [b0..b1)
            let last_r = b1 - 1;
            v_suff[last_r * words..(last_r + 1) * words]
                .copy_from_slice(&h_eroded[last_r * words..(last_r + 1) * words]);
            for r in (b0..last_r).rev() {
                let next_off = (r + 1) * words;
                let cur_off = r * words;
                for wi in 0..words {
                    v_suff[cur_off + wi] = v_suff[next_off + wi] & h_eroded[cur_off + wi];
                }
            }
            b0 = b1;
        }

        // Shell = orig & !v_eroded in-place into orig_bits!
        for r in k..(sny - k) {
            let s_off = (r - k) * words;
            let p_off = (r + k) * words;
            let o_off = r * words;
            for wi in 0..words {
                let eroded = v_suff[s_off + wi] & v_pref[p_off + wi];
                orig_bits[o_off + wi] &= !eroded;
            }
        }
        orig_bits
    };

    // 3. Direct 64-column XOR vertical-span extraction in exact column-major sorted order
    let mut col_runs: [Vec<(i32, i32)>; 64] = std::array::from_fn(|_| Vec::new());
    let mut open_lo: [i32; 64] = [-1; 64];
    for wi in 0..words {
        let c_base = wi << 6;
        let c_len = (snx - c_base).min(64);
        for j in 0..c_len {
            open_lo[j] = -1;
            col_runs[j].clear();
        }
        let mut prev_w = 0u64;
        for r in 0..sny {
            let cur_w = shell_bits[r * words + wi];
            let mut diff = prev_w ^ cur_w;
            if diff != 0 {
                prev_w = cur_w;
                let y_i32 = r as i32;
                while diff != 0 {
                    let b = diff.trailing_zeros() as usize;
                    diff &= diff - 1;
                    if ((cur_w >> b) & 1) != 0 {
                        open_lo[b] = y_i32;
                    } else {
                        col_runs[b].push((open_lo[b], y_i32 - 1));
                        open_lo[b] = -1;
                    }
                }
            }
        }
        let y_end = (sny as i32) - 1;
        for j in 0..c_len {
            if open_lo[j] >= 0 {
                col_runs[j].push((open_lo[j], y_end));
            }
            let gx = gx_base + ((c_base + j) as i32);
            for &(ylo, yhi) in &col_runs[j] {
                flat.push(gx);
                flat.push(gy_base + ylo);
                flat.push(gy_base + yhi);
                if layer >= 0 {
                    flat.push(layer);
                }
            }
        }
    }
}

#[pyfunction]
pub fn mask2d_to_vertical_spans_rs<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray2<'py, bool>,
    gx0: i32,
    gy0: i32,
    layer: i32,
    shell_wall: i32,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let v = mask.as_array();
    let ny = v.nrows();
    let nx = v.ncols();
    let out_cols = if layer >= 0 { 4 } else { 3 };
    if ny == 0 || nx == 0 {
        let empty = numpy::ndarray::Array2::<i32>::zeros((0, out_cols));
        return Ok(empty.into_pyarray(py));
    }
    let owned_src: Vec<bool>;
    let src_slice: &[bool] = if let Some(sl) = v.as_slice() {
        sl
    } else {
        let mut buf = Vec::with_capacity(ny * nx);
        for r in 0..ny {
            for c in 0..nx {
                buf.push(v[(r, c)]);
            }
        }
        owned_src = buf;
        &owned_src
    };
    // Find active bounding box of true cells in one fast pass (skips empty
    // masks in microseconds and shrinks erosion on localized domains 10x-100x).
    let mut r_min = ny;
    let mut r_max = 0usize;
    let mut c_min = nx;
    let mut c_max = 0usize;
    let mut true_count = 0usize;
    for r in 0..ny {
        let row = &src_slice[r * nx..(r + 1) * nx];
        if let Some(first_c) = row_first_true(row) {
            if r < r_min { r_min = r; }
            r_max = r;
            if first_c < c_min { c_min = first_c; }
            let last_c = row_last_true(row).unwrap();
            if last_c > c_max { c_max = last_c; }
            if shell_wall > 0 && true_count <= 40_000 {
                true_count += slice_count_true(&row[first_c..=last_c]);
            }
        }
    }
    if r_min >= ny {
        let empty = numpy::ndarray::Array2::<i32>::zeros((0, out_cols));
        return Ok(empty.into_pyarray(py));
    }

    // Pad by 1 cell inside [0..ny, 0..nx] so every cell outside [r_min..=r_max,
    // c_min..=c_max] is false; eroding the sub-rectangle is bit-for-bit identical
    // to eroding the full (ny, nx) array (including border semantics).
    let sr0 = r_min.saturating_sub(1);
    let sr1 = (r_max + 1).min(ny - 1);
    let sc0 = c_min.saturating_sub(1);
    let sc1 = (c_max + 1).min(nx - 1);
    let sny = sr1 - sr0 + 1;
    let snx = sc1 - sc0 + 1;

    let mut flat: Vec<i32> = Vec::new();
    // Exact O(nx) fast path for a 100% solid rectangle (common on 0.025mm rescue
    // windows inside an isolation moat): avoids allocating and eroding (ny, nx).
    let is_all_true = r_min == 0 && r_max == ny - 1 && c_min == 0 && c_max == nx - 1
        && slice_all_true(src_slice);
    if is_all_true {
        if nx > (i32::MAX as usize) || ny > (i32::MAX as usize) {
            return Err(PyValueError::new_err("mask dimensions exceed i32::MAX"));
        }
        let y_end = gy0.checked_add((ny as i32) - 1)
            .ok_or_else(|| PyValueError::new_err("gy0 + ny overflow"))?;
        let _x_end = gx0.checked_add((nx as i32) - 1)
            .ok_or_else(|| PyValueError::new_err("gx0 + nx overflow"))?;
        let k = if shell_wall > 0 && ny.saturating_mul(nx) > 40_000 { shell_wall as usize } else { 0 };
        let w = 2 * k + 1;
        if k > 0 && ny >= w && nx >= w {
            let y_top_hi = gy0 + (k as i32) - 1;
            let y_bot_lo = gy0 + ((ny - k) as i32);
            for x in 0..nx {
                let gx = gx0 + (x as i32);
                if x < k || x >= nx - k {
                    flat.push(gx);
                    flat.push(gy0);
                    flat.push(y_end);
                    if layer >= 0 { flat.push(layer); }
                } else {
                    flat.push(gx);
                    flat.push(gy0);
                    flat.push(y_top_hi);
                    if layer >= 0 { flat.push(layer); }
                    flat.push(gx);
                    flat.push(y_bot_lo);
                    flat.push(y_end);
                    if layer >= 0 { flat.push(layer); }
                }
            }
        } else {
            for x in 0..nx {
                flat.push(gx0 + (x as i32));
                flat.push(gy0);
                flat.push(y_end);
                if layer >= 0 { flat.push(layer); }
            }
        }
        let m = flat.len() / out_cols;
        let arr = numpy::ndarray::Array2::from_shape_vec((m, out_cols), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        return Ok(arr.into_pyarray(py));
    }
    // Cache-line strip-mined row-major vertical-span extractor:
    // Reads 64 contiguous bytes (1 L1 cache line) per row and uses 8-byte u64 XOR
    // to skip unchanged columns in a single cycle while emitting exact column-major
    // sorted [gx, y_lo, y_hi (, layer)] spans.
    fn extract_spans_strip_mined(
        buf: &[bool],
        stride: usize,
        r_lo: usize,
        r_hi: usize,
        c_lo: usize,
        c_hi: usize,
        gx_base: i32,
        gy_base: i32,
        layer: i32,
        flat: &mut Vec<i32>,
    ) {
        const STRIP: usize = 64;
        let mut col_runs: Vec<Vec<(i32, i32)>> = (0..STRIP).map(|_| Vec::new()).collect();
        let mut open_lo: [i32; STRIP] = [-1; STRIP];
        let mut prev_bytes: [u8; STRIP] = [0u8; STRIP];
        let mut cur_bytes: [u8; STRIP] = [0u8; STRIP];

        let mut x0 = c_lo;
        while x0 <= c_hi {
            let strip_len = (c_hi - x0 + 1).min(STRIP);
            for j in 0..strip_len {
                open_lo[j] = -1;
                prev_bytes[j] = 0;
                col_runs[j].clear();
            }
            let full_words = strip_len >> 3;
            let rem_start = full_words << 3;
            for r in r_lo..=r_hi {
                let row_off = r * stride + x0;
                let row_sl = &buf[row_off..row_off + strip_len];
                // Copy bool slice into aligned 64-byte stack buffer for fast u64 XOR
                for j in 0..strip_len {
                    cur_bytes[j] = row_sl[j] as u8;
                }
                let y_i32 = r as i32;
                for w in 0..full_words {
                    let bo = w << 3;
                    let pw = u64::from_le_bytes(prev_bytes[bo..bo + 8].try_into().unwrap());
                    let cw = u64::from_le_bytes(cur_bytes[bo..bo + 8].try_into().unwrap());
                    let mut diff = pw ^ cw;
                    if diff != 0 {
                        prev_bytes[bo..bo + 8].copy_from_slice(&cur_bytes[bo..bo + 8]);
                        while diff != 0 {
                            let lane = (diff.trailing_zeros() >> 3) as usize;
                            diff &= !(0xFFu64 << (lane << 3));
                            let j = bo + lane;
                            if cur_bytes[j] != 0 {
                                open_lo[j] = y_i32;
                            } else {
                                col_runs[j].push((open_lo[j], y_i32 - 1));
                                open_lo[j] = -1;
                            }
                        }
                    }
                }
                for j in rem_start..strip_len {
                    let cb = cur_bytes[j];
                    if cb != prev_bytes[j] {
                        prev_bytes[j] = cb;
                        if cb != 0 {
                            open_lo[j] = y_i32;
                        } else {
                            col_runs[j].push((open_lo[j], y_i32 - 1));
                            open_lo[j] = -1;
                        }
                    }
                }
            }
            let y_end = r_hi as i32;
            for j in 0..strip_len {
                if open_lo[j] >= 0 {
                    col_runs[j].push((open_lo[j], y_end));
                }
                let gx = gx_base + ((x0 + j) as i32);
                for &(ylo, yhi) in &col_runs[j] {
                    flat.push(gx);
                    flat.push(gy_base + ylo);
                    flat.push(gy_base + yhi);
                    if layer >= 0 {
                        flat.push(layer);
                    }
                }
            }
            x0 += STRIP;
        }
    }

    if shell_wall > 0 && true_count > 40_000 {
        extract_shell_spans_bitpacked(
            src_slice, nx, sr0, sny, sc0, snx, shell_wall,
            gx0 + (sc0 as i32), gy0 + (sr0 as i32), layer, &mut flat,
        );
    } else {
        extract_spans_strip_mined(
            src_slice, nx, r_min, r_max, c_min, c_max,
            gx0, gy0, layer, &mut flat,
        );
    }
    let m = flat.len() / out_cols;
    let out = numpy::ndarray::Array2::from_shape_vec((m, out_cols), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

/// Rasterize circles and capsules onto a (ny, nx) boolean grid matching
/// `pairwise_clearances._rasterize_domain_halo`'s `_paint_circle` and `_paint_capsule`
/// bit-for-bit.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn paint_domain_halo_rs<'py>(
    py: Python<'py>,
    ny: usize,
    nx: usize,
    gx0: i32,
    gy0: i32,
    bx0: f64,
    by0: f64,
    bx1: f64,
    by1: f64,
    step: f64,
    circles: Vec<(f64, f64, f64)>,
    capsules: Vec<(f64, f64, f64, f64, f64)>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let flat = paint_domain_halo_impl(
        ny, nx, gx0, gy0, bx0, by0, bx1, by1, step, &circles, &capsules,
    );
    let out = numpy::ndarray::Array2::from_shape_vec((ny, nx), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

/// Wave 59: Fast Rust segment-to-via barrel contact scan for `check_weird.via_support_parts_batch`.
/// Extracts segment coordinates directly via PyO3 FFI, validates identical numeric/subnormal bounds
/// (returning None to trigger exact Python fallback on any edge value), uses a 2.0mm spatial grid
/// when worthwhile, and matches `_pt_seg_dist(vx, vy, sx, sy, ex, ey) < r + sw * 0.5 - 1e-6` bit-for-bit.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn via_support_seg_hits_rs<'py>(
    py: Python<'py>,
    vias_xyrm: Vec<(f64, f64, f64, u64)>,
    segs: &Bound<'py, PyAny>,
    layer_to_idx: &Bound<'py, pyo3::types::PyDict>,
) -> PyResult<Option<Vec<Vec<(usize, u8)>>>> {
    use pyo3::ffi;
    use pyo3::types::{PyList, PySequence};
    use std::ffi::CString;

    let n_vias = vias_xyrm.len();
    if n_vias == 0 {
        return Ok(Some(Vec::new()));
    }
    let mut max_r: f64 = 0.0;
    for &(vx, vy, r, _) in &vias_xyrm {
        if !(vx > -1e5 && vx < 1e5 && vy > -1e5 && vy < 1e5 && r >= 0.0 && r < 1e4) {
            return Ok(None);
        }
        if r > max_r {
            max_r = r;
        }
    }

    let seg_list_owned;
    let seg_list: &Bound<'_, PyList> = if let Ok(lst) = segs.downcast::<PyList>() {
        lst
    } else if let Ok(seq) = segs.downcast::<PySequence>() {
        seg_list_owned = seq.to_list()?;
        &seg_list_owned
    } else {
        return Ok(None);
    };
    let n_segs = seg_list.len();
    if n_segs == 0 {
        return Ok(Some(vec![Vec::new(); n_vias]));
    }

    #[derive(Clone, Copy)]
    struct VSeg {
        idx: usize,
        layer: u8,
        sx: f64,
        sy: f64,
        ex: f64,
        ey: f64,
        hw: f64,
        minx: f64,
        maxx: f64,
        miny: f64,
        maxy: f64,
    }

    let mut seg_recs: Vec<VSeg> = Vec::with_capacity(n_segs);
    let c_sx = CString::new("start_x").unwrap();
    let c_sy = CString::new("start_y").unwrap();
    let c_ex = CString::new("end_x").unwrap();
    let c_ey = CString::new("end_y").unwrap();
    let c_w = CString::new("width").unwrap();
    let c_l = CString::new("layer").unwrap();
    let mut fallback = false;
    let mut py_err: Option<PyErr> = None;

    unsafe {
        let k_sx = ffi::PyUnicode_InternFromString(c_sx.as_ptr());
        let k_sy = ffi::PyUnicode_InternFromString(c_sy.as_ptr());
        let k_ex = ffi::PyUnicode_InternFromString(c_ex.as_ptr());
        let k_ey = ffi::PyUnicode_InternFromString(c_ey.as_ptr());
        let k_w = ffi::PyUnicode_InternFromString(c_w.as_ptr());
        let k_l = ffi::PyUnicode_InternFromString(c_l.as_ptr());
        let list_ptr = seg_list.as_ptr();
        let dict_ptr = layer_to_idx.as_ptr();

        let get_exact_float = |item: *mut ffi::PyObject, key: *mut ffi::PyObject| -> PyResult<Option<f64>> {
            let obj = ffi::PyObject_GetAttr(item, key);
            if obj.is_null() {
                return Err(PyErr::fetch(py));
            }
            let ok = ffi::PyFloat_CheckExact(obj) != 0;
            let val = if ok { Some(ffi::PyFloat_AsDouble(obj)) } else { None };
            ffi::Py_DECREF(obj);
            Ok(val)
        };
        let get_num_float = |item: *mut ffi::PyObject, key: *mut ffi::PyObject| -> PyResult<Option<f64>> {
            let obj = ffi::PyObject_GetAttr(item, key);
            if obj.is_null() {
                return Err(PyErr::fetch(py));
            }
            let val = if ffi::PyFloat_CheckExact(obj) != 0 {
                Some(ffi::PyFloat_AsDouble(obj))
            } else if ffi::PyLong_CheckExact(obj) != 0 {
                let v = ffi::PyLong_AsDouble(obj);
                if v == -1.0 && !ffi::PyErr_Occurred().is_null() {
                    ffi::PyErr_Clear();
                    None
                } else {
                    Some(v)
                }
            } else {
                None
            };
            ffi::Py_DECREF(obj);
            Ok(val)
        };

        for i in 0..n_segs {
            let item = ffi::PyList_GetItem(list_ptr, i as ffi::Py_ssize_t);
            if item.is_null() {
                py_err = Some(PyErr::fetch(py));
                break;
            }
            ffi::Py_INCREF(item);
            let l_obj = ffi::PyObject_GetAttr(item, k_l);
            if l_obj.is_null() {
                ffi::Py_DECREF(item);
                py_err = Some(PyErr::fetch(py));
                break;
            }
            let l_val = ffi::PyDict_GetItemWithError(dict_ptr, l_obj);
            ffi::Py_DECREF(l_obj);
            if l_val.is_null() {
                if !ffi::PyErr_Occurred().is_null() {
                    ffi::Py_DECREF(item);
                    py_err = Some(PyErr::fetch(py));
                    break;
                }
                ffi::Py_DECREF(item);
                continue;
            }
            if ffi::PyLong_CheckExact(l_val) == 0 {
                ffi::Py_DECREF(item);
                fallback = true;
                break;
            }
            let l_raw = ffi::PyLong_AsLong(l_val);
            if (l_raw == -1 && !ffi::PyErr_Occurred().is_null()) || !(0..64).contains(&l_raw) {
                if !ffi::PyErr_Occurred().is_null() {
                    ffi::PyErr_Clear();
                }
                ffi::Py_DECREF(item);
                fallback = true;
                break;
            }
            let layer = l_raw as u8;
            let sx = match get_exact_float(item, k_sx) {
                Ok(Some(v)) => v,
                Ok(None) => { ffi::Py_DECREF(item); fallback = true; break; }
                Err(e) => { ffi::Py_DECREF(item); py_err = Some(e); break; }
            };
            let sy = match get_exact_float(item, k_sy) {
                Ok(Some(v)) => v,
                Ok(None) => { ffi::Py_DECREF(item); fallback = true; break; }
                Err(e) => { ffi::Py_DECREF(item); py_err = Some(e); break; }
            };
            let ex = match get_exact_float(item, k_ex) {
                Ok(Some(v)) => v,
                Ok(None) => { ffi::Py_DECREF(item); fallback = true; break; }
                Err(e) => { ffi::Py_DECREF(item); py_err = Some(e); break; }
            };
            let ey = match get_exact_float(item, k_ey) {
                Ok(Some(v)) => v,
                Ok(None) => { ffi::Py_DECREF(item); fallback = true; break; }
                Err(e) => { ffi::Py_DECREF(item); py_err = Some(e); break; }
            };
            let sw = match get_num_float(item, k_w) {
                Ok(Some(v)) => v,
                Ok(None) => { ffi::Py_DECREF(item); fallback = true; break; }
                Err(e) => { ffi::Py_DECREF(item); py_err = Some(e); break; }
            };
            ffi::Py_DECREF(item);
            if !(sx > -1e5 && sx < 1e5 && sy > -1e5 && sy < 1e5
                && ex > -1e5 && ex < 1e5 && ey > -1e5 && ey < 1e5
                && sw >= 0.0 && sw < 1e4)
            {
                fallback = true;
                break;
            }
            if (sx != ex || sy != ey)
                && (ex - sx) > -1e-100 && (ex - sx) < 1e-100
                && (ey - sy) > -1e-100 && (ey - sy) < 1e-100
            {
                fallback = true;
                break;
            }
            seg_recs.push(VSeg {
                idx: i,
                layer,
                sx,
                sy,
                ex,
                ey,
                hw: sw * 0.5,
                minx: sx.min(ex),
                maxx: sx.max(ex),
                miny: sy.min(ey),
                maxy: sy.max(ey),
            });
        }

        ffi::Py_DECREF(k_sx);
        ffi::Py_DECREF(k_sy);
        ffi::Py_DECREF(k_ex);
        ffi::Py_DECREF(k_ey);
        ffi::Py_DECREF(k_w);
        ffi::Py_DECREF(k_l);
    }

    if let Some(e) = py_err {
        return Err(e);
    }
    if fallback {
        return Ok(None);
    }

    let mut norm_lazy: Option<Norm<'py>> = None;
    let check_hit = |vx: f64, vy: f64, r: f64, s: &VSeg, norm_slot: &mut Option<Norm<'py>>| -> PyResult<bool> {
        let lim = r + s.hw - 1e-6;
        let lbb = lim + 1e-4;
        if vx < s.minx - lbb || vx > s.maxx + lbb || vy < s.miny - lbb || vy > s.maxy + lbb {
            return Ok(false);
        }
        let dx = s.ex - s.sx;
        let dy = s.ey - s.sy;
        let (rx, ry) = if dx == 0.0 && dy == 0.0 {
            (vx - s.sx, vy - s.sy)
        } else {
            let mut t = ((vx - s.sx) * dx + (vy - s.sy) * dy) / (dx * dx + dy * dy);
            if t < 0.0 {
                t = 0.0;
            } else if t > 1.0 {
                t = 1.0;
            }
            (vx - (s.sx + t * dx), vy - (s.sy + t * dy))
        };
        let d_fast = rx.hypot(ry);
        if (d_fast - lim).abs() > 1e-11 {
            return Ok(d_fast < lim);
        }
        if norm_slot.is_none() {
            *norm_slot = Some(Norm::new(py)?);
        }
        let d_exact = norm_slot.as_ref().unwrap().length(rx, ry)?;
        Ok(d_exact < lim)
    };

    let mut out: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n_vias];

    if n_vias.saturating_mul(seg_recs.len()) <= 256 {
        for (vi, &(vx, vy, r, mask)) in vias_xyrm.iter().enumerate() {
            let hits = &mut out[vi];
            for s in &seg_recs {
                if s.layer >= 64 || ((mask >> s.layer) & 1) == 0 {
                    continue;
                }
                if check_hit(vx, vy, r, s, &mut norm_lazy)? {
                    hits.push((s.idx, s.layer));
                }
            }
        }
        return Ok(Some(out));
    }

    let mut grid: FxHashMap<(u8, i32, i32), Vec<usize>> = FxHashMap::default();
    let mut large_by_layer: FxHashMap<u8, Vec<usize>> = FxHashMap::default();
    for (ri, s) in seg_recs.iter().enumerate() {
        let pad_s = max_r + s.hw + 1e-3;
        let gx0 = ((s.minx - pad_s) * 0.5).floor() as i32;
        let gx1 = ((s.maxx + pad_s) * 0.5).floor() as i32;
        let gy0 = ((s.miny - pad_s) * 0.5).floor() as i32;
        let gy1 = ((s.maxy + pad_s) * 0.5).floor() as i32;
        let ncells = (gx1 as i64 - gx0 as i64 + 1) * (gy1 as i64 - gy0 as i64 + 1);
        if ncells > 24 {
            large_by_layer.entry(s.layer).or_default().push(ri);
        } else {
            for gx in gx0..=gx1 {
                for gy in gy0..=gy1 {
                    grid.entry((s.layer, gx, gy)).or_default().push(ri);
                }
            }
        }
    }

    for (vi, &(vx, vy, r, mask)) in vias_xyrm.iter().enumerate() {
        let gx = (vx * 0.5).floor() as i32;
        let gy = (vy * 0.5).floor() as i32;
        let hits = &mut out[vi];
        let mut m = mask;
        while m != 0 {
            let l = m.trailing_zeros() as u8;
            m &= m - 1;
            if let Some(bkt) = grid.get(&(l, gx, gy)) {
                for &ri in bkt {
                    let s = &seg_recs[ri];
                    if check_hit(vx, vy, r, s, &mut norm_lazy)? {
                        hits.push((s.idx, s.layer));
                    }
                }
            }
            if let Some(lbkt) = large_by_layer.get(&l) {
                for &ri in lbkt {
                    let s = &seg_recs[ri];
                    if check_hit(vx, vy, r, s, &mut norm_lazy)? {
                        hits.push((s.idx, s.layer));
                    }
                }
            }
        }
        if hits.len() > 1 {
            hits.sort_unstable_by_key(|&(idx, _)| idx);
        }
    }

    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rank(segs: Vec<Segment>, vias: Vec<Via>) -> usize {
        let pts: Vec<_> = segs.iter().flat_map(|s| [s.0, s.1]).collect();
        let norm = Norm(None);
        let mut uf = cluster(&pts, &segs, 0.02, &norm).unwrap();
        contacts(&mut uf, &pts, &segs, &vias, &[], 0.02, &norm, None).unwrap();
        graph_rank(uf, &pts, &segs, 0.02, &norm, false).unwrap()
    }
    #[test]
    fn loops_duplicates_and_zero_length() {
        let seg = ((0.0, 0.0), (0.5, 0.0), 0, 0.1);
        assert_eq!(rank(vec![seg, seg, (seg.0, seg.0, 0, 0.1)], vec![]), 1);
        assert_eq!(rank(vec![seg], vec![((0.25, 0.0), 0.32, Some(vec![0]))]), 1);
        assert_eq!(rank(vec![seg], vec![((0.25, 0.0), 0.32, Some(vec![1]))]), 0);
    }
    #[test]
    fn tee_splits_and_layer_isolation() {
        let a = (0.0, 0.0);
        let b = (2.0, 0.0);
        let c = (1.0, 0.0);
        for l in 0..2 {
            assert_eq!(rank(vec![(a, b, 0, 0.1), (a, c, l, 0.1)], vec![]), 1 - l);
        }
    }
    #[test]
    fn interior_samples_detect_shortcut() {
        let src = [(0.0, 0.0), (2.0, 0.0)];
        let target = vectors(&[src[0], (1.0, 1.0), src[1]]);
        assert_eq!(
            deviation(&Norm(None), &src, &target, 0.5, 0.1, true).unwrap(),
            (false, true)
        );
    }

    #[test]
    fn conn_graph_fast_matches_union_find() {
        let mut cg = ConnGraphFast::new(
            6,
            vec![(0, 1), (1, 2), (2, 3), (4, 0), (5, 3)],
            vec![4, 5],
            vec![],
            vec![],
            2,
        ).unwrap();
        assert_eq!(cg.eval(vec![], vec![]), (1, 1, vec![]));
        assert_eq!(cg.eval(vec![0], vec![]), (2, 2, vec![1]));
        assert_eq!(cg.eval(vec![1], vec![]), (2, 2, vec![1]));
        assert_eq!(cg.eval(vec![], vec![]), (1, 1, vec![]));
    }

    #[test]
    fn py_round_ties_even_matches_python() {
        assert_eq!(py_round_i32(0.5), 0);
        assert_eq!(py_round_i32(1.5), 2);
        assert_eq!(py_round_i32(2.5), 2);
        assert_eq!(py_round_i32(-0.5), 0);
        assert_eq!(py_round_i32(-1.5), -2);
        assert_eq!(py_round_i32(-2.5), -2);
        assert_eq!(py_round_i32(2.51), 3);
        assert_eq!(py_round_i32(-2.51), -3);
    }

    #[test]
    fn paint_domain_halo_basic_circle_and_capsule() {
        let m = paint_domain_halo_impl(
            11, 11, 0, 0, 0.0, 0.0, 1.0, 1.0, 0.1,
            &[(0.5, 0.5, 0.2)],
            &[(0.1, 0.1, 0.9, 0.1, 0.1)],
        );
        assert!(m[5 * 11 + 5]);
        assert!(m[1 * 11 + 5]);
        assert!(!m[10 * 11 + 10]);
    }

    #[test]
    fn mask2d_shell_erodes_interior() {
        let ny = 15;
        let nx = 15;
        let src = vec![true; ny * nx];
        let sh = mask2d_shell_impl(&src, ny, nx, 5);
        assert!(!sh[7 * nx + 7]);
        assert!(sh[0 * nx + 7]);
        assert!(sh[4 * nx + 7]);
        assert!(!sh[5 * nx + 5]);
    }

    #[test]
    fn analytical_capsule_matches_bruteforce_bit_exact() {
        let ny = 65usize;
        let nx = 73usize;
        let gx0 = -10i32;
        let gy0 = 5i32;
        let step = 0.025f64;
        let bx0 = (gx0 as f64) * step;
        let by0 = (gy0 as f64) * step;
        let bx1 = ((gx0 + nx as i32 - 1) as f64) * step;
        let by1 = ((gy0 + ny as i32 - 1) as f64) * step;
        let capsules = vec![
            (-0.1, 0.2, 1.4, 0.2, 0.18),     // horizontal
            (0.5, 0.15, 0.5, 1.6, 0.22),     // vertical
            (-0.2, 0.1, 1.5, 1.55, 0.27),    // diagonal
            (1.3, 0.25, 0.0, 1.45, 0.13),    // reverse diagonal
            (0.6, 0.8, 0.6, 0.8, 0.19),      // degenerate zero-length
            (0.2, 0.9, 0.2005, 0.9002, 0.31),// tiny segment
            (-2.0, -2.0, 4.0, 4.0, 0.45),    // clipped on all sides
        ];
        for cap in &capsules {
            let fast = paint_domain_halo_impl(
                ny, nx, gx0, gy0, bx0, by0, bx1, by1, step, &[], &[*cap],
            );
            // Reference brute-force pixelwise check
            let mut ref_m = vec![false; ny * nx];
            let (x1, y1, x2, y2, r_mm) = *cap;
            let sx0 = bx0.max(x1.min(x2) - r_mm);
            let sx1 = bx1.min(x1.max(x2) + r_mm);
            let sy0 = by0.max(y1.min(y2) - r_mm);
            let sy1 = by1.min(y1.max(y2) + r_mm);
            if sx0 <= sx1 && sy0 <= sy1 {
                let inv_step = 1.0 / step;
                let cg0 = py_round_i32(sx0 * inv_step).max(gx0);
                let cg1 = py_round_i32(sx1 * inv_step).min(gx0 + nx as i32 - 1);
                let rg0 = py_round_i32(sy0 * inv_step).max(gy0);
                let rg1 = py_round_i32(sy1 * inv_step).min(gy0 + ny as i32 - 1);
                let vx = x2 - x1;
                let vy = y2 - y1;
                let len2 = vx * vx + vy * vy;
                let r_lim2 = (r_mm + 1e-6) * (r_mm + 1e-6);
                for rg in rg0..=rg1 {
                    let fy = (rg as f64) * step;
                    for cg in cg0..=cg1 {
                        let fx = (cg as f64) * step;
                        let d2 = if len2 > 1e-12 {
                            let t = (((fx - x1) * vx + (fy - y1) * vy) / len2).clamp(0.0, 1.0);
                            let dx = fx - (x1 + t * vx);
                            let dy = fy - (y1 + t * vy);
                            dx * dx + dy * dy
                        } else {
                            let dx = fx - x1;
                            let dy = fy - y1;
                            dx * dx + dy * dy
                        };
                        if d2 <= r_lim2 {
                            ref_m[((rg - gy0) as usize) * nx + ((cg - gx0) as usize)] = true;
                        }
                    }
                }
            }
            assert_eq!(fast, ref_m, "mismatch for capsule {:?}", cap);
        }
    }

    #[test]
    fn separable_shell_matches_iterative_3x3_bit_exact() {
        fn ref_shell(src: &[bool], ny: usize, nx: usize, shell_wall: i32) -> Vec<bool> {
            if shell_wall <= 0 || ny <= (2 * shell_wall as usize) || nx <= (2 * shell_wall as usize) {
                return src.to_vec();
            }
            let mut eroded = src.to_vec();
            let mut h = vec![false; ny * nx];
            let mut v = vec![false; ny * nx];
            for _ in 0..shell_wall {
                h.fill(false);
                for r in 0..ny {
                    for c in 1..(nx - 1) {
                        h[r * nx + c] = eroded[r * nx + c - 1] && eroded[r * nx + c] && eroded[r * nx + c + 1];
                    }
                }
                v.fill(false);
                let mut any_t = false;
                for r in 1..(ny - 1) {
                    for c in 0..nx {
                        let b = h[(r - 1) * nx + c] && h[r * nx + c] && h[(r + 1) * nx + c];
                        v[r * nx + c] = b;
                        any_t |= b;
                    }
                }
                std::mem::swap(&mut eroded, &mut v);
                if !any_t { return src.to_vec(); }
            }
            (0..ny * nx).map(|i| src[i] && !eroded[i]).collect()
        }

        let ny = 41usize;
        let nx = 47usize;
        // Complex mask with blob + hole + thin bar + corner touch
        let mut src = vec![false; ny * nx];
        for r in 0..ny {
            for c in 0..nx {
                let dr = (r as i32) - 20;
                let dc = (c as i32) - 22;
                if dr * dr + dc * dc <= 17 * 17 {
                    src[r * nx + c] = true;
                }
                if r < 14 && c < 14 {
                    src[r * nx + c] = true;
                }
            }
        }
        // Carve a small hole
        src[19 * nx + 21] = false;
        src[20 * nx + 21] = false;
        for wall in [0, 1, 2, 5, 8] {
            assert_eq!(mask2d_shell_impl(&src, ny, nx, wall), ref_shell(&src, ny, nx, wall));
        }
        // All-true mask
        let all_t = vec![true; ny * nx];
        for wall in [1, 5, 20, 21] {
            assert_eq!(mask2d_shell_impl(&all_t, ny, nx, wall), ref_shell(&all_t, ny, nx, wall));
        }
    }

    #[test]
    fn wave30c_bitpacked_shell_spans_matches_mask2d_shell_bit_exact() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for &(ny, nx, k) in &[(13, 17, 1), (40, 130, 1), (45, 193, 2), (65, 257, 3), (30, 64, 4), (5, 70, 3)] {
            // Build mostly-true blobs with holes and boundary touches
            let mut mask = vec![false; ny * nx];
            for r in 0..ny {
                for c in 0..nx {
                    let h = next_u64();
                    // Dense 80% true interior + random gaps
                    mask[r * nx + c] = (h % 10) < 8;
                }
            }
            // Add a solid block too
            for r in (ny / 4)..(3 * ny / 4).min(ny) {
                for c in (nx / 4)..(3 * nx / 4).min(nx) {
                    mask[r * nx + c] = true;
                }
            }
            let ref_shell = mask2d_shell_impl(&mask, ny, nx, k);
            // Reference column-major vertical spans
            let mut ref_flat: Vec<i32> = Vec::new();
            for c in 0..nx {
                let mut r = 0usize;
                while r < ny {
                    if !ref_shell[r * nx + c] {
                        r += 1;
                        continue;
                    }
                    let lo = r;
                    while r + 1 < ny && ref_shell[(r + 1) * nx + c] {
                        r += 1;
                    }
                    ref_flat.push(10 + c as i32);
                    ref_flat.push(-5 + lo as i32);
                    ref_flat.push(-5 + r as i32);
                    ref_flat.push(2);
                    r += 1;
                }
            }
            let mut got_flat: Vec<i32> = Vec::new();
            extract_shell_spans_bitpacked(&mask, nx, 0, ny, 0, nx, k, 10, -5, 2, &mut got_flat);
            assert_eq!(got_flat, ref_flat, "Mismatch for ny={ny} nx={nx} k={k}");
        }
    }

    #[test]
    fn wave46_corridor_obs_fast_exact_parity() {
        let segs = vec![
            // Parallel neighbor at y=+1.0, hw=0.125
            (0.0, 1.0, 10.0, 0.0, 0.01, 0.125, 0.0, 1.0, 10.0, 1.0),
            // Parallel neighbor at y=-0.8, hw=0.1
            (0.0, -0.8, 10.0, 0.0, 0.01, 0.1, 0.0, -0.8, 10.0, -0.8),
            // Degenerate zero-length segment at (5.0, 0.5)
            (5.0, 0.5, 0.0, 0.0, 0.0, 0.05, 5.0, 0.5, 5.0, 0.5),
            // Far segment outside max_ch_dist=3.0
            (0.0, 5.0, 10.0, 0.0, 0.01, 0.1, 0.0, 5.0, 10.0, 5.0),
        ];
        let vias = vec![
            (5.0, -0.4, 0.25),
            (5.0, 0.0, 0.25), // exact d2==0 skipped (<1e-12)
        ];
        let c = CorridorObsFast::new(segs, vias);
        assert!(!c.is_empty());
        let res = c.eval_run_samples(0.0, 0.0, 10.0, 0.0, 0.0, 1.0, 5, 3.0).unwrap();
        assert_eq!(res.len(), 5);
        // At k=2 (px=5.0, py=0.0): pos hit is deg seg (0.5-0.05=0.45), neg hit is via (0.4-0.25=0.15)
        assert!((res[2].0.unwrap() - 0.45).abs() < 1e-15);
        assert!((res[2].1.unwrap() - 0.15).abs() < 1e-15);
        // At k=0 (px=1.5, py=0.0): pos=1.0-0.125=0.875, neg=0.8-0.1=0.7
        assert!((res[0].0.unwrap() - 0.875).abs() < 1e-15);
        assert!((res[0].1.unwrap() - 0.7).abs() < 1e-15);
    }

    #[test]
    fn wave58_py_round4_and_pro_candidates() {
        assert_eq!(py_round4(1.23455), 1.2346);
        assert_eq!(py_round4(0.00005), 0.0001);
        assert_eq!(py_round4(-0.00001).to_bits(), (-0.0f64).to_bits());
        assert_eq!(py_round4(0.00001).to_bits(), (0.0f64).to_bits());
        let norm = Norm(None);
        let span = vec![(0.0, 0.0), (1.0, 0.0), (1.5, 0.5), (2.5, 0.5), (3.0, 0.0), (4.0, 0.0)];
        let cands = generate_pro_octolinear_inter(
            &norm, span[0], span[5], &span, 4, 1.2, false, true, false, true
        ).unwrap();
        assert!(!cands.is_empty());
        assert!(cands[0].is_empty());
        // Codex M2 witness: Neumaier compensated sum matches Python 3.12+ exact centroid 2.3827
        let cx = sum_py_compat([1.0002, 3.0134, 3.1345].into_iter(), true) / 3.0;
        assert_eq!(cx, 2.3827);
        // Codex Low #3 witness: signed -0.0 preserved in deduped sorted median
        let med = dedup_sorted_round4_preserving_sign([-0.25, -0.00001, 0.35].into_iter());
        assert_eq!(med.len(), 3);
        assert_eq!(med[1].to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn wave59_conn_graph_cut_reject_and_eval_strict_ok_exact() {
        let edges2 = vec![
            (0, 1), (2, 3), (4, 5), (6, 7),
            (8, 0), (1, 2), (3, 4), (5, 9),
            (1, 6), (7, 4),
        ];
        let mut cg = ConnGraphFast::new(10, edges2, vec![8, 9], vec![], vec![], 4).unwrap();
        let rej = cg.prepare_single_seg_cut_reject(vec![], vec![], 1, 1);
        assert_eq!(rej, vec![1, 0, 1, 0]);
        for i in 0..4 {
            let (pc, cc, _) = cg.eval(vec![i as i64], vec![]);
            let exact_bad = pc > 1 || cc > 1;
            assert_eq!(rej[i] == 1, exact_bad, "seg {i} mismatch");
            let st = cg.eval_strict_ok(vec![i as i64], vec![], 1, 1, true);
            assert_eq!(st == 0, exact_bad, "eval_strict_ok seg {i}");
        }
        let rej2 = cg.prepare_single_seg_cut_reject(vec![3], vec![], 1, 1);
        assert_eq!(rej2, vec![1, 1, 1, 0]);

        let edges_island = vec![
            (0, 1), (2, 3), (4, 5), (6, 7),
            (8, 0), (1, 9), (1, 2), (3, 6),
        ];
        let mut cg2 = ConnGraphFast::new(10, edges_island, vec![8, 9], vec![], vec![], 4).unwrap();
        let r_base = cg2.prepare_single_seg_cut_reject(vec![], vec![], 1, 2);
        assert_eq!(r_base, vec![1, 1, 0, 0]);
        let r_after_island = cg2.prepare_single_seg_cut_reject(vec![2], vec![], 1, 2);
        assert_eq!(r_after_island, vec![1, 0, 0, 0]);
        for i in [0usize, 1, 3] {
            let (pc, cc, _) = cg2.eval(vec![2, i as i64], vec![]);
            assert_eq!(r_after_island[i] == 1, pc > 1 || cc > 2, "island seg {i}");
        }

        let mut seed: u64 = 0xCAFE_BABE_1234_5678;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..40 {
            let ns = (next() % 10 + 2) as usize;
            let n_pads = (next() % 4 + 2) as usize;
            let np = 2 * ns + n_pads;
            let mut es = Vec::new();
            for i in 0..ns {
                if next() % 7 != 0 {
                    es.push(((2 * i) as i64, (2 * i + 1) as i64));
                }
            }
            let n_extra = (next() % (ns * 3) as u64 + 1) as usize;
            for _ in 0..n_extra {
                let a = (next() as usize % np) as i64;
                let b = (next() as usize % np) as i64;
                es.push((a, b));
            }
            let pids: Vec<i64> = ((2 * ns)..np).map(|x| x as i64).collect();
            let mut g = ConnGraphFast::new(np, es, pids, vec![], vec![], ns).unwrap();
            let (b_pc, b_cc, _) = g.eval(vec![], vec![]);
            let max_pc = b_pc;
            let max_cc = b_cc;
            let prev_s = if next() % 3 == 0 { vec![(next() as usize % ns) as i64] } else { vec![] };
            let cut = g.prepare_single_seg_cut_reject(prev_s.clone(), vec![], max_pc, max_cc);
            for i in 0..ns {
                if prev_s.contains(&(i as i64)) {
                    assert_eq!(cut[i], 0);
                    continue;
                }
                let mut ex = prev_s.clone();
                ex.push(i as i64);
                let (pc, cc, _) = g.eval(ex.clone(), vec![]);
                let exact_fail = pc > max_pc || cc > max_cc;
                if cut[i] == 1 {
                    assert!(exact_fail, "FALSE POSITIVE cut reject on seg {i}: pc={pc}>{max_pc}, cc={cc}>{max_cc}");
                }
                let st = g.eval_strict_ok(ex, vec![], max_pc, max_cc, true);
                assert_eq!(st == 0, exact_fail, "eval_strict_ok mismatch on seg {i}");
                if !exact_fail {
                    assert_eq!(st, if pc <= 1 { 1 } else { 2 });
                }
            }
        }
    }
}

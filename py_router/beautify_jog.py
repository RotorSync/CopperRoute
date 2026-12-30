# Sub-passes 1 (jog consolidation) + 3 (pad-entry redo) for beautify.
# Ported from carrier_lab/beautify2/jog_final2.py (pass 2b).
import math
try:
    from grid_router import (JogForeignIndex as _RustForeignIndex,
                             jog_direction as _rust_poly_dir_dev_check,
                             jog_deviations as _rust_deviations,
                             jog_metrics as _rust_metrics)
except ImportError:
    try:
        from rust_router.grid_router import (JogForeignIndex as _RustForeignIndex,
                                             jog_direction as _rust_poly_dir_dev_check,
                                             jog_deviations as _rust_deviations,
                                             jog_metrics as _rust_metrics)
    except ImportError:
        _RustForeignIndex = _rust_poly_dir_dev_check = None
        _rust_deviations = _rust_metrics = None
try:
    from grid_router import jog_pro_candidates_and_metrics as _rust_pro_cands_metrics
except ImportError:
    try:
        from rust_router.grid_router import jog_pro_candidates_and_metrics as _rust_pro_cands_metrics
    except ImportError:
        _rust_pro_cands_metrics = None
from collections import defaultdict
from kicad_parser import Segment

def _chain_segments(segs):
    tol = 1e-3
    segs = list(segs)
    n = len(segs)
    used = [False] * n
    adj = defaultdict(list)
    for i, s in enumerate(segs):
        for p in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
            adj[p].append(i)

    def find_at(p):
        for i in adj.get(p, []):
            if not used[i]:
                return i
        return None

    out = []
    for start_i in range(n):
        if used[start_i]:
            continue
        used[start_i] = True
        chain_segs = [segs[start_i]]
        chain = [(segs[start_i].start_x, segs[start_i].start_y),
                 (segs[start_i].end_x, segs[start_i].end_y)]
        cur = chain[-1]
        while True:
            nxt = find_at(cur)
            if nxt is None:
                break
            used[nxt] = True
            chain_segs.append(segs[nxt])
            p0 = (segs[nxt].start_x, segs[nxt].start_y)
            p1 = (segs[nxt].end_x, segs[nxt].end_y)
            if math.hypot(p0[0]-cur[0], p0[1]-cur[1]) <= tol:
                chain.append(p1); cur = p1
            else:
                chain.append(p0); cur = p0
        cur = chain[0]
        while True:
            nxt = find_at(cur)
            if nxt is None:
                break
            used[nxt] = True
            chain_segs.insert(0, segs[nxt])
            p0 = (segs[nxt].start_x, segs[nxt].start_y)
            p1 = (segs[nxt].end_x, segs[nxt].end_y)
            if math.hypot(p1[0]-cur[0], p1[1]-cur[1]) <= tol:
                chain.insert(0, p0); cur = p0
            else:
                chain.insert(0, p1); cur = p1
        out.append((chain, chain_segs))
    return out


def _angle_between(a1, a2):
    d = abs(a1 - a2) % 180.0
    if d > 90.0:
        d = 180.0 - d
    return d


def _polyline_bends(poly, tol_deg=2.0):
    bends = 0
    for i in range(1, len(poly) - 1):
        a = math.degrees(math.atan2(poly[i][1]-poly[i-1][1], poly[i][0]-poly[i-1][0]))
        b = math.degrees(math.atan2(poly[i+1][1]-poly[i][1], poly[i+1][0]-poly[i][0]))
        if _angle_between(a % 180.0, b % 180.0) > tol_deg:
            bends += 1
    return bends


def _minimal_bends(A, B):
    dx = abs(B[0]-A[0]); dy = abs(B[1]-A[1])
    if dx < 1e-6 or dy < 1e-6 or abs(dx-dy) < 1e-6:
        return 0
    return 1


def _span_has_off_angle(poly, tol_deg=1.0):
    for q in range(len(poly) - 1):
        dx = poly[q+1][0] - poly[q][0]
        dy = poly[q+1][1] - poly[q][1]
        if math.hypot(dx, dy) < 1e-6:
            continue
        ang = math.degrees(math.atan2(dy, dx)) % 45.0
        if min(ang, 45.0 - ang) > tol_deg:
            return True
    return False


def _poly_has_hook(poly, cos_thresh=-0.10):
    """True if any interior vertex makes a sharp > ~95 deg turn (e.g. 135 deg
    overshoot switchback or U-hook)."""
    for q in range(1, len(poly) - 1):
        vx1 = poly[q][0] - poly[q - 1][0]
        vy1 = poly[q][1] - poly[q - 1][1]
        vx2 = poly[q + 1][0] - poly[q][0]
        vy2 = poly[q + 1][1] - poly[q][1]
        l1 = math.hypot(vx1, vy1)
        l2 = math.hypot(vx2, vy2)
        if l1 > 1e-6 and l2 > 1e-6:
            if (vx1 * vx2 + vy1 * vy2) / (l1 * l2) < cos_thresh:
                return True
    return False


def _poly_length(poly):
    return sum(
        math.hypot(poly[q + 1][0] - poly[q][0], poly[q + 1][1] - poly[q][1])
        for q in range(len(poly) - 1)
    )


def _pro_octolinear_candidates(A, B, span_poly, cur_bends, max_dev, prefer_face_corners=False, allow_micro_90=True, conservative=False):
    """Return octolinear intermediate vertex lists ordered by bend count:
    0-bend (straight H/V/45), 1-bend (H/V+45), and 2-bend (3-seg parallel-offset
    multi-bump coalescer & midpoint Z-chord) when cur_bends >= 3."""
    ax, ay = A
    bx, by = B
    dx, dy = bx - ax, by - ay
    adx, ady = abs(dx), abs(dy)
    sx = 1.0 if dx >= 0 else -1.0
    sy = 1.0 if dy >= 0 else -1.0
    out = []
    seen = set()

    def _add(pts_inter):
        key = tuple((int(p[0] * 10000.0 + (0.5 if p[0] >= 0.0 else -0.5)),
                     int(p[1] * 10000.0 + (0.5 if p[1] >= 0.0 else -0.5))) for p in pts_inter)
        if key in seen:
            return
        px0, py0 = ax, ay
        for px1, py1 in pts_inter:
            ddx = px1 - px0; ddy = py1 - py0
            if ddx * ddx + ddy * ddy < 1e-8:
                return
            px0, py0 = px1, py1
        ddx = bx - px0; ddy = by - py0
        if ddx * ddx + ddy * ddy < 1e-8:
            return
        seen.add(key)
        out.append(pts_inter)

    # 0-bend & 1-bend candidates
    for inter in _octolinear_intermediates(A, B):
        _add(inter)

    # 2-bend & 90-deg corner candidates when they strictly reduce bends (cur_bends >= 3)
    # OR when span_poly has a sharp >95 deg switchback hook (cur_bends >= 2).
    _has_hook = _poly_has_hook(span_poly)
    _has_micro_leg = False
    if allow_micro_90 and cur_bends >= 2 and not prefer_face_corners and not _has_hook:
        for _qi in range(len(span_poly) - 1):
            _ldx = span_poly[_qi + 1][0] - span_poly[_qi][0]
            _ldy = span_poly[_qi + 1][1] - span_poly[_qi][1]
            if _ldx * _ldx + _ldy * _ldy < 0.2025:  # < 0.45mm micro-chamfer/micro-jog
                _has_micro_leg = True
                break
    if (prefer_face_corners or _has_hook or _has_micro_leg) and cur_bends >= 2 and adx > 0.04 and ady > 0.04:
        _add([(round(ax, 4), round(by, 4))])
        _add([(round(bx, 4), round(ay, 4))])
    if (cur_bends < 2 and not _has_hook) or len(span_poly) < 4:
        return out

    # A. Parallel-offset 45-chamfered trunk for H/near-H, V/near-V, or 45-degree chord A->B
    _par_cap = 0.30 if conservative else min(max_dev, 0.85)
    if adx > 0.12 and ady <= _par_cap and ady < 0.35 * adx:
        ys = [p[1] for p in span_poly[1:-1]]
        if ys:
            mn, mx = min(ys), max(ys)
            _yt_cands = [mn, mx, 0.5 * (mn + mx)]
            if cur_bends >= 3 and len(ys) >= 3:
                _s_ys = sorted({round(v, 4) for v in ys})
                if len(_s_ys) >= 3:
                    _yt_cands.append(_s_ys[len(_s_ys) // 2])
            for yt in _yt_cands:
                d1, d2 = abs(yt - ay), abs(yt - by)
                if max(d1, d2) > max_dev or d1 + d2 >= adx - 0.02:
                    continue
                inter_pts = []
                if d1 > 1e-4:
                    inter_pts.append((round(ax + sx * d1, 4), round(yt, 4)))
                if d2 > 1e-4:
                    inter_pts.append((round(bx - sx * d2, 4), round(yt, 4)))
                if inter_pts:
                    _add(inter_pts)
    elif ady > 0.12 and adx <= _par_cap and adx < 0.35 * ady:
        xs = [p[0] for p in span_poly[1:-1]]
        if xs:
            mn, mx = min(xs), max(xs)
            _xt_cands = [mn, mx, 0.5 * (mn + mx)]
            if cur_bends >= 3 and len(xs) >= 3:
                _s_xs = sorted({round(v, 4) for v in xs})
                if len(_s_xs) >= 3:
                    _xt_cands.append(_s_xs[len(_s_xs) // 2])
            for xt in _xt_cands:
                d1, d2 = abs(xt - ax), abs(xt - bx)
                if max(d1, d2) > max_dev or d1 + d2 >= ady - 0.02:
                    continue
                inter_pts = []
                if d1 > 1e-4:
                    inter_pts.append((round(xt, 4), round(ay + sy * d1, 4)))
                if d2 > 1e-4:
                    inter_pts.append((round(xt, 4), round(by - sy * d2, 4)))
                if inter_pts:
                    _add(inter_pts)
    elif abs(adx - ady) < 1e-3 and adx > 0.12:
        inv_s2 = 0.7071067811865475
        nx_v, ny_v = -sy * inv_s2, sx * inv_s2
        offs = [(p[0] - ax) * nx_v + (p[1] - ay) * ny_v for p in span_poly[1:-1]]
        cands_d = []
        if offs:
            mn, mx = min(offs), max(offs)
            for d in (mn, mx, 0.5 * (mn + mx)):
                if 0.015 <= abs(d) <= max_dev:
                    cands_d.append(d)
        for d in cands_d:
            step = abs(d) * 1.4142135623730951
            if 2.0 * step >= adx - 0.02:
                continue
            if -sx * sy * d > 0:
                m1 = (round(ax + sx * step, 4), round(ay, 4))
                m2 = (round(bx, 4), round(by - sy * step, 4))
            else:
                m1 = (round(ax, 4), round(ay + sy * step, 4))
                m2 = (round(bx - sx * step, 4), round(by, 4))
            _add([m1, m2])

    # B. Midpoint & extreme-corridor Z-chords (H-45-H, 45-H-45, V-45-V, 45-V-45)
    if adx > 0.04 and ady > 0.04 and abs(adx - ady) > 0.01:
        inter_verts = span_poly[1:-1]
        mid_pts = [span_poly[len(span_poly) // 2]]
        if len(inter_verts) >= 2:
            cx = sum(p[0] for p in inter_verts) / len(inter_verts)
            cy = sum(p[1] for p in inter_verts) / len(inter_verts)
            mid_pts.append((cx, cy))
            # Include interior vertices strictly inside (A, B) closest to A and B
            # (handles corner graze bumps like H -> tiny-45 -> H -> long-45)
            lo_x, hi_x = min(ax, bx), max(ax, bx)
            lo_y, hi_y = min(ay, by), max(ay, by)
            in_xs = sorted({round(p[0], 4) for p in inter_verts if lo_x + 0.015 < p[0] < hi_x - 0.015})
            in_ys = sorted({round(p[1], 4) for p in inter_verts if lo_y + 0.015 < p[1] < hi_y - 0.015})
            if in_xs:
                mid_pts.append((in_xs[0], cy))
                if len(in_xs) > 1:
                    mid_pts.append((in_xs[-1], cy))
            if in_ys:
                mid_pts.append((cx, in_ys[0]))
                if len(in_ys) > 1:
                    mid_pts.append((cx, in_ys[-1]))
        for (mx, my) in mid_pts:
            if adx > ady:
                x1 = mx - sx * ady * 0.5
                x2 = mx + sx * ady * 0.5
                if (x1 - ax) * sx > 0.02 and (bx - x2) * sx > 0.02:
                    _add([(round(x1, 4), round(ay, 4)), (round(x2, 4), round(by, 4))])
                dy1 = my - ay
                dy2 = by - my
                if dy1 * sy > 0.02 and dy2 * sy > 0.02:
                    x1 = ax + sx * abs(dy1)
                    x2 = bx - sx * abs(dy2)
                    if (x2 - x1) * sx > 0.02:
                        _add([(round(x1, 4), round(my, 4)), (round(x2, 4), round(my, 4))])
            else:
                y1 = my - sy * adx * 0.5
                y2 = my + sy * adx * 0.5
                if (y1 - ay) * sy > 0.02 and (by - y2) * sy > 0.02:
                    _add([(round(ax, 4), round(y1, 4)), (round(bx, 4), round(y2, 4))])
                dx1 = mx - ax
                dx2 = bx - mx
                if dx1 * sx > 0.02 and dx2 * sx > 0.02:
                    y1 = ay + sy * abs(dx1)
                    y2 = by - sy * abs(dx2)
                    if (y2 - y1) * sy > 0.02:
                        _add([(round(mx, 4), round(y1, 4)), (round(mx, 4), round(y2, 4))])

    return out


def _octolinear_intermediates(A, B):
    ax, ay = A; bx, by = B
    dx, dy = bx-ax, by-ay
    adx, ady = abs(dx), abs(dy)
    sx = 1.0 if dx >= 0 else -1.0
    sy = 1.0 if dy >= 0 else -1.0
    out = []
    if adx < 1e-9 or ady < 1e-9 or abs(adx-ady) < 1e-6:
        out.append([])
    if adx >= ady:
        out.append([(round(ax + sx*ady, 4), round(by, 4))])
        out.append([(round(bx - sx*ady, 4), round(ay, 4))])
    else:
        out.append([(round(bx, 4), round(ay + sy*adx, 4))])
        out.append([(round(ax, 4), round(by - sy*adx, 4))])
    return out


def _pt_to_polyline_dist(px, py, poly):
    best_d2 = float('inf')
    for q in range(len(poly) - 1):
        ax, ay = poly[q]
        bx, by = poly[q + 1]
        abx = bx - ax
        aby = by - ay
        L2 = abx * abx + aby * aby
        if L2 < 1e-12:
            dx = px - ax
            dy = py - ay
        else:
            t = ((px - ax) * abx + (py - ay) * aby) / L2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            dx = px - (ax + t * abx)
            dy = py - (ay + t * aby)
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
    return math.sqrt(best_d2)


def _precompute_poly_segs(poly):
    """Precompute (ax, ay, dx, dy, inv_L2) tuples for fast point-to-polyline checks."""
    out = []
    for q in range(len(poly) - 1):
        ax, ay = poly[q]
        bx, by = poly[q + 1]
        dx = bx - ax
        dy = by - ay
        L2 = dx * dx + dy * dy
        out.append((ax, ay, dx, dy, (1.0 / L2) if L2 >= 1e-12 else 0.0))
    return out


def _poly_dir_dev_check(src_poly, tgt_segs, limit, early_ok_sq, skip_endpoints=False):
    """Exact short-circuiting directional polyline deviation test.

    Tests all vertices of ``src_poly`` first (fast reject), then interior
    segment samples using the exact same ``n_sub = max(1, min(16, int(ls/0.4)+1))``
    subdivision. Short-circuits inner edge scans at ``early_ok_sq`` and aborts
    immediately on any sample exceeding ``limit``.

    Returns ``(ok, exceeds_early_ok)`` where ``ok`` is True iff max directional
    deviation <= ``limit``, and ``exceeds_early_ok`` is True iff some sample
    had squared distance > ``early_ok_sq``.
    """
    if _rust_poly_dir_dev_check is not None:
        return _rust_poly_dir_dev_check(src_poly, tgt_segs, float(limit), float(early_ok_sq), bool(skip_endpoints))
    return _poly_dir_dev_python(src_poly, tgt_segs, limit, early_ok_sq, skip_endpoints)


def _poly_dir_dev_python(src_poly, tgt_segs, limit, early_ok_sq, skip_endpoints=False):
    limit_sq = limit * limit
    exceeds_early = False
    n_src = len(src_poly)
    n_tgt = len(tgt_segs)
    _hypot = math.hypot
    _k0 = 1 if (skip_endpoints and n_src >= 2) else 0
    _k1 = (n_src - 1) if (skip_endpoints and n_src >= 2) else n_src

    if n_tgt == 1:
        ax0, ay0, dx0, dy0, inv0 = tgt_segs[0]
        bx0 = ax0 + dx0
        by0 = ay0 + dy0
        for k in range(_k0, _k1):
            px, py = src_poly[k]
            if inv0 == 0.0:
                rx = px - ax0; ry = py - ay0
            else:
                t = ((px - ax0) * dx0 + (py - ay0) * dy0) * inv0
                if t <= 0.0:
                    rx = px - ax0; ry = py - ay0
                elif t >= 1.0:
                    rx = px - bx0; ry = py - by0
                else:
                    rx = px - (ax0 + t * dx0); ry = py - (ay0 + t * dy0)
            d2 = rx * rx + ry * ry
            if d2 > limit_sq:
                return False, True
            if d2 > early_ok_sq:
                exceeds_early = True
        for qi in range(n_src - 1):
            x0s, y0s = src_poly[qi]
            x1s, y1s = src_poly[qi + 1]
            sdx = x1s - x0s; sdy = y1s - y0s
            ls = _hypot(sdx, sdy)
            n_sub = int(ls / 0.4) + 1
            if n_sub > 16: n_sub = 16
            if n_sub <= 1: continue
            inv_n = 1.0 / float(n_sub)
            for sk in range(1, n_sub):
                tf = sk * inv_n
                px = x0s + tf * sdx; py = y0s + tf * sdy
                if inv0 == 0.0:
                    rx = px - ax0; ry = py - ay0
                else:
                    t = ((px - ax0) * dx0 + (py - ay0) * dy0) * inv0
                    if t <= 0.0:
                        rx = px - ax0; ry = py - ay0
                    elif t >= 1.0:
                        rx = px - bx0; ry = py - by0
                    else:
                        rx = px - (ax0 + t * dx0); ry = py - (ay0 + t * dy0)
                d2 = rx * rx + ry * ry
                if d2 > limit_sq:
                    return False, True
                if d2 > early_ok_sq:
                    exceeds_early = True
        return True, exceeds_early

    if n_tgt == 2:
        ax0, ay0, dx0, dy0, inv0 = tgt_segs[0]
        bx0 = ax0 + dx0; by0 = ay0 + dy0
        ax1, ay1, dx1, dy1, inv1 = tgt_segs[1]
        bx1 = ax1 + dx1; by1 = ay1 + dy1
        for k in range(_k0, _k1):
            px, py = src_poly[k]
            if inv0 == 0.0:
                rx = px - ax0; ry = py - ay0
            else:
                t = ((px - ax0) * dx0 + (py - ay0) * dy0) * inv0
                if t <= 0.0: rx = px - ax0; ry = py - ay0
                elif t >= 1.0: rx = px - bx0; ry = py - by0
                else: rx = px - (ax0 + t * dx0); ry = py - (ay0 + t * dy0)
            best_d2 = rx * rx + ry * ry
            if best_d2 > early_ok_sq:
                if inv1 == 0.0:
                    rx = px - ax1; ry = py - ay1
                else:
                    t = ((px - ax1) * dx1 + (py - ay1) * dy1) * inv1
                    if t <= 0.0: rx = px - ax1; ry = py - ay1
                    elif t >= 1.0: rx = px - bx1; ry = py - by1
                    else: rx = px - (ax1 + t * dx1); ry = py - (ay1 + t * dy1)
                d2 = rx * rx + ry * ry
                if d2 < best_d2:
                    best_d2 = d2
            if best_d2 > limit_sq:
                return False, True
            if best_d2 > early_ok_sq:
                exceeds_early = True
        for qi in range(n_src - 1):
            x0s, y0s = src_poly[qi]
            x1s, y1s = src_poly[qi + 1]
            sdx = x1s - x0s; sdy = y1s - y0s
            ls = _hypot(sdx, sdy)
            n_sub = int(ls / 0.4) + 1
            if n_sub > 16: n_sub = 16
            if n_sub <= 1: continue
            inv_n = 1.0 / float(n_sub)
            for sk in range(1, n_sub):
                tf = sk * inv_n
                px = x0s + tf * sdx; py = y0s + tf * sdy
                if inv0 == 0.0:
                    rx = px - ax0; ry = py - ay0
                else:
                    t = ((px - ax0) * dx0 + (py - ay0) * dy0) * inv0
                    if t <= 0.0: rx = px - ax0; ry = py - ay0
                    elif t >= 1.0: rx = px - bx0; ry = py - by0
                    else: rx = px - (ax0 + t * dx0); ry = py - (ay0 + t * dy0)
                best_d2 = rx * rx + ry * ry
                if best_d2 > early_ok_sq:
                    if inv1 == 0.0:
                        rx = px - ax1; ry = py - ay1
                    else:
                        t = ((px - ax1) * dx1 + (py - ay1) * dy1) * inv1
                        if t <= 0.0: rx = px - ax1; ry = py - ay1
                        elif t >= 1.0: rx = px - bx1; ry = py - by1
                        else: rx = px - (ax1 + t * dx1); ry = py - (ay1 + t * dy1)
                    d2 = rx * rx + ry * ry
                    if d2 < best_d2:
                        best_d2 = d2
                if best_d2 > limit_sq:
                    return False, True
                if best_d2 > early_ok_sq:
                    exceeds_early = True
        return True, exceeds_early

    if n_tgt == 3:
        ax0, ay0, dx0, dy0, inv0 = tgt_segs[0]
        bx0 = ax0 + dx0; by0 = ay0 + dy0
        ax1, ay1, dx1, dy1, inv1 = tgt_segs[1]
        bx1 = ax1 + dx1; by1 = ay1 + dy1
        ax2, ay2, dx2, dy2, inv2 = tgt_segs[2]
        bx2 = ax2 + dx2; by2 = ay2 + dy2
        for k in range(_k0, _k1):
            px, py = src_poly[k]
            if inv0 == 0.0:
                rx = px - ax0; ry = py - ay0
            else:
                t = ((px - ax0) * dx0 + (py - ay0) * dy0) * inv0
                if t <= 0.0: rx = px - ax0; ry = py - ay0
                elif t >= 1.0: rx = px - bx0; ry = py - by0
                else: rx = px - (ax0 + t * dx0); ry = py - (ay0 + t * dy0)
            best_d2 = rx * rx + ry * ry
            if best_d2 > early_ok_sq:
                if inv1 == 0.0:
                    rx = px - ax1; ry = py - ay1
                else:
                    t = ((px - ax1) * dx1 + (py - ay1) * dy1) * inv1
                    if t <= 0.0: rx = px - ax1; ry = py - ay1
                    elif t >= 1.0: rx = px - bx1; ry = py - by1
                    else: rx = px - (ax1 + t * dx1); ry = py - (ay1 + t * dy1)
                d2 = rx * rx + ry * ry
                if d2 < best_d2:
                    best_d2 = d2
            if best_d2 > early_ok_sq:
                if inv2 == 0.0:
                    rx = px - ax2; ry = py - ay2
                else:
                    t = ((px - ax2) * dx2 + (py - ay2) * dy2) * inv2
                    if t <= 0.0: rx = px - ax2; ry = py - ay2
                    elif t >= 1.0: rx = px - bx2; ry = py - by2
                    else: rx = px - (ax2 + t * dx2); ry = py - (ay2 + t * dy2)
                d2 = rx * rx + ry * ry
                if d2 < best_d2:
                    best_d2 = d2
            if best_d2 > limit_sq:
                return False, True
            if best_d2 > early_ok_sq:
                exceeds_early = True
        for qi in range(n_src - 1):
            x0s, y0s = src_poly[qi]
            x1s, y1s = src_poly[qi + 1]
            sdx = x1s - x0s; sdy = y1s - y0s
            ls = _hypot(sdx, sdy)
            n_sub = int(ls / 0.4) + 1
            if n_sub > 16: n_sub = 16
            if n_sub <= 1: continue
            inv_n = 1.0 / float(n_sub)
            for sk in range(1, n_sub):
                tf = sk * inv_n
                px = x0s + tf * sdx; py = y0s + tf * sdy
                if inv0 == 0.0:
                    rx = px - ax0; ry = py - ay0
                else:
                    t = ((px - ax0) * dx0 + (py - ay0) * dy0) * inv0
                    if t <= 0.0: rx = px - ax0; ry = py - ay0
                    elif t >= 1.0: rx = px - bx0; ry = py - by0
                    else: rx = px - (ax0 + t * dx0); ry = py - (ay0 + t * dy0)
                best_d2 = rx * rx + ry * ry
                if best_d2 > early_ok_sq:
                    if inv1 == 0.0:
                        rx = px - ax1; ry = py - ay1
                    else:
                        t = ((px - ax1) * dx1 + (py - ay1) * dy1) * inv1
                        if t <= 0.0: rx = px - ax1; ry = py - ay1
                        elif t >= 1.0: rx = px - bx1; ry = py - by1
                        else: rx = px - (ax1 + t * dx1); ry = py - (ay1 + t * dy1)
                    d2 = rx * rx + ry * ry
                    if d2 < best_d2:
                        best_d2 = d2
                if best_d2 > early_ok_sq:
                    if inv2 == 0.0:
                        rx = px - ax2; ry = py - ay2
                    else:
                        t = ((px - ax2) * dx2 + (py - ay2) * dy2) * inv2
                        if t <= 0.0: rx = px - ax2; ry = py - ay2
                        elif t >= 1.0: rx = px - bx2; ry = py - by2
                        else: rx = px - (ax2 + t * dx2); ry = py - (ay2 + t * dy2)
                    d2 = rx * rx + ry * ry
                    if d2 < best_d2:
                        best_d2 = d2
                if best_d2 > limit_sq:
                    return False, True
                if best_d2 > early_ok_sq:
                    exceeds_early = True
        return True, exceeds_early

    for k in range(_k0, _k1):
        px, py = src_poly[k]
        best_d2 = float('inf')
        for ax, ay, dx, dy, inv_l2 in tgt_segs:
            if inv_l2 == 0.0:
                rx = px - ax; ry = py - ay
            else:
                t = ((px - ax) * dx + (py - ay) * dy) * inv_l2
                if t <= 0.0: rx = px - ax; ry = py - ay
                elif t >= 1.0: rx = px - (ax + dx); ry = py - (ay + dy)
                else: rx = px - (ax + t * dx); ry = py - (ay + t * dy)
            d2 = rx * rx + ry * ry
            if d2 <= early_ok_sq:
                best_d2 = d2
                break
            if d2 < best_d2:
                best_d2 = d2
        if best_d2 > limit_sq:
            return False, True
        if best_d2 > early_ok_sq:
            exceeds_early = True

    for qi in range(n_src - 1):
        x0s, y0s = src_poly[qi]
        x1s, y1s = src_poly[qi + 1]
        sdx = x1s - x0s; sdy = y1s - y0s
        ls = _hypot(sdx, sdy)
        n_sub = int(ls / 0.4) + 1
        if n_sub > 16: n_sub = 16
        if n_sub <= 1: continue
        inv_n = 1.0 / float(n_sub)
        for sk in range(1, n_sub):
            tf = sk * inv_n
            px = x0s + tf * sdx; py = y0s + tf * sdy
            best_d2 = float('inf')
            for ax, ay, dx, dy, inv_l2 in tgt_segs:
                if inv_l2 == 0.0:
                    rx = px - ax; ry = py - ay
                else:
                    t = ((px - ax) * dx + (py - ay) * dy) * inv_l2
                    if t <= 0.0: rx = px - ax; ry = py - ay
                    elif t >= 1.0: rx = px - (ax + dx); ry = py - (ay + dy)
                    else: rx = px - (ax + t * dx); ry = py - (ay + t * dy)
                d2 = rx * rx + ry * ry
                if d2 <= early_ok_sq:
                    best_d2 = d2
                    break
                if d2 < best_d2:
                    best_d2 = d2
            if best_d2 > limit_sq:
                return False, True
            if best_d2 > early_ok_sq:
                exceeds_early = True

    return True, exceeds_early


def _candidate_metrics_python(batch, prev, following):
    """Per-candidate turn counts, hook, off-angle count, length and L-bend flag."""
    _prev_dx, _prev_dy, _prev_l, _prev_ang = prev
    _next_dx, _next_dy, _next_l, _next_ang = following
    _has_prev_edge, _has_next_edge = _prev_l > 1e-6, _next_l > 1e-6
    _math_hypot, _math_atan2, _math_degrees = math.hypot, math.atan2, math.degrees
    out = []
    for pts in batch:
        _n_pts = len(pts)
        # Single-pass candidate metrics: bends, off-angle turns, hook, length
        _cdx0 = pts[1][0] - pts[0][0]
        _cdy0 = pts[1][1] - pts[0][1]
        _cl0 = _math_hypot(_cdx0, _cdy0)
        _cang0 = _math_degrees(_math_atan2(_cdy0, _cdx0)) % 180.0
        new_bends = 0
        _int_off_t = 0
        _int_hook = False
        new_len = _cl0
        _prev_cdx = _cdx0
        _prev_cdy = _cdy0
        _prev_cl = _cl0
        _prev_ca = _cang0
        for _qk in range(1, _n_pts - 1):
            _cdx = pts[_qk + 1][0] - pts[_qk][0]
            _cdy = pts[_qk + 1][1] - pts[_qk][1]
            _cl = _math_hypot(_cdx, _cdy)
            _ca = _math_degrees(_math_atan2(_cdy, _cdx)) % 180.0
            new_len += _cl
            _daq = abs(_prev_ca - _ca) % 180.0
            if _daq > 90.0:
                _daq = 180.0 - _daq
            if _daq > 2.0:
                new_bends += 1
            _rtq = _daq % 45.0
            if (_rtq if _rtq < 45.0 - _rtq else 45.0 - _rtq) > 1.0:
                _int_off_t += 1
            if (not _int_hook) and _prev_cl > 1e-6 and _cl > 1e-6:
                if (_prev_cdx * _cdx + _prev_cdy * _cdy) / (_prev_cl * _cl) < -0.10:
                    _int_hook = True
            _prev_cdx = _cdx
            _prev_cdy = _cdy
            _prev_cl = _cl
            _prev_ca = _ca
        _cdxN = _prev_cdx
        _cdyN = _prev_cdy
        _clN = _prev_cl
        _cangN = _prev_ca
        _bnd_i_c = 0; _bnd_i_coff = 0; _bnd_i_chook = False
        if _has_prev_edge and _cl0 > 1e-6:
            _daic = abs(_prev_ang - _cang0) % 180.0
            if _daic > 90.0: _daic = 180.0 - _daic
            if _daic > 2.0: _bnd_i_c = 1
            _rtic = _daic % 45.0
            if (_rtic if _rtic < 45.0 - _rtic else 45.0 - _rtic) > 1.0:
                _bnd_i_coff = 1
            if (_prev_dx * _cdx0 + _prev_dy * _cdy0) / (_prev_l * _cl0) < -0.10:
                _bnd_i_chook = True
        _bnd_j_c = 0; _bnd_j_coff = 0; _bnd_j_chook = False
        if _has_next_edge and _clN > 1e-6:
            _dajc = abs(_cangN - _next_ang) % 180.0
            if _dajc > 90.0: _dajc = 180.0 - _dajc
            if _dajc > 2.0: _bnd_j_c = 1
            _rtjc = _dajc % 45.0
            if (_rtjc if _rtjc < 45.0 - _rtjc else 45.0 - _rtjc) > 1.0:
                _bnd_j_coff = 1
            if (_cdxN * _next_dx + _cdyN * _next_dy) / (_clN * _next_l) < -0.10:
                _bnd_j_chook = True
        cand_eff_bends = new_bends + _bnd_i_c + _bnd_j_c
        hook = _int_hook or _bnd_i_chook or _bnd_j_chook
        off = _bnd_i_coff + _bnd_j_coff + _int_off_t
        right = (_n_pts == 3 and abs(_cdx0 * _cdxN + _cdy0 * _cdyN) < 1e-4 * _cl0 * _clN)
        out.append((cand_eff_bends, hook, off, new_len, right))
    return out


def _candidate_deviations_python(span, batch):
    """Check the shorter target first, then combine both bundle-guard flags."""
    orig = _precompute_poly_segs(span)
    out = []
    for pts, limit, early in batch:
        cand = _precompute_poly_segs(pts)
        a, b = (span, cand), (pts, orig)
        if len(orig) <= len(cand):
            a, b = b, a
        ok, ex = _poly_dir_dev_check(*a, limit, early, True)
        if ok:
            ok, ex2 = _poly_dir_dev_check(*b, limit, early, True)
            ex = ex or ex2
        out.append((ok, ex))
    return out


def _seg_clears_prefiltered(pcb_data, net_id, x1, y1, x2, y2, layer, w,
                            clearance, field=None,
                            keepout_areas=None,
                            edge_geom=None,
                            edge_clr=None,
                            net_clearances=None):
    from single_ended_routing import (_seg_foreign_pad_dist,
                                      _seg_foreign_seg_dist,
                                      _seg_foreign_via_dist,
                                      _seg_foreign_hole_dist,
                                      _scan_window)
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    # R2-2: honor the moving net's OWN netclass clearance as the floor, not just
    # foreign nets' excess over global clearance (fixes Wide 0.40mm net moving
    # within 0.35mm of a Default 0.20mm via on flat_hierarchy).
    from obstacle_map import resolve_hole_clearance as _pf_res_hclr
    eff = max(clearance, net_clearances.get(net_id, clearance)) if net_clearances else clearance
    npth_clr = max(eff, NPTH_TO_TRACK_CLEARANCE, _pf_res_hclr(pcb_data, None))
    if getattr(pcb_data, '_pairwise_clearances', None):
        from clearance_core import segment_violates_pairwise_moats as _pf_pw_bad
        if _pf_pw_bad(pcb_data, net_id, x1, y1, x2, y2, layer, w, eps=1e-4):
            return False
    if getattr(pcb_data, '_net_keepouts', None):
        from clearance_core import segment_violates_rule_area_keepouts as _pf_ko_bad
        _pf_cfg = type('_PFClr', (), {
            'clearance': eff,
            'net_clearances': net_clearances,
            'keepout_enabled': False,
            'obstacle_clearance': staticmethod(lambda _nid: max(eff, (net_clearances or {}).get(_nid, eff))),
            'layer_clearance': staticmethod(lambda _l, _b: _b),
        })()
        if _pf_ko_bad(pcb_data, _pf_cfg, net_id, x1, y1, x2, y2, layer, w, eps=1e-4):
            return False
    win = _scan_window(pcb_data, eff + w / 2.0)
    if field is not None:
        from clearance_field import field_lower_bound
        req = eff + w / 2.0 - 1e-4
        bnd = field_lower_bound(field, x1, y1, x2, y2)
        if bnd is not None and bnd >= req:
            return True
    pd = _seg_foreign_pad_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                               base_clearance=eff,
                               net_clearances=net_clearances, window=win)
    if pd < eff + w / 2.0 - 1e-4:
        return False
    sd = _seg_foreign_seg_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                               net_clearances=net_clearances,
                               base_clearance=eff, window=win)
    if sd < eff + w / 2.0 - 1e-4:
        return False
    vd = _seg_foreign_via_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                               net_clearances=net_clearances,
                               base_clearance=eff, window=win)
    if vd < eff + w / 2.0 - 1e-4:
        return False
    hd = _seg_foreign_hole_dist(pcb_data, net_id, x1, y1, x2, y2,
                                window=_scan_window(pcb_data, npth_clr + w / 2.0))
    if hd < npth_clr + w / 2.0 - 1e-4:
        return False
    # Fix 2: keepout + board-edge clearance must be in the foreign set.
    if keepout_areas is not None and \
       not _keepout_clears(keepout_areas,
                           x1,
                           y1,
                           x2,
                           y2,
                           layer,
                           w,
                           eff):
        return False
    if edge_geom is not None and edge_clr is not None:
        rings_, outer_, cutouts_, bounds_ = edge_geom
        if not _edge_clears(rings_,
                            outer_,
                            cutouts_,
                            bounds_,
                            max(edge_clr, eff),
                            x1,
                            y1,
                            x2,
                            y2,
                            w):
            return False
    return True


def _build_keepout_areas(pcb_data, config):
    from mask_artwork import routing_keepouts as _rk_bj
    areas = []
    for ko in _rk_bj(pcb_data):
        if ko.get('tracks_allowed', True):
            continue
        poly = ko.get('polygon') or []
        if len(poly) < 3:
            continue
        rings = [poly] + [h for h in (ko.get('holes') or []) if len(h) >= 3]
        kxs = [p[0] for r in rings for p in r]
        kys = [p[1] for r in rings for p in r]
        kls = ko.get('layers') or set()
        areas.append((rings,
                      (min(kxs), min(kys), max(kxs), max(kys)),
                      set(kls) if kls else None,
                      ko.get('clearance')))
    if getattr(config, 'keepout_enabled', False):
        for kz in (getattr(pcb_data, 'keepout_zones', None) or []):
            if len(kz.points) >= 3:
                kxs = [p[0] for p in kz.points]
                kys = [p[1] for p in kz.points]
                areas.append(([list(kz.points)],
                              (min(kxs), min(kys), max(kxs), max(kys)),
                              None,
                              None))
    return areas


def _ko_on_layer(kls, layer):
    if kls is None:
        return True
    return (layer in kls or '*.Cu' in kls
            or (layer in ('F.Cu', 'B.Cu') and bool({'F&B.Cu', 'F&B'} & kls)))


def _keepout_clears(areas, x1, y1, x2, y2, layer, w, clearance):
    if not areas:
        return True
    from obstacle_map import point_in_polygon, point_to_polygon_edge_distance
    base_margin = clearance + w / 2.0
    for item in areas:
        if len(item) == 4:
            rings, (kx0, ky0, kx1, ky1), kls, ko_clr = item
        else:
            rings, (kx0, ky0, kx1, ky1), kls = item
            ko_clr = None
        if not _ko_on_layer(kls, layer):
            continue
        margin = (float(ko_clr) + w / 2.0) if ko_clr is not None else base_margin
        if (max(x1, x2) < kx0 - margin or min(x1, x2) > kx1 + margin or
                max(y1, y2) < ky0 - margin or min(y1, y2) > ky1 + margin):
            continue
        n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.1) + 1)
        for q in range(n + 1):
            t = q / n
            px, py = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
            inside = False
            for ring in rings:
                if point_in_polygon(px, py, ring):
                    inside = not inside
            if inside:
                return False
            if any(point_to_polygon_edge_distance(px, py, ring) < margin
                   for ring in rings):
                return False
    return True


def _edge_clears(edge_rings, edge_outer, edge_cutouts,
                 board_bounds, edge_clr,
                 x1, y1, x2, y2, w):
    required = edge_clr + w / 2.0 - 1e-4
    if edge_rings:
        from check_drc import _point_on_board, _segment_to_rings_distance
        if not _point_on_board(x1, y1, edge_outer, edge_cutouts) or            not _point_on_board(x2, y2, edge_outer, edge_cutouts):
            return False
        return _segment_to_rings_distance(x1, y1, x2, y2,
                                          edge_rings) >= required
    if board_bounds:
        min_x, min_y, max_x, max_y = board_bounds
        return all(min(x - min_x, max_x - x,
                       y - min_y, max_y - y) >= required
                   for x, y in ((x1, y1), (x2, y2)))
    return True


def _build_edge_geometry(pcb_data):
    from check_drc import board_edge_geometry
    try:
        rings, outer, cutouts = board_edge_geometry(pcb_data.board_info)
    except Exception:
        rings = []
        outer = None
        cutouts = []
    return (rings or [], outer or None,
            cutouts or [], pcb_data.board_info.board_bounds)


# ---------------------------------------------------------------------------
# Fix 3: robust connectivity gate.
# ---------------------------------------------------------------------------

def _pt_seg_dist_sq_fast(px, py, x1, y1, x2, y2):
    abx = x2 - x1
    aby = y2 - y1
    L2 = abx * abx + aby * aby
    if L2 < 1e-12:
        dx = px - x1
        dy = py - y1
        return dx * dx + dy * dy
    t = ((px - x1) * abx + (py - y1) * aby) / L2
    if t <= 0.0:
        dx = px - x1
        dy = py - y1
    elif t >= 1.0:
        dx = px - x2
        dy = py - y2
    else:
        dx = px - (x1 + t * abx)
        dy = py - (y1 + t * aby)
    return dx * dx + dy * dy


def _seg_seg_dist_sq_fast(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
    # Fast inline segment intersection check
    dax = ax2 - ax1
    day = ay2 - ay1
    dbx = bx2 - bx1
    dby = by2 - by1
    denom = dax * dby - day * dbx
    if abs(denom) > 1e-12:
        qpx = bx1 - ax1
        qpy = by1 - ay1
        t = (qpx * dby - qpy * dbx) / denom
        if 0.0 <= t <= 1.0:
            u = (qpx * day - qpy * dax) / denom
            if 0.0 <= u <= 1.0:
                return 0.0
    d1 = _pt_seg_dist_sq_fast(ax1, ay1, bx1, by1, bx2, by2)
    d2 = _pt_seg_dist_sq_fast(ax2, ay2, bx1, by1, bx2, by2)
    if d2 < d1:
        d1 = d2
    d3 = _pt_seg_dist_sq_fast(bx1, by1, ax1, ay1, ax2, ay2)
    if d3 < d1:
        d1 = d3
    d4 = _pt_seg_dist_sq_fast(bx2, by2, ax1, ay1, ax2, ay2)
    if d4 < d1:
        d1 = d4
    return d1


def _seg_seg_dist(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
    return math.sqrt(_seg_seg_dist_sq_fast(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2))


def _make_foreign_rec(s):
    sx, sy, ex, ey = s.start_x, s.start_y, s.end_x, s.end_y
    odx = ex - sx
    ody = ey - sy
    if odx * odx + ody * ody < 1.0:
        return None
    x0, x1 = (sx, ex) if sx <= ex else (ex, sx)
    y0, y1 = (sy, ey) if sy <= ey else (ey, sy)
    oang = math.degrees(math.atan2(ody, odx)) % 180.0
    return (id(s), s.net_id, sx, sy, ex, ey, x0, y0, x1, y1, oang)


class _ForeignGrid(defaultdict):
    __slots__ = ('_cells_by_id',)


def _build_foreign_index(pcb_data, layer):
    """Grid index of >=1.0mm segments on a layer with precomputed geometry and
    cell tracking for O(|splice|) incremental updates."""
    cell = 1.0
    if _RustForeignIndex is not None:
        records = [rec for s in pcb_data.segments if s.layer == layer
                   if (rec := _make_foreign_rec(s)) is not None]
        return _RustForeignIndex(records), cell
    grid = _ForeignGrid(list)
    cells_by_id = {}
    for s in pcb_data.segments:
        if s.layer != layer:
            continue
        rec = _make_foreign_rec(s)
        if rec is None:
            continue
        oid, _, _, _, _, _, x0, y0, x1, y1, _ = rec
        occ = []
        for cx in range(int(math.floor(x0 / cell)) - 1, int(math.floor(x1 / cell)) + 2):
            for cy in range(int(math.floor(y0 / cell)) - 1, int(math.floor(y1 / cell)) + 2):
                ck = (cx, cy)
                grid[ck].append(rec)
                occ.append(ck)
        cells_by_id[oid] = occ
    grid._cells_by_id = cells_by_id
    return grid, cell


def _foreign_index_splice(grid, cell, rem_list, add_list, layer):
    """Incrementally remove rem_list and insert add_list for ``layer``."""
    if _RustForeignIndex is not None and isinstance(grid, _RustForeignIndex):
        grid.splice([id(s) for s in rem_list if s.layer == layer],
                    [rec for s in add_list if s.layer == layer
                     if (rec := _make_foreign_rec(s)) is not None])
        return True
    cells_by_id = getattr(grid, '_cells_by_id', None)
    if cells_by_id is None:
        return False
    rem_ids = set()
    for s in rem_list:
        if s.layer != layer:
            continue
        oid = id(s)
        occ = cells_by_id.pop(oid, None)
        if occ:
            rem_ids.add(oid)
            for ck in occ:
                bkt = grid.get(ck)
                if bkt:
                    grid[ck] = [r for r in bkt if r[0] != oid]
    for s in add_list:
        if s.layer != layer:
            continue
        rec = _make_foreign_rec(s)
        if rec is None:
            continue
        oid, _, _, _, _, _, x0, y0, x1, y1, _ = rec
        occ = []
        for cx in range(int(math.floor(x0 / cell)) - 1, int(math.floor(x1 / cell)) + 2):
            for cy in range(int(math.floor(y0 / cell)) - 1, int(math.floor(y1 / cell)) + 2):
                ck = (cx, cy)
                grid[ck].append(rec)
                occ.append(ck)
        cells_by_id[oid] = occ
    return True


def _near_corunning_foreign(grid, cell, pcb_data, net_id, layer,
                            x1, y1, x2, y2, guard_mm):
    """True if the segment runs within guard_mm mm of a genuinely co-running
    (<=10 deg, longitudinal overlap >= 0.8 mm) foreign segment on the same layer.
    Used to avoid disturbing tidy parallel bundles without blocking staircase
    simplification near unrelated short stubs."""
    if guard_mm <= 1e-6:
        return False
    seg_dx = x2 - x1
    seg_dy = y2 - y1
    seg_len = math.hypot(seg_dx, seg_dy)
    if seg_len < 1.0:
        return False
    ang = math.degrees(math.atan2(seg_dy, seg_dx)) % 180.0
    if _RustForeignIndex is not None and isinstance(grid, _RustForeignIndex):
        return grid.near(net_id, (x1, y1), (x2, y2), seg_len, ang, guard_mm)
    ux = seg_dx / seg_len
    uy = seg_dy / seg_len
    x0, xa = (x1, x2) if x1 <= x2 else (x2, x1)
    y0, ya = (y1, y2) if y1 <= y2 else (y2, y1)
    x0_g = x0 - guard_mm
    xa_g = xa + guard_mm
    y0_g = y0 - guard_mm
    ya_g = ya + guard_mm
    guard_sq = guard_mm * guard_mm
    seen = set()
    grid_get = grid.get
    inv_cell = 1.0 / cell
    _floor = math.floor
    _c_pad = max(1, int(math.ceil(guard_mm * inv_cell)))
    _is_fg = isinstance(grid, _ForeignGrid)
    for cx in range(int(_floor(x0 * inv_cell)) - _c_pad, int(_floor(xa * inv_cell)) + _c_pad + 1):
        for cy in range(int(_floor(y0 * inv_cell)) - _c_pad, int(_floor(ya * inv_cell)) + _c_pad + 1):
            bkt = grid_get((cx, cy))
            if not bkt:
                continue
            for item in bkt:
                if _is_fg or type(item) is tuple:
                    oid, o_nid, osx, osy, oex, oey, ox0, oy0, ox1, oy1, oang = item
                    if o_nid == net_id or oid in seen:
                        continue
                    seen.add(oid)
                    if ox1 < x0_g or ox0 > xa_g or oy1 < y0_g or oy0 > ya_g:
                        continue
                else:
                    oid = id(item)
                    if item.net_id == net_id or oid in seen:
                        continue
                    seen.add(oid)
                    osx, osy, oex, oey = item.start_x, item.start_y, item.end_x, item.end_y
                    odx, ody = oex - osx, oey - osy
                    if odx * odx + ody * ody < 1.0:
                        continue
                    ox0, ox1 = (osx, oex) if osx <= oex else (oex, osx)
                    oy0, oy1 = (osy, oey) if osy <= oey else (oey, osy)
                    if ox1 < x0_g or ox0 > xa_g or oy1 < y0_g or oy0 > ya_g:
                        continue
                    oang = math.degrees(math.atan2(ody, odx)) % 180.0
                da = ang - oang
                if da < 0.0:
                    da = -da
                if da > 90.0:
                    da = 180.0 - da
                if da > 10.0:
                    continue
                t0 = (osx - x1) * ux + (osy - y1) * uy
                t1 = (oex - x1) * ux + (oey - y1) * uy
                if t0 > t1:
                    t0, t1 = t1, t0
                hi = seg_len if seg_len < t1 else t1
                lo = 0.0 if t0 < 0.0 else t0
                if hi - lo < 0.8:
                    continue
                if _seg_seg_dist_sq_fast(x1, y1, x2, y2, osx, osy, oex, oey) < guard_sq:
                    return True
    return False


def _is_protected_seg(s, readonly_seg_ids=None):
    from kicad_parser import is_immutable_copper
    if getattr(s, 'graphic', False) or is_immutable_copper(s):
        return True
    if readonly_seg_ids is not None and id(s) in readonly_seg_ids:
        return True
    return False


def _clears_extra_foreign(extra_foreign, layer, net_id, x1, y1, x2, y2, w,
                          clr, net_clearances=None, config=None, pcb_data=None):
    from beautify import _clears_extra_foreign_exact
    return _clears_extra_foreign_exact(
        extra_foreign, layer, net_id, x1, y1, x2, y2, w,
        clr, net_clearances=net_clearances, config=config, pcb_data=pcb_data)



# ---------------------------------------------------------------------------
# Fix 2: keepout + board-edge clearance in the foreign set.
# ---------------------------------------------------------------------------

def _new_seg_overlaps_kept(new_seg,
                           kept_same_layer_segs):
    """True if new_seg exactly duplicates (endpoints within ~5um) any kept
    same-net same-layer segment -- the stacked-copper definition."""
    a_new = (round(new_seg.start_x,3), round(new_seg.start_y,3))
    b_new = (round(new_seg.end_x,3), round(new_seg.end_y,3))
    lo_new = min(a_new,b_new); hi_new=max(a_new,b_new)
    for o in kept_same_layer_segs:
        a_o=(round(o.start_x,3),round(o.start_y,3))
        b_o=(round(o.end_x,3),round(o.end_y,3))
        lo_o=min(a_o,b_o); hi_o=max(a_o,b_o)
        if lo_new==lo_o and hi_new==hi_o:
            return True
    return False


def _bundle_blocked(grid,
                    cell,
                    pcb_data,
                    net_id,
                    layer,
                    pts,
                    guard_mm,
                    memo=None):
    for q in range(len(pts) - 1):
        x1, y1 = pts[q]
        x2, y2 = pts[q + 1]
        if memo is not None:
            _g_key = int(round(guard_mm * 10000.0))
            if (x1, y1) <= (x2, y2):
                mk = (net_id, layer, _g_key,
                      int(round(x1 * 10000.0)), int(round(y1 * 10000.0)),
                      int(round(x2 * 10000.0)), int(round(y2 * 10000.0)))
            else:
                mk = (net_id, layer, _g_key,
                      int(round(x2 * 10000.0)), int(round(y2 * 10000.0)),
                      int(round(x1 * 10000.0)), int(round(y1 * 10000.0)))
            hit = memo.get(mk)
            if hit is None:
                hit = _near_corunning_foreign(grid, cell, pcb_data, net_id, layer,
                                              x1, y1, x2, y2, guard_mm)
                memo[mk] = hit
            if hit:
                return True
        elif _near_corunning_foreign(grid, cell, pcb_data, net_id, layer,
                                     x1, y1, x2, y2, guard_mm):
            return True
    return False


# ---------------------------------------------------------------------------
# Fix 1: same-net overlap detection.
# ---------------------------------------------------------------------------

def _net_gate_passes(nid,
                     net_segs_all,
                     vias,
                     pads,
                     zones,
                     net_removed_ids,
                     net_added,
                     pcb_data,
                     before_cache=None):
    kept_segs = [s for s in net_segs_all if id(s) not in net_removed_ids]
    trial = kept_segs + net_added

    # Wave 58A: run cheap structural gates BEFORE check_net_connectivity / ZoneFillModel.
    tol_endpoint = 5e-3   # 5um
    _ng_cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )
    from connectivity import pad_unflashed_layers as _ng_unf, via_copper_layers as _ng_vcl
    from kicad_parser import (pad_is_plated_through as _ng_pth,
                              pad_drill_capsule as _ng_cap,
                              pour_zones as _bj_pour_zones)
    from net_queries import expand_pad_layers as _ng_epl
    from geometry_utils import point_to_segment_distance as _ng_p2s
    from beautify import _seg_pad_edge_dist_exact as _ng_sped
    from beautify_stub_repair import (_fast_net_cyclomatic,
                                      _net_cycle_rank,
                                      _via_support_preserved_fast)

    _ng_pad_info = before_cache.get('_ng_pad_info') if before_cache is not None else None
    _ng_via_info = before_cache.get('_ng_via_info') if before_cache is not None else None
    if _ng_via_info is None or (before_cache is not None and before_cache.get('_ng_via_len') != len(vias)):
        _ng_via_info = [(v.x, v.y, _ng_vcl(v, _ng_cu_layers)) for v in vias]
        if before_cache is not None:
            before_cache['_ng_via_info'] = _ng_via_info
            before_cache['_ng_via_len'] = len(vias)
    if _ng_pad_info is None:
        _ng_pad_info = []
        _ng_cu_set = set(_ng_cu_layers)
        for p in pads:
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                continue
            _is_pth = _ng_pth(p)
            _decl_cu = set(_ng_epl(getattr(p, 'layers', None) or (), _ng_cu_layers))
            _unf_set = _ng_unf(p, _ng_cu_layers) if _is_pth else frozenset()
            _flashed_lyrs = _decl_cu - _unf_set
            _drill_only_lyrs = (_ng_cu_set - _flashed_lyrs) if _is_pth else frozenset()
            _ng_pad_info.append((p, getattr(p, 'global_x', getattr(p, 'x', 0.0)),
                                 getattr(p, 'global_y', getattr(p, 'y', 0.0)),
                                 _drill_only_lyrs, _flashed_lyrs))
        if before_cache is not None:
            before_cache['_ng_pad_info'] = _ng_pad_info

    def _anchored(x, y, seg):
        _slyr = seg.layer
        _sw_h = (seg.width or 0.2) * 0.5
        _pt_seg = None
        for p, ax_, ay_, _drill_only_lyrs, _flashed_lyrs in _ng_pad_info:
            if _slyr in _drill_only_lyrs:
                _c0, _c1, _cr = _ng_cap(p)
                if max(0.0, _ng_p2s(x, y, _c0[0], _c0[1], _c1[0], _c1[1]) - _cr) <= _sw_h - 1e-4:
                    return True
            elif _slyr in _flashed_lyrs:
                if math.hypot(ax_ - x, ay_ - y) <= tol_endpoint:
                    if _pt_seg is None:
                        _pt_seg = Segment(start_x=x, start_y=y, end_x=x, end_y=y,
                                          width=seg.width, layer=_slyr, net_id=seg.net_id)
                    if _ng_sped(_pt_seg, p, copper_layers=_ng_cu_layers, fail_closed_contact=True) <= _sw_h - 1e-4:
                        return True
        for vx_, vy_, vlyrs in _ng_via_info:
            if _slyr in vlyrs and math.hypot(vx_ - x, vy_ - y) <= tol_endpoint:
                return True
        tol_sq = tol_endpoint * tol_endpoint
        for ks in kept_segs:
            if ks.layer != _slyr:
                continue
            sx, sy, ex, ey = ks.start_x, ks.start_y, ks.end_x, ks.end_y
            if ((x < (sx if sx < ex else ex) - tol_endpoint)
                    or (x > (ex if sx < ex else sx) + tol_endpoint)
                    or (y < (sy if sy < ey else ey) - tol_endpoint)
                    or (y > (ey if sy < ey else sy) + tol_endpoint)):
                continue
            if _pt_seg_dist_sq_fast(x, y, sx, sy, ex, ey) <= tol_sq:
                return True
        return False

    from collections import Counter
    pt_count = Counter()
    for s in net_added:
        pt_count[(round(s.start_x, 3), round(s.start_y, 3))] += 1
        pt_count[(round(s.end_x, 3), round(s.end_y, 3))] += 1
    for s in net_added:
        for (x, y) in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
            if pt_count[(round(x, 3), round(y, 3))] >= 2:
                continue
            if not _anchored(x, y, s):
                return False

    if vias:
        _rem_list_v = [s for s in net_segs_all if id(s) in net_removed_ids]
        if not _via_support_preserved_fast(vias, net_segs_all, pads, zones or None,
                                           _ng_cu_layers, _rem_list_v, net_added):
            return False

    b_cyc = before_cache.get('cyc') if before_cache is not None else None
    if b_cyc is None:
        b_cyc = _fast_net_cyclomatic(net_segs_all, vias, pads)
        if before_cache is not None:
            before_cache['cyc'] = b_cyc
    a_cyc = _fast_net_cyclomatic(trial, vias, pads)
    if a_cyc > b_cyc:
        return False

    a_rank = None
    if not _bj_pour_zones(zones or ()):
        before_cyc = before_cache.get('rank') if before_cache is not None else None
        if before_cyc is None:
            before_cyc = _net_cycle_rank(net_segs_all, vias, pads, copper_layers=_ng_cu_layers)
            if before_cache is not None:
                before_cache['rank'] = before_cyc
        a_rank = _net_cycle_rank(trial, vias, pads, copper_layers=_ng_cu_layers)
        if a_rank > before_cyc:
            return False

    from check_connected import check_net_connectivity
    from beautify_stub_repair import _pour_trial_views as _ng_pour_views
    _ng_need_base = (before_cache.get('conn') is None) if before_cache is not None else True
    _ng_pcb_base, _ng_pcb_trial = _ng_pour_views(
        pcb_data, nid, zones, net_removed_ids, net_added, before_cache,
        base_segs_override=net_segs_all, need_base=_ng_need_base)
    before = before_cache.get('conn') if before_cache is not None else None
    if before is None:
        before = check_net_connectivity(nid,
                                        net_segs_all,
                                        vias,
                                        pads,
                                        zones or None,
                                        pcb_data=_ng_pcb_base)
        if before_cache is not None:
            before_cache['conn'] = before
    after = check_net_connectivity(nid,
                                   trial,
                                   vias,
                                   pads,
                                   zones or None,
                                   pcb_data=_ng_pcb_trial)
    b_disc = len(before.get('disconnected_pads') or [])
    a_disc = len(after.get('disconnected_pads') or [])
    b_comp = before.get('num_components') or 1
    a_comp = after.get('num_components') or 1
    if a_disc > b_disc or a_comp > b_comp or (before.get('connected') and not after.get('connected')):
        return False

    if before_cache is not None:
        before_cache['_last_after'] = (after, a_cyc, a_rank)
    return True


# ---------------------------------------------------------------------------
# Fix 4: parallel-bundle guard.
# ---------------------------------------------------------------------------

def _pad_info(pad):
    from beautify import _pad_entry_info
    return _pad_entry_info(pad)


def _pad_exact_bbox(p):
    """Exact world-space bbox for a pad including custom-pad polygon primitives
    and plated drill/slot capsules (Codex R1 P1 #6 & Wave 10D Blocker #4)."""
    from kicad_parser import pad_is_plated_through, pad_drill_capsule
    r = max(getattr(p, 'size_x', 0.0) or 0.0, getattr(p, 'size_y', 0.0) or 0.0) * 0.75 + 0.1
    px = getattr(p, 'global_x', getattr(p, 'x', 0.0))
    py = getattr(p, 'global_y', getattr(p, 'y', 0.0))
    x0, y0, x1, y1 = px - r, py - r, px + r, py + r
    polys = getattr(p, 'polygons', None)
    if polys:
        for poly in polys:
            for pt in poly:
                if pt[0] < x0: x0 = pt[0]
                if pt[0] > x1: x1 = pt[0]
                if pt[1] < y0: y0 = pt[1]
                if pt[1] > y1: y1 = pt[1]
    if getattr(p, 'trapezoid_layer_specs', None) or getattr(p, 'trapezoid_polygons', None):
        from kicad_parser import pad_copper_polygons as _peb_pcp
        for poly in (_peb_pcp(p) or ()):
            for pt in poly:
                if pt[0] < x0: x0 = pt[0]
                if pt[0] > x1: x1 = pt[0]
                if pt[1] < y0: y0 = pt[1]
                if pt[1] > y1: y1 = pt[1]
    if pad_is_plated_through(p):
        dp1, dp2, dr = pad_drill_capsule(p)
        if dr > 0.0:
            cx0 = min(dp1[0], dp2[0]) - dr - 0.05
            cx1 = max(dp1[0], dp2[0]) + dr + 0.05
            cy0 = min(dp1[1], dp2[1]) - dr - 0.05
            cy1 = max(dp1[1], dp2[1]) + dr + 0.05
            if cx0 < x0: x0 = cx0
            if cx1 > x1: x1 = cx1
            if cy0 < y0: y0 = cy0
            if cy1 > y1: y1 = cy1
    return x0, y0, x1, y1


def _close_bend_pairs_fast(_p_loc, _jw_loc, _hypot=math.hypot, _atan2=math.atan2, _deg=math.degrees):
    _m_loc = len(_p_loc)
    if _m_loc < 4:
        return 0
    _cp = 0
    _acc_l = 0.0
    _last_bp = -1e18
    _dx0 = _p_loc[1][0] - _p_loc[0][0]
    _dy0 = _p_loc[1][1] - _p_loc[0][1]
    _prev_l_loc = _hypot(_dx0, _dy0)
    _prev_a_loc = _deg(_atan2(_dy0, _dx0)) % 180.0
    for q in range(1, _m_loc - 1):
        _acc_l += _prev_l_loc
        _dxq = _p_loc[q + 1][0] - _p_loc[q][0]
        _dyq = _p_loc[q + 1][1] - _p_loc[q][1]
        _prev_l_loc = _hypot(_dxq, _dyq)
        _cur_a_loc = _deg(_atan2(_dyq, _dxq)) % 180.0
        _da_q = abs(_prev_a_loc - _cur_a_loc) % 180.0
        if _da_q > 90.0:
            _da_q = 180.0 - _da_q
        if _da_q > 2.0:
            if _acc_l - _last_bp <= _jw_loc:
                _cp += 1
            _last_bp = _acc_l
        _prev_a_loc = _cur_a_loc
    return _cp


def beautify_jog_consolidation(pcb_data, config=None, scope_net_ids=None,
                               skip_net_ids=None, readonly_seg_ids=None,
                               spatial_adapter=None, max_time_s=None,
                               conservative=False):
    import time as _bj_time
    _bj_deadline = (_bj_time.monotonic() + float(max_time_s)) if (max_time_s is not None and max_time_s > 0.0) else None
    _bj_timed_out = False
    if _bj_deadline is not None and _bj_time.monotonic() >= _bj_deadline:
        return [], []
    from pcb_modification import _seg_seg_min_dist as _bj_ss_d
    from check_drc import (point_to_pad_distance as _bj_pt_pad_d,
                           filled_graphic_shapes as _bj_fg_shapes)
    from geometry_utils import (via_copper_layers,
                                point_to_segment_distance as _bj_pt_seg_d,
                                segment_to_segment_closest_points as _bj_seg_closest)
    from kicad_parser import pad_is_plated_through as _bj_pad_th
    from net_queries import expand_pad_layers as _bj_expand_layers
    from clearance_batch import make_fast_exact_segment_clearance_checker
    from beautify import (_sense_net_ids, _same_net_segments_clean,
                          _seg_pad_edge_dist_exact, _pad_entry_info,
                          _resolve_beautify_tiers, _fg_degrades_foreign_shapes,
                          _sync_adapter_and_caches, _clamp_config_layer_floor)

    nom_clr, eff_clr, has_descended_clr, _nc_nom, _nc_eff, bec = _resolve_beautify_tiers(config)
    clr = nom_clr
    pcb_data._beautify_clr = nom_clr
    pcb_data._beautify_nc = _nc_nom


    removed = []
    added = []
    nets_changed = set()
    max_span = 20   # vertices: collapse multi-bump & micro-staircase clusters (up to 19 segs)

    bundle_guard_mm = getattr(config, 'bundle_guard_mm', None)
    _bj_cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )

    config = _clamp_config_layer_floor(config, nom_clr)
    _local_bj_adapter = False
    if spatial_adapter is None and len(getattr(pcb_data, 'segments', ())) >= 100:
        from clearance_batch import SpatialClearanceAdapter as _BJ_SCA
        _sa_bj = _BJ_SCA(
            pcb_data, net_clearances=_nc_nom, base_clearance=nom_clr,
            board_edge_clearance=bec,
            track_clearances=(getattr(config, 'track_clearances', None) or None) if config else None,
            config=config)
        if _sa_bj.available:
            spatial_adapter = _sa_bj
            _local_bj_adapter = True
    _sync_adapter_and_caches(pcb_data, spatial_adapter)

    _exact_clears_nom = make_fast_exact_segment_clearance_checker(
        pcb_data, clearance=nom_clr, net_clearances=_nc_nom,
        board_edge_clearance=bec, config=config,
        spatial_adapter=spatial_adapter)
    _mid_clr = (max(eff_clr, min(nom_clr, max(0.15, eff_clr * 1.5)))
                if (has_descended_clr and eff_clr < nom_clr - 1e-4) else nom_clr)
    _has_mid_clr = has_descended_clr and (_mid_clr < nom_clr - 1e-4)
    _exact_clears_eff_holder = [None, None]  # [0]=eff_clr, [1]=mid_clr
    _ec_memo = {}

    def _rebuild_checkers():
        nonlocal _exact_clears_nom
        _ec_memo.clear()
        _exact_clears_nom = make_fast_exact_segment_clearance_checker(
            pcb_data, clearance=nom_clr, net_clearances=_nc_nom,
            board_edge_clearance=bec, config=config,
            spatial_adapter=spatial_adapter)
        _exact_clears_eff_holder[0] = None
        _exact_clears_eff_holder[1] = None

    def _exact_clears(x1, y1, x2, y2, layer, nid, w_c, use_descended=False):
        key = (x1, y1, x2, y2, layer, nid, w_c, use_descended)
        hit = _ec_memo.get(key)
        if hit is not None:
            return hit
        if not use_descended:
            res = _exact_clears_nom(x1, y1, x2, y2, layer, nid, w_c)
        elif use_descended == 'mid':
            fn = _exact_clears_eff_holder[1]
            if fn is None:
                fn = make_fast_exact_segment_clearance_checker(
                    pcb_data, clearance=_mid_clr, net_clearances=_nc_eff,
                    board_edge_clearance=bec, config=config,
                    spatial_adapter=spatial_adapter)
                _exact_clears_eff_holder[1] = fn
            res = fn(x1, y1, x2, y2, layer, nid, w_c)
        else:
            fn = _exact_clears_eff_holder[0]
            if fn is None:
                fn = make_fast_exact_segment_clearance_checker(
                    pcb_data, clearance=eff_clr, net_clearances=_nc_eff,
                    board_edge_clearance=bec, config=config,
                    spatial_adapter=spatial_adapter)
                _exact_clears_eff_holder[0] = fn
            res = fn(x1, y1, x2, y2, layer, nid, w_c)
        if len(_ec_memo) >= 8192:
            _ec_memo.clear()
        _ec_memo[key] = res
        return res

    _unnetted_fg_by_layer = defaultdict(list)
    for _sh in _bj_fg_shapes(pcb_data):
        _unnetted_fg_by_layer[_sh.layer].append(_sh)

    _sense_nets = _sense_net_ids(pcb_data)
    _foreign_cache = {}

    by_net_layer = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            by_net_layer[(s.net_id, s.layer)].append(s)

    saved_pcb_segs = pcb_data.segments
    live_pcb_segs = list(saved_pcb_segs)
    _mutated_pcb = False

    def _live_splice_jog(rem_list, add_list):
        nonlocal live_pcb_segs, _mutated_pcb
        r_ids = {id(s) for s in rem_list}
        live_pcb_segs = [s for s in live_pcb_segs if id(s) not in r_ids]
        live_pcb_segs.extend(add_list)
        from pcb_modification import bump_copper_epoch as _bj_bump_ep
        pcb_data.segments = live_pcb_segs
        _mutated_pcb = True
        _bj_bump_ep(pcb_data)
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        _ec_memo.clear()
        if spatial_adapter is not None and spatial_adapter.available:
            spatial_adapter.apply_splice(rem_list, add_list)
        else:
            _rebuild_checkers()
        # Incrementally update foreign bundle grid for affected layers (avoids full rebuilds)
        aff_layers = {s.layer for s in rem_list} | {s.layer for s in add_list}
        for _al in aff_layers:
            _fc = _foreign_cache.get(_al)
            if _fc is not None:
                if not _foreign_index_splice(_fc[0], _fc[1], rem_list, add_list, _al):
                    _foreign_cache.pop(_al, None)

    _vias_by_net_all = defaultdict(list)
    for _v in pcb_data.vias:
        _vias_by_net_all[_v.net_id].append(_v)
    _live_segs_by_net = defaultdict(list)
    for _s in live_pcb_segs:
        _live_segs_by_net[_s.net_id].append(_s)
    _zones_by_net_all = defaultdict(list)
    for _z in getattr(pcb_data, 'zones', ()) or ():
        _zones_by_net_all[_z.net_id].append(_z)

    from pcb_modification import (_enter_trust_foreign_caches as _bj_enter_trust,
                                  _exit_trust_foreign_caches as _bj_exit_trust)
    _pad_entry_meta_cache = {}
    _bj_hypot = math.hypot
    _bj_atan2 = math.atan2
    _bj_deg = math.degrees

    def _get_pad_entry_meta(pad_obj):
        pid = id(pad_obj)
        m = _pad_entry_meta_cache.get(pid)
        if m is not None:
            return m
        if getattr(pad_obj, 'shape', '') == 'circle':
            m = (False, False, 0.0, 0.0)
        else:
            sx0 = getattr(pad_obj, 'size_x', 0.0) or 0.0
            sy0 = getattr(pad_obj, 'size_y', 0.0) or 0.0
            mn = min(sx0, sy0)
            mx = max(sx0, sy0)
            if mn > 0.0 and mx / mn < 1.2:
                m = (False, False, 0.0, 0.0)
            else:
                la, fn = _pad_entry_info(pad_obj)
                is_el = mn > 0.0 and mx / mn >= 1.2
                m = (True, is_el, la, fn)
        _pad_entry_meta_cache[pid] = m
        return m

    def _entry_class(pad_obj, poly_from_pad):
        """Classify pad exit matching quality/score.py (first leg >=min_leg_mm
        or longest leg): 'face' (<=30 deg from face normal), 'axial'
        (<=15 deg from long axis), or None."""
        eligible, _, la, fn = _get_pad_entry_meta(pad_obj)
        if not eligible:
            return None
        best_l = -1.0
        chosen_ed = None
        for qi in range(len(poly_from_pad) - 1):
            dxq = poly_from_pad[qi + 1][0] - poly_from_pad[qi][0]
            dyq = poly_from_pad[qi + 1][1] - poly_from_pad[qi][1]
            lq = _bj_hypot(dxq, dyq)
            if lq >= 0.30:
                chosen_ed = _bj_deg(_bj_atan2(dyq, dxq)) % 180.0
                break
            if lq > best_l and lq > 1e-6:
                best_l = lq
                chosen_ed = _bj_deg(_bj_atan2(dyq, dxq)) % 180.0
        if chosen_ed is None:
            return None
        if _angle_between(chosen_ed, fn) <= 30.0:
            return 'face'
        if _angle_between(chosen_ed, la) <= 15.0:
            return 'axial'
        return None

    def _entry_preserved(pad_obj, req_cls, poly_from_pad):
        cur_cls = _entry_class(pad_obj, poly_from_pad)
        if req_cls == 'face':
            return cur_cls == 'face'
        if req_cls == 'axial':
            return cur_cls in ('axial', 'face')
        return True

    def _is_elongated_pad(_po):
        return _get_pad_entry_meta(_po)[1]

    _bj_trust_tok = _bj_enter_trust(pcb_data)
    try:
      for (nid, layer), segs in by_net_layer.items():
        if _bj_deadline is not None and _bj_time.monotonic() >= _bj_deadline:
            _bj_timed_out = True
            break
        if (skip_net_ids and nid in skip_net_ids) or nid in _sense_nets:
            continue
        modifiable_segs = [s for s in segs if not _is_protected_seg(s, readonly_seg_ids)]
        if len(modifiable_segs) < 2:
            continue
        protected_pts = set()
        for s in segs:
            if _is_protected_seg(s, readonly_seg_ids):
                protected_pts.add((round(s.start_x, 3), round(s.start_y, 3)))
                protected_pts.add((round(s.end_x, 3), round(s.end_y, 3)))
        widths_all = [s.width for s in modifiable_segs if s.width > 0]
        w = max(widths_all) if widths_all else 0.25
        net_segs_all = list(_live_segs_by_net.get(nid, ()))
        orig_layer_ids = {id(s) for s in segs}
        vias = _vias_by_net_all.get(nid, [])
        pads = pcb_data.pads_by_net.get(nid, [])

        via_pts = {(round(v.x, 3), round(v.y, 3)) for v in vias}
        pad_pts = {(round(getattr(p, 'global_x', getattr(p, 'x', 0)), 3),
                    round(getattr(p, 'global_y', getattr(p, 'y', 0)), 3)) for p in pads}
        vias_on_layer = [
            (_v, (getattr(_v, 'size', 0.6) or 0.6) / 2.0)
            for _v in vias if layer in via_copper_layers(_v, _bj_cu_layers)
        ]
        pads_on_layer_bb = [
            (_p, _pad_exact_bbox(_p)) for _p in pads
            if getattr(_p, 'pad_type', '') != 'np_thru_hole'
            and (_bj_pad_th(_p) or layer in _bj_expand_layers(getattr(_p, 'layers', None) or (), _bj_cu_layers))
        ]
        _vp_inv = 0.5  # 2.0mm spatial buckets; built ONCE per (nid, layer) across all 3 passes
        _vp_floor = math.floor
        _vp_isf = math.isfinite
        _v_grid = None
        _v_large = ()
        if len(vias_on_layer) > 16:
            _v_grid = {}
            _v_large = []
            for _vi, (_v, _vr) in enumerate(vias_on_layer):
                _vrec = (_vi, _v, _vr)
                if not (_vp_isf(_v.x) and _vp_isf(_v.y) and _vp_isf(_vr)) or _vr < 0.0:
                    _v_large.append(_vrec)
                    continue
                _vgx0 = int(_vp_floor((_v.x - _vr) * _vp_inv))
                _vgx1 = int(_vp_floor((_v.x + _vr) * _vp_inv))
                _vgy0 = int(_vp_floor((_v.y - _vr) * _vp_inv))
                _vgy1 = int(_vp_floor((_v.y + _vr) * _vp_inv))
                if _vgx0 > _vgx1 or _vgy0 > _vgy1 or (_vgx1 - _vgx0 + 1) * (_vgy1 - _vgy0 + 1) > 32:
                    _v_large.append(_vrec)
                else:
                    for _gx in range(_vgx0, _vgx1 + 1):
                        for _gy in range(_vgy0, _vgy1 + 1):
                            _vb = _v_grid.get((_gx, _gy))
                            if _vb is None:
                                _v_grid[(_gx, _gy)] = [_vrec]
                            else:
                                _vb.append(_vrec)
        _p_grid = None
        _p_large = ()
        if len(pads_on_layer_bb) > 16:
            _p_grid = {}
            _p_large = []
            for _pi, (_p, _pbb) in enumerate(pads_on_layer_bb):
                _prec = (_pi, _p, _pbb)
                if (not (_vp_isf(_pbb[0]) and _vp_isf(_pbb[1]) and _vp_isf(_pbb[2]) and _vp_isf(_pbb[3]))
                        or _pbb[0] > _pbb[2] or _pbb[1] > _pbb[3]):
                    _p_large.append(_prec)
                    continue
                _pgx0 = int(_vp_floor(_pbb[0] * _vp_inv))
                _pgx1 = int(_vp_floor(_pbb[2] * _vp_inv))
                _pgy0 = int(_vp_floor(_pbb[1] * _vp_inv))
                _pgy1 = int(_vp_floor(_pbb[3] * _vp_inv))
                if _pgx0 > _pgx1 or _pgy0 > _pgy1 or (_pgx1 - _pgx0 + 1) * (_pgy1 - _pgy0 + 1) > 32:
                    _p_large.append(_prec)
                else:
                    for _gx in range(_pgx0, _pgx1 + 1):
                        for _gy in range(_pgy0, _pgy1 + 1):
                            _pb = _p_grid.get((_gx, _gy))
                            if _pb is None:
                                _p_grid[(_gx, _gy)] = [_prec]
                            else:
                                _pb.append(_prec)

        def _query_p_grid(_qx0, _qy0, _qx1, _qy1):
            if _p_grid is None or not (_vp_isf(_qx0) and _vp_isf(_qy0) and _vp_isf(_qx1) and _vp_isf(_qy1)) or _qx0 > _qx1 or _qy0 > _qy1:
                return pads_on_layer_bb
            _gx0 = int(_vp_floor(_qx0 * _vp_inv))
            _gx1 = int(_vp_floor(_qx1 * _vp_inv))
            _gy0 = int(_vp_floor(_qy0 * _vp_inv))
            _gy1 = int(_vp_floor(_qy1 * _vp_inv))
            if (_gx1 - _gx0 + 1) * (_gy1 - _gy0 + 1) > len(pads_on_layer_bb):
                return pads_on_layer_bb
            _seen = set()
            _hits = []
            for _gx in range(_gx0, _gx1 + 1):
                for _gy in range(_gy0, _gy1 + 1):
                    _pb = _p_grid.get((_gx, _gy))
                    if not _pb:
                        continue
                    for _prec in _pb:
                        _pi = _prec[0]
                        if _pi not in _seen:
                            _seen.add(_pi)
                            _hits.append(_prec)
            for _prec in _p_large:
                _pi = _prec[0]
                if _pi not in _seen:
                    _seen.add(_pi)
                    _hits.append(_prec)
            if len(_hits) > 1:
                _hits.sort()
            return [(_prec[1], _prec[2]) for _prec in _hits]

        if bundle_guard_mm is None:
            bg = max((w + eff_clr) * 2.0, 0.5)
        else:
            bg = bundle_guard_mm
        if layer not in _foreign_cache:
            _foreign_cache[layer] = _build_foreign_index(pcb_data, layer)
        fgrid, fcell = _foreign_cache[layer]
        _ncf_memo = {}

        cur_mod = list(modifiable_segs)
        prot_segs = [s for s in segs if _is_protected_seg(s, readonly_seg_ids)]
        any_pass_changed = False
        _edit_log = []

        _prev_dirty_bbs = None
        for _pass_idx in range(3):
            cur_layer_all = prot_segs + cur_mod
            inc = defaultdict(int)
            cur_layer_bb = []
            _has_neg_w = False
            for s in cur_layer_all:
                sx, sy, ex, ey = s.start_x, s.start_y, s.end_x, s.end_y
                inc[(round(sx, 3), round(sy, 3))] += 1
                inc[(round(ex, 3), round(ey, 3))] += 1
                _shw = (s.width or w) * 0.5
                if _shw < 0.0:
                    _has_neg_w = True
                cur_layer_bb.append((
                    s, id(s),
                    sx if sx < ex else ex,
                    sy if sy < ey else ey,
                    ex if sx < ex else sx,
                    ey if sy < ey else sy,
                    _shw,
                ))
            branch_pts = {k for k, v in inc.items() if v > 2}
            all_blocked_pts = via_pts | pad_pts | branch_pts | protected_pts

            _cl_inv = 0.5
            _cl_grid = {}
            _cl_large = []
            _cl_floor = math.floor
            for _rec in cur_layer_bb:
                _rhw = _rec[6]
                _gx0 = int(_cl_floor((_rec[2] - _rhw) * _cl_inv))
                _gx1 = int(_cl_floor((_rec[4] + _rhw) * _cl_inv))
                _gy0 = int(_cl_floor((_rec[3] - _rhw) * _cl_inv))
                _gy1 = int(_cl_floor((_rec[5] + _rhw) * _cl_inv))
                if (_gx1 - _gx0 + 1) * (_gy1 - _gy0 + 1) > 48:
                    _cl_large.append(_rec)
                else:
                    for _gx in range(_gx0, _gx1 + 1):
                        for _gy in range(_gy0, _gy1 + 1):
                            _b = _cl_grid.get((_gx, _gy))
                            if _b is None:
                                _cl_grid[(_gx, _gy)] = [_rec]
                            else:
                                _b.append(_rec)

            pass_rem_ids = set()
            pass_added = []
            pass_added_bb = []
            _cur_dirty_bbs = []
            _pass_ep_pad_d = {}
            _pass_seg_pad_d = {}
            _pass_seg_closest = {}
            _pass_pt_seg_d = {}
            _max_lyr_w = (max((_r[6] * 2.0 for _r in cur_layer_bb), default=w)
                          if _prev_dirty_bbs is not None else w)

            for poly, chain_segs in _chain_segments(cur_mod):
                n = len(poly)
                if n < 3:
                    continue
                if _prev_dirty_bbs is not None:
                    # Skip chains far from every edit made in the previous pass
                    c_xs = [p[0] for p in poly]
                    c_ys = [p[1] for p in poly]
                    _max_ch_w = max((s.width or w for s in chain_segs), default=w)
                    _dirty_halo = 2.6 + _max_ch_w + _max_lyr_w
                    cx0, cx1 = min(c_xs) - _dirty_halo, max(c_xs) + _dirty_halo
                    cy0, cy1 = min(c_ys) - _dirty_halo, max(c_ys) + _dirty_halo
                    if not any(cx1 >= dx0 and cx0 <= dx1 and cy1 >= dy0 and cy0 <= dy1
                               for dx0, dy0, dx1, dy1 in _prev_dirty_bbs):
                        continue

                # Precompute per-chain prefix sums and next blocked vertex in O(n)
                next_blk = [n - 1] * n
                nxt = n - 1
                for k in range(n - 2, 0, -1):
                    if (round(poly[k][0], 3), round(poly[k][1], 3)) in all_blocked_pts:
                        nxt = k
                    next_blk[k - 1] = nxt

                seg_dxs = [poly[e + 1][0] - poly[e][0] for e in range(n - 1)]
                seg_dys = [poly[e + 1][1] - poly[e][1] for e in range(n - 1)]
                seg_ls = [math.hypot(seg_dxs[e], seg_dys[e]) for e in range(n - 1)]
                seg_angs = [math.degrees(math.atan2(seg_dys[e], seg_dxs[e])) % 180.0 for e in range(n - 1)]
                cum_len = [0.0] * n
                cum_off = [0] * n
                for e in range(n - 1):
                    cum_len[e + 1] = cum_len[e] + seg_ls[e]
                    off_e = 0
                    if seg_ls[e] >= 1e-6:
                        a45 = seg_angs[e] % 45.0
                        if (a45 if a45 < 45.0 - a45 else 45.0 - a45) > 1.0:
                            off_e = 1
                    cum_off[e + 1] = cum_off[e] + off_e
                cum_bends = [0] * n
                cum_hooks = [0] * n
                cum_off_turn = [0] * n
                for k in range(1, n - 1):
                    da = abs(seg_angs[k - 1] - seg_angs[k]) % 180.0
                    if da > 90.0:
                        da = 180.0 - da
                    cum_bends[k] = cum_bends[k - 1] + (1 if da > 2.0 else 0)
                    _off_t = 0
                    if seg_ls[k - 1] > 1e-6 and seg_ls[k] > 1e-6:
                        _rt = da % 45.0
                        if (_rt if _rt < 45.0 - _rt else 45.0 - _rt) > 1.0:
                            _off_t = 1
                    cum_off_turn[k] = cum_off_turn[k - 1] + _off_t
                    hk = 0
                    if seg_ls[k - 1] > 1e-6 and seg_ls[k] > 1e-6:
                        if (seg_dxs[k - 1] * seg_dxs[k] + seg_dys[k - 1] * seg_dys[k]) / (seg_ls[k - 1] * seg_ls[k]) < -0.10:
                            hk = 1
                    cum_hooks[k] = cum_hooks[k - 1] + hk

                # Wave 46: Precompute per-chain segment metadata ONCE instead of per (i, j)
                chain_seg_ws = [s.width if s.width > 0 else w for s in chain_segs]
                chain_seg_ls = [math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) for s in chain_segs]
                chain_seg_ids = [id(s) for s in chain_segs]
                chain_seg_bbs = [
                    (_rs,
                     _rs.start_x if _rs.start_x < _rs.end_x else _rs.end_x,
                     _rs.start_y if _rs.start_y < _rs.end_y else _rs.end_y,
                     _rs.end_x if _rs.start_x < _rs.end_x else _rs.start_x,
                     _rs.end_y if _rs.start_y < _rs.end_y else _rs.start_y,
                     (_rs.width or w) * 0.5)
                    for _rs in chain_segs
                ]

                i = 0
                while i < n - 2:
                    best_j = None
                    best_new = None
                    j_max = min(n - 1, i + max_span, next_blk[i])
                    if j_max <= i + 1:
                        i += 1
                        continue
                    _ep_i = poly[i]
                    _bnd_i_orig = 0; _bnd_i_off = 0; _bnd_i_hook = False
                    if i > 0 and seg_ls[i - 1] > 1e-6 and seg_ls[i] > 1e-6:
                        _dai = abs(seg_angs[i - 1] - seg_angs[i]) % 180.0
                        if _dai > 90.0: _dai = 180.0 - _dai
                        if _dai > 2.0: _bnd_i_orig = 1
                        _rti = _dai % 45.0
                        if (_rti if _rti < 45.0 - _rti else 45.0 - _rti) > 1.0:
                            _bnd_i_off = 1
                        if (seg_dxs[i - 1] * seg_dxs[i] + seg_dys[i - 1] * seg_dys[i]) / (seg_ls[i - 1] * seg_ls[i]) < -0.10:
                            _bnd_i_hook = True
                    _head_before_i = poly[:i] if i > 0 else []
                    _i_spatial_ready = False
                    _i_kept_bb = None
                    _i_vias = None
                    _i_pads = None
                    for j in range(j_max, i + 1, -1):
                        cur_bends = cum_bends[j - 1] - cum_bends[i]
                        _ep_j = poly[j]
                        min_bends = _minimal_bends(_ep_i, _ep_j)
                        _bnd_j_orig = 0; _bnd_j_off = 0; _bnd_j_hook = False
                        if j < n - 1 and seg_ls[j - 1] > 1e-6 and seg_ls[j] > 1e-6:
                            _daj = abs(seg_angs[j - 1] - seg_angs[j]) % 180.0
                            if _daj > 90.0: _daj = 180.0 - _daj
                            if _daj > 2.0: _bnd_j_orig = 1
                            _rtj = _daj % 45.0
                            if (_rtj if _rtj < 45.0 - _rtj else 45.0 - _rtj) > 1.0:
                                _bnd_j_off = 1
                            if (seg_dxs[j - 1] * seg_dxs[j] + seg_dys[j - 1] * seg_dys[j]) / (seg_ls[j - 1] * seg_ls[j]) < -0.10:
                                _bnd_j_hook = True
                        orig_eff_bends = cur_bends + _bnd_i_orig + _bnd_j_orig
                        orig_off_turns = (cum_off_turn[j - 1] - cum_off_turn[i]) + _bnd_i_off + _bnd_j_off
                        has_off_ang = (cum_off[j] > cum_off[i]) or (orig_off_turns > 0)
                        orig_has_hook = (cum_hooks[j - 1] > cum_hooks[i]) or _bnd_i_hook or _bnd_j_hook
                        if (orig_eff_bends <= min_bends
                                and not orig_has_hook
                                and not (has_off_ang and (j - i) >= 2)):
                            continue

                        span_poly = poly[i:j + 1]
                        span_segs = chain_segs[i:j]
                        orig_len = cum_len[j] - cum_len[i]

                        # Mixed-width protection (Codex R1 P1 #7): NEVER narrow a wide trunk
                        # (> 0.50 mm of wider copper) down to a narrow collar width.
                        span_ws = chain_seg_ws[i:j]
                        w_max = max(span_ws)
                        w_min = min(span_ws)
                        _is_mixed_w_sp = abs(w_max - w_min) > 1e-6
                        if _is_mixed_w_sp:
                            _uniq_ws_sp = []
                            for _sw in span_ws:
                                if not any(abs(_sw - _uw) <= 1e-6 for _uw in _uniq_ws_sp):
                                    _uniq_ws_sp.append(_sw)
                            if len(_uniq_ws_sp) > 2:
                                continue
                        # Never emit uniform w_min without narrow-budget enforcement (Codex Blocker #9)
                        w_cands = [w_max]

                        span_rem_ids = set(chain_seg_ids[i:j])
                        _s_x0 = _s_x1 = span_poly[0][0]
                        _s_y0 = _s_y1 = span_poly[0][1]
                        for _px, _py in span_poly[1:]:
                            if _px < _s_x0:
                                _s_x0 = _px
                            elif _px > _s_x1:
                                _s_x1 = _px
                            if _py < _s_y0:
                                _s_y0 = _py
                            elif _py > _s_y1:
                                _s_y1 = _py
                        _chord_len = math.hypot(_ep_j[0] - _ep_i[0], _ep_j[1] - _ep_i[1])
                        if cur_bends >= 3 or orig_has_hook:
                            max_dev = max(0.55, min(1.80, 0.50 * _chord_len))
                        else:
                            max_dev = max(0.45, min(1.25, 0.45 * _chord_len))
                        _mdev_bb = max_dev + w_max + 0.5
                        _bb_x0, _bb_x1 = _s_x0 - _mdev_bb, _s_x1 + _mdev_bb
                        _bb_y0, _bb_y1 = _s_y0 - _mdev_bb, _s_y1 + _mdev_bb

                        # Wave 46: Query _cl_grid / _v_grid / _p_grid lazily ONCE per `i`
                        # over the exact union superset bbox of poly[i:j_max+1] + (1.80 + max_w_i + 0.5),
                        # then filter the small candidate lists per `j`.
                        if not _i_spatial_ready:
                            _i_spatial_ready = True
                            _i_x0 = _i_x1 = poly[i][0]
                            _i_y0 = _i_y1 = poly[i][1]
                            for _px, _py in poly[i + 1:j_max + 1]:
                                if _px < _i_x0: _i_x0 = _px
                                elif _px > _i_x1: _i_x1 = _px
                                if _py < _i_y0: _i_y0 = _py
                                elif _py > _i_y1: _i_y1 = _py
                            _i_wmax = max(chain_seg_ws[i:j_max])
                            _i_pad_bb = 1.80 + _i_wmax + 0.5 + 1e-6
                            _ib_x0, _ib_x1 = _i_x0 - _i_pad_bb, _i_x1 + _i_pad_bb
                            _ib_y0, _ib_y1 = _i_y0 - _i_pad_bb, _i_y1 + _i_pad_bb
                            if (not _has_neg_w and _vp_isf(_ib_x0) and _vp_isf(_ib_x1)
                                    and _vp_isf(_ib_y0) and _vp_isf(_ib_y1)):
                                _igx0 = int(_cl_floor(_ib_x0 * _cl_inv))
                                _igx1 = int(_cl_floor(_ib_x1 * _cl_inv))
                                _igy0 = int(_cl_floor(_ib_y0 * _cl_inv))
                                _igy1 = int(_cl_floor(_ib_y1 * _cl_inv))
                                _ncells_i = (_igx1 - _igx0 + 1) * (_igy1 - _igy0 + 1)
                                _i_kept_bb = []
                                if _ncells_i > len(cur_layer_bb):
                                    for _rec in cur_layer_bb:
                                        if _rec[1] in pass_rem_ids:
                                            continue
                                        _rhw = _rec[6]
                                        if (_rec[4] + _rhw >= _ib_x0 and _rec[2] - _rhw <= _ib_x1
                                                and _rec[5] + _rhw >= _ib_y0 and _rec[3] - _rhw <= _ib_y1):
                                            _i_kept_bb.append(_rec)
                                else:
                                    _seen_ki = set()
                                    for _gx in range(_igx0, _igx1 + 1):
                                        for _gy in range(_igy0, _igy1 + 1):
                                            _kb = _cl_grid.get((_gx, _gy))
                                            if not _kb:
                                                continue
                                            for _rec in _kb:
                                                _sid = _rec[1]
                                                if _sid in _seen_ki or _sid in pass_rem_ids:
                                                    continue
                                                _seen_ki.add(_sid)
                                                _rhw = _rec[6]
                                                if (_rec[4] + _rhw >= _ib_x0 and _rec[2] - _rhw <= _ib_x1
                                                        and _rec[5] + _rhw >= _ib_y0 and _rec[3] - _rhw <= _ib_y1):
                                                    _i_kept_bb.append(_rec)
                                    for _rec in _cl_large:
                                        _sid = _rec[1]
                                        if _sid in _seen_ki or _sid in pass_rem_ids:
                                            continue
                                        _rhw = _rec[6]
                                        if (_rec[4] + _rhw >= _ib_x0 and _rec[2] - _rhw <= _ib_x1
                                                and _rec[5] + _rhw >= _ib_y0 and _rec[3] - _rhw <= _ib_y1):
                                            _i_kept_bb.append(_rec)
                                for _rec in pass_added_bb:
                                    _rhw = _rec[6]
                                    if (_rec[4] + _rhw >= _ib_x0 and _rec[2] - _rhw <= _ib_x1
                                            and _rec[5] + _rhw >= _ib_y0 and _rec[3] - _rhw <= _ib_y1):
                                        _i_kept_bb.append(_rec)

                                if not vias_on_layer:
                                    _i_vias = ()
                                elif _v_grid is not None and _ncells_i <= len(vias_on_layer):
                                    _seen_vi = set()
                                    _vh_i = []
                                    for _gx in range(_igx0, _igx1 + 1):
                                        for _gy in range(_igy0, _igy1 + 1):
                                            _vb = _v_grid.get((_gx, _gy))
                                            if not _vb:
                                                continue
                                            for _vrec in _vb:
                                                _vi = _vrec[0]
                                                if _vi not in _seen_vi:
                                                    _seen_vi.add(_vi)
                                                    _v_o, _vr_o = _vrec[1], _vrec[2]
                                                    if not (_v_o.x + _vr_o < _ib_x0 or _v_o.x - _vr_o > _ib_x1
                                                            or _v_o.y + _vr_o < _ib_y0 or _v_o.y - _vr_o > _ib_y1):
                                                        _vh_i.append(_vrec)
                                    for _vrec in _v_large:
                                        _vi = _vrec[0]
                                        if _vi not in _seen_vi:
                                            _seen_vi.add(_vi)
                                            _v_o, _vr_o = _vrec[1], _vrec[2]
                                            if not (_v_o.x + _vr_o < _ib_x0 or _v_o.x - _vr_o > _ib_x1
                                                    or _v_o.y + _vr_o < _ib_y0 or _v_o.y - _vr_o > _ib_y1):
                                                _vh_i.append(_vrec)
                                    if len(_vh_i) > 1:
                                        _vh_i.sort()
                                    _i_vias = [(_vrec[1], _vrec[2]) for _vrec in _vh_i]
                                else:
                                    _i_vias = [
                                        (_v_o, _vr_o) for _v_o, _vr_o in vias_on_layer
                                        if not (_v_o.x + _vr_o < _ib_x0 or _v_o.x - _vr_o > _ib_x1
                                                or _v_o.y + _vr_o < _ib_y0 or _v_o.y - _vr_o > _ib_y1)
                                    ]

                                if not pads_on_layer_bb:
                                    _i_pads = ()
                                else:
                                    _i_pads = [
                                        (_p_o, _pbb_o) for _p_o, _pbb_o in _query_p_grid(_ib_x0, _ib_y0, _ib_x1, _ib_y1)
                                        if not (_pbb_o[2] < _ib_x0 or _pbb_o[0] > _ib_x1
                                                or _pbb_o[3] < _ib_y0 or _pbb_o[1] > _ib_y1)
                                    ]

                        kept_same_layer = None
                        kept_same_layer_bb = []
                        if _i_kept_bb is not None and (_vp_isf(_bb_x0) and _vp_isf(_bb_x1) and _vp_isf(_bb_y0) and _vp_isf(_bb_y1)):
                            for _rec in _i_kept_bb:
                                if _rec[1] in span_rem_ids:
                                    continue
                                _rhw = _rec[6]
                                if (_rec[4] + _rhw >= _bb_x0 and _rec[2] - _rhw <= _bb_x1
                                        and _rec[5] + _rhw >= _bb_y0 and _rec[3] - _rhw <= _bb_y1):
                                    kept_same_layer_bb.append(_rec)
                            _v_iter = _i_vias
                            _p_iter = _i_pads
                        else:
                            for _rec in cur_layer_bb:
                                _sid = _rec[1]
                                if _sid in pass_rem_ids or _sid in span_rem_ids:
                                    continue
                                _rhw = _rec[6]
                                if (_rec[4] + _rhw >= _bb_x0 and _rec[2] - _rhw <= _bb_x1
                                        and _rec[5] + _rhw >= _bb_y0 and _rec[3] - _rhw <= _bb_y1):
                                    kept_same_layer_bb.append(_rec)
                            for _rec in pass_added_bb:
                                _rhw = _rec[6]
                                if (_rec[4] + _rhw >= _bb_x0 and _rec[2] - _rhw <= _bb_x1
                                        and _rec[5] + _rhw >= _bb_y0 and _rec[3] - _rhw <= _bb_y1):
                                    kept_same_layer_bb.append(_rec)
                            _v_iter = vias_on_layer
                            _p_iter = _query_p_grid(_bb_x0, _bb_y0, _bb_x1, _bb_y1)

                        _span_seg_bbs = chain_seg_bbs[i:j]
                        _span_seg_ids = chain_seg_ids[i:j]
                        _span_last_idx = j - i - 1
                        _w0_h = _span_seg_bbs[0][5]
                        _wN_h = _span_seg_bbs[_span_last_idx][5]
                        _span_blocked = False
                        _layer_vias = []
                        _ei_x, _ei_y = _ep_i[0], _ep_i[1]
                        _ej_x, _ej_y = _ep_j[0], _ep_j[1]
                        for _v, _vr in _v_iter:
                            _vx, _vy = _v.x, _v.y
                            if _vx + _vr < _bb_x0 or _vx - _vr > _bb_x1 or _vy + _vr < _bb_y0 or _vy - _vr > _bb_y1:
                                continue
                            _at_i = math.hypot(_vx - _ei_x, _vy - _ei_y) <= _vr + _w0_h - 1e-4
                            _at_j = math.hypot(_vx - _ej_x, _vy - _ej_y) <= _vr + _wN_h - 1e-4
                            _layer_vias.append((_v, _vr, _at_i, _at_j))
                            for _idx_r, (_rs, _rx0, _ry0, _rx1, _ry1, _rwh) in enumerate(_span_seg_bbs):
                                if (_at_i and _idx_r == 0) or (_at_j and _idx_r == _span_last_idx):
                                    continue
                                _vlim = _vr + _rwh + 0.025
                                # Codex H1: outward-rounded AABB cushion prevents 1-ULP false rejection
                                # (e.g. 0.516 - 0.375 = 0.14100000000000001 > 0.141 while exact dist == 0.375).
                                _vpad = _vlim + 1e-9 + (abs(_vx) + abs(_vy) + abs(_vlim)) * 1e-12
                                if _vx + _vpad < _rx0 or _vx - _vpad > _rx1 or _vy + _vpad < _ry0 or _vy - _vpad > _ry1:
                                    continue
                                if _bj_pt_seg_d(_vx, _vy, _rs.start_x, _rs.start_y, _rs.end_x, _rs.end_y) <= _vlim:
                                    _span_blocked = True
                                    break
                            if _span_blocked:
                                break
                        if _span_blocked:
                            continue

                        _layer_pads = []
                        _mid_pads = []
                        _term_pad_rehit = False
                        _term_rehit_pads = []
                        _ep_i_seg = None
                        _ep_j_seg = None
                        _w_i_lim = _w0_h + 1e-4
                        _w_j_lim = _wN_h + 1e-4
                        for _p, (_px0, _py0, _px1, _py1) in _p_iter:
                            if _px1 < _bb_x0 or _px0 > _bb_x1 or _py1 < _bb_y0 or _py0 > _bb_y1:
                                continue
                            _pid = id(_p)
                            if (_px0 - _w_i_lim <= _ei_x <= _px1 + _w_i_lim
                                    and _py0 - _w_i_lim <= _ei_y <= _py1 + _w_i_lim):
                                _ek_i = (_ei_x, _ei_y, _pid)
                                _d_ei = _pass_ep_pad_d.get(_ek_i)
                                if _d_ei is None:
                                    if _ep_i_seg is None:
                                        _ep_i_seg = Segment(start_x=_ei_x, start_y=_ei_y, end_x=_ei_x, end_y=_ei_y, width=0.0, layer=layer, net_id=nid)
                                    _d_ei = _seg_pad_edge_dist_exact(_ep_i_seg, _p, copper_layers=_bj_cu_layers)
                                    _pass_ep_pad_d[_ek_i] = _d_ei
                                _at_i = _d_ei <= _w_i_lim
                            else:
                                _at_i = False
                            if (_px0 - _w_j_lim <= _ej_x <= _px1 + _w_j_lim
                                    and _py0 - _w_j_lim <= _ej_y <= _py1 + _w_j_lim):
                                _ek_j = (_ej_x, _ej_y, _pid)
                                _d_ej = _pass_ep_pad_d.get(_ek_j)
                                if _d_ej is None:
                                    if _ep_j_seg is None:
                                        _ep_j_seg = Segment(start_x=_ej_x, start_y=_ej_y, end_x=_ej_x, end_y=_ej_y, width=0.0, layer=layer, net_id=nid)
                                    _d_ej = _seg_pad_edge_dist_exact(_ep_j_seg, _p, copper_layers=_bj_cu_layers)
                                    _pass_ep_pad_d[_ek_j] = _d_ej
                                _at_j = _d_ej <= _w_j_lim
                            else:
                                _at_j = False
                            _hit_mid = False
                            _phys_mid = False
                            for _idx_r, (_rs, _rx0, _ry0, _rx1, _ry1, _rwh) in enumerate(_span_seg_bbs):
                                if (_at_i and _idx_r == 0) or (_at_j and _idx_r == _span_last_idx):
                                    continue
                                _rs_lim = _rwh + 0.025
                                if _rx1 + _rs_lim < _px0 or _rx0 - _rs_lim > _px1 or _ry1 + _rs_lim < _py0 or _ry0 - _rs_lim > _py1:
                                    continue
                                _sk_rp = (_span_seg_ids[_idx_r], _pid)
                                _d_rp = _pass_seg_pad_d.get(_sk_rp)
                                if _d_rp is None:
                                    _d_rp = _seg_pad_edge_dist_exact(_rs, _p, copper_layers=_bj_cu_layers)
                                    _pass_seg_pad_d[_sk_rp] = _d_rp
                                if _d_rp <= _rs_lim:
                                    _hit_mid = True
                                    if _d_rp <= _rwh + 1e-4:
                                        _phys_mid = True
                            if _hit_mid:
                                if _at_i or _at_j:
                                    _term_pad_rehit = True
                                    _term_rehit_pads.append((_p, _at_i, _at_j))
                                    _layer_pads.append((_p, _at_i, _at_j, _px0, _py0, _px1, _py1))
                                elif _phys_mid:
                                    _mid_pads.append(_p)
                                else:
                                    _span_blocked = True
                                    break
                            else:
                                _layer_pads.append((_p, _at_i, _at_j, _px0, _py0, _px1, _py1))
                        if _span_blocked:
                            continue

                        def _is_entry_terminal_i(_p):
                            if i > 0:
                                _d_cur = math.hypot(_ep_i[0] - _p.global_x, _ep_i[1] - _p.global_y)
                                _d_out = math.hypot(poly[i - 1][0] - _p.global_x, poly[i - 1][1] - _p.global_y)
                                if _d_out + 0.05 < _d_cur:
                                    return False
                            return True

                        def _is_entry_terminal_j(_p):
                            if j < n - 1:
                                _d_cur = math.hypot(_ep_j[0] - _p.global_x, _ep_j[1] - _p.global_y)
                                _d_out = math.hypot(poly[j + 1][0] - _p.global_x, poly[j + 1][1] - _p.global_y)
                                if _d_out + 0.05 < _d_cur:
                                    return False
                            return True

                        _tail_after_j = poly[j + 1:] if j < n - 1 else []
                        _good_pad_i = []
                        _seen_gpi = set()
                        _rehit_pad_ids = {id(_rp) for (_rp, _, _) in _term_rehit_pads}
                        _term_rehit_hard_block = False
                        for (_rp, _rat_i, _rat_j) in _term_rehit_pads:
                            _rsx = getattr(_rp, 'size_x', 0.0) or 0.0
                            _rsy = getattr(_rp, 'size_y', 0.0) or 0.0
                            if (getattr(_rp, 'shape', '') != 'circle'
                                    and min(_rsx, _rsy) > 0.0
                                    and max(_rsx, _rsy) / min(_rsx, _rsy) >= 1.2):
                                _term_rehit_hard_block = True
                                break
                            if _layer_vias:
                                for (_rv, _rvr, _rv_i, _rv_j) in _layer_vias:
                                    if (_rat_i and _rv_i) or (_rat_j and _rv_j):
                                        _term_rehit_hard_block = True
                                        break
                            if _term_rehit_hard_block:
                                break
                        for (_p, _at_i, _at_j, _px0, _py0, _px1, _py1) in _layer_pads:
                            if _at_i and (_is_entry_terminal_i(_p) or ((not conservative) and id(_p) in _rehit_pad_ids)):
                                _ec = _entry_class(_p, span_poly + _tail_after_j)
                                if _ec is not None:
                                    _good_pad_i.append((_p, _ec, False))
                                    _seen_gpi.add(id(_p))
                            elif (not conservative) and _at_i and getattr(_p, 'shape', '') != 'circle':
                                _ec = _entry_class(_p, span_poly + _tail_after_j)
                                if _ec is not None:
                                    _good_pad_i.append((_p, 'axial', False))
                                    _seen_gpi.add(id(_p))
                        # Also protect an elongated pad at poly[0] when all legs before i are <0.30mm
                        # (so span_poly's first leg is the real entry leg measured by score.py!).
                        if i > 0 and cum_len[i] < 0.30 and all(seg_ls[q] < 0.30 for q in range(i)):
                            _p0_x, _p0_y = poly[0]
                            for _p, (_px0, _py0, _px1, _py1) in _query_p_grid(_p0_x - 0.1, _p0_y - 0.1, _p0_x + 0.1, _p0_y + 0.1):
                                if id(_p) in _seen_gpi or _p0_x < _px0 - 0.1 or _p0_x > _px1 + 0.1 or _p0_y < _py0 - 0.1 or _p0_y > _py1 + 0.1:
                                    continue
                                if _bj_pt_pad_d(_p0_x, _p0_y, _p) <= (chain_segs[0].width or w) * 0.5 + 0.02:
                                    _ec = _entry_class(_p, _head_before_i + span_poly + _tail_after_j)
                                    if _ec == 'face':
                                        _good_pad_i.append((_p, _ec, True))
                                        _seen_gpi.add(id(_p))
                        _good_pad_j = []
                        _seen_gpj = set()
                        for (_p, _at_i, _at_j, _px0, _py0, _px1, _py1) in _layer_pads:
                            if _at_j and (_is_entry_terminal_j(_p) or ((not conservative) and id(_p) in _rehit_pad_ids)):
                                _ec = _entry_class(_p, list(reversed(_head_before_i + span_poly)))
                                if _ec is not None:
                                    _good_pad_j.append((_p, _ec, False))
                                    _seen_gpj.add(id(_p))
                            elif (not conservative) and _at_j and getattr(_p, 'shape', '') != 'circle':
                                _ec = _entry_class(_p, list(reversed(_head_before_i + span_poly)))
                                if _ec is not None:
                                    _good_pad_j.append((_p, 'axial', False))
                                    _seen_gpj.add(id(_p))
                        if j < n - 1 and (cum_len[n - 1] - cum_len[j]) < 0.30 and all(seg_ls[q] < 0.30 for q in range(j, n - 1)):
                            _pn_x, _pn_y = poly[n - 1]
                            for _p, (_px0, _py0, _px1, _py1) in _query_p_grid(_pn_x - 0.1, _pn_y - 0.1, _pn_x + 0.1, _pn_y + 0.1):
                                if id(_p) in _seen_gpj or _pn_x < _px0 - 0.1 or _pn_x > _px1 + 0.1 or _pn_y < _py0 - 0.1 or _pn_y > _py1 + 0.1:
                                    continue
                                if _bj_pt_pad_d(_pn_x, _pn_y, _p) <= (chain_segs[-1].width or w) * 0.5 + 0.02:
                                    _ec = _entry_class(_p, list(reversed(_head_before_i + span_poly + _tail_after_j)))
                                    if _ec == 'face':
                                        _good_pad_j.append((_p, _ec, True))
                                        _seen_gpj.add(id(_p))

                        _terminal_kept_tracks = []
                        _span_hw_max = w_max * 0.5 + 0.015
                        for _ks, _ks_id, _kx0, _ky0, _kx1, _ky1, _kw in kept_same_layer_bb:
                            _pad_k = _kw + _span_hw_max
                            if _kx1 + _pad_k < _s_x0 or _kx0 - _pad_k > _s_x1 or _ky1 + _pad_k < _s_y0 or _ky0 - _pad_k > _s_y1:
                                continue
                            _ks_at_i = None
                            _ks_at_j = None
                            _touched_span = False
                            for _idx_r, (_rs, _rx0, _ry0, _rx1, _ry1, _rwh) in enumerate(_span_seg_bbs):
                                _thr_kr = _kw + _rwh + 0.01
                                if _kx1 + _thr_kr < _rx0 or _kx0 - _thr_kr > _rx1 or _ky1 + _thr_kr < _ry0 or _ky0 - _thr_kr > _ry1:
                                    continue
                                _rs_id = _span_seg_ids[_idx_r]
                                _ck_kr = (_ks_id, _rs_id)
                                _sc_val = _pass_seg_closest.get(_ck_kr)
                                if _sc_val is None:
                                    _sc_rev = _pass_seg_closest.get((_rs_id, _ks_id))
                                    if _sc_rev is not None:
                                        _sc_val = (_sc_rev[0], _sc_rev[2], _sc_rev[1])
                                    else:
                                        _sc_val = _bj_seg_closest(_ks, _rs)
                                    _pass_seg_closest[_ck_kr] = _sc_val
                                _d_kr, _pk, _pr = _sc_val
                                if _d_kr <= _thr_kr:
                                    _touched_span = True
                                    if _ks_at_i is None:
                                        _pk_i = (_ei_x, _ei_y, _ks_id)
                                        _dk_i = _pass_pt_seg_d.get(_pk_i)
                                        if _dk_i is None:
                                            _dk_i = _bj_pt_seg_d(_ei_x, _ei_y, _ks.start_x, _ks.start_y, _ks.end_x, _ks.end_y)
                                            _pass_pt_seg_d[_pk_i] = _dk_i
                                        _ks_at_i = _dk_i <= _kw + _w0_h - 1e-4
                                        _pk_j = (_ej_x, _ej_y, _ks_id)
                                        _dk_j = _pass_pt_seg_d.get(_pk_j)
                                        if _dk_j is None:
                                            _dk_j = _bj_pt_seg_d(_ej_x, _ej_y, _ks.start_x, _ks.start_y, _ks.end_x, _ks.end_y)
                                            _pass_pt_seg_d[_pk_j] = _dk_j
                                        _ks_at_j = _dk_j <= _kw + _wN_h - 1e-4
                                    _collar_i = (_ks_at_i and (
                                        _idx_r == 0
                                        or _bj_hypot(_pk[0] - _ei_x, _pk[1] - _ei_y) <= _kw + _rwh + 0.02
                                    ))
                                    _collar_j = (_ks_at_j and (
                                        _idx_r == _span_last_idx
                                        or _bj_hypot(_pk[0] - _ej_x, _pk[1] - _ej_y) <= _kw + _rwh + 0.02
                                    ))
                                    if not (_collar_i or _collar_j):
                                        _span_blocked = True
                                        break
                            if _span_blocked:
                                break
                            if _touched_span:
                                _terminal_kept_tracks.append(_ks)
                        if _span_blocked:
                            continue

                        min_leg = min(chain_seg_ls[i:j])
                        is_micro_or_noisy = (min_leg < 0.45 or has_off_ang or cur_bends >= 3)

                        _clr_tiers = [False]
                        if has_descended_clr:
                            if any(not _exact_clears(rs.start_x, rs.start_y, rs.end_x, rs.end_y,
                                                     layer, nid, rs.width or w, use_descended=False)
                                   for rs in span_segs):
                                _clr_tiers.append(True)

                        if conservative:
                            _elong_i = [_p for (_p, _at_i, _at_j, _, _, _, _) in _layer_pads if _at_i and _is_entry_terminal_i(_p) and _is_elongated_pad(_p)]
                            _elong_j = [_p for (_p, _at_i, _at_j, _, _, _, _) in _layer_pads if _at_j and _is_entry_terminal_j(_p) and _is_elongated_pad(_p)]
                        else:
                            _elong_i = [_p for (_p, _at_i, _at_j, _, _, _, _) in _layer_pads if _at_i and _is_elongated_pad(_p)]
                            _elong_j = [_p for (_p, _at_i, _at_j, _, _, _, _) in _layer_pads if _at_j and _is_elongated_pad(_p)]
                        def _cand_face_pen(c_pts):
                            pen = 0
                            for _ep_p in _elong_i:
                                _ecp = _entry_class(_ep_p, c_pts)
                                if _ecp != 'face':
                                    pen += (1 if (conservative or _ecp == 'axial') else 2)
                            if _elong_j:
                                _rev_c = list(reversed(c_pts))
                                for _ep_p in _elong_j:
                                    _ecp = _entry_class(_ep_p, _rev_c)
                                    if _ecp != 'face':
                                        pen += (1 if (conservative or _ecp == 'axial') else 2)
                            return pen
                        _orig_face_pen = _cand_face_pen(span_poly) if (_elong_i or _elong_j) else 0

                        # Pre-filter geometric candidates (bidirectional deviation bound -- Codex R1 P2 #3)
                        geo_cands = []
                        _has_elong = bool(_elong_i or _elong_j)
                        dev_batch = []
                        dev_meta = []
                        _jw_loc = 2.0 if 8.0 * w_max < 2.0 else 8.0 * w_max
                        _orig_close_bp = None
                        _ctx_lo_cached = poly[i - 1:i] if i > 0 else []
                        _ctx_hi_cached = poly[j + 1:j + 2] if j < n - 1 else []
                        _has_prev_edge = (i > 0 and seg_ls[i - 1] > 1e-6)
                        _has_next_edge = (j < n - 1 and seg_ls[j] > 1e-6)
                        _prev_ang = seg_angs[i - 1] if _has_prev_edge else 0.0
                        _prev_dx = seg_dxs[i - 1] if _has_prev_edge else 0.0
                        _prev_dy = seg_dys[i - 1] if _has_prev_edge else 0.0
                        _prev_l = seg_ls[i - 1] if _has_prev_edge else 0.0
                        _next_ang = seg_angs[j] if _has_next_edge else 0.0
                        _next_dx = seg_dxs[j] if _has_next_edge else 0.0
                        _next_dy = seg_dys[j] if _has_next_edge else 0.0
                        _next_l = seg_ls[j] if _has_next_edge else 0.0
                        _math_hypot = math.hypot
                        _math_atan2 = math.atan2
                        _math_degrees = math.degrees



                        _straight_only = (_mid_pads or _term_rehit_hard_block
                                          or (conservative and _term_pad_rehit))
                        _cand_pairs = None
                        if _rust_pro_cands_metrics is not None:
                            _cand_pairs = _rust_pro_cands_metrics(
                                span_poly, cur_bends, max_dev,
                                _has_elong, not conservative, conservative, bool(_straight_only),
                                (_prev_dx, _prev_dy, _prev_l, _prev_ang),
                                (_next_dx, _next_dy, _next_l, _next_ang),
                                orig_eff_bends, orig_has_hook,
                            )
                        if _cand_pairs is not None:
                            if not _cand_pairs:
                                continue
                        else:
                            candidates = [
                                [_ep_i] + inter + [_ep_j]
                                for inter in _pro_octolinear_candidates(
                                    _ep_i, _ep_j, span_poly, cur_bends, max_dev,
                                    prefer_face_corners=_has_elong,
                                    allow_micro_90=not conservative,
                                    conservative=conservative)
                                if not _straight_only or not inter
                            ]
                            if not candidates:
                                continue
                            metrics = (_rust_metrics or _candidate_metrics_python)(
                                candidates, (_prev_dx, _prev_dy, _prev_l, _prev_ang),
                                (_next_dx, _next_dy, _next_l, _next_ang))
                            _cand_pairs = [
                                (pts, metric) for pts, metric in zip(candidates, metrics)
                                if metric[0] <= orig_eff_bends
                                and not (metric[1] and not (orig_has_hook and metric[0] < orig_eff_bends))
                            ]
                            if not _cand_pairs:
                                continue
                        for pts, metric in _cand_pairs:
                            _n_pts = len(pts)
                            cand_eff_bends, new_has_hook, _cand_off_t, new_len, right = metric
                            _fp_c = _cand_face_pen(pts) if _has_elong else 0
                            if cand_eff_bends == orig_eff_bends:
                                _clears_hook = orig_has_hook and not new_has_hook
                                _saves_len = (not new_has_hook) and (new_len < orig_len - 0.15)
                                _fixes_off = ((orig_off_turns > 0 and _cand_off_t < orig_off_turns)
                                              or (has_off_ang and _n_pts - 1 < len(span_segs)))
                                _improves_face = (
                                    (_orig_face_pen > 0)
                                    and (not new_has_hook)
                                    and (_fp_c < _orig_face_pen)
                                    and (new_len <= orig_len + 0.30)
                                )
                                _clears_jog = False
                                if not (_clears_hook or _saves_len or _fixes_off or _improves_face):
                                    if ((not conservative) and (not new_has_hook) and (_fp_c <= _orig_face_pen)
                                            and (new_len <= orig_len + 0.15)):
                                        if _orig_close_bp is None:
                                            _orig_close_bp = _close_bend_pairs_fast(_ctx_lo_cached + span_poly + _ctx_hi_cached, _jw_loc)
                                        if _close_bend_pairs_fast(_ctx_lo_cached + pts + _ctx_hi_cached, _jw_loc) < _orig_close_bp:
                                            _clears_jog = True
                                    if not _clears_jog:
                                        continue
                                # Never let a bend-neutral length-saving slide tighten bend spacing
                                # into a new jog cluster (window = max(2.0, 8*w_max))
                                if _saves_len and not (_clears_hook or _fixes_off or _improves_face or _clears_jog):
                                    if _orig_close_bp is None:
                                        _orig_close_bp = _close_bend_pairs_fast(_ctx_lo_cached + span_poly + _ctx_hi_cached, _jw_loc)
                                    if _close_bend_pairs_fast(_ctx_lo_cached + pts + _ctx_hi_cached, _jw_loc) > _orig_close_bp:
                                        continue
                            # Cheap pad/via elbow & entry-preservation checks BEFORE polyline deviation
                            if len(pts) > 2 and (_layer_pads or _layer_vias):
                                ok = True
                                for q in range(1, len(pts) - 1):
                                    px_q, py_q = pts[q]
                                    for (_p, _, _, _px0, _py0, _px1, _py1) in _layer_pads:
                                        if px_q < _px0 - 0.020001 or px_q > _px1 + 0.020001 or py_q < _py0 - 0.020001 or py_q > _py1 + 0.020001:
                                            continue
                                        if _bj_pt_pad_d(px_q, py_q, _p) <= 0.02:
                                            ok = False
                                            break
                                    if not ok:
                                        break
                                    for (_v, _vr, _, _) in _layer_vias:
                                        if math.hypot(px_q - _v.x, py_q - _v.y) <= _vr + 0.02:
                                            ok = False
                                            break
                                    if not ok:
                                        break
                                if not ok:
                                    continue
                            if (not conservative) and _term_rehit_pads and len(pts) > 2:
                                _rehit_clip = False
                                _n_cseg = len(pts) - 1
                                for (_rp, _rat_i, _rat_j) in _term_rehit_pads:
                                    for _qk in range(_n_cseg):
                                        if (_rat_i and _qk == 0) or (_rat_j and _qk == _n_cseg - 1):
                                            continue
                                        _cseg = Segment(start_x=pts[_qk][0], start_y=pts[_qk][1],
                                                        end_x=pts[_qk + 1][0], end_y=pts[_qk + 1][1],
                                                        width=w_max, layer=layer, net_id=nid)
                                        if _seg_pad_edge_dist_exact(_cseg, _rp, copper_layers=_bj_cu_layers) <= w_max * 0.5 + 0.025:
                                            _rehit_clip = True
                                            break
                                    if _rehit_clip:
                                        break
                                if _rehit_clip:
                                    continue
                            if _good_pad_i and any(
                                not _entry_preserved(_p, _rc, (_head_before_i + pts + _tail_after_j) if _ext else (pts + _tail_after_j))
                                for (_p, _rc, _ext) in _good_pad_i
                            ):
                                continue
                            if _good_pad_j and any(
                                not _entry_preserved(_p, _rc, list(reversed(_head_before_i + pts + _tail_after_j)) if _ext else list(reversed(_head_before_i + pts)))
                                for (_p, _rc, _ext) in _good_pad_j
                            ):
                                continue
                            # Exact short-circuiting bidirectional polyline deviation (Codex R2 P2 #1)
                            _eff_max_dev = (min(max_dev, 0.45) if (_has_elong and _fp_c > 0 and (conservative or _fp_c >= _orig_face_pen)) else max_dev)
                            # O(1) L_inf bbox reject on interior elbows before segment scans
                            _bb_rej = False
                            for _qi in range(1, len(pts) - 1):
                                _qpx, _qpy = pts[_qi]
                                if (_qpx < _s_x0 - _eff_max_dev or _qpx > _s_x1 + _eff_max_dev
                                        or _qpy < _s_y0 - _eff_max_dev or _qpy > _s_y1 + _eff_max_dev):
                                    _bb_rej = True
                                    break
                            if _bb_rej:
                                continue
                            _allow_local_bypass = (is_micro_or_noisy if conservative else ((len(pts) <= 3) and (is_micro_or_noisy or (orig_eff_bends - cand_eff_bends >= 2))))
                            _early_sq = (0.2025 if (_allow_local_bypass and _eff_max_dev > 0.45)
                                         else _eff_max_dev * _eff_max_dev)
                            dev_batch.append((pts, _eff_max_dev, _early_sq))
                            dev_meta.append((_allow_local_bypass, cand_eff_bends, _fp_c,
                                             new_has_hook, right, new_len))

                        if not dev_batch:
                            continue
                        results = (_rust_deviations or _candidate_deviations_python)(span_poly, dev_batch)
                        # Preserve candidate order, including memoized guard checks and sort ties.
                        for (pts, _, _), meta, (ok, exceeds) in zip(dev_batch, dev_meta, results):
                            if not ok:
                                continue
                            bypass, bends, face, hook, right, length = meta
                            if (not bypass or exceeds) and _bundle_blocked(
                                    fgrid, fcell, pcb_data, nid, layer, pts, bg, memo=_ncf_memo):
                                continue
                            geo_cands.append((bends, face, int(hook), int(right and not conservative),
                                              round(length, 4), pts))

                        if not geo_cands:
                            continue
                        geo_cands.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
                        geo_cands_meta = [(item[0], item[2], item[5]) for item in geo_cands]

                        # Exhaust ALL nominal candidates before trying descended tier (Codex R1 P2 #1)
                        _is_mixed_w = abs(w_max - w_min) > 1e-6
                        _orig_narrow_mm = (
                            sum(
                                math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                                for s, sw in zip(span_segs, span_ws)
                                if abs(sw - w_min) <= 1e-6
                            )
                            if _is_mixed_w else 0.0
                        )
                        _eff_clr_tiers = list(_clr_tiers)
                        # On boards where Default class already descended (e.g. 0.25 -> 0.10mm),
                        # allow safe intermediate tier (_mid_clr >= 0.15mm, _nc_eff preserves ALL
                        # named non-Default netclasses!) ONLY for strict bend reduction or hook clearing
                        # and ONLY if not already covered by True (eff_clr).
                        if _has_mid_clr and True not in _eff_clr_tiers and not (_nc_eff and nid in _nc_eff):
                            _eff_clr_tiers.append('mid')
                        _tier_w_plan = [(_ud, [(ws_v, False) for ws_v in w_cands]) for _ud in _eff_clr_tiers]
                        if _is_mixed_w and w_min not in w_cands:
                            for _ud in _eff_clr_tiers:
                                _tier_w_plan.append((_ud, [(None, True)]))

                        chosen_new = None
                        for _use_desc, _w_modes in _tier_w_plan:
                            _c_tier = (_mid_clr if _use_desc == 'mid' else (eff_clr if _use_desc else nom_clr))
                            _nc_t = _nc_eff if _use_desc else _nc_nom
                            for _c_eff_b, _c_hk, pts in geo_cands_meta:
                                if _use_desc == 'mid' and not (_c_eff_b < orig_eff_bends or (orig_has_hook and not _c_hk)):
                                    continue
                                for w_span, _per_seg_neck in _w_modes:
                                    new_segs = []
                                    seg_ok = True
                                    _narrow_acc = 0.0
                                    for q in range(len(pts) - 1):
                                        _ql = math.hypot(pts[q + 1][0] - pts[q][0], pts[q + 1][1] - pts[q][1])
                                        if _ql < 1e-4:
                                            seg_ok = False
                                            break
                                        if _per_seg_neck:
                                            if _exact_clears(pts[q][0], pts[q][1], pts[q + 1][0], pts[q + 1][1],
                                                             layer, nid, w_max, use_descended=_use_desc):
                                                _w_q = w_max
                                            elif (_narrow_acc + _ql <= _orig_narrow_mm + 1e-6
                                                  and _exact_clears(pts[q][0], pts[q][1], pts[q + 1][0], pts[q + 1][1],
                                                                    layer, nid, w_min, use_descended=_use_desc)):
                                                _w_q = w_min
                                                _narrow_acc += _ql
                                            else:
                                                seg_ok = False
                                                break
                                        else:
                                            _w_q = w_span
                                        new_segs.append(Segment(
                                            start_x=pts[q][0], start_y=pts[q][1],
                                            end_x=pts[q + 1][0], end_y=pts[q + 1][1],
                                            width=_w_q, layer=layer, net_id=nid))
                                    if not seg_ok or not new_segs:
                                        continue
                                    if not _per_seg_neck:
                                        if not all(_exact_clears(ns.start_x, ns.start_y, ns.end_x, ns.end_y,
                                                                 layer, nid, ns.width, use_descended=_use_desc)
                                                   for ns in new_segs):
                                            continue
                                    if _unnetted_fg_by_layer.get(layer):
                                        if _fg_degrades_foreign_shapes(
                                                _unnetted_fg_by_layer[layer], nid, span_segs, new_segs,
                                                _c_tier, net_clearances=_nc_t, config=config, layer=layer):
                                            continue

                                    _w0 = new_segs[0].width
                                    _wN = new_segs[-1].width
                                    geom_ok = True
                                    for _v, _vr, _at_i, _at_j in _layer_vias:
                                        if _at_i and math.hypot(_v.x - _ep_i[0], _v.y - _ep_i[1]) > _vr + _w0 / 2.0 - 1e-4:
                                            geom_ok = False
                                            break
                                        if _at_j and math.hypot(_v.x - _ep_j[0], _v.y - _ep_j[1]) > _vr + _wN / 2.0 - 1e-4:
                                            geom_ok = False
                                            break
                                        for _idx_n, ns in enumerate(new_segs):
                                            if (_at_i and _idx_n == 0) or (_at_j and _idx_n == len(new_segs) - 1):
                                                continue
                                            if _bj_pt_seg_d(_v.x, _v.y, ns.start_x, ns.start_y, ns.end_x, ns.end_y) <= _vr + ns.width / 2.0 + 0.025:
                                                geom_ok = False
                                                break
                                        if not geom_ok:
                                            break
                                    if not geom_ok:
                                        continue

                                    for _p, _at_i, _at_j, _px0, _py0, _px1, _py1 in _layer_pads:
                                        if _at_i and _seg_pad_edge_dist_exact(new_segs[0], _p, copper_layers=_bj_cu_layers, fail_closed_contact=True) > _w0 / 2.0 - 1e-4:
                                            geom_ok = False
                                            break
                                        if _at_j and _seg_pad_edge_dist_exact(new_segs[-1], _p, copper_layers=_bj_cu_layers, fail_closed_contact=True) > _wN / 2.0 - 1e-4:
                                            geom_ok = False
                                            break
                                        for _idx_n, ns in enumerate(new_segs):
                                            if (_at_i and _idx_n == 0) or (_at_j and _idx_n == len(new_segs) - 1):
                                                continue
                                            _ns_lim = ns.width * 0.5 + 0.025
                                            _ns_lim_bb = _ns_lim + 1e-6
                                            _nx0 = ns.start_x if ns.start_x <= ns.end_x else ns.end_x
                                            _nx1 = ns.end_x if ns.start_x <= ns.end_x else ns.start_x
                                            if _nx1 + _ns_lim_bb < _px0 or _nx0 - _ns_lim_bb > _px1:
                                                continue
                                            _ny0 = ns.start_y if ns.start_y <= ns.end_y else ns.end_y
                                            _ny1 = ns.end_y if ns.start_y <= ns.end_y else ns.start_y
                                            if _ny1 + _ns_lim_bb < _py0 or _ny0 - _ns_lim_bb > _py1:
                                                continue
                                            if _seg_pad_edge_dist_exact(ns, _p, copper_layers=_bj_cu_layers) <= _ns_lim:
                                                geom_ok = False
                                                break
                                        if not geom_ok:
                                            break
                                    if geom_ok and _mid_pads:
                                        if len(new_segs) != 1 or any(
                                            _seg_pad_edge_dist_exact(new_segs[0], _mp, copper_layers=_bj_cu_layers, fail_closed_contact=True) > new_segs[0].width / 2.0 - 1e-4
                                            for _mp in _mid_pads
                                        ):
                                            geom_ok = False
                                    if not geom_ok:
                                        continue

                                    for _tks in _terminal_kept_tracks:
                                        _tkw = (_tks.width or w) / 2.0
                                        if not any(_bj_ss_d(_tks.start_x, _tks.start_y, _tks.end_x, _tks.end_y,
                                                            ns.start_x, ns.start_y, ns.end_x, ns.end_y)
                                                   <= _tkw + ns.width / 2.0 - 1e-4 for ns in new_segs):
                                            geom_ok = False
                                            break
                                    if not geom_ok:
                                        continue

                                    _ns_bbs = [
                                        (ns,
                                         ns.start_x if ns.start_x <= ns.end_x else ns.end_x,
                                         ns.start_y if ns.start_y <= ns.end_y else ns.end_y,
                                         ns.end_x if ns.start_x <= ns.end_x else ns.start_x,
                                         ns.end_y if ns.start_y <= ns.end_y else ns.start_y,
                                         ns.width * 0.5)
                                        for ns in new_segs
                                    ]
                                    _n_new_s = len(new_segs)
                                    for _ks, _ks_id, _kx0, _ky0, _kx1, _ky1, _kw in kept_same_layer_bb:
                                        _ks_at_i = None
                                        _ks_at_j = None
                                        for _idx_n, (ns, _nx0, _ny0, _nx1, _ny1, _nw) in enumerate(_ns_bbs):
                                            _r_ov = _kw + _nw
                                            if _kx1 + _r_ov + 1e-5 < _nx0 or _kx0 - _r_ov - 1e-5 > _nx1 or _ky1 + _r_ov + 1e-5 < _ny0 or _ky0 - _r_ov - 1e-5 > _ny1:
                                                continue
                                            if _bj_ss_d(_ks.start_x, _ks.start_y, _ks.end_x, _ks.end_y,
                                                        ns.start_x, ns.start_y, ns.end_x, ns.end_y) >= _r_ov - 1e-5:
                                                continue
                                            if _ks_at_i is None:
                                                _dk_i = _pass_pt_seg_d.get((_ei_x, _ei_y, _ks_id))
                                                if _dk_i is None:
                                                    _dk_i = _bj_pt_seg_d(_ei_x, _ei_y, _ks.start_x, _ks.start_y, _ks.end_x, _ks.end_y)
                                                    _pass_pt_seg_d[(_ei_x, _ei_y, _ks_id)] = _dk_i
                                                _ks_at_i = _dk_i <= _kw + _w0_h - 1e-4
                                                _dk_j = _pass_pt_seg_d.get((_ej_x, _ej_y, _ks_id))
                                                if _dk_j is None:
                                                    _dk_j = _bj_pt_seg_d(_ej_x, _ej_y, _ks.start_x, _ks.start_y, _ks.end_x, _ks.end_y)
                                                    _pass_pt_seg_d[(_ej_x, _ej_y, _ks_id)] = _dk_j
                                                _ks_at_j = _dk_j <= _kw + _wN_h - 1e-4
                                            if not ((_ks_at_i and _idx_n == 0) or (_ks_at_j and _idx_n == _n_new_s - 1)):
                                                geom_ok = False
                                                break
                                            _dx_n = ns.end_x - ns.start_x
                                            _dy_n = ns.end_y - ns.start_y
                                            _ln = _bj_hypot(_dx_n, _dy_n)
                                            if _ln > 1e-6:
                                                _t_lo = min(1.0, (_r_ov + 0.02) / _ln) if (_ks_at_i and _idx_n == 0) else 0.0
                                                _t_hi = max(0.0, 1.0 - (_r_ov + 0.02) / _ln) if (_ks_at_j and _idx_n == _n_new_s - 1) else 1.0
                                                if _t_lo < _t_hi:
                                                    _tx0 = ns.start_x + _t_lo * _dx_n
                                                    _ty0 = ns.start_y + _t_lo * _dy_n
                                                    _tx1 = ns.start_x + _t_hi * _dx_n
                                                    _ty1 = ns.start_y + _t_hi * _dy_n
                                                    if _bj_ss_d(_ks.start_x, _ks.start_y, _ks.end_x, _ks.end_y,
                                                                _tx0, _ty0, _tx1, _ty1) < _r_ov - 1e-5:
                                                        geom_ok = False
                                                        break
                                        if not geom_ok:
                                            break
                                    if not geom_ok:
                                        continue

                                    if kept_same_layer is None:
                                        kept_same_layer = [_rec[0] for _rec in kept_same_layer_bb]
                                    if not _same_net_segments_clean(new_segs, kept_same_layer, (_ep_i, _ep_j)):
                                        continue

                                    chosen_new = new_segs
                                    break
                                if chosen_new is not None:
                                    break
                            if chosen_new is not None:
                                break
                        if chosen_new is not None:
                            best_j = j
                            best_new = chosen_new
                            break
                    if best_j is not None and best_new is not None:
                        _e_rem_list = chain_segs[i:best_j]
                        _dx0 = _dx1 = poly[i][0]
                        _dy0 = _dy1 = poly[i][1]
                        for _es in _e_rem_list:
                            pass_rem_ids.add(id(_es))
                            _sx, _sy, _ex, _ey = _es.start_x, _es.start_y, _es.end_x, _es.end_y
                            if _sx < _dx0: _dx0 = _sx
                            if _sx > _dx1: _dx1 = _sx
                            if _ex < _dx0: _dx0 = _ex
                            if _ex > _dx1: _dx1 = _ex
                            if _sy < _dy0: _dy0 = _sy
                            if _sy > _dy1: _dy1 = _sy
                            if _ey < _dy0: _dy0 = _ey
                            if _ey > _dy1: _dy1 = _ey
                        for _ns in best_new:
                            pass_added.append(_ns)
                            _sx, _sy, _ex, _ey = _ns.start_x, _ns.start_y, _ns.end_x, _ns.end_y
                            _nx0, _nx1 = (_sx, _ex) if _sx < _ex else (_ex, _sx)
                            _ny0, _ny1 = (_sy, _ey) if _sy < _ey else (_ey, _sy)
                            pass_added_bb.append((_ns, id(_ns), _nx0, _ny0, _nx1, _ny1, (_ns.width or w) * 0.5))
                            if _nx0 < _dx0: _dx0 = _nx0
                            if _nx1 > _dx1: _dx1 = _nx1
                            if _ny0 < _dy0: _dy0 = _ny0
                            if _ny1 > _dy1: _dy1 = _ny1
                        _cur_dirty_bbs.append((_dx0, _dy0, _dx1, _dy1))
                        _edit_log.append((_e_rem_list, list(best_new), (poly[i], poly[best_j])))
                        i = best_j
                    else:
                        i += 1

            if not pass_added:
                break
            any_pass_changed = True
            _prev_dirty_bbs = _cur_dirty_bbs
            cur_mod = [s for s in cur_mod if id(s) not in pass_rem_ids] + pass_added

        # Collinear same-width merge at degree-2 non-anchor vertices (cuts fragmentation).
        # Strictly forward (dot > 0, never collapses fold-back spurs), preserves pad
        # contacts, and validates every merged chord through exact clearance & filled-shape checks.
        _cm_layer_all = prot_segs + cur_mod
        _cm_inc = defaultdict(int)
        for _s in _cm_layer_all:
            _cm_inc[(round(_s.start_x, 3), round(_s.start_y, 3))] += 1
            _cm_inc[(round(_s.end_x, 3), round(_s.end_y, 3))] += 1
        _cm_branch = {k for k, v in _cm_inc.items() if v > 2}
        _cm_rem = set()
        _cm_add = []
        for _cpoly, _csegs in _chain_segments(cur_mod):
            if len(_csegs) < 2:
                continue
            _ci = 0
            while _ci < len(_csegs):
                _cj = _ci + 1
                _s0 = _csegs[_ci]
                _w0 = _s0.width
                _pA = _cpoly[_ci]
                _pB = _cpoly[_ci + 1]
                _dx0 = _pB[0] - _pA[0]
                _dy0 = _pB[1] - _pA[1]
                _l0 = math.hypot(_dx0, _dy0)
                if _l0 < 1e-6:
                    _ci += 1
                    continue
                _ux0, _uy0 = _dx0 / _l0, _dy0 / _l0
                _ang0 = math.degrees(math.atan2(_dy0, _dx0)) % 180.0
                while _cj < len(_csegs):
                    _vk = (round(_cpoly[_cj][0], 3), round(_cpoly[_cj][1], 3))
                    if _vk in via_pts or _vk in pad_pts or _vk in _cm_branch or _vk in protected_pts:
                        break
                    _sj = _csegs[_cj]
                    if abs(_sj.width - _w0) > 1e-6:
                        break
                    _pC = _cpoly[_cj + 1]
                    _dxj = _pC[0] - _cpoly[_cj][0]
                    _dyj = _pC[1] - _cpoly[_cj][1]
                    _lj = math.hypot(_dxj, _dyj)
                    if _lj < 1e-6:
                        break
                    # Strictly forward progression: reject fold-backs / reversals!
                    if (_dxj * _ux0 + _dyj * _uy0) <= 0.9999 * _lj:
                        break
                    _angj = math.degrees(math.atan2(_dyj, _dxj)) % 180.0
                    if _angle_between(_ang0, _angj) > 0.5:
                        break
                    # Check true collinearity (point-to-line distance <= 0.002mm)
                    _ldx = _pC[0] - _pA[0]
                    _ldy = _pC[1] - _pA[1]
                    _ll = math.hypot(_ldx, _ldy)
                    if _ll < 1e-5:
                        break
                    _max_off = max(
                        abs(_ldx * (_cpoly[q][1] - _pA[1]) - _ldy * (_cpoly[q][0] - _pA[0])) / _ll
                        for q in range(_ci + 1, _cj + 1)
                    )
                    if _max_off > 0.002:
                        break
                    _cj += 1
                if _cj - _ci >= 2:
                    _cm_r_list = [_csegs[_e] for _e in range(_ci, _cj)]
                    _cm_ns = Segment(
                        start_x=_cpoly[_ci][0], start_y=_cpoly[_ci][1],
                        end_x=_cpoly[_cj][0], end_y=_cpoly[_cj][1],
                        width=_w0, layer=layer, net_id=nid,
                    )
                    # Determine tier: use nominal if all original segments clear nominal
                    _cm_use_desc = False
                    if has_descended_clr and any(
                        not _exact_clears(_rs.start_x, _rs.start_y, _rs.end_x, _rs.end_y,
                                          layer, nid, _rs.width or w, use_descended=False)
                        for _rs in _cm_r_list
                    ):
                        _cm_use_desc = True
                    _cm_ok = _exact_clears(
                        _cm_ns.start_x, _cm_ns.start_y, _cm_ns.end_x, _cm_ns.end_y,
                        layer, nid, _w0, use_descended=_cm_use_desc,
                    )
                    if _cm_ok and _unnetted_fg_by_layer.get(layer):
                        _cm_c = eff_clr if _cm_use_desc else nom_clr
                        _cm_nc = _nc_eff if _cm_use_desc else _nc_nom
                        if _fg_degrades_foreign_shapes(
                                _unnetted_fg_by_layer[layer], nid, _cm_r_list, [_cm_ns],
                                _cm_c, net_clearances=_cm_nc, config=config, layer=layer):
                            _cm_ok = False
                    if _cm_ok:
                        # Preserve physical contact with any same-layer same-net pad touched by _cm_r_list
                        _cm_x0 = min(_cm_ns.start_x, _cm_ns.end_x) - _w0 - 0.1
                        _cm_x1 = max(_cm_ns.start_x, _cm_ns.end_x) + _w0 + 0.1
                        _cm_y0 = min(_cm_ns.start_y, _cm_ns.end_y) - _w0 - 0.1
                        _cm_y1 = max(_cm_ns.start_y, _cm_ns.end_y) + _w0 + 0.1
                        for _p, (_px0, _py0, _px1, _py1) in _query_p_grid(_cm_x0, _cm_y0, _cm_x1, _cm_y1):
                            if _px1 < _cm_x0 or _px0 > _cm_x1 or _py1 < _cm_y0 or _py0 > _cm_y1:
                                continue
                            _old_t = any(_seg_pad_edge_dist_exact(_rs, _p, copper_layers=_bj_cu_layers) <= (_rs.width or _w0) / 2.0 + 1e-4 for _rs in _cm_r_list)
                            _new_t = _seg_pad_edge_dist_exact(_cm_ns, _p, copper_layers=_bj_cu_layers, fail_closed_contact=True) <= _w0 / 2.0 - 1e-4
                            if _old_t and not _new_t:
                                _cm_ok = False
                                break
                    if _cm_ok:
                        for _es in _cm_r_list:
                            _cm_rem.add(id(_es))
                        _cm_add.append(_cm_ns)
                        _edit_log.append((_cm_r_list, [_cm_ns], (_cpoly[_ci], _cpoly[_cj])))
                _ci = _cj
        if _cm_add:
            cur_mod = [s for s in cur_mod if id(s) not in _cm_rem] + _cm_add
            any_pass_changed = True

        if not any_pass_changed:
            continue
        cur_mod_ids = {id(s) for s in cur_mod}
        net_removed_ids = {id(s) for s in modifiable_segs if id(s) not in cur_mod_ids}
        net_added = [s for s in cur_mod if id(s) not in orig_layer_ids]
        if not net_added:
            continue
        rem_segs = [s for s in net_segs_all if id(s) in net_removed_ids]
        zones_nid = _zones_by_net_all.get(nid, [])
        _ng_cache = {}
        if not _net_gate_passes(nid, net_segs_all, vias, pads,
                                zones_nid,
                                net_removed_ids, net_added,
                                pcb_data, before_cache=_ng_cache):
            if len(_edit_log) <= 1:
                continue
            # Whole-layer batch rejected by 1 bad chain: replay independent edits
            # one-by-one so clean collapses on the same layer are preserved.
            _work_all = list(net_segs_all)
            _work_ids = {id(s) for s in _work_all}
            _replayed = False
            for _er_list, _ea_list, _e_anchors in _edit_log:
                _er_ids = {id(s) for s in _er_list}
                if not _er_ids.issubset(_work_ids):
                    continue
                _work_other_l = [s for s in _work_all if s.layer == layer and id(s) not in _er_ids]
                if not _same_net_segments_clean(_ea_list, _work_other_l, _e_anchors):
                    continue
                if not _net_gate_passes(nid, _work_all, vias, pads, zones_nid,
                                        _er_ids, _ea_list, pcb_data, before_cache=_ng_cache):
                    continue
                _work_all = [s for s in _work_all if id(s) not in _er_ids] + _ea_list
                _work_ids = (_work_ids - _er_ids) | {id(s) for s in _ea_list}
                _la = _ng_cache.pop('_last_after', None)
                _prev_hh = _ng_cache.get('_has_higher_pour')
                _prev_hpl = _ng_cache.get('_higher_pour_layers')
                _prev_hpi = _ng_cache.get('_higher_pour_info')
                _prev_wb = _ng_cache.get('_warmed_base')
                _prev_psig = _ng_cache.get('_pv_pcb_sig')
                _prev_rsig = _ng_cache.get('_pv_rules_sig')
                _prev_osc = _ng_cache.get('_other_segs_cache')
                _prev_used_cv = bool(_ng_cache.get('_last_trial_used_cv', False))
                _prev_cv = _ng_cache.get('_cv') if _prev_used_cv else None
                _prev_cvhs = _ng_cache.get('_cv_hp_sig') if _prev_used_cv else None
                _prev_tv = _ng_cache.get('_prev_trial_view')
                if not _prev_used_cv:
                    _ltv = _ng_cache.get('_last_trial_view')
                    if _ltv is not None:
                        _ltv._base = pcb_data
                        _prev_tv = _ltv
                _prev_pi = _ng_cache.get('_ng_pad_info')
                _prev_vi = _ng_cache.get('_ng_via_info')
                _prev_vl = _ng_cache.get('_ng_via_len')
                if _la is not None:
                    _ng_cache = {'cyc': _la[1]}
                    if _la[0] is not None:
                        _ng_cache['conn'] = _la[0]
                    if _la[2] is not None:
                        _ng_cache['rank'] = _la[2]
                else:
                    _ng_cache = {}
                if _prev_hh is not None:
                    _ng_cache['_has_higher_pour'] = _prev_hh
                if _prev_hpl is not None:
                    _ng_cache['_higher_pour_layers'] = _prev_hpl
                if _prev_hpi is not None:
                    _ng_cache['_higher_pour_info'] = _prev_hpi
                if _prev_wb is not None:
                    _ng_cache['_warmed_base'] = _prev_wb
                if _prev_psig is not None:
                    _ng_cache['_pv_pcb_sig'] = _prev_psig
                if _prev_rsig is not None:
                    _ng_cache['_pv_rules_sig'] = _prev_rsig
                if _prev_osc is not None:
                    _ng_cache['_other_segs_cache'] = _prev_osc
                if _prev_cv is not None:
                    _ng_cache['_cv'] = _prev_cv
                if _prev_cvhs is not None:
                    _ng_cache['_cv_hp_sig'] = _prev_cvhs
                if _prev_tv is not None:
                    _ng_cache['_prev_trial_view'] = _prev_tv
                if _prev_pi is not None:
                    _ng_cache['_ng_pad_info'] = _prev_pi
                if _prev_vi is not None:
                    _ng_cache['_ng_via_info'] = _prev_vi
                    _ng_cache['_ng_via_len'] = _prev_vl
                _replayed = True
            if not _replayed:
                continue
            _orig_all_ids = {id(x) for x in net_segs_all}
            rem_segs = [s for s in net_segs_all if id(s) not in _work_ids]
            net_added = [s for s in _work_all if id(s) not in _orig_all_ids]
            if not rem_segs or not net_added:
                continue
        if _bj_deadline is not None and _bj_time.monotonic() >= _bj_deadline:
            _bj_timed_out = True
            break
        removed.extend(rem_segs)
        added.extend(net_added)
        _r_ids_n = {id(s) for s in rem_segs}
        _live_segs_by_net[nid] = [s for s in _live_segs_by_net.get(nid, ()) if id(s) not in _r_ids_n] + net_added
        _live_splice_jog(rem_segs, net_added)
        nets_changed.add(nid)
      if _bj_deadline is not None and _bj_time.monotonic() >= _bj_deadline:
        _bj_timed_out = True
    finally:
        try:
            if _mutated_pcb:
                from pcb_modification import bump_copper_epoch as _bj_bump_ep
                pcb_data.segments = saved_pcb_segs
                _bj_bump_ep(pcb_data)
                if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                    pcb_data._foreign_seg_arr_cache = None
                pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                if spatial_adapter is not None and not _local_bj_adapter:
                    spatial_adapter.sync_from_pcb(pcb_data, force=True)
        finally:
            _bj_exit_trust(pcb_data, _bj_trust_tok)
        try:
            del pcb_data._beautify_clr
            pcb_data.__dict__.pop('_beautify_nc', None)
        except AttributeError:
            pass
    if _bj_timed_out or (_bj_deadline is not None and _bj_time.monotonic() >= _bj_deadline):
        return [], []
    return removed, added


def beautify_pad_entry_redo(pcb_data, config=None, scope_net_ids=None,
                            skip_net_ids=None, readonly_seg_ids=None,
                            spatial_adapter=None):
    """Sub-pass 3: re-embed the last few mm of each bad-angle (acute or side)
    pad approach so the entry is head-on along the pad face normal AND stays
    jog-clean (analytical 1-bend A->B->E first, then 2-bend fallback; never
    increases bend count over the window)."""
    from clearance_batch import make_fast_exact_segment_clearance_checker
    from beautify import (_sense_net_ids, _same_net_segments_clean, _resolve_beautify_tiers,
                          _sync_adapter_and_caches, _clamp_config_layer_floor,
                          _seg_pad_edge_dist_exact as _redo_seg_pad_d,
                          _fg_degrades_foreign_shapes as _redo_fg_degrades)
    from check_drc import (point_to_pad_distance as _redo_pt_pad_d,
                           filled_graphic_shapes as _redo_fg_shapes)
    from kicad_parser import pad_is_plated_through as _redo_pad_th
    from geometry_utils import (via_copper_layers as _redo_via_layers,
                                point_to_segment_distance as _redo_pt_seg_d)
    from beautify_stub_repair import _expand_pad_layers_fast as _redo_expand_fast

    clr, _eff_redo, _has_desc_redo, _nc_cfg, _nc_eff_redo, bec = _resolve_beautify_tiers(config)
    config = _clamp_config_layer_floor(config, clr)
    pcb_data._beautify_clr = clr
    pcb_data._beautify_nc = _nc_cfg
    _sync_adapter_and_caches(pcb_data, spatial_adapter)

    _exact_clears_nom = make_fast_exact_segment_clearance_checker(
        pcb_data, clearance=clr, net_clearances=_nc_cfg,
        board_edge_clearance=bec, config=config,
        spatial_adapter=spatial_adapter)
    _mid_clr_rd = (max(_eff_redo, min(clr, max(0.15, _eff_redo * 1.5)))
                   if (_has_desc_redo and _eff_redo < clr - 1e-4) else clr)
    _has_mid_rd = _has_desc_redo and (_mid_clr_rd < clr - 1e-4)
    _exact_clears_eff_holder = [None, None]

    def _exact_clears_tier(x1, y1, x2, y2, lyr, nid_c, w_c, use_desc=False):
        if not use_desc:
            return _exact_clears_nom(x1, y1, x2, y2, lyr, nid_c, w_c)
        if use_desc == 'mid':
            fn = _exact_clears_eff_holder[1]
            if fn is None:
                fn = make_fast_exact_segment_clearance_checker(
                    pcb_data, clearance=_mid_clr_rd, net_clearances=_nc_eff_redo,
                    board_edge_clearance=bec, config=config,
                    spatial_adapter=spatial_adapter)
                _exact_clears_eff_holder[1] = fn
            return fn(x1, y1, x2, y2, lyr, nid_c, w_c)
        fn = _exact_clears_eff_holder[0]
        if fn is None:
            fn = make_fast_exact_segment_clearance_checker(
                pcb_data, clearance=_eff_redo, net_clearances=_nc_eff_redo,
                board_edge_clearance=bec, config=config,
                spatial_adapter=spatial_adapter)
            _exact_clears_eff_holder[0] = fn
        return fn(x1, y1, x2, y2, lyr, nid_c, w_c)

    _sense_nets = _sense_net_ids(pcb_data)
    removed = []
    added = []
    nets_changed = set()
    max_dev = 0.8
    extra_foreign = defaultdict(list)

    _redo_cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )
    _redo_cu_set = frozenset(_redo_cu_layers)
    _redo_fg_by_layer = defaultdict(list)
    for _sh in _redo_fg_shapes(pcb_data):
        _redo_fg_by_layer[_sh.layer].append(_sh)

    saved_redo_segs = pcb_data.segments
    live_redo_segs = list(saved_redo_segs)
    _redo_mutated = False

    _segs_by_net_rd = defaultdict(list)
    for _s in live_redo_segs:
        _segs_by_net_rd[_s.net_id].append(_s)
    _vias_by_net_rd = defaultdict(list)
    for _v in pcb_data.vias:
        _vias_by_net_rd[_v.net_id].append(_v)
    _zones_by_net_rd = defaultdict(list)
    for _z in getattr(pcb_data, 'zones', ()) or ():
        _zones_by_net_rd[_z.net_id].append(_z)

    def _pad_face_ok(pad_obj, poly_from_pad):
        sx0 = getattr(pad_obj, 'size_x', 0.0) or 0.0
        sy0 = getattr(pad_obj, 'size_y', 0.0) or 0.0
        if getattr(pad_obj, 'shape', '') == 'circle' or min(sx0, sy0) <= 0.0 or max(sx0, sy0) / min(sx0, sy0) < 1.2:
            return True
        _, fn0 = _pad_info(pad_obj)
        ed = None
        bl = -1.0
        for qi in range(len(poly_from_pad) - 1):
            dxq = poly_from_pad[qi + 1][0] - poly_from_pad[qi][0]
            dyq = poly_from_pad[qi + 1][1] - poly_from_pad[qi][1]
            lq = math.hypot(dxq, dyq)
            if lq >= 0.30:
                ed = math.degrees(math.atan2(dyq, dxq)) % 180.0
                break
            if lq > bl and lq > 1e-6:
                bl = lq
                ed = math.degrees(math.atan2(dyq, dxq)) % 180.0
        if ed is None:
            return True
        return _angle_between(ed, fn0) <= 30.0

    try:
      for nid, pads in pcb_data.pads_by_net.items():
        if (skip_net_ids and nid in skip_net_ids) or nid in _sense_nets:
            continue
        if scope_net_ids is not None and nid not in scope_net_ids:
            continue
        net_segs_all = list(_segs_by_net_rd.get(nid, ()))
        if len(net_segs_all) < 2:
            continue
        vias = _vias_by_net_rd.get(nid, [])
        zones = _zones_by_net_rd.get(nid, [])

        by_layer = defaultdict(list)
        for s in net_segs_all:
            by_layer[s.layer].append(s)

        # Build chains per layer & endpoint spatial grid for O(1) pad matching
        chains = []
        _ep_grid = defaultdict(list)
        _ep_cell = 1.0
        for lyr, lsegs in by_layer.items():
            for poly, csegs in _chain_segments(lsegs):
                ci = len(chains)
                chains.append((lyr, poly, csegs))
                for si, s in enumerate(csegs):
                    for px_e, py_e in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
                        _ep_grid[(int(math.floor(px_e / _ep_cell)),
                                  int(math.floor(py_e / _ep_cell)))].append((px_e, py_e, ci, si, lyr))

        # Precompute per-layer incidence, vias, and pads
        inc_by_layer = {}
        for lyr, lsegs in by_layer.items():
            inc_l = defaultdict(int)
            for s2 in lsegs:
                inc_l[(round(s2.start_x, 3), round(s2.start_y, 3))] += 1
                inc_l[(round(s2.end_x, 3), round(s2.end_y, 3))] += 1
            inc_by_layer[lyr] = inc_l

        vias_by_layer = defaultdict(list)
        for v in vias:
            vr = (getattr(v, 'size', 0.6) or 0.6) * 0.5
            for vl in _redo_via_layers(v, _redo_cu_layers):
                vias_by_layer[vl].append((v, vr))

        pads_by_layer = defaultdict(list)
        pad_layers_map = {}
        for p in pads:
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                pad_layers_map[id(p)] = frozenset()
                continue
            pl = (_redo_cu_set if _redo_pad_th(p)
                  else _redo_expand_fast(getattr(p, 'layers', None), _redo_cu_layers))
            pad_layers_map[id(p)] = pl
            pbb = _pad_exact_bbox(p)
            for lyr_p in pl:
                pads_by_layer[lyr_p].append((p, pbb))

        net_removed_ids = set()
        net_added = []
        pad_edit_log = []

        for pad in pads:
            if getattr(pad, 'shape', '') == 'circle':
                continue
            _pad_lyrs = pad_layers_map.get(id(pad), frozenset())
            if not _pad_lyrs:
                continue
            _sx_p = getattr(pad, 'size_x', 0.0) or 0.0
            _sy_p = getattr(pad, 'size_y', 0.0) or 0.0
            if min(_sx_p, _sy_p) <= 0.0 or max(_sx_p, _sy_p) / min(_sx_p, _sy_p) < 1.2:
                continue

            reach = max(_sx_p, _sy_p) * 0.75 + 0.2
            _rd_x0 = pad.global_x - reach
            _rd_x1 = pad.global_x + reach
            _rd_y0 = pad.global_y - reach
            _rd_y1 = pad.global_y + reach
            if getattr(pad, 'drill', 0.0) or getattr(pad, 'drill_w', 0.0) or getattr(pad, 'drill_h', 0.0):
                from kicad_parser import pad_drill_capsule as _rd_cap_fn
                _rc0, _rc1, _rcr = _rd_cap_fn(pad)
                _rd_m = _rcr + 0.25
                _rd_x0 = min(_rd_x0, _rc0[0] - _rd_m, _rc1[0] - _rd_m)
                _rd_x1 = max(_rd_x1, _rc0[0] + _rd_m, _rc1[0] + _rd_m)
                _rd_y0 = min(_rd_y0, _rc0[1] - _rd_m, _rc1[1] - _rd_m)
                _rd_y1 = max(_rd_y1, _rc0[1] + _rd_m, _rc1[1] + _rd_m)
            _gx0 = int(math.floor(_rd_x0 / _ep_cell))
            _gx1 = int(math.floor(_rd_x1 / _ep_cell))
            _gy0 = int(math.floor(_rd_y0 / _ep_cell))
            _gy1 = int(math.floor(_rd_y1 / _ep_cell))
            from connectivity import pad_unflashed_layers as _rd_unf_fn
            _rd_unf_pad = _rd_unf_fn(pad, list(getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None) or ['F.Cu', 'B.Cu']))
            best_d = 1e9
            best_E = None
            best_poly = None
            best_csegs = None
            for _gx in range(_gx0, _gx1 + 1):
                for _gy in range(_gy0, _gy1 + 1):
                    for (_px, _py, _ci, _si, _lyr_c) in _ep_grid.get((_gx, _gy), ()):
                        if _lyr_c not in _pad_lyrs:
                            continue
                        _lyr_k, _poly, _csegs = chains[_ci]
                        _s = _csegs[_si]
                        if id(_s) in net_removed_ids:
                            continue
                        if _lyr_c in _rd_unf_pad:
                            from kicad_parser import pad_drill_capsule as _rd_cap2
                            from geometry_utils import point_to_segment_distance as _rd_pt_seg
                            _c0u, _c1u, _cru = _rd_cap2(pad)
                            _d_rd_pt = max(0.0, _rd_pt_seg(_px, _py, _c0u[0], _c0u[1], _c1u[0], _c1u[1]) - _cru)
                        else:
                            _d_rd_pt = _redo_pt_pad_d(_px, _py, pad, layer=_lyr_c)
                        if _d_rd_pt > ((_s.width or 0.2) * 0.5 + 0.05):
                            continue
                        d = _d_rd_pt if (_lyr_c in _rd_unf_pad) else math.hypot(_px - pad.global_x, _py - pad.global_y)
                        if d < best_d:
                            best_d = d
                            best_E = (_px, _py)
                            best_poly = _poly
                            best_csegs = _csegs
            if best_d > reach or best_E is None:
                continue

            poly = list(best_poly)
            best_csegs = list(best_csegs)
            n = len(poly)
            eidx = None
            for k in range(n):
                if math.hypot(poly[k][0] - best_E[0], poly[k][1] - best_E[1]) < 1e-4:
                    eidx = k
                    break
            if eidx is None:
                continue
            if eidx == 0 and n >= 3:
                poly.reverse()
                best_csegs.reverse()
                eidx = n - 1
            if eidx < 2:
                continue

            # Real entry direction walking outward from E past <0.30mm stubs
            long_axis, face_normal = _pad_info(pad)
            entry_dir = None
            _best_el = -1.0
            for _k in range(eidx, 0, -1):
                _edx = poly[_k][0] - poly[_k - 1][0]
                _edy = poly[_k][1] - poly[_k - 1][1]
                _el = math.hypot(_edx, _edy)
                if _el >= 0.30:
                    entry_dir = math.degrees(math.atan2(_edy, _edx)) % 180.0
                    break
                if _el > _best_el and _el > 1e-6:
                    _best_el = _el
                    entry_dir = math.degrees(math.atan2(_edy, _edx)) % 180.0
            if entry_dir is None:
                continue
            if _angle_between(entry_dir, face_normal) <= 30.0:
                continue
            _is_side_entry = (_angle_between(entry_dir, long_axis) <= 15.0)

            layer = best_csegs[0].layer
            inc2 = inc_by_layer[layer]
            lyr_vias = vias_by_layer.get(layer, ())
            lyr_pads = pads_by_layer.get(layer, ())
            ang = math.radians(face_normal)
            nx = math.cos(ang)
            ny = math.sin(ang)
            Ept = poly[eidx]
            _pad_h_short = min(_sx_p, _sy_p) * 0.5

            # Try candidate windows from 2 segs up to 4 segs (<= 5.0mm) ending at Ept,
            # preferring clean 1-bend analytical A -> B -> Ept landings first!
            win_starts = []
            acc = math.hypot(poly[eidx][0] - poly[eidx - 1][0],
                             poly[eidx][1] - poly[eidx - 1][1])
            s_cur = eidx - 1
            cnt = 1
            while s_cur > 0 and cnt < 4:
                _next_l = math.hypot(poly[s_cur][0] - poly[s_cur - 1][0],
                                     poly[s_cur][1] - poly[s_cur - 1][1])
                if acc + _next_l > 5.0:
                    break
                s_cur -= 1
                acc += _next_l
                cnt += 1
                win_starts.append(s_cur)

            chosen_win = None
            chosen_new = None

            for start in win_starts:
                win_segs = best_csegs[start:eidx]
                # Never touch protected/already-removed segments or cross layer boundaries
                if any(id(ws) in net_removed_ids
                       or _is_protected_seg(ws, readonly_seg_ids)
                       or ws.layer != layer
                       for ws in win_segs):
                    break
                win_ws = [ws.width if ws.width > 0 else 0.2 for ws in win_segs]
                w_max = max(win_ws)
                w_min = min(win_ws)
                w_first = win_ws[0]
                w_last = win_ws[-1]
                w = w_max
                _is_mixed_w_rd = abs(w_max - w_min) > 1e-6
                _uniq_ws_rd = []
                for _sw in win_ws:
                    if not any(abs(_sw - _uw) <= 1e-6 for _uw in _uniq_ws_rd):
                        _uniq_ws_rd.append(_sw)
                # Codex Blocker 8: allow narrow w_min fallback ONLY for 2-width windows
                # counting strictly the original length at w_min (skip 3+ distinct widths).
                if len(_uniq_ws_rd) > 2:
                    continue
                _orig_narrow_mm_rd = (
                    sum(math.hypot(ws.end_x - ws.start_x, ws.end_y - ws.start_y)
                        for ws, sw in zip(win_segs, win_ws) if abs(sw - w_min) <= 1e-6)
                    if _is_mixed_w_rd else 0.0
                )
                # No interior branch point
                if any(inc2[(round(poly[k][0], 3), round(poly[k][1], 3))] > 2
                       for k in range(start + 1, eidx)):
                    break
                A = poly[start]
                span_poly = poly[start:eidx + 1]
                cur_bends = _polyline_bends(span_poly)
                orig_span_len = _poly_length(span_poly)

                # Reject window if any same-layer via or other pad touches interior of window
                _win_blocked = False
                for _v, _vr in lyr_vias:
                    _at_a = math.hypot(_v.x - A[0], _v.y - A[1]) <= _vr + w_first * 0.5 + 1e-4
                    _at_e = math.hypot(_v.x - Ept[0], _v.y - Ept[1]) <= _vr + w_last * 0.5 + 1e-4
                    for _idx_w, _ws in enumerate(win_segs):
                        if (_at_a and _idx_w == 0) or (_at_e and _idx_w == len(win_segs) - 1):
                            continue
                        if _redo_pt_seg_d(_v.x, _v.y, _ws.start_x, _ws.start_y, _ws.end_x, _ws.end_y) <= _vr + win_ws[_idx_w] * 0.5 + 0.025:
                            _win_blocked = True
                            break
                    if _win_blocked:
                        break
                if _win_blocked:
                    break

                _other_pads_near = []
                _pad_at_A = None
                _w_xs = [pt[0] for pt in span_poly]
                _w_ys = [pt[1] for pt in span_poly]
                _w_m = w_max * 0.5 + 0.05
                _wx0, _wx1 = min(_w_xs) - _w_m, max(_w_xs) + _w_m
                _wy0, _wy1 = min(_w_ys) - _w_m, max(_w_ys) + _w_m
                for _p2, (_px0, _py0, _px1, _py1) in lyr_pads:
                    if _p2 is pad:
                        continue
                    if _px1 < _wx0 or _px0 > _wx1 or _py1 < _wy0 or _py0 > _wy1:
                        continue
                    _at_a = _redo_pt_pad_d(A[0], A[1], _p2, layer=layer) <= w_first * 0.5 + 1e-4
                    if _at_a and start == 0:
                        _pad_at_A = _p2
                    _at_e = _redo_pt_pad_d(Ept[0], Ept[1], _p2, layer=layer) <= w_last * 0.5 + 1e-4
                    _other_pads_near.append((_p2, _at_a, _at_e))
                    for _idx_w, _ws in enumerate(win_segs):
                        if (_at_a and _idx_w == 0) or (_at_e and _idx_w == len(win_segs) - 1):
                            continue
                        if _redo_seg_pad_d(_ws, _p2, copper_layers=_redo_cu_layers) <= win_ws[_idx_w] * 0.5 + 0.025:
                            _win_blocked = True
                            break
                    if _win_blocked:
                        break
                if _win_blocked:
                    break

                _pad_A_was_good = (_pad_at_A is not None and _pad_face_ok(_pad_at_A, span_poly))

                # Determine legal clearance tiers (nominal first; safe intermediate tier on
                # descended Default-class boards preserving all named netclasses via _nc_eff_redo;
                # full descended tier only if original window is already descended).
                _tiers = [False]
                if _has_desc_redo and any(
                    not _exact_clears_tier(ws.start_x, ws.start_y, ws.end_x, ws.end_y, layer, nid, ws.width or w, False)
                    for ws in win_segs
                ):
                    _tiers.append(True)
                elif _has_mid_rd and not (_nc_eff_redo and nid in _nc_eff_redo):
                    _tiers.append('mid')

                # Build candidate polylines:
                # Priority 1: Analytical 1-bend A -> B -> Ept where A->B is strictly octolinear
                ux_a = A[0] - Ept[0]
                uy_a = A[1] - Ept[1]
                raw_ts = []
                if abs(nx) > 1e-9:
                    raw_ts.append(ux_a / nx)
                if abs(ny) > 1e-9:
                    raw_ts.append(uy_a / ny)
                if abs(nx - ny) > 1e-9:
                    raw_ts.append((ux_a - uy_a) / (nx - ny))
                if abs(nx + ny) > 1e-9:
                    raw_ts.append((ux_a + uy_a) / (nx + ny))

                _eff_mdev = max(max_dev, _pad_h_short + 0.65, min(2.2, 0.55 * orig_span_len))
                _proj_a = ux_a * nx + uy_a * ny
                cand_polys = []
                seen_t = []
                for _t in raw_ts:
                    if abs(_t) < 0.30 or abs(_t) > min(3.8, orig_span_len + 0.6):
                        continue
                    if any(abs(_t - st) < 1e-4 for st in seen_t):
                        continue
                    seen_t.append(_t)
                    bx = Ept[0] + _t * nx
                    by = Ept[1] + _t * ny
                    if _redo_pt_pad_d(bx, by, pad, layer=layer) <= 0.02:
                        continue
                    dx_ab = bx - A[0]
                    dy_ab = by - A[1]
                    if math.hypot(dx_ab, dy_ab) < 0.05:
                        continue
                    if not (abs(dx_ab) < 1e-4 or abs(dy_ab) < 1e-4 or abs(abs(dx_ab) - abs(dy_ab)) < 1e-4):
                        continue
                    pts = [A, (bx, by), Ept]
                    if _poly_has_hook(pts):
                        continue
                    if _polyline_bends(pts) > cur_bends:
                        continue
                    plen = _poly_length(pts)
                    if plen > orig_span_len + 0.65:
                        continue
                    if _pt_to_polyline_dist(bx, by, span_poly) > _eff_mdev:
                        continue
                    same_side = 0 if (_t * _proj_a > 0.0) else 1
                    cand_polys.append((0, same_side, plen, pts))

                # Priority 2: 2-bend A -> inter -> B -> Ept when cur_bends >= 2 (or acute entry)
                if cur_bends >= 2 or not _is_side_entry:
                    _signs = (1.0, -1.0) if _proj_a >= 0.0 else (-1.0, 1.0)
                    _t_out_pad = max(0.35, _pad_h_short + 0.08)
                    if _is_side_entry:
                        _t_mags = tuple(sorted({round(v, 3) for v in (0.35, 0.40, 0.45, 0.50, 0.60, 0.75, 0.90, _t_out_pad, _t_out_pad + 0.20)}))
                    else:
                        _t_mags = tuple(sorted({round(v, 3) for v in (0.35, 0.45, 0.60, _t_out_pad, _t_out_pad + 0.15, _t_out_pad + 0.35, 0.30)}))
                    _max_b_p2 = cur_bends if (_is_side_entry or cur_bends == 0) else max(cur_bends, 2)
                    _len_slack_p2 = max(0.65, _pad_h_short + 0.30) if not _is_side_entry else 0.65
                    for tm in _t_mags:
                        for sgn in _signs:
                            _t = sgn * tm
                            bx = Ept[0] + _t * nx
                            by = Ept[1] + _t * ny
                            if _redo_pt_pad_d(bx, by, pad, layer=layer) <= 0.02:
                                continue
                            _inters_p2 = list(_octolinear_intermediates(A, (bx, by)))
                            if not _is_side_entry and tm >= 0.35 and abs(bx - A[0]) > 0.05 and abs(by - A[1]) > 0.05:
                                # Axis-aligned L-elbows preserve collinearity with orthogonal approach legs
                                _inters_p2.append([(A[0], by)])
                                _inters_p2.append([(bx, A[1])])
                            for inter in _inters_p2:
                                pts = [A] + inter + [(bx, by), Ept]
                                if _poly_has_hook(pts):
                                    continue
                                new_b = _polyline_bends(pts)
                                if new_b > _max_b_p2:
                                    continue
                                if new_b > cur_bends and tm < 0.35:
                                    continue
                                plen = _poly_length(pts)
                                if plen > orig_span_len + _len_slack_p2:
                                    continue
                                if any(_pt_to_polyline_dist(pts[q][0], pts[q][1], span_poly) > _eff_mdev
                                       for q in range(1, len(pts) - 1)):
                                    continue
                                # Preserve jog-cleanliness: no new bend pair closer than jw
                                # (for acute acid-trap entries, a clean >=1.2mm chamfered leg is legal)
                                if len(pts) > 3:
                                    jw = max(2.0, 8.0 * w) if _is_side_entry else 1.2
                                    bend_pos = []
                                    for q in range(1, len(pts) - 1):
                                        aa = math.degrees(math.atan2(pts[q][1] - pts[q - 1][1], pts[q][0] - pts[q - 1][0])) % 180.0
                                        bb = math.degrees(math.atan2(pts[q + 1][1] - pts[q][1], pts[q + 1][0] - pts[q][0])) % 180.0
                                        if _angle_between(aa, bb) > 2.0:
                                            bend_pos.append(q)
                                    bad_j = False
                                    for bi in range(len(bend_pos)):
                                        for bj in range(bi + 1, len(bend_pos)):
                                            dd = sum(math.hypot(pts[q + 1][0] - pts[q][0], pts[q + 1][1] - pts[q][1])
                                                     for q in range(bend_pos[bi], bend_pos[bj]))
                                            if dd < jw:
                                                bad_j = True
                                                break
                                        if bad_j:
                                            break
                                    if bad_j:
                                        continue
                                same_side = 0 if (_t * _proj_a > 0.0) else 1
                                cand_polys.append((1 if new_b <= cur_bends else 2, same_side, plen, pts))

                if not cand_polys:
                    continue
                cand_polys.sort(key=lambda item: (item[0], item[1], item[2]))

                win_rem_ids = {id(ws) for ws in win_segs}
                kept_same_layer = ([s for s in by_layer[layer]
                                    if id(s) not in net_removed_ids and id(s) not in win_rem_ids]
                                   + [s for s in net_added if s.layer == layer])
                # Codex Blocker 5: inspect retained same-layer tracks against the ORIGINAL window
                # at actual segment widths; reject interior T-taps and record terminal contacts.
                from pcb_modification import _seg_seg_min_dist as _rd_ss_d
                _term_contacts_A = []
                _term_contacts_E = []
                _win_t_tap_blocked = False
                for _osg in kept_same_layer:
                    _owh = (_osg.width if _osg.width > 0 else w) * 0.5
                    _hit_any = False
                    _hit_int = False
                    for _iw, _ws in enumerate(win_segs):
                        _wsh = win_ws[_iw] * 0.5
                        if _rd_ss_d(_osg.start_x, _osg.start_y, _osg.end_x, _osg.end_y,
                                    _ws.start_x, _ws.start_y, _ws.end_x, _ws.end_y) <= _owh + _wsh + 1e-4:
                            _hit_any = True
                            _at_a_os = (_iw == 0
                                        and _redo_pt_seg_d(A[0], A[1], _osg.start_x, _osg.start_y,
                                                           _osg.end_x, _osg.end_y) <= _owh + _wsh + 1e-4)
                            _at_e_os = (_iw == len(win_segs) - 1
                                        and _redo_pt_seg_d(Ept[0], Ept[1], _osg.start_x, _osg.start_y,
                                                           _osg.end_x, _osg.end_y) <= _owh + _wsh + 1e-4)
                            if not (_at_a_os or _at_e_os):
                                _hit_int = True
                                break
                    if _hit_int:
                        _win_t_tap_blocked = True
                        break
                    if _hit_any:
                        if _redo_pt_seg_d(A[0], A[1], _osg.start_x, _osg.start_y,
                                          _osg.end_x, _osg.end_y) <= _owh + w_first * 0.5 + 1e-4:
                            _term_contacts_A.append((_osg, _owh))
                        if _redo_pt_seg_d(Ept[0], Ept[1], _osg.start_x, _osg.start_y,
                                          _osg.end_x, _osg.end_y) <= _owh + w_last * 0.5 + 1e-4:
                            _term_contacts_E.append((_osg, _owh))
                if _win_t_tap_blocked:
                    continue

                for _use_desc in _tiers:
                    _c_tier = (_mid_clr_rd if _use_desc == 'mid' else (_eff_redo if _use_desc else clr))
                    _nc_tier = _nc_eff_redo if _use_desc else _nc_cfg
                    for _, _, _, pts in cand_polys:
                        if _pad_A_was_good and not _pad_face_ok(_pad_at_A, pts):
                            continue
                        # Interior elbows strictly outside same-layer same-net pads & vias
                        _elb_ok = True
                        for q in range(1, len(pts) - 1):
                            px_q, py_q = pts[q]
                            if _redo_pt_pad_d(px_q, py_q, pad, layer=layer) <= 0.02:
                                _elb_ok = False
                                break
                            if any(math.hypot(px_q - _v.x, py_q - _v.y) <= _vr + 0.02 for (_v, _vr) in lyr_vias):
                                _elb_ok = False
                                break
                            if any(_redo_pt_pad_d(px_q, py_q, _p2, layer=layer) <= 0.02 for (_p2, _, _) in _other_pads_near):
                                _elb_ok = False
                                break
                        if not _elb_ok:
                            continue
                        new_segs = []
                        ok = True
                        _narrow_used = 0.0
                        for q in range(len(pts) - 1):
                            _ql = math.hypot(pts[q + 1][0] - pts[q][0], pts[q + 1][1] - pts[q][1])
                            if _ql < 1e-5:
                                ok = False
                                break
                            if _is_mixed_w_rd:
                                # Preserve wide trunk width; allow narrow collar width only on segments
                                # that need it and within the original narrow copper budget.
                                if _exact_clears_tier(pts[q][0], pts[q][1], pts[q + 1][0], pts[q + 1][1],
                                                      layer, nid, w_max, _use_desc):
                                    _wq = w_max
                                elif (_narrow_used + _ql <= _orig_narrow_mm_rd + 1e-6
                                      and _exact_clears_tier(pts[q][0], pts[q][1], pts[q + 1][0], pts[q + 1][1],
                                                             layer, nid, w_min, _use_desc)):
                                    _wq = w_min
                                    _narrow_used += _ql
                                else:
                                    ok = False
                                    break
                            else:
                                _wq = w
                            new_segs.append(Segment(
                                start_x=pts[q][0], start_y=pts[q][1],
                                end_x=pts[q + 1][0], end_y=pts[q + 1][1],
                                width=_wq, layer=layer, net_id=nid))
                        if not ok or not new_segs:
                            continue
                        # Verify terminal contact preserved at actual new widths & no sweep over non-terminal vias/pads
                        _sweep_ok = True
                        _nw0 = new_segs[0].width * 0.5
                        _nwN = new_segs[-1].width * 0.5
                        for _v, _vr in lyr_vias:
                            _at_a = math.hypot(_v.x - A[0], _v.y - A[1]) <= _vr + w_first * 0.5 + 1e-4
                            _at_e = math.hypot(_v.x - Ept[0], _v.y - Ept[1]) <= _vr + w_last * 0.5 + 1e-4
                            if _at_a and math.hypot(_v.x - A[0], _v.y - A[1]) > _vr + _nw0 - 1e-4:
                                _sweep_ok = False
                                break
                            if _at_e and math.hypot(_v.x - Ept[0], _v.y - Ept[1]) > _vr + _nwN - 1e-4:
                                _sweep_ok = False
                                break
                            for _idx_n, ns in enumerate(new_segs):
                                if (_at_a and _idx_n == 0) or (_at_e and _idx_n == len(new_segs) - 1):
                                    continue
                                if _redo_pt_seg_d(_v.x, _v.y, ns.start_x, ns.start_y, ns.end_x, ns.end_y) <= _vr + ns.width * 0.5 + 0.025:
                                    _sweep_ok = False
                                    break
                            if not _sweep_ok:
                                break
                        if _sweep_ok:
                            # Codex Blocker 9: require exact physical contact of new terminal
                            # segment capsule with target pad copper on `layer` (no 0.05mm air gap).
                            if _redo_seg_pad_d(new_segs[-1], pad, copper_layers=_redo_cu_layers, fail_closed_contact=True) > _nwN - 1e-4:
                                _sweep_ok = False
                        if _sweep_ok and _term_contacts_A:
                            _ns0 = new_segs[0]
                            for _osg, _owh in _term_contacts_A:
                                if _rd_ss_d(_osg.start_x, _osg.start_y, _osg.end_x, _osg.end_y,
                                            _ns0.start_x, _ns0.start_y, _ns0.end_x, _ns0.end_y) > _owh + _nw0 - 1e-4:
                                    _sweep_ok = False
                                    break
                        if _sweep_ok and _term_contacts_E:
                            _nsN = new_segs[-1]
                            for _osg, _owh in _term_contacts_E:
                                if _rd_ss_d(_osg.start_x, _osg.start_y, _osg.end_x, _osg.end_y,
                                            _nsN.start_x, _nsN.start_y, _nsN.end_x, _nsN.end_y) > _owh + _nwN - 1e-4:
                                    _sweep_ok = False
                                    break
                        if _sweep_ok:
                            for _p2, _at_a, _at_e in _other_pads_near:
                                if _at_a and _redo_seg_pad_d(new_segs[0], _p2, copper_layers=_redo_cu_layers, fail_closed_contact=True) > _nw0 - 1e-4:
                                    _sweep_ok = False
                                    break
                                if _at_e and _redo_seg_pad_d(new_segs[-1], _p2, copper_layers=_redo_cu_layers, fail_closed_contact=True) > _nwN - 1e-4:
                                    _sweep_ok = False
                                    break
                                for _idx_n, ns in enumerate(new_segs):
                                    if (_at_a and _idx_n == 0) or (_at_e and _idx_n == len(new_segs) - 1):
                                        continue
                                    if _redo_seg_pad_d(ns, _p2, copper_layers=_redo_cu_layers) <= ns.width * 0.5 + 0.025:
                                        _sweep_ok = False
                                        break
                                if not _sweep_ok:
                                    break
                        if not _sweep_ok:
                            continue
                        if not _same_net_segments_clean(new_segs, kept_same_layer, (A, Ept)):
                            continue
                        for ns in new_segs:
                            if not _is_mixed_w_rd:
                                if not _exact_clears_tier(ns.start_x, ns.start_y, ns.end_x, ns.end_y, layer, nid, ns.width, _use_desc):
                                    ok = False
                                    break
                            if not _clears_extra_foreign(
                                    extra_foreign, layer, nid,
                                    ns.start_x, ns.start_y, ns.end_x, ns.end_y,
                                    ns.width, _c_tier, net_clearances=_nc_tier, config=config,
                                    pcb_data=pcb_data):
                                ok = False
                                break
                        if not ok:
                            continue
                        if _redo_fg_by_layer.get(layer):
                            if _redo_fg_degrades(
                                    _redo_fg_by_layer[layer], nid,
                                    win_segs, new_segs,
                                    _c_tier, net_clearances=_nc_tier, config=config, layer=layer):
                                continue
                        chosen_win = (win_segs, (A, Ept), layer)
                        chosen_new = new_segs
                        break
                    if chosen_new is not None:
                        break
                if chosen_new is not None:
                    break

            if chosen_win is None or chosen_new is None:
                continue
            win_segs, _anc_pair, _wlyr = chosen_win
            for ws in win_segs:
                net_removed_ids.add(id(ws))
            net_added.extend(chosen_new)
            pad_edit_log.append((win_segs, chosen_new, _anc_pair, _wlyr))

        if not net_added:
            continue
        rem_segs = [s for s in net_segs_all if id(s) in net_removed_ids]
        _ng_cache_rd = {}
        if not _net_gate_passes(nid, net_segs_all, vias, pads,
                                zones, net_removed_ids, net_added, pcb_data,
                                before_cache=_ng_cache_rd):
            if len(pad_edit_log) <= 1:
                continue
            # Replay independent pad-entry edits one-by-one so 1 bad pad never drops others
            _work_all = list(net_segs_all)
            _work_ids = {id(s) for s in _work_all}
            _replayed = False
            for _er_list, _ea_list, _e_anc, _e_lyr in pad_edit_log:
                _er_ids = {id(s) for s in _er_list}
                if not _er_ids.issubset(_work_ids):
                    continue
                _work_other_l = [s for s in _work_all if s.layer == _e_lyr and id(s) not in _er_ids]
                if not _same_net_segments_clean(_ea_list, _work_other_l, _e_anc):
                    continue
                if not _net_gate_passes(nid, _work_all, vias, pads, zones,
                                        _er_ids, _ea_list, pcb_data,
                                        before_cache=_ng_cache_rd):
                    continue
                _work_all = [s for s in _work_all if id(s) not in _er_ids] + _ea_list
                _work_ids = (_work_ids - _er_ids) | {id(s) for s in _ea_list}
                _la_rd = _ng_cache_rd.pop('_last_after', None)
                _prev_hh_rd = _ng_cache_rd.get('_has_higher_pour')
                _prev_hpl_rd = _ng_cache_rd.get('_higher_pour_layers')
                _prev_hpi_rd = _ng_cache_rd.get('_higher_pour_info')
                _prev_wb_rd = _ng_cache_rd.get('_warmed_base')
                _prev_psig_rd = _ng_cache_rd.get('_pv_pcb_sig')
                _prev_rsig_rd = _ng_cache_rd.get('_pv_rules_sig')
                _prev_osc_rd = _ng_cache_rd.get('_other_segs_cache')
                _prev_used_cv_rd = bool(_ng_cache_rd.get('_last_trial_used_cv', False))
                _prev_cv_rd = _ng_cache_rd.get('_cv') if _prev_used_cv_rd else None
                _prev_cvhs_rd = _ng_cache_rd.get('_cv_hp_sig') if _prev_used_cv_rd else None
                _prev_tv_rd = _ng_cache_rd.get('_prev_trial_view')
                if not _prev_used_cv_rd:
                    _ltv_rd = _ng_cache_rd.get('_last_trial_view')
                    if _ltv_rd is not None:
                        _ltv_rd._base = pcb_data
                        _prev_tv_rd = _ltv_rd
                _prev_pi_rd = _ng_cache_rd.get('_ng_pad_info')
                _prev_vi_rd = _ng_cache_rd.get('_ng_via_info')
                _prev_vl_rd = _ng_cache_rd.get('_ng_via_len')
                _ng_cache_rd = {}
                if _la_rd is not None:
                    _ng_cache_rd['cyc'] = _la_rd[1]
                    if _la_rd[0] is not None:
                        _ng_cache_rd['conn'] = _la_rd[0]
                    if _la_rd[2] is not None:
                        _ng_cache_rd['rank'] = _la_rd[2]
                if _prev_hh_rd is not None:
                    _ng_cache_rd['_has_higher_pour'] = _prev_hh_rd
                if _prev_hpl_rd is not None:
                    _ng_cache_rd['_higher_pour_layers'] = _prev_hpl_rd
                if _prev_hpi_rd is not None:
                    _ng_cache_rd['_higher_pour_info'] = _prev_hpi_rd
                if _prev_wb_rd is not None:
                    _ng_cache_rd['_warmed_base'] = _prev_wb_rd
                if _prev_psig_rd is not None:
                    _ng_cache_rd['_pv_pcb_sig'] = _prev_psig_rd
                if _prev_rsig_rd is not None:
                    _ng_cache_rd['_pv_rules_sig'] = _prev_rsig_rd
                if _prev_osc_rd is not None:
                    _ng_cache_rd['_other_segs_cache'] = _prev_osc_rd
                if _prev_cv_rd is not None:
                    _ng_cache_rd['_cv'] = _prev_cv_rd
                if _prev_cvhs_rd is not None:
                    _ng_cache_rd['_cv_hp_sig'] = _prev_cvhs_rd
                if _prev_tv_rd is not None:
                    _ng_cache_rd['_prev_trial_view'] = _prev_tv_rd
                if _prev_pi_rd is not None:
                    _ng_cache_rd['_ng_pad_info'] = _prev_pi_rd
                if _prev_vi_rd is not None:
                    _ng_cache_rd['_ng_via_info'] = _prev_vi_rd
                    _ng_cache_rd['_ng_via_len'] = _prev_vl_rd
                _replayed = True
            if not _replayed:
                continue
            _orig_all_ids = {id(x) for x in net_segs_all}
            rem_segs = [s for s in net_segs_all if id(s) not in _work_ids]
            net_added = [s for s in _work_all if id(s) not in _orig_all_ids]
            if not rem_segs or not net_added:
                continue

        removed.extend(rem_segs)
        added.extend(net_added)
        nets_changed.add(nid)
        _r_ids_rd = {id(s) for s in rem_segs}
        _segs_by_net_rd[nid] = [s for s in _segs_by_net_rd.get(nid, ()) if id(s) not in _r_ids_rd] + net_added
        live_redo_segs = [s for s in live_redo_segs if id(s) not in _r_ids_rd] + net_added
        from pcb_modification import bump_copper_epoch as _rd_bump_ep
        pcb_data.segments = live_redo_segs
        _redo_mutated = True
        _rd_bump_ep(pcb_data)
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        if spatial_adapter is not None and spatial_adapter.available:
            spatial_adapter.apply_splice(rem_segs, net_added)
        else:
            _exact_clears_nom = make_fast_exact_segment_clearance_checker(
                pcb_data, clearance=clr, net_clearances=_nc_cfg,
                board_edge_clearance=bec, config=config,
                spatial_adapter=spatial_adapter)
            _exact_clears_eff_holder[0] = None
            _exact_clears_eff_holder[1] = None
    finally:
        if _redo_mutated:
            from pcb_modification import bump_copper_epoch as _rd_bump_ep
            pcb_data.segments = saved_redo_segs
            _rd_bump_ep(pcb_data)
            if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            if spatial_adapter is not None:
                spatial_adapter.sync_from_pcb(pcb_data, force=True)
        try:
            del pcb_data._beautify_clr
            pcb_data.__dict__.pop('_beautify_nc', None)
        except AttributeError:
            pass
    return removed, added

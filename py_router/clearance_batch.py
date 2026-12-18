"""Batched clearance kernels (Phase 2.5 Task 2).

Vectorized analogues of the single-segment _seg_foreign_* kernels in
single_ended_routing.py. They evaluate a SET of segments against the foreign
obstacles in ONE set of numpy matrix ops (broadcasting N segments x M
obstacles), returning an array of per-segment distances -- bit-for-bit the
same exact geometry as calling the single-segment kernel once per segment.
Used by the smooth candidate loop to evaluate candidate sets in batches
instead of one clears() call per candidate from Python.
"""

import math
import numpy as np

from single_ended_routing import (
    _FOREIGN_PAD_WINDOW,
    _foreign_pad_arrays,
    _foreign_seg_arrays,
    _foreign_via_arrays,
    _foreign_hole_capsules,
    _custom_pad_min_dist,
)


def _capsule_batch_dist(x1s, y1s, x2s, y2s, ax, ay, bx, by):
    """Exact distance from each of N query segments to each of M capsule AXIS
    segments -- the batched analogue of _seg_capsule_axis_dist. Returns an
    (N,M) array of segment-to-segment distances (0 on proper crossing)."""
    def pt_to_capsule(px, py):
        # distance from N query points to M capsule axes -> (N,M)
        dx = bx - ax; dy = by - ay
        L2 = dx * dx + dy * dy
        safe = np.where(L2 > 0, L2, 1.0)
        t = np.clip(((px[:, None] - ax[None, :]) * dx[None, :] +
                     (py[:, None] - ay[None, :]) * dy[None, :]) / safe[None, :],
                    0.0, 1.0)
        return np.hypot(px[:, None] - (ax[None, :] + t * dx[None, :]),
                        py[:, None] - (ay[None, :] + t * dy[None, :]))

    def capsule_pt_to_seg(px, py):
        # distance from M capsule-endpoint points to N query segments -> (N,M)
        sdx = x2s - x1s; sdy = y2s - y1s
        L2 = sdx * sdx + sdy * sdy
        safe = np.where(L2 > 0, L2, 1.0)[:, None]
        t = np.clip(((px[None, :] - x1s[:, None]) * sdx[:, None] +
                     (py[None, :] - y1s[:, None]) * sdy[:, None]) / safe,
                    0.0, 1.0)
        return np.hypot(px[None, :] - (x1s[:, None] + t * sdx[:, None]),
                        py[None, :] - (y1s[:, None] + t * sdy[:, None]))

    d = np.minimum(capsule_pt_to_seg(ax, ay), capsule_pt_to_seg(bx, by))
    d = np.minimum(d, pt_to_capsule(x1s, y1s))
    d = np.minimum(d, pt_to_capsule(x2s, y2s))
    sdx = x2s - x1s; sdy = y2s - y1s
    hdx = bx - ax; hdy = by - ay
    o1 = sdx[:, None] * (ay[None, :] - y1s[:, None]) - sdy[:, None] * (ax[None, :] - x1s[:, None])
    o2 = sdx[:, None] * (by[None, :] - y1s[:, None]) - sdy[:, None] * (bx[None, :] - x1s[:, None])
    o3 = hdx[None, :] * (y1s[:, None] - ay[None, :]) - hdy[None, :] * (x1s[:, None] - ax[None, :])
    o4 = hdx[None, :] * (y2s[:, None] - ay[None, :]) - hdy[None, :] * (x2s[:, None] - ax[None, :])
    crossing = (o1 * o2 < 0) & (o3 * o4 < 0)
    return np.where(crossing, 0.0, d)


def _seg_foreign_pad_dist_batch(pcb_data, net_ids, x1s, y1s, x2s, y2s, layer,
                                base_clearance=None, net_clearances=None,
                                window=_FOREIGN_PAD_WINDOW, arrays=None):
    """Batched _seg_foreign_pad_dist: per-segment min foreign-pad edge distance.

    arrays optionally supplies a PRE-WINDOWED (nids_pad, cx, cy, hx, hy,
    crr_, rc_, rs_, ex_, ey_, plc_, custom) tuple -- a subset of the full-layer
    arrays that still contains every obstacle whose bbox can reach within
    window of ANY query segment (a superset of each segment's own near mask).
    The result is bit-for-bit identical to scanning the full arrays; the
    subset only shrinks the matrix ops. When None, the full cached arrays are
    used (the historical behaviour)."""
    nids_arr = np.asarray(net_ids)
    N = len(x1s)
    if arrays is None:
        nids_pad, cx, cy, hx, hy, crr_, rc_, rs_, ex_, ey_, plc_, custom = \
            _foreign_pad_arrays(pcb_data, layer)
    else:
        (nids_pad, cx, cy, hx, hy, crr_, rc_, rs_, ex_, ey_, plc_, custom) = arrays
    best_custom = np.full(N, 1e9)
    if custom:
        for i in range(N):
            n = max(2, int(math.hypot(x2s[i] - x1s[i], y2s[i] - y1s[i]) / 0.02) + 1)
            _t = np.linspace(0.0, 1.0, n + 1)
            sx = x1s[i] + (x2s[i] - x1s[i]) * _t
            sy = y1s[i] + (y2s[i] - y1s[i]) * _t
            best_custom[i] = _custom_pad_min_dist(
                custom, int(nids_arr[i]), list(zip(sx.tolist(), sy.tolist())),
                base_clearance, net_clearances=net_clearances, window=window)
    if cx.size == 0:
        return best_custom
    R = window
    minx = np.minimum(x1s, x2s); maxx = np.maximum(x1s, x2s)
    miny = np.minimum(y1s, y2s); maxy = np.maximum(y1s, y2s)
    near = ((cx[None, :] + ex_[None, :] >= minx[:, None] - R) &
            (cx[None, :] - ex_[None, :] <= maxx[:, None] + R) &
            (cy[None, :] + ey_[None, :] >= miny[:, None] - R) &
            (cy[None, :] - ey_[None, :] <= maxy[:, None] + R) &
            (nids_pad[None, :] != nids_arr[:, None]))
    any_col = near.any(axis=0)
    if not any_col.any():
        return best_custom
    any_row = near.any(axis=1)
    near_c = near[any_row][:, any_col]
    rx1s = x1s[any_row]; ry1s = y1s[any_row]
    rx2s = x2s[any_row]; ry2s = y2s[any_row]
    nids_pad_c = nids_pad[any_col]
    cx_c = cx[any_col]; cy_c = cy[any_col]
    hx_c = hx[any_col]; hy_c = hy[any_col]
    crr_c = crr_[any_col]; rc_c = rc_[any_col]; rs_c = rs_[any_col]
    plc_c = plc_[any_col]
    ddx1 = rx1s[:, None] - cx_c[None, :]; ddy1 = ry1s[:, None] - cy_c[None, :]
    ddx2 = rx2s[:, None] - cx_c[None, :]; ddy2 = ry2s[:, None] - cy_c[None, :]
    frc = rc_c[None, :]; frs = rs_c[None, :]
    lx1 = ddx1 * frc + ddy1 * frs; ly1 = -ddx1 * frs + ddy1 * frc
    lx2 = ddx2 * frc + ddy2 * frs; ly2 = -ddx2 * frs + ddy2 * frc
    ihx = hx_c[None, :] - crr_c[None, :]; ihy = hy_c[None, :] - crr_c[None, :]

    def _pt_seg(px_, py_):
        _dx = lx2 - lx1; _dy = ly2 - ly1
        _L2 = _dx * _dx + _dy * _dy
        _safe = np.where(_L2 > 0, _L2, 1.0)
        _t = np.clip(((px_ - lx1) * _dx + (py_ - ly1) * _dy) / _safe, 0.0, 1.0)
        return np.hypot(px_ - (lx1 + _t * _dx), py_ - (ly1 + _t * _dy))

    c1x = -ihx; c1y = -ihy; c2x = ihx; c2y = -ihy
    c3x = ihx; c3y = ihy; c4x = -ihx; c4y = ihy

    def _pe(px_, py_, exa_, eya_, exb_, eyb_):
        _dex = exb_ - exa_; _dey = eyb_ - eya_
        _L = _dex * _dex + _dey * _dey
        _safe = np.where(_L > 0, _L, 1.0)
        _t = np.clip(((px_ - exa_) * _dex + (py_ - eya_) * _dey) / _safe, 0.0, 1.0)
        return np.hypot(px_ - (exa_ + _t * _dex), py_ - (eya_ + _t * _dey))

    dc1 = _pt_seg(c1x, c1y); dc2 = _pt_seg(c2x, c2y)
    dc3 = _pt_seg(c3x, c3y); dc4 = _pt_seg(c4x, c4y)
    eA0 = _pe(lx1, ly1, c1x, c1y, c2x, c2y); eA1 = _pe(lx1, ly1, c2x, c2y, c3x, c3y)
    eA2 = _pe(lx1, ly1, c3x, c3y, c4x, c4y); eA3 = _pe(lx1, ly1, c4x, c4y, c1x, c1y)
    eB0 = _pe(lx2, ly2, c1x, c1y, c2x, c2y); eB1 = _pe(lx2, ly2, c2x, c2y, c3x, c3y)
    eB2 = _pe(lx2, ly2, c3x, c3y, c4x, c4y); eB3 = _pe(lx2, ly2, c4x, c4y, c1x, c1y)
    d_e1 = np.minimum(np.minimum(dc1, dc2), np.minimum(eA0, eB0))
    d_e2 = np.minimum(np.minimum(dc2, dc3), np.minimum(eA1, eB1))
    d_e3 = np.minimum(np.minimum(dc3, dc4), np.minimum(eA2, eB2))
    d_e4 = np.minimum(np.minimum(dc4, dc1), np.minimum(eA3, eB3))
    d_inner = np.minimum(np.minimum(d_e1, d_e2), np.minimum(d_e3, d_e4))

    sdx = lx2 - lx1; sdy = ly2 - ly1

    def _cross(exa_, eya_, exb_, eyb_):
        hdx_ = exb_ - exa_; hdy_ = eyb_ - eya_
        oo1 = sdx * (eya_ - ly1) - sdy * (exa_ - lx1)
        oo2 = sdx * (eyb_ - ly1) - sdy * (exb_ - lx1)
        oo3 = hdx_ * (ly1 - eya_) - hdy_ * (lx1 - exa_)
        oo4 = hdx_ * (ly2 - eya_) - hdy_ * (lx2 - exa_)
        return (oo1 * oo2 < 0) & (oo3 * oo4 < 0)

    crs = (_cross(c1x, c1y, c2x, c2y) | _cross(c2x, c2y, c3x, c3y) |
           _cross(c3x, c3y, c4x, c4y) | _cross(c4x, c4y, c1x, c1y))
    import os as _dbg2
    if _dbg2.environ.get('CB_DEBUG'):
        print('DBG shapes: lx1', lx1.shape, 'ihx', ihx.shape,
              'dc1', dc1.shape, 'eA0', eA0.shape,
              'd_e1', d_e1.shape, 'd_inner', d_inner.shape,
              'crs', crs.shape)
    d_inner = np.where(crs, 0.0, d_inner)
    in1 = (lx1 >= -ihx) & (lx1 <= ihx) & (ly1 >= -ihy) & (ly1 <= ihy)
    in2 = (lx2 >= -ihx) & (lx2 <= ihx) & (ly2 >= -ihy) & (ly2 <= ihy)
    d_inner = np.where(in1 | in2, 0.0, d_inner)
    d = d_inner - crr_c[None, :]
    if base_clearance is not None:
        excess = np.maximum(plc_c[None, :] - base_clearance, 0.0)
        if net_clearances:
            fcls = np.array([max(0.0,
                                 net_clearances.get(int(f), base_clearance) - base_clearance)
                             for f in nids_pad_c], dtype=float)
            excess = np.maximum(excess, fcls[None, :])
        d = d - excess
    d = np.where(near_c, d, np.inf)
    res = np.full(N, np.inf)
    res[any_row] = np.min(d, axis=1)
    return np.minimum(res, best_custom)


def _seg_foreign_seg_dist_batch(pcb_data, net_ids, x1s, y1s, x2s, y2s, layer,
                                net_clearances=None, base_clearance=0.0,
                                track_clearances=None,
                                window=_FOREIGN_PAD_WINDOW, arrays=None):
    """Batched _seg_foreign_seg_dist: per-segment min foreign seg/via edge distance.

    arrays optionally supplies a PRE-WINDOWED (nid_fs_, fax_, fay_, fbx_,
    fby_, fhw_) tuple -- a superset of every segment's own near mask (see
    _seg_foreign_pad_dist_batch). Bit-for-bit identical result; only the matrix
    size shrinks."""
    nids_arr = np.asarray(net_ids)
    N = len(x1s)
    if arrays is None:
        nid_fs_, fax_, fay_, fbx_, fby_, fhw_ = _foreign_seg_arrays(pcb_data, layer)
    else:
        (nid_fs_, fax_, fay_, fbx_, fby_, fhw_) = arrays
    if nid_fs_.size == 0:
        return np.full(N, 1e9)
    R = window
    fminx = np.minimum(fax_, fbx_) - fhw_; fmaxx = np.maximum(fax_, fbx_) + fhw_
    fminy = np.minimum(fay_, fby_) - fhw_; fmaxy = np.maximum(fay_, fby_) + fhw_
    minx = np.minimum(x1s, x2s); maxx = np.maximum(x1s, x2s)
    miny = np.minimum(y1s, y2s); maxy = np.maximum(y1s, y2s)
    near = ((fmaxx[None, :] >= minx[:, None] - R) &
            (fminx[None, :] <= maxx[:, None] + R) &
            (fmaxy[None, :] >= miny[:, None] - R) &
            (fminy[None, :] <= maxy[:, None] + R) &
            (nid_fs_[None, :] != nids_arr[:, None]))
    any_col = near.any(axis=0)
    if not any_col.any():
        return np.full(N, 1e9)
    any_row = near.any(axis=1)
    near_c = near[any_row][:, any_col]
    d = _capsule_batch_dist(x1s[any_row], y1s[any_row], x2s[any_row], y2s[any_row],
                            fax_[any_col], fay_[any_col], fbx_[any_col], fby_[any_col]) - fhw_[any_col][None, :]
    if net_clearances or track_clearances:
        fnid_fs_ = nid_fs_[any_col]
        _nc = net_clearances or {}
        _tc = track_clearances or {}
        excess_fs_ = np.array([max(0.0,
                                   max(_nc.get(int(f), base_clearance),
                                       _tc.get(int(f), 0.0)) - base_clearance)
                               for f in fnid_fs_], dtype=float)
        d = d - excess_fs_[None, :]
    d = np.where(near_c, d, np.inf)
    out = np.full(N, 1e9)
    res = np.min(d, axis=1)
    out[any_row] = np.where(np.isinf(res), 1e9, res)
    return out


def _seg_foreign_via_dist_batch(pcb_data, net_ids, x1s, y1s, x2s, y2s, layer,
                                net_clearances=None, base_clearance=0.0,
                                window=_FOREIGN_PAD_WINDOW, arrays=None):
    """Batched _seg_foreign_via_dist: per-segment min foreign-via edge distance.

    arrays optionally supplies a PRE-WINDOWED (nids_via_, cx_, cy_, rad_)
    tuple -- a superset of every segment's own near mask (see
    _seg_foreign_pad_dist_batch). Bit-for-bit identical result; only the matrix
    size shrinks."""
    nids_arr = np.asarray(net_ids)
    N = len(x1s)
    if arrays is None:
        nids_via_, cx_, cy_, rad_ = _foreign_via_arrays(pcb_data)
    else:
        (nids_via_, cx_, cy_, rad_) = arrays
    if cx_.size == 0:
        return np.full(N, 1e9)
    R = window
    mx = (x1s + x2s) / 2.0; my = (y1s + y2s) / 2.0
    near = ((np.abs(cx_[None, :] - mx[:, None]) <= R + np.abs(x2s - x1s)[:, None] / 2.0 + rad_[None, :]) &
            (np.abs(cy_[None, :] - my[:, None]) <= R + np.abs(y2s - y1s)[:, None] / 2.0 + rad_[None, :]) &
            (nids_via_[None, :] != nids_arr[:, None]))
    any_col = near.any(axis=0)
    if not any_col.any():
        return np.full(N, 1e9)
    any_row = near.any(axis=1)
    near_c = near[any_row][:, any_col]
    rx1s = x1s[any_row]; ry1s = y1s[any_row]
    rx2s = x2s[any_row]; ry2s = y2s[any_row]
    cx_c = cx_[any_col]; cy_c = cy_[any_col]; rad_c = rad_[any_col]
    dxv = rx2s - rx1s; dyv = ry2s - ry1s
    l2v = dxv * dxv + dyv * dyv
    l2safe = np.where(l2v > 0, l2v, 1.0)[:, None]
    tt = np.clip(((cx_c[None, :] - rx1s[:, None]) * dxv[:, None] +
                  (cy_c[None, :] - ry1s[:, None]) * dyv[:, None]) / l2safe,
                 0.0, 1.0)
    d = np.hypot(cx_c[None, :] - (rx1s[:, None] + tt * dxv[:, None]),
                 cy_c[None, :] - (ry1s[:, None] + tt * dyv[:, None])) - rad_c[None, :]
    zero = (l2v <= 0)[:, None]
    d = np.where(zero,
                 np.hypot(cx_c[None, :] - rx1s[:, None], cy_c[None, :] - ry1s[:, None]) - rad_c[None, :],
                 d)
    if net_clearances:
        fnid_via_ = nids_via_[any_col]
        excess_via_ = np.array([max(0.0,
                                    net_clearances.get(int(f), base_clearance) - base_clearance)
                                for f in fnid_via_], dtype=float)
        d = d - excess_via_[None, :]
    d = np.where(near_c, d, np.inf)
    out = np.full(N, 1e9)
    res = np.min(d, axis=1)
    out[any_row] = np.where(np.isinf(res), 1e9, res)
    return out


def _seg_foreign_hole_dist_batch(pcb_data, net_ids, x1s, y1s, x2s, y2s,
                                 window=_FOREIGN_PAD_WINDOW, arrays=None,
                                 base_clearance=None):
    """Batched _seg_foreign_hole_dist: per-segment min foreign NPTH-hole distance.

    arrays optionally supplies a PRE-WINDOWED (nid_h_, hax_, hay_, hbx_,
    hby_, hr_) tuple -- a superset of every segment's own near mask (see
    _seg_foreign_pad_dist_batch). Bit-for-bit identical result; only the matrix
    size shrinks."""
    nids_arr = np.asarray(net_ids)
    N = len(x1s)
    if arrays is None:
        _hraw = _foreign_hole_capsules(pcb_data)
    else:
        _hraw = arrays
    nid_h_, hax_, hay_, hbx_, hby_, hr_ = _hraw[:6]
    hlc_ = _hraw[6] if len(_hraw) > 6 else None
    if nid_h_.size == 0:
        return np.full(N, 1e9)
    R = window
    hminx = np.minimum(hax_, hbx_) - hr_; hmaxx = np.maximum(hax_, hbx_) + hr_
    hminy = np.minimum(hay_, hby_) - hr_; hmaxy = np.maximum(hay_, hby_) + hr_
    minx = np.minimum(x1s, x2s); maxx = np.maximum(x1s, x2s)
    miny = np.minimum(y1s, y2s); maxy = np.maximum(y1s, y2s)
    near = ((hmaxx[None, :] >= minx[:, None] - R) &
            (hminx[None, :] <= maxx[:, None] + R) &
            (hmaxy[None, :] >= miny[:, None] - R) &
            (hminy[None, :] <= maxy[:, None] + R) &
            (nid_h_[None, :] != nids_arr[:, None]))
    any_col = near.any(axis=0)
    if not any_col.any():
        return np.full(N, 1e9)
    any_row = near.any(axis=1)
    near_c = near[any_row][:, any_col]
    d = _capsule_batch_dist(x1s[any_row], y1s[any_row], x2s[any_row], y2s[any_row],
                            hax_[any_col], hay_[any_col], hbx_[any_col], hby_[any_col]) - hr_[any_col][None, :]
    if base_clearance is not None and hlc_ is not None:
        h_exc = np.maximum(hlc_[any_col] - base_clearance, 0.0)
        d = d - h_exc[None, :]
    d = np.where(near_c, d, np.inf)
    out = np.full(N, 1e9)
    res = np.min(d, axis=1)
    out[any_row] = np.where(np.isinf(res), 1e9, res)
    return out

# ---------------------------------------------------------------------------
# Incremental foreign-segment cache + feature-detected Rust SpatialClearanceIndex
# ---------------------------------------------------------------------------

def _get_rust_spatial_index_cls():
    """Feature-detect Track 4A's grid_router.SpatialClearanceIndex if compiled."""
    try:
        import grid_router
        return getattr(grid_router, 'SpatialClearanceIndex', None)
    except Exception:
        return None


def _compute_trusted_seg_sig(pcb_data):
    """Exact trusted signature matching single_ended_routing._foreign_seg_arrays
    when pcb_data._foreign_seg_arr_trust is True."""
    segs, vias = pcb_data.segments, pcb_data.vias
    tail = segs[-1] if segs else None
    vtail = vias[-1] if vias else None
    return (
        len(segs), len(vias), id(segs), id(vias),
        getattr(pcb_data, '_copper_epoch', 0),
        (tail.start_x, tail.start_y, tail.end_x, tail.end_y,
         tail.layer, tail.width, tail.net_id) if tail is not None else None,
        (vtail.x, vtail.y, vtail.size, vtail.net_id) if vtail is not None else None,
    )


def _via_generation_sig(pcb_data):
    vias = pcb_data.vias
    vtail = vias[-1] if vias else None
    gfx_sig = tuple(
        (s.start_x, s.start_y, s.end_x, s.end_y, s.width, s.layer, s.net_id)
        for s in pcb_data.segments if getattr(s, 'graphic', False)
    )
    return (
        getattr(pcb_data, '_copper_epoch', 0),
        len(vias), id(vias),
        (vtail.x, vtail.y, vtail.size, vtail.net_id) if vtail is not None else None,
        gfx_sig,
    )


class _LayerSegBuffer:
    """Mutable per-layer numpy buffer with O(1) swap-with-last removal and
    amortized O(1) append. Graphic segments and vias live in the immutable
    prefix [0 .. n_fixed) so giftrows indices never shift across splices."""

    __slots__ = (
        'layer', 'n_fixed', 'count', 'cap',
        'nid', 'ax', 'ay', 'bx', 'by', 'hw',
        'bminx', 'bmaxx', 'bminy', 'bmaxy',
        'slot_to_id', 'id_to_slot', 'giftrows',
    )

    def __init__(self, layer, pcb_data, own_pad_nets):
        self.layer = layer
        fixed_segs = []
        dyn_segs = []
        for s in pcb_data.segments:
            if s.layer != layer:
                continue
            if getattr(s, 'graphic', False):
                fixed_segs.append(s)
            else:
                dyn_segs.append(s)
        vias = list(pcb_data.vias)
        g_rows, g_nets = [], []
        for i, s in enumerate(fixed_segs):
            lift = own_pad_nets.get(id(s))
            if lift:
                g_rows.append(i)
                g_nets.append(lift)
        self.giftrows = (g_rows, g_nets)
        self.n_fixed = len(fixed_segs) + len(vias)
        total = self.n_fixed + len(dyn_segs)
        cap = max(16, int(total * 1.5) + 16)
        self.cap = cap
        self.count = total
        self.nid = np.empty(cap, dtype=np.int64)
        self.ax = np.empty(cap, dtype=float)
        self.ay = np.empty(cap, dtype=float)
        self.bx = np.empty(cap, dtype=float)
        self.by = np.empty(cap, dtype=float)
        self.hw = np.empty(cap, dtype=float)
        self.bminx = np.empty(cap, dtype=float)
        self.bmaxx = np.empty(cap, dtype=float)
        self.bminy = np.empty(cap, dtype=float)
        self.bmaxy = np.empty(cap, dtype=float)
        self.slot_to_id = {}
        self.id_to_slot = {}

        idx = 0
        for s in fixed_segs:
            self._write_seg(idx, s)
            idx += 1
        for v in vias:
            r = (v.size if getattr(v, 'size', 0) and v.size > 0 else 0.0) / 2.0
            self.nid[idx] = v.net_id
            self.ax[idx] = v.x
            self.ay[idx] = v.y
            self.bx[idx] = v.x
            self.by[idx] = v.y
            self.hw[idx] = r
            self.bminx[idx] = v.x - r
            self.bmaxx[idx] = v.x + r
            self.bminy[idx] = v.y - r
            self.bmaxy[idx] = v.y + r
            idx += 1
        for s in dyn_segs:
            self._write_seg(idx, s)
            sid = id(s)
            self.slot_to_id[idx] = sid
            self.id_to_slot[sid] = idx
            idx += 1

    def _write_seg(self, idx, s):
        hw = (s.width if s.width > 0 else 0.0) / 2.0
        x1, y1, x2, y2 = s.start_x, s.start_y, s.end_x, s.end_y
        self.nid[idx] = s.net_id
        self.ax[idx] = x1
        self.ay[idx] = y1
        self.bx[idx] = x2
        self.by[idx] = y2
        self.hw[idx] = hw
        self.bminx[idx] = (x1 if x1 < x2 else x2) - hw
        self.bmaxx[idx] = (x1 if x1 > x2 else x2) + hw
        self.bminy[idx] = (y1 if y1 < y2 else y2) - hw
        self.bmaxy[idx] = (y1 if y1 > y2 else y2) + hw

    def _grow(self, min_cap):
        new_cap = max(self.cap * 2, min_cap)
        for attr in ('nid', 'ax', 'ay', 'bx', 'by', 'hw',
                     'bminx', 'bmaxx', 'bminy', 'bmaxy'):
            old = getattr(self, attr)
            nxt = np.empty(new_cap, dtype=old.dtype)
            nxt[:self.count] = old[:self.count]
            setattr(self, attr, nxt)
        self.cap = new_cap

    def remove_seg(self, seg_obj):
        sid = id(seg_obj)
        slot = self.id_to_slot.pop(sid, None)
        if slot is None:
            return
        last = self.count - 1
        self.slot_to_id.pop(slot, None)
        if slot != last:
            moved_id = self.slot_to_id.pop(last)
            self.nid[slot] = self.nid[last]
            self.ax[slot] = self.ax[last]
            self.ay[slot] = self.ay[last]
            self.bx[slot] = self.bx[last]
            self.by[slot] = self.by[last]
            self.hw[slot] = self.hw[last]
            self.bminx[slot] = self.bminx[last]
            self.bmaxx[slot] = self.bmaxx[last]
            self.bminy[slot] = self.bminy[last]
            self.bmaxy[slot] = self.bmaxy[last]
            self.slot_to_id[slot] = moved_id
            self.id_to_slot[moved_id] = slot
        self.count = last

    def add_seg(self, seg_obj):
        sid = id(seg_obj)
        if sid in self.id_to_slot:
            return
        if self.count >= self.cap:
            self._grow(self.count + 16)
        idx = self.count
        self._write_seg(idx, seg_obj)
        self.slot_to_id[idx] = sid
        self.id_to_slot[sid] = idx
        self.count = idx + 1

    def views(self):
        c = self.count
        arr = (self.nid[:c], self.ax[:c], self.ay[:c],
               self.bx[:c], self.by[:c], self.hw[:c])
        bbox = (self.bminx[:c], self.bmaxx[:c],
                self.bminy[:c], self.bmaxy[:c])
        return arr, bbox, self.giftrows


class IncrementalForeignSegCache:
    """Maintains per-layer foreign-segment numpy arrays incrementally across
    splice commits in smooth_octolinear_chains, avoiding O(N_board) full-layer
    rebuilds on every commit. Syncs directly into pcb_data._foreign_seg_arr_cache
    using _foreign_seg_arrays' exact trusted schema, and rebuilds automatically
    on any external epoch/via/graphic mutation (Codex R1 P1 #6, P2 #2)."""

    def __init__(self, pcb_data):
        from single_ended_routing import _cached_own_pad_nets
        self.pcb_data = pcb_data
        self._buffers = {}  # layer -> _LayerSegBuffer
        self._base_gen = _via_generation_sig(pcb_data)
        self._exp_seg_len = len(pcb_data.segments)
        self._exp_seg_id_sum = sum(map(id, pcb_data.segments))
        # Publish a valid (sig, {}) BEFORE calling _cached_own_pad_nets so
        # getattr(pcb_data, '_foreign_seg_arr_cache', (None,))[0] never sees None!
        self._sync_cache_dict()
        self._own_pad_nets = _cached_own_pad_nets(pcb_data)

    def _check_external_change(self, removed_segs=(), added_segs=()):
        cur_gen = _via_generation_sig(self.pcb_data)
        exp_len = self._exp_seg_len - len(removed_segs) + len(added_segs)
        exp_sum = (self._exp_seg_id_sum
                   - sum(map(id, removed_segs))
                   + sum(map(id, added_segs)))
        cur_segs = self.pcb_data.segments
        if (cur_gen != self._base_gen
                or len(cur_segs) != exp_len
                or sum(map(id, cur_segs)) != exp_sum):
            from single_ended_routing import _cached_own_pad_nets
            self._buffers.clear()
            self._base_gen = cur_gen
            self._exp_seg_len = len(cur_segs)
            self._exp_seg_id_sum = sum(map(id, cur_segs))
            self._sync_cache_dict()
            self._own_pad_nets = _cached_own_pad_nets(self.pcb_data)
            return True
        self._exp_seg_len = exp_len
        self._exp_seg_id_sum = exp_sum
        return False

    def _ensure_layer(self, layer):
        buf = self._buffers.get(layer)
        if buf is None:
            buf = _LayerSegBuffer(layer, self.pcb_data, self._own_pad_nets)
            self._buffers[layer] = buf
        return buf

    def _sync_cache_dict(self):
        sig = _compute_trusted_seg_sig(self.pcb_data)
        per_layer = {}
        for layer, buf in self._buffers.items():
            arr, bbox, gift = buf.views()
            per_layer[layer] = arr
            per_layer[(layer, 'bbox')] = bbox
            per_layer[(layer, 'giftrows')] = gift
        self.pcb_data._foreign_seg_arr_cache = (sig, per_layer)

    def ensure_layer_cached(self, layer):
        self._check_external_change()
        if layer not in self._buffers:
            self._ensure_layer(layer)
            self._sync_cache_dict()

    def apply_splice(self, removed_segs, added_segs):
        """Update affected layer buffers in O(len(removed) + len(added)) and
        re-publish zero-copy views into pcb_data._foreign_seg_arr_cache."""
        if self._check_external_change(removed_segs, added_segs):
            return
        for s in removed_segs:
            if getattr(s, 'graphic', False):
                self._buffers.clear()
                self._sync_cache_dict()
                return
            buf = self._buffers.get(s.layer)
            if buf is not None:
                buf.remove_seg(s)
        for s in added_segs:
            if getattr(s, 'graphic', False):
                self._buffers.clear()
                self._sync_cache_dict()
                return
            buf = self._buffers.get(s.layer)
            if buf is not None:
                buf.add_seg(s)
        self._sync_cache_dict()


class SpatialClearanceAdapter:
    """Feature-detected adapter for Track 4A's Rust grid_router.SpatialClearanceIndex.

    Exact Track 4A contract:
      - SpatialClearanceIndex(cell_size_mm=2.0)
      - add_segment(seg_id, net_id, layer, x1, y1, x2, y2, half_w)
      - remove_segment(seg_id)
      - add_pad(pad_id, net_id, layer, cx, cy, sx, sy, rot_deg, shape, corner_r)
      - add_via(via_id, net_id, layer_mask, x, y, half_d, drill_r)
      - min_foreign_seg_dist(net_id, layer, x1, y1, x2, y2, search_r) -> float
      - min_foreign_pad_dist(net_id, layer, x1, y1, x2, y2, search_r) -> float
      - min_foreign_via_dist(net_id, layer_bit, x1, y1, x2, y2, search_r) -> float

    Verdict-exact fast-path: returns None (falling back to exact numpy) whenever
    custom DRU pair rules, custom polygon pads (pad.polygons), graphic net ties,
    or per-class/local clearance excess bands apply (Codex R1 P1 #11, P2 #3).
    """

    def __init__(self, pcb_data, *, net_clearances=None, track_clearances=None,
                 base_clearance=0.0, config=None, cell_size_mm=2.0, index_cls=None):
        cls = index_cls if index_cls is not None else _get_rust_spatial_index_cls()
        self.available = cls is not None
        self._idx = None
        if not self.available:
            return
        from net_queries import expand_pad_layers
        from single_ended_routing import _cached_own_pad_nets

        cu_layers = list(
            getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
            or ['F.Cu', 'B.Cu']
        )
        self._layer_to_int = {nm: i for i, nm in enumerate(cu_layers)}
        self._idx = cls(float(cell_size_mm))
        self._seg_handles = {}
        self._next_seg_id = 1
        self._has_graphic_ties = False
        self._has_custom_pads = False
        # Defer to rule-aware exact checker when custom DRU rules or board-floored
        # pad overrides are active (Codex R1 P1 #11).
        _rules = getattr(config, 'rules', None) if config is not None else None
        _has_coupled = False
        if _rules is not None:
            _hc = getattr(_rules, 'has_coupled_rules', None)
            _has_coupled = bool(_hc() if callable(_hc) else _hc)
        self._has_unbounded_rules = bool(
            _rules is not None and (
                bool(getattr(_rules, 'rules', None))
                or _has_coupled
                or bool(getattr(_rules, 'board_min', None))
                or getattr(_rules, 'has_pair_rules', False)
                or getattr(_rules, 'custom_rules', None)
                or getattr(_rules, 'min_clearance', 0.0)
            )
        )
        self._max_pad_local_clr = 0.0
        self._max_net_clr = max((net_clearances or {}).values(), default=0.0)
        self._max_trk_clr = max((track_clearances or {}).values(), default=0.0)

        # Ensure _foreign_seg_arr_cache is not None before calling _cached_own_pad_nets
        if getattr(pcb_data, '_foreign_seg_arr_cache', None) is None:
            pcb_data._foreign_seg_arr_cache = (_compute_trusted_seg_sig(pcb_data), {})
        own_pad_nets = _cached_own_pad_nets(pcb_data)
        for s in pcb_data.segments:
            li = self._layer_to_int.get(s.layer)
            if li is None:
                continue
            if getattr(s, 'graphic', False) and own_pad_nets.get(id(s)):
                self._has_graphic_ties = True
            hw = (s.width if s.width > 0 else 0.0) / 2.0
            h = self._next_seg_id
            self._next_seg_id += 1
            self._seg_handles[id(s)] = h
            self._idx.add_segment(h, int(s.net_id), int(li),
                                  float(s.start_x), float(s.start_y),
                                  float(s.end_x), float(s.end_y), float(hw))

        pad_id = 1
        for nid, pads in (getattr(pcb_data, 'pads_by_net', None) or {}).items():
            for p in pads:
                if getattr(p, 'pad_type', '') == 'np_thru_hole':
                    continue
                if (getattr(p, 'polygons', None) or getattr(p, 'custom_polygons', None)
                        or getattr(p, 'shape', '') == 'custom'):
                    self._has_custom_pads = True
                    continue
                plc = float(getattr(p, 'local_clearance', 0.0) or 0.0)
                if plc > self._max_pad_local_clr:
                    self._max_pad_local_clr = plc
                # Match _foreign_pad_arrays layer policy verbatim via expand_pad_layers
                # (never over-index F&B.Cu plated pads onto inner layers — Codex R1 P2 #3).
                p_layers = expand_pad_layers(getattr(p, 'layers', None) or (), cu_layers)
                shape = str(getattr(p, 'shape', 'rect') or 'rect')
                if shape not in ('circle', 'oval', 'roundrect', 'rect'):
                    shape = 'rect'
                sx = float(getattr(p, 'size_x', 0.0) or 0.0)
                sy = float(getattr(p, 'size_y', 0.0) or 0.0)
                rot = float(getattr(p, 'rect_rotation', 0.0) or 0.0)
                rr = float(getattr(p, 'roundrect_rratio', 0.25) or 0.0)
                corner_r = min(sx, sy) * rr if shape == 'roundrect' else 0.0
                for pl in p_layers:
                    li = self._layer_to_int.get(pl)
                    if li is None:
                        continue
                    self._idx.add_pad(pad_id, int(nid), int(li),
                                      float(p.global_x), float(p.global_y),
                                      sx, sy, rot, shape, float(corner_r))
                pad_id += 1

        via_id = 1
        for v in pcb_data.vias:
            # Match _foreign_via_arrays / _foreign_seg_arrays conservative all-layer
            # policy (lmask=-1) so Rust and NumPy verdicts agree on blind/buried vias
            # (Codex R1 P2 #3).
            half_d = float((getattr(v, 'size', 0.0) or 0.0) / 2.0)
            drill_r = float((getattr(v, 'drill', 0.0) or 0.0) / 2.0)
            self._idx.add_via(via_id, int(v.net_id), -1,
                              float(v.x), float(v.y), half_d, drill_r)
            via_id += 1

    def apply_splice(self, removed_segs, added_segs):
        if not self.available or self._idx is None:
            return
        for s in removed_segs:
            h = self._seg_handles.pop(id(s), None)
            if h is not None:
                self._idx.remove_segment(h)
        for s in added_segs:
            li = self._layer_to_int.get(s.layer)
            if li is None:
                continue
            hw = (s.width if s.width > 0 else 0.0) / 2.0
            h = self._next_seg_id
            self._next_seg_id += 1
            self._seg_handles[id(s)] = h
            self._idx.add_segment(h, int(s.net_id), int(li),
                                  float(s.start_x), float(s.start_y),
                                  float(s.end_x), float(s.end_y), float(hw))

    def fast_copper_verdict(self, net_id, layer, x1, y1, x2, y2, w,
                            eff_clearance, search_r):
        """Return True (provably clears foreign pads/segs/vias), False (provably
        violates foreign pads/segs/vias), or None (must fall back to exact numpy).
        Does NOT evaluate NPTH holes, board edges, or keepouts."""
        if not self.available or self._idx is None:
            return None
        if self._has_graphic_ties or self._has_custom_pads or self._has_unbounded_rules:
            return None
        li = self._layer_to_int.get(layer)
        if li is None:
            return None
        req = eff_clearance + w / 2.0 - 1e-4
        sr = float(search_r)
        nid_i = int(net_id)
        fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)

        pd = float(self._idx.min_foreign_pad_dist(nid_i, li, fx1, fy1, fx2, fy2, sr))
        if pd < req:
            return False
        sd = float(self._idx.min_foreign_seg_dist(nid_i, li, fx1, fy1, fx2, fy2, sr))
        if sd < req:
            return False
        vd = float(self._idx.min_foreign_via_dist(nid_i, 1 << li, fx1, fy1, fx2, fy2, sr))
        if vd < req:
            return False

        pad_exc = max(0.0, max(self._max_pad_local_clr, self._max_net_clr) - eff_clearance)
        seg_exc = max(0.0, max(self._max_net_clr, self._max_trk_clr) - eff_clearance)
        via_exc = max(0.0, self._max_net_clr - eff_clearance)
        if (pd - pad_exc >= req and sd - seg_exc >= req and vd - via_exc >= req):
            return True
        return None

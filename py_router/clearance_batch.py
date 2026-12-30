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
try:
    from grid_router import segment_hits_keepout_rings as _rust_seg_hits_ko
except Exception:
    _rust_seg_hits_ko = None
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
    ihx = np.maximum(hx_c[None, :] - crr_c[None, :], 0.0); ihy = np.maximum(hy_c[None, :] - crr_c[None, :], 0.0)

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
        self._base_gfx_objs = tuple(
            s for s in pcb_data.segments if getattr(s, 'graphic', False)
        )
        self._exp_seg_len = len(pcb_data.segments)
        self._exp_seg_id_sum = sum(map(id, pcb_data.segments))
        # Publish a valid (sig, {}) BEFORE calling _cached_own_pad_nets so
        # getattr(pcb_data, '_foreign_seg_arr_cache', (None,))[0] never sees None!
        self._sync_cache_dict()
        self._own_pad_nets = _cached_own_pad_nets(pcb_data)

    def _check_external_change(self, removed_segs=(), added_segs=()):
        pcb = self.pcb_data
        vias = pcb.vias
        vtail = vias[-1] if vias else None
        cur_via_part = (
            getattr(pcb, '_copper_epoch', 0),
            len(vias), id(vias),
            (vtail.x, vtail.y, vtail.size, vtail.net_id) if vtail is not None else None,
        )
        exp_len = self._exp_seg_len - len(removed_segs) + len(added_segs)
        exp_sum = (self._exp_seg_id_sum
                   - sum(map(id, removed_segs))
                   + sum(map(id, added_segs)))
        cur_segs = pcb.segments
        _fast_ok = (
            cur_via_part == self._base_gen[:4]
            and len(cur_segs) == exp_len
            and sum(map(id, cur_segs)) == exp_sum
            and not any(getattr(s, 'graphic', False) for s in removed_segs)
            and not any(getattr(s, 'graphic', False) for s in added_segs)
        )
        if _fast_ok and self._base_gfx_objs:
            _cur_gfx = tuple(
                (s.start_x, s.start_y, s.end_x, s.end_y, s.width, s.layer, s.net_id)
                for s in self._base_gfx_objs
            )
            if _cur_gfx != self._base_gen[4]:
                _fast_ok = False
        if not _fast_ok:
            from single_ended_routing import _cached_own_pad_nets
            self._buffers.clear()
            self._base_gen = _via_generation_sig(pcb)
            self._base_gfx_objs = tuple(
                s for s in cur_segs if getattr(s, 'graphic', False)
            )
            self._exp_seg_len = len(cur_segs)
            self._exp_seg_id_sum = sum(map(id, cur_segs))
            self._sync_cache_dict()
            self._own_pad_nets = _cached_own_pad_nets(pcb)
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
        self.pcb_data._copper_trust_gen = getattr(self.pcb_data, '_copper_trust_gen', 0) + 1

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


def _pad_custom_bbox(p):
    """Conservative global bounding box (minx, miny, maxx, maxy) for a custom polygon pad."""
    xs = []
    ys = []
    for attr in ('polygons', 'custom_polygons'):
        polys = getattr(p, attr, None)
        if not polys:
            continue
        for poly in polys:
            if not poly:
                continue
            for pt in poly:
                if isinstance(pt, (tuple, list)) and len(pt) >= 2:
                    xs.append(float(pt[0]))
                    ys.append(float(pt[1]))
    cx = float(getattr(p, 'global_x', 0.0) or 0.0)
    cy = float(getattr(p, 'global_y', 0.0) or 0.0)
    hx = abs(float(getattr(p, 'size_x', 0.0) or 0.0)) * 0.5
    hy = abs(float(getattr(p, 'size_y', 0.0) or 0.0)) * 0.5
    rot = float(getattr(p, 'rect_rotation', 0.0) or 0.0)
    if rot:
        rad = math.radians(rot)
        c = abs(math.cos(rad))
        s = abs(math.sin(rad))
        ex = hx * c + hy * s
        ey = hx * s + hy * c
    else:
        ex, ey = hx, hy
    minx = cx - ex
    maxx = cx + ex
    miny = cy - ey
    maxy = cy + ey
    if xs and ys:
        minx = min(minx, min(xs))
        maxx = max(maxx, max(xs))
        miny = min(miny, min(ys))
        maxy = max(maxy, max(ys))
    return (minx, miny, maxx, maxy)


def _rect_outer_bounds(edge_outer, edge_cutouts):
    """If edge_outer is a simple axis-aligned rectangle with no cutouts, return
    (rx0, ry0, rx1, ry1); otherwise return None."""
    if edge_cutouts or not edge_outer:
        return None
    pts = list(edge_outer)
    if len(pts) >= 2 and abs(pts[0][0] - pts[-1][0]) < 1e-9 and abs(pts[0][1] - pts[-1][1]) < 1e-9:
        pts = pts[:-1]
    if len(pts) != 4:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    rx0, rx1 = min(xs), max(xs)
    ry0, ry1 = min(ys), max(ys)
    if rx1 - rx0 <= 1e-6 or ry1 - ry0 <= 1e-6:
        return None
    for x, y in zip(xs, ys):
        if (abs(x - rx0) > 1e-6 and abs(x - rx1) > 1e-6) or (abs(y - ry0) > 1e-6 and abs(y - ry1) > 1e-6):
            return None
    # Verify shoelace area equals rectangle area (rules out bowties / duplicates)
    area2 = 0.0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        area2 += x1 * y2 - x2 * y1
    if abs(abs(area2) * 0.5 - (rx1 - rx0) * (ry1 - ry0)) > 1e-4:
        return None
    return (rx0, ry0, rx1, ry1)


def _scalar_seg_seg_dist(ax, ay, bx, by, cx, cy, dx, dy):
    """Exact distance between segments (a-b) and (c-d), 0.0 on proper crossing."""
    abx, aby = bx - ax, by - ay
    cdx, cdy = dx - cx, dy - cy
    o1 = abx * (cy - ay) - aby * (cx - ax)
    o2 = abx * (dy - ay) - aby * (dx - ax)
    o3 = cdx * (ay - cy) - cdy * (ax - cx)
    o4 = cdx * (by - cy) - cdy * (bx - cx)
    if (o1 * o2 < 0.0) and (o3 * o4 < 0.0):
        return 0.0
    ab2 = abx * abx + aby * aby
    cd2 = cdx * cdx + cdy * cdy

    def _p2s(px, py, qx1, qy1, qdx, qdy, q2):
        if q2 <= 0.0:
            return math.hypot(px - qx1, py - qy1)
        t = ((px - qx1) * qdx + (py - qy1) * qdy) / q2
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        return math.hypot(px - (qx1 + t * qdx), py - (qy1 + t * qdy))

    d1 = _p2s(cx, cy, ax, ay, abx, aby, ab2)
    d2 = _p2s(dx, dy, ax, ay, abx, aby, ab2)
    d3 = _p2s(ax, ay, cx, cy, cdx, cdy, cd2)
    d4 = _p2s(bx, by, cx, cy, cdx, cdy, cd2)
    m1 = d1 if d1 < d2 else d2
    m2 = d3 if d3 < d4 else d4
    return m1 if m1 < m2 else m2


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
      - remove_via(via_id) (optional; guarded via hasattr for mocks)

    Verdict-exact fast-path: returns None (falling back to exact numpy) ONLY
    when custom DRU pair rules, coupled diff-pair rules for the queried net,
    a nearby foreign custom polygon pad, a nearby lifted graphic net tie for
    the queried net, or per-class/local clearance excess bands apply.
    """

    def __init__(self, pcb_data, *, net_clearances=None, track_clearances=None,
                 base_clearance=0.0, board_edge_clearance=0.0,
                 config=None, cell_size_mm=2.0, index_cls=None):
        cls = index_cls if index_cls is not None else _get_rust_spatial_index_cls()
        self.available = cls is not None
        self._idx = None
        self._pcb_data = pcb_data
        self._config = config
        self._net_clearances = net_clearances
        self._track_clearances = track_clearances
        self._base_clearance = float(base_clearance or 0.0)
        self._board_edge_clearance = float(board_edge_clearance or 0.0)
        self._non_copper_cache = None
        self._keepout_cache = {}
        self._exact_fallback_cache = {}
        self._pending_numpy_invalidation = False
        if not self.available:
            return
        from net_queries import expand_pad_layers
        from single_ended_routing import _cached_own_pad_nets

        cu_layers = list(
            getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
            or ['F.Cu', 'B.Cu']
        )
        self._cu_layers = cu_layers
        self._layer_to_int = {nm: i for i, nm in enumerate(cu_layers)}
        self._idx = cls(float(cell_size_mm))
        self._seg_handles = {}
        self._seg_state = {}   # id(s) -> (handle, net_id, li, x1, y1, x2, y2, hw, is_graphic)
        self._via_state = {}   # id(v) -> (via_id, net_id, x, y, half_d, drill_r)
        self._next_seg_id = 1
        self._next_via_id = 1
        self._has_graphic_ties = False
        self._graphic_ties_by_net_layer = {}  # (lifted_nid, li) -> [(minx, miny, maxx, maxy)]
        self._graphic_ties_dirty = False
        self._has_custom_pads = False
        self._custom_pads_by_layer = {}  # li -> [(nid, minx, miny, maxx, maxy)]
        self._local_clr_pads_by_layer = {}  # li -> [(nid, eff_plc, minx, miny, maxx, maxy)]
        self._coupled_net_ids = set()

        # Defer to rule-aware exact checker ONLY when custom DRU pair rules are
        # active; coupled diff-pair rules are scoped per diff-pair net, and
        # board_min['min_clearance'] pad floors are folded into _max_pad_local_clr.
        _rules = getattr(config, 'rules', None) if config is not None else None
        _has_coupled = False
        if _rules is not None:
            _hc = getattr(_rules, 'has_coupled_rules', None)
            _has_coupled = bool(_hc() if callable(_hc) else _hc)
        self._has_unbounded_rules = bool(
            _rules is not None and (
                bool(getattr(_rules, 'rules', None))
                or getattr(_rules, 'has_pair_rules', False)
                or bool(getattr(_rules, 'custom_rules', None))
            )
        )
        if _has_coupled and not self._has_unbounded_rules:
            try:
                from design_rules import match_dp_suffix
                _by_name = {
                    n.name: nid
                    for nid, n in (getattr(pcb_data, 'nets', None) or {}).items()
                    if getattr(n, 'name', None)
                }
                for _nm, _nid in _by_name.items():
                    _m_dp = match_dp_suffix(_nm)
                    if _m_dp[0] and _m_dp[1] in _by_name:
                        self._coupled_net_ids.add(int(_nid))
            except Exception:
                self._has_unbounded_rules = True

        self._max_pad_local_clr = 0.0
        self._max_net_clr = max((net_clearances or {}).values(), default=0.0)
        self._max_trk_clr = max((track_clearances or {}).values(), default=0.0)
        self._layer_clearances = (
            dict(getattr(config, 'layer_clearances', None) or {})
            if config is not None else {}
        )
        self._max_seg_hw = 0.0
        self._max_via_r = 0.0

        # Ensure _foreign_seg_arr_cache is not None before calling _cached_own_pad_nets
        if getattr(pcb_data, '_foreign_seg_arr_cache', None) is None:
            pcb_data._foreign_seg_arr_cache = (_compute_trusted_seg_sig(pcb_data), {})
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        own_pad_nets = _cached_own_pad_nets(pcb_data)
        for s in pcb_data.segments:
            li = self._layer_to_int.get(s.layer)
            if li is None:
                continue
            is_g = bool(getattr(s, 'graphic', False))
            hw = (s.width if s.width > 0 else 0.0) / 2.0
            if hw > self._max_seg_hw:
                self._max_seg_hw = hw
            fx1, fy1, fx2, fy2 = float(s.start_x), float(s.start_y), float(s.end_x), float(s.end_y)
            if is_g:
                lifted = own_pad_nets.get(id(s))
                if lifted:
                    self._has_graphic_ties = True
                    b = (
                        (fx1 if fx1 < fx2 else fx2) - hw,
                        (fy1 if fy1 < fy2 else fy2) - hw,
                        (fx1 if fx1 > fx2 else fx2) + hw,
                        (fy1 if fy1 > fy2 else fy2) + hw,
                    )
                    for lnid in lifted:
                        self._graphic_ties_by_net_layer.setdefault((int(lnid), int(li)), []).append(b)
            h = self._next_seg_id
            self._next_seg_id += 1
            nid_i = int(s.net_id)
            self._seg_handles[id(s)] = h
            self._seg_state[id(s)] = (h, nid_i, int(li), fx1, fy1, fx2, fy2, float(hw), is_g)
            self._idx.add_segment(h, nid_i, int(li), fx1, fy1, fx2, fy2, float(hw))

        has_pad_ovc = config is not None and hasattr(config, 'pad_override_clearance')
        pad_id = 1
        for nid, pads in (getattr(pcb_data, 'pads_by_net', None) or {}).items():
            nid_i = int(nid)
            for p in pads:
                # Match _foreign_pad_arrays layer policy verbatim via expand_pad_layers
                # (including any pad declaring copper layers; NPTH holes are also
                # checked separately at npth_clr in the non-copper gate).
                p_layers = expand_pad_layers(getattr(p, 'layers', None) or (), cu_layers)
                if not p_layers:
                    continue
                if (getattr(p, 'polygons', None) or getattr(p, 'custom_polygons', None)
                        or getattr(p, 'shape', '') == 'custom'):
                    self._has_custom_pads = True
                    c_plc = float(getattr(p, 'local_clearance', 0.0) or 0.0)
                    c_eff_plc = c_plc
                    if has_pad_ovc and c_plc > 0.0:
                        c_ovc = float(config.pad_override_clearance(0.0, p) or 0.0)
                        if c_ovc > c_eff_plc:
                            c_eff_plc = c_ovc
                    if c_eff_plc > self._max_pad_local_clr:
                        self._max_pad_local_clr = c_eff_plc
                    cb = _pad_custom_bbox(p)
                    for pl in p_layers:
                        li = self._layer_to_int.get(pl)
                        if li is not None:
                            self._custom_pads_by_layer.setdefault(int(li), []).append(
                                (nid_i, c_eff_plc, cb[0], cb[1], cb[2], cb[3])
                            )
                    continue
                plc = float(getattr(p, 'local_clearance', 0.0) or 0.0)
                eff_plc = plc
                if has_pad_ovc and plc > 0.0:
                    ovc = float(config.pad_override_clearance(0.0, p) or 0.0)
                    if ovc > eff_plc:
                        eff_plc = ovc
                if eff_plc > self._max_pad_local_clr:
                    self._max_pad_local_clr = eff_plc
                shape = str(getattr(p, 'shape', 'rect') or 'rect')
                if shape not in ('circle', 'oval', 'roundrect', 'rect'):
                    shape = 'rect'
                sx = float(getattr(p, 'size_x', 0.0) or 0.0)
                sy = float(getattr(p, 'size_y', 0.0) or 0.0)
                rot = float(getattr(p, 'rect_rotation', 0.0) or 0.0)
                rr = float(getattr(p, 'roundrect_rratio', 0.0) or 0.0)
                corner_r = min(sx, sy) * rr if shape == 'roundrect' else 0.0
                px_c = float(p.global_x)
                py_c = float(p.global_y)
                if eff_plc > 0.0:
                    hx_p = abs(sx) * 0.5
                    hy_p = abs(sy) * 0.5
                    if rot:
                        rad_p = math.radians(rot)
                        cp, sp = abs(math.cos(rad_p)), abs(math.sin(rad_p))
                        ex_p = hx_p * cp + hy_p * sp
                        ey_p = hx_p * sp + hy_p * cp
                    else:
                        ex_p, ey_p = hx_p, hy_p
                    pbb = (px_c - ex_p, py_c - ey_p, px_c + ex_p, py_c + ey_p)
                else:
                    pbb = None
                for pl in p_layers:
                    li = self._layer_to_int.get(pl)
                    if li is None:
                        continue
                    self._idx.add_pad(pad_id, nid_i, int(li),
                                      px_c, py_c,
                                      sx, sy, rot, shape, float(corner_r))
                    if pbb is not None:
                        self._local_clr_pads_by_layer.setdefault(int(li), []).append(
                            (nid_i, eff_plc, pbb[0], pbb[1], pbb[2], pbb[3])
                        )
                pad_id += 1

        for v in pcb_data.vias:
            # Match _foreign_via_arrays / _foreign_seg_arrays conservative all-layer
            # policy (lmask=-1) so Rust and NumPy verdicts agree on blind/buried vias.
            half_d = float((getattr(v, 'size', 0.0) or 0.0) / 2.0)
            raw_dr = float((getattr(v, 'drill', 0.0) or 0.0) / 2.0)
            drill_r = raw_dr if raw_dr <= half_d else half_d
            if half_d > self._max_via_r:
                self._max_via_r = half_d
            vid = self._next_via_id
            self._next_via_id += 1
            vx, vy = float(v.x), float(v.y)
            vnid = int(v.net_id)
            self._via_state[id(v)] = (vid, vnid, vx, vy, half_d, drill_r)
            self._idx.add_via(vid, vnid, -1, vx, vy, half_d, drill_r)

        self._sync_sig = self._compute_sync_sig(pcb_data)

    @staticmethod
    def _compute_sync_sig(pcb_data):
        segs = getattr(pcb_data, 'segments', None) or ()
        vias = getattr(pcb_data, 'vias', None) or ()
        shead = segs[0] if segs else None
        stail = segs[-1] if segs else None
        vtail = vias[-1] if vias else None
        return (
            getattr(pcb_data, '_copper_epoch', 0),
            id(segs), len(segs),
            id(shead) if shead is not None else 0,
            id(stail) if stail is not None else 0,
            (stail.start_x, stail.start_y, stail.end_x, stail.end_y,
             stail.layer, stail.width, stail.net_id) if stail is not None else None,
            id(vias), len(vias),
            id(vtail) if vtail is not None else 0,
            (vtail.x, vtail.y, vtail.size, vtail.net_id) if vtail is not None else None,
        )

    def _rebuild_graphic_ties(self, pcb_data):
        from single_ended_routing import _cached_own_pad_nets
        # Force fresh graphic ownership computation (Codex R1 P1 #4, R2 P1 #1)
        if hasattr(pcb_data, '_gopn_cache'):
            pcb_data._gopn_cache = None
        pcb_data._foreign_seg_arr_cache = (_compute_trusted_seg_sig(pcb_data), {})
        own_pad_nets = _cached_own_pad_nets(pcb_data)
        self._graphic_ties_by_net_layer.clear()
        self._has_graphic_ties = False
        for s in pcb_data.segments:
            if not getattr(s, 'graphic', False):
                continue
            li = self._layer_to_int.get(s.layer)
            if li is None:
                continue
            lifted = own_pad_nets.get(id(s))
            if lifted:
                self._has_graphic_ties = True
                hw = (s.width if s.width > 0 else 0.0) / 2.0
                fx1, fy1, fx2, fy2 = float(s.start_x), float(s.start_y), float(s.end_x), float(s.end_y)
                b = (
                    (fx1 if fx1 < fx2 else fx2) - hw,
                    (fy1 if fy1 < fy2 else fy2) - hw,
                    (fx1 if fx1 > fx2 else fx2) + hw,
                    (fy1 if fy1 > fy2 else fy2) + hw,
                )
                for lnid in lifted:
                    self._graphic_ties_by_net_layer.setdefault((int(lnid), int(li)), []).append(b)
        self._graphic_ties_dirty = False

    def apply_splice(self, removed_segs, added_segs, *, numpy_synced=False):
        if not self.available or self._idx is None:
            if not numpy_synced and (removed_segs or added_segs):
                self._pending_numpy_invalidation = True
            return
        changed = False
        for s in removed_segs:
            sid = id(s)
            h = self._seg_handles.get(sid)
            if h is not None:
                self._idx.remove_segment(h)
                self._seg_handles.pop(sid, None)
                st = self._seg_state.pop(sid, None)
                changed = True
                if st is not None and st[8]:
                    self._graphic_ties_dirty = True
            else:
                st = self._seg_state.pop(sid, None)
                if st is not None and st[8]:
                    self._graphic_ties_dirty = True
        for s in added_segs:
            li = self._layer_to_int.get(s.layer)
            if li is None:
                continue
            sid = id(s)
            old_h = self._seg_handles.get(sid)
            if old_h is not None:
                self._idx.remove_segment(old_h)
                self._seg_handles.pop(sid, None)
                self._seg_state.pop(sid, None)
            is_g = bool(getattr(s, 'graphic', False))
            if is_g:
                self._graphic_ties_dirty = True
            hw = (s.width if s.width > 0 else 0.0) / 2.0
            if hw > self._max_seg_hw:
                self._max_seg_hw = hw
            h = self._next_seg_id
            self._next_seg_id += 1
            nid_i = int(s.net_id)
            fx1, fy1, fx2, fy2 = float(s.start_x), float(s.start_y), float(s.end_x), float(s.end_y)
            self._seg_handles[sid] = h
            self._seg_state[sid] = (h, nid_i, int(li), fx1, fy1, fx2, fy2, float(hw), is_g)
            self._idx.add_segment(h, nid_i, int(li), fx1, fy1, fx2, fy2, float(hw))
            changed = True
        if changed and not numpy_synced:
            self._pending_numpy_invalidation = True
        if self._pcb_data is not None:
            self._sync_sig = self._compute_sync_sig(self._pcb_data)

    def sync_from_pcb(self, pcb_data, *, force=False):
        """Incrementally reconcile Rust index against live pcb_data.segments & vias.

        Always scans live segments/vias against tracked state so middle-element
        replacements or in-place mutations without an epoch bump are never missed
        (Codex R1 P1 #3). Invalidates NumPy, graphic-ownership, and fallback caches
        whenever copper changes OR when Rust is unavailable (Codex R1 P1 #4, R2 P1 #1-#3).
        Use apply_splice() for O(1) known-delta updates."""
        self._pcb_data = pcb_data
        if not self.available or self._idx is None:
            if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            if hasattr(pcb_data, '_foreign_via_arr_cache'):
                pcb_data._foreign_via_arr_cache = None
            if hasattr(pcb_data, '_gopn_cache'):
                pcb_data._gopn_cache = None
            self._exact_fallback_cache.clear()
            self._pending_numpy_invalidation = False
            return
        cur_sig = self._compute_sync_sig(pcb_data)

        live_seg_ids = set()
        seg_changed = False
        graphic_changed = False
        for s in pcb_data.segments:
            li = self._layer_to_int.get(s.layer)
            if li is None:
                continue
            sid = id(s)
            live_seg_ids.add(sid)
            is_g = bool(getattr(s, 'graphic', False))
            hw = (s.width if s.width > 0 else 0.0) / 2.0
            if hw > self._max_seg_hw:
                self._max_seg_hw = hw
            nid_i = int(s.net_id)
            fx1, fy1, fx2, fy2 = float(s.start_x), float(s.start_y), float(s.end_x), float(s.end_y)
            prev = self._seg_state.get(sid)
            if prev is not None:
                if (prev[1] == nid_i and prev[2] == li and prev[3] == fx1 and prev[4] == fy1
                        and prev[5] == fx2 and prev[6] == fy2 and prev[7] == hw and prev[8] == is_g):
                    continue
                self._idx.remove_segment(prev[0])
                seg_changed = True
                if prev[8] or is_g:
                    graphic_changed = True
            else:
                seg_changed = True
                if is_g:
                    graphic_changed = True
            h = self._next_seg_id
            self._next_seg_id += 1
            self._seg_handles[sid] = h
            self._seg_state[sid] = (h, nid_i, int(li), fx1, fy1, fx2, fy2, float(hw), is_g)
            self._idx.add_segment(h, nid_i, int(li), fx1, fy1, fx2, fy2, float(hw))

        dead_seg_ids = [sid for sid in self._seg_state if sid not in live_seg_ids]
        for sid in dead_seg_ids:
            prev = self._seg_state.pop(sid)
            self._seg_handles.pop(sid, None)
            self._idx.remove_segment(prev[0])
            seg_changed = True
            if prev[8]:
                graphic_changed = True

        # Reconcile vias (supports moved/added/removed vias via remove_via/add_via)
        has_rm_via = hasattr(self._idx, 'remove_via')
        live_via_ids = set()
        via_changed = False
        for v in pcb_data.vias:
            vid_key = id(v)
            live_via_ids.add(vid_key)
            half_d = float((getattr(v, 'size', 0.0) or 0.0) / 2.0)
            raw_dr = float((getattr(v, 'drill', 0.0) or 0.0) / 2.0)
            drill_r = raw_dr if raw_dr <= half_d else half_d
            if half_d > self._max_via_r:
                self._max_via_r = half_d
            vx, vy = float(v.x), float(v.y)
            vnid = int(v.net_id)
            prev_v = self._via_state.get(vid_key)
            if prev_v is not None:
                if (prev_v[1] == vnid and prev_v[2] == vx and prev_v[3] == vy
                        and prev_v[4] == half_d and prev_v[5] == drill_r):
                    continue
                via_changed = True
                if not has_rm_via:
                    self.available = False
                    break
                self._idx.remove_via(prev_v[0])
            else:
                via_changed = True
            vid = self._next_via_id
            self._next_via_id += 1
            self._via_state[vid_key] = (vid, vnid, vx, vy, half_d, drill_r)
            self._idx.add_via(vid, vnid, -1, vx, vy, half_d, drill_r)

        dead_via_ids = [vk for vk in self._via_state if vk not in live_via_ids]
        if dead_via_ids:
            via_changed = True
            if not has_rm_via:
                self.available = False
            else:
                for vk in dead_via_ids:
                    prev_v = self._via_state.pop(vk)
                    self._idx.remove_via(prev_v[0])

        if (seg_changed or via_changed or graphic_changed
                or self._graphic_ties_dirty or self._pending_numpy_invalidation):
            if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            if via_changed and hasattr(pcb_data, '_foreign_via_arr_cache'):
                pcb_data._foreign_via_arr_cache = None
            if (graphic_changed or self._graphic_ties_dirty) and hasattr(pcb_data, '_gopn_cache'):
                pcb_data._gopn_cache = None
            self._exact_fallback_cache.clear()
            self._pending_numpy_invalidation = False
        if (graphic_changed or self._graphic_ties_dirty) and self.available:
            self._rebuild_graphic_ties(pcb_data)
        self._sync_sig = cur_sig

    def fast_copper_verdict(self, net_id, layer, x1, y1, x2, y2, w,
                            eff_clearance, search_r, *,
                            eff_nc_active=True,
                            max_net_clr_override=None,
                            max_trk_clr_override=None):
        """Return True (provably clears foreign pads/segs/vias), False (provably
        violates foreign pads/segs/vias), or None (must fall back to exact numpy).
        Does NOT evaluate NPTH holes, board edges, or keepouts."""
        if not self.available or self._idx is None:
            return None
        if self._has_unbounded_rules or self._graphic_ties_dirty:
            return None
        import single_ended_routing as _ser_mod
        if not getattr(_ser_mod, '_SEG_DIST_EXACT', True):
            return None
        nid_i = int(net_id)
        if nid_i in self._coupled_net_ids:
            return None
        li = self._layer_to_int.get(layer)
        if li is None:
            return None

        fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
        sminx = fx1 if fx1 < fx2 else fx2
        smaxx = fx2 if fx1 < fx2 else fx1
        sminy = fy1 if fy1 < fy2 else fy2
        smaxy = fy2 if fy1 < fy2 else fy1

        req = eff_clearance + w / 2.0 - 1e-4
        # Re-read live maxima from adapter's rule maps if present so in-place
        # rule tightening is observed by direct fast_copper_verdict callers too (Codex R3 P1 #3).
        _live_self_nc = max(self._net_clearances.values()) if self._net_clearances else 0.0
        _live_self_tc = max(self._track_clearances.values()) if self._track_clearances else 0.0
        _base_nc = _live_self_nc if _live_self_nc > self._max_net_clr else self._max_net_clr
        _base_tc = _live_self_tc if _live_self_tc > self._max_trk_clr else self._max_trk_clr
        nc_max = (
            max(_base_nc, max_net_clr_override)
            if max_net_clr_override is not None else _base_nc
        ) if eff_nc_active else 0.0
        trk_max = (
            max(_base_tc, max_trk_clr_override)
            if max_trk_clr_override is not None else _base_tc
        )
        local_pad_clr = 0.0
        if self._max_pad_local_clr > eff_clearance:
            lpads = self._local_clr_pads_by_layer.get(li)
            if lpads:
                if len(lpads) <= 64:
                    hw_q = w * 0.5
                    for (lnid, lclr, bx0, by0, bx1, by1) in lpads:
                        if lnid == nid_i or lclr <= eff_clearance:
                            continue
                        reach_l = lclr + hw_q + 0.01
                        if bx1 >= sminx - reach_l and bx0 <= smaxx + reach_l and by1 >= sminy - reach_l and by0 <= smaxy + reach_l:
                            if lclr > local_pad_clr:
                                local_pad_clr = lclr
                else:
                    local_pad_clr = self._max_pad_local_clr
        pad_exc = max(0.0, max(local_pad_clr, nc_max) - eff_clearance)
        seg_exc = max(0.0, max(nc_max, trk_max) - eff_clearance)
        # _foreign_seg_arrays also grades vias as zero-length segments and applies
        # track_clearances to them, so via_exc must include trk_max (Codex R1 P1 #1).
        via_exc = seg_exc
        max_exc = max(pad_exc, seg_exc, via_exc)

        sr = float(search_r)
        min_sr = req + max_exc + 0.01
        if sr < min_sr:
            sr = min_sr

        qminx = sminx - sr
        qmaxx = smaxx + sr
        qminy = sminy - sr
        qmaxy = smaxy + sr

        # Only fall back on custom polygon pads when a foreign custom pad bbox
        # (expanded by its own effective local clearance override, Codex R1 P1 #2)
        # is within search range of the query segment on this layer.
        cpads = self._custom_pads_by_layer.get(li)
        if cpads:
            hw_c = w * 0.5
            for (cnid, c_plc, bx0, by0, bx1, by1) in cpads:
                if cnid == nid_i:
                    continue
                c_reach = max(sr, c_plc + hw_c + 0.01)
                if bx1 >= sminx - c_reach and bx0 <= smaxx + c_reach and by1 >= sminy - c_reach and by0 <= smaxy + c_reach:
                    return None

        pd = float(self._idx.min_foreign_pad_dist(nid_i, li, fx1, fy1, fx2, fy2, sr))
        if pd < req:
            return False
        vd = float(self._idx.min_foreign_via_dist(nid_i, 1 << li, fx1, fy1, fx2, fy2, sr))
        if vd < req:
            return False
        sd = float(self._idx.min_foreign_seg_dist(nid_i, li, fx1, fy1, fx2, fy2, sr))
        if sd < req:
            # A lifted graphic tie for (nid_i, li) could cause Rust to report a
            # violation where exact Python exempts it -> defer to exact check.
            gties = self._graphic_ties_by_net_layer.get((nid_i, li))
            if gties:
                for (gx0, gy0, gx1, gy1) in gties:
                    if gx1 >= qminx and gx0 <= qmaxx and gy1 >= qminy and gy0 <= qmaxy:
                        return None
            return False

        if (pd - pad_exc >= req and sd - seg_exc >= req and vd - via_exc >= req):
            return True
        return None

    def _get_non_copper_cache(self, pcb_data):
        if self._non_copper_cache is not None:
            return self._non_copper_cache
        from check_drc import board_edge_geometry, npth_slot_capsules
        from kicad_parser import pad_drill_capsule

        # Foreign hole capsules (same set as single_ended_routing._foreign_hole_capsules)
        hnid, hax, hay, hbx, hby, hr, hlc = _foreign_hole_capsules(pcb_data)
        foreign_holes = []
        max_hole_r = 0.0
        max_hole_lc = 0.0
        for i in range(int(hnid.size)):
            ax_i, ay_i = float(hax[i]), float(hay[i])
            bx_i, by_i = float(hbx[i]), float(hby[i])
            r_i = float(hr[i])
            lc_i = float(hlc[i])
            if r_i > max_hole_r:
                max_hole_r = r_i
            if lc_i > max_hole_lc:
                max_hole_lc = lc_i
            foreign_holes.append((
                int(hnid[i]), ax_i, ay_i, bx_i, by_i, r_i, lc_i,
                (ax_i if ax_i < bx_i else bx_i) - r_i,
                (ay_i if ay_i < by_i else by_i) - r_i,
                (ax_i if ax_i > bx_i else bx_i) + r_i,
                (ay_i if ay_i > by_i else by_i) + r_i,
            ))

        # Own-net NPTH holes (matching pcb_modification._own_net_npth_hole_dist)
        own_npth = {}
        for pads in (getattr(pcb_data, 'pads_by_net', None) or {}).values():
            for pad in pads:
                if getattr(pad, 'pad_type', '') != 'np_thru_hole':
                    continue
                (ax_i, ay_i), (bx_i, by_i), r_i = pad_drill_capsule(pad)
                if r_i <= 0.0:
                    continue
                pnid = int(getattr(pad, 'net_id', 0) or 0)
                own_npth.setdefault(pnid, []).append((
                    float(ax_i), float(ay_i), float(bx_i), float(by_i), float(r_i),
                    min(ax_i, bx_i) - r_i, min(ay_i, by_i) - r_i,
                    max(ax_i, bx_i) + r_i, max(ay_i, by_i) + r_i,
                ))

        board_info = getattr(pcb_data, 'board_info', None)
        edge_rings, edge_outer, edge_cutouts = (
            board_edge_geometry(board_info) if board_info is not None else (None, None, None)
        )
        board_bounds = getattr(board_info, 'board_bounds', None) if board_info is not None else None
        slot_caps = npth_slot_capsules(pcb_data)
        # board_edge_geometry returns edge_outer as a list of outer rings (Codex R1 P1 #5).
        rect_bounds = (
            _rect_outer_bounds(edge_outer[0], ())
            if (edge_rings and len(edge_rings) == 1
                and edge_outer and len(edge_outer) == 1
                and not edge_cutouts and not slot_caps)
            else None
        )
        self._non_copper_cache = (
            tuple(foreign_holes), max_hole_r, max_hole_lc,
            own_npth,
            edge_rings, edge_outer, edge_cutouts, board_bounds, slot_caps, rect_bounds,
        )
        return self._non_copper_cache

    def _get_keepout_areas(self, pcb_data, keepout_enabled):
        key = bool(keepout_enabled)
        cached = self._keepout_cache.get(key)
        if cached is not None:
            return cached
        from mask_artwork import routing_keepouts as _rk_cb
        areas = []
        for _ko in _rk_cb(pcb_data):
            if _ko.get('tracks_allowed', True):
                continue
            _poly = _ko.get('polygon') or []
            if len(_poly) < 3:
                continue
            _rings = [_poly] + [h for h in (_ko.get('holes') or []) if len(h) >= 3]
            _kxs = [p[0] for r in _rings for p in r]
            _kys = [p[1] for r in _rings for p in r]
            _kls = _ko.get('layers') or set()
            _ko_meta = _ko if _ko.get('clearance') is not None else None
            areas.append((_rings, (min(_kxs), min(_kys), max(_kxs), max(_kys)),
                          set(_kls) if _kls else None, _ko_meta))
        for _ko in (getattr(pcb_data, '_net_keepouts', None) or []):
            if _ko.get('tracks_allowed', True):
                continue
            _poly = _ko['polygon']
            areas.append(([_poly] + [h for h in (_ko.get('holes') or []) if len(h) >= 3],
                          (min(p[0] for p in _poly), min(p[1] for p in _poly),
                           max(p[0] for p in _poly), max(p[1] for p in _poly)),
                          set(_ko.get('layers') or ()) or None, _ko))
        if key:
            for _kz in (getattr(pcb_data, 'keepout_zones', None) or []):
                if len(_kz.points) >= 3:
                    _kxs = [p[0] for p in _kz.points]
                    _kys = [p[1] for p in _kz.points]
                    areas.append(([list(_kz.points)],
                                  (min(_kxs), min(_kys), max(_kxs), max(_kys)),
                                  None, None))
        res = tuple(areas)
        self._keepout_cache[key] = res
        return res

    def make_exact_checker(self, pcb_data, *, clearance=0.1, net_clearances=None,
                           board_edge_clearance=0.0, config=None,
                           kicad_epsilon=False, npth_clearance_override=None):
        """Return a fast exact segment-clearance predicate with 100% parity with
        pcb_modification._make_exact_segment_clearance_checker."""
        from routing_defaults import NPTH_TO_TRACK_CLEARANCE
        from obstacle_map import (resolve_hole_clearance,
                                  point_in_polygon,
                                  point_to_polygon_edge_distance)
        from check_drc import (_point_on_board, _segment_to_rings_distance,
                               segment_to_npth_slots_distance)
        from net_keepouts import binds as _nk_binds
        from pcb_modification import _make_exact_segment_clearance_checker

        if net_clearances is None and config is not None:
            net_clearances = getattr(config, 'net_clearances', None)
        clr = float(clearance)
        bec = float(board_edge_clearance or 0.0)
        # Preserve dict identity even if initially empty so in-place updates are observed (Codex R3 P1 #3).
        _trk_clr = getattr(config, 'track_clearances', None) if config is not None else None
        _layer_clrs = getattr(config, 'layer_clearances', None) if config is not None else None
        _has_layer_clr = config is not None and hasattr(config, 'layer_clearance')

        # Check whether config introduces rules not represented in self
        _cfg_rules = getattr(config, 'rules', None) if config is not None else None
        _cfg_unbounded = False
        if _cfg_rules is not None and _cfg_rules is not getattr(self._config, 'rules', None):
            _hc = getattr(_cfg_rules, 'has_coupled_rules', None)
            _cfg_unbounded = bool(
                bool(getattr(_cfg_rules, 'rules', None))
                or bool(_hc() if callable(_hc) else _hc)
                or bool(getattr(_cfg_rules, 'board_min', None))
                or getattr(_cfg_rules, 'has_pair_rules', False)
                or bool(getattr(_cfg_rules, 'custom_rules', None))
            )

        fb_key = (
            clr, bec, bool(kicad_epsilon), npth_clearance_override,
            id(net_clearances), id(config),
        )

        def _get_fallback():
            if self._pending_numpy_invalidation or self._graphic_ties_dirty:
                if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                    pcb_data._foreign_seg_arr_cache = None
                pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                if hasattr(pcb_data, '_gopn_cache'):
                    pcb_data._gopn_cache = None
                self._exact_fallback_cache.clear()
                self._pending_numpy_invalidation = False
            fn = self._exact_fallback_cache.get(fb_key)
            if fn is None:
                fn = _make_exact_segment_clearance_checker(
                    pcb_data, clearance=clr, net_clearances=net_clearances,
                    board_edge_clearance=bec, config=config,
                    kicad_epsilon=kicad_epsilon,
                    npth_clearance_override=npth_clearance_override,
                )
                self._exact_fallback_cache[fb_key] = fn
            return fn

        if not self.available or self._idx is None or kicad_epsilon or _cfg_unbounded:
            # Delegate dynamically so sync_from_pcb() invalidations refresh already-issued
            # checkers (Codex R3 P1 #2).
            return lambda x1, y1, x2, y2, layer, net_id, w: _get_fallback()(
                x1, y1, x2, y2, layer, net_id, w
            )

        npth_clr = (
            float(npth_clearance_override)
            if npth_clearance_override is not None
            else max(clr, NPTH_TO_TRACK_CLEARANCE,
                     resolve_hole_clearance(pcb_data, config))
        )
        edge_clr = max(clr, bec)
        (
            foreign_holes, _max_hr, _max_hlc,
            own_npth,
            edge_rings, edge_outer, edge_cutouts, board_bounds, slot_caps, rect_bounds,
        ) = self._get_non_copper_cache(pcb_data)
        keepout_areas = self._get_keepout_areas(
            pcb_data, getattr(config, 'keepout_enabled', False)
        )
        nets_map = getattr(pcb_data, 'nets', None) or {}

        def _ko_on_layer(kls, layer):
            if kls is None:
                return True
            return (layer in kls or '*.Cu' in kls
                    or (layer in ('F.Cu', 'B.Cu') and ('F&B.Cu' in kls or 'F&B' in kls)))

        def clears(x1, y1, x2, y2, layer, net_id, w):
            if not self.available or self._idx is None:
                return _get_fallback()(x1, y1, x2, y2, layer, net_id, w)

            eff = max(clr, net_clearances.get(net_id, clr)) if net_clearances else clr
            if _has_layer_clr:
                eff = config.layer_clearance(layer, eff)
            eff_nc_active = not (_layer_clrs and layer in _layer_clrs)

            hw = w * 0.5
            sr = eff + hw + 0.5
            # Re-read live maxima if rule maps are non-empty so in-place rule
            # tightening cannot be missed by a live checker (Codex R2 P2 #3).
            _nc_now = max(net_clearances.values()) if net_clearances else 0.0
            _tc_now = max(_trk_clr.values()) if _trk_clr else 0.0
            verdict = self.fast_copper_verdict(
                net_id, layer, x1, y1, x2, y2, w, eff, sr,
                eff_nc_active=eff_nc_active,
                max_net_clr_override=_nc_now,
                max_trk_clr_override=_tc_now,
            )
            if verdict is False:
                return False
            if verdict is None:
                return _get_fallback()(x1, y1, x2, y2, layer, net_id, w)

            # Pairwise .kicad_dru HV/ISO moats (parity with pcb_modification._make_exact_segment_clearance_checker)
            if getattr(pcb_data, '_pairwise_clearances', None):
                from clearance_core import segment_violates_pairwise_moats as _cb_pw_bad
                if _cb_pw_bad(pcb_data, net_id, x1, y1, x2, y2, layer, w, eps=1e-4):
                    return False

            # Fast non-copper checks (holes, board edge + slots, keepouts)
            minx = x1 if x1 < x2 else x2
            maxx = x2 if x1 < x2 else x1
            miny = y1 if y1 < y2 else y2
            maxy = y2 if y1 < y2 else y1

            # 1. Foreign & own-net NPTH holes
            hole_req = npth_clr + hw - 1e-4
            if foreign_holes:
                nid_i = int(net_id)
                for (hnid, hax, hay, hbx, hby, hr, hlc, hx0, hy0, hx1, hy1) in foreign_holes:
                    if hnid == nid_i:
                        continue
                    req_h = (hlc if hlc > npth_clr else npth_clr) + hw - 1e-4
                    if hx1 < minx - req_h or hx0 > maxx + req_h or hy1 < miny - req_h or hy0 > maxy + req_h:
                        continue
                    if _scalar_seg_seg_dist(x1, y1, x2, y2, hax, hay, hbx, hby) - hr < req_h:
                        return False
            if own_npth:
                own_list = own_npth.get(int(net_id))
                if own_list:
                    for (hax, hay, hbx, hby, hr, hx0, hy0, hx1, hy1) in own_list:
                        if hx1 < minx - hole_req or hx0 > maxx + hole_req or hy1 < miny - hole_req or hy0 > maxy + hole_req:
                            continue
                        if _scalar_seg_seg_dist(x1, y1, x2, y2, hax, hay, hbx, hby) - hr < hole_req:
                            return False

            # 2. Board edge & NPTH slots
            edge_req = edge_clr + hw - 1e-4
            if rect_bounds is not None:
                rx0, ry0, rx1, ry1 = rect_bounds
                if not (minx >= rx0 + edge_req and maxx <= rx1 - edge_req
                        and miny >= ry0 + edge_req and maxy <= ry1 - edge_req):
                    if (not _point_on_board(x1, y1, edge_outer, edge_cutouts)
                            or not _point_on_board(x2, y2, edge_outer, edge_cutouts)):
                        return False
                    if _segment_to_rings_distance(x1, y1, x2, y2, edge_rings) < edge_req:
                        return False
            else:
                if slot_caps and segment_to_npth_slots_distance(slot_caps, x1, y1, x2, y2) < edge_req:
                    return False
                if edge_rings:
                    if (not _point_on_board(x1, y1, edge_outer, edge_cutouts)
                            or not _point_on_board(x2, y2, edge_outer, edge_cutouts)):
                        return False
                    if _segment_to_rings_distance(x1, y1, x2, y2, edge_rings) < edge_req:
                        return False
                elif board_bounds:
                    bx0, by0, bx1, by1 = board_bounds
                    if (min(x1 - bx0, bx1 - x1, y1 - by0, by1 - y1) < edge_req
                            or min(x2 - bx0, bx1 - x2, y2 - by0, by1 - y2) < edge_req):
                        return False

            # 3. Keepout areas
            if keepout_areas:
                base_margin = eff + hw - 1e-4
                _nobj = nets_map.get(net_id)
                _nname = _nobj.name if _nobj is not None else ''
                for rings, (kx0, ky0, kx1, ky1), kls, nko in keepout_areas:
                    if not _ko_on_layer(kls, layer):
                        continue
                    _is_mask_ko = (nko is not None and nko.get('mask_artwork', False))
                    if nko is not None and not _is_mask_ko and not (_nname and _nk_binds(nko, _nname)):
                        continue
                    if nko is not None and not _is_mask_ko and nko.get('keep_in', False):
                        from net_keepouts import segment_violates_keep_in as _nk_ki_seg
                        if _nk_ki_seg(x1, y1, x2, y2, hw * 2.0, nko):
                            return False
                        continue
                    margin = (float(nko['clearance']) + hw - 1e-4) if (_is_mask_ko and nko.get('clearance') is not None) else base_margin
                    if maxx < kx0 - margin or minx > kx1 + margin or maxy < ky0 - margin or miny > ky1 + margin:
                        continue
                    if _rust_seg_hits_ko is not None:
                        if _rust_seg_hits_ko(x1, y1, x2, y2, margin, rings):
                            return False
                        continue
                    n_samp = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.1) + 1)
                    for q in range(n_samp + 1):
                        t = q / n_samp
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

        return clears


def make_fast_exact_segment_clearance_checker(
    pcb_data, *, clearance=0.1, net_clearances=None, board_edge_clearance=0.0,
    config=None, spatial_adapter=None, kicad_epsilon=False,
    npth_clearance_override=None
):
    """Build an exact segment-clearance checker accelerated by a shared
    SpatialClearanceAdapter when available (100% parity fallback otherwise)."""
    if spatial_adapter is None:
        _nc = net_clearances
        if _nc is None and config is not None:
            _nc = getattr(config, 'net_clearances', None)
        _tc = getattr(config, 'track_clearances', None) if config is not None else None
        spatial_adapter = SpatialClearanceAdapter(
            pcb_data,
            net_clearances=_nc,
            track_clearances=_tc,
            base_clearance=clearance,
            board_edge_clearance=board_edge_clearance,
            config=config,
        )
    if spatial_adapter is not None and spatial_adapter.available:
        return spatial_adapter.make_exact_checker(
            pcb_data,
            clearance=clearance,
            net_clearances=net_clearances,
            board_edge_clearance=board_edge_clearance,
            config=config,
            kicad_epsilon=kicad_epsilon,
            npth_clearance_override=npth_clearance_override,
        )
    from pcb_modification import _make_exact_segment_clearance_checker
    return _make_exact_segment_clearance_checker(
        pcb_data,
        clearance=clearance,
        net_clearances=net_clearances,
        board_edge_clearance=board_edge_clearance,
        config=config,
        kicad_epsilon=kicad_epsilon,
        npth_clearance_override=npth_clearance_override,
    )

"""Terminal-failure restore for rip victims (#468).

A net ripped as a blocker and never successfully rerouted used to ship
STRIPPED: the rip removed its routed copper (including the consumed fanout
escape), the reroute queue's terminal-failure path did nothing, and the
board ended with LESS copper than it started with -- a bare BGA ball where
step 1 had placed an escape (ottercast U1.E2). The "ripped => rerouted"
custody invariant needs its third leg: ripped => rerouted OR RESTORED.

Blind restore is not safe: the ripper's retry may have routed through the
freed corridor (that is WHY the #134 pass leaves such nets ripped). So:

  1. conflict-check the saved copper against everything now on the board;
  2. clean  -> the caller performs a FULL restore_net (the net returns to
     its pre-rip, fully-routed state -- strictly better than failed);
  3. dirty  -> restore the SAFE SUBSET: the escape-stub segments/vias at
     the net's pads that individually clear current copper, so the pad
     keeps its landing site for later passes (pcb_data-only insertion; an
     unrouted net's stubs are stamped per-prepare from pcb_data, so no
     direct obstacle-map surgery and no #309 ref-count exposure).

The saved payload rides pcb_data._rip_saved, recorded by rip_up_net for
every rip and popped by restore_net -- so any net still ripped at terminal
failure has its pre-rip copper available regardless of which ladder ripped
it (singles and diff pairs alike).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from kicad_parser import PCBData
from routing_config import GridRouteConfig


def _seg_points(s, step_mm: float = 0.2):
    n = max(2, int(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) / step_mm) + 1)
    for i in range(n + 1):
        t = i / n
        yield (s.start_x + (s.end_x - s.start_x) * t,
               s.start_y + (s.end_y - s.start_y) * t)


def _conflict_sweep(pcb_data: PCBData, config: GridRouteConfig,
                    own_ids: set, segments, vias, collect: bool = False):
    """Owners (net_ids) of board copper violating clearance against the
    candidate segments/vias. collect=False returns at the FIRST hit (the
    boolean-speed path `_copper_conflicts` wraps); collect=True sweeps the
    whole board and returns every conflicting owner. Pads are not
    re-checked: the saved copper was DRC-clean against them before the rip
    and pads do not move; only copper routed SINCE the rip can conflict."""
    if not segments and not vias:
        return set()
    from geometry_utils import point_to_segment_distance
    _has_obs = hasattr(config, 'obstacle_clearance')
    _has_layer = hasattr(config, 'layer_clearance')
    _has_stack = hasattr(config, 'stack_clearance')
    _has_track = hasattr(config, 'track_obstacle_clearance')

    _clr_memo = {}
    _pair_memo = {}
    _trk_memo = {}

    def _clr_of(n):
        v = _clr_memo.get(n)
        if v is None:
            v = config.obstacle_clearance(n) if _has_obs else config.clearance
            _clr_memo[n] = v
        return v

    def _pair_clr(a_net, b_net, layer=None):
        # KiCad pairwise max of the two nets' resolutions; #498: a .kicad_dru
        # rule for the layer the coppers meet on replaces that (stack max for
        # via-via, where they meet on every layer).
        k = (a_net, b_net, layer)
        res = _pair_memo.get(k)
        if res is not None:
            return res
        v = max(_clr_of(a_net), _clr_of(b_net))
        if layer is not None and _has_layer:
            res = config.layer_clearance(layer, v)
        elif layer is None and _has_stack:
            res = config.stack_clearance(v)
        else:
            res = v
        _pair_memo[k] = res
        return res

    def _track_pair_clr(a_net, b_net, layer):
        # A track-scoped DRU rule raises the SEG-SEG requirement only (#735).
        #
        # NOT `kicad_dru.track_pair_clearance`, and do not unify them (#735).
        # That one is PAIR-EXACT and needs both nets' class memberships; this
        # one reads `config.track_clearances`, the ROUTER's per-obstacle-net
        # OVER-approximation, because that is the map the copper being
        # restored was routed against. Substituting the exact resolver here
        # would price a restore BELOW what the router stamped for it.
        k = (a_net, b_net, layer)
        res = _trk_memo.get(k)
        if res is not None:
            return res
        v = _pair_clr(a_net, b_net, layer)
        if _has_track:
            v = max(config.track_obstacle_clearance(a_net, v),
                    config.track_obstacle_clearance(b_net, v))
        _trk_memo[k] = v
        return v

    # The board as the router sees it: pcb_data plus every in-flight window
    # (push_inflight_copper) -- copper stamped in the working map but not yet
    # committed, like a phase-3 tap whose victims are being re-routed. A
    # restore graded on pcb_data alone put keks's /SRAM0_D9 back on its
    # pre-rip copper straight across /SRAM_A4's in-flight tap (#1156's victim
    # restore; 33 shorts on one step).
    _inflight = getattr(pcb_data, '_inflight_copper', None)
    if _inflight:
        board_segs = list(pcb_data.segments)
        board_vias = list(pcb_data.vias)
        for _isegs, _ivias in _inflight:
            board_segs.extend(_isegs)
            board_vias.extend(_ivias)
    else:
        board_segs = pcb_data.segments
        board_vias = pcb_data.vias

    h2h = (getattr(config, 'hole_to_hole_clearance', 0.0) or 0.0) if config is not None else 0.0
    _has_vias = bool(vias)

    # Precompute candidate geometry + global union bbox + exact clearance upper bounds
    # so 99%+ of board copper is rejected with simple float compares BEFORE per-pair
    # clearance or distance calls (Wave 33A: bit-exact parity with brute-force sweep).
    _cand_seg_recs = []
    _cand_layers = set()
    _cand_nids = set()
    _ub_x0 = math.inf
    _ub_y0 = math.inf
    _ub_x1 = -math.inf
    _ub_y1 = -math.inf
    _max_c_hw = 0.0
    for cand in segments:
        hw = cand.width * 0.5
        if hw > _max_c_hw:
            _max_c_hw = hw
        sx, sy, ex, ey = cand.start_x, cand.start_y, cand.end_x, cand.end_y
        cx0, cx1 = (sx, ex) if sx <= ex else (ex, sx)
        cy0, cy1 = (sy, ey) if sy <= ey else (ey, sy)
        if cx0 < _ub_x0:
            _ub_x0 = cx0
        if cx1 > _ub_x1:
            _ub_x1 = cx1
        if cy0 < _ub_y0:
            _ub_y0 = cy0
        if cy1 > _ub_y1:
            _ub_y1 = cy1
        _cand_layers.add(cand.layer)
        _cand_nids.add(cand.net_id)
        _cand_seg_recs.append((cand, cx0, cy0, cx1, cy1, hw))

    _cand_via_recs = []
    _max_cv_r = 0.0
    _max_cv_dr = 0.0
    for cv in vias:
        cr = cv.size * 0.5
        cdr = (getattr(cv, 'drill', 0.0) or 0.0) * 0.5
        if cr > _max_cv_r:
            _max_cv_r = cr
        if cdr > _max_cv_dr:
            _max_cv_dr = cdr
        vx, vy = cv.x, cv.y
        if vx < _ub_x0:
            _ub_x0 = vx
        if vx > _ub_x1:
            _ub_x1 = vx
        if vy < _ub_y0:
            _ub_y0 = vy
        if vy > _ub_y1:
            _ub_y1 = vy
        _cand_nids.add(cv.net_id)
        _cand_via_recs.append((cv, cr, cdr * 2.0))

    # Pre-resolve exact upper-bound clearance over distinct net_ids/layers present
    # (typically ~100-300 nets vs millions of segment pairs).
    _seg_nids_by_layer = {}
    _all_ext_seg_nids = set()
    _all_ext_seg_layers = set()
    for s in board_segs:
        sn = s.net_id
        if sn in own_ids:
            continue
        sl = s.layer
        if _has_vias or sl in _cand_layers:
            _all_ext_seg_nids.add(sn)
            _all_ext_seg_layers.add(sl)
            _s_set = _seg_nids_by_layer.get(sl)
            if _s_set is None:
                _seg_nids_by_layer[sl] = {sn}
            else:
                _s_set.add(sn)

    _board_via_nids = {v.net_id for v in board_vias}
    _max_seg_clr = 0.0
    for cn in _cand_nids:
        for sl in _cand_layers:
            for sn in _seg_nids_by_layer.get(sl, ()):
                c_val = _track_pair_clr(cn, sn, sl)
                if c_val > _max_seg_clr:
                    _max_seg_clr = c_val
        if _has_vias:
            for sl in _all_ext_seg_layers:
                for sn in _seg_nids_by_layer.get(sl, ()):
                    c_val = _pair_clr(cn, sn, sl)
                    if c_val > _max_seg_clr:
                        _max_seg_clr = c_val

    _max_via_clr = 0.0
    for cn in _cand_nids:
        for vn in _board_via_nids:
            for sl in _cand_layers:
                c_val = _pair_clr(cn, vn, sl)
                if c_val > _max_via_clr:
                    _max_via_clr = c_val
            if _has_vias:
                c_val = _pair_clr(cn, vn)
                if c_val > _max_via_clr:
                    _max_via_clr = c_val

    _isf = math.isfinite
    _ub_finite = (_isf(_ub_x0) and _isf(_ub_x1) and _isf(_ub_y0) and _isf(_ub_y1)
                  and _ub_x0 <= _ub_x1 and _ub_y0 <= _ub_y1)
    _seg_margin = max(_max_c_hw, _max_cv_r) + _max_seg_clr + 1e-6
    _via_margin = max(_max_c_hw, _max_cv_r) + _max_via_clr + 1e-6
    if h2h > 0.0 and _max_cv_dr > 0.0:
        _via_margin = max(_via_margin, _max_cv_dr + h2h + 1e-6)

    # Filter board_segs to candidate union bbox + margin, and spatially index when large.
    segs_by_layer = {}
    near_v_segs = []
    for s in board_segs:
        sn = s.net_id
        if sn in own_ids:
            continue
        sl = s.layer
        in_cl = sl in _cand_layers
        if not in_cl and not _has_vias:
            continue
        s_hw = s.width * 0.5
        sx, sy, ex, ey = s.start_x, s.start_y, s.end_x, s.end_y
        sx0, sx1 = (sx, ex) if sx <= ex else (ex, sx)
        sy0, sy1 = (sy, ey) if sy <= ey else (ey, sy)
        _m = _seg_margin + s_hw
        if _ub_finite and (sx1 + _m < _ub_x0 or sx0 - _m > _ub_x1 or sy1 + _m < _ub_y0 or sy0 - _m > _ub_y1):
            continue
        rec = (s, sx0, sy0, sx1, sy1, s_hw)
        if in_cl:
            lst = segs_by_layer.get(sl)
            if lst is None:
                segs_by_layer[sl] = [rec]
            else:
                lst.append(rec)
        if _has_vias:
            near_v_segs.append(rec)

    ext_vias = []
    near_board_vias = []
    for v in board_vias:
        vr = v.size * 0.5
        vd = (getattr(v, 'drill', 0.0) or 0.0)
        _vm = _via_margin + max(vr, vd * 0.5)
        vx, vy = v.x, v.y
        if _ub_finite and (vx + _vm < _ub_x0 or vx - _vm > _ub_x1 or vy + _vm < _ub_y0 or vy - _vm > _ub_y1):
            continue
        if v.net_id not in own_ids:
            ext_vias.append((v, vx, vy, vr))
        if _has_vias:
            near_board_vias.append((v, vx, vy, vr, vd))

    # Optional 2D spatial grid for large candidate+obstacle batches (preserves exact checks)
    _use_seg_grid = len(_cand_seg_recs) >= 6
    _seg_grids = {}
    _cell_inv = 0.25  # 4.0mm cells
    _floor = math.floor
    if _use_seg_grid:
        for sl, recs in segs_by_layer.items():
            if len(recs) <= 32:
                continue
            g = {}
            large = []
            max_hw_l = 0.0
            for idx, rec in enumerate(recs):
                rhw = rec[5]
                if not (_isf(rec[1]) and _isf(rec[2]) and _isf(rec[3]) and _isf(rec[4]) and _isf(rhw)):
                    large.append((idx, rec))
                    continue
                if rhw > max_hw_l:
                    max_hw_l = rhw
                gx0 = _floor((rec[1] - rhw) * _cell_inv)
                gx1 = _floor((rec[3] + rhw) * _cell_inv)
                gy0 = _floor((rec[2] - rhw) * _cell_inv)
                gy1 = _floor((rec[4] + rhw) * _cell_inv)
                if gx0 > gx1 or gy0 > gy1 or (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 48:
                    large.append((idx, rec))
                else:
                    item = (idx, rec)
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            b = g.get((gx, gy))
                            if b is None:
                                g[(gx, gy)] = [item]
                            else:
                                b.append(item)
            _seg_grids[sl] = (g, large, max_hw_l)

    _via_grid = None
    _via_large = ()
    _via_max_r = 0.0
    if len(_cand_seg_recs) >= 6 and len(ext_vias) > 32:
        _vg = {}
        _vl = []
        for idx, vrec in enumerate(ext_vias):
            vr = vrec[3]
            if not (_isf(vrec[1]) and _isf(vrec[2]) and _isf(vr)):
                _vl.append(vrec)
                continue
            if vr > _via_max_r:
                _via_max_r = vr
            gx = _floor(vrec[1] * _cell_inv)
            gy = _floor(vrec[2] * _cell_inv)
            b = _vg.get((gx, gy))
            if b is None:
                _vg[(gx, gy)] = [vrec]
            else:
                b.append(vrec)
        _via_grid = _vg
        _via_large = _vl

    owners: set = set()
    for cand, cx0, cy0, cx1, cy1, c_clr_half in _cand_seg_recs:
        cand_pts = None
        cl = cand.layer
        cn = cand.net_id
        _cand_finite = (_isf(cx0) and _isf(cy0) and _isf(cx1) and _isf(cy1) and _isf(c_clr_half))
        sgrid_info = _seg_grids.get(cl) if _cand_finite else None
        if sgrid_info is not None:
            sg, slarge, max_hw_l = sgrid_info
            qpad = c_clr_half + max_hw_l + _max_seg_clr + 1e-6
            qx0 = _floor((cx0 - qpad) * _cell_inv)
            qx1 = _floor((cx1 + qpad) * _cell_inv)
            qy0 = _floor((cy0 - qpad) * _cell_inv)
            qy1 = _floor((cy1 + qpad) * _cell_inv)
            seen = set()
            cand_s_iter = []
            for gx in range(qx0, qx1 + 1):
                for gy in range(qy0, qy1 + 1):
                    b = sg.get((gx, gy))
                    if not b:
                        continue
                    for idx, rec in b:
                        if idx not in seen:
                            seen.add(idx)
                            cand_s_iter.append(rec)
            for idx, rec in slarge:
                if idx not in seen:
                    seen.add(idx)
                    cand_s_iter.append(rec)
        else:
            cand_s_iter = segs_by_layer.get(cl, ())

        for s, sx0, sy0, sx1, sy1, s_hw in cand_s_iter:
            sn = s.net_id
            if sn in owners:
                continue
            need = c_clr_half + s_hw + _track_pair_clr(cn, sn, cl)
            if cx1 + need < sx0 or cx0 - need > sx1 or cy1 + need < sy0 or cy0 - need > sy1:
                continue
            if cand_pts is None:
                cand_pts = list(_seg_points(cand))
            if any(point_to_segment_distance(px, py, s.start_x, s.start_y,
                                             s.end_x, s.end_y) < need
                   for px, py in cand_pts):
                owners.add(sn)
                if not collect:
                    return owners

        if _via_grid is not None and _cand_finite:
            vpad = c_clr_half + _via_max_r + _max_via_clr + 1e-6
            vx0 = _floor((cx0 - vpad) * _cell_inv)
            vx1 = _floor((cx1 + vpad) * _cell_inv)
            vy0 = _floor((cy0 - vpad) * _cell_inv)
            vy1 = _floor((cy1 + vpad) * _cell_inv)
            cand_v_iter = list(_via_large) if _via_large else []
            for gx in range(vx0, vx1 + 1):
                for gy in range(vy0, vy1 + 1):
                    b = _via_grid.get((gx, gy))
                    if b:
                        cand_v_iter.extend(b)
        else:
            cand_v_iter = ext_vias

        for v, vx, vy, vr in cand_v_iter:
            vn = v.net_id
            if vn in owners:
                continue
            need = c_clr_half + vr + _pair_clr(cn, vn, cl)
            if vx < cx0 - need or vx > cx1 + need or vy < cy0 - need or vy > cy1 + need:
                continue
            if cand_pts is None:
                cand_pts = list(_seg_points(cand))
            if any(math.hypot(px - vx, py - vy) < need for px, py in cand_pts):
                owners.add(vn)
                if not collect:
                    return owners

    for cv, cv_r, cv_drill in _cand_via_recs:
        cvx, cvy = cv.x, cv.y
        cvn = cv.net_id
        for v, vx, vy, vr, v_drill in near_board_vias:
            vn = v.net_id
            if vn in owners:
                continue
            if vn in own_ids:
                # Only exempt a coincident via of the EXACT same net (never a P/N
                # diff-pair partner via sitting on top of the other half).
                if vn != cvn:
                    need = cv_r + vr + _pair_clr(cvn, vn)
                    if h2h > 0 and cv_drill > 0 and v_drill > 0:
                        need = max(need, cv_drill * 0.5 + v_drill * 0.5 + h2h)
                    if abs(cvx - vx) >= need or abs(cvy - vy) >= need:
                        continue
                    if math.hypot(cvx - vx, cvy - vy) < need:
                        owners.add(vn)
                        if not collect:
                            return owners
                    continue
                if h2h > 0 and cv_drill > 0 and v_drill > 0:
                    hneed = cv_drill * 0.5 + v_drill * 0.5 + h2h
                    if abs(cvx - vx) < hneed and abs(cvy - vy) < hneed:
                        dist = math.hypot(cvx - vx, cvy - vy)
                        if dist > 1e-4 and dist < hneed:
                            owners.add(vn)
                            if not collect:
                                return owners
                continue
            need = cv_r + vr + _pair_clr(cvn, vn)
            if h2h > 0 and cv_drill > 0 and v_drill > 0:
                need = max(need, cv_drill * 0.5 + v_drill * 0.5 + h2h)
            if abs(cvx - vx) >= need or abs(cvy - vy) >= need:
                continue
            if math.hypot(cvx - vx, cvy - vy) < need:
                owners.add(vn)
                if not collect:
                    return owners
        for s, sx0, sy0, sx1, sy1, s_hw in near_v_segs:
            sn = s.net_id
            if sn in owners:
                continue
            need = cv_r + s_hw + _pair_clr(cvn, sn, s.layer)
            if cvx + need < sx0 or cvx - need > sx1 or cvy + need < sy0 or cvy - need > sy1:
                continue
            if point_to_segment_distance(cvx, cvy, s.start_x, s.start_y,
                                         s.end_x, s.end_y) < need:
                owners.add(sn)
                if not collect:
                    return owners
    return owners


def _copper_conflicts(pcb_data: PCBData, config: GridRouteConfig,
                      own_ids: set, segments, vias) -> bool:
    """True if any candidate segment/via violates clearance against any
    foreign segment/via currently on the board."""
    return bool(_conflict_sweep(pcb_data, config, own_ids, segments, vias,
                                collect=False))


def conflict_owner_ids(pcb_data: PCBData, config: GridRouteConfig,
                       own_ids: set, segments, vias) -> set:
    """Every net owning board copper that blocks a full restore of the
    candidate copper (#622 victim-priority restore)."""
    return _conflict_sweep(pcb_data, config, own_ids, segments, vias,
                           collect=True)


def _stub_subset(pcb_data: PCBData, net_id: int, segments, vias,
                 max_len_mm: float = 2.0):
    """The escape-stub portion of the saved copper: short segments starting
    at one of the net's pad centers, walked one hop, plus vias on their
    far ends."""
    pads = pcb_data.pads_by_net.get(net_id, [])
    if not pads:
        return [], []
    pad_pts = [(p.global_x, p.global_y) for p in pads]
    stub_segs = []
    ends = set()
    for s in segments:
        if math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) > max_len_mm:
            continue
        for (px, py) in pad_pts:
            if (abs(s.start_x - px) < 1e-3 and abs(s.start_y - py) < 1e-3):
                stub_segs.append(s)
                ends.add((round(s.end_x, 3), round(s.end_y, 3)))
                break
            if (abs(s.end_x - px) < 1e-3 and abs(s.end_y - py) < 1e-3):
                stub_segs.append(s)
                ends.add((round(s.start_x, 3), round(s.start_y, 3)))
                break
    stub_vias = [v for v in vias
                 if (round(v.x, 3), round(v.y, 3)) in ends
                 or any(abs(v.x - px) < 1e-3 and abs(v.y - py) < 1e-3
                        for px, py in pad_pts)]
    return stub_segs, stub_vias


def try_terminal_restore(pcb_data: PCBData, config: GridRouteConfig,
                         net_id: int, working_obstacles=None,
                         net_obstacles_cache=None) -> Optional[str]:
    """At a rip victim's TERMINAL reroute failure: 'full' when the saved
    copper is conflict-free AND grades connected (caller must then run
    restore_net, which pops the registry and does all bookkeeping);
    'full_open' when it is conflict-free but the restored net would still
    have disconnected pads -- the caller should restore it (more copper
    than nothing) WITHOUT counting a success; 'stub' when only the escape
    subset could be re-inserted (done here, pcb_data-only); None when
    nothing was recoverable."""
    reg = getattr(pcb_data, '_rip_saved', None)
    payload = reg.get(net_id) if reg else None
    if payload is None:
        return None
    saved_result, ripped_ids, _was = payload
    segments = saved_result.get('new_segments') or []
    vias = saved_result.get('new_vias') or []
    if not segments and not vias:
        return None
    own = set(ripped_ids) | {net_id}

    if not _copper_conflicts(pcb_data, config, own, segments, vias):
        # Conflict-free is necessary, not sufficient (run-7 E2): the saved
        # payload can itself be partial -- recorded off a net that was already
        # broken, or one whose copper never covered every pad -- and restoring
        # it while claiming success ships an open net reported as routed.
        # Grade the POST-RESTORE state (the net's copper still on the board
        # plus the payload) with the authoritative union-find, per member net
        # (a pair payload carries both ids in ripped_ids).
        try:
            from check_connected import (check_net_connectivity,
                                         net_break_within_outlines)
            for _nid in sorted(own):
                pads = pcb_data.pads_by_net.get(_nid, [])
                if len(pads) < 2:
                    continue
                segs_all = ([s for s in pcb_data.segments if s.net_id == _nid]
                            + [s for s in segments if s.net_id == _nid])
                vias_all = ([v for v in pcb_data.vias if v.net_id == _nid]
                            + [v for v in vias if v.net_id == _nid])
                zones = [z for z in getattr(pcb_data, 'zones', []) or []
                         if z.net_id == _nid]
                _r = check_net_connectivity(_nid, segs_all, vias_all, pads,
                                            zones, tolerance=0.02,
                                            pcb_data=pcb_data)
                _broken, _dp = net_break_within_outlines(pcb_data, _r)
                if _broken and _dp:
                    return 'full_open'
        except Exception as _e:
            # Grading must never turn a restorable net into a strip, so a
            # grader failure still restores the copper -- but as
            # 'full_open', not 'full' (review finding F5): 'full' counts a
            # SUCCESS and bypasses the coverage gate, so a systematic
            # grader failure (an import error in check_connected) would
            # silently reinstate the run-7 E2 over-claim across every
            # terminal restore of the run. 'full_open' restores the same
            # copper, counts the net failed, and keeps it in the disturbed
            # set -- pessimistic and honest.
            print(f"  WARNING: rip-restore connectivity grading failed for net "
                  f"{net_id} ({type(_e).__name__}: {_e}); restoring the copper "
                  f"as 'full_open' (counted FAILED, unverified) rather than "
                  f"claiming an unchecked success")
            return 'full_open'
        return 'full'

    # #806: a pair payload carries BOTH members' copper under two ids
    # (ripped_ids); walking only `net_id`'s pads kept the P stub and dropped
    # the N stub. Collect the escape subset per member id.
    stub_segs, stub_vias = [], []
    _seen_s, _seen_v = set(), set()
    for _nid in sorted(own):
        _ss, _sv = _stub_subset(pcb_data, _nid, segments, vias)
        stub_segs += [s for s in _ss if id(s) not in _seen_s]
        _seen_s.update(id(s) for s in _ss)
        stub_vias += [v for v in _sv if id(v) not in _seen_v]
        _seen_v.update(id(v) for v in _sv)
    kept_s = [s for s in stub_segs
              if not _copper_conflicts(pcb_data, config, own, [s], [])]
    kept_v = [v for v in stub_vias
              if not _copper_conflicts(pcb_data, config, own, [], [v])]
    if not kept_s and not kept_v:
        return None
    # IDEMPOTENCE. The caller does NOT pop the registry on the 'stub' path
    # (only 'full'/'full_open' go through restore_net, which pops), so a net
    # that terminally fails again is re-offered the SAME saved payload and
    # this would extend pcb_data with copper that is already on the board --
    # measured on ulx3s as 4 stub restores of one net, and duplicate object
    # entries in the BOARD ledger. A duplicate entry is never harmless: the
    # write model holds the object once (so the ledger reports phantom
    # board-only copper), obstacles get double-stamped (#208/#309), and
    # gates that treat the list as a node set are defeated (#195).
    # Same-net copper is exempt from _copper_conflicts via `own`, so the
    # conflict check above cannot catch this -- identity is what matters.
    _present_s = {id(s) for s in pcb_data.segments}
    _present_v = {id(v) for v in pcb_data.vias}
    kept_s = [s for s in kept_s if id(s) not in _present_s]
    kept_v = [v for v in kept_v if id(v) not in _present_v]
    if not kept_s and not kept_v:
        return 'stub'   # already restored by an earlier terminal failure
    # Mirror rip_up_net's own cache maintenance (remove entry -> mutate
    # pcb_data -> recompute -> add entry): the restored stubs become map
    # obstacles for every later net this run, the cache entry keeps
    # mirroring the board, and every map op is a complete-entry add/remove
    # -- #309 ref-counts balanced by construction.
    # #806: EVERY member id of the payload (P and N of a pair), and a net
    # with no entry yet gets one -- rip_up_net recomputes unconditionally, so
    # any net with a payload has an entry; this mirrors that rather than
    # extending pcb_data with copper the map never sees.
    pcb_data.segments.extend(kept_s)
    pcb_data.vias.extend(kept_v)
    from obstacle_cache import refresh_net_obstacles
    refresh_net_obstacles(working_obstacles, net_obstacles_cache, pcb_data,
                          config, sorted(own))
    name = pcb_data.nets[net_id].name if net_id in pcb_data.nets else str(net_id)
    print(f"  RIP-RESTORE (#468): {name} remains UNROUTED -- kept only its "
          f"escape stub ({len(kept_s)} seg(s), {len(kept_v)} via(s)) so the "
          f"pads keep their landing sites; full restore would short against "
          f"copper routed since the rip")
    return 'stub'

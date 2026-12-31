"""Unified clearance, NPTH, pairwise-moat, and rule-area keepout legality core.

Single source of truth shared across obstacle_map, plane_obstacle_builder,
plane_region_connector, plane_pad_tap, and pcb_modification so copper clearance,
pairwise .kicad_dru moats, NPTH copper-to-hole floors, and native/user/net
rule-area keepouts never drift out of sync between engines (Wave 16 Track 16B).
"""
from __future__ import annotations

import math
from typing import Optional


def coupled_track_pair_clearance(
    config,
    net_a: Optional[int],
    net_b: Optional[int],
    layer: Optional[str],
) -> Optional[float]:
    """Canonical coupled Track-Track rule clearance (mm) between ``net_a`` and
    ``net_b`` on ``layer``, or ``None`` when no coupled Track-Track rule applies.

    Shared by ``effective_pair_clearance`` and ``pcb_modification``'s exact
    segment checker so coupled Track-Track precedence is symmetric and identical
    across every call site (Codex P14-M2)."""
    if config is None or net_a is None or net_b is None or net_a == net_b or layer is None:
        return None
    _base_cp = None
    _rules = getattr(config, 'rules', None)
    if _rules is not None and hasattr(_rules, 'coupled_pair_clearance'):
        _c = _rules.coupled_pair_clearance(net_a, net_b, layer, ('track', 'track'))
        if _c is not None:
            _v = getattr(_c, 'kicad_min', None)
            if _v is None:
                _v = getattr(_c, 'min', None)
            if _v is not None:
                _base_cp = float(_v)
    if _base_cp is None:
        _cp_map = getattr(config, 'coupled_pair_clearances', None)
        if _cp_map:
            _cp = _cp_map.get(frozenset((net_a, net_b)))
            if isinstance(_cp, dict):
                _v = (_cp.get('track') or {}).get(layer)
                if _v is not None:
                    _base_cp = float(_v)
    if _base_cp is None:
        return None
    # Codex P20-M2: honor independently supplied explicit caller partner safety
    # floors above a positive coupled Track-Track rule (while still allowing the
    # coupled rule to relax generic obstacle track_clearances / DRU exemptions).
    try:
        from kicad_dru import resolve_track_clearance_state as _res_tcs_cp
        _exp_tp = _res_tcs_cp(config).get('explicit_tp') or {}
        _epv = _exp_tp.get(frozenset((net_a, net_b)))
        if _epv is not None and float(_epv) > _base_cp:
            return float(_epv)
    except Exception:
        pass
    return _base_cp


def effective_pair_clearance(
    config,
    pcb_data,
    net_a: Optional[int],
    net_b: int,
    layer: Optional[str] = None,
    *,
    kind: str = 'layer',
    base: Optional[float] = None,
    pad=None,
    other_pad=None,
    type_a: Optional[str] = None,
    type_b: Optional[str] = None,
) -> float:
    """Single verdict clearance (mm) between net_a and net_b:
    netclasses + .kicad_dru layer/track/coupled rules + pairwise moats + pad override."""
    if config is None:
        c = float(base or 0.0)
    elif kind == 'stack':
        obs = config.obstacle_clearance(net_b) if base is None else max(float(base), config.obstacle_clearance(net_b))
        c = config.stack_clearance(obs)
        if net_a is not None and hasattr(config, 'pair_clearance'):
            c = max(c, config.pair_clearance(net_a, net_b, kind='stack'))
    elif kind == 'track':
        _cp_tt = coupled_track_pair_clearance(config, net_a, net_b, layer)
        if _cp_tt is not None:
            c = _cp_tt
        else:
            obs = config.obstacle_clearance(net_b) if base is None else max(float(base), config.obstacle_clearance(net_b))
            c_l = config.layer_clearance(layer, obs) if layer is not None else obs
            _tp_map = getattr(config, 'track_partner_clearances', None)
            _has_tp = bool(net_a is not None and _tp_map and frozenset((net_a, net_b)) in _tp_map)
            if _has_tp and hasattr(config, 'pair_clearance'):
                _eff_base = (
                    config.clearance if base is None
                    else max(float(base), float(getattr(config, 'clearance', 0.0) or 0.0))
                )
                c = max(c_l, config.pair_clearance(net_a, net_b, layer, kind='track', base=_eff_base))
            else:
                c = config.track_obstacle_clearance(net_b, c_l)
                if net_a is not None and hasattr(config, 'pair_clearance'):
                    c = max(c, config.pair_clearance(net_a, net_b, layer, kind='track'))
    else:
        obs = config.obstacle_clearance(net_b) if base is None else max(float(base), config.obstacle_clearance(net_b))
        c = config.layer_clearance(layer, obs) if layer is not None else obs
        if net_a is not None and hasattr(config, 'pair_clearance'):
            c = max(c, config.pair_clearance(net_a, net_b, layer, kind='layer'))

    if pcb_data is not None and net_a is not None and getattr(pcb_data, '_pairwise_clearances', None):
        from pairwise_clearances import pair_min_clearance
        _pw_ta = type_a if type_a is not None else ('track' if kind == 'track' else None)
        _pw_tb = type_b if type_b is not None else ('track' if kind == 'track' else None)
        c = max(c, pair_min_clearance(
            pcb_data, net_a, net_b, None if kind == 'stack' else layer,
            type_a=_pw_ta, type_b=_pw_tb,
        ))

    if pad is not None:
        if config is not None and hasattr(config, 'pad_override_clearance'):
            c = config.pad_override_clearance(c, pad, other_pad)
        else:
            c = max(c, float(getattr(pad, 'local_clearance', 0.0) or 0.0))
            if other_pad is not None:
                c = max(c, float(getattr(other_pad, 'local_clearance', 0.0) or 0.0))
    return float(c)


def effective_npth_clearance(
    config,
    pcb_data,
    *,
    clearance: Optional[float] = None,
    floor_with_fab: bool = True,
    pad=None,
) -> float:
    """Single copper-to-NPTH-hole floor (mm):
    max(clearance, fab NPTH floor if enabled, resolve_hole_clearance, pad.local_clearance)."""
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    from obstacle_map import resolve_hole_clearance

    c = float(clearance) if clearance is not None else float(getattr(config, 'clearance', 0.0) or 0.0)
    if floor_with_fab:
        c = max(c, float(NPTH_TO_TRACK_CLEARANCE))
    if pcb_data is not None and config is not None:
        c = max(c, float(resolve_hole_clearance(pcb_data, config) or 0.0))
    if pad is not None:
        c = max(c, float(getattr(pad, 'local_clearance', 0.0) or 0.0))
    return c


_MOAT_GRID_CELL = 4.0


def _get_moat_rules_index(pcb_data, moats):
    sig = (
        id(moats),
        len(moats),
        tuple((
            float(m['clearance']),
            frozenset(m['group_a']),
            frozenset(m['group_b']),
            frozenset(m['layers']),
            m.get('type_pairs'),
        ) for m in moats),
    )
    cached = getattr(pcb_data, '_moat_rules_cache', None)
    if cached is not None and cached[0] == sig:
        return cached[1]
    by_net_layer = {}
    all_nids = set()
    all_layers = set()
    for m in moats:
        clr = float(m['clearance'])
        ga = m['group_a']
        gb = m['group_b']
        layers = m['layers']
        tp = m.get('type_pairs')
        fwd_tt = (tp is None) or (('track', 'track') in tp)
        fwd_tv = (tp is None) or (('track', 'via') in tp)
        fwd_tp = (tp is None) or (('track', 'pad') in tp)
        rev_tt = (tp is None) or (('track', 'track') in tp)
        rev_tv = (tp is None) or (('via', 'track') in tp)
        rev_tp = (tp is None) or (('pad', 'track') in tp)
        if not (fwd_tt or fwd_tv or fwd_tp or rev_tt or rev_tv or rev_tp):
            continue
        all_nids.update(ga)
        all_nids.update(gb)
        all_layers.update(layers)
        for lyr in layers:
            if fwd_tt or fwd_tv or fwd_tp:
                for nid in ga:
                    slot = by_net_layer.get((nid, lyr))
                    if slot is None:
                        slot = ({}, {}, {})
                        by_net_layer[(nid, lyr)] = slot
                    d_tt, d_tv, d_tp = slot
                    for onid in gb:
                        if onid == nid:
                            continue
                        if fwd_tt and clr > d_tt.get(onid, 0.0):
                            d_tt[onid] = clr
                        if fwd_tv and clr > d_tv.get(onid, 0.0):
                            d_tv[onid] = clr
                        if fwd_tp and clr > d_tp.get(onid, 0.0):
                            d_tp[onid] = clr
            if rev_tt or rev_tv or rev_tp:
                for nid in gb:
                    slot = by_net_layer.get((nid, lyr))
                    if slot is None:
                        slot = ({}, {}, {})
                        by_net_layer[(nid, lyr)] = slot
                    d_tt, d_tv, d_tp = slot
                    for onid in ga:
                        if onid == nid:
                            continue
                        if rev_tt and clr > d_tt.get(onid, 0.0):
                            d_tt[onid] = clr
                        if rev_tv and clr > d_tv.get(onid, 0.0):
                            d_tv[onid] = clr
                        if rev_tp and clr > d_tp.get(onid, 0.0):
                            d_tp[onid] = clr
    packed = {}
    for k, (d_tt, d_tv, d_tp) in by_net_layer.items():
        if not (d_tt or d_tv or d_tp):
            continue
        max_c = max(
            max(d_tt.values(), default=0.0),
            max(d_tv.values(), default=0.0),
            max(d_tp.values(), default=0.0),
        )
        other_cu = frozenset(d_tt.keys()) | frozenset(d_tv.keys())
        packed[k] = (d_tt, d_tv, d_tp, max_c, other_cu)
    res = (packed, frozenset(all_nids), frozenset(all_layers))
    try:
        pcb_data._moat_rules_cache = (sig, res)
    except Exception:
        pass
    return res


def _get_moat_copper_grid(pcb_data, all_nids, all_layers):
    segs = getattr(pcb_data, 'segments', None) or ()
    vias = getattr(pcb_data, 'vias', None) or ()
    stail = segs[-1] if segs else None
    vtail = vias[-1] if vias else None
    base_sig = (
        id(segs), len(segs), id(vias), len(vias),
        getattr(pcb_data, '_copper_epoch', 0),
        all_nids, all_layers,
        (stail.start_x, stail.start_y, stail.end_x, stail.end_y,
         stail.layer, stail.width, stail.net_id) if stail is not None else None,
        (vtail.x, vtail.y, vtail.size, vtail.net_id) if vtail is not None else None,
    )
    trust = getattr(pcb_data, '_foreign_seg_arr_trust', False)
    cached = getattr(pcb_data, '_moat_copper_grid_cache', None)
    if trust and cached is not None and cached[0] == base_sig:
        return cached[1]
    if not trust:
        try:
            from grid_router import fast_copper_geom_digest as _fcgd
        except Exception:
            _fcgd = None
        if _fcgd is not None:
            _cd = _fcgd(segs, vias)
            full_sig = base_sig + (_cd,) if _cd is not None else None
        else:
            full_sig = base_sig + (
                tuple((s.net_id, s.layer, s.start_x, s.start_y, s.end_x, s.end_y, s.width)
                      for s in segs if s.net_id in all_nids and s.layer in all_layers),
                tuple((v.net_id, v.x, v.y, v.size) for v in vias if v.net_id in all_nids),
            )
        if full_sig is not None and cached is not None and cached[2] == full_sig:
            return cached[1]
    else:
        full_sig = None

    inv = 1.0 / _MOAT_GRID_CELL
    seg_grid = {}
    via_grid = {}
    import math as _m
    _floor = _m.floor

    for s in segs:
        snid = s.net_id
        if snid not in all_nids:
            continue
        sl = s.layer
        if sl not in all_layers:
            continue
        x1, y1, x2, y2 = s.start_x, s.start_y, s.end_x, s.end_y
        shw = (s.width or 0.0) * 0.5
        sx0 = (x1 if x1 <= x2 else x2) - shw
        sx1 = (x2 if x1 <= x2 else x1) + shw
        sy0 = (y1 if y1 <= y2 else y2) - shw
        sy1 = (y2 if y1 <= y2 else y1) + shw
        rec = (snid, x1, y1, x2, y2, shw, sx0, sx1, sy0, sy1, id(s))
        cx0 = _floor(sx0 * inv)
        cx1 = _floor(sx1 * inv)
        cy0 = _floor(sy0 * inv)
        cy1 = _floor(sy1 * inv)
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                key = (sl, cx, cy)
                lst = seg_grid.get(key)
                if lst is None:
                    seg_grid[key] = [rec]
                else:
                    lst.append(rec)

    for v in vias:
        vnid = v.net_id
        if vnid not in all_nids:
            continue
        vx, vy = v.x, v.y
        vr = (v.size or 0.0) * 0.5
        rec = (vnid, vx, vy, vr, id(v))
        cx0 = _floor((vx - vr) * inv)
        cx1 = _floor((vx + vr) * inv)
        cy0 = _floor((vy - vr) * inv)
        cy1 = _floor((vy + vr) * inv)
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                key = (cx, cy)
                lst = via_grid.get(key)
                if lst is None:
                    via_grid[key] = [rec]
                else:
                    lst.append(rec)

    val = (seg_grid, via_grid)
    try:
        pcb_data._moat_copper_grid_cache = (base_sig, val, full_sig)
    except Exception:
        pass
    return val


def _get_moat_pad_grid(pcb_data, all_nids, all_layers):
    pbn = getattr(pcb_data, 'pads_by_net', None) or {}
    trust = getattr(pcb_data, '_foreign_pad_arr_trust', False)
    base_sig = (id(pbn), all_nids, all_layers)
    cached = getattr(pcb_data, '_moat_pad_grid_cache', None)
    if trust and cached is not None and cached[0] == base_sig:
        return cached[1]
    if not trust:
        from single_ended_routing import _pad_geom_sig
        full_sig = (base_sig, _pad_geom_sig(pbn))
        if cached is not None and cached[2] == full_sig:
            return cached[1]
    else:
        full_sig = None

    inv = 1.0 / _MOAT_GRID_CELL
    import math as _m
    _floor = _m.floor
    pad_grid = {}
    for nid in all_nids:
        pads = pbn.get(nid)
        if not pads:
            continue
        for p in pads:
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                continue
            pls = getattr(p, 'layers', ()) or ()
            if '*.Cu' in pls or (getattr(p, 'drill', 0.0) or 0.0):
                target_layers = all_layers
            else:
                target_layers = [l for l in pls if l in all_layers]
                if not target_layers:
                    continue
            px, py = p.global_x, p.global_y
            pr = max(getattr(p, 'size_x', 0.0) or 0.0, getattr(p, 'size_y', 0.0) or 0.0) * 0.75
            rec = (nid, px, py, pr, p, id(p))
            cx0 = _floor((px - pr) * inv)
            cx1 = _floor((px + pr) * inv)
            cy0 = _floor((py - pr) * inv)
            cy1 = _floor((py + pr) * inv)
            for lyr in target_layers:
                for cx in range(cx0, cx1 + 1):
                    for cy in range(cy0, cy1 + 1):
                        key = (lyr, cx, cy)
                        lst = pad_grid.get(key)
                        if lst is None:
                            pad_grid[key] = [rec]
                        else:
                            lst.append(rec)
    try:
        pcb_data._moat_pad_grid_cache = (base_sig, pad_grid, full_sig)
    except Exception:
        pass
    return pad_grid



try:
    from grid_router import fast_domain_copper_digest as _CC_FAST_DOMAIN_COPPER_DIGEST
except Exception:
    _CC_FAST_DOMAIN_COPPER_DIGEST = None


def _get_domain_moat_copper_grid(pcb_data, other_nids, all_layers):
    """Per-domain 4mm spatial grid over ONLY `other_nids` segments/vias,
    validated via Rust `fast_domain_copper_digest` and reused O(1) inside
    synchronized `_foreign_seg_arr_trust` scopes via `_copper_trust_gen`."""
    segs = getattr(pcb_data, 'segments', None) or ()
    vias = getattr(pcb_data, 'vias', None) or ()
    dkey = (other_nids, all_layers)
    dcache = getattr(pcb_data, '_moat_domain_grids', None)
    if dcache is None:
        dcache = {}
        try:
            pcb_data._moat_domain_grids = dcache
        except Exception:
            pass
    hit = dcache.get(dkey)
    _pd = getattr(pcb_data, '__dict__', None)
    _tgen = _pd.get('_copper_trust_gen') if _pd is not None else None
    _trust = bool(getattr(pcb_data, '_foreign_seg_arr_trust', False)) and (_tgen is not None)
    _tkey = (
        id(segs), len(segs), id(vias), len(vias),
        getattr(pcb_data, '_copper_epoch', 0),
        _tgen,
    ) if _trust else None
    if _trust and hit is not None and len(hit) >= 3 and hit[2] == _tkey:
        return hit[1]
    _fdcd = _CC_FAST_DOMAIN_COPPER_DIGEST
    _cd = _fdcd(segs, vias, other_nids) if _fdcd is not None else None
    if _cd is not None:
        sig = _cd
    else:
        sig = (
            tuple((s.net_id, s.layer, s.start_x, s.start_y, s.end_x, s.end_y, s.width)
                  for s in segs if s.net_id in other_nids and s.layer in all_layers),
            tuple((v.net_id, v.x, v.y, v.size) for v in vias if v.net_id in other_nids),
        )
    if hit is not None and hit[0] == sig:
        if _trust:
            dcache[dkey] = (sig, hit[1], _tkey)
        return hit[1]

    inv = 1.0 / _MOAT_GRID_CELL
    seg_grid = {}
    via_grid = {}
    import math as _m
    _floor = _m.floor

    for s in segs:
        snid = s.net_id
        if snid not in other_nids:
            continue
        sl = s.layer
        if sl not in all_layers:
            continue
        x1, y1, x2, y2 = s.start_x, s.start_y, s.end_x, s.end_y
        shw = (s.width or 0.0) * 0.5
        sx0 = (x1 if x1 <= x2 else x2) - shw
        sx1 = (x2 if x1 <= x2 else x1) + shw
        sy0 = (y1 if y1 <= y2 else y2) - shw
        sy1 = (y2 if y1 <= y2 else y1) + shw
        rec = (snid, x1, y1, x2, y2, shw, sx0, sx1, sy0, sy1, id(s))
        for cx in range(_floor(sx0 * inv), _floor(sx1 * inv) + 1):
            for cy in range(_floor(sy0 * inv), _floor(sy1 * inv) + 1):
                key = (sl, cx, cy)
                lst = seg_grid.get(key)
                if lst is None:
                    seg_grid[key] = [rec]
                else:
                    lst.append(rec)

    for v in vias:
        vnid = v.net_id
        if vnid not in other_nids:
            continue
        vx, vy = v.x, v.y
        vr = (v.size or 0.0) * 0.5
        rec = (vnid, vx, vy, vr, id(v))
        for cx in range(_floor((vx - vr) * inv), _floor((vx + vr) * inv) + 1):
            for cy in range(_floor((vy - vr) * inv), _floor((vy + vr) * inv) + 1):
                key = (cx, cy)
                lst = via_grid.get(key)
                if lst is None:
                    via_grid[key] = [rec]
                else:
                    lst.append(rec)

    val = (seg_grid, via_grid)
    if len(dcache) >= 32:
        dcache.clear()
    dcache[dkey] = (sig, val, _tkey)
    return val


def segment_violates_pairwise_moats(
    pcb_data,
    net_id: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    layer: str,
    width: float,
    eps: float = 1e-4,
) -> bool:
    """True if segment (x1,y1)-(x2,y2) on `layer` violates any attached
    `pcb_data._pairwise_clearances` moat against foreign segments, vias, or pads.
    O(1) no-op when no pairwise moats exist on `pcb_data`."""
    moats = getattr(pcb_data, '_pairwise_clearances', None)
    if not moats or not net_id:
        return False
    by_net_layer, all_nids, all_layers = _get_moat_rules_index(pcb_data, moats)
    entry = by_net_layer.get((net_id, layer))
    if entry is None:
        return False
    req_tt, req_tv, req_tp, max_clr, other_nids_f = entry

    from geometry_utils import point_to_segment_distance, segment_to_segment_distance
    from check_drc import segment_pad_gap
    import math as _m

    hw = width * 0.5
    reach = hw + max_clr
    bx0, bx1 = (x1, x2) if x1 <= x2 else (x2, x1)
    by0, by1 = (y1, y2) if y1 <= y2 else (y2, y1)
    inv = 1.0 / _MOAT_GRID_CELL
    qcx0 = _m.floor((bx0 - reach) * inv)
    qcx1 = _m.floor((bx1 + reach) * inv)
    qcy0 = _m.floor((by0 - reach) * inv)
    qcy1 = _m.floor((by1 + reach) * inv)
    multi_cell = (qcx1 > qcx0) or (qcy1 > qcy0)

    seg_grid, via_grid = (_get_domain_moat_copper_grid(pcb_data, other_nids_f, all_layers)
                          if other_nids_f else (None, None))
    if seg_grid and req_tt:
        seen_s = set() if multi_cell else None
        for cx in range(qcx0, qcx1 + 1):
            for cy in range(qcy0, qcy1 + 1):
                bucket = seg_grid.get((layer, cx, cy))
                if not bucket:
                    continue
                for snid, sx1_, sy1_, sx2_, sy2_, shw, sbx0, sbx1, sby0, sby1, sid in bucket:
                    mclr = req_tt.get(snid)
                    if mclr is None:
                        continue
                    if seen_s is not None:
                        if sid in seen_s:
                            continue
                        seen_s.add(sid)
                    need_core = hw + mclr
                    if (sbx1 < bx0 - need_core or sbx0 > bx1 + need_core
                            or sby1 < by0 - need_core or sby0 > by1 + need_core):
                        continue
                    if segment_to_segment_distance(x1, y1, x2, y2, sx1_, sy1_, sx2_, sy2_) < need_core + shw - eps:
                        return True

    if via_grid and req_tv:
        seen_v = set() if multi_cell else None
        for cx in range(qcx0, qcx1 + 1):
            for cy in range(qcy0, qcy1 + 1):
                bucket = via_grid.get((cx, cy))
                if not bucket:
                    continue
                for vnid, vx, vy, vr, vid in bucket:
                    mclr = req_tv.get(vnid)
                    if mclr is None:
                        continue
                    if seen_v is not None:
                        if vid in seen_v:
                            continue
                        seen_v.add(vid)
                    need = hw + vr + mclr
                    if vx < bx0 - need or vx > bx1 + need or vy < by0 - need or vy > by1 + need:
                        continue
                    if point_to_segment_distance(vx, vy, x1, y1, x2, y2) < need - eps:
                        return True

    pad_grid = _get_moat_pad_grid(pcb_data, all_nids, all_layers) if req_tp else None
    if pad_grid:
        seen_p = set() if multi_cell else None
        for cx in range(qcx0, qcx1 + 1):
            for cy in range(qcy0, qcy1 + 1):
                bucket = pad_grid.get((layer, cx, cy))
                if not bucket:
                    continue
                for pnid, px, py, pr, pad, pid in bucket:
                    mclr = req_tp.get(pnid)
                    if mclr is None:
                        continue
                    if seen_p is not None:
                        if pid in seen_p:
                            continue
                        seen_p.add(pid)
                    need = hw + mclr
                    if (px + pr < bx0 - need or px - pr > bx1 + need
                            or py + pr < by0 - need or py - pr > by1 + need):
                        continue
                    if segment_pad_gap(x1, y1, x2, y2, pad) < need - eps:
                        return True
    return False


def _ko_layer_matches(klayers, layer: str) -> bool:
    if not klayers:
        return True
    if layer in klayers or "*.Cu" in klayers:
        return True
    if layer in ("F.Cu", "B.Cu") and ("F&B.Cu" in klayers or "F&B" in klayers):
        return True
    return False


def collect_user_keepout_polygons(pcb_data, config, layers=None) -> list:
    """Return normalized, layer-filtered user keepout polygons shared by BOTH
    track and via validation (Codex P72-H2, P72-M1).

    Honors ``config.keepout_enabled`` and ``config.keepout_layer``, collecting
    from ``pcb_data.keepout_zones``, ``pcb_data.board_info.keepout_zones``, and
    ``config.keepout_zones`` (supporting graphical polygon objects with
    ``.points``/``.layer``, dicts with ``polygon``/``layer``, and raw point lists).
    Copper-scoped keepouts (e.g. ``layer="F.Cu"``) are matched against ``layers``
    when provided; non-copper graphical layers (e.g. ``User.2``) are filtered
    against ``config.keepout_layer``."""
    if config is not None and not getattr(config, "keepout_enabled", False):
        return []
    want_layer = getattr(config, "keepout_layer", None) if config is not None else None
    sources = []
    if pcb_data is not None:
        sources.append(getattr(pcb_data, "keepout_zones", None) or ())
        bi = getattr(pcb_data, "board_info", None)
        if bi is not None:
            sources.append(getattr(bi, "keepout_zones", None) or ())
    if config is not None:
        sources.append(getattr(config, "keepout_zones", None) or ())
    out = []
    seen = set()
    for src_seq in sources:
        for u_zone in src_seq:
            if isinstance(u_zone, dict):
                z_lyr = u_zone.get("layer")
                u_poly = u_zone.get("polygon") or u_zone.get("points")
            else:
                z_lyr = getattr(u_zone, "layer", None)
                u_poly = getattr(u_zone, "points", None)
                if u_poly is None:
                    u_poly = getattr(u_zone, "polygon", None)
                if u_poly is None and isinstance(u_zone, (list, tuple)):
                    u_poly = u_zone
            if z_lyr:
                _zs = str(z_lyr)
                if _zs.endswith(".Cu") or _zs in ("*.Cu", "F&B.Cu", "F&B"):
                    if layers is not None and not any(_ko_layer_matches((_zs,), str(l)) for l in layers):
                        continue
                elif want_layer and _zs != str(want_layer):
                    continue
            if not u_poly or len(u_poly) < 3:
                continue
            key = tuple((round(float(p[0]), 6), round(float(p[1]), 6)) for p in u_poly)
            if key not in seen:
                seen.add(key)
                out.append(u_poly)
    return out


def segment_violates_rule_area_keepouts(
    pcb_data,
    config,
    net_id: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    layer: str,
    width: float,
    eps: float = 1e-4,
) -> bool:
    """True if track segment (x1,y1)-(x2,y2) on `layer` enters or clears inside
    any native/mask routing keepout, user keepout_zone, or net-filtered keepout."""
    from check_connected import point_in_polygon
    from geometry_utils import segment_to_segment_distance
    from mask_artwork import routing_keepouts
    from net_keepouts import (
        binds as _nk_binds,
        _on_layer as _nk_on_layer,
        segment_violates_keep_in as _nk_keep_in,
    )

    hw = width * 0.5
    eff_clr = max(0.0, effective_pair_clearance(config, pcb_data, net_id, net_id, layer=layer))
    base_margin = hw + eff_clr
    bx0, bx1 = (x1, x2) if x1 <= x2 else (x2, x1)
    by0, by1 = (y1, y2) if y1 <= y2 else (y2, y1)
    mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5

    def _seg_hits_poly(poly, holes, margin):
        xs = [pt[0] for pt in poly]
        ys = [pt[1] for pt in poly]
        if max(xs) + margin < bx0 or min(xs) - margin > bx1 or max(ys) + margin < by0 or min(ys) - margin > by1:
            return False
        for px, py in ((x1, y1), (x2, y2), (mx, my)):
            if point_in_polygon(px, py, poly) and not any(point_in_polygon(px, py, h) for h in holes):
                return True
        for ring in [poly] + holes:
            n = len(ring)
            for i in range(n):
                rx1, ry1 = ring[i]
                rx2, ry2 = ring[(i + 1) % n]
                if segment_to_segment_distance(x1, y1, x2, y2, rx1, ry1, rx2, ry2) < margin - eps:
                    return True
        return False

    for ko in routing_keepouts(pcb_data):
        if isinstance(ko, dict):
            if ko.get("tracks_allowed", True):
                continue
            if not _ko_layer_matches(ko.get("layers"), layer):
                continue
            _ko_plist = ko.get("polygons")
            if _ko_plist:
                _pairs = [(p, [h for h in (hs or ()) if len(h) >= 3]) for p, hs in _ko_plist if p and len(p) >= 3]
            else:
                _p0 = ko.get("polygon")
                _pairs = [(_p0, [h for h in (ko.get("holes") or ()) if len(h) >= 3])] if (_p0 and len(_p0) >= 3) else []
            if not _pairs:
                continue
            _ko_clr = ko.get("clearance")
            if ko.get("keep_in", False):
                # Codex P72-M1 & P73-M6: native keep_in supports single polygon AND polygons union!
                _ki_ko = {"polygons": _pairs, "clearance": (float(_ko_clr) if _ko_clr is not None else 0.0)}
                if _nk_keep_in(x1, y1, x2, y2, width, _ki_ko, eps=eps):
                    return True
                continue
            margin = (hw + float(_ko_clr)) if _ko_clr is not None else base_margin
            for poly, holes in _pairs:
                if _seg_hits_poly(poly, holes, margin):
                    return True
        else:
            if not getattr(ko, "no_tracks", True):
                continue
            if not _ko_layer_matches(getattr(ko, "layers", None), layer):
                continue
            poly = getattr(ko, "polygon", None) or (ko if isinstance(ko, (list, tuple)) else None)
            if poly and len(poly) >= 3 and _seg_hits_poly(poly, [], base_margin):
                return True

    for u_poly in collect_user_keepout_polygons(pcb_data, config, layers=(layer,)):
        if _seg_hits_poly(u_poly, [], base_margin):
            return True

    _nks = getattr(pcb_data, "_net_keepouts", None) or ()
    if _nks and net_id:
        _nobj = (getattr(pcb_data, "nets", None) or {}).get(net_id)
        _nname = getattr(_nobj, "name", "") if _nobj is not None else ""
        for nko in _nks:
            if not _nk_binds(nko, _nname):
                continue
            if not _nk_on_layer(nko.get("layers"), layer):
                continue
            if nko.get("keep_in"):
                if _nk_keep_in(x1, y1, x2, y2, width, nko, eps=eps):
                    return True
                continue
            if nko.get("tracks_allowed", False):
                continue
            _ko_clr = nko.get("clearance")
            margin = (hw + float(_ko_clr)) if _ko_clr is not None else base_margin
            poly_list = nko.get("polygons")
            if poly_list:
                for poly, holes in poly_list:
                    if poly and len(poly) >= 3 and _seg_hits_poly(poly, [h for h in (holes or ()) if len(h) >= 3], margin):
                        return True
            else:
                poly = nko.get("polygon")
                if not poly or len(poly) < 3:
                    continue
                holes = [h for h in (nko.get("holes") or ()) if len(h) >= 3]
                if _seg_hits_poly(poly, holes, margin):
                    return True
    return False

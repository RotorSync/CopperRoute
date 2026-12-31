"""
Polarity swap functions for differential pair routing.

This module handles swapping the P/N polarity of differential pairs when
the routing algorithm determines that a swap is needed to achieve a valid route.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from kicad_parser import PCBData, Pad
from routing_config import DiffPairNet
from routing_utils import pos_key
from connectivity import find_connected_segment_positions, find_connected_stub_copper
from net_queries import find_pad_nearest_to_position
from pcb_modification import swap_pad_nets_in_pcb_data


def apply_polarity_swap(pcb_data: PCBData, result: dict, pad_swaps: List[dict],
                        pair_name: str = None, already_swapped: Set[str] = None) -> bool:
    """
    Apply polarity swap for a diff pair route result.

    When a diff pair route requires P/N polarity swap at the target, this function:
    1. Swaps net IDs of stub segments at the target positions
    2. Swaps net IDs of vias at the target positions
    3. Queues pad swaps for later application to the output file

    If pair_name and already_swapped are provided, skips the swap if this pair
    was already swapped (e.g., before rip-up and reroute).

    Args:
        pcb_data: The PCB data structure
        result: The routing result dict containing polarity_fixed and swap_target_pads info
        pad_swaps: List to append pad swap info to for later file output
        pair_name: Optional name of the diff pair (for tracking already-swapped pairs)
        already_swapped: Optional set of pair names that have already been swapped

    Returns:
        True if swap was applied, False if not needed or failed.
    """
    if not result.get('polarity_fixed') or not result.get('swap_target_pads'):
        return False

    # Skip if this pair was already polarity-swapped (prevents double-swap on reroute)
    if pair_name and already_swapped is not None:
        if pair_name in already_swapped:
            print(f"  Polarity swap already applied for {pair_name}, skipping")
            return False

    swap_info = result['swap_target_pads']
    p_pos = swap_info['p_pos']
    n_pos = swap_info['n_pos']
    p_net_id = swap_info['p_net_id']
    n_net_id = swap_info['n_net_id']

    # Codex P86-H3, P87-H2, P87-H3, P87-M4: resolve physically connected stub copper
    # AND layer-verified target pads directly from p_pos/n_pos BEFORE recording
    # already_swapped or mutating ANY live copper (NEVER unbounded nearest-pad lookup!).
    try:
        p_segs, p_vias, p_stub_positions, _p_rpads = find_connected_stub_copper(
            pcb_data, p_pos[0], p_pos[1], p_net_id, strict_seed=True, return_pads=True)
        n_segs, n_vias, n_stub_positions, _n_rpads = find_connected_stub_copper(
            pcb_data, n_pos[0], n_pos[1], n_net_id, strict_seed=True, return_pads=True)
    except ValueError as _pol_err:
        print(f"  Refusing ambiguous polarity swap for {pair_name}: {_pol_err}")
        return False

    if any(getattr(s, '_from_arc', False) for s in (p_segs + n_segs)):
        print(f"  Refusing polarity swap for {pair_name}: arc-bearing stub not supported")
        return False

    if len(_p_rpads) != 1 or len(_n_rpads) != 1:
        print(f"  WARNING: Could not find unique physically connected target pads to swap for polarity fix")
        return False
    pad_p = _p_rpads[0]
    pad_n = _n_rpads[0]
    for _pp in (pad_p, pad_n):
        _fp_pp = (getattr(pcb_data, 'footprints', None) or {}).get(getattr(_pp, 'component_ref', ''))
        if _fp_pp is not None and sum(1 for _p in (getattr(_fp_pp, 'pads', None) or ()) if _p.pad_number == _pp.pad_number) > 1:
            print(f"  Refusing polarity swap for {pair_name}: duplicate same-number pad {_pp.component_ref}:{_pp.pad_number}")
            return False

    if pair_name and already_swapped is not None:
        already_swapped.add(pair_name)

    def _pol_seg_rec(_sg):
        _a0 = (round(float(_sg.start_x), 6), round(float(_sg.start_y), 6))
        _a1 = (round(float(_sg.end_x), 6), round(float(_sg.end_y), 6))
        return (
            'seg', min(_a0, _a1), max(_a0, _a1), str(_sg.layer),
            round(float(getattr(_sg, 'width', 0.0)), 6),
            bool(getattr(_sg, 'locked', False)),
            str(getattr(_sg, 'uuid', '') or ''),
        )

    def _pol_via_rec(_vi):
        _vl = tuple(getattr(_vi, 'layers', None) or ('F.Cu', 'B.Cu'))
        _vt = str(getattr(_vi, 'via_type', None) or 'through')
        _raw_nid = getattr(_vi, '_serialized_net_id', None)
        if _raw_nid is None:
            _raw_nid = getattr(_vi, '_raw_net_id', None)
        if _raw_nid is None:
            _raw_nid = getattr(_vi, 'net_id', 0)
        return (
            'via', (round(float(_vi.x), 6), round(float(_vi.y), 6)),
            round(float(getattr(_vi, 'size', 0.0)), 6),
            round(float(getattr(_vi, 'drill', 0.0)), 6),
            _vl, _vt,
            bool(getattr(_vi, 'locked', False)),
            str(getattr(_vi, 'uuid', '') or ''),
            int(_raw_nid),
        )

    p_stub_items = [_pol_seg_rec(s) for s in p_segs] + [_pol_via_rec(v) for v in p_vias]
    n_stub_items = [_pol_seg_rec(s) for s in n_segs] + [_pol_via_rec(v) for v in n_vias]

    _pol_moved_s = set()
    _pol_moved_v = set()
    _rollback_segs = []
    _rollback_vias = []
    for _sg in p_segs:
        if id(_sg) not in _pol_moved_s:
            _pol_moved_s.add(id(_sg))
            _rollback_segs.append((_sg, _sg.net_id))
            _sg.net_id = n_net_id
    for _vi in p_vias:
        if id(_vi) not in _pol_moved_v:
            _pol_moved_v.add(id(_vi))
            _rollback_vias.append((
                _vi, _vi.net_id,
                hasattr(_vi, '_serialized_net_id'),
                getattr(_vi, '_serialized_net_id', None),
            ))
            _vi.net_id = n_net_id
            _vi._serialized_net_id = n_net_id
    for _sg in n_segs:
        if id(_sg) not in _pol_moved_s:
            _pol_moved_s.add(id(_sg))
            _rollback_segs.append((_sg, _sg.net_id))
            _sg.net_id = p_net_id
    for _vi in n_vias:
        if id(_vi) not in _pol_moved_v:
            _pol_moved_v.add(id(_vi))
            _rollback_vias.append((
                _vi, _vi.net_id,
                hasattr(_vi, '_serialized_net_id'),
                getattr(_vi, '_serialized_net_id', None),
            ))
            _vi.net_id = p_net_id
            _vi._serialized_net_id = p_net_id

    if pad_p and pad_n:
        pad_swaps.append({
            'pad_p': pad_p,
            'pad_n': pad_n,
            'p_net_id': p_net_id,
            'n_net_id': n_net_id,
            'p_stub_positions': p_stub_positions,
            'n_stub_positions': n_stub_positions,
            'p_stub_items': p_stub_items,
            'n_stub_items': n_stub_items,
            '_rollback_segs': _rollback_segs,
            '_rollback_vias': _rollback_vias,
        })
        # Swap the pad net assignments in pcb_data too, so in-memory state
        # matches the swap that will be applied to the output file / board.
        # Without this, appendix cleanup in add_route_to_pcb_data sees the
        # route's connectors ending on a foreign-net pad and collapses them,
        # leaving gaps at the swapped pads.
        swap_pad_nets_in_pcb_data(pcb_data, pad_p, pad_n)
        print(f"  Polarity fixed: will swap nets of {pad_p.component_ref}:{pad_p.pad_number} <-> {pad_n.component_ref}:{pad_n.pad_number}")
        return True
    else:
        print(f"  WARNING: Could not find target pads to swap for polarity fix")
        if not pad_p:
            print(f"    Missing P pad (net {p_net_id}) near {p_pos}")
        if not pad_n:
            print(f"    Missing N pad (net {n_net_id}) near {n_pos}")
        return False


def undo_polarity_swap(pcb_data: PCBData, swap_entry: dict) -> None:
    """Reverse a polarity swap previously applied by apply_polarity_swap.

    Used when a multi-point chain attempt is ripped back out: the leg whose
    routing decided the swap no longer exists, so the pad/stub nets must
    return to their original assignment. The caller is responsible for
    removing swap_entry from the pad_swaps list.
    """
    p_net_id = swap_entry['p_net_id']
    n_net_id = swap_entry['n_net_id']
    p_stub_positions = swap_entry.get('p_stub_positions') or set()
    n_stub_positions = swap_entry.get('n_stub_positions') or set()

    # Swapping is its own inverse: pads back first, then restore ONLY the exact
    # segments and vias recorded in the rollback journal (Codex P88-H2, P88-M1),
    # including each via's prior `_serialized_net_id` attribute state so retries
    # serialize cleanly and unrelated opposite-layer copper is never touched.
    _has_rb_s = '_rollback_segs' in swap_entry
    _has_rb_v = '_rollback_vias' in swap_entry
    _has_rich_plan = any(
        _rk in swap_entry for _rk in ('p_stub_items', 'n_stub_items', 'p_via_items', 'n_via_items')
    )
    if _has_rb_s or _has_rb_v or _has_rich_plan:
        # Codex P89-L1 & P90-L1: validate journal containers, entry arity, types,
        # live object identity, uniqueness, and stub coverage BEFORE mutating!
        _rb_segs = swap_entry.get('_rollback_segs')
        _rb_vias = swap_entry.get('_rollback_vias')
        if not (_has_rb_s and _has_rb_v
                and isinstance(_rb_segs, (list, tuple))
                and isinstance(_rb_vias, (list, tuple))):
            raise ValueError(
                "Incomplete polarity swap rollback journal: both '_rollback_segs' "
                "and '_rollback_vias' lists are required"
            )
        _live_seg_ids = {id(s) for s in pcb_data.segments}
        _live_via_ids = {id(v) for v in pcb_data.vias}
        _seen_rb_s = set()
        _validated_segs = []
        for _item in _rb_segs:
            if not (isinstance(_item, tuple) and len(_item) == 2):
                raise ValueError(f"Malformed polarity swap segment rollback entry: {_item!r}")
            _seg, _orig_nid = _item
            if id(_seg) not in _live_seg_ids:
                raise ValueError("Polarity swap rollback segment is not a live pcb_data segment")
            if id(_seg) in _seen_rb_s:
                raise ValueError("Duplicate segment in polarity swap rollback journal")
            if not (isinstance(_orig_nid, int) and not isinstance(_orig_nid, bool)):
                raise ValueError(f"Invalid segment net_id in rollback journal: {_orig_nid!r}")
            _seen_rb_s.add(id(_seg))
            _validated_segs.append((_seg, _orig_nid))
        _seen_rb_v = set()
        _validated_vias = []
        for _item in _rb_vias:
            if not (isinstance(_item, tuple) and len(_item) == 4):
                raise ValueError(f"Malformed polarity swap via rollback entry: {_item!r}")
            _via, _orig_nid, _had_ser, _orig_ser = _item
            if id(_via) not in _live_via_ids:
                raise ValueError("Polarity swap rollback via is not a live pcb_data via")
            if id(_via) in _seen_rb_v:
                raise ValueError("Duplicate via in polarity swap rollback journal")
            if not (isinstance(_orig_nid, int) and not isinstance(_orig_nid, bool)):
                raise ValueError(f"Invalid via net_id in rollback journal: {_orig_nid!r}")
            if not isinstance(_had_ser, bool):
                raise ValueError(f"Invalid via had_ser flag in rollback journal: {_had_ser!r}")
            if _had_ser and _orig_ser is not None and not (isinstance(_orig_ser, int) and not isinstance(_orig_ser, bool)):
                raise ValueError(f"Invalid via orig_ser in rollback journal: {_orig_ser!r}")
            _seen_rb_v.add(id(_via))
            _validated_vias.append((_via, _orig_nid, _had_ser, _orig_ser))
        # Codex P91-M4: validate EXACT journal-to-stub correspondence (geometry,
        # UUID, directional original net, and multiplicity) BEFORE mutating!
        _has_plan_recs = _has_rich_plan
        if _has_plan_recs:
            for _pk in ('p_stub_items', 'n_stub_items', 'p_via_items', 'n_via_items'):
                if _pk in swap_entry and not isinstance(swap_entry[_pk], (list, tuple)):
                    raise ValueError(f"Malformed polarity swap plan container {_pk!r}: {swap_entry[_pk]!r}")
            _p_recs = list(swap_entry.get('p_stub_items') or ()) + list(swap_entry.get('p_via_items') or ())
            _n_recs = list(swap_entry.get('n_stub_items') or ()) + list(swap_entry.get('n_via_items') or ())
            from collections import Counter as _PolCounter
            def _rb_seg_key(_sg):
                _p0 = (round(float(_sg.start_x), 6), round(float(_sg.start_y), 6))
                _p1 = (round(float(_sg.end_x), 6), round(float(_sg.end_y), 6))
                if _p1 < _p0:
                    _p0, _p1 = _p1, _p0
                return (
                    'seg', _p0, _p1, str(_sg.layer),
                    round(float(getattr(_sg, 'width', 0.0)), 6),
                    bool(getattr(_sg, 'locked', False)),
                    str(getattr(_sg, 'uuid', '') or ''),
                )
            def _rb_via_key(_vi):
                _vl = tuple(getattr(_vi, 'layers', None) or ('F.Cu', 'B.Cu'))
                _vt = str(getattr(_vi, 'via_type', None) or 'through')
                return (
                    'via', (round(float(_vi.x), 6), round(float(_vi.y), 6)),
                    round(float(getattr(_vi, 'size', 0.0)), 6),
                    round(float(getattr(_vi, 'drill', 0.0)), 6),
                    _vl, _vt,
                    bool(getattr(_vi, 'locked', False)),
                    str(getattr(_vi, 'uuid', '') or ''),
                )
            _exp_seg_c = _PolCounter()
            _exp_via_c = _PolCounter()
            for _side_recs, _side_nid in ((_p_recs, p_net_id), (_n_recs, n_net_id)):
                for _r in _side_recs:
                    if not (isinstance(_r, tuple) and _r and _r[0] in ('seg', 'via')):
                        raise ValueError(f"Malformed polarity swap planned record: {_r!r}")
                    if _r[0] == 'seg':
                        if len(_r) != 7:
                            raise ValueError(f"Malformed polarity swap planned segment record (expected len 7): {_r!r}")
                        _exp_seg_c[(_r, _side_nid)] += 1
                    else:
                        if len(_r) not in (8, 9):
                            raise ValueError(f"Malformed polarity swap planned via record (expected len 8 or 9): {_r!r}")
                        if len(_r) == 9:
                            _s9 = _r[8]
                            if not (isinstance(_s9, int) and not isinstance(_s9, bool)):
                                raise ValueError(f"Malformed polarity swap planned via serialized net field: {_s9!r}")
                            _exp_ser_v = int(_s9)
                        else:
                            _exp_ser_v = _side_nid
                        _exp_via_c[(_r[:8], _side_nid, _exp_ser_v)] += 1
            _got_seg_c = _PolCounter((_rb_seg_key(_s), _on) for _s, _on in _validated_segs)
            _got_via_c = _PolCounter(
                (
                    _rb_via_key(_v),
                    _on,
                    (int(_os) if (_hs and _os is not None) else int(getattr(_v, '_raw_net_id', _on) if getattr(_v, '_raw_net_id', None) is not None else _on)),
                )
                for _v, _on, _hs, _os in _validated_vias
            )
            if _got_seg_c != _exp_seg_c:
                raise ValueError(
                    "Polarity swap segment rollback journal does not match planned stub items"
                )
            if _got_via_c != _exp_via_c:
                raise ValueError(
                    "Polarity swap via rollback journal does not match planned stub items"
                )
        swap_pad_nets_in_pcb_data(pcb_data, swap_entry['pad_p'], swap_entry['pad_n'])
        for seg, orig_nid in _validated_segs:
            seg.net_id = orig_nid
        for via, orig_nid, had_ser, orig_ser in _validated_vias:
            via.net_id = orig_nid
            if had_ser:
                via._serialized_net_id = orig_ser
            elif hasattr(via, '_serialized_net_id'):
                delattr(via, '_serialized_net_id')
        return

    swap_pad_nets_in_pcb_data(pcb_data, swap_entry['pad_p'], swap_entry['pad_n'])

    for seg in pcb_data.segments:
        seg_start = pos_key(seg.start_x, seg.start_y)
        seg_end = pos_key(seg.end_x, seg.end_y)
        if seg.net_id == n_net_id and (seg_start in p_stub_positions or seg_end in p_stub_positions):
            seg.net_id = p_net_id
        elif seg.net_id == p_net_id and (seg_start in n_stub_positions or seg_end in n_stub_positions):
            seg.net_id = n_net_id

    for via in pcb_data.vias:
        via_pos = pos_key(via.x, via.y)
        if via.net_id == n_net_id and via_pos in p_stub_positions:
            via.net_id = p_net_id
        elif via.net_id == p_net_id and via_pos in n_stub_positions:
            via.net_id = n_net_id


def get_canonical_net_id(net_id: int, diff_pair_by_net_id: Dict[int, Tuple[str, DiffPairNet]]) -> int:
    """Get canonical net ID for loop prevention tracking.

    For diff pairs, returns P net_id. For single nets, returns net_id as-is.

    Args:
        net_id: The net ID to get the canonical form of
        diff_pair_by_net_id: Dict mapping net IDs to (pair_name, DiffPair) tuples

    Returns:
        The canonical net ID (P net for diff pairs, unchanged for single nets)
    """
    if net_id in diff_pair_by_net_id:
        _, pair = diff_pair_by_net_id[net_id]
        return pair.p_net_id
    return net_id


def rip_combo_already_tried(rip_and_retry_history, history_net_id, net_name,
                            rippable_blockers, n, diff_pair_by_net_id,
                            log=True):
    """Shared rip-up history gate for the progressive rip-and-reroute ladders
    (single_ended_loop and reroute_loop), so their skip decision AND its log
    stay identical instead of drifting (issue #376; the reroute twin previously
    did a bare, silent ``continue`` -- a #315-class forked-check divergence).

    Computes the canonical blocker frozenset for ripping the first ``n``
    blockers, and returns ``(already_tried, blocker_canonicals)``:
      - ``already_tried`` is True when ``(history_net_id, blocker_canonicals)``
        is in ``rip_and_retry_history`` (the caller should skip this N level);
        the reason is printed (the ripped-net names) unless ``log=False``.
      - ``blocker_canonicals`` is returned so the caller reuses the SAME
        frozenset when it later records the attempt in the history, keeping the
        check key and the add key in lockstep.
    """
    blocker_canonicals = frozenset(
        get_canonical_net_id(rippable_blockers[i].net_id, diff_pair_by_net_id)
        for i in range(n)
    )
    if (history_net_id, blocker_canonicals) not in rip_and_retry_history:
        return False, blocker_canonicals
    if log:
        blocker_names = []
        for i in range(n):
            b = rippable_blockers[i]
            if b.net_id in diff_pair_by_net_id:
                blocker_names.append(diff_pair_by_net_id[b.net_id][0])
            else:
                blocker_names.append(b.net_name)
        blockers_str = (blocker_names[0] if len(blocker_names) == 1
                        else "{" + ", ".join(blocker_names) + "}")
        print(f"  Skipping N={n}: already tried ripping {blockers_str} for {net_name}")
    return True, blocker_canonicals

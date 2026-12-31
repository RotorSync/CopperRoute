"""
Apply routing swap results to a live pcbnew board.

When routing runs inside the KiCad plugin (return_results=True), the results
must be applied to the open board the same way write_routed_output applies
them to an output file:
  - diff pair target swaps (pad + stub nets swapped between two pairs)
  - segment layer modifications (stub layer switching)
  - polarity fix swaps (P/N pad + stub nets swapped within a pair)

Without these, routed tracks point at pads that still carry the old nets,
producing shorts/clearance errors at the swapped pads.

This module deliberately avoids wx so it can be used headless.
"""

from routing_utils import pos_key
from kicad_parser import mm_to_iu


def _to_mm_key(pcbnew, point):
    """Convert a pcbnew VECTOR2I to a pos_key in mm."""
    return pos_key(pcbnew.ToMM(point.x), pcbnew.ToMM(point.y))


def _find_pad(board, component_ref, pad_number):
    """Find a pad on the board by footprint reference and pad number.

    `component_ref` comes from a `kicad_parser.Pad`, so it is the PCBData key
    (#726) -- which for a duplicated reference is `TP4~2`, a name
    `FindFootprintByReference` cannot see. It would return None and the caller
    would warn that it could not find the pads to swap: disclosed rather than
    silent, but still a swap that quietly does not happen. Resolve by key
    first, and keep the old lookup as the fallback.
    """
    from .gui_utils import live_footprints_by_key
    footprint = (live_footprints_by_key(board).get(component_ref)
                 or board.FindFootprintByReference(component_ref))
    if footprint is None:
        return None
    for pad in footprint.Pads():
        if str(pad.GetNumber()) == str(pad_number):
            return pad
    return None


def _to_mm6(pcbnew, point):
    """Exact 6-decimal serialized mm coordinate key (Codex P81-H1)."""
    return (round(float(pcbnew.ToMM(point.x)), 6), round(float(pcbnew.ToMM(point.y)), 6))


def _track_swap_key(pcbnew, item):
    """Stable 6-decimal endpoint+layer identity for a live PCB_TRACK."""
    p0 = _to_mm6(pcbnew, item.GetStart())
    p1 = _to_mm6(pcbnew, item.GetEnd())
    return (min(p0, p1), max(p0, p1), int(item.GetLayer()))


def _validate_net_id(val, label='net_id'):
    """Reject booleans and invalid net IDs in strict swap payloads (Codex P83-M2)."""
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise RuntimeError(f"Invalid {label}: {val!r} (must be non-negative int, not bool)")
    return val


def _set_net_checked(item, new_net, journal=None, strict=False,
                     pcbnew=None, swapped_track_history=None):
    """Set item's net code, journaling old net and verifying completion when strict (Codex P80-H1, P81-H1, P83-M2)."""
    if strict:
        _validate_net_id(new_net, 'new_net')
    old_net = item.GetNetCode()
    if journal is not None:
        journal.setdefault('net_changes', []).append((item, old_net))
    res = item.SetNetCode(new_net)
    if strict:
        if res is False or item.GetNetCode() != new_net:
            raise RuntimeError(
                f"Failed to set net code {old_net} -> {new_net} on live board item "
                f"(ret={res!r}, actual={item.GetNetCode()!r})"
            )
    if (swapped_track_history is not None and pcbnew is not None
            and hasattr(item, 'Type') and item.Type() != pcbnew.PCB_VIA_T
            and hasattr(item, 'GetStart') and hasattr(item, 'GetEnd') and hasattr(item, 'GetLayer')):
        swapped_track_history.setdefault(_track_swap_key(pcbnew, item), set()).add((old_net, new_net))


def _validate_active_copper_layer(board, layer_name, valid_copper_layers=None):
    """Resolve and validate an active copper layer ID on board (Codex P80-H2)."""
    if not isinstance(layer_name, str) or not layer_name.strip():
        raise RuntimeError(f"Invalid destination layer name {layer_name!r}")
    if valid_copper_layers is not None and layer_name not in valid_copper_layers:
        raise RuntimeError(f"Destination layer {layer_name!r} is not an active copper layer on this board")
    lid = board.GetLayerID(layer_name)
    if not isinstance(lid, int) or lid < 0:
        raise RuntimeError(f"Unknown or invalid destination layer {layer_name!r} (id={lid!r})")
    if hasattr(board, 'GetEnabledLayers'):
        enabled = board.GetEnabledLayers()
        if hasattr(enabled, 'Contains') and not enabled.Contains(lid):
            raise RuntimeError(f"Destination layer {layer_name!r} (id={lid}) is not enabled on board")
    if hasattr(board, 'GetLayerName'):
        resolved_name = board.GetLayerName(lid)
        if not resolved_name or (valid_copper_layers is None and resolved_name != layer_name):
            raise RuntimeError(
                f"Destination layer {layer_name!r} resolved inconsistently (id={lid}, name={resolved_name!r})"
            )
    return lid


def _verify_live_pad_pair(board, pad_info1, pad_info2, expected_net1=None, expected_net2=None):
    """Verify both live pads exist and still carry their planned source nets (Codex P81-H3)."""
    pad1 = _find_pad(board, pad_info1.component_ref, pad_info1.pad_number)
    pad2 = _find_pad(board, pad_info2.component_ref, pad_info2.pad_number)
    if pad1 is None or pad2 is None:
        raise RuntimeError(
            f"Swap pads not found on live board: "
            f"{pad_info1.component_ref}:{pad_info1.pad_number} <-> "
            f"{pad_info2.component_ref}:{pad_info2.pad_number}"
        )
    if expected_net1 is not None and pad1.GetNetCode() != expected_net1:
        raise RuntimeError(
            f"Stale live pad net on {pad_info1.component_ref}:{pad_info1.pad_number}: "
            f"expected {expected_net1}, found {pad1.GetNetCode()}"
        )
    if expected_net2 is not None and pad2.GetNetCode() != expected_net2:
        raise RuntimeError(
            f"Stale live pad net on {pad_info2.component_ref}:{pad_info2.pad_number}: "
            f"expected {expected_net2}, found {pad2.GetNetCode()}"
        )
    return pad1, pad2


def _swap_pad_nets(board, pad_info1, pad_info2, journal=None, strict=False,
                   expected_net1=None, expected_net2=None):
    """Swap the net assignments of two pads (given as kicad_parser Pad objects)."""
    if strict:
        pad1, pad2 = _verify_live_pad_pair(
            board, pad_info1, pad_info2,
            expected_net1=expected_net1, expected_net2=expected_net2,
        )
    else:
        pad1 = _find_pad(board, pad_info1.component_ref, pad_info1.pad_number)
        pad2 = _find_pad(board, pad_info2.component_ref, pad_info2.pad_number)
        if pad1 is None or pad2 is None:
            print(f"  WARNING: could not find pads to swap: "
                  f"{pad_info1.component_ref}:{pad_info1.pad_number} <-> "
                  f"{pad_info2.component_ref}:{pad_info2.pad_number}")
            return False
    net1 = pad1.GetNetCode()
    net2 = pad2.GetNetCode()
    _set_net_checked(pad1, net2, journal=journal, strict=strict)
    _set_net_checked(pad2, net1, journal=journal, strict=strict)
    return True


def _collect_items_at(pcbnew, board, positions, net_id, want_via, layer_name=None):
    """Collect tracks (or vias) of net_id with an endpoint at one of the positions."""
    if not positions:
        return []
    layer_id = board.GetLayerID(layer_name) if layer_name else None
    matches = []
    for item in board.GetTracks():
        is_via = item.Type() == pcbnew.PCB_VIA_T
        if is_via != want_via:
            continue
        if item.GetNetCode() != net_id:
            continue
        if is_via:
            keys = [_to_mm_key(pcbnew, item.GetPosition())]
        else:
            if layer_id is not None and item.GetLayer() != layer_id:
                continue
            keys = [_to_mm_key(pcbnew, item.GetStart()), _to_mm_key(pcbnew, item.GetEnd())]
        if any(k in positions for k in keys):
            matches.append(item)
    return matches


def _pad_pos_keys(pcbnew, board, pad_info):
    """Return known 2-decimal mm keys for a planned/live pad, plus any SMD layer IDs."""
    keys = set()
    layer_ids = None
    if pad_info is None:
        return keys, layer_ids
    for xattr, yattr in (('global_x', 'global_y'), ('x', 'y')):
        xv = getattr(pad_info, xattr, None)
        yv = getattr(pad_info, yattr, None)
        if xv is not None and yv is not None:
            keys.add(pos_key(float(xv), float(yv)))
    if hasattr(pad_info, 'layers') and pad_info.layers:
        cu_lids = set()
        for ln in pad_info.layers:
            if isinstance(ln, str) and (ln == '*.Cu' or ln.endswith('.Cu')):
                if ln == '*.Cu':
                    cu_lids = None
                    break
                lid = board.GetLayerID(ln)
                if isinstance(lid, int) and lid >= 0:
                    cu_lids.add(lid)
        if cu_lids:
            layer_ids = cu_lids
    if hasattr(pad_info, 'component_ref') and hasattr(pad_info, 'pad_number'):
        live_pad = _find_pad(board, pad_info.component_ref, pad_info.pad_number)
        if live_pad is not None:
            if hasattr(live_pad, 'GetPosition'):
                try:
                    keys.add(_to_mm_key(pcbnew, live_pad.GetPosition()))
                except Exception:
                    pass
            if layer_ids is None and hasattr(live_pad, 'GetLayerSet'):
                try:
                    ls = list(live_pad.GetLayerSet().Seq())
                    if ls and len(ls) == 1:
                        layer_ids = {int(ls[0])}
                except Exception:
                    pass
    return keys, layer_ids


def _resolve_strict_swap_stubs(pcbnew, board, positions, old_net, layer_name=None,
                               stub_items=None, pad_info=None, label='swap'):
    """Strictly resolve the complete planned stub copper multiset (Codex P83-H3, P83-M1).

    - When ``stub_items`` is provided (exact planned multiset from planner), EVERY
      planned segment (by exact 6-decimal endpoints + layer + old_net) and via
      (by exact 6-decimal pos + old_net) must match a distinct live item; an empty
      list ``[]`` is an explicit pad-only swap.
    - When ``stub_items`` is omitted (legacy position-only payload):
      * A singleton position equal to the swap pad's own position with zero live
        copper is a valid pad-only swap (``find_connected_segment_positions`` seed).
      * Otherwise, matched segments must have BOTH endpoints in ``positions`` (and
        respect ``layer_name`` or connected copper component via same-net vias), and
        EVERY position in ``positions`` must be covered by the surviving matched
        stub copper so partial/stale stubs fail closed before mutating any pad."""
    from collections import Counter as _SwCounter
    _validate_net_id(old_net, f'{label} old_net')
    live_tracks = list(board.GetTracks())

    def _is_arc_item(_it):
        _arc_t = getattr(pcbnew, 'PCB_ARC_T', None)
        if _arc_t is not None and hasattr(_it, 'Type') and _it.Type() == _arc_t:
            return True
        if hasattr(_it, 'GetClass') and _it.GetClass() == 'PCB_ARC':
            return True
        return False

    def _item_uuid_str(_it):
        _u = getattr(_it, 'm_Uuid', None)
        if _u is not None and hasattr(_u, 'AsString'):
            try:
                return str(_u.AsString() or '').strip().lower()
            except Exception:
                return ''
        return ''

    def _via_type_str(_it):
        # Codex P85-M3: support BOTH KiCad 10 separate VIATYPE_BLIND / VIATYPE_BURIED
        # AND legacy combined VIATYPE_BLIND_BURIED; fail closed (return None) if getter raises!
        if not hasattr(_it, 'GetViaType'):
            return None
        try:
            _vt = _it.GetViaType()
        except Exception:
            return None
        for _attr, _nm in (
            ('VIATYPE_THROUGH', 'through'),
            ('VIATYPE_MICROVIA', 'micro'),
            ('VIATYPE_BURIED', 'buried'),
            ('VIATYPE_BLIND', 'blind'),
            ('VIATYPE_BLIND_BURIED', 'blind_buried'),
        ):
            _c = getattr(pcbnew, _attr, None)
            if _c is not None and _vt == _c:
                return _nm
        return None

    def _via_span_lids(_it):
        if hasattr(_it, 'TopLayer') and hasattr(_it, 'BottomLayer'):
            try:
                _tl, _bl = int(_it.TopLayer()), int(_it.BottomLayer())
                return (min(_tl, _bl), max(_tl, _bl))
            except Exception:
                return None
        return None

    if stub_items is not None:
        if not stub_items:
            return []
        # Codex P84-H6: distinguish straight segments vs arcs (NEVER relabel a PCB_ARC as
        # a straight segment!), honor full planned segment/via geometry/lock/uuid/span/type,
        # and REJECT ambiguous excess live matches (`len(cands) != need`)!
        live_on_net = [it for it in live_tracks if it.GetNetCode() == old_net]
        want_specs = []
        for rec in stub_items:
            if not isinstance(rec, (tuple, list)) or not rec:
                raise RuntimeError(f"Malformed planned {label} stub record: {rec!r}")
            kind = rec[0]
            if kind == 'seg' and len(rec) >= 4:
                p0 = (round(float(rec[1][0]), 6), round(float(rec[1][1]), 6))
                p1 = (round(float(rec[2][0]), 6), round(float(rec[2][1]), 6))
                lid = board.GetLayerID(rec[3]) if isinstance(rec[3], str) else int(rec[3])
                if not isinstance(lid, int) or lid < 0:
                    raise RuntimeError(f"Unknown planned {label} stub layer {rec[3]!r}")
                w_spec = round(float(rec[4]), 6) if len(rec) >= 5 and rec[4] is not None else None
                lk_spec = bool(rec[5]) if len(rec) >= 6 and rec[5] is not None else None
                u_spec = str(rec[6]).strip().lower() if len(rec) >= 7 and rec[6] else ''
                want_specs.append(('seg', min(p0, p1), max(p0, p1), lid, w_spec, lk_spec, u_spec))
            elif kind == 'via' and len(rec) >= 2:
                vp = (round(float(rec[1][0]), 6), round(float(rec[1][1]), 6))
                sz_spec = round(float(rec[2]), 6) if len(rec) >= 3 and rec[2] is not None else None
                dr_spec = round(float(rec[3]), 6) if len(rec) >= 4 and rec[3] is not None else None
                sp_spec = None
                if len(rec) >= 5 and rec[4]:
                    _vl_r = list(rec[4])
                    _vl_ids = [board.GetLayerID(x) if isinstance(x, str) else int(x) for x in (_vl_r[0], _vl_r[-1])]
                    if any((not isinstance(x, int) or x < 0) for x in _vl_ids):
                        raise RuntimeError(f"Unknown planned {label} via layer(s) {rec[4]!r}")
                    sp_spec = (min(_vl_ids[0], _vl_ids[1]), max(_vl_ids[0], _vl_ids[1]))
                vt_spec = str(rec[5]).lower() if len(rec) >= 6 and rec[5] else None
                lk_spec = bool(rec[6]) if len(rec) >= 7 and rec[6] is not None else None
                u_spec = str(rec[7]).strip().lower() if len(rec) >= 8 and rec[7] else ''
                want_specs.append(('via', vp, sz_spec, dr_spec, sp_spec, vt_spec, lk_spec, u_spec))
            else:
                raise RuntimeError(f"Unsupported planned {label} stub record: {rec!r}")

        def _live_matches_spec(_it, _sp):
            # Codex P85-M3 & P85-M4: exact 6-decimal nm comparison (zero 1e-4 slack!)
            # and fail-closed whenever a required getter is missing or raises!
            if _sp[0] == 'seg':
                if _it.Type() == pcbnew.PCB_VIA_T or _is_arc_item(_it):
                    return False
                _, sp0, sp1, slid, sw, slk, su = _sp
                p0 = _to_mm6(pcbnew, _it.GetStart())
                p1 = _to_mm6(pcbnew, _it.GetEnd())
                if (min(p0, p1), max(p0, p1), int(_it.GetLayer())) != (sp0, sp1, slid):
                    return False
                if sw is not None:
                    if not hasattr(_it, 'GetWidth'):
                        return False
                    try:
                        _gw_mm = round(float(pcbnew.ToMM(_it.GetWidth())), 6)
                    except Exception:
                        return False
                    if _gw_mm != sw:
                        return False
                if slk is not None:
                    if not hasattr(_it, 'IsLocked'):
                        return False
                    try:
                        if bool(_it.IsLocked()) != slk:
                            return False
                    except Exception:
                        return False
                if su:
                    if _item_uuid_str(_it) != su:
                        return False
                return True
            else:
                if _it.Type() != pcbnew.PCB_VIA_T:
                    return False
                _, svp, ssz, sdr, ssp, svt, slk, su = _sp
                if _to_mm6(pcbnew, _it.GetPosition()) != svp:
                    return False
                if ssz is not None:
                    try:
                        if hasattr(_it, 'GetFrontWidth'):
                            _gw = _it.GetFrontWidth()
                        elif hasattr(_it, 'GetWidth'):
                            _gw = _it.GetWidth()
                        else:
                            return False
                        _gsz_mm = round(float(pcbnew.ToMM(_gw)), 6)
                    except Exception:
                        return False
                    if _gsz_mm != ssz:
                        return False
                if sdr is not None:
                    if not hasattr(_it, 'GetDrill'):
                        return False
                    try:
                        _gdr_mm = round(float(pcbnew.ToMM(_it.GetDrill())), 6)
                    except Exception:
                        return False
                    if _gdr_mm != sdr:
                        return False
                if ssp is not None:
                    _lsp = _via_span_lids(_it)
                    if _lsp is None or _lsp != ssp:
                        return False
                if svt is not None:
                    _lvt = _via_type_str(_it)
                    if _lvt is None:
                        return False
                    if _lvt == 'blind_buried':
                        if svt not in ('blind', 'buried'):
                            return False
                    elif _lvt != svt:
                        return False
                if slk is not None:
                    if not hasattr(_it, 'IsLocked'):
                        return False
                    try:
                        if bool(_it.IsLocked()) != slk:
                            return False
                    except Exception:
                        return False
                if su:
                    if _item_uuid_str(_it) != su:
                        return False
                return True

        want_counts = _SwCounter(want_specs)
        matched = []
        used_ids = set()
        for sp, need in want_counts.items():
            cands = [it for it in live_on_net if id(it) not in used_ids and _live_matches_spec(it, sp)]
            if len(cands) != need:
                raise RuntimeError(
                    f"Ambiguous or incomplete {label} stub copper for net {old_net}: "
                    f"found {len(cands)} live match(es), expected exactly {need} for {sp!r}"
                )
            for c in cands:
                used_ids.add(id(c))
                matched.append(c)
        return matched

    pos_set = set(positions or ())
    if not pos_set:
        return []
    layer_id = board.GetLayerID(layer_name) if layer_name else None
    if layer_name and (not isinstance(layer_id, int) or layer_id < 0):
        raise RuntimeError(f"Unknown {label} stub layer {layer_name!r}")

    pad_keys, pad_lids = _pad_pos_keys(pcbnew, board, pad_info)

    cand_segs = []
    cand_vias = []
    for item in live_tracks:
        if item.GetNetCode() != old_net:
            continue
        if item.Type() == pcbnew.PCB_VIA_T:
            vp = _to_mm_key(pcbnew, item.GetPosition())
            if vp in pos_set:
                cand_vias.append((item, vp))
        elif not _is_arc_item(item):
            if layer_id is not None and int(item.GetLayer()) != layer_id:
                continue
            sp = _to_mm_key(pcbnew, item.GetStart())
            ep = _to_mm_key(pcbnew, item.GetEnd())
            # Codex P83-H3: require BOTH endpoints in planned positions so unrelated
            # segments merely touching one endpoint cannot be pulled in!
            if sp in pos_set and ep in pos_set:
                cand_segs.append((item, sp, ep, int(item.GetLayer())))

    # Codex P83-M1: distinguish valid pad-only swap (singleton seed position == pad pos,
    # zero live stub copper) from stale/missing stub copper!
    if not cand_segs and not cand_vias:
        if len(pos_set) == 1 and pad_info is not None:
            sole_pos = next(iter(pos_set))
            if pad_keys and sole_pos in pad_keys:
                return []
        raise RuntimeError(
            f"Stale or missing {label} stub copper for net {old_net} at planned positions"
        )

    # Filter to connected copper component (crossing layers ONLY via matched same-net vias)
    # when multiple layers exist and no explicit layer_name was given (Codex P83-H3).
    via_positions = {vp for _, vp in cand_vias}
    seg_layers = {l for _, _, _, l in cand_segs}
    if layer_id is None and len(seg_layers) > 1:
        adj = {}
        for idx, (_it, sp, ep, l) in enumerate(cand_segs):
            adj.setdefault((sp, l), []).append((ep, l, idx))
            adj.setdefault((ep, l), []).append((sp, l, idx))
        for vp in via_positions:
            for l1 in seg_layers:
                for l2 in seg_layers:
                    if l1 != l2:
                        adj.setdefault((vp, l1), []).append((vp, l2, -1))
        seeds = []
        if pad_keys:
            for pk in pad_keys:
                if pk in pos_set:
                    if pad_lids is not None:
                        for pl in pad_lids:
                            if (pk, pl) in adj:
                                seeds.append((pk, pl))
                    else:
                        for l in seg_layers:
                            if (pk, l) in adj:
                                seeds.append((pk, l))
        if seeds:
            visited_nodes = set(seeds)
            visited_seg_idxs = set()
            q = list(seeds)
            while q:
                cur = q.pop()
                for nxt_p, nxt_l, sidx in adj.get(cur, ()):
                    if sidx >= 0:
                        visited_seg_idxs.add(sidx)
                    nk = (nxt_p, nxt_l)
                    if nk not in visited_nodes:
                        visited_nodes.add(nk)
                        q.append(nk)
            cand_segs = [cand_segs[i] for i in sorted(visited_seg_idxs)]

    covered = set()
    matched = []
    for it, sp, ep, _l in cand_segs:
        matched.append(it)
        covered.add(sp)
        covered.add(ep)
    for it, vp in cand_vias:
        matched.append(it)
        covered.add(vp)

    missing_pos = pos_set - covered
    if missing_pos:
        raise RuntimeError(
            f"Incomplete or stale {label} stub copper for net {old_net}: "
            f"uncovered planned position(s) {sorted(missing_pos)}"
        )
    return matched


def _apply_target_swaps(pcbnew, board, target_swap_info, journal=None, strict=False,
                        swapped_track_history=None):
    """Apply diff pair target swaps: stub segments/vias and pads between two pairs."""
    for swap in target_swap_info:
        if strict:
            for nk in ('p1_p_net_id', 'p1_n_net_id', 'p2_p_net_id', 'p2_n_net_id'):
                _validate_net_id(swap.get(nk), nk)
            for k1, k2, nk1, nk2 in (
                ('p1_p_pad', 'p2_p_pad', 'p1_p_net_id', 'p2_p_net_id'),
                ('p1_n_pad', 'p2_n_pad', 'p1_n_net_id', 'p2_n_net_id'),
            ):
                if swap.get(k1) or swap.get(k2):
                    if not (swap.get(k1) and swap.get(k2)):
                        raise RuntimeError(f"Incomplete target swap pad pair ({k1}, {k2})")
                    _verify_live_pad_pair(
                        board, swap[k1], swap[k2],
                        expected_net1=swap.get(nk1), expected_net2=swap.get(nk2),
                    )
        p1_layer = swap.get('p1_layer')
        p2_layer = swap.get('p2_layer')

        # Collect all matches BEFORE mutating so the two swap directions
        # cannot double-swap the same item
        moves = []
        for positions, old_net, new_net, layer, stub_key, pad_key in (
                (swap['p1_p_positions'], swap['p1_p_net_id'], swap['p2_p_net_id'], p1_layer, 'p1_p_stub_items', 'p1_p_pad'),
                (swap['p1_n_positions'], swap['p1_n_net_id'], swap['p2_n_net_id'], p1_layer, 'p1_n_stub_items', 'p1_n_pad'),
                (swap['p2_p_positions'], swap['p2_p_net_id'], swap['p1_p_net_id'], p2_layer, 'p2_p_stub_items', 'p2_p_pad'),
                (swap['p2_n_positions'], swap['p2_n_net_id'], swap['p1_n_net_id'], p2_layer, 'p2_n_stub_items', 'p2_n_pad')):
            if strict:
                dir_items = _resolve_strict_swap_stubs(
                    pcbnew, board, positions, old_net, layer_name=layer,
                    stub_items=swap.get(stub_key), pad_info=swap.get(pad_key),
                    label='target-swap',
                )
            else:
                dir_items = (
                    list(_collect_items_at(pcbnew, board, positions, old_net, want_via=False, layer_name=layer))
                    + list(_collect_items_at(pcbnew, board, positions, old_net, want_via=True))
                )
            for item in dir_items:
                moves.append((item, new_net))
        for item, new_net in moves:
            _set_net_checked(
                item, new_net, journal=journal, strict=strict,
                pcbnew=pcbnew, swapped_track_history=swapped_track_history,
            )

        if swap.get('p1_p_pad') and swap.get('p2_p_pad'):
            _swap_pad_nets(
                board, swap['p1_p_pad'], swap['p2_p_pad'], journal=journal, strict=strict,
                expected_net1=swap.get('p1_p_net_id'), expected_net2=swap.get('p2_p_net_id'),
            )
        if swap.get('p1_n_pad') and swap.get('p2_n_pad'):
            _swap_pad_nets(
                board, swap['p1_n_pad'], swap['p2_n_pad'], journal=journal, strict=strict,
                expected_net1=swap.get('p1_n_net_id'), expected_net2=swap.get('p2_n_net_id'),
            )
        print(f"  Target swap applied: {swap.get('p1_name', '?')} <-> {swap.get('p2_name', '?')}"
              f" ({len(moves)} items)")


def _apply_single_ended_target_swaps(pcbnew, board, single_ended_target_swap_info, journal=None,
                                     strict=False, swapped_track_history=None):
    """Apply single-ended target swaps: stub segments/vias and pads between two nets."""
    for swap in single_ended_target_swap_info:
        if strict:
            _validate_net_id(swap.get('n1_net_id'), 'n1_net_id')
            _validate_net_id(swap.get('n2_net_id'), 'n2_net_id')
            if swap.get('n1_pad') or swap.get('n2_pad'):
                if not (swap.get('n1_pad') and swap.get('n2_pad')):
                    raise RuntimeError("Incomplete single-ended target swap pad pair")
                _verify_live_pad_pair(
                    board, swap['n1_pad'], swap['n2_pad'],
                    expected_net1=swap.get('n1_net_id'), expected_net2=swap.get('n2_net_id'),
                )
        moves = []
        for positions, old_net, new_net, stub_key, pad_key in (
                (swap['n1_positions'], swap['n1_net_id'], swap['n2_net_id'], 'n1_stub_items', 'n1_pad'),
                (swap['n2_positions'], swap['n2_net_id'], swap['n1_net_id'], 'n2_stub_items', 'n2_pad')):
            if strict:
                dir_items = _resolve_strict_swap_stubs(
                    pcbnew, board, positions, old_net,
                    stub_items=swap.get(stub_key), pad_info=swap.get(pad_key),
                    label='single-ended swap',
                )
            else:
                dir_items = (
                    list(_collect_items_at(pcbnew, board, positions, old_net, want_via=False))
                    + list(_collect_items_at(pcbnew, board, positions, old_net, want_via=True))
                )
            for item in dir_items:
                moves.append((item, new_net))
        for item, new_net in moves:
            _set_net_checked(
                item, new_net, journal=journal, strict=strict,
                pcbnew=pcbnew, swapped_track_history=swapped_track_history,
            )

        if swap.get('n1_pad') and swap.get('n2_pad'):
            _swap_pad_nets(
                board, swap['n1_pad'], swap['n2_pad'], journal=journal, strict=strict,
                expected_net1=swap.get('n1_net_id'), expected_net2=swap.get('n2_net_id'),
            )
        print(f"  Target swap applied: {swap.get('n1_name', '?')} <-> {swap.get('n2_name', '?')}"
              f" ({len(moves)} items)")


def _apply_segment_layer_mods(pcbnew, board, segment_mods, journal=None,
                              strict=False, swapped_track_history=None, valid_copper_layers=None):
    """Apply stub layer-switch modifications to existing board tracks."""
    if strict:
        # Codex P80-H2, P81-H1, P81-H2: pre-resolve EVERY modification uniquely by exact
        # 6-decimal serialized geometry and per-track recorded swap provenance, require a
        # valid net_id, validate EVERY destination layer, and verify EVERY setter+readback
        # on both modified and newly added tracks!
        live_tracks = list(board.GetTracks())
        # Codex P82-M1: track simulated current layer per live track so sequential
        # transitions (`F.Cu -> B.Cu -> In1.Cu`) resolve cleanly while conflicting
        # transitions (two mods claiming `old_layer=F.Cu` on the same track) reject!
        sim_layer = {}
        orig_layer = {}
        for t in live_tracks:
            if t.Type() != pcbnew.PCB_VIA_T and not (hasattr(pcbnew, 'PCB_ARC_T') and t.Type() == pcbnew.PCB_ARC_T):
                _tl0 = int(t.GetLayer())
                sim_layer[id(t)] = _tl0
                orig_layer[id(t)] = _tl0
        planned = []
        for mod in segment_mods:
            seg = mod.get('added_seg')
            if seg is not None:
                lid = _validate_active_copper_layer(board, seg.layer, valid_copper_layers=valid_copper_layers)
                _anid = mod.get('net_id', getattr(seg, 'net_id', None))
                if not isinstance(_anid, int) or isinstance(_anid, bool):
                    raise RuntimeError(f"Swap-added segment requires non-bool integer net_id, got {_anid!r}")
                planned.append(('add', seg, lid, _anid))
                continue
            net_id = mod.get('net_id')
            if not isinstance(net_id, int) or isinstance(net_id, bool):
                raise RuntimeError(f"Segment layer modification requires non-bool integer net_id, got {net_id!r}")
            s6 = (round(float(mod['start'][0]), 6), round(float(mod['start'][1]), 6))
            e6 = (round(float(mod['end'][0]), 6), round(float(mod['end'][1]), 6))
            want_pair = (min(s6, e6), max(s6, e6))
            old_layer = mod.get('old_layer')
            old_lid = (_validate_active_copper_layer(board, old_layer, valid_copper_layers=valid_copper_layers)
                       if old_layer else None)
            new_layer_id = _validate_active_copper_layer(board, mod['new_layer'], valid_copper_layers=valid_copper_layers)
            hits = []
            for t in live_tracks:
                if id(t) not in sim_layer:
                    continue
                if old_lid is not None and sim_layer[id(t)] != old_lid:
                    continue
                tk1 = _to_mm6(pcbnew, t.GetStart())
                tk2 = _to_mm6(pcbnew, t.GetEnd())
                if (min(tk1, tk2), max(tk1, tk2)) != want_pair:
                    continue
                cur_net = t.GetNetCode()
                if cur_net != net_id:
                    # Accept a net mismatch ONLY if THIS EXACT track was explicitly swapped
                    # from `net_id -> cur_net` earlier in this swap batch (Codex P81-H1)!
                    _tkey = (want_pair[0], want_pair[1], orig_layer[id(t)])
                    if not swapped_track_history or (net_id, cur_net) not in swapped_track_history.get(_tkey, ()):
                        continue
                hits.append(t)
            if len(hits) != 1:
                raise RuntimeError(
                    f"Segment layer modification expected exactly 1 matching track for net={net_id!r} "
                    f"({mod['start']} -> {mod['end']} to {mod['new_layer']!r}), found {len(hits)}"
                )
            sim_layer[id(hits[0])] = new_layer_id
            planned.append(('mod', hits[0], new_layer_id, None))
        count = 0
        for kind, obj, lid, nid in planned:
            if kind == 'add':
                track = pcbnew.PCB_TRACK(board)
                _sx_iu, _sy_iu = mm_to_iu(obj.start_x), mm_to_iu(obj.start_y)
                _ex_iu, _ey_iu = mm_to_iu(obj.end_x), mm_to_iu(obj.end_y)
                _w_iu = mm_to_iu(obj.width)
                if track.SetStart(pcbnew.VECTOR2I(_sx_iu, _sy_iu)) is False:
                    raise RuntimeError("PCB_TRACK.SetStart returned False for swap-added segment")
                if track.SetEnd(pcbnew.VECTOR2I(_ex_iu, _ey_iu)) is False:
                    raise RuntimeError("PCB_TRACK.SetEnd returned False for swap-added segment")
                if track.SetWidth(_w_iu) is False:
                    raise RuntimeError("PCB_TRACK.SetWidth returned False for swap-added segment")
                if track.SetLayer(lid) is False:
                    raise RuntimeError("PCB_TRACK.SetLayer returned False for swap-added segment")
                if track.SetNetCode(nid) is False:
                    raise RuntimeError("PCB_TRACK.SetNetCode returned False for swap-added segment")
                # Codex P82-M2: preserve locked attribute on swap-added tracks!
                _want_locked = bool(getattr(obj, 'locked', False))
                if _want_locked:
                    if not hasattr(track, 'SetLocked'):
                        raise RuntimeError("PCB_TRACK lacks SetLocked required for locked swap-added segment")
                    if track.SetLocked(True) is False:
                        raise RuntimeError("PCB_TRACK.SetLocked returned False for swap-added segment")
                # Readback verification (Codex P81-H2, P82-M2)
                if hasattr(track, 'GetStart'):
                    _gs = track.GetStart()
                    if (int(_gs.x), int(_gs.y)) != (_sx_iu, _sy_iu):
                        raise RuntimeError(f"Swap-added track start mismatch: got ({_gs.x},{_gs.y}), want ({_sx_iu},{_sy_iu})")
                if hasattr(track, 'GetEnd'):
                    _ge = track.GetEnd()
                    if (int(_ge.x), int(_ge.y)) != (_ex_iu, _ey_iu):
                        raise RuntimeError(f"Swap-added track end mismatch: got ({_ge.x},{_ge.y}), want ({_ex_iu},{_ey_iu})")
                if hasattr(track, 'GetWidth') and int(track.GetWidth()) != _w_iu:
                    raise RuntimeError(f"Swap-added track width mismatch: got {track.GetWidth()}, want {_w_iu}")
                if hasattr(track, 'GetLayer') and int(track.GetLayer()) != lid:
                    raise RuntimeError(f"Swap-added track layer mismatch: got {track.GetLayer()}, want {lid}")
                if hasattr(track, 'GetNetCode') and int(track.GetNetCode()) != nid:
                    raise RuntimeError(f"Swap-added track net mismatch: got {track.GetNetCode()}, want {nid}")
                if _want_locked and hasattr(track, 'IsLocked') and not bool(track.IsLocked()):
                    raise RuntimeError("Swap-added track locked flag readback was False")
                if journal is not None:
                    journal.setdefault('added_tracks', []).append(track)
                _cnt_b = len(list(board.GetTracks()))
                _ar = board.Add(track)
                if _ar is False or len(list(board.GetTracks())) != _cnt_b + 1:
                    raise RuntimeError("board.Add failed for swap-added segment")
                count += 1
            else:
                old_l = obj.GetLayer()
                if journal is not None:
                    journal.setdefault('layer_changes', []).append((obj, old_l))
                _lr = obj.SetLayer(lid)
                if _lr is False or obj.GetLayer() != lid:
                    raise RuntimeError(f"Failed to set track layer {old_l} -> {lid} (ret={_lr!r}, actual={obj.GetLayer()!r})")
                count += 1
        if segment_mods:
            print(f"  Applied {count}/{len(segment_mods)} segment layer modifications")
        return count

    count = 0
    for mod in segment_mods:
        # #340 via-reuse connector: an ADDED segment, not a layer change --
        # the engine's writer path skips these records and emits the copper;
        # the GUI must CREATE the track (indexing mod['start'] raised
        # KeyError('start') and aborted the apply midway, leaving the live
        # board half-modified).
        seg = mod.get('added_seg')
        if seg is not None:
            track = pcbnew.PCB_TRACK(board)
            track.SetStart(pcbnew.VECTOR2I(
                mm_to_iu(seg.start_x), mm_to_iu(seg.start_y)))
            track.SetEnd(pcbnew.VECTOR2I(
                mm_to_iu(seg.end_x), mm_to_iu(seg.end_y)))
            track.SetWidth(mm_to_iu(seg.width))
            track.SetLayer(board.GetLayerID(seg.layer))
            track.SetNetCode(mod.get('net_id', seg.net_id))
            if journal is not None:
                journal.setdefault('added_tracks', []).append(track)
            board.Add(track)
            count += 1
            continue
        start_key = pos_key(mod['start'][0], mod['start'][1])
        end_key = pos_key(mod['end'][0], mod['end'][1])
        net_id = mod['net_id']
        old_layer_id = board.GetLayerID(mod['old_layer']) if mod.get('old_layer') else None
        new_layer_id = board.GetLayerID(mod['new_layer'])

        def matches(item, require_net):
            if item.Type() == pcbnew.PCB_VIA_T:
                return False
            if require_net and item.GetNetCode() != net_id:
                return False
            if old_layer_id is not None and item.GetLayer() != old_layer_id:
                return False
            s = _to_mm_key(pcbnew, item.GetStart())
            e = _to_mm_key(pcbnew, item.GetEnd())
            return (s, e) == (start_key, end_key) or (s, e) == (end_key, start_key)

        # Prefer a net-matched segment; fall back to coordinates only (net IDs
        # may have changed due to target/polarity swaps, matching file writer)
        target = next((t for t in board.GetTracks() if matches(t, require_net=True)), None)
        if target is None:
            target = next((t for t in board.GetTracks() if matches(t, require_net=False)), None)
        if target is not None:
            if journal is not None:
                journal.setdefault('layer_changes', []).append((target, target.GetLayer()))
            target.SetLayer(new_layer_id)
            count += 1
    if segment_mods:
        print(f"  Applied {count}/{len(segment_mods)} segment layer modifications")
    return count


def _apply_polarity_swaps(pcbnew, board, pad_swaps, journal=None, strict=False):
    """Apply polarity fixes: swap P/N pad nets and their stub segment/via nets."""
    for swap in pad_swaps:
        pad_p = swap['pad_p']
        pad_n = swap['pad_n']
        p_net_id = swap['p_net_id']
        n_net_id = swap['n_net_id']
        if strict:
            _validate_net_id(p_net_id, 'p_net_id')
            _validate_net_id(n_net_id, 'n_net_id')
            _verify_live_pad_pair(
                board, pad_p, pad_n,
                expected_net1=p_net_id, expected_net2=n_net_id,
            )

        p_positions = swap.get('p_stub_positions') or set()
        n_positions = swap.get('n_stub_positions') or set()

        # Collect both directions BEFORE mutating pads or stubs (Codex P82-M3, P83-H3, P83-M1)
        moves = []
        for positions, old_net, new_net, stub_key, pad_info in (
                (p_positions, p_net_id, n_net_id, 'p_stub_items', pad_p),
                (n_positions, n_net_id, p_net_id, 'n_stub_items', pad_n)):
            if strict:
                dir_items = _resolve_strict_swap_stubs(
                    pcbnew, board, positions, old_net,
                    stub_items=swap.get(stub_key), pad_info=pad_info,
                    label='polarity-swap',
                )
            else:
                dir_items = (
                    list(_collect_items_at(pcbnew, board, positions, old_net, want_via=False))
                    + list(_collect_items_at(pcbnew, board, positions, old_net, want_via=True))
                )
            for item in dir_items:
                moves.append((item, new_net))

        _swap_pad_nets(
            board, pad_p, pad_n, journal=journal, strict=strict,
            expected_net1=p_net_id, expected_net2=n_net_id,
        )
        print(f"  Polarity swap applied: {pad_p.component_ref}:{pad_p.pad_number} <-> "
              f"{pad_n.component_ref}:{pad_n.pad_number}")
        for item, new_net in moves:
            _set_net_checked(item, new_net, journal=journal, strict=strict)
        if moves:
            print(f"    Stubs: swapped {len(moves)} segments/vias")


def apply_swaps_to_board(board, results_data, journal=None, strict=None, valid_copper_layers=None):
    """Apply target swaps, segment layer modifications, and polarity swaps to
    the live pcbnew board. Mirrors write_routed_output's order of operations.
    When ``journal`` is a dict, records every mutation for transactional rollback
    and enforces strict atomic validation/completion (Codex P79-H2, P80-H1, P80-H2)."""
    import pcbnew

    if strict is None:
        strict = (journal is not None)

    target_swap_info = results_data.get('target_swap_info') or []
    single_ended_swaps = results_data.get('single_ended_target_swap_info') or []
    segment_mods = results_data.get('all_segment_modifications') or []
    pad_swaps = results_data.get('pad_swaps') or []

    # Track exact per-track net mutations applied by target/single-ended swaps so
    # strict segment_mods only match tracks that ACTUALLY participated in a swap (Codex P81-H1)!
    swapped_track_history = {}

    if target_swap_info:
        _apply_target_swaps(
            pcbnew, board, target_swap_info, journal=journal, strict=strict,
            swapped_track_history=swapped_track_history,
        )
    if single_ended_swaps:
        _apply_single_ended_target_swaps(
            pcbnew, board, single_ended_swaps, journal=journal, strict=strict,
            swapped_track_history=swapped_track_history,
        )
    if segment_mods:
        _apply_segment_layer_mods(
            pcbnew, board, segment_mods, journal=journal,
            strict=strict, swapped_track_history=swapped_track_history,
            valid_copper_layers=valid_copper_layers,
        )
    if pad_swaps:
        _apply_polarity_swaps(pcbnew, board, pad_swaps, journal=journal, strict=strict)

    return bool(target_swap_info or single_ended_swaps or segment_mods or pad_swaps)

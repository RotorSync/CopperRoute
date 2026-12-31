"""Pairwise .kicad_dru clearance rules (galvanic isolation moats, HV domains).

KiCad designs express isolation moats and cross-domain clearances in `.kicad_dru`
as two-sided clearance rules, e.g.:

    (rule "CAN isolation moat >= 2.30mm all layers"
      (condition "(A.NetName == 'CAN_5V_ISO' || ...) && (B.NetName != 'CAN_5V_ISO' && ...)")
      (constraint clearance (min 2.3mm)))

The router's shared obstacle map only inflates obstacles by per-netclass clearance
(`max(class_a, class_b)`), so cross-domain moat clearances were previously ignored
during routing and plane finalize.

This module extracts factorizable two-sided clearance rules from `DesignRules` in
O(N) time, caches per-domain obstacle halos (tracks, vias, pads, and zones), and
stamps them around A* searches whenever a bound net routes. On boards with no
pairwise clearance rules it is a complete no-op (single `getattr` check).
"""
from __future__ import annotations

import contextlib
from dataclasses import replace
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import numpy as np


def _ast_sides(node) -> Tuple[bool, bool]:
    """Return (uses_A, uses_B) for a design_rules condition AST node."""
    if not isinstance(node, tuple) or not node:
        return False, False
    tag = node[0]
    if tag in ('prop', 'call', 'area'):
        side = node[1]
        return (side in ('A', 'AB'), side in ('B', 'AB'))
    ua = ub = False
    for child in node[1:]:
        ca, cb = _ast_sides(child)
        ua = ua or ca
        ub = ub or cb
    return ua, ub


def _split_or_branches(node) -> List[object]:
    """Flatten top-level ('or', left, right) disjuncts (handles symmetric
    KiCad idioms like '(A_iso && B_gnd) || (B_iso && A_gnd)'; Issue #12)."""
    if isinstance(node, tuple) and len(node) == 3 and node[0] == 'or':
        return _split_or_branches(node[1]) + _split_or_branches(node[2])
    return [node]


def _split_and_conjuncts(node) -> List[object]:
    """Flatten top-level ('and', left, right) conjuncts."""
    if isinstance(node, tuple) and len(node) == 3 and node[0] == 'and':
        return _split_and_conjuncts(node[1]) + _split_and_conjuncts(node[2])
    return [node]


def _make_and(nodes: List[object]):
    if not nodes:
        return None
    cur = nodes[0]
    for nxt in nodes[1:]:
        cur = ('and', cur, nxt)
    return cur


_COPPER_ITEM_TYPES = ('track', 'via', 'pad', 'zone')


def _get_selector_sets():
    from design_rules import (
        LAYER_SELECTOR_PROPS,
        LAYER_SELECTOR_FUNCS,
        ITEM_INSTANCE_PROPS,
        ITEM_INSTANCE_FUNCS,
    )
    return LAYER_SELECTOR_PROPS, LAYER_SELECTOR_FUNCS, ITEM_INSTANCE_PROPS, ITEM_INSTANCE_FUNCS


def _ast_has_net_selector(node) -> bool:
    """True if condition AST depends on anything beyond pure item Type/Layer."""
    l_props, l_funcs, _, _ = _get_selector_sets()
    if not isinstance(node, tuple) or not node:
        return False
    tag = node[0]
    if tag == 'prop' and len(node) >= 3:
        lname = str(node[2]).lower()
        return lname != 'type' and lname not in l_props
    if tag == 'call' and len(node) >= 3:
        return str(node[2]).lower() not in l_funcs
    if tag == 'area':
        return True
    return any(_ast_has_net_selector(c) for c in node[1:])


def _push_not_inward(node):
    """Push boolean 'not' inward via De Morgan for DNF normalization (P23-H3)."""
    if not isinstance(node, tuple) or not node:
        return node
    tag = node[0]
    if tag == 'not' and len(node) == 2:
        inner = node[1]
        if isinstance(inner, tuple) and inner:
            it = inner[0]
            if it == 'not' and len(inner) == 2:
                return _push_not_inward(inner[1])
            if it == 'and' and len(inner) == 3:
                return ('or', _push_not_inward(('not', inner[1])), _push_not_inward(('not', inner[2])))
            if it == 'or' and len(inner) == 3:
                return ('and', _push_not_inward(('not', inner[1])), _push_not_inward(('not', inner[2])))
        return node
    if tag in ('and', 'or') and len(node) == 3:
        return (tag, _push_not_inward(node[1]), _push_not_inward(node[2]))
    return node


def _to_dnf_branches(node, max_branches: int = 64) -> Optional[List[object]]:
    """Expand nested mixed-side ('and', ..., ('or', ...)) into a flat list of
    factorable conjunctions (bounded DNF, Codex P23-H3). Single-sided subtrees
    (pure-A or pure-B, e.g. multi-net isolation moat disjunctions) are kept
    intact as atomic leaves so they never blow up or split merged moat groups."""
    norm = _push_not_inward(node)

    def _rec(nd, top: bool = False) -> Optional[List[object]]:
        if not isinstance(nd, tuple) or not nd:
            return [nd]
        if not top:
            ua, ub = _ast_sides(nd)
            if not (ua and ub):
                return [nd]
        tag = nd[0]
        if tag == 'or' and len(nd) == 3:
            left = _rec(nd[1], top=top)
            if left is None:
                return None
            right = _rec(nd[2], top=top)
            if right is None or len(left) + len(right) > max_branches:
                return None
            return left + right
        if tag == 'and' and len(nd) == 3:
            left = _rec(nd[1], top=False)
            if left is None:
                return None
            right = _rec(nd[2], top=False)
            if right is None or len(left) * len(right) > max_branches:
                return None
            return [('and', l_b, r_b) for l_b in left for r_b in right]
        return [nd]

    return _rec(norm, top=True)


def _ast_has_type_selector(node) -> bool:
    """True if condition AST inspects item `.Type`."""
    if not isinstance(node, tuple) or not node:
        return False
    if node[0] == 'prop' and len(node) >= 3 and str(node[2]).lower() == 'type':
        return True
    return any(_ast_has_type_selector(c) for c in node[1:])


def _ast_has_layer_selector(node) -> bool:
    """True if condition AST inspects `.Layer`, `onLayer`, or `existsOnLayer` (P24-H1)."""
    l_props, l_funcs, _, _ = _get_selector_sets()
    if not isinstance(node, tuple) or not node:
        return False
    if node[0] == 'prop' and len(node) >= 3 and str(node[2]).lower() in l_props:
        return True
    if node[0] == 'call' and len(node) >= 3 and str(node[2]).lower() in l_funcs:
        return True
    return any(_ast_has_layer_selector(c) for c in node[1:])


def _ast_has_item_instance_selector(node) -> bool:
    """True if condition AST depends on concrete item properties like Pad_Type,
    Via_Type, Hole_Size, Drill, isMicrovia, isPlated, memberOfFootprint, memberOfGroup (P24-H3)."""
    _, _, i_props, i_funcs = _get_selector_sets()
    if not isinstance(node, tuple) or not node:
        return False
    if node[0] == 'prop' and len(node) >= 3 and str(node[2]).lower() in i_props:
        return True
    if node[0] == 'call' and len(node) >= 3 and str(node[2]).lower() in i_funcs:
        return True
    return any(_ast_has_item_instance_selector(c) for c in node[1:])


def _ast_has_layer_func_selector(node) -> bool:
    """True if condition AST calls onLayer() or existsOnLayer(), which inspect
    full multilayer object membership on vias and multilayer pads (Codex P26-H2)."""
    _, l_funcs, _, _ = _get_selector_sets()
    if not isinstance(node, tuple) or not node:
        return False
    if node[0] == 'call' and len(node) >= 3 and str(node[2]).lower() in l_funcs:
        return True
    return any(_ast_has_layer_func_selector(c) for c in node[1:])


def has_any_concrete_clearance_rule(rules_obj, copper_layers) -> bool:
    """Canonical single-source-of-truth predicate (Codex P29-H1..P33-H1, P33-M1):
    True iff `rules_obj` requires exact per-item/per-layer `DesignRules.resolve()`
    evaluation instead of max-aggregated proxy maps — i.e., any active, supported,
    applicable non-negative CLEARANCE rule inspects item-instance properties or
    onLayer()/existsOnLayer(), OR multiple applicable clearance rules have
    non-monotonic (relaxing) minima or competing layer-scoped selectors
    (`(layer ...)` / `A.Layer`). Shared by `_populate_coupled_maps`,
    `derive_pairwise_clearances`, and `_resolve_anchor_config` so proxy
    suppression and exact concrete evaluation can NEVER disagree."""
    if rules_obj is None:
        return False
    cu = list(copper_layers or getattr(rules_obj, 'copper_layers', None) or ())
    if not cu:
        return False
    _active_cnt = 0
    _has_layer_scoped = False
    _max_seen = -1.0
    for r in (getattr(rules_obj, 'rules', None) or ()):
        if getattr(r, 'severity', None) == 'ignore' or getattr(r, 'unsupported', None):
            continue
        clr_c = (getattr(r, 'constraints', None) or {}).get('clearance') or {}
        req_clr = clr_c.get('min')
        if req_clr is None or req_clr < 0.0:
            continue
        r_lyrs = r.layers_for(cu)
        r_lyrs = list(cu) if r_lyrs is None else list(r_lyrs)
        if not r_lyrs:
            continue
        ast = getattr(r, 'condition', None)
        if ast is not None and (_ast_has_item_instance_selector(ast) or _ast_has_layer_func_selector(ast)):
            return True
        if getattr(r, 'layer_clause', None) is not None or (ast is not None and _ast_has_layer_selector(ast)):
            _has_layer_scoped = True
        if _max_seen >= 0.0 and float(req_clr) < _max_seen - 1e-9:
            return True
        if float(req_clr) > _max_seen:
            _max_seen = float(req_clr)
        _active_cnt += 1
    if _active_cnt >= 2 and _has_layer_scoped:
        return True
    return False


def has_concrete_coupled_clearance_rule(rules_obj, copper_layers) -> bool:
    """Backwards-compatible alias delegating to `has_any_concrete_clearance_rule`
    so uncoupled concrete rules competing with earlier coupled rules also trigger
    concrete evaluation and suppress stale single-layer proxies (Codex P31-H1, P31-M1)."""
    return has_any_concrete_clearance_rule(rules_obj, copper_layers)


def _is_handled_by_track_clearances(rule) -> bool:
    """True iff `kicad_dru.parse_dru_track_clearances` demonstrably covers the
    entire semantic scope of a `keep_apart` rule (Codex P26-H3, P28-H1).
    Layer-scoped `keep_apart` rules cannot be represented faithfully by the
    layer-blind track_clearances channel and must route through concrete resolve."""
    if getattr(rule, 'layer_clause', None) is not None:
        return False
    cs = getattr(rule, 'condition_src', None)
    if not cs:
        return False
    ast = getattr(rule, 'condition', None)
    if ast is not None and (_ast_has_item_instance_selector(ast) or _ast_has_layer_selector(ast)):
        return False
    from kicad_dru import _parse_track_condition
    return _parse_track_condition(cs) is not None


def _is_handled_by_layer_clearances(rule, copper_layers, *, strict_all_copper: bool = False) -> bool:
    """True iff `kicad_dru.parse_dru_layer_clearances(..., strict_all_copper=strict_all_copper)`
    demonstrably covers the entire semantic scope of `rule` across `copper_layers`
    (Codex P24-H2, P25-H4, P26-M1, P27-M1)."""
    from kicad_dru import _rule_layers
    from design_rules import RuleItem, _eval
    node = ['rule', getattr(rule, 'name', '')]
    lc = getattr(rule, 'layer_clause', None)
    if lc is not None:
        node.append(['layer', lc])
    cs = getattr(rule, 'condition_src', None)
    if cs is not None:
        node.append(['condition', cs])
    covered = _rule_layers(node, list(copper_layers), [], strict_all_copper=strict_all_copper)
    if covered is None:
        return False
    ast = getattr(rule, 'condition', None)
    if ast is None:
        return True
    covered_set = set(covered)
    rule_layers = rule.layers_for(copper_layers)
    rule_layers = list(copper_layers) if rule_layers is None else list(rule_layers)
    _ctx = ('clearance', frozenset())
    if strict_all_copper:
        _routed_pairs = tuple(
            (ta, tb)
            for ta in ('track', 'via', 'pad', 'zone')
            for tb in ('track', 'via', 'pad', 'zone')
        )
    else:
        _routed_pairs = (
            ('track', 'track'), ('track', 'via'), ('track', 'pad'), ('track', 'zone'),
        )
    for lyr in rule_layers:
        lyr_set = frozenset({lyr})
        if lyr in covered_set:
            for ta, tb in _routed_pairs:
                ia = RuleItem(type=ta, net_id=1, net_name='__A__', layers=lyr_set)
                ib = RuleItem(type=tb, net_id=2, net_name='__B__', layers=lyr_set)
                try:
                    if not (bool(_eval(ast, ia, ib, lyr, _ctx)) or bool(_eval(ast, ib, ia, lyr, _ctx))):
                        return False
                except Exception:
                    return False
        else:
            items_a = [RuleItem(type=t, net_id=1, net_name='__A__', layers=lyr_set)
                       for t in ('track', 'via', 'pad', 'zone')]
            items_b = [RuleItem(type=t, net_id=2, net_name='__B__', layers=lyr_set)
                       for t in ('track', 'via', 'pad', 'zone')]
            for ia in items_a:
                for ib in items_b:
                    try:
                        if bool(_eval(ast, ia, ib, lyr, _ctx)) or bool(_eval(ast, ib, ia, lyr, _ctx)):
                            return False
                    except Exception:
                        return False
    return True


def derive_pairwise_clearances(rules, pcb_data, *, status_out: Optional[dict] = None) -> List[dict]:
    """Derive symmetric pairwise net-group clearance rules from `rules`.

    Returns a list of dicts:
        {
            'rule': str,
            'clearance': float,       # mm
            'layers': frozenset[str],
            'group_a': frozenset[int],
            'group_b': frozenset[int],
        }
    """
    if rules is None or pcb_data is None:
        return []
    from design_rules import RuleItem, Unsupported, _eval
    copper = list(getattr(pcb_data.board_info, 'copper_layers', None)
                  or getattr(rules, 'copper_layers', None) or [])
    if not copper:
        return []
    nids = sorted(nid for nid, n in pcb_data.nets.items() if nid and getattr(n, 'name', ''))
    _has_net0_copper = bool(
        (getattr(pcb_data, 'pads_by_net', None) or {}).get(0)
        or any((getattr(v, 'net_id', 0) or 0) == 0 for v in (getattr(pcb_data, 'vias', None) or ()))
        or any((getattr(s, 'net_id', 0) or 0) == 0 for s in (getattr(pcb_data, 'segments', None) or ()))
    )

    # Codex P24-H4: build canonical clearance evaluation context once so
    # inDiffPair() sees the real board net-name set in every _eval() call!
    _eval_ctx = ('clearance', rules._net_name_set() if hasattr(rules, '_net_name_set') else frozenset())
    # Codex P31-H1, P31-M1: for concrete-aware callers (`status_out is not None`),
    # if ANY supported, applicable clearance rule (coupled or uncoupled, any
    # non-negative min including `<= board_min` and `0mm`) uses concrete item-instance
    # or layer-func selectors, suppress single-layer DRU pairwise proxy emission and
    # hand exact KiCad last-matching-rule precedence directly to `DesignRules.resolve()`,
    # while still computing `max_concrete_clearance` across ALL applicable positive
    # clearance rules (including blanket / condition-less / coupled rules) so spatial
    # search windows never shrink!
    if status_out is not None and has_any_concrete_clearance_rule(rules, copper):
        _max_any_dru_clr = 0.0
        for _rc in (getattr(rules, 'rules', None) or ()):
            if getattr(_rc, 'severity', None) == 'ignore' or getattr(_rc, 'unsupported', None):
                continue
            _cc = (getattr(_rc, 'constraints', None) or {}).get('clearance') or {}
            _rv = _cc.get('min')
            if _rv is None or _rv <= 0.0:
                continue
            _rly = _rc.layers_for(copper)
            _rly = list(copper) if _rly is None else list(_rly)
            if not _rly:
                continue
            if float(_rv) > _max_any_dru_clr:
                _max_any_dru_clr = float(_rv)
        status_out['concrete_item_rules'] = True
        status_out['concrete_coupled_rules'] = True
        if _max_any_dru_clr > 0.0:
            status_out['max_concrete_clearance'] = max(
                float(status_out.get('max_concrete_clearance', 0.0)), _max_any_dru_clr
            )
        return []

    _max_coupled_clr = 0.0
    out: List[dict] = []
    for rule in getattr(rules, 'rules', None) or ():
        if getattr(rule, 'severity', None) == 'ignore':
            continue
        if getattr(rule, 'unsupported', None):
            continue
        clr_c = (rule.constraints or {}).get('clearance')
        if not clr_c:
            continue
        req_clr = clr_c.get('min')
        if req_clr is None or req_clr < 0.0:
            continue
        ast = getattr(rule, 'condition', None)
        if ast is None:
            continue
        rule_layers = rule.layers_for(copper)
        rule_layers = list(copper) if rule_layers is None else list(rule_layers)
        if not rule_layers:
            continue
        if getattr(rule, 'coupled', False):
            if float(req_clr) > _max_coupled_clr:
                _max_coupled_clr = float(req_clr)
            if (_ast_has_item_instance_selector(ast) or _ast_has_layer_func_selector(ast)):
                if status_out is not None:
                    status_out['concrete_item_rules'] = True
                    if float(req_clr) > 0.0:
                        status_out['max_concrete_clearance'] = max(
                            float(status_out.get('max_concrete_clearance', 0.0)), float(req_clr)
                        )
                continue
            if req_clr <= 0.0:
                continue
        elif req_clr <= 0.0:
            # Codex P30-H1: zero-min concrete non-coupled exception can also alter
            # rule precedence without enlarging the spatial search radius.
            if status_out is not None and (
                _ast_has_item_instance_selector(ast) or _ast_has_layer_func_selector(ast)
            ):
                status_out['concrete_item_rules'] = True
            continue
        bmin = (getattr(rules, 'board_min', None) or {}).get('min_clearance') or 0.0
        if req_clr <= bmin + 1e-6:
            continue
        # Codex P24-H3, P25-H3, P26-H3, P26-H4: detect concrete item-instance
        # selectors BEFORE skipping `rule.coupled`, `rule.keep_apart`, or
        # `len(nids) < 2`, so unassigned net-0 copper and coupled/negated-coupled
        # concrete rules all enable direct DesignRules.resolve() evaluation!
        if _ast_has_item_instance_selector(ast):
            if status_out is not None:
                status_out['concrete_item_rules'] = True
                status_out['max_concrete_clearance'] = max(
                    float(status_out.get('max_concrete_clearance', 0.0)), float(req_clr)
                )
            continue
        # Codex P26-H3: only skip `keep_apart` (`!AB.isCoupledDiffPair()`) when
        # `kicad_dru.parse_dru_track_clearances` demonstrably covers its full scope;
        # otherwise enable direct concrete DesignRules.resolve() evaluation!
        if getattr(rule, 'keep_apart', False):
            if not _is_handled_by_track_clearances(rule):
                if status_out is not None:
                    status_out['concrete_item_rules'] = True
                    status_out['max_concrete_clearance'] = max(
                        float(status_out.get('max_concrete_clearance', 0.0)), float(req_clr)
                    )
            continue
        # Codex P27-H1: coupled rules using onLayer()/existsOnLayer() depend on
        # real multilayer object spans (e.g. through-via spanning B.Cu/In1.Cu)
        # that single-layer coupled proxies cannot evaluate accurately. Enable
        # direct concrete DesignRules.resolve() before skipping pairwise!
        if getattr(rule, 'coupled', False):
            if float(req_clr) > _max_coupled_clr:
                _max_coupled_clr = float(req_clr)
            if _ast_has_layer_func_selector(ast) and status_out is not None:
                status_out['concrete_item_rules'] = True
                status_out['max_concrete_clearance'] = max(
                    float(status_out.get('max_concrete_clearance', 0.0)), float(req_clr)
                )
            continue
        ua, ub = _ast_sides(ast)
        if not (ua or ub):
            continue
        # Codex P26-H2: onLayer() / existsOnLayer() inspect full multilayer object
        # membership on vias and multilayer pads, which single-layer proxies cannot
        # represent accurately. Always enable direct concrete DesignRules.resolve()
        # when a caller consumes `status_out`, and skip single-layer proxy emission
        # for such callers so negated layer-funcs never over-block either!
        _handled_by_layer = (
            not _ast_has_net_selector(ast)
            and _is_handled_by_layer_clearances(
                rule, copper, strict_all_copper=(status_out is not None)
            )
        )
        if _ast_has_layer_func_selector(ast):
            if status_out is not None:
                status_out['concrete_item_rules'] = True
                status_out['max_concrete_clearance'] = max(
                    float(status_out.get('max_concrete_clearance', 0.0)), float(req_clr)
                )
                continue
        # Codex P24-H2, P25-H4, P26-M1: skip a rule ONLY when it has no net/item
        # selector AND kicad_dru.parse_dru_layer_clearances demonstrably covers
        # its complete layer AND routed-type semantics!
        if _handled_by_layer:
            continue
        if (_has_net0_copper or len(nids) < 2) and status_out is not None:
            status_out['concrete_item_rules'] = True
            status_out['max_concrete_clearance'] = max(
                float(status_out.get('max_concrete_clearance', 0.0)), float(req_clr)
            )
        if len(nids) < 2:
            continue

        # Codex P23-H1, P23-H3, P24-H1..H6, P24-M1:
        _has_cond_layer = _ast_has_layer_selector(ast)
        _eval_layers = list(rule_layers) if _has_cond_layer else [rule_layers[0]]
        dnf_branches = _to_dnf_branches(ast)
        grouped_by_sig: Dict[Tuple[FrozenSet[int], FrozenSet[int], Optional[FrozenSet[Tuple[str, str]]]], Set[str]] = {}
        _need_direct_fallback = (dnf_branches is None)

        if not _need_direct_fallback:
            for _eval_lyr in _eval_layers:
                _lyr_set = {_eval_lyr} if _has_cond_layer else set(rule_layers)
                branch_map: Dict[Tuple[FrozenSet[int], FrozenSet[int]], Optional[Set[Tuple[str, str]]]] = {}
                all_branches_ok = True
                for br in dnf_branches:
                    conjuncts = _split_and_conjuncts(br)
                    a_parts, b_parts, g_parts, mixed = [], [], [], False
                    for c in conjuncts:
                        ca, cb = _ast_sides(c)
                        if ca and cb:
                            mixed = True
                            break
                        elif ca:
                            a_parts.append(c)
                        elif cb:
                            b_parts.append(c)
                        else:
                            g_parts.append(c)
                    if mixed:
                        all_branches_ok = False
                        _need_direct_fallback = True
                        break
                    if not a_parts and not b_parts:
                        all_branches_ok = False
                        break
                    pred_a = _make_and(g_parts + a_parts) if a_parts else None
                    pred_b = _make_and(g_parts + b_parts) if b_parts else None
                    _has_type_sel = _ast_has_type_selector(br)
                    try:
                        if not _has_type_sel:
                            group_a: Set[int] = set()
                            group_b: Set[int] = set()
                            for nid in nids:
                                item_a = rules.item_for_net(nid, 'track', _eval_lyr)
                                item_b = rules.item_for_net(nid, 'track', _eval_lyr)
                                if pred_a is None or bool(_eval(pred_a, item_a, None, _eval_lyr, _eval_ctx)):
                                    group_a.add(nid)
                                if pred_b is None or bool(_eval(pred_b, None, item_b, _eval_lyr, _eval_ctx)):
                                    group_b.add(nid)
                            if not group_a or not group_b:
                                continue
                            ga_f, gb_f = frozenset(group_a), frozenset(group_b)
                            canon = (ga_f, gb_f) if (len(ga_f), sorted(ga_f)) <= (len(gb_f), sorted(gb_f)) else (gb_f, ga_f)
                            branch_map[canon] = None
                        else:
                            ga_by_t: Dict[str, Set[int]] = {}
                            gb_by_t: Dict[str, Set[int]] = {}
                            for _t in _COPPER_ITEM_TYPES:
                                sa: Set[int] = set()
                                sb: Set[int] = set()
                                for nid in nids:
                                    ia = rules.item_for_net(nid, _t, _eval_lyr)
                                    ib = rules.item_for_net(nid, _t, _eval_lyr)
                                    if pred_a is None or bool(_eval(pred_a, ia, None, _eval_lyr, _eval_ctx)):
                                        sa.add(nid)
                                    if pred_b is None or bool(_eval(pred_b, None, ib, _eval_lyr, _eval_ctx)):
                                        sb.add(nid)
                                ga_by_t[_t] = sa
                                gb_by_t[_t] = sb
                            for _ta in _COPPER_ITEM_TYPES:
                                sa = ga_by_t[_ta]
                                if not sa:
                                    continue
                                ga_f = frozenset(sa)
                                for _tb in _COPPER_ITEM_TYPES:
                                    sb = gb_by_t[_tb]
                                    if not sb:
                                        continue
                                    gb_f = frozenset(sb)
                                    if (len(ga_f), sorted(ga_f)) <= (len(gb_f), sorted(gb_f)):
                                        canon = (ga_f, gb_f)
                                        tpair = (_ta, _tb)
                                    else:
                                        canon = (gb_f, ga_f)
                                        tpair = (_tb, _ta)
                                    if canon not in branch_map:
                                        branch_map[canon] = {tpair}
                                    elif branch_map[canon] is not None:
                                        branch_map[canon].add(tpair)
                    except Unsupported:
                        all_branches_ok = False
                        break
                    except Exception:
                        # Codex P24-H6 & P24-M1: NEVER fail open on evaluation errors,
                        # and record completeness ONLY per-invocation in status_out!
                        all_branches_ok = False
                        if status_out is not None:
                            status_out['incomplete'] = True
                        break
                if _need_direct_fallback:
                    break
                if not all_branches_ok:
                    continue
                for (ga_f, gb_f), _tp_set in branch_map.items():
                    _tp_f = (
                        frozenset(_tp_set)
                        if (_tp_set is not None and len(_tp_set) < len(_COPPER_ITEM_TYPES) * len(_COPPER_ITEM_TYPES))
                        else None
                    )
                    grouped_by_sig.setdefault((ga_f, gb_f, _tp_f), set()).update(_lyr_set)

        if _need_direct_fallback:
            grouped_by_sig.clear()
            if len(nids) <= 128:
                _has_type_fb = _ast_has_type_selector(ast)
                _types_fb = _COPPER_ITEM_TYPES if _has_type_fb else ('track',)
                _fb_ok = True
                try:
                    for _eval_lyr in _eval_layers:
                        _lyr_set = {_eval_lyr} if _has_cond_layer else set(rule_layers)
                        items_by_tn = {
                            (_t, nid): rules.item_for_net(nid, _t, _eval_lyr)
                            for _t in _types_fb for nid in nids
                        }
                        pair_tps: Dict[Tuple[int, int], Set[Tuple[str, str]]] = {}
                        for _i_a, _na in enumerate(nids):
                            for _nb in nids[_i_a + 1:]:
                                _matched_tp: Set[Tuple[str, str]] = set()
                                for _ta in _types_fb:
                                    _ia = items_by_tn[(_ta, _na)]
                                    for _tb in _types_fb:
                                        _ib = items_by_tn[(_tb, _nb)]
                                        if bool(_eval(ast, _ia, _ib, _eval_lyr, _eval_ctx)) or bool(_eval(ast, _ib, _ia, _eval_lyr, _eval_ctx)):
                                            _matched_tp.add((_ta, _tb))
                                if _matched_tp:
                                    pair_tps[(_na, _nb)] = _matched_tp
                        for (_na, _nb), _tps in pair_tps.items():
                            _tp_f = (
                                frozenset(_tps)
                                if (_has_type_fb and len(_tps) < len(_COPPER_ITEM_TYPES) * len(_COPPER_ITEM_TYPES))
                                else None
                            )
                            grouped_by_sig.setdefault(
                                (frozenset({_na}), frozenset({_nb}), _tp_f), set()
                            ).update(_lyr_set)
                except Unsupported:
                    _fb_ok = True
                except Exception:
                    _fb_ok = False
                if not _fb_ok and status_out is not None:
                    status_out['incomplete'] = True
            else:
                if status_out is not None:
                    status_out['incomplete'] = True

        if not grouped_by_sig:
            continue
        branch_pairs = [(ga_f, gb_f) for (ga_f, gb_f, _tp_f) in grouped_by_sig.keys()]
        for (ga_f, gb_f, _tp_f), _lyr_s in grouped_by_sig.items():
            entry = {
                'rule': rule.name,
                'clearance': float(req_clr),
                'layers': frozenset(_lyr_s),
                'group_a': ga_f,
                'group_b': gb_f,
            }
            if _tp_f is not None:
                entry['type_pairs'] = _tp_f
            out.append(entry)
        if not getattr(rule, 'honoured', None):
            tot_a = len(set().union(*(p[0] for p in branch_pairs)))
            tot_b = len(set().union(*(p[1] for p in branch_pairs)))
            rule.honoured = (
                f"honoured as pairwise moat clearance ({req_clr:g}mm between "
                f"{tot_a} and {tot_b} net(s))"
            )
    if status_out is not None:
        if has_concrete_coupled_clearance_rule(rules, copper):
            status_out['concrete_item_rules'] = True
            status_out['concrete_coupled_rules'] = True
        if status_out.get('concrete_item_rules') and _max_coupled_clr > 0.0:
            status_out['max_concrete_clearance'] = max(
                float(status_out.get('max_concrete_clearance', 0.0)), _max_coupled_clr
            )
    return out


def attach(pcb_data, moats: Optional[List[dict]]) -> None:
    """Attach derived pairwise clearance rules to pcb_data (and clear cache)."""
    if pcb_data is None:
        return
    pcb_data._pairwise_clearances_gen = int(getattr(pcb_data, '_pairwise_clearances_gen', 0) or 0) + 1
    pcb_data._pairwise_clearances = list(moats) if moats else []
    pcb_data._pairwise_clearance_cells = {}
    pcb_data._pairwise_clearance_spans = {}
    pcb_data._pairwise_static_masks = {}
    pcb_data._pairwise_dyn_masks = {}
    pcb_data._pairwise_static_geom = {}
    pcb_data._pairwise_mask_span_memo = {}
    pcb_data._pairwise_baked_masks = {}


def max_clearance(pcb_data, layer: Optional[str] = None) -> float:
    """Return the maximum pairwise moat clearance (mm) attached to pcb_data
    (optionally filtered to `layer`), or 0.0 if none."""
    moats = getattr(pcb_data, '_pairwise_clearances', None)
    if not moats:
        return 0.0
    best = 0.0
    for m in moats:
        if not isinstance(m, dict):
            continue
        if layer is not None and layer not in (m.get('layers') or ()):
            continue
        c = float(m.get('clearance', 0.0) or 0.0)
        if c > best:
            best = c
    return best


def pair_min_clearance(pcb_data, nid_a: int, nid_b: int,
                       layer: Optional[str] = None, *,
                       type_a: Optional[str] = None,
                       type_b: Optional[str] = None) -> float:
    """Return the strictest pairwise moat clearance (mm) between nid_a and nid_b
    on `layer` (or across all layers if layer is None), or 0.0 if none applies.
    When `type_a` and `type_b` are supplied ('track'/'via'/'pad'/'zone'),
    typed rules match ONLY their exact oriented item-type pairs (Codex P22-H2/M1)."""
    if not nid_a or not nid_b or nid_a == nid_b:
        return 0.0
    moats = getattr(pcb_data, '_pairwise_clearances', None)
    if not moats:
        return 0.0
    _typed = (type_a is not None and type_b is not None)
    best = 0.0
    for m in moats:
        if layer is not None and layer not in m['layers']:
            continue
        ga, gb = m['group_a'], m['group_b']
        tp = m.get('type_pairs')
        matched = False
        if nid_a in ga and nid_b in gb:
            if tp is None or not _typed or (type_a, type_b) in tp:
                matched = True
        if not matched and nid_a in gb and nid_b in ga:
            if tp is None or not _typed or (type_b, type_a) in tp:
                matched = True
        if matched:
            c = m['clearance']
            if c > best:
                best = c
    return best


def _other_requirements(pcb_data, net_ids: Iterable[int],
                        base_clearance: float,
                        layers: Iterable[str]) -> List[Tuple[FrozenSet[int], float, FrozenSet[str]]]:
    """Return list of (other_nids, req_clearance, active_layers) for net_ids."""
    moats = getattr(pcb_data, '_pairwise_clearances', None)
    if not moats:
        return []
    nset = {nid for nid in net_ids if nid}
    if not nset:
        return []
    layer_set = frozenset(layers)
    # Merge requirements by (other_group, active_layers) keeping max clearance.
    by_key: Dict[Tuple[FrozenSet[int], FrozenSet[str]], float] = {}
    for m in moats:
        req = m['clearance']
        if req <= base_clearance + 1e-6:
            continue
        active_layers = m['layers'] & layer_set
        if not active_layers:
            continue
        ga, gb = m['group_a'], m['group_b']
        others: Set[int] = set()
        if nset & ga:
            others |= (gb - nset)
        if nset & gb:
            others |= (ga - nset)
        if not others:
            continue
        key = (frozenset(others), active_layers)
        if req > by_key.get(key, 0.0):
            by_key[key] = req
    return [(k[0], v, k[1]) for k, v in by_key.items()]


def _disk_offsets(radius_cells: int) -> Tuple[np.ndarray, np.ndarray]:
    if radius_cells <= 0:
        return np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)
    r = int(radius_cells)
    g = np.arange(-r, r + 1, dtype=np.int32)
    dx, dy = np.meshgrid(g, g, indexing='xy')
    mask = (dx * dx + dy * dy) <= (r * r)
    return dx[mask].astype(np.int32), dy[mask].astype(np.int32)


def _shell_of_mask(mask2d: np.ndarray, wall_cells: int = 4) -> np.ndarray:
    """Keep only the boundary shell (depth `wall_cells`) of a 2D boolean mask.

    Any 8-connected A* path starting outside the blocked region cannot cross a
    wall of thickness >= 2 cells, so keeping a 4-cell shell reduces stamped cell
    counts by 10-30x on large isolation moats while remaining 100% impenetrable.
    For small regions (<= 40_000 True cells), keep the full mask as-is.
    """
    if int(mask2d.sum()) <= 40_000:
        return mask2d
    # Erode by `wall_cells` using fast 1D separable sliding-AND along rows then cols
    # (no scipy dependency in hot loop; exact Chebyshev erosion of radius wall_cells).
    eroded = mask2d
    for _ in range(wall_cells):
        # 3x3 erosion: cell stays True iff it and all 8 neighbors are True
        if eroded.shape[0] < 3 or eroded.shape[1] < 3:
            return mask2d
        h = np.zeros_like(eroded)
        h[:, 1:-1] = eroded[:, :-2] & eroded[:, 1:-1] & eroded[:, 2:]
        v = np.zeros_like(eroded)
        v[1:-1, :] = h[:-2, :] & h[1:-1, :] & h[2:, :]
        eroded = v
        if not eroded.any():
            return mask2d
    return mask2d & (~eroded)


def _pw_clip_encloses(outer, inner) -> bool:
    if outer is None:
        return True
    if inner is None:
        return False
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and outer[2] >= inner[2] and outer[3] >= inner[3])


def _extract_spans_from_masks(t_masks, v_mask, gx0: int, gy0: int, *,
                              tracks: bool, vias: bool,
                              span_memo: Optional[Dict] = None):
    """Convert (t_masks, v_mask) into vertical span arrays (t_spans (N,4), v_spans (M,3))
    using Rust `mask2d_to_vertical_spans_rs`, memoizing per unchanged mask object id so
    when a segment lands on one layer, the other layers reuse their spans in O(1)."""
    try:
        from grid_router import mask2d_to_vertical_spans_rs as _m2s
    except Exception:
        return None, None
    t_parts = []
    if tracks:
        for li, m2d in t_masks.items():
            if m2d is None:
                continue
            sp = None
            if span_memo is not None:
                mk = ('t', id(m2d), gx0, gy0, li)
                hit = span_memo.get(mk)
                if hit is not None and hit[0] is m2d:
                    sp = hit[1]
            if sp is None:
                sp = _m2s(np.ascontiguousarray(m2d, dtype=bool), int(gx0), int(gy0), int(li), 5)
                if span_memo is not None:
                    if len(span_memo) > 256:
                        span_memo.clear()
                    span_memo[('t', id(m2d), gx0, gy0, li)] = (m2d, sp)
            if len(sp):
                t_parts.append(sp)
    t_sp = (np.vstack(t_parts) if len(t_parts) > 1
            else (t_parts[0] if t_parts else np.empty((0, 4), dtype=np.int32)))
    if vias and v_mask is not None:
        v_sp = None
        if span_memo is not None:
            mk = ('v', id(v_mask), gx0, gy0)
            hit = span_memo.get(mk)
            if hit is not None and hit[0] is v_mask:
                v_sp = hit[1]
        if v_sp is None:
            v_sp = _m2s(np.ascontiguousarray(v_mask, dtype=bool), int(gx0), int(gy0), -1, 0)
            if span_memo is not None:
                if len(span_memo) > 256:
                    span_memo.clear()
                span_memo[('v', id(v_mask), gx0, gy0)] = (v_mask, v_sp)
    else:
        v_sp = np.empty((0, 3), dtype=np.int32)
    return t_sp, v_sp


def _extract_cells_from_masks(t_masks, v_mask, gx0: int, gy0: int, *,
                              tracks: bool, vias: bool):
    t_parts = []
    if tracks:
        for li, m2d in t_masks.items():
            if m2d is None or not m2d.any():
                continue
            sh = _shell_of_mask(m2d, wall_cells=5)
            ry, rx = np.nonzero(sh)
            pts = np.empty((len(rx), 3), dtype=np.int32)
            pts[:, 0] = rx.astype(np.int32) + gx0
            pts[:, 1] = ry.astype(np.int32) + gy0
            pts[:, 2] = li
            t_parts.append(pts)
    t_arr = np.vstack(t_parts) if t_parts else np.empty((0, 3), dtype=np.int32)
    if vias and v_mask is not None and v_mask.any():
        ry, rx = np.nonzero(v_mask)
        v_arr = np.empty((len(rx), 2), dtype=np.int32)
        v_arr[:, 0] = rx.astype(np.int32) + gx0
        v_arr[:, 1] = ry.astype(np.int32) + gy0
    else:
        v_arr = np.empty((0, 2), dtype=np.int32)
    return t_arr, v_arr


def _crop_masks_to_clip(gx0: int, gy0: int, nx: int, ny: int,
                        t_masks: Dict[int, np.ndarray], v_mask: Optional[np.ndarray],
                        clip, coord):
    """Crop cached whole-board 2D masks to a rescue sub-window `clip`."""
    cgx0, cgy0 = coord.to_grid(clip[0], clip[1])
    cgx1, cgy1 = coord.to_grid(clip[2], clip[3])
    ix0 = max(gx0, cgx0)
    iy0 = max(gy0, cgy0)
    ix1 = min(gx0 + nx - 1, cgx1)
    iy1 = min(gy0 + ny - 1, cgy1)
    if ix0 > ix1 or iy0 > iy1:
        return ix0, iy0, {}, None
    lx0 = ix0 - gx0; lx1 = ix1 - gx0 + 1
    ly0 = iy0 - gy0; ly1 = iy1 - gy0 + 1
    sub_t = {li: m2d[ly0:ly1, lx0:lx1] for li, m2d in t_masks.items()}
    sub_v = v_mask[ly0:ly1, lx0:lx1] if v_mask is not None else None
    return ix0, iy0, sub_t, sub_v


def _zone_geom_sig(z):
    poly = getattr(z, 'polygon', None) or ()
    return (
        getattr(z, 'net_id', None),
        getattr(z, 'layer', ''),
        tuple(getattr(z, 'layers', None) or ()),
        tuple((q[0], q[1]) for q in poly),
        tuple(tuple((q[0], q[1]) for q in h) for h in (getattr(z, 'holes', None) or ())),
    )


def _get_domain_static_geom(pcb_data, other_nids: FrozenSet[int],
                            active_layers: FrozenSet[str],
                            all_layers: Tuple[str, ...],
                            layer_map: Dict[str, int],
                            active_idxs: List[int],
                            vias: bool):
    """Precompute static (pads_with_bbox, zones_with_bbox) once per domain on pcb_data
    so local rescue windows can bbox-filter in microseconds without rescanning all pads/zones."""
    from kicad_parser import pad_is_plated_through
    zones_all = getattr(pcb_data, 'zones', None) or ()
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    # Exact pad + zone geometry signature so shallow-copied local windows or
    # relocated/edited pads never collide with parent static geometry caches.
    try:
        from grid_router import fast_domain_pad_digest as _fdpd
    except Exception:
        _fdpd = None
    _pd = _fdpd(pads_by_net, other_nids) if _fdpd is not None else None
    if _pd is not None:
        pad_sig = _pd
    else:
        pad_sig = tuple(
            (nid, tuple(
                (pad.global_x, pad.global_y, pad.size_x, pad.size_y,
                 getattr(pad, 'drill', 0.0), getattr(pad, 'pad_type', ''), tuple(pad.layers or ()))
                for pad in pads_by_net.get(nid, ())
            ))
            for nid in sorted(other_nids)
            if pads_by_net.get(nid)
        )
    zone_sig = tuple(
        _zone_geom_sig(z)
        for z in zones_all
        if getattr(z, 'net_id', None) in other_nids
    )
    gcache: Dict = pcb_data.__dict__.setdefault('_pairwise_static_geom', {})
    gkey = (other_nids, active_layers, all_layers, vias, id(pads_by_net), pad_sig, zone_sig)
    hit = gcache.get(gkey)
    if hit is not None:
        return hit
    o_pads = []
    for nid in other_nids:
        for pad in pads_by_net.get(nid, ()):
            if getattr(pad, 'pad_type', '') == 'np_thru_hole':
                continue
            pr = max(pad.size_x or 0.0, pad.size_y or 0.0) * 0.5
            is_th = pad_is_plated_through(pad)
            if is_th:
                p_idxs = tuple(active_idxs)
            else:
                p_idxs = tuple(layer_map[l] for l in (pad.layers or ())
                               if l in layer_map and l in active_layers)
                if not p_idxs and any(l == '*.Cu' for l in (pad.layers or ())):
                    p_idxs = tuple(active_idxs)
            if p_idxs or is_th:
                o_pads.append((pad.global_x, pad.global_y, pr, p_idxs, is_th))
    o_zones = []
    for z in zones_all:
        if getattr(z, 'net_id', None) not in other_nids:
            continue
        poly = getattr(z, 'polygon', None) or ()
        if len(poly) < 3:
            continue
        zlayer = getattr(z, 'layer', '')
        z_layers = [zlayer] if zlayer else list(getattr(z, 'layers', None) or ())
        z_on_rule = any(zl in active_layers or zl == '*.Cu' for zl in z_layers)
        z_track_idxs = tuple(layer_map[zl] for zl in z_layers if zl in layer_map and zl in active_layers)
        if z_track_idxs or (vias and z_on_rule):
            pxs = [pt[0] for pt in poly]
            pys = [pt[1] for pt in poly]
            o_zones.append((poly, z_track_idxs, z_on_rule, min(pxs), min(pys), max(pxs), max(pys)))
    res = (tuple(o_pads), tuple(o_zones))
    if len(gcache) >= 32:
        gcache.clear()
    gcache[gkey] = res
    return res


def _is_full_board_clip(pcb_data, clip) -> bool:
    if getattr(pcb_data, '_parent_pcb_data', None) is not None:
        return False
    if clip is None:
        return True
    # Record the largest clip area ever seen on this pcb_data as the full board;
    # small local rescue windows (< 50% of max area) never pollute whole-board caches.
    area = max(0.0, (clip[2] - clip[0])) * max(0.0, (clip[3] - clip[1]))
    best = getattr(pcb_data, '_pairwise_max_clip_area', 0.0)
    if area >= best * 0.5:
        if area > best:
            try:
                pcb_data._pairwise_max_clip_area = area
            except Exception:
                pass
        return True
    return False


def _rasterize_domain_masks(
    pcb_data, other_nids: FrozenSet[int], req_clr: float,
    active_layers: FrozenSet[str], config,
    all_layers: List[str],
    *, tracks: bool = True, vias: bool = True,
    extra_clearance: float = 0.0,
    sig=None,
):
    from routing_config import GridCoord
    from routing_utils import build_layer_map
    from obstacle_map import _rasterize_polygon_box, _box_masked_cells, GRID_TIE_EPS

    coord = GridCoord(config.grid_step)
    step = config.grid_step
    layer_map = build_layer_map(all_layers)
    active_idxs = [layer_map[l] for l in all_layers if l in active_layers]
    if not active_idxs:
        return 0, 0, {}, None

    clip = getattr(pcb_data.board_info, 'board_bounds', None)
    t_half = config.track_width / 2.0 + extra_clearance
    v_half = config.via_size / 2.0 + extra_clearance
    t_clear = req_clr + t_half
    v_clear = req_clr + v_half
    max_r = max(t_clear, v_clear) + step

    all_layers_t = tuple(all_layers)
    geom_base = (other_nids, round(req_clr, 5), active_layers, all_layers_t,
                 config.grid_step, config.track_width, config.via_size,
                 round(extra_clearance, 5), tracks, vias)
    dyn_cache: Dict = pcb_data.__dict__.setdefault('_pairwise_dyn_masks', {})

    _coarse_empty_t = set()
    _coarse_empty_v = False
    # Fast path 1: sub-window crop from an already-computed wider dynamic mask
    # (checks own cache first, then parent board's read-only cache for local rescue windows).
    if clip is not None and sig is not None:
        _gb_n = len(geom_base)
        for dk, dv in dyn_cache.items():
            if dk[:_gb_n] == geom_base and dv[0] == sig and _pw_clip_encloses(dk[_gb_n], clip):
                _, d_gx0, d_gy0, d_nx, d_ny, _, _, _, _, d_tm, d_vm, _, _ = dv
                return _crop_masks_to_clip(d_gx0, d_gy0, d_nx, d_ny, d_tm, d_vm, clip, coord)
        _parent_pw = getattr(pcb_data, '_parent_pcb_data', None)
        _loc_segs = getattr(pcb_data, 'segments', None)
        _loc_vias = getattr(pcb_data, 'vias', None)
        _parent_ok = (
            _parent_pw is not None
            and getattr(_parent_pw, '_pairwise_clearances', None) is getattr(pcb_data, '_pairwise_clearances', None)
            and id(_loc_segs) == getattr(pcb_data, '_window_seg_list_id', None)
            and id(_loc_vias) == getattr(pcb_data, '_window_via_list_id', None)
            and len(_loc_segs or ()) == getattr(pcb_data, '_window_orig_seg_len', -1)
            and len(_loc_vias or ()) == getattr(pcb_data, '_window_orig_via_len', -1)
            and tuple(id(s) for s in (_loc_segs or ())) == getattr(pcb_data, '_window_seg_ids', None)
            and tuple(id(v) for v in (_loc_vias or ())) == getattr(pcb_data, '_window_via_ids', None)
            and id(getattr(pcb_data, 'pads_by_net', None)) == getattr(pcb_data, '_window_pads_net_id', None)
            and id(getattr(pcb_data, 'zones', None)) == getattr(pcb_data, '_window_zones_id', None)
            and getattr(pcb_data, '_window_parent_epoch', None) == getattr(_parent_pw, '_copper_epoch', 0)
            and getattr(pcb_data, '_copper_epoch', 0) == getattr(_parent_pw, '_copper_epoch', 0)
        )
        _coarse_empty_t = set()
        _coarse_empty_v = False
        if _parent_ok:
            _p_dyn = _parent_pw.__dict__.get('_pairwise_dyn_masks')
            if _p_dyn:
                _p_sig = None
                for dk, dv in _p_dyn.items():
                    if dk[:_gb_n] == geom_base and _pw_clip_encloses(dk[_gb_n], clip):
                        if _p_sig is None:
                            _p_sig = _domain_copper_sig(_parent_pw, other_nids)
                        if dv[0] == _p_sig:
                            _, d_gx0, d_gy0, d_nx, d_ny, _, _, _, _, d_tm, d_vm, _, _ = dv
                            return _crop_masks_to_clip(d_gx0, d_gy0, d_nx, d_ny, d_tm, d_vm, clip, coord)
                # Fast path 1b (100% exact): for a finer grid_step local window
                # (e.g. 0.025mm rescue), check parent's coarser (e.g. 0.1mm)
                # dynamic mask over [clip - 2*coarse_step, clip + 2*coarse_step].
                # When min(t_clear, v_clear) >= 1.5 * coarse_step, any fine cell
                # inside clip within halo radius R of copper forces at least one
                # coarse cell within 2*coarse_step of clip to be True; therefore
                # an all-False coarse crop proves that layer is 100% empty on clip!
                for dk, dv in _p_dyn.items():
                    c_step = dk[4]
                    if not (c_step > step and min(t_clear, v_clear) >= 1.5 * c_step):
                        continue
                    if (dk[0] == geom_base[0] and dk[1] == geom_base[1]
                            and dk[2] == geom_base[2] and dk[3] == geom_base[3]
                            and dk[5] == geom_base[5] and dk[6] == geom_base[6]
                            and dk[7] == geom_base[7] and dk[8] == geom_base[8]
                            and dk[9] == geom_base[9]):
                        pad_c = 2.0 * c_step
                        exp_clip = (clip[0] - pad_c, clip[1] - pad_c, clip[2] + pad_c, clip[3] + pad_c)
                        if not _pw_clip_encloses(dk[_gb_n], exp_clip):
                            continue
                        if _p_sig is None:
                            _p_sig = _domain_copper_sig(_parent_pw, other_nids)
                        if dv[0] != _p_sig:
                            continue
                        _, d_gx0, d_gy0, d_nx, d_ny, _, _, _, _, d_tm, d_vm, _, _ = dv
                        c_coord = GridCoord(c_step)
                        cgx0, cgy0 = c_coord.to_grid(exp_clip[0], exp_clip[1])
                        cgx1, cgy1 = c_coord.to_grid(exp_clip[2], exp_clip[3])
                        rx0 = max(0, cgx0 - d_gx0)
                        ry0 = max(0, cgy0 - d_gy0)
                        rx1 = min(d_nx, cgx1 - d_gx0 + 1)
                        ry1 = min(d_ny, cgy1 - d_gy0 + 1)
                        if rx0 < rx1 and ry0 < ry1:
                            if tracks:
                                for li in active_idxs:
                                    cm = d_tm.get(li)
                                    if cm is None or not cm[ry0:ry1, rx0:rx1].any():
                                        _coarse_empty_t.add(li)
                            if vias and (d_vm is None or not d_vm[ry0:ry1, rx0:rx1].any()):
                                _coarse_empty_v = True
                            if ((not tracks or len(_coarse_empty_t) == len(active_idxs))
                                    and (not vias or _coarse_empty_v)):
                                return 0, 0, {}, None
                        break

    is_wide = _is_full_board_clip(pcb_data, clip)

    # Local rescue window fast path: bbox-filter ALL geometry to clip + max_r
    # BEFORE touching static_cache or dyn_cache (never evicts whole-board caches!).
    if not is_wide and clip is not None:
        cx0, cy0, cx1, cy1 = clip
        all_pads, all_zones = _get_domain_static_geom(
            pcb_data, other_nids, active_layers, all_layers_t, layer_map, active_idxs, vias)
        o_pads = [p for p in all_pads
                  if (p[0] + p[2] + max_r >= cx0 and p[0] - p[2] - max_r <= cx1
                      and p[1] + p[2] + max_r >= cy0 and p[1] - p[2] - max_r <= cy1)]
        o_zones = [(z[0], z[1], z[2]) for z in all_zones
                   if (z[5] + max_r >= cx0 and z[3] - max_r <= cx1
                       and z[6] + max_r >= cy0 and z[4] - max_r <= cy1)]
        o_segs = []
        for s in (getattr(pcb_data, 'segments', None) or ()):
            if s.net_id not in other_nids or s.layer not in active_layers:
                continue
            sw = (s.width or 0.0) * 0.5
            rm = sw + max_r
            sx0, sx1 = (s.start_x, s.end_x) if s.start_x <= s.end_x else (s.end_x, s.start_x)
            if sx1 + rm < cx0 or sx0 - rm > cx1:
                continue
            sy0, sy1 = (s.start_y, s.end_y) if s.start_y <= s.end_y else (s.end_y, s.start_y)
            if sy1 + rm < cy0 or sy0 - rm > cy1:
                continue
            o_segs.append((s.start_x, s.start_y, s.end_x, s.end_y, sw, layer_map.get(s.layer)))
        o_vias = []
        for v in (getattr(pcb_data, 'vias', None) or ()):
            if v.net_id not in other_nids:
                continue
            vr = (v.size or 0.0) * 0.5
            rm = vr + max_r
            if v.x + rm < cx0 or v.x - rm > cx1 or v.y + rm < cy0 or v.y - rm > cy1:
                continue
            o_vias.append((v.x, v.y, vr))
        if not (o_pads or o_zones or o_segs or o_vias):
            return 0, 0, {}, None
        gx0, gy0 = coord.to_grid(cx0, cy0)
        gx1, gy1 = coord.to_grid(cx1, cy1)
        nx = gx1 - gx0 + 1
        ny = gy1 - gy0 + 1
        if nx <= 0 or ny <= 0:
            return 0, 0, {}, None
        try:
            from grid_router import paint_domain_halo_rs as _paint_halo_rs
        except Exception:
            _paint_halo_rs = None
        bx0, by0, bx1, by1 = float(cx0), float(cy0), float(cx1), float(cy1)
        if _paint_halo_rs is not None:
            t_circles = {li: [] for li in active_idxs} if tracks else {}
            t_capsules = {li: [] for li in active_idxs} if tracks else {}
            v_circles = []
            v_capsules = []
            for px, py, pr, p_idxs, is_th in o_pads:
                if tracks and p_idxs:
                    tr = pr + t_clear
                    for li in p_idxs:
                        t_circles[li].append((px, py, tr))
                if vias and (is_th or p_idxs):
                    v_circles.append((px, py, pr + v_clear))
            for x1, y1, x2, y2, sw, li in o_segs:
                if tracks and li is not None:
                    t_capsules[li].append((x1, y1, x2, y2, sw + t_clear))
                if vias:
                    v_capsules.append((x1, y1, x2, y2, sw + v_clear))
            for vx, vy, vr in o_vias:
                if tracks:
                    tr = vr + t_clear
                    for li in active_idxs:
                        t_circles[li].append((vx, vy, tr))
                if vias:
                    v_circles.append((vx, vy, vr + v_clear))
            t_masks = {}
            if tracks:
                for li in active_idxs:
                    if li in _coarse_empty_t:
                        t_masks[li] = np.zeros((ny, nx), dtype=bool)
                    elif t_circles[li] or t_capsules[li]:
                        t_masks[li] = _paint_halo_rs(
                            ny, nx, gx0, gy0, bx0, by0, bx1, by1, step,
                            t_circles[li], t_capsules[li])
                    else:
                        t_masks[li] = np.zeros((ny, nx), dtype=bool)
            if vias:
                if _coarse_empty_v:
                    v_mask = np.zeros((ny, nx), dtype=bool)
                elif v_circles or v_capsules:
                    v_mask = _paint_halo_rs(
                        ny, nx, gx0, gy0, bx0, by0, bx1, by1, step,
                        v_circles, v_capsules)
                else:
                    v_mask = np.zeros((ny, nx), dtype=bool)
            else:
                v_mask = None
            if o_zones:
                try:
                    from grid_router import rasterize_polygon_clear_masks_rs as _rpcm_rs
                except ImportError:
                    _rpcm_rs = None
                _t_full = {li: bool(t_masks[li].all()) for li in active_idxs} if tracks else {}
                _v_full = bool(v_mask.all()) if vias else True
                for poly, z_track_idxs, z_on_rule in o_zones:
                    need_t = [li for li in z_track_idxs if not _t_full.get(li, True)] if (tracks and z_track_idxs) else []
                    need_v = bool(vias and z_on_rule and not _v_full)
                    if not need_t and not need_v:
                        continue
                    if _rpcm_rs is not None:
                        try:
                            _rr = _rpcm_rs(
                                poly, step, t_clear, v_clear, GRID_TIE_EPS,
                                bool(need_t), bool(need_v), (bx0, by0, bx1, by1),
                            )
                        except ValueError:
                            _rr = False
                    else:
                        _rr = False
                    if _rr is not False:
                        if _rr is None:
                            continue
                        zgx, zgy, zm_t_full, zm_v_full = _rr
                        _ref_m = zm_t_full if zm_t_full is not None else zm_v_full
                        if _ref_m is None:
                            continue
                        zny, znx = _ref_m.shape
                        dx0 = max(0, zgx - gx0)
                        dy0 = max(0, zgy - gy0)
                        dx1 = min(nx, zgx + znx - gx0)
                        dy1 = min(ny, zgy + zny - gy0)
                        if dx0 >= dx1 or dy0 >= dy1:
                            continue
                        sx0 = dx0 + gx0 - zgx
                        sy0 = dy0 + gy0 - zgy
                        sx1 = sx0 + (dx1 - dx0)
                        sy1 = sy0 + (dy1 - dy0)
                        if need_t and zm_t_full is not None:
                            zm_t2 = zm_t_full[sy0:sy1, sx0:sx1]
                            if zm_t2.any():
                                for li in need_t:
                                    t_masks[li][dy0:dy1, dx0:dx1] |= zm_t2
                                    if t_masks[li].all():
                                        _t_full[li] = True
                        if need_v and zm_v_full is not None:
                            zm_v2 = zm_v_full[sy0:sy1, sx0:sx1]
                            if zm_v2.any():
                                v_mask[dy0:dy1, dx0:dx1] |= zm_v2
                                if v_mask.all():
                                    _v_full = True
                        continue
                    margin = max(t_clear if need_t else 0.0, v_clear if need_v else 0.0) + step
                    zgx, zgy, znx, zny, z_in, z_ed = _rasterize_polygon_box(
                        poly, coord, margin, clip_bounds=(bx0, by0, bx1, by1))
                    if z_in is None:
                        continue
                    dx0 = max(0, zgx - gx0)
                    dy0 = max(0, zgy - gy0)
                    dx1 = min(nx, zgx + znx - gx0)
                    dy1 = min(ny, zgy + zny - gy0)
                    if dx0 >= dx1 or dy0 >= dy1:
                        continue
                    sx0 = dx0 + gx0 - zgx
                    sy0 = dy0 + gy0 - zgy
                    sx1 = sx0 + (dx1 - dx0)
                    sy1 = sy0 + (dy1 - dy0)
                    if need_t:
                        zm_t2 = (z_in | (z_ed < t_clear - GRID_TIE_EPS)).reshape((zny, znx))[sy0:sy1, sx0:sx1]
                        if zm_t2.any():
                            for li in need_t:
                                t_masks[li][dy0:dy1, dx0:dx1] |= zm_t2
                                if t_masks[li].all():
                                    _t_full[li] = True
                    if need_v:
                        zm_v2 = (z_in | (z_ed < v_clear - GRID_TIE_EPS)).reshape((zny, znx))[sy0:sy1, sx0:sx1]
                        if zm_v2.any():
                            v_mask[dy0:dy1, dx0:dx1] |= zm_v2
                            if v_mask.all():
                                _v_full = True
            return gx0, gy0, t_masks, v_mask

    # Whole-board incremental path
    o_segs = []
    for s in (getattr(pcb_data, 'segments', None) or ()):
        if s.net_id not in other_nids or s.layer not in active_layers:
            continue
        li = layer_map.get(s.layer)
        o_segs.append((s.start_x, s.start_y, s.end_x, s.end_y, (s.width or 0.0) * 0.5, li))

    o_vias = []
    for v in (getattr(pcb_data, 'vias', None) or ()):
        if v.net_id not in other_nids:
            continue
        o_vias.append((v.x, v.y, (v.size or 0.0) * 0.5))

    try:
        from grid_router import (
            paint_domain_halo_rs as _paint_halo_rs,
            paint_domain_halo_or_rs as _paint_halo_or_rs,
        )
    except Exception:
        _paint_halo_rs = None
        _paint_halo_or_rs = None

    fixed_canvas = None
    if clip is not None:
        cgx0, cgy0 = coord.to_grid(clip[0], clip[1])
        cgx1, cgy1 = coord.to_grid(clip[2], clip[3])
        cnx = cgx1 - cgx0 + 1
        cny = cgy1 - cgy0 + 1
        if cnx > 0 and cny > 0 and (cnx * cny) <= 4_000_000:
            fixed_canvas = (cgx0, cgy0, cnx, cny, float(clip[0]), float(clip[1]), float(clip[2]), float(clip[3]))

    pads_by_net_w = getattr(pcb_data, 'pads_by_net', None) or {}
    zones_all_w = getattr(pcb_data, 'zones', None) or ()
    w_pad_sig = tuple(
        (nid, tuple(
            (pad.global_x, pad.global_y, pad.size_x, pad.size_y,
             getattr(pad, 'drill', 0.0), getattr(pad, 'pad_type', ''), tuple(pad.layers or ()))
            for pad in pads_by_net_w.get(nid, ())
        ))
        for nid in sorted(other_nids)
        if pads_by_net_w.get(nid)
    )
    w_zone_sig = tuple(
        _zone_geom_sig(z)
        for z in zones_all_w
        if getattr(z, 'net_id', None) in other_nids
    )
    dyn_key = geom_base + (clip, w_pad_sig, w_zone_sig)
    prev_dyn = dyn_cache.get(dyn_key)
    cur_segs_set = None
    cur_vias_set = None
    if (fixed_canvas is not None and prev_dyn is not None and _paint_halo_or_rs is not None):
        (_, p_gx0, p_gy0, p_nx, p_ny, p_bx0, p_by0, p_bx1, p_by1,
         p_tm, p_vm, p_segs, p_vias) = prev_dyn
        # Fast path A: pure tail append (O(N) list slice)
        delta_segs = delta_vias = None
        if (len(o_segs) >= len(p_segs) and len(o_vias) >= len(p_vias)
                and o_segs[:len(p_segs)] == p_segs
                and o_vias[:len(p_vias)] == p_vias):
            delta_segs = o_segs[len(p_segs):]
            delta_vias = o_vias[len(p_vias):]
        else:
            # Fast path B: order-independent superset check (survives segment reorders / swaps!)
            cur_segs_set = frozenset(o_segs)
            cur_vias_set = frozenset(o_vias)
            if cur_segs_set.issuperset(p_segs) and cur_vias_set.issuperset(p_vias):
                p_ss = frozenset(p_segs)
                p_vs = frozenset(p_vias)
                delta_segs = [x for x in o_segs if x not in p_ss]
                delta_vias = [x for x in o_vias if x not in p_vs]
        if delta_segs is not None:
            if not delta_segs and not delta_vias:
                if sig is not None and prev_dyn[0] != sig:
                    dyn_cache[dyn_key] = (sig,) + prev_dyn[1:]
                return p_gx0, p_gy0, p_tm, p_vm
            dt_circles = {li: [] for li in active_idxs} if tracks else {}
            dt_capsules = {li: [] for li in active_idxs} if tracks else {}
            dv_circles = []
            dv_capsules = []
            for x1, y1, x2, y2, sw, li in delta_segs:
                if tracks and li is not None:
                    dt_capsules[li].append((x1, y1, x2, y2, sw + t_clear))
                if vias:
                    dv_capsules.append((x1, y1, x2, y2, sw + v_clear))
            for vx, vy, vr in delta_vias:
                if tracks:
                    tr = vr + t_clear
                    for li in active_idxs:
                        dt_circles[li].append((vx, vy, tr))
                if vias:
                    dv_circles.append((vx, vy, vr + v_clear))
            new_tm = {}
            if tracks:
                for li in active_idxs:
                    if dt_circles[li] or dt_capsules[li]:
                        new_tm[li] = _paint_halo_or_rs(
                            p_tm[li], p_gx0, p_gy0, p_bx0, p_by0, p_bx1, p_by1, step,
                            dt_circles[li], dt_capsules[li])
                    else:
                        new_tm[li] = p_tm[li]
            if vias:
                if dv_circles or dv_capsules:
                    new_vm = _paint_halo_or_rs(
                        p_vm, p_gx0, p_gy0, p_bx0, p_by0, p_bx1, p_by1, step,
                        dv_circles, dv_capsules)
                else:
                    new_vm = p_vm
            else:
                new_vm = None
            dyn_cache[dyn_key] = (
                sig, p_gx0, p_gy0, p_nx, p_ny, p_bx0, p_by0, p_bx1, p_by1,
                new_tm, new_vm, list(o_segs), list(o_vias),
            )
            return p_gx0, p_gy0, new_tm, new_vm

    if fixed_canvas is not None and _paint_halo_rs is not None and _paint_halo_or_rs is not None:
        gx0, gy0, nx, ny, bx0, by0, bx1, by1 = fixed_canvas
        static_cache: Dict = pcb_data.__dict__.setdefault('_pairwise_static_masks', {})
        s_key = geom_base + (clip, w_pad_sig, w_zone_sig)
        s_hit = static_cache.get(s_key)
        if s_hit is None:
            all_pads, all_zones = _get_domain_static_geom(
                pcb_data, other_nids, active_layers, all_layers_t, layer_map, active_idxs, vias)
            st_circles = {li: [] for li in active_idxs} if tracks else {}
            sv_circles = []
            for px, py, pr, p_idxs, is_th in all_pads:
                if tracks and p_idxs:
                    tr = pr + t_clear
                    for li in p_idxs:
                        st_circles[li].append((px, py, tr))
                if vias and (is_th or p_idxs):
                    sv_circles.append((px, py, pr + v_clear))
            s_tm = {}
            if tracks:
                for li in active_idxs:
                    if st_circles[li]:
                        s_tm[li] = _paint_halo_rs(
                            ny, nx, gx0, gy0, bx0, by0, bx1, by1, step,
                            st_circles[li], [])
                    else:
                        s_tm[li] = np.zeros((ny, nx), dtype=bool)
            if vias:
                if sv_circles:
                    s_vm = _paint_halo_rs(
                        ny, nx, gx0, gy0, bx0, by0, bx1, by1, step,
                        sv_circles, [])
                else:
                    s_vm = np.zeros((ny, nx), dtype=bool)
            else:
                s_vm = None
            if all_zones:
                try:
                    from grid_router import rasterize_polygon_clear_masks_rs as _rpcm_rs
                except ImportError:
                    _rpcm_rs = None
            else:
                _rpcm_rs = None
            for poly, z_track_idxs, z_on_rule, _, _, _, _ in all_zones:
                _nt = bool(tracks and z_track_idxs)
                _nv = bool(vias and z_on_rule)
                if not _nt and not _nv:
                    continue
                if _rpcm_rs is not None:
                    try:
                        _rr = _rpcm_rs(
                            poly, step, t_clear, v_clear, GRID_TIE_EPS,
                            _nt, _nv, (bx0, by0, bx1, by1),
                        )
                    except ValueError:
                        _rr = False
                else:
                    _rr = False
                if _rr is not False:
                    if _rr is None:
                        continue
                    zgx, zgy, zm_t_full, zm_v_full = _rr
                    _ref_m = zm_t_full if zm_t_full is not None else zm_v_full
                    if _ref_m is None:
                        continue
                    zny, znx = _ref_m.shape
                    dx0 = max(0, zgx - gx0)
                    dy0 = max(0, zgy - gy0)
                    dx1 = min(nx, zgx + znx - gx0)
                    dy1 = min(ny, zgy + zny - gy0)
                    if dx0 >= dx1 or dy0 >= dy1:
                        continue
                    sx0 = dx0 + gx0 - zgx
                    sy0 = dy0 + gy0 - zgy
                    sx1 = sx0 + (dx1 - dx0)
                    sy1 = sy0 + (dy1 - dy0)
                    if _nt and zm_t_full is not None:
                        zm_t2 = zm_t_full[sy0:sy1, sx0:sx1]
                        if zm_t2.any():
                            for li in z_track_idxs:
                                s_tm[li][dy0:dy1, dx0:dx1] |= zm_t2
                    if _nv and zm_v_full is not None:
                        zm_v2 = zm_v_full[sy0:sy1, sx0:sx1]
                        if zm_v2.any():
                            s_vm[dy0:dy1, dx0:dx1] |= zm_v2
                    continue
                margin = max(t_clear, v_clear) + step
                zgx, zgy, znx, zny, z_in, z_ed = _rasterize_polygon_box(
                    poly, coord, margin, clip_bounds=(bx0, by0, bx1, by1))
                if z_in is None:
                    continue
                if tracks and z_track_idxs:
                    zm_t = z_in | (z_ed < t_clear - GRID_TIE_EPS)
                    if zm_t.any():
                        zx, zy = _box_masked_cells(zgx, zgy, znx, zm_t)
                        lx = zx - gx0; ly = zy - gy0
                        sel = (lx >= 0) & (lx < nx) & (ly >= 0) & (ly < ny)
                        lx, ly = lx[sel], ly[sel]
                        for li in z_track_idxs:
                            s_tm[li][ly, lx] = True
                if vias and z_on_rule:
                    zm_v = z_in | (z_ed < v_clear - GRID_TIE_EPS)
                    if zm_v.any():
                        zx, zy = _box_masked_cells(zgx, zgy, znx, zm_v)
                        lx = zx - gx0; ly = zy - gy0
                        sel = (lx >= 0) & (lx < nx) & (ly >= 0) & (ly < ny)
                        s_vm[ly[sel], lx[sel]] = True
            if len(static_cache) >= 32:
                static_cache.clear()
            s_hit = (s_tm, s_vm)
            static_cache[s_key] = s_hit

        s_tm, s_vm = s_hit
        # Stable-copper sub-base: cache a baked mask of segments/vias that stay
        # present across rips (re-baked ONLY when a previously-baked item is ripped,
        # which happens just a handful of times per run). Subsequent rips of active
        # nets then paint only the small volatile delta (~50 segs) instead of ~3,500!
        if cur_segs_set is None:
            cur_segs_set = frozenset(o_segs)
            cur_vias_set = frozenset(o_vias)
        bake_cache: Dict = pcb_data.__dict__.setdefault('_pairwise_baked_masks', {})
        b_hit = bake_cache.get(s_key)
        base_tm, base_vm = s_tm, s_vm
        paint_segs = o_segs
        paint_vias = o_vias
        if b_hit is not None:
            b_segs_set, b_vias_set, b_tm, b_vm = b_hit
            if cur_segs_set.issuperset(b_segs_set) and cur_vias_set.issuperset(b_vias_set):
                base_tm, base_vm = b_tm, b_vm
                paint_segs = [x for x in o_segs if x not in b_segs_set]
                paint_vias = [x for x in o_vias if x not in b_vias_set]
            else:
                # Re-bake the surviving intersection once so future rips hit immediately
                surv_s = b_segs_set & cur_segs_set
                surv_v = b_vias_set & cur_vias_set
                if len(surv_s) >= 200:
                    bt_c = {li: [] for li in active_idxs} if tracks else {}
                    bt_p = {li: [] for li in active_idxs} if tracks else {}
                    bv_c, bv_p = [], []
                    for x1, y1, x2, y2, sw, li in surv_s:
                        if tracks and li is not None:
                            bt_p[li].append((x1, y1, x2, y2, sw + t_clear))
                        if vias:
                            bv_p.append((x1, y1, x2, y2, sw + v_clear))
                    for vx, vy, vr in surv_v:
                        if tracks:
                            tr = vr + t_clear
                            for li in active_idxs:
                                bt_c[li].append((vx, vy, tr))
                        if vias:
                            bv_c.append((vx, vy, vr + v_clear))
                    nb_tm = {}
                    if tracks:
                        for li in active_idxs:
                            nb_tm[li] = (_paint_halo_or_rs(s_tm[li], gx0, gy0, bx0, by0, bx1, by1, step, bt_c[li], bt_p[li])
                                         if (bt_c[li] or bt_p[li]) else s_tm[li])
                    nb_vm = None
                    if vias:
                        nb_vm = (_paint_halo_or_rs(s_vm, gx0, gy0, bx0, by0, bx1, by1, step, bv_c, bv_p)
                                 if (bv_c or bv_p) else s_vm)
                    bake_cache[s_key] = (surv_s, surv_v, nb_tm, nb_vm)
                    base_tm, base_vm = nb_tm, nb_vm
                    paint_segs = [x for x in o_segs if x not in surv_s]
                    paint_vias = [x for x in o_vias if x not in surv_v]
                else:
                    bake_cache.pop(s_key, None)

        dt_circles = {li: [] for li in active_idxs} if tracks else {}
        dt_capsules = {li: [] for li in active_idxs} if tracks else {}
        dv_circles = []
        dv_capsules = []
        for x1, y1, x2, y2, sw, li in paint_segs:
            if tracks and li is not None:
                dt_capsules[li].append((x1, y1, x2, y2, sw + t_clear))
            if vias:
                dv_capsules.append((x1, y1, x2, y2, sw + v_clear))
        for vx, vy, vr in paint_vias:
            if tracks:
                tr = vr + t_clear
                for li in active_idxs:
                    dt_circles[li].append((vx, vy, tr))
            if vias:
                dv_circles.append((vx, vy, vr + v_clear))

        t_masks = {}
        if tracks:
            for li in active_idxs:
                if dt_circles[li] or dt_capsules[li]:
                    t_masks[li] = _paint_halo_or_rs(
                        base_tm[li], gx0, gy0, bx0, by0, bx1, by1, step,
                        dt_circles[li], dt_capsules[li])
                else:
                    t_masks[li] = base_tm[li]
        if vias:
            if dv_circles or dv_capsules:
                v_mask = _paint_halo_or_rs(
                    base_vm, gx0, gy0, bx0, by0, bx1, by1, step,
                    dv_circles, dv_capsules)
            else:
                v_mask = base_vm
        else:
            v_mask = None
        # Seed stable-copper bake on first full paint when copper is large
        if b_hit is None and len(cur_segs_set) >= 200:
            if len(bake_cache) >= 16:
                bake_cache.clear()
            bake_cache[s_key] = (cur_segs_set, cur_vias_set, t_masks, v_mask)

        if len(dyn_cache) >= 32:
            dyn_cache.clear()
        dyn_cache[dyn_key] = (
            sig, gx0, gy0, nx, ny, bx0, by0, bx1, by1,
            t_masks, v_mask, list(o_segs), list(o_vias),
        )
        return gx0, gy0, t_masks, v_mask

    # Fallback path (no clip, giant >4M cell canvas, or no Rust kernel)
    all_pads, all_zones = _get_domain_static_geom(
        pcb_data, other_nids, active_layers, all_layers_t, layer_map, active_idxs, vias)
    o_pads = list(all_pads)
    o_zones = [(z[0], z[1], z[2]) for z in all_zones]
    if not (o_pads or o_zones or o_segs or o_vias):
        return 0, 0, {}, None

    xs_b, ys_b = [], []
    for x, y, pr, _, _ in o_pads:
        xs_b.extend((x - pr - max_r, x + pr + max_r))
        ys_b.extend((y - pr - max_r, y + pr + max_r))
    for _, _, _, zx0, zy0, zx1, zy1 in all_zones:
        xs_b.extend((zx0 - max_r, zx1 + max_r))
        ys_b.extend((zy0 - max_r, zy1 + max_r))
    for x1, y1, x2, y2, sw, _ in o_segs:
        xs_b.extend((min(x1, x2) - sw - max_r, max(x1, x2) + sw + max_r))
        ys_b.extend((min(y1, y2) - sw - max_r, max(y1, y2) + sw + max_r))
    for vx, vy, vr in o_vias:
        xs_b.extend((vx - vr - max_r, vx + vr + max_r))
        ys_b.extend((vy - vr - max_r, vy + vr + max_r))

    bx0, bx1 = min(xs_b), max(xs_b)
    by0, by1 = min(ys_b), max(ys_b)
    if clip is not None:
        bx0 = max(bx0, clip[0]); bx1 = min(bx1, clip[2])
        by0 = max(by0, clip[1]); by1 = min(by1, clip[3])
    if bx0 > bx1 or by0 > by1:
        return 0, 0, {}, None

    gx0, gy0 = coord.to_grid(bx0, by0)
    gx1, gy1 = coord.to_grid(bx1, by1)
    nx = gx1 - gx0 + 1
    ny = gy1 - gy0 + 1
    if nx <= 0 or ny <= 0:
        return 0, 0, {}, None

    if _paint_halo_rs is not None:
        t_circles: Dict[int, list] = {li: [] for li in active_idxs} if tracks else {}
        t_capsules: Dict[int, list] = {li: [] for li in active_idxs} if tracks else {}
        v_circles: list = []
        v_capsules: list = []
        for px, py, pr, p_idxs, is_th in o_pads:
            if tracks and p_idxs:
                tr = pr + t_clear
                for li in p_idxs:
                    t_circles[li].append((px, py, tr))
            if vias and (is_th or p_idxs):
                v_circles.append((px, py, pr + v_clear))
        for x1, y1, x2, y2, sw, li in o_segs:
            if tracks and li is not None:
                t_capsules[li].append((x1, y1, x2, y2, sw + t_clear))
            if vias:
                v_capsules.append((x1, y1, x2, y2, sw + v_clear))
        for vx, vy, vr in o_vias:
            if tracks:
                tr = vr + t_clear
                for li in active_idxs:
                    t_circles[li].append((vx, vy, tr))
            if vias:
                v_circles.append((vx, vy, vr + v_clear))
        t_masks = {}
        if tracks:
            for li in active_idxs:
                if t_circles[li] or t_capsules[li]:
                    t_masks[li] = _paint_halo_rs(
                        ny, nx, gx0, gy0, bx0, by0, bx1, by1, step,
                        t_circles[li], t_capsules[li])
                else:
                    t_masks[li] = np.zeros((ny, nx), dtype=bool)
        if vias:
            if v_circles or v_capsules:
                v_mask = _paint_halo_rs(
                    ny, nx, gx0, gy0, bx0, by0, bx1, by1, step,
                    v_circles, v_capsules)
            else:
                v_mask = np.zeros((ny, nx), dtype=bool)
        else:
            v_mask = None
    else:
        t_masks = {li: np.zeros((ny, nx), dtype=bool) for li in active_idxs} if tracks else {}
        v_mask = np.zeros((ny, nx), dtype=bool) if vias else None
        disk_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        def _disk(r_cells: int):
            d = disk_cache.get(r_cells)
            if d is None:
                rng = np.arange(-r_cells, r_cells + 1, dtype=np.int32)
                xx, yy = np.meshgrid(rng, rng, indexing='xy')
                m = (xx * xx + yy * yy) <= (r_cells * r_cells)
                d = (xx[m], yy[m])
                disk_cache[r_cells] = d
            return d

        def _paint_circle(cx: float, cy: float, r_mm: float, layer_ids: List[int], for_via: bool):
            gx, gy = coord.to_grid(cx, cy)
            rc = int(math.ceil(r_mm / step))
            if gx + rc < gx0 or gx - rc > gx1 or gy + rc < gy0 or gy - rc > gy1:
                return
            dx, dy = _disk(rc)
            lx = gx + dx - gx0
            ly = gy + dy - gy0
            sel = (lx >= 0) & (lx < nx) & (ly >= 0) & (ly < ny)
            if not sel.any():
                return
            lx, ly = lx[sel], ly[sel]
            if for_via:
                v_mask[ly, lx] = True
            else:
                for li in layer_ids:
                    t_masks[li][ly, lx] = True

        def _paint_capsule(x1: float, y1: float, x2: float, y2: float, r_mm: float, layer_ids: List[int], for_via: bool):
            sx0 = max(bx0, min(x1, x2) - r_mm)
            sx1 = min(bx1, max(x1, x2) + r_mm)
            sy0 = max(by0, min(y1, y2) - r_mm)
            sy1 = min(by1, max(y1, y2) + r_mm)
            if sx0 > sx1 or sy0 > sy1:
                return
            cg0, rg0 = coord.to_grid(sx0, sy0)
            cg1, rg1 = coord.to_grid(sx1, sy1)
            cg0 = max(cg0, gx0); cg1 = min(cg1, gx1)
            rg0 = max(rg0, gy0); rg1 = min(rg1, gy1)
            if cg1 < cg0 or rg1 < rg0:
                return
            xs1d = np.arange(cg0, cg1 + 1, dtype=np.int32)
            ys1d = np.arange(rg0, rg1 + 1, dtype=np.int32)
            gxx, gyy = np.meshgrid(xs1d, ys1d, indexing='xy')
            fx = gxx.astype(np.float64) * step
            fy = gyy.astype(np.float64) * step
            vx, vy = x2 - x1, y2 - y1
            len2 = vx * vx + vy * vy
            if len2 > 1e-12:
                t = np.clip(((fx - x1) * vx + (fy - y1) * vy) / len2, 0.0, 1.0)
                px = x1 + t * vx
                py = y1 + t * vy
            else:
                px, py = x1, y1
            m = ((fx - px) ** 2 + (fy - py) ** 2) <= (r_mm + 1e-6) ** 2
            if not m.any():
                return
            rslice = slice(rg0 - gy0, rg1 - gy0 + 1)
            cslice = slice(cg0 - gx0, cg1 - gx0 + 1)
            if for_via:
                v_mask[rslice, cslice] |= m
            else:
                for li in layer_ids:
                    t_masks[li][rslice, cslice] |= m

        for px, py, pr, p_idxs, is_th in o_pads:
            if tracks and p_idxs:
                _paint_circle(px, py, pr + t_clear, p_idxs, False)
            if vias and (is_th or p_idxs):
                _paint_circle(px, py, pr + v_clear, [], True)
        for x1, y1, x2, y2, sw, li in o_segs:
            if tracks and li is not None:
                _paint_capsule(x1, y1, x2, y2, sw + t_clear, [li], False)
            if vias:
                _paint_capsule(x1, y1, x2, y2, sw + v_clear, [], True)
        for vx, vy, vr in o_vias:
            if tracks:
                _paint_circle(vx, vy, vr + t_clear, active_idxs, False)
            if vias:
                _paint_circle(vx, vy, vr + v_clear, [], True)

    if o_zones:
        try:
            from grid_router import rasterize_polygon_clear_masks_rs as _rpcm_rs
        except ImportError:
            _rpcm_rs = None
    else:
        _rpcm_rs = None
    for poly, z_track_idxs, z_on_rule in o_zones:
        _nt = bool(tracks and z_track_idxs)
        _nv = bool(vias and z_on_rule)
        if not _nt and not _nv:
            continue
        if _rpcm_rs is not None:
            try:
                _rr = _rpcm_rs(
                    poly, step, t_clear, v_clear, GRID_TIE_EPS,
                    _nt, _nv, (bx0, by0, bx1, by1),
                )
            except ValueError:
                _rr = False
        else:
            _rr = False
        if _rr is not False:
            if _rr is None:
                continue
            zgx, zgy, zm_t_full, zm_v_full = _rr
            _ref_m = zm_t_full if zm_t_full is not None else zm_v_full
            if _ref_m is None:
                continue
            zny, znx = _ref_m.shape
            dx0 = max(0, zgx - gx0)
            dy0 = max(0, zgy - gy0)
            dx1 = min(nx, zgx + znx - gx0)
            dy1 = min(ny, zgy + zny - gy0)
            if dx0 >= dx1 or dy0 >= dy1:
                continue
            sx0 = dx0 + gx0 - zgx
            sy0 = dy0 + gy0 - zgy
            sx1 = sx0 + (dx1 - dx0)
            sy1 = sy0 + (dy1 - dy0)
            if _nt and zm_t_full is not None:
                zm_t2 = zm_t_full[sy0:sy1, sx0:sx1]
                if zm_t2.any():
                    for li in z_track_idxs:
                        t_masks[li][dy0:dy1, dx0:dx1] |= zm_t2
            if _nv and zm_v_full is not None:
                zm_v2 = zm_v_full[sy0:sy1, sx0:sx1]
                if zm_v2.any():
                    v_mask[dy0:dy1, dx0:dx1] |= zm_v2
            continue
        margin = max(t_clear, v_clear) + step
        zgx, zgy, znx, zny, z_in, z_ed = _rasterize_polygon_box(
            poly, coord, margin, clip_bounds=(bx0, by0, bx1, by1))
        if z_in is None:
            continue
        if tracks and z_track_idxs:
            zm_t = z_in | (z_ed < t_clear - GRID_TIE_EPS)
            if zm_t.any():
                zx, zy = _box_masked_cells(zgx, zgy, znx, zm_t)
                lx = zx - gx0; ly = zy - gy0
                sel = (lx >= 0) & (lx < nx) & (ly >= 0) & (ly < ny)
                lx, ly = lx[sel], ly[sel]
                for li in z_track_idxs:
                    t_masks[li][ly, lx] = True
        if vias and z_on_rule:
            zm_v = z_in | (z_ed < v_clear - GRID_TIE_EPS)
            if zm_v.any():
                zx, zy = _box_masked_cells(zgx, zgy, znx, zm_v)
                lx = zx - gx0; ly = zy - gy0
                sel = (lx >= 0) & (lx < nx) & (ly >= 0) & (ly < ny)
                v_mask[ly[sel], lx[sel]] = True

    return gx0, gy0, t_masks, v_mask


def _rasterize_domain_halo(
    pcb_data, other_nids: FrozenSet[int], req_clr: float,
    active_layers: FrozenSet[str], config,
    all_layers: List[str],
    *, tracks: bool = True, vias: bool = True,
    extra_clearance: float = 0.0,
    sig=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (track_cells (N,3), via_cells (M,2)) to block around all copper
    (pads, zones, segments, vias) of `other_nids` at clearance `req_clr`."""
    gx0, gy0, t_masks, v_mask = _rasterize_domain_masks(
        pcb_data, other_nids, req_clr, active_layers, config, all_layers,
        tracks=tracks, vias=vias, extra_clearance=extra_clearance, sig=sig)
    if not t_masks and v_mask is None:
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32)
    return _extract_cells_from_masks(t_masks, v_mask, gx0, gy0, tracks=tracks, vias=vias)


try:
    from grid_router import (
        fast_domain_copper_digest as _PW_FAST_DOMAIN_COPPER_DIGEST,
        fast_domain_pad_digest as _PW_FAST_DOMAIN_PAD_DIGEST,
    )
except Exception:
    _PW_FAST_DOMAIN_COPPER_DIGEST = None
    _PW_FAST_DOMAIN_PAD_DIGEST = None


def _domain_copper_sig(pcb_data, other_nids: FrozenSet[int]):
    """Exact domain-scoped copper + pad + zone signature for `other_nids` only
    (does NOT depend on global `_copper_epoch`, so routing unrelated nets never
    invalidates another domain's isolation-moat cache). Reused O(1) inside
    synchronized `_foreign_seg_arr_trust` + `_foreign_pad_arr_trust` scopes via
    `_copper_trust_gen`."""
    segs = getattr(pcb_data, 'segments', None) or ()
    vias = getattr(pcb_data, 'vias', None) or ()
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    zones = getattr(pcb_data, 'zones', None) or ()
    _pd_dict = getattr(pcb_data, '__dict__', None)
    _tgen = _pd_dict.get('_copper_trust_gen') if _pd_dict is not None else None
    _trust_seg = bool(getattr(pcb_data, '_foreign_seg_arr_trust', False)) and (_tgen is not None)
    _trust_pad = _trust_seg and bool(getattr(pcb_data, '_foreign_pad_arr_trust', False))
    # Compute cheap zone_sig fresh (typically 0-6 zones) so in-place zone polygon edits
    # can NEVER return a stale cached signature (M5).
    zone_sig = tuple(
        _zone_geom_sig(z)
        for z in zones
        if getattr(z, 'net_id', None) in other_nids
    )
    _tkey = None
    if _trust_pad:
        _pmeta = getattr(pcb_data, '_board_pad_bounds_meta', None)
        _pmeta_sig = _pmeta[0] if isinstance(_pmeta, tuple) and _pmeta else None
        _tkey = (
            id(segs), len(segs), id(vias), len(vias),
            id(pads_by_net), len(pads_by_net), _pmeta_sig,
            getattr(pcb_data, '_copper_epoch', 0),
            _tgen,
        )
        _tc = getattr(pcb_data, '_domain_sig_trust_cache', None)
        if _tc is not None and _tc[0] == _tkey:
            _hit = _tc[1].get(other_nids)
            if _hit is not None:
                return (_hit[0], _hit[1], zone_sig)
    _fdcd = _PW_FAST_DOMAIN_COPPER_DIGEST
    _d = _fdcd(segs, vias, other_nids) if _fdcd is not None else None
    if _d is not None:
        copper_sig = _d
    else:
        seg_sig = tuple(
            (s.net_id, s.layer, s.start_x, s.start_y, s.end_x, s.end_y, s.width)
            for s in segs
            if s.net_id in other_nids
        )
        via_sig = tuple(
            (v.net_id, v.x, v.y, v.size)
            for v in vias
            if v.net_id in other_nids
        )
        copper_sig = (seg_sig, via_sig)
    _fdpd = _PW_FAST_DOMAIN_PAD_DIGEST
    _pd = _fdpd(pads_by_net, other_nids) if _fdpd is not None else None
    if _pd is not None:
        pad_sig = _pd
    else:
        pad_sig = tuple(
            (nid, tuple((p.global_x, p.global_y, p.size_x, p.size_y,
                         getattr(p, 'drill', 0.0), getattr(p, 'pad_type', ''), tuple(p.layers or ()))
                        for p in pads_by_net[nid]))
            for nid in sorted(other_nids)
            if pads_by_net.get(nid)
        )
    res = (copper_sig, pad_sig, zone_sig)
    if _trust_pad:
        _tc = getattr(pcb_data, '_domain_sig_trust_cache', None)
        if _tc is None or _tc[0] != _tkey:
            _tc = (_tkey, {})
            try:
                pcb_data._domain_sig_trust_cache = _tc
            except Exception:
                return res
        if len(_tc[1]) >= 64:
            _tc[1].clear()
        _tc[1][other_nids] = (copper_sig, pad_sig)
    return res


def _pw_slice_spans_to_clip(c_spans: np.ndarray, v_spans: np.ndarray, clip, step: float):
    from routing_config import GridCoord
    coord = GridCoord(step)
    gx_lo, gy_lo = coord.to_grid(clip[0], clip[1])
    gx_hi, gy_hi = coord.to_grid(clip[2], clip[3])
    if len(c_spans):
        mx = (c_spans[:, 0] >= gx_lo) & (c_spans[:, 0] <= gx_hi)
        sub = c_spans[mx]
        if len(sub):
            lo = np.maximum(sub[:, 1], gy_lo)
            hi = np.minimum(sub[:, 2], gy_hi)
            ok = lo <= hi
            if ok.any():
                c_out = sub[ok].copy()
                c_out[:, 1] = lo[ok]
                c_out[:, 2] = hi[ok]
            else:
                c_out = np.empty((0, 4), dtype=np.int32)
        else:
            c_out = np.empty((0, 4), dtype=np.int32)
    else:
        c_out = c_spans
    if len(v_spans):
        mx = (v_spans[:, 0] >= gx_lo) & (v_spans[:, 0] <= gx_hi)
        sub = v_spans[mx]
        if len(sub):
            lo = np.maximum(sub[:, 1], gy_lo)
            hi = np.minimum(sub[:, 2], gy_hi)
            ok = lo <= hi
            if ok.any():
                v_out = sub[ok].copy()
                v_out[:, 1] = lo[ok]
                v_out[:, 2] = hi[ok]
            else:
                v_out = np.empty((0, 3), dtype=np.int32)
        else:
            v_out = np.empty((0, 3), dtype=np.int32)
    else:
        v_out = v_spans
    return c_out, v_out


def _local_parent_unmodified(pcb_data):
    parent = getattr(pcb_data, '_parent_pcb_data', None)
    if parent is None:
        return None
    if getattr(parent, '_pairwise_clearances', None) is not getattr(pcb_data, '_pairwise_clearances', None):
        return None
    loc_segs = getattr(pcb_data, 'segments', None)
    loc_vias = getattr(pcb_data, 'vias', None)
    if (id(loc_segs) == getattr(pcb_data, '_window_seg_list_id', None)
            and id(loc_vias) == getattr(pcb_data, '_window_via_list_id', None)
            and len(loc_segs or ()) == getattr(pcb_data, '_window_orig_seg_len', -1)
            and len(loc_vias or ()) == getattr(pcb_data, '_window_orig_via_len', -1)
            and tuple(id(s) for s in (loc_segs or ())) == getattr(pcb_data, '_window_seg_ids', None)
            and tuple(id(v) for v in (loc_vias or ())) == getattr(pcb_data, '_window_via_ids', None)
            and id(getattr(pcb_data, 'pads_by_net', None)) == getattr(pcb_data, '_window_pads_net_id', None)
            and id(getattr(pcb_data, 'zones', None)) == getattr(pcb_data, '_window_zones_id', None)
            and getattr(pcb_data, '_window_parent_epoch', None) == getattr(parent, '_copper_epoch', 0)
            and getattr(pcb_data, '_copper_epoch', 0) == getattr(parent, '_copper_epoch', 0)):
        return parent
    return None


def _cells_for(pcb_data, net_ids: Iterable[int], config,
               all_layers: Optional[List[str]] = None,
               *, tracks: bool = True, vias: bool = True,
               extra_clearance: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    if not getattr(pcb_data, '_pairwise_clearances', None):
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32)
    layers = list(all_layers) if all_layers is not None else list(config.layers)
    cu_layers = list(getattr(pcb_data.board_info, 'copper_layers', None) or layers)
    reqs = _other_requirements(pcb_data, net_ids, config.clearance, set(layers) | set(cu_layers))
    if not reqs:
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32)
    cache: Dict = pcb_data.__dict__.setdefault('_pairwise_clearance_cells', {})
    clip = getattr(pcb_data.board_info, 'board_bounds', None)
    req_sigs = tuple(sorted(
        (other_nids, round(req_clr, 5), active_layers, _domain_copper_sig(pcb_data, other_nids))
        for other_nids, req_clr, active_layers in reqs
    ))
    merged_key = ('merged', req_sigs, tuple(layers), config.grid_step, config.track_width,
                  config.via_size, round(extra_clearance, 5), tracks, vias, clip)
    merged_hit = cache.get(merged_key)
    if merged_hit is not None:
        return merged_hit

    t_all, v_all = [], []
    for other_nids, req_clr, active_layers, sig in req_sigs:
        key = ('single', other_nids, req_clr, active_layers, tuple(layers),
               config.grid_step, config.track_width, config.via_size,
               round(extra_clearance, 5), tracks, vias, clip, sig)
        hit = cache.get(key)
        if hit is None:
            for k in [k for k in cache if k[0] == 'single' and k[1] == other_nids and k[2] == req_clr and k[-1] != sig]:
                cache.pop(k, None)
            hit = _rasterize_domain_halo(
                pcb_data, other_nids, req_clr, active_layers, config, layers,
                tracks=tracks, vias=vias, extra_clearance=extra_clearance, sig=sig)
            cache[key] = hit
        if len(hit[0]):
            t_all.append(hit[0])
        if len(hit[1]):
            v_all.append(hit[1])

    t_out = np.vstack(t_all) if len(t_all) > 1 else (t_all[0] if t_all else np.empty((0, 3), dtype=np.int32))
    v_out = np.vstack(v_all) if len(v_all) > 1 else (v_all[0] if v_all else np.empty((0, 2), dtype=np.int32))
    if len(cache) > 64:
        for k in [k for k in cache if k[0] == 'merged']:
            cache.pop(k, None)
    cache[merged_key] = (t_out, v_out)
    return t_out, v_out


def _spans_for(pcb_data, net_ids: Iterable[int], config,
               all_layers: Optional[List[str]] = None,
               *, tracks: bool = True, vias: bool = True,
               extra_clearance: float = 0.0):
    """Return cached vertical spans `(t_spans (N,4), v_spans (M,3))` for pairwise
    moat stamping, or `(None, None)` if the Rust span kernel is unavailable."""
    try:
        from grid_router import mask2d_to_vertical_spans_rs as _m2s_check  # noqa: F401
    except Exception:
        return None, None
    if not getattr(pcb_data, '_pairwise_clearances', None):
        return np.empty((0, 4), dtype=np.int32), np.empty((0, 3), dtype=np.int32)
    layers = list(all_layers) if all_layers is not None else list(config.layers)
    cu_layers = list(getattr(pcb_data.board_info, 'copper_layers', None) or layers)
    reqs = _other_requirements(pcb_data, net_ids, config.clearance, set(layers) | set(cu_layers))
    if not reqs:
        return np.empty((0, 4), dtype=np.int32), np.empty((0, 3), dtype=np.int32)
    scache: Dict = pcb_data.__dict__.setdefault('_pairwise_clearance_spans', {})
    clip = getattr(pcb_data.board_info, 'board_bounds', None)
    req_sigs = tuple(sorted(
        (other_nids, round(req_clr, 5), active_layers, _domain_copper_sig(pcb_data, other_nids))
        for other_nids, req_clr, active_layers in reqs
    ))
    merged_key = ('merged', req_sigs, tuple(layers), config.grid_step, config.track_width,
                  config.via_size, round(extra_clearance, 5), tracks, vias, clip)
    merged_hit = scache.get(merged_key)
    if merged_hit is not None:
        return merged_hit

    t_all, v_all = [], []
    for other_nids, req_clr, active_layers, sig in req_sigs:
        key = ('single', other_nids, req_clr, active_layers, tuple(layers),
               config.grid_step, config.track_width, config.via_size,
               round(extra_clearance, 5), tracks, vias, clip, sig)
        hit = scache.get(key)
        if hit is None and clip is not None:
            # Fast path: slice spans directly from an enclosing cached span entry
            # on own cache or unmodified parent board (same grid_step & geometry),
            # skipping both _rasterize_domain_masks and mask2d_to_vertical_spans_rs.
            _pw_parent = _local_parent_unmodified(pcb_data)
            _sp_prefix = ('single', other_nids, req_clr, active_layers, tuple(layers),
                          config.grid_step, config.track_width, config.via_size,
                          round(extra_clearance, 5), tracks, vias)
            _sh_map = scache.get('_shelled_keys')
            for k_ex, val_ex in scache.items():
                if (isinstance(k_ex, tuple) and len(k_ex) == 13
                        and k_ex[:11] == _sp_prefix
                        and k_ex[12] == sig
                        and _pw_clip_encloses(k_ex[11], clip)):
                    if _sh_map and k_ex in _sh_map:
                        continue
                    hit = _pw_slice_spans_to_clip(val_ex[0], val_ex[1], clip, config.grid_step)
                    scache[key] = hit
                    break
            if hit is None and _pw_parent is not None:
                _psc = _pw_parent.__dict__.get('_pairwise_clearance_spans')
                if _psc:
                    _p_sig_sp = None
                    _sh_map_p = _psc.get('_shelled_keys')
                    for k_ex, val_ex in _psc.items():
                        if (isinstance(k_ex, tuple) and len(k_ex) == 13
                                and k_ex[:11] == _sp_prefix
                                and _pw_clip_encloses(k_ex[11], clip)):
                            if _sh_map_p and k_ex in _sh_map_p:
                                continue
                            if _p_sig_sp is None:
                                _p_sig_sp = _domain_copper_sig(_pw_parent, other_nids)
                            if k_ex[12] == _p_sig_sp:
                                hit = _pw_slice_spans_to_clip(val_ex[0], val_ex[1], clip, config.grid_step)
                                scache[key] = hit
                                break
        if hit is None:
            for k in [k for k in scache if isinstance(k, tuple) and k[0] == 'single' and k[1] == other_nids and k[2] == req_clr and k[-1] != sig]:
                scache.pop(k, None); (scache.get('_shelled_keys') or set()).discard(k)
            gx0, gy0, t_masks, v_mask = _rasterize_domain_masks(
                pcb_data, other_nids, req_clr, active_layers, config, layers,
                tracks=tracks, vias=vias, extra_clearance=extra_clearance, sig=sig)
            if not t_masks and v_mask is None:
                hit = (np.empty((0, 4), dtype=np.int32), np.empty((0, 3), dtype=np.int32))
            else:
                span_memo = pcb_data.__dict__.setdefault('_pairwise_mask_span_memo', {})
                hit = _extract_spans_from_masks(t_masks, v_mask, gx0, gy0, tracks=tracks, vias=vias, span_memo=span_memo)
                _any_shelled = tracks and any(int(m.sum()) > 40_000 for m in t_masks.values())
                if _any_shelled:
                    scache.setdefault('_shelled_keys', set()).add(key)
            scache[key] = hit
        if len(hit[0]):
            t_all.append(hit[0])
        if len(hit[1]):
            v_all.append(hit[1])

    t_out = np.vstack(t_all) if len(t_all) > 1 else (t_all[0] if t_all else np.empty((0, 4), dtype=np.int32))
    v_out = np.vstack(v_all) if len(v_all) > 1 else (v_all[0] if v_all else np.empty((0, 3), dtype=np.int32))
    if len(scache) > 64:
        for k in [k for k in scache if isinstance(k, tuple) and k[0] == 'merged']:
            scache.pop(k, None); (scache.get('_shelled_keys') or set()).discard(k)
    scache[merged_key] = (t_out, v_out)
    return t_out, v_out


@contextlib.contextmanager
def stamp(obstacles, pcb_data, net_ids: Iterable[int], config,
          extra_clearance: float = 0.0):
    """Temporarily block pairwise isolation-moat halos around foreign-domain
    copper while any net in `net_ids` routes, then remove on exit."""
    if obstacles is None or not getattr(pcb_data, '_pairwise_clearances', None):
        yield
        return
    from obstacle_map import _rung_small_armed
    small = _rung_small_armed() and hasattr(obstacles, 'add_blocked_vias_small_batch')
    use_spans = (
        hasattr(obstacles, 'add_blocked_cell_spans_batch')
        and hasattr(obstacles, 'remove_blocked_cell_spans_batch')
        and hasattr(obstacles, 'add_blocked_via_spans_batch')
        and hasattr(obstacles, 'remove_blocked_via_spans_batch')
        and (not small or (
            hasattr(obstacles, 'add_blocked_via_spans_rung_batch')
            and hasattr(obstacles, 'remove_blocked_via_spans_rung_batch')
        ))
    )
    if use_spans:
        c_spans, v_spans = _spans_for(pcb_data, net_ids, config,
                                      extra_clearance=extra_clearance)
        if c_spans is None:
            use_spans = False
        elif not len(c_spans) and not len(v_spans):
            yield
            return
    if use_spans:
        if len(c_spans):
            obstacles.add_blocked_cell_spans_batch(c_spans)
        if len(v_spans):
            obstacles.add_blocked_via_spans_batch(v_spans)
            if small:
                obstacles.add_blocked_via_spans_rung_batch(1, v_spans)
        try:
            yield
        finally:
            if len(c_spans):
                obstacles.remove_blocked_cell_spans_batch(c_spans)
            if len(v_spans):
                obstacles.remove_blocked_via_spans_batch(v_spans)
                if small:
                    obstacles.remove_blocked_via_spans_rung_batch(1, v_spans)
        return

    cells, vias = _cells_for(pcb_data, net_ids, config,
                             extra_clearance=extra_clearance)
    if not len(cells) and not len(vias):
        yield
        return
    if len(cells):
        obstacles.add_blocked_cells_batch(cells)
    if len(vias):
        obstacles.add_blocked_vias_batch(vias)
        if small:
            obstacles.add_blocked_vias_small_batch(vias)
    try:
        yield
    finally:
        if len(cells):
            obstacles.remove_blocked_cells_batch(cells)
        if len(vias):
            obstacles.remove_blocked_vias_batch(vias)
            if small:
                obstacles.remove_blocked_vias_small_batch(vias)


def stamp_plane_obstacles(obstacles, pcb_data, config, net_id: int,
                          layers: List[str], *,
                          tracks: bool = True, vias: bool = True,
                          track_width: Optional[float] = None) -> None:
    """Permanently stamp pairwise isolation-moat halos into a per-net plane
    obstacle map."""
    if obstacles is None or not getattr(pcb_data, '_pairwise_clearances', None):
        return
    cfg = config
    if track_width is not None and track_width != getattr(config, 'track_width', None):
        cfg = replace(config, track_width=track_width)
    use_spans = (
        hasattr(obstacles, 'add_blocked_cell_spans_batch')
        and hasattr(obstacles, 'add_blocked_via_spans_batch')
    )
    if use_spans:
        c_spans, v_spans = _spans_for(pcb_data, (net_id,), cfg, all_layers=list(layers),
                                      tracks=tracks, vias=vias)
        if c_spans is not None:
            if len(c_spans):
                obstacles.add_blocked_cell_spans_batch(c_spans)
            if len(v_spans):
                obstacles.add_blocked_via_spans_batch(v_spans)
            return
    cells, vias_arr = _cells_for(pcb_data, (net_id,), cfg, all_layers=list(layers),
                                 tracks=tracks, vias=vias)
    if len(cells):
        obstacles.add_blocked_cells_batch(cells)
    if len(vias_arr):
        obstacles.add_blocked_vias_batch(vias_arr)

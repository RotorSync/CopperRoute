"""Per-layer clearance rules from a board's custom design rules (#498).

KiCad stores layer-scoped clearance requirements in ``<project>.kicad_dru``
(Board Setup -> Custom Rules) -- netclasses cannot express them (a net spans
layers but carries one clearance). This module reads the PARSABLE SUBSET of
those rules into a ``{layer_name: clearance_mm}`` map the router and checkers
consume with REPLACEMENT semantics: on a ruled layer the rule value replaces
the net/class-resolved pair clearance (KiCad's own precedence -- custom rules
outrank netclasses and may tighten OR relax), while unruled layers keep the
existing resolution. The map is the board's own spec, so it outranks
``--clearance`` too; only the fab tier's physical floor pins it up.

Subset honored (anything else is skipped with a note -- mis-modeling KiCad's
expression engine would silently manufacture wrong clearances):
  - ``(constraint clearance (min <val>))`` rules whose scope is pure layers:
      * a ``(layer <name>|outer|inner)`` clause, and/or
      * a ``(condition "A.onLayer('X') || B.onLayer('Y') ...")`` expression
        containing ONLY onLayer terms joined by ``||``
  - a rule with NO scope applies to every copper layer (KiCad semantics)
  - later rules override earlier ones per layer (KiCad evaluates last-to-
    first, first match wins)
  - ``(severity ignore)`` rules are skipped

THE SECOND CHANNEL, and it is not the same shape. TRACK-SCOPED rules
(``A.Type=='track' && B.Type=='track'`` plus one net-class term) cannot be a
layer map at all -- they are a predicate on a PAIR of nets -- so they parse out
of the same single pass as a ``TrackRule`` list and are **raise-only** over an
already-resolved pair value, never a replacement. Two resolvers consume them,
and the difference matters when reading a number back:

  * ``track_pair_clearance`` is PAIR-EXACT and is what a grader or a
    geometry gate that knows both nets must use (check_drc's seg-seg site,
    the fanout-clearance connector gate).
  * ``effective_track_clearances`` OVER-APPROXIMATES per obstacle net,
    because the router's obstacle map is shared across the routed set and
    has no room for a per-pair value. Router output therefore always grades
    clean, never the reverse.

A track rule binds tracks and nothing else: no pad, no via, no zone. That is
KiCad's own ``Type=='track'`` and it is why the pad channels above are
untouched by this half of the module.

HISTORICAL NOTE -- the `#549` label, and why this module no longer carries it.

Commits dated 2026-08-02 label four unrelated topics `#549 A-1`, `#549 A-2`,
`#549 B-1`, `#549 B-2`; comments added `#549 C3` and `#549 D`. That label was a
session work plan, NOT GitHub #549 -- which was CLOSED on 2026-08-01 by PR #555
("Floorplan intent graded") and is about the placement skill. Its sub-letters
collide with each other too: `A-1` marks both this parser and the
strict-fragment view, `A-2` marks both this channel going live and the planner
riding that view, `B-1` marks both the corridor seeds and the oracle summary
check. The map, for `git log`:

  fa685741  #549 A-1  -> .kicad_dru TRACK channel, parse (inert)    -> #735
  8856c0e4  #549 A-2  -> .kicad_dru TRACK channel, live             -> #735
  972131a4  #549      -> TRACK channel, octolinear smoothing        -> #735
  56dea0cf  #549 A-1  -> strict-fragment view (check_connected)
  a29d3f88  #549 A-2  -> planner rides the strict view              -> #578
  b0dfaeb2  #549 B-1  -> corridor seeds (inert)      REMOVED f93bd946 (#575)
  ab650b93  #549 B-2  -> --corridor-nets live        REMOVED f93bd946 (#575)
  b9a527fd  #549 B-1  -> end-of-run oracle summary check

The floorplan-intent, routability and skill families KEEP `#549`: those really
are GitHub #549 (adc17a39, 0095aee9, dfdfe7c8, 7bef8b90, 4af27f51, all in
PR #555). Retagging them would have removed the one accurate pointer.
"""

import os
import re
from typing import Dict, List, NamedTuple, Optional, Tuple

# value with unit suffix; KiCad writes e.g. 0.3mm / 12mil / 0.012in
_VAL = re.compile(r"^(-?[0-9.]+)\s*(mm|mil|in|um|nm)?$")
_UNIT_MM = {"mm": 1.0, "mil": 0.0254, "in": 25.4, "um": 0.001, "nm": 1e-6, None: 1.0}
_ONLAYER = re.compile(r"[AB]\s*\.\s*onLayer\s*\(\s*['\"]([^'\"]+)['\"]\s*\)")
# The TRACK-scoped clearance subset (#735): A.Type=='track' && B.Type=='track' plus
# exactly one X.NetClass=='C' term (optionally the mirror Y.NetClass!='C').
_TRACK_TYPE = re.compile(r"([AB])\s*\.\s*Type\s*==\s*['\"]track['\"]", re.IGNORECASE)
_COPPER_ROUTE_TYPE = re.compile(r"([AB])\s*\.\s*Type\s*==\s*['\"](?:track|via)['\"]", re.IGNORECASE)
_NC_TERM = re.compile(r"([AB])\s*\.\s*NetClass\s*([!=]=)\s*['\"]([^'\"]+)['\"]")
# KiCad's "keep pairs apart" term (#1295): the rule binds every pair except a
# diff pair's P against its own N.
_NOT_COUPLED = re.compile(r"!\s*AB\s*\.\s*isCoupledDiffPair\s*\(\s*\)")


class TrackRule(NamedTuple):
    """A track-to-track clearance rule scoped to one net class (#735).

    ``other_only`` is True for the ``A.NetClass=='C' && B.NetClass!='C'``
    shape: the requirement binds only member-vs-NON-member pairs, so a
    member's own siblings (the coupled half of a diff pair) are exempt.

    ``except_coupled`` is True when the condition also ANDs in
    ``!AB.isCoupledDiffPair()`` (#1295): a pair whose two nets KiCad's
    MatchDpSuffix couples (``nets_coupled``) is exempt. ``layer_clause`` is
    the rule's ``(layer ...)`` token (a layer name, ``outer``, ``inner``), or
    None for every layer.
    """
    name: str
    cls: str
    other_only: bool
    clearance_mm: float
    except_coupled: bool = False
    layer_clause: Optional[str] = None


def _parse_track_condition(expr: str) -> Optional[Tuple[str, bool, bool]]:
    """(class, other_only, except_coupled) when ``expr`` is exactly the
    honored track-pair subset; None otherwise (the rule falls back to the
    skip note)."""
    except_coupled = len(_NOT_COUPLED.findall(expr))
    if except_coupled > 1:
        return None
    expr = _NOT_COUPLED.sub("", expr)
    types = {t.upper() for t in _TRACK_TYPE.findall(expr)}
    ncs = _NC_TERM.findall(expr)
    residue = _NC_TERM.sub("", _TRACK_TYPE.sub("", expr))
    residue = residue.replace("&&", "").strip()
    if residue or types != {'A', 'B'} or not ncs:
        return None
    eq = [(s.upper(), c) for s, op, c in ncs if op == '==']
    ne = [(s.upper(), c) for s, op, c in ncs if op == '!=']
    if len(eq) != 1 or len(ne) > 1 or len(ncs) != len(eq) + len(ne):
        return None
    side, cls = eq[0]
    if ne:
        oside, ocls = ne[0]
        if oside == side or ocls != cls:
            return None
        return cls, True, bool(except_coupled)
    return cls, False, bool(except_coupled)


def track_rule_on_layer(rule: TrackRule, layer: Optional[str]) -> bool:
    """Whether ``rule`` binds on ``layer``. A rule with no layer clause binds
    on every layer; ``layer`` None (the caller cannot say) binds too, which
    over-requires rather than under-requires."""
    lc = rule.layer_clause
    if lc is None or layer is None or lc in ('*.Cu', '*'):
        return True
    if lc == 'outer':
        return layer in ('F.Cu', 'B.Cu')
    if lc == 'inner':
        return layer.endswith('.Cu') and layer not in ('F.Cu', 'B.Cu')
    return layer == lc


def nets_coupled(name_a: Optional[str], name_b: Optional[str]) -> bool:
    """KiCad's AB.isCoupledDiffPair() for two tracks: B's net is the
    MatchDpSuffix complement of A's (#1293/#1295). Symmetric, and decided on
    the NAMES: a pair our detector couples under another convention (DP/DM)
    is not coupled to KiCad, so a "keep pairs apart" rule binds it."""
    if not name_a or not name_b:
        return False
    from design_rules import match_dp_suffix
    rv, comp, _base = match_dp_suffix(name_a)
    return bool(rv) and comp == name_b


def coupled_net_pairs(net_names: Dict[int, str]) -> List[Tuple[int, int]]:
    """Every (P, N) pair of net ids KiCad's MatchDpSuffix couples, each once
    (P is the positive side)."""
    by_name = {nm: nid for nid, nm in net_names.items() if nm}
    out = []
    from design_rules import match_dp_suffix
    for nid, nm in net_names.items():
        if not nm:
            continue
        rv, comp, _base = match_dp_suffix(nm)
        if rv > 0 and comp in by_name:
            out.append((nid, by_name[comp]))
    return out


def _to_mm(tok: str) -> Optional[float]:
    m = _VAL.match(tok.strip())
    if not m:
        return None
    try:
        return float(m.group(1)) * _UNIT_MM[m.group(2)]
    except (ValueError, KeyError):
        return None


def _tokenize(text: str):
    """S-expression tokens: '(', ')', atoms, quoted strings (quotes kept off)."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c in "()":
            out.append(c)
            i += 1
        elif c in " \t\r\n":
            i += 1
        elif c == '"':
            j = i + 1
            buf = []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                else:
                    buf.append(text[j])
                    j += 1
            out.append("".join(buf))
            i = j + 1
        elif c == '#':  # comment to end of line
            while i < n and text[i] != "\n":
                i += 1
        else:
            j = i
            while j < n and text[j] not in ' \t\r\n()"':
                j += 1
            out.append(text[i:j])
            i = j
    return out


def _parse_nodes(tokens):
    """Nested lists from the token stream."""
    stack, cur = [], []
    for t in tokens:
        if t == "(":
            stack.append(cur)
            cur = []
        elif t == ")":
            done = cur
            cur = stack.pop() if stack else []
            cur.append(done)
        else:
            cur.append(t)
    return cur


def _rule_layers(rule, copper_layers, notes, *, strict_all_copper: bool = False) -> Optional[List[str]]:
    """Resolve a rule's layer scope to concrete copper layers, or None when the
    scope uses constructs outside the honored subset (rule must be skipped)."""
    outer = [l for l in copper_layers if l in ("F.Cu", "B.Cu")]
    inner = [l for l in copper_layers if l not in ("F.Cu", "B.Cu")]
    clause_set = cond_set = None
    # Pass 1: resolve (layer ...) clause BEFORE (condition ...) so rules where
    # (condition "A.Type == 'Track' || B.Type == 'Track'") precedes (layer outer)
    # (e.g. Outer_Cu_Track_Clearance, Issue #12) see clause_set already populated!
    for item in rule:
        if not isinstance(item, list) or len(item) < 2:
            continue
        if item[0] == "layer":
            arg = item[1]
            if arg == "outer":
                clause_set = list(outer)
            elif arg == "inner":
                clause_set = list(inner)
            elif arg in copper_layers:
                clause_set = [arg]
            elif isinstance(arg, str) and arg.endswith(".Cu"):
                clause_set = []  # a copper layer this board doesn't have
            else:
                return None  # non-copper / wildcard layer clause: out of subset
    # Pass 2: evaluate (condition ...) clauses
    for item in rule:
        if not isinstance(item, list) or len(item) < 2:
            continue
        if item[0] == "condition":
            expr = item[1]
            found = _ONLAYER.findall(expr)
            residue = _ONLAYER.sub("", expr).replace("||", "").strip()
            if not residue and found:
                cond_set = [l for l in found if l in copper_layers]
            else:
                t_stripped = _COPPER_ROUTE_TYPE.sub("", _ONLAYER.sub("", expr))
                t_stripped = re.sub(r"[()|&\s]+", "", t_stripped)
                has_track = bool(_COPPER_ROUTE_TYPE.search(expr))
                if has_track and not t_stripped and (found or clause_set is not None):
                    # Codex P26-M1 / P25-H4: only accept a type-qualified condition into
                    # the blanket layer-clearance channel when it semantically covers
                    # ALL routed copper pairs (track/via vs any item) on every covered
                    # layer AND matches NO copper pair on any uncovered layer!
                    _cand_lyrs = [l for l in found if l in copper_layers] if found else list(clause_set)
                    _scope_lyrs = list(clause_set) if clause_set is not None else list(copper_layers)
                    _cov_set = set(_cand_lyrs)
                    try:
                        from design_rules import RuleItem as _DR_RI, _eval as _dr_eval, parse_condition as _dr_pc
                        _cond_ast = _dr_pc(expr)
                    except Exception:
                        return None
                    _eval_ctx = ('clearance', frozenset())
                    # Codex P27-M1:
                    # - strict_all_copper=True (used by typed/concrete consumers): require ALL 16
                    #   copper pairs so no Track/Via-only predicate ever inflates unrelated types.
                    # - found non-empty (condition mixes onLayer() with Type == ... like
                    #   `A.onLayer('B.Cu') && A.Type == 'Track'`): require all 7 routed pairs
                    #   (including via-pad/via-via/via-zone) so Track-only rules never inflate Via-Pad.
                    # - clause_set without onLayer (Issue #7 `(layer outer) (condition "A.Type == 'Track' || B.Type == 'Track'")`):
                    #   keep legacy 4 track-pair check for parse_dru_layer_clearances compatibility.
                    if strict_all_copper:
                        _routed_pairs = tuple(
                            (_ta, _tb)
                            for _ta in ('track', 'via', 'pad', 'zone')
                            for _tb in ('track', 'via', 'pad', 'zone')
                        )
                    elif found:
                        _routed_pairs = (
                            ('track', 'track'), ('track', 'via'), ('track', 'pad'), ('track', 'zone'),
                            ('via', 'via'), ('via', 'pad'), ('via', 'zone'),
                        )
                    else:
                        _routed_pairs = (
                            ('track', 'track'), ('track', 'via'), ('track', 'pad'), ('track', 'zone'),
                        )
                    for _cl in _cand_lyrs:
                        _ls = frozenset({_cl})
                        for _ta, _tb in _routed_pairs:
                            _ia = _DR_RI(type=_ta, net_id=1, net_name='__A__', layers=_ls)
                            _ib = _DR_RI(type=_tb, net_id=2, net_name='__B__', layers=_ls)
                            try:
                                if not (bool(_dr_eval(_cond_ast, _ia, _ib, _cl, _eval_ctx))
                                        or bool(_dr_eval(_cond_ast, _ib, _ia, _cl, _eval_ctx))):
                                    return None
                            except Exception:
                                return None
                    for _ul in _scope_lyrs:
                        if _ul in _cov_set:
                            continue
                        _ls = frozenset({_ul})
                        for _ta in ('track', 'via', 'pad', 'zone'):
                            _ia = _DR_RI(type=_ta, net_id=1, net_name='__A__', layers=_ls)
                            for _tb in ('track', 'via', 'pad', 'zone'):
                                _ib = _DR_RI(type=_tb, net_id=2, net_name='__B__', layers=_ls)
                                try:
                                    if (bool(_dr_eval(_cond_ast, _ia, _ib, _ul, _eval_ctx))
                                            or bool(_dr_eval(_cond_ast, _ib, _ia, _ul, _eval_ctx))):
                                        return None
                                except Exception:
                                    return None
                    if found:
                        cond_set = _cand_lyrs
                else:
                    return None
    if clause_set is not None and cond_set is not None:
        return [l for l in clause_set if l in cond_set]
    if clause_set is not None:
        return clause_set
    if cond_set is not None:
        return cond_set
    return list(copper_layers)  # unscoped rule: applies everywhere


def _parse_dru(text: str, copper_layers: List[str],
               *, strict_all_copper: bool = False
               ) -> Tuple[Dict[str, float], List[TrackRule], List[str]]:
    """Single-pass parse of .kicad_dru text ->
    ({layer: clearance_mm}, [TrackRule], notes).

    Later rules override earlier ones per layer. A rule whose condition is the
    honored track-pair subset becomes a TrackRule (and never a layer entry); any
    other out-of-subset scope is skipped with a note.
    """
    result: Dict[str, float] = {}
    track_rules: List[TrackRule] = []
    notes: List[str] = []
    for node in _parse_nodes(_tokenize(text)):
        if not isinstance(node, list) or not node or node[0] != "rule":
            continue
        name = node[1] if len(node) > 1 and not isinstance(node[1], list) else "?"
        clearance_mm = None
        severity_ignore = False
        condition = None
        layer_clause = None
        has_layer_clause = False
        for item in node:
            if not isinstance(item, list) or not item:
                continue
            if item[0] == "severity" and len(item) >= 2 and item[1] == "ignore":
                severity_ignore = True
            if item[0] == "condition" and len(item) >= 2:
                condition = item[1]
            if item[0] == "layer":
                has_layer_clause = True
                layer_clause = item[1] if len(item) >= 2 else None
            if item[0] == "constraint" and len(item) >= 2 and item[1] == "clearance":
                for sub in item[2:]:
                    if isinstance(sub, list) and sub and sub[0] == "min" and len(sub) >= 2:
                        clearance_mm = _to_mm(sub[1])
        if clearance_mm is None:
            continue  # not a clearance rule (or no min): not ours to model
        if severity_ignore:
            notes.append(f"rule '{name}': severity ignore, skipped")
            continue
        # A track rule may carry a copper (layer ...) clause (#1295); any other
        # clause keeps the rule out of the channel.
        copper_clause = (not has_layer_clause or (
            isinstance(layer_clause, str)
            and (layer_clause in ('outer', 'inner', '*.Cu', '*')
                 or layer_clause.endswith('.Cu'))))
        track = (_parse_track_condition(condition)
                 if condition and copper_clause else None)
        if track is not None:
            cls, other_only, except_coupled = track
            track_rules.append(TrackRule(str(name), cls, other_only, clearance_mm,
                                         except_coupled, layer_clause))
            notes.append(f"rule '{name}': track-to-track clearance "
                         f"{clearance_mm}mm for class '{cls}'"
                         f"{' vs other classes only' if other_only else ''}"
                         f"{', its own coupled partner exempt' if except_coupled else ''}"
                         f"{f' on {layer_clause}' if layer_clause else ''}"
                         f" -- handled by the track channel")
            continue
        layers = _rule_layers(node, copper_layers, notes, strict_all_copper=strict_all_copper)
        if layers is None:
            notes.append(f"rule '{name}': clearance {clearance_mm}mm has a "
                         f"non-layer scope (netclass/area/... condition) -- "
                         f"skipped, KiCad will still enforce it")
            continue
        for l in layers:
            result[l] = clearance_mm
    return result, track_rules, notes


def parse_dru_layer_clearances(text: str, copper_layers: List[str],
                               *, strict_all_copper: bool = False
                               ) -> Tuple[Dict[str, float], List[str]]:
    """Parse .kicad_dru text -> ({layer: clearance_mm}, notes).

    Later rules override earlier ones per layer. Notes describe every skipped
    clearance rule (out-of-subset scope) so the caller can print them.
    """
    result, _track, notes = _parse_dru(text, copper_layers, strict_all_copper=strict_all_copper)
    return result, notes


def rules_has_authoritative_dru(rules_obj) -> bool:
    """True iff `rules_obj` carries an authoritative DRU snapshot (path, text,
    or parsed rules) rather than a placeholder `.kicad_pro`-only DesignRules."""
    if rules_obj is None:
        return False
    return bool(
        getattr(rules_obj, 'dru_path', None)
        or getattr(rules_obj, '_dru_text', None) is not None
        or getattr(rules_obj, 'rules', None)
    )


def reconstruct_dru_track_clearances_textless(
    rules_obj,
    pcb_data,
    board_cu: List[str],
    routed_net_ids=None,
    eff_clr: float = 0.0,
) -> Tuple[Dict[int, float], Dict[frozenset, float], Dict[frozenset, float]]:
    """Reconstruct layer-independent Track-Track DRU maps `(dru_tc, dru_tp, pair_mand)`
    from parsed `DesignRules.rules` when `_dru_text` is unavailable (Codex P19-H4,
    P20-H1, P27-M3, P31-M2). Layer-scoped rules are excluded (handled per-layer via
    concrete/pairwise evaluation) so parent F.Cu-only rules never leak across finalize."""
    from pairwise_clearances import _ast_has_layer_selector as _pw_has_lsel_fb
    _rules_list = getattr(rules_obj, 'rules', None) or ()
    _layer_scoped_rnames = {
        getattr(_r, 'name', None)
        for _r in _rules_list
        if getattr(_r, 'layer_clause', None) is not None
        or (getattr(_r, 'condition', None) is not None and _pw_has_lsel_fb(_r.condition))
    }
    _has_clr_rules = any(
        'clearance' in (getattr(_r, 'constraints', None) or ())
        and getattr(_r, 'severity', None) != 'ignore'
        and not getattr(_r, 'unsupported', False)
        and getattr(_r, 'name', None) not in _layer_scoped_rnames
        for _r in _rules_list
    )
    if not _has_clr_rules or pcb_data is None:
        return {}, {}, {}
    from design_rules import RuleItem as _RI_fb
    _nets_map = {
        nid: n.name for nid, n in (getattr(pcb_data, 'nets', None) or {}).items()
        if getattr(n, 'name', None)
    }
    if not _nets_map:
        return {}, {}, {}
    _cpl_fb = {frozenset((_p, _n)) for _p, _n in coupled_net_pairs(_nets_map)}
    _r_nids = list(routed_net_ids) if routed_net_ids else list(_nets_map.keys())
    _all_nids = list(_nets_map.keys())
    _rec_tc: Dict[int, float] = {}
    _rec_tp_cpl: Dict[frozenset, float] = {}
    _rec_pair_mand: Dict[frozenset, float] = {}
    # Codex P32-M3: take the layer-UNIFORM minimum across all copper layers so a
    # higher clearance on F.Cu is NEVER promoted into a layer-independent floor
    # that defeats a lower layer-specific exception on In2.Cu!
    if not board_cu:
        return {}, {}, {}
    for _nid_fb in set(_r_nids) | set(_all_nids):
        _lyr_vals_u = []
        for _cl_fb in board_cu:
            _iu = rules_obj.item_for_net(_nid_fb, 'track', _cl_fb)
            _if = _RI_fb(
                type='track',
                layers=frozenset({_cl_fb}),
                net_id=-1,
                net_name='__foreign__',
                effective_class='__foreign__',
                netclasses=frozenset({'__foreign__'}),
            )
            _rt_u = rules_obj.resolve('clearance', _iu, _if, _cl_fb)
            _km_u = getattr(_rt_u, 'kicad_min', None) if _rt_u is not None else None
            _mr_u = getattr(_rt_u, 'min_rule', None) if _rt_u is not None else None
            if _km_u is not None and _mr_u is not None:
                _lyr_vals_u.append(float(_km_u))
            else:
                _lyr_vals_u.append(0.0)
        _best_u = min(_lyr_vals_u) if _lyr_vals_u else 0.0
        if _best_u > eff_clr + 1e-9:
            _rec_tc[int(_nid_fb)] = max(_rec_tc.get(int(_nid_fb), 0.0), _best_u)
    for _a_id in _r_nids:
        for _b_id in _all_nids:
            if _a_id == _b_id:
                continue
            _pk_fb = frozenset((_a_id, _b_id))
            _lyr_vals_tt = []
            _fired_all = True
            for _cl_fb in board_cu:
                _ia = rules_obj.item_for_net(_a_id, 'track', _cl_fb)
                _ib = rules_obj.item_for_net(_b_id, 'track', _cl_fb)
                _rt_tt = rules_obj.resolve('clearance', _ia, _ib, _cl_fb)
                _km_tt = getattr(_rt_tt, 'kicad_min', None) if _rt_tt is not None else None
                _mr_tt = getattr(_rt_tt, 'min_rule', None) if _rt_tt is not None else None
                if _km_tt is not None and _mr_tt is not None:
                    _lyr_vals_tt.append(float(_km_tt))
                else:
                    _fired_all = False
                    _lyr_vals_tt.append(0.0)
            _best_tt = min(_lyr_vals_tt) if _lyr_vals_tt else 0.0
            _fired_dru = bool(_fired_all and _lyr_vals_tt)
            if _fired_dru and _best_tt > eff_clr + 1e-9:
                _rec_pair_mand[_pk_fb] = max(_rec_pair_mand.get(_pk_fb, 0.0), _best_tt)
                if _pk_fb in _cpl_fb:
                    _rec_tp_cpl[_pk_fb] = max(_rec_tp_cpl.get(_pk_fb, 0.0), _best_tt)
                if max(_rec_tc.get(int(_a_id), 0.0), _rec_tc.get(int(_b_id), 0.0)) < _best_tt - 1e-9:
                    _rec_tc[int(_b_id)] = max(_rec_tc.get(int(_b_id), 0.0), _best_tt)
            elif _pk_fb in _cpl_fb:
                if _fired_dru:
                    _rec_tp_cpl[_pk_fb] = max(_rec_tp_cpl.get(_pk_fb, 0.0), _best_tt)
                else:
                    _rec_tp_cpl.setdefault(_pk_fb, 0.0)
    _fresh_dru_tp: Dict[frozenset, float] = {}
    if _rec_tc:
        for _pk_fb, _pv_fb in _rec_tp_cpl.items():
            _pr_fb = tuple(_pk_fb)
            _gen_fb = max(_rec_tc.get(_pr_fb[0], 0.0), _rec_tc.get(_pr_fb[1], 0.0))
            if _gen_fb > _pv_fb + 1e-9:
                _fresh_dru_tp[_pk_fb] = float(_pv_fb)
    return _rec_tc, _fresh_dru_tp, _rec_pair_mand


def reconstruct_dru_layer_clearances(
    rules_obj,
    copper_layers: List[str],
    *,
    strict_all_copper: bool = False,
) -> Dict[str, float]:
    """Canonical layer-clearance reconstruction from a `DesignRules` object
    (with OR without `_dru_text`), using `_rule_layers()` semantics and pinning
    every entry up to `fab_floors(len(copper_layers)).get('clearance')`
    (Codex P27-M1, P27-M2, P27-M3)."""
    cu = list(copper_layers or ())
    if rules_obj is None or not cu:
        return {}
    dru_txt = getattr(rules_obj, '_dru_text', None)
    if dru_txt is not None:
        lmap, _ = parse_dru_layer_clearances(dru_txt, cu, strict_all_copper=strict_all_copper)
    else:
        lmap = {}
        from design_rules import RuleItem as _DR_RI, _eval as _dr_eval
        _all16 = tuple(
            (_ta, _tb)
            for _ta in ('track', 'via', 'pad', 'zone')
            for _tb in ('track', 'via', 'pad', 'zone')
        )
        _ctx = ('clearance', frozenset())
        for r in (getattr(rules_obj, 'rules', None) or ()):
            if getattr(r, 'severity', None) == 'ignore' or getattr(r, 'unsupported', None):
                continue
            clr_c = (getattr(r, 'constraints', None) or {}).get('clearance') or {}
            clr_min = clr_c.get('min')
            if clr_min is None or clr_min <= 0.0:
                continue
            cs = getattr(r, 'condition_src', None)
            ast = getattr(r, 'condition', None)
            lc = getattr(r, 'layer_clause', None)
            if cs is not None or ast is None:
                node = ['rule', getattr(r, 'name', '')]
                if lc is not None:
                    node.append(['layer', lc])
                if cs is not None:
                    node.append(['condition', cs])
                matched_layers = _rule_layers(node, cu, [], strict_all_copper=strict_all_copper)
                if matched_layers is None:
                    continue
            else:
                r_lyrs = r.layers_for(cu)
                r_lyrs = list(cu) if r_lyrs is None else list(r_lyrs)
                matched_layers = []
                ambiguous = False
                for lyr in r_lyrs:
                    ls = frozenset({lyr})
                    n_true = 0
                    for ta, tb in _all16:
                        ia = _DR_RI(type=ta, net_id=1, net_name='__A__', layers=ls)
                        ib = _DR_RI(type=tb, net_id=2, net_name='__B__', layers=ls)
                        try:
                            if bool(_dr_eval(ast, ia, ib, lyr, _ctx)) or bool(_dr_eval(ast, ib, ia, lyr, _ctx)):
                                n_true += 1
                        except Exception:
                            ambiguous = True
                            break
                    if ambiguous:
                        break
                    if n_true == len(_all16):
                        matched_layers.append(lyr)
                    elif n_true > 0:
                        ambiguous = True
                        break
                if ambiguous or not matched_layers:
                    continue
            for lyr in matched_layers:
                lmap[lyr] = float(clr_min)
    if lmap:
        try:
            from fab_tiers import fab_floors as _ff_rec
            _ff_d = _ff_rec(len(cu))
            _ffl = float(_ff_d.get('clearance') or 0.0) if isinstance(_ff_d, dict) else 0.0
        except Exception:
            _ffl = 0.0
        if _ffl > 0.0:
            for lk in list(lmap):
                if lmap[lk] < _ffl:
                    lmap[lk] = _ffl
    return lmap


def _parse_lc_map_safe(raw) -> Tuple[Dict[str, float], bool]:
    """Parse a layer-clearance mapping into `(clean_map, is_invalid)` without
    raising on non-numeric, None, bool, NaN, inf, or negative entries (Codex P28-M2)."""
    import math as _m_lc
    if raw is None:
        return {}, False
    if not isinstance(raw, dict):
        return {}, True
    out: Dict[str, float] = {}
    invalid = False
    for k, v in raw.items():
        if v is None or isinstance(v, bool):
            invalid = True
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError, OverflowError):
            invalid = True
            continue
        if not _m_lc.isfinite(fv) or fv < 0.0:
            invalid = True
            continue
        sk = str(k)
        if sk in out and abs(out[sk] - fv) > 1e-12:
            invalid = True
            continue
        out[sk] = fv
    return out, invalid


def _parse_int_net_id_safe(x):
    """Parse a strict integer net ID; rejects bool, None, non-integral floats, NaN/inf."""
    import math as _m_ni
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        if not _m_ni.isfinite(x) or x != int(x):
            return None
        return int(x)
    try:
        return int(x)
    except (TypeError, ValueError, OverflowError):
        return None


def _parse_tc_map_safe(raw) -> Tuple[Dict[int, float], bool]:
    """Parse a per-net track-clearance mapping into `(clean_map, is_invalid)`
    without raising on None, bool, non-numeric, NaN, inf, OverflowError, or negative entries (Codex P29-M4, P30-M4)."""
    import math as _m_tc
    if raw is None:
        return {}, False
    if not isinstance(raw, dict):
        return {}, True
    out: Dict[int, float] = {}
    invalid = False
    for k, v in raw.items():
        ik = _parse_int_net_id_safe(k)
        if ik is None or v is None or isinstance(v, bool):
            invalid = True
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError, OverflowError):
            invalid = True
            continue
        if not _m_tc.isfinite(fv) or fv < 0.0:
            invalid = True
            continue
        # Codex P34-M3: reject conflicting duplicate canonical keys (e.g. {1: 0.9, '1': 0.2})
        # so clearance floors never depend on dictionary insertion order!
        if ik in out and abs(out[ik] - fv) > 1e-12:
            invalid = True
            continue
        out[ik] = fv
    return out, invalid


def _parse_tp_map_safe(raw) -> Tuple[Dict[frozenset, float], bool]:
    """Parse a per-pair track-partner-clearance mapping into `(clean_map, is_invalid)`
    requiring exactly two distinct integer net IDs and finite non-negative values (Codex P29-M4, P30-M4)."""
    import math as _m_tp
    if raw is None:
        return {}, False
    if not isinstance(raw, dict):
        return {}, True
    out: Dict[frozenset, float] = {}
    invalid = False
    for pk, pv in raw.items():
        if pv is None or isinstance(pv, bool):
            invalid = True
            continue
        try:
            fv = float(pv)
        except (TypeError, ValueError, OverflowError):
            invalid = True
            continue
        if not _m_tp.isfinite(fv) or fv < 0.0:
            invalid = True
            continue
        if isinstance(pk, (frozenset, set, tuple, list)):
            elems = list(pk)
            if len(elems) != 2:
                invalid = True
                continue
            a_id = _parse_int_net_id_safe(elems[0])
            b_id = _parse_int_net_id_safe(elems[1])
            if a_id is None or b_id is None or a_id == b_id:
                invalid = True
                continue
            norm_k = frozenset((a_id, b_id))
        else:
            invalid = True
            continue
        # Codex P34-M3: reject conflicting duplicate canonical pair keys (e.g. (1,2) vs (2,1))
        if norm_k in out and abs(out[norm_k] - fv) > 1e-12:
            invalid = True
            continue
        out[norm_k] = fv
    return out, invalid


def _parse_nc_map_safe(raw) -> Tuple[Dict[int, float], bool]:
    """Parse a per-net clearance mapping into `(clean_map, is_invalid)` without
    raising on non-dict, bool, non-integral keys, OverflowError, non-finite, negative,
    or conflicting duplicate canonical keys (Codex P34-M2, P34-M3).
    Valid keys mapped to `None` are skipped consistently across all entry points
    (while conflicting `{1: None, '1': 0.9}` is rejected as invalid)."""
    import math as _m_nc
    if raw is None:
        return {}, False
    if not isinstance(raw, dict):
        return {}, True
    out: Dict[int, float] = {}
    seen_none = set()
    invalid = False
    for k, v in raw.items():
        ki = _parse_int_net_id_safe(k)
        if ki is None:
            invalid = True
            continue
        if v is None:
            if ki in out:
                invalid = True
            else:
                seen_none.add(ki)
            continue
        if isinstance(v, bool):
            invalid = True
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError, OverflowError):
            invalid = True
            continue
        if not _m_nc.isfinite(fv) or fv < 0.0:
            invalid = True
            continue
        if ki in seen_none or (ki in out and abs(out[ki] - fv) > 1e-12):
            invalid = True
            continue
        out[ki] = fv
    return out, invalid


def _scan_pcb_net_names_fast(pcb_path: str) -> Dict[int, str]:
    """Lightweight scan of top-level `(net <id> "<name>")` declarations from a
    `.kicad_pcb` file when `pcb_data` is not supplied (Codex P38-H4)."""
    out: Dict[int, str] = {}
    if not pcb_path or not os.path.isfile(pcb_path):
        return out
    try:
        with open(pcb_path, 'r', encoding='utf-8', errors='replace') as _f:
            _txt = _f.read()
    except OSError:
        return out
    for _m in re.finditer(r'\(\s*net\s+(\d+)\s+"([^"]+)"\s*\)', _txt):
        try:
            _nid = int(_m.group(1))
        except ValueError:
            continue
        _nm = _m.group(2)
        if _nid > 0 and _nm:
            out[_nid] = _nm
    return out


_PRO_NUM_PROPS = (
    'clearance', 'track_width', 'via_diameter', 'via_drill',
    'diff_pair_gap', 'diff_pair_width', 'diff_pair_via_gap',
    'microvia_diameter', 'microvia_drill',
)


def parse_class_priority(raw, default_val: int) -> Tuple[Optional[int], bool]:
    """Strictly parse a KiCad netclass `priority` field, rejecting booleans,
    fractional floats (e.g. `0.1`), and non-integer strings (Codex P41-L1)."""
    import math as _m_pr
    if raw is None:
        return default_val, False
    if isinstance(raw, bool):
        return None, True
    if isinstance(raw, int):
        return raw, False
    if isinstance(raw, float):
        if not _m_pr.isfinite(raw) or not raw.is_integer():
            return None, True
        return int(raw), False
    if isinstance(raw, str):
        s = raw.strip()
        if not re.fullmatch(r'[+-]?[0-9]+', s):
            return None, True
        try:
            return int(s, 10), False
        except ValueError:
            return None, True
    return None, True


def _parse_legacy_sexpr_block(txt: str, start: int) -> Tuple[Optional[list], int, bool]:
    """Quote- and escape-aware S-expression parser for a single `(net_class ...)`
    block starting at `txt[start] == '('`. Returns `(parsed_list, next_idx, invalid)`
    so quoted parentheses like `"HF ) control"` never terminate the block early
    and structurally incomplete blocks fail closed (Codex P41-H3)."""
    n = len(txt)
    if start >= n or txt[start] != '(':
        return None, start, True
    stack: List[list] = []
    i = start
    while i < n:
        ch = txt[i]
        if ch in ' \t\r\n':
            i += 1
            continue
        if ch == ';':
            nl = txt.find('\n', i)
            if nl < 0:
                break
            i = nl + 1
            continue
        if ch == '(':
            lst: list = []
            if stack:
                stack[-1].append(lst)
            stack.append(lst)
            i += 1
            continue
        if ch == ')':
            if not stack:
                return None, i, True
            done = stack.pop()
            i += 1
            if not stack:
                return done, i, False
            continue
        if ch == '"':
            i += 1
            buf: List[str] = []
            closed = False
            while i < n:
                c2 = txt[i]
                if c2 == '\\':
                    if i + 1 >= n:
                        return None, n, True
                    nxt = txt[i + 1]
                    if nxt == 'n':
                        buf.append('\n')
                    elif nxt == 't':
                        buf.append('\t')
                    elif nxt == 'r':
                        buf.append('\r')
                    else:
                        buf.append(nxt)
                    i += 2
                    continue
                if c2 == '"':
                    closed = True
                    i += 1
                    break
                buf.append(c2)
                i += 1
            if not closed or not stack:
                return None, i, True
            stack[-1].append(''.join(buf))
            continue
        j = i
        while j < n and txt[j] not in ' \t\r\n()";':
            j += 1
        if not stack:
            return None, j, True
        stack[-1].append(txt[i:j])
        i = j
    return None, n, True


def _read_legacy_board_netclasses_strict(pcb_path: str) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[str]], bool]:
    """Read KiCad 6/7 `(net_class ...)` blocks directly from `pcb_path` using a
    quote- and escape-aware S-expression parser, failing closed on read errors
    or structurally incomplete `(net_class ...)` blocks (Codex P40-H3, P41-H3)."""
    import math as _m_leg
    if not pcb_path:
        return {}, {}, False
    _st_l, _err_l = _stat_sibling_strict(pcb_path)
    if _err_l:
        return {}, {}, True
    if _st_l is None:
        return {}, {}, False
    try:
        with open(pcb_path, 'r', encoding='utf-8') as _f:
            _txt = _f.read()
    except OSError:
        return {}, {}, True
    classes: Dict[str, Dict[str, float]] = {}
    assigns: Dict[str, List[str]] = {}
    n = len(_txt)
    i = 0
    in_str = False
    overall_depth = 0
    saw_net_class = False
    _prop_map = {
        'clearance': 'clearance',
        'trace_width': 'track_width',
        'via_dia': 'via_diameter',
        'via_drill': 'via_drill',
        'diff_pair_gap': 'diff_pair_gap',
        'diff_pair_width': 'diff_pair_width',
    }
    while i < n:
        ch = _txt[i]
        if in_str:
            if ch == '\\':
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == ';':
            nl = _txt.find('\n', i)
            if nl < 0:
                break
            i = nl + 1
            continue
        if ch == '(' and _txt[i:i + 10] == '(net_class' and (i + 10 < n and _txt[i + 10] in ' \t\r\n'):
            saw_net_class = True
            blk, nxt, inv = _parse_legacy_sexpr_block(_txt, i)
            if inv or not isinstance(blk, list) or len(blk) < 2 or not isinstance(blk[1], str) or not blk[1]:
                return {}, {}, True
            name = blk[1]
            cls: Dict[str, float] = {}
            for item in blk[2:]:
                if not isinstance(item, list) or len(item) < 2 or not isinstance(item[0], str):
                    continue
                tag = item[0]
                if tag in _prop_map:
                    if not isinstance(item[1], str):
                        return {}, {}, True
                    try:
                        fv = float(item[1])
                    except (TypeError, ValueError, OverflowError):
                        return {}, {}, True
                    if not _m_leg.isfinite(fv) or fv < 0.0:
                        return {}, {}, True
                    cls[_prop_map[tag]] = fv
                elif tag == 'add_net':
                    if isinstance(item[1], str) and item[1]:
                        lst = assigns.setdefault(item[1], [])
                        if name not in lst:
                            lst.append(name)
            cls['priority'] = 2147483647 if name == 'Default' else 0
            classes[name] = cls
            i = nxt
            continue
        if ch == '(':
            overall_depth += 1
        elif ch == ')':
            overall_depth -= 1
            if overall_depth < 0:
                return {}, {}, True
        i += 1
    if in_str or (saw_net_class and overall_depth != 0):
        return {}, {}, True
    return classes, assigns, False


import contextlib as _contextlib_w86
import threading as _threading_w86

_PRO_SNAP_TLS = _threading_w86.local()
_PCB_REC_TLS = _threading_w86.local()


def _pcb_pin_owner_id(pcb_data) -> Optional[int]:
    """Return the canonical pin-owner object id for ``pcb_data``.
    Genuine board views (``CopperView`` and shallow ``PCBData.__copy__`` views
    such as ``make_local_window``) inherit their parent board's owner id even if
    the parent's mutable attributes change later mid-invocation, detaching ONLY
    if the view itself had its record/source identity attributes explicitly
    overridden. Independent ``PCBData`` instances/clones return their own
    ``id(pcb_data)`` (Codex P67-H1, P67-H2, P68-H7)."""
    if pcb_data is None:
        return None
    cur = pcb_data
    seen = {id(cur)}
    while True:
        cd = getattr(cur, '__dict__', None)
        if not isinstance(cd, dict):
            break
        owner = cd.get('_wave86_pin_owner')
        if owner is None or owner is cur or id(owner) in seen:
            break
        if '_base' in cd:
            # CopperView: delegates to _base unless directly overridden on the view.
            if ('live_records_provider' in cd
                    or '_wave86_raw_bytes' in cd
                    or 'source_path' in cd):
                break
        elif '_wave86_pin_origin_attrs' in cd:
            _oa = cd['_wave86_pin_origin_attrs']
            if (getattr(cur, 'live_records_provider', None) is not _oa[0]
                    or getattr(cur, '_wave86_raw_bytes', None) is not _oa[1]
                    or getattr(cur, 'source_path', None) != _oa[2]):
                break
        else:
            if (getattr(cur, 'live_records_provider', None) is not getattr(owner, 'live_records_provider', None)
                    or getattr(cur, '_wave86_raw_bytes', None) is not getattr(owner, '_wave86_raw_bytes', None)
                    or getattr(cur, 'source_path', None) != getattr(owner, 'source_path', None)):
                break
        seen.add(id(owner))
        cur = owner
    return id(cur)


def get_pinned_pcb_records(pcb_data=None, path: str = '') -> Optional[dict]:
    """Return active immutable pinned PCB raw bytes and/or captured live
    records for ``(pcb_data, path)``. Prefers the current thread's active
    invocation pin in ``_PCB_REC_TLS.stack`` FIRST so mid-invocation mutations
    to mutable ``pcb_data`` attributes or unstable providers cannot cause
    inconsistent record views within one invocation (Codex P65-H3, P65-H4,
    P66-M3)."""
    _stack = getattr(_PCB_REC_TLS, 'stack', None) or ()
    _pid = _pcb_pin_owner_id(pcb_data)
    _eff_p = path or (getattr(pcb_data, 'source_path', '') if pcb_data is not None else '') or ''
    if _stack:
        _p_abs = os.path.abspath(_eff_p) if _eff_p else ''
        _p_real = os.path.realpath(_eff_p) if _eff_p else ''
        _p_base_abs = os.path.splitext(_p_abs)[0] if _p_abs else ''
        _p_base_real = os.path.splitext(_p_real)[0] if _p_real else ''
        for _rec in reversed(_stack):
            _rec_pid = _rec.get('pcb_id')
            if _pid is not None:
                if _rec_pid == _pid:
                    return _rec
                # Codex P67-H2: when an explicit pcb_data identity is supplied,
                # NEVER match another board's TLS record just by shared pathname!
                if _rec_pid is not None:
                    continue
            if not _eff_p:
                if _pid is None:
                    return _rec
                continue
            if (_p_abs and _p_abs in (_rec.get('pcb_source_abs'), _rec.get('dst_path_abs'))) or (
                _p_real and _p_real in (_rec.get('pcb_source_real'), _rec.get('dst_path_real'))
            ):
                return _rec
            if (_p_base_abs and _p_base_abs in (_rec.get('pcb_base_abs'), _rec.get('dst_base_abs'))) or (
                _p_base_real and _p_base_real in (_rec.get('pcb_base_real'), _rec.get('dst_base_real'))
            ):
                return _rec
    if pcb_data is not None:
        _rb = getattr(pcb_data, '_wave86_raw_bytes', None)
        _lrp = getattr(pcb_data, 'live_records_provider', None)
        if isinstance(_rb, (bytes, bytearray)) or callable(_lrp):
            return {
                'pcb_raw_bytes': bytes(_rb) if isinstance(_rb, (bytes, bytearray)) else None,
                'live_records_provider': _lrp if callable(_lrp) else None,
                'pinned': False,
            }
    return None


def _snapshot_matches_path(snap: dict, path: str = '') -> bool:
    if not isinstance(snap, dict):
        return False
    if not path:
        return True
    p_abs = os.path.abspath(path)
    if (p_abs == snap.get('dst_path_abs')
            or (snap.get('pcb_source_abs') and p_abs == snap.get('pcb_source_abs'))
            or (snap.get('pro_path') and p_abs == snap.get('pro_path'))):
        return True
    p_real = os.path.realpath(path)
    if (p_real == snap.get('dst_path_real')
            or (snap.get('pcb_source_real') and p_real == snap.get('pcb_source_real'))
            or (snap.get('pro_path_real') and p_real == snap.get('pro_path_real'))):
        return True
    base, ext = os.path.splitext(p_abs)
    if ext.lower() == '.kicad_pcb':
        cand_pro = base + '.kicad_pro'
        if snap.get('pro_path') and cand_pro == snap.get('pro_path'):
            return True
        if snap.get('dst_path_abs') and os.path.splitext(snap.get('dst_path_abs'))[0] == base:
            return True
    elif ext.lower() == '.kicad_pro' or ext.lower() == '.kicad_dru':
        if snap.get('dru_path') and p_abs == snap.get('dru_path'):
            return True
        if snap.get('dru_path_real') and p_real == snap.get('dru_path_real'):
            return True
        if snap.get('dst_path_abs') and os.path.splitext(snap.get('dst_path_abs'))[0] == base:
            return True
        if snap.get('dst_path_real') and os.path.splitext(snap.get('dst_path_real'))[0] == os.path.splitext(p_real)[0]:
            return True
        if snap.get('pcb_source_abs') and os.path.splitext(snap.get('pcb_source_abs'))[0] == base:
            return True
    return False


def get_pinned_project_snapshot(pcb_data=None, path: str = '') -> Optional[dict]:
    """Return the active immutable destination `.kicad_pro` snapshot for
    `(pcb_data, path)` if one is pinned for the current invocation (Codex P41-H1,
    P66-M2). Prefers the current thread's `_PRO_SNAP_TLS.stack` FIRST so
    overlapping contexts on a shared `PCBData` across threads NEVER bleed into
    one another or leak stale attributes, falling back to any caller-attached
    `pcb_data._wave86_pro_snapshot` only when no thread-local pin matches."""
    _eff_path = path or (getattr(pcb_data, 'source_path', '') if pcb_data is not None else '') or ''
    _pid = _pcb_pin_owner_id(pcb_data)
    _stack = getattr(_PRO_SNAP_TLS, 'stack', None) or ()
    for _entry in reversed(_stack):
        if isinstance(_entry, tuple) and len(_entry) == 2:
            _ep_id, _ps = _entry
        else:
            _ep_id, _ps = None, _entry
        if not isinstance(_ps, dict):
            continue
        # Codex P67-H2, P69-M2: when an explicit pcb_data identity is supplied,
        # ONLY match entries owned by that board (or untagged file-only pins).
        # When owner ID matches directly and caller did not ask for a different
        # explicit path, return the owner-pinned snapshot even if pcb_data.source_path
        # was mutated mid-invocation!
        if _pid is not None and _ep_id is not None:
            if _ep_id != _pid:
                continue
            _pcb_sp_now = getattr(pcb_data, 'source_path', '') or ''
            if not path or path == _pcb_sp_now:
                return _ps
        if _snapshot_matches_path(_ps, _eff_path):
            return _ps
    return None


@_contextlib_w86.contextmanager
def pin_project_snapshot(pcb_data, snapshot):
    """Temporarily pin an immutable destination `.kicad_pro` snapshot AND an
    immutable capture of `pcb_data._wave86_raw_bytes` / `live_records_provider()`
    onto the current thread's active TLS stacks, unconditionally restoring prior
    state on exit without mutating shared `pcb_data` across threads
    (Codex P40-H1, P41-H1, P65-H3, P65-H4, P66-M2, P66-M3)."""
    import copy as _copy_pin
    _pcb_rec = None
    if pcb_data is not None:
        _existing_rec = None
        _pin_oid = _pcb_pin_owner_id(pcb_data)
        for _er in reversed(getattr(_PCB_REC_TLS, 'stack', None) or ()):
            if _er.get('pcb_id') == _pin_oid:
                _existing_rec = _er
                break
        _rb_pin = (
            _existing_rec.get('pcb_raw_bytes') if _existing_rec is not None
            else getattr(pcb_data, '_wave86_raw_bytes', None)
        )
        _lrp_pin = getattr(pcb_data, 'live_records_provider', None)
        if _existing_rec is not None or isinstance(_rb_pin, (bytes, bytearray)) or callable(_lrp_pin):
            _src_p = getattr(pcb_data, 'source_path', None) or ''
            _dst_p = (snapshot.get('dst_path_abs') if isinstance(snapshot, dict) else '') or ''
            _src_abs = os.path.abspath(_src_p) if _src_p else ''
            _src_real = os.path.realpath(_src_p) if _src_p else ''
            _dst_abs = os.path.abspath(_dst_p) if _dst_p else ''
            _dst_real = os.path.realpath(_dst_p) if _dst_p else ''
            if _existing_rec is not None:
                _has_live_snap = bool(_existing_rec.get('has_live_records_snapshot'))
                _live_snap = _existing_rec.get('live_records_snapshot')
            else:
                _has_live_snap = False
                _live_snap = None
                if callable(_lrp_pin):
                    try:
                        _lv_once = _lrp_pin()
                        if isinstance(_lv_once, dict):
                            _has_live_snap = True
                            _live_snap = _copy_pin.deepcopy(_lv_once)
                    except Exception:
                        _has_live_snap = False
                        _live_snap = None
            _pcb_rec = {
                'pinned': True,
                'pcb_id': _pin_oid,
                'pcb_raw_bytes': bytes(_rb_pin) if isinstance(_rb_pin, (bytes, bytearray)) else None,
                'has_live_records_snapshot': _has_live_snap,
                'live_records_snapshot': _live_snap,
                'pcb_source_abs': _src_abs,
                'pcb_source_real': _src_real,
                'pcb_base_abs': os.path.splitext(_src_abs)[0] if _src_abs else '',
                'pcb_base_real': os.path.splitext(_src_real)[0] if _src_real else '',
                'dst_path_abs': _dst_abs,
                'dst_path_real': _dst_real,
                'dst_base_abs': os.path.splitext(_dst_abs)[0] if _dst_abs else '',
                'dst_base_real': os.path.splitext(_dst_real)[0] if _dst_real else '',
            }
    if snapshot is None and _pcb_rec is None:
        yield
        return
    _stack = None
    _snap_entry = None
    if snapshot is not None:
        _stack = getattr(_PRO_SNAP_TLS, 'stack', None)
        if _stack is None:
            _stack = []
            _PRO_SNAP_TLS.stack = _stack
        _snap_entry = (_pcb_pin_owner_id(pcb_data), snapshot)
        _stack.append(_snap_entry)
    _rec_stack = None
    if _pcb_rec is not None:
        _rec_stack = getattr(_PCB_REC_TLS, 'stack', None)
        if _rec_stack is None:
            _rec_stack = []
            _PCB_REC_TLS.stack = _rec_stack
        _rec_stack.append(_pcb_rec)
    try:
        yield
    finally:
        if _rec_stack is not None:
            if _rec_stack and _rec_stack[-1] is _pcb_rec:
                _rec_stack.pop()
            else:
                try:
                    _rec_stack.remove(_pcb_rec)
                except ValueError:
                    pass
        if _stack is not None and _snap_entry is not None:
            if _stack and _stack[-1] is _snap_entry:
                _stack.pop()
            else:
                try:
                    _stack.remove(_snap_entry)
                except ValueError:
                    pass


def load_destination_project_snapshot(
    pcb_data,
    dst_path: str = '',
    *,
    rebound_rules=None,
) -> Tuple[Optional[dict], bool]:
    """Capture ONE immutable destination `.kicad_pro` (+ KiCad 6/7 legacy board
    netclass fallback) snapshot for the duration of an invocation (Codex P40-H1,
    P40-H3, P40-M2).

    Validates ALL 9 numeric class properties + priority + assignment/pattern
    containers up front and derives clearances, memberships, class definitions,
    and board minimums from the exact same bytes. Returns `(snapshot, is_invalid)`."""
    import fnmatch as _fnm_sn
    import hashlib as _hl_sn
    import json as _json_sn
    import math as _m_sn

    _dp = dst_path or (getattr(pcb_data, 'source_path', '') if pcb_data is not None else '') or ''
    _dp_abs = os.path.abspath(_dp) if _dp else ''

    # Reuse already-pinned invocation snapshot BEFORE touching the filesystem!
    _pinned = get_pinned_project_snapshot(pcb_data, _dp)
    if isinstance(_pinned, dict):
        return _pinned, bool(_pinned.get('invalid', False))

    # Codex P43-M2 & P43-H6: pre-stat BOTH `.kicad_pro` and `.kicad_dru` strictly
    # BEFORE reading either file, failing closed on PermissionError / non-ENOENT
    # stat errors and detecting cross-file generation tears after both reads!
    _dpro = ''
    _has_dpro = False
    _st_pro_pre = None
    _ddru_pre = ''
    _has_ddru_pre = False
    _st_dru_pre = None
    if _dp:
        _dpro, _has_dpro, _st_pro_pre, _pro_stat_err = resolve_sibling_project_file_strict(_dp, '.kicad_pro')
        if _pro_stat_err:
            return None, True
        _ddru_pre, _has_ddru_pre, _st_dru_pre, _dru_stat_err = resolve_sibling_project_file_strict(_dp, '.kicad_dru')
        if _dru_stat_err:
            return None, True
    _dpro_abs = os.path.abspath(_dpro) if (_has_dpro and _dpro) else ''

    nets: Dict[int, str] = {}
    for nid, net in (getattr(pcb_data, 'nets', None) or {}).items():
        nm = getattr(net, 'name', None)
        if nm:
            nets[int(nid)] = str(nm)

    classes: Dict[str, Dict[str, float]] = {}
    assign_all: Dict[str, List[str]] = {}
    pats: List[Tuple[str, str]] = []
    board_min: Dict[str, float] = {}
    board_rules: Dict[str, float] = {}
    pro_raw: dict = {}
    pro_raw_bytes: Optional[bytes] = None
    tool_ns: dict = {}
    pro_digest = b''
    pro_loaded = False
    has_pro_net_settings = False

    if _dpro_abs:
        try:
            with open(_dpro_abs, 'rb') as _f:
                _raw_b = _f.read()
            pro_raw_bytes = _raw_b
            pro_digest = _hl_sn.sha256(_raw_b).digest()
            _pro = _json_sn.loads(_raw_b.decode('utf-8'))
        except Exception:
            return None, True
        if not isinstance(_pro, dict):
            return None, True
        pro_loaded = True
        _ns_raw = _pro.get('net_settings')
        if _ns_raw is not None and not isinstance(_ns_raw, dict):
            return None, True
        _ns = _ns_raw if isinstance(_ns_raw, dict) else {}
        _raw_cls = _ns.get('classes')
        _raw_na = _ns.get('netclass_assignments')
        _raw_np = _ns.get('netclass_patterns')
        if _raw_cls is not None and not isinstance(_raw_cls, list):
            return None, True
        if _raw_na is not None and not isinstance(_raw_na, dict):
            return None, True
        if _raw_np is not None and not isinstance(_raw_np, list):
            return None, True
        has_pro_net_settings = bool(_raw_cls or _raw_na or _raw_np)
        for _c in (_raw_cls or ()):
            if not isinstance(_c, dict):
                return None, True
            _cn = _c.get('name', 'Default')
            if not isinstance(_cn, str) or not _cn:
                return None, True
            _dd: Dict[str, float] = {}
            for _dk in _PRO_NUM_PROPS:
                if _dk not in _c or _c.get(_dk) is None:
                    continue
                _dv = _c.get(_dk)
                if isinstance(_dv, bool) or not isinstance(_dv, (int, float)):
                    return None, True
                try:
                    _fdv = float(_dv)
                except (TypeError, ValueError, OverflowError):
                    return None, True
                if not _m_sn.isfinite(_fdv) or _fdv < 0.0:
                    return None, True
                _dd[_dk] = _fdv
            _pr_val, _pr_inv = parse_class_priority(
                _c.get('priority', 2147483647 if _cn == 'Default' else 0),
                2147483647 if _cn == 'Default' else 0,
            )
            if _pr_inv or _pr_val is None:
                return None, True
            _dd['priority'] = _pr_val
            classes[_cn] = _dd
        if isinstance(_raw_na, dict):
            for _nn, _cl in _raw_na.items():
                if not isinstance(_nn, str):
                    return None, True
                if isinstance(_cl, list):
                    if any(x is not None and not isinstance(x, str) for x in _cl):
                        return None, True
                    assign_all[_nn] = [x for x in _cl if x]
                elif isinstance(_cl, str) and _cl:
                    assign_all[_nn] = [_cl]
                elif _cl is not None and _cl != '':
                    return None, True
        for _pe in (_raw_np or ()):
            if not isinstance(_pe, dict):
                return None, True
            _pnc = _pe.get('netclass')
            if _pnc:
                if not isinstance(_pnc, str):
                    return None, True
                _ppat = _pe.get('pattern', '')
                if not isinstance(_ppat, str):
                    return None, True
                pats.append((_ppat, _pnc))
        pro_raw = _pro
        _tns = _pro.get('kicad_routing_tools')
        if isinstance(_tns, dict):
            tool_ns = _tns
        # Codex P41-M4: strictly validate nested board/design_settings/rules containers
        _board_raw = _pro.get('board')
        if _board_raw is not None and not isinstance(_board_raw, dict):
            return None, True
        _ds_raw = _board_raw.get('design_settings') if isinstance(_board_raw, dict) else None
        if _ds_raw is not None and not isinstance(_ds_raw, dict):
            return None, True
        _rules_raw = _ds_raw.get('rules') if isinstance(_ds_raw, dict) else None
        if _rules_raw is not None and not isinstance(_rules_raw, dict):
            return None, True
        _rules_b = _rules_raw if isinstance(_rules_raw, dict) else {}
        for _rk, _rv in _rules_b.items():
            if not isinstance(_rk, str):
                return None, True
            if _rk.startswith('min_'):
                if _rv is None:
                    continue
                # Codex P42-M2: strictly validate recognized `min_*` board minimums!
                if isinstance(_rv, bool) or not isinstance(_rv, (int, float)):
                    return None, True
                try:
                    _frv = float(_rv)
                except (TypeError, ValueError, OverflowError):
                    return None, True
                if not _m_sn.isfinite(_frv) or _frv < 0.0:
                    return None, True
                board_rules[_rk] = _frv
                if _frv > 0.0:
                    board_min[_rk] = _frv
            elif isinstance(_rv, (int, float)) and not isinstance(_rv, bool):
                try:
                    _frv = float(_rv)
                except (TypeError, ValueError, OverflowError):
                    continue
                if _m_sn.isfinite(_frv) and _frv >= 0.0:
                    board_rules[_rk] = _frv

    # Codex P39-H3 & P40-H3: whenever project class definitions are absent
    # (absent .kicad_pro, `{}`, board-only, OR assignment-only / pattern-only),
    # load legacy KiCad 6/7 board `(net_class ...)` blocks and merge them with
    # any project assignments/patterns! Never swallow a legacy board read error.
    _used_legacy_nc = False
    if not classes and _dp:
        _leg_cls, _leg_assign, _leg_inv = _read_legacy_board_netclasses_strict(_dp)
        if _leg_inv:
            return None, True
        if _leg_cls or _leg_assign:
            _used_legacy_nc = True
            if _leg_cls:
                classes = _leg_cls
            for _lnm, _lcls in _leg_assign.items():
                _cur = assign_all.setdefault(_lnm, [])
                for _lc in _lcls:
                    if _lc not in _cur:
                        _cur.append(_lc)

    # Compute order-independent memberships & non-Default net clearances once!
    _lit_m: Dict[str, List[str]] = {}
    _glob_m = []
    for _pat, _cn in pats:
        if not _pat:
            continue
        if '*' in _pat or '?' in _pat or '[' in _pat:
            try:
                _glob_m.append((re.compile(_fnm_sn.translate(_pat)).match, _cn))
            except Exception:
                pass
        else:
            _lit_m.setdefault(_pat, []).append(_cn)

    memberships: Dict[int, frozenset] = {}
    unresolved_net_names = set()
    raw_nc: Dict[int, float] = {}
    _dflt_clr = (classes.get('Default') or {}).get('clearance')
    for _nid, _nm in nets.items():
        _cand = set(assign_all.get(_nm, ()))
        if _nm in _lit_m:
            _cand.update(_lit_m[_nm])
        for _gm, _cn in _glob_m:
            if _gm(_nm):
                _cand.add(_cn)
        for _cn in _cand:
            if _cn != 'Default' and _cn not in classes:
                unresolved_net_names.add(_nm)
        _valid_cand = {c for c in _cand if c in classes or c == 'Default'}
        if _valid_cand:
            memberships[_nid] = frozenset(_valid_cand)
        _clrs = []
        for _cn in _cand:
            if _cn == 'Default':
                continue
            _cdict = classes.get(_cn)
            if isinstance(_cdict, dict):
                _cv = _cdict.get('clearance')
                if _cv is None and _dflt_clr is not None:
                    _cv = _dflt_clr
                if _cv is not None:
                    _clrs.append(float(_cv))
        if _clrs:
            raw_nc[_nid] = max(_clrs)

    # Codex P42-H6 & P42-M3: capture & structurally validate sibling `.kicad_dru`
    # ONCE into immutable bytes alongside `.kicad_pro` so every downstream DRU
    # consumer AND `carry_input_siblings` use the exact same validated bytes!
    _ddru_abs = ''
    _has_ddru = False
    _dru_raw_bytes: Optional[bytes] = None
    _dru_text: Optional[str] = None
    _dru_digest = b''
    if _dp:
        _ddru = _ddru_pre
        _has_ddru_f = _has_ddru_pre
        if _has_ddru_f and _ddru:
            _ddru_abs = os.path.abspath(_ddru)
            try:
                with open(_ddru_abs, 'rb') as _df_sn:
                    _dru_raw_bytes = _df_sn.read()
                _dru_digest = _hl_sn.sha256(_dru_raw_bytes).digest()
                _dru_text = _dru_raw_bytes.decode('utf-8')
                from design_rules import validate_dru_structure as _val_dru_sn
                _val_dru_sn(_dru_text)
                _has_ddru = True
            except Exception:
                return None, True
        # Codex P43-H6: post-stat BOTH siblings to detect cross-file generation
        # tears (e.g. A->B switch between reading `.kicad_pro` and `.kicad_dru`).
        # Single-sibling boards (`not _two_file`) already captured one atomic
        # generation in a single open; whenever both siblings are involved
        # before or after, ANY stat change on either sibling fails closed!
        _, _has_pro_post, _st_pro_post, _pro_post_err = resolve_sibling_project_file_strict(_dp, '.kicad_pro')
        _, _has_dru_post, _st_dru_post, _dru_post_err = resolve_sibling_project_file_strict(_dp, '.kicad_dru')
        if _pro_post_err or _dru_post_err:
            return None, True
        # Codex P43-H6 & P60-H3: reject ANY pre->post stat/presence divergence on
        # either sibling (even when only one sibling exists or appeared/disappeared)!
        if _st_pro_pre != _st_pro_post or _st_dru_pre != _st_dru_post:
            return None, True

    _pcb_sp = (getattr(pcb_data, 'source_path', '') if pcb_data is not None else '') or ''
    snap = {
        'dst_path_abs': _dp_abs,
        'dst_path_real': os.path.realpath(_dp) if _dp else '',
        'pcb_source_abs': os.path.abspath(_pcb_sp) if _pcb_sp else '',
        'pcb_source_real': os.path.realpath(_pcb_sp) if _pcb_sp else '',
        'pro_path': _dpro_abs,
        'pro_path_real': os.path.realpath(_dpro_abs) if _dpro_abs else '',
        'pro_digest': pro_digest,
        'pro_loaded': pro_loaded,
        'pro_raw_bytes': pro_raw_bytes,
        'has_dru': _has_ddru,
        'dru_path': _ddru_abs,
        'dru_path_real': os.path.realpath(_ddru_abs) if _ddru_abs else '',
        'dru_text': _dru_text,
        'dru_raw_bytes': _dru_raw_bytes,
        'dru_digest': _dru_digest,
        'has_pro_net_settings': has_pro_net_settings,
        'used_legacy_nc': _used_legacy_nc,
        # Codex P41-H4: authority requires resolved class definitions, NOT
        # merely dangling assignment/pattern entries with empty `classes`!
        'has_authoritative_nc': bool(classes),
        'unresolved_net_names': frozenset(unresolved_net_names),
        'classes': {k: dict(v) for k, v in classes.items()},
        'assignments': {k: list(v) for k, v in assign_all.items()},
        'patterns': list(pats),
        'board_min': dict(board_min),
        'board_rules': dict(board_rules),
        'pro_raw': pro_raw,
        'tool_namespace': tool_ns,
        'memberships': dict(memberships),
        'net_clearances': dict(raw_nc),
        'invalid': False,
    }
    return snap, False


def resolve_destination_net_clearances(
    pcb_data,
    dst_path: str = '',
    *,
    rebound_rules=None,
    clamp_netclasses: bool = False,
    clearance_ceiling: Optional[float] = None,
    snapshot: Optional[dict] = None,
) -> Tuple[Dict[int, float], bool]:
    """Canonical destination `.kicad_pro` (+ legacy board fallback) netclass
    clearance resolver shared by `repair_planes.py` and `plane_region_connector.py`
    (Codex P38-H1, P38-H2, P39-H3, P40-H1, P40-H3, P40-M2)."""
    if snapshot is None:
        snapshot, _inv = load_destination_project_snapshot(
            pcb_data, dst_path, rebound_rules=rebound_rules,
        )
        if _inv or snapshot is None:
            return {}, True
    _out = dict(snapshot.get('net_clearances') or {})
    # Codex P41-H4: if destination project had assignment/pattern references to
    # classes absent locally (unresolved_net_names) and rebound forwarded rules
    # define those classes, enrich `_out` from `rebound_rules` so clearances
    # match `rebound_rules.class_value(nid, 'clearance')` consistently!
    _unres_nms = snapshot.get('unresolved_net_names') or ()
    if rebound_rules is not None and _unres_nms and hasattr(rebound_rules, 'class_value'):
        _rb_classes = getattr(rebound_rules, 'classes', None) or {}
        _rb_mems = getattr(rebound_rules, 'memberships', None) or {}
        for _nid_u, _net_u in (getattr(pcb_data, 'nets', None) or {}).items():
            _nm_u = getattr(_net_u, 'name', None)
            if not _nm_u or _nm_u not in _unres_nms:
                continue
            _m_u = _rb_mems.get(int(_nid_u), ())
            if any(c != 'Default' and c in _rb_classes for c in _m_u):
                _cv_u = rebound_rules.class_value(int(_nid_u), 'clearance')
                if isinstance(_cv_u, (int, float)) and _cv_u > 0.0:
                    _prev_u = _out.get(int(_nid_u))
                    if _prev_u is None or float(_cv_u) > _prev_u:
                        _out[int(_nid_u)] = float(_cv_u)
    if clamp_netclasses and clearance_ceiling is not None:
        _ceil = float(clearance_ceiling)
        _out = {k: min(v, _ceil) for k, v in _out.items()}
    return _out, False


def stamp_net_clearance_ownership(
    config,
    *,
    caller_nc: Optional[Dict[int, float]] = None,
    pro_nc: Optional[Dict[int, float]] = None,
    pro_stem: str = '',
    pro_stems: Optional[Dict[int, str]] = None,
) -> None:
    """Track destination `.kicad_pro`-derived netclass clearances separately from
    genuine caller `net_clearances` floors, with per-net originating project
    stems so partial-destination multi-hop forwarding retains each net's true
    originating stem (Codex P39-M2, P40-H4, P40-M1, P42-H3)."""
    if config is None:
        return
    try:
        _p_nc = dict(pro_nc or {})
        _p_stem = str(pro_stem or '')
        _p_stems: Dict[int, str] = {}
        if isinstance(pro_stems, dict):
            for _sk, _sv in pro_stems.items():
                if _sv:
                    _p_stems[int(_sk)] = str(_sv)
        for _pk in _p_nc:
            if int(_pk) not in _p_stems and _p_stem:
                _p_stems[int(_pk)] = _p_stem
        config._wave86_nc_caller = dict(caller_nc or {})
        config._wave86_nc_pro = _p_nc
        config._wave86_nc_snap = dict(getattr(config, 'net_clearances', None) or {})
        config._wave86_nc_pro_stem = _p_stem
        config._wave86_nc_pro_stems = _p_stems
    except Exception:
        pass


def resolve_caller_net_clearances_split(
    config,
    *,
    dst_stem: str = '',
    dst_has_pro: bool = False,
    dst_unresolved_names=(),
    forwarded_nc_arg: Optional[dict] = None,
) -> Tuple[Dict[int, float], Dict[int, float], str, bool]:
    """Extract inherited `net_clearances` split into `(caller_owned, inherited_pro,
    inherited_pro_stem, is_invalid)` so multi-hop repair/anchor chains preserve
    original project provenance (Codex P39-M2, P40-H4, P40-M1, P41-H4, P41-M2)."""
    if config is None:
        if forwarded_nc_arg is not None:
            cm, inv = _parse_nc_map_safe(forwarded_nc_arg)
            return cm, {}, {}, inv
        return {}, {}, {}, False
    raw = getattr(config, 'net_clearances', None)
    live: Dict[int, float] = {}
    if raw is not None:
        live, inv = _parse_nc_map_safe(raw)
        if inv:
            return {}, {}, {}, True
    fwd_clean: Optional[Dict[int, float]] = None
    if forwarded_nc_arg is not None:
        fwd_clean, finv = _parse_nc_map_safe(forwarded_nc_arg)
        if finv:
            return {}, {}, {}, True
    if not hasattr(config, '_wave86_nc_snap'):
        out = dict(live)
        if fwd_clean is not None:
            for k, v in fwd_clean.items():
                prev = out.get(k)
                if prev is None or v > prev:
                    out[k] = v
        return out, {}, {}, False

    saved_caller = dict(getattr(config, '_wave86_nc_caller', None) or {})
    saved_pro = dict(getattr(config, '_wave86_nc_pro', None) or {})
    saved_snap = dict(getattr(config, '_wave86_nc_snap', None) or {})
    pro_stem = str(getattr(config, '_wave86_nc_pro_stem', '') or '')
    saved_pro_stems = dict(getattr(config, '_wave86_nc_pro_stems', None) or {})
    unresolved_set = set(dst_unresolved_names or ())
    src_net_names = getattr(config, '_source_net_names', None)
    if not isinstance(src_net_names, dict) or not src_net_names:
        _r_o = getattr(config, 'rules', None)
        src_net_names = getattr(_r_o, 'net_names', None) if _r_o is not None else None
    src_net_names = src_net_names if isinstance(src_net_names, dict) else {}

    def _origin_stem_for(k: int) -> str:
        st = saved_pro_stems.get(k)
        return str(st) if st else pro_stem

    def _keep_pro_key(k: int) -> bool:
        k_stem = _origin_stem_for(k)
        k_diff = bool(k_stem and dst_stem and k_stem != dst_stem)
        if not k_diff:
            return False
        if not dst_has_pro:
            return True
        if unresolved_set:
            nm = src_net_names.get(k)
            if nm and nm in unresolved_set:
                return True
        return False

    caller_out: Dict[int, float] = {}
    pro_out: Dict[int, float] = {}
    pro_stems_out: Dict[int, str] = {}

    def _ingest_map(m: Dict[int, float]) -> None:
        for k, v in m.items():
            if k not in saved_snap or abs(float(saved_snap[k]) - float(v)) > 1e-12:
                prev = caller_out.get(k)
                if prev is None or v > prev:
                    caller_out[k] = v
            else:
                if k in saved_caller:
                    cv = float(saved_caller[k])
                    prev = caller_out.get(k)
                    if prev is None or cv > prev:
                        caller_out[k] = cv
                if k in saved_pro and _keep_pro_key(k):
                    pv = float(saved_pro[k])
                    prev_p = pro_out.get(k)
                    if prev_p is None or pv > prev_p:
                        pro_out[k] = pv
                        _ks = _origin_stem_for(k)
                        if _ks:
                            pro_stems_out[k] = _ks

    _ingest_map(live)
    if fwd_clean is not None:
        _ingest_map(fwd_clean)
    return caller_out, pro_out, pro_stems_out, False


def resolve_caller_net_clearances(
    config,
    *,
    dst_stem: str = '',
    dst_has_pro: bool = False,
    dst_unresolved_names=(),
    forwarded_nc_arg: Optional[dict] = None,
) -> Tuple[Dict[int, float], bool]:
    """Combined caller + kept-inherited-project `net_clearances` map."""
    c_map, p_map, _p_stem, inv = resolve_caller_net_clearances_split(
        config,
        dst_stem=dst_stem,
        dst_has_pro=dst_has_pro,
        dst_unresolved_names=dst_unresolved_names,
        forwarded_nc_arg=forwarded_nc_arg,
    )
    if inv:
        return {}, True
    out = dict(c_map)
    for k, v in p_map.items():
        prev = out.get(k)
        if prev is None or v > prev:
            out[k] = v
    return out, False


def _config_has_general_id_maps(config) -> bool:
    if config is None:
        return False
    for attr in ('net_clearances', 'power_net_widths', 'net_track_widths',
                 'netclass_width_floors', 'net_via_sizes', 'net_layer_widths',
                 'coplanar_net_ids', 'coupled_pair_clearances'):
        if getattr(config, attr, None):
            return True
    return False


def record_config_source_nets(
    config,
    pcb_data,
    source_path: str = '',
    *,
    family: str = 'general',
) -> None:
    """Atomically replace or invalidate source net identity metadata on `config`
    per map family so `install_layer_clearances` on board B NEVER corrupts an
    inherited track map's board A identity (Codex P36-H4, P38-H4, P39-H2, P40-H2)."""
    if config is None:
        return
    sp = source_path or (getattr(pcb_data, 'source_path', '') if pcb_data is not None else '') or ''
    sn: Dict[int, str] = {}
    if pcb_data is not None:
        nets = getattr(pcb_data, 'nets', None) or {}
        for nid, net in nets.items():
            nm = getattr(net, 'name', None)
            if nm:
                sn[int(nid)] = str(nm)
    elif sp:
        sn = _scan_pcb_net_names_fast(sp)
    _new_sp_abs = os.path.abspath(sp) if sp else ''

    # Codex P42-H4 & P43-H1: if config ALREADY holds general OR track ID-keyed
    # maps WITHOUT a dedicated source identity, promote existing `config.rules.net_names`
    # BEFORE installing unrelated layer or track state for another board!
    _has_trk_maps = bool(
        getattr(config, 'track_clearances', None)
        or getattr(config, 'track_partner_clearances', None)
    )
    if family == 'layer' and _has_trk_maps:
        _cur_trk_sn = getattr(config, '_track_source_net_names', None)
        if not (isinstance(_cur_trk_sn, dict) and _cur_trk_sn):
            _cur_rules_t = getattr(config, 'rules', None)
            if _cur_rules_t is None and hasattr(config, '_wave86_caller_rules'):
                _cur_rules_t = getattr(config, '_wave86_caller_rules')
            _cur_rn_t = getattr(_cur_rules_t, 'net_names', None) if _cur_rules_t is not None else None
            if isinstance(_cur_rn_t, dict) and _cur_rn_t:
                try:
                    config._track_source_net_names = {int(k): str(v) for k, v in _cur_rn_t.items() if v}
                    config._track_source_net_names_invalid = False
                    _rt_src = str(getattr(_cur_rules_t, 'source', '') or '')
                    if _rt_src:
                        config._track_source_board_path = os.path.abspath(_rt_src)
                except Exception:
                    pass
    if family in ('layer', 'track') and _config_has_general_id_maps(config):
        _cur_gen_sn = getattr(config, '_source_net_names', None)
        if not (isinstance(_cur_gen_sn, dict) and _cur_gen_sn):
            _cur_rules_obj = getattr(config, 'rules', None)
            if _cur_rules_obj is None and hasattr(config, '_wave86_caller_rules'):
                _cur_rules_obj = getattr(config, '_wave86_caller_rules')
            _cur_rn = getattr(_cur_rules_obj, 'net_names', None) if _cur_rules_obj is not None else None
            if isinstance(_cur_rn, dict) and _cur_rn:
                try:
                    config._source_net_names = {int(k): str(v) for k, v in _cur_rn.items() if v}
                    config._source_net_names_invalid = False
                    _r_src = str(getattr(_cur_rules_obj, 'source', '') or '')
                    if _r_src:
                        config._source_board_path = os.path.abspath(_r_src)
                except Exception:
                    pass
            elif family == 'layer':
                return
    if family == 'layer' and _has_trk_maps and not _config_has_general_id_maps(config):
        # Track maps exist without general maps: never stamp layer-install board B
        # onto `_source_net_names` (which track-family fallback would read if
        # `_track_source_net_names` was absent)!
        return

    if family == 'track':
        _prev_tsp = str(getattr(config, '_track_source_board_path', '') or '')
        try:
            if sn:
                config._track_source_net_names = sn
                config._track_source_net_names_invalid = False
            else:
                if hasattr(config, '_track_source_net_names'):
                    delattr(config, '_track_source_net_names')
                config._track_source_net_names_invalid = bool(
                    _new_sp_abs or (_prev_tsp and _prev_tsp != _new_sp_abs)
                )
            if _new_sp_abs:
                config._track_source_board_path = _new_sp_abs
            elif hasattr(config, '_track_source_board_path'):
                delattr(config, '_track_source_board_path')
        except Exception:
            pass
        # Also populate general identity if not yet set for another board!
        _existing_gen = getattr(config, '_source_net_names', None)
        if not _existing_gen or not _config_has_general_id_maps(config):
            family = 'general'
        else:
            return

    if family == 'layer':
        # Layer clearances are layer-name-keyed (NOT net-ID-keyed): never
        # overwrite an existing board's net-ID identity if config already holds
        # net-ID-keyed maps from another board (Codex P40-H2)!
        _existing_gen = getattr(config, '_source_net_names', None)
        if _existing_gen and (_config_has_general_id_maps(config) or getattr(config, 'track_clearances', None) or getattr(config, 'track_partner_clearances', None)):
            return
        if not sn:
            return

    _prev_sp = str(getattr(config, '_source_board_path', '') or '')
    try:
        if sn:
            config._source_net_names = sn
            config._source_net_names_invalid = False
        else:
            if hasattr(config, '_source_net_names'):
                delattr(config, '_source_net_names')
            config._source_net_names_invalid = bool(
                _new_sp_abs or (_prev_sp and _prev_sp != _new_sp_abs)
            )
    except Exception:
        pass
    try:
        if _new_sp_abs:
            config._source_board_path = _new_sp_abs
        elif hasattr(config, '_source_board_path'):
            delattr(config, '_source_board_path')
    except Exception:
        pass


def resolve_config_net_id_remap(
    config,
    pcb_data,
    *,
    dst_path: str = '',
    inherited_ids=(),
    inherited_pairs=(),
    family: str = 'general',
) -> Tuple[Optional[Dict[int, int]], bool]:
    """Canonical source->destination net-ID translation with strict coverage
    validation (Codex P36-H4).

    Returns `(src_to_dst, is_invalid)`:
      - `is_invalid=True`: duplicate net names, conflicting source metadata, or
        cross-board inherited constraint key(s) whose source net identity cannot
        be established -> caller MUST fail closed (`invalid_config`).
      - `src_to_dst=None, is_invalid=False`: same-board identity established;
        preserve original net IDs untouched.
      - `src_to_dst=dict, is_invalid=False`: verified cross-board translation
        covering EVERY inherited key in `inherited_ids` / `inherited_pairs`."""
    dst_names: Dict[int, str] = {}
    dst_by_name: Dict[str, int] = {}
    for nid, net in (getattr(pcb_data, 'nets', None) or {}).items():
        nm = getattr(net, 'name', None)
        if nm:
            nm_s = str(nm)
            if nm_s in dst_by_name:
                return None, True
            dst_names[int(nid)] = nm_s
            dst_by_name[nm_s] = int(nid)

    if config is None:
        return None, False

    _req_pre = bool(inherited_ids or inherited_pairs)
    if not _req_pre:
        return None, False
    if family == 'track':
        if _req_pre and getattr(config, '_track_source_net_names_invalid', False):
            return None, True
        if _req_pre and not hasattr(config, '_track_source_net_names') and getattr(config, '_source_net_names_invalid', False):
            return None, True
    else:
        if _req_pre and getattr(config, '_source_net_names_invalid', False):
            return None, True

    rules_obj = getattr(config, 'rules', None)
    if rules_obj is None and hasattr(config, '_wave86_caller_rules'):
        rules_obj = getattr(config, '_wave86_caller_rules')

    # Codex P40-H2 & P41-M1: prefer the dedicated family net-identity map when
    # present (`_track_source_net_names` for track family, `_source_net_names`
    # for general family) so an unrelated `install_layer_clearances(..., board_b)`
    # attaching board B's `rules.net_names` never conflicts with board A's ID-keyed maps!
    src_names: Dict[int, str] = {}
    _trk_sn = getattr(config, '_track_source_net_names', None)
    _gen_sn = getattr(config, '_source_net_names', None)
    if family == 'track' and isinstance(_trk_sn, dict) and _trk_sn:
        _raw_maps = (_trk_sn,)
    elif isinstance(_gen_sn, dict) and _gen_sn:
        _raw_maps = (_gen_sn,)
    else:
        _raw_maps = (
            getattr(rules_obj, 'net_names', None) if rules_obj is not None else None,
        )
    for raw_map in _raw_maps:
        if not isinstance(raw_map, dict) or not raw_map:
            continue
        seen_nms: Dict[str, int] = {}
        for k, v in raw_map.items():
            if not v:
                continue
            ki = _parse_int_net_id_safe(k)
            if ki is None:
                return None, True
            nm_s = str(v)
            if nm_s in seen_nms and seen_nms[nm_s] != ki:
                return None, True
            seen_nms[nm_s] = ki
            if ki in src_names and src_names[ki] != nm_s:
                return None, True
            src_names[ki] = nm_s
    if len(set(src_names.values())) != len(src_names):
        return None, True

    req_ids = set()
    for k in (inherited_ids or ()):
        ki = _parse_int_net_id_safe(k)
        if ki is None:
            return None, True
        req_ids.add(ki)
    for pk in (inherited_pairs or ()):
        if isinstance(pk, (frozenset, set, tuple, list)) and len(pk) == 2:
            for k in pk:
                ki = _parse_int_net_id_safe(k)
                if ki is None:
                    return None, True
                req_ids.add(ki)

    src_stems = set()
    _stem_cands = (
        (getattr(config, '_track_source_board_path', ''),)
        if (family == 'track' and getattr(config, '_track_source_board_path', ''))
        else (
            getattr(config, '_source_board_path', ''),
            getattr(config, '_wave86_rules_origin_stem', ''),
            getattr(rules_obj, 'dru_path', '') if rules_obj is not None else '',
            getattr(rules_obj, 'source', '') if rules_obj is not None else '',
            getattr(rules_obj, '_pro_source_path', '') if rules_obj is not None else '',
        )
    )
    for p in _stem_cands:
        st = _project_stem(str(p or ''))
        if st:
            src_stems.add(st)
    _tc_st = resolve_track_clearance_state(config)
    _lc_st = resolve_layer_clearance_state(config)
    for st_raw in (_tc_st.get('dru_stem', ''), _lc_st.get('dru_stem', '')):
        st = _project_stem(str(st_raw or ''))
        if st:
            src_stems.add(st)
    dst_stem = _project_stem(str(dst_path or getattr(pcb_data, 'source_path', '') or ''))
    diff_stem = bool(dst_stem and any(st != dst_stem for st in src_stems))

    # Codex P37-H3 & P38-H4:
    # 1) When `src_names` is non-empty and NOT an exact complete match of
    #    `dst_names` (e.g. partial metadata `{2: 'DATA_N'}` or same-stem
    #    renumbering `1 -> 4` where old ID 1 disappeared from `dst_names`),
    #    require EVERY inherited key `k in req_ids` to be covered in `src_names`
    #    and present in `dst_by_name` -- never take the unchanged-ID shortcut!
    # 2) When `src_names` is empty on a forwarded DRU map (`dru_forwarded=True`)
    #    with inherited keys, identity cannot be established -> fail closed!
    if src_names:
        if src_names != dst_names:
            for k in req_ids:
                if k not in src_names:
                    return None, True
    elif req_ids and _tc_st.get('dru_forwarded'):
        return None, True

    src_agrees_with_dst = all(dst_names.get(sid) == snm for sid, snm in src_names.items())

    # Same-board identity established -> keep original net IDs untouched!
    if (not diff_stem) and src_agrees_with_dst:
        if src_names and src_names != dst_names:
            for k in req_ids:
                if src_names.get(k) not in dst_by_name:
                    return None, True
        return None, False

    # Cross-board or renumbered board: EVERY inherited constraint key MUST have
    # a known source net identity AND resolve to a real destination net (Codex
    # P36-H4, P37-M1) -- never silently discard unmappable or renamed floors!
    for k in req_ids:
        if k not in src_names:
            return None, True

    if not req_ids and not src_names:
        return None, False

    s2d = {sid: dst_by_name[snm] for sid, snm in src_names.items() if snm in dst_by_name}
    for k in req_ids:
        if k not in s2d:
            return None, True
    for pk in (inherited_pairs or ()):
        if isinstance(pk, (frozenset, set, tuple, list)) and len(pk) == 2:
            a_i = _parse_int_net_id_safe(tuple(pk)[0])
            b_i = _parse_int_net_id_safe(tuple(pk)[1])
            if a_i not in s2d or b_i not in s2d or s2d[a_i] == s2d[b_i]:
                return None, True
    if src_names == dst_names and all(s2d.get(k) == k for k in req_ids):
        return None, False
    return s2d, False


def remap_net_id_map(d, src_to_dst: Optional[Dict[int, int]]):
    """Translate a `{net_id: val}` dict using `src_to_dst` (Codex P35-H1, P36-H4)."""
    if not d:
        return {}
    if src_to_dst is None:
        return dict(d)
    return {src_to_dst[k]: v for k, v in d.items() if k in src_to_dst}


def remap_net_pair_map(d, src_to_dst: Optional[Dict[int, int]]):
    """Translate a `{frozenset({a, b}): val}` dict using `src_to_dst` (Codex P35-H1, P36-H4)."""
    if not d:
        return {}
    if src_to_dst is None:
        return dict(d)
    out = {}
    for pk, v in d.items():
        if isinstance(pk, (frozenset, set, tuple, list)) and len(pk) == 2:
            a, b = tuple(pk)
            if a in src_to_dst and b in src_to_dst and src_to_dst[a] != src_to_dst[b]:
                out[frozenset((src_to_dst[a], src_to_dst[b]))] = v
    return out


def remap_net_id_set(s, src_to_dst: Optional[Dict[int, int]]):
    """Translate a set/iterable of net IDs using `src_to_dst` (Codex P35-H1, P36-H4)."""
    if not s:
        return set()
    if src_to_dst is None:
        return set(s)
    return {src_to_dst[k] for k in s if k in src_to_dst}


def _parse_pos_float_safe(v) -> Optional[float]:
    import math as _m_pf
    if v is None or isinstance(v, bool):
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    if not _m_pf.isfinite(fv) or fv <= 0.0:
        return None
    return fv


def validate_sizing_maps_safe(config) -> Tuple[dict, bool]:
    """Validate and normalize ALL per-net / per-layer sizing maps on `config`
    without raising on malformed containers, non-integral/overflow keys, or
    conflicting duplicate canonical keys (Codex P35-M2).
    Returns `(normalized_dict, is_invalid)`."""
    if config is None:
        return {}, False
    out = {}
    invalid = False
    for attr in ('power_net_widths', 'net_track_widths', 'netclass_width_floors'):
        raw = getattr(config, attr, None)
        if raw is None:
            out[attr] = {}
            continue
        if not isinstance(raw, dict):
            return {}, True
        clean = {}
        for k, v in raw.items():
            ki = _parse_int_net_id_safe(k)
            fv = _parse_pos_float_safe(v)
            if ki is None or fv is None:
                return {}, True
            if ki in clean and abs(clean[ki] - fv) > 1e-12:
                return {}, True
            clean[ki] = fv
        out[attr] = clean

    for attr in ('layer_widths', 'coplanar_layer_widths'):
        raw = getattr(config, attr, None)
        if raw is None:
            out[attr] = {}
            continue
        if not isinstance(raw, dict):
            return {}, True
        clean = {}
        for k, v in raw.items():
            if not isinstance(k, str) or not k:
                return {}, True
            fv = _parse_pos_float_safe(v)
            if fv is None:
                return {}, True
            if k in clean and abs(clean[k] - fv) > 1e-12:
                return {}, True
            clean[k] = fv
        out[attr] = clean

    raw_nvs = getattr(config, 'net_via_sizes', None)
    if raw_nvs is None:
        out['net_via_sizes'] = {}
    elif not isinstance(raw_nvs, dict):
        return {}, True
    else:
        clean_nvs = {}
        for k, pair in raw_nvs.items():
            ki = _parse_int_net_id_safe(k)
            if ki is None or not isinstance(pair, (list, tuple)) or len(pair) != 2:
                return {}, True
            vs_i = _parse_pos_float_safe(pair[0])
            vd_i = _parse_pos_float_safe(pair[1])
            if vs_i is None or vd_i is None or vd_i >= vs_i:
                return {}, True
            if ki in clean_nvs and (abs(clean_nvs[ki][0] - vs_i) > 1e-12 or abs(clean_nvs[ki][1] - vd_i) > 1e-12):
                return {}, True
            clean_nvs[ki] = (vs_i, vd_i)
        out['net_via_sizes'] = clean_nvs

    raw_nlw = getattr(config, 'net_layer_widths', None)
    if raw_nlw is None:
        out['net_layer_widths'] = {}
    elif not isinstance(raw_nlw, dict):
        return {}, True
    else:
        clean_nlw = {}
        for k, sub in raw_nlw.items():
            ki = _parse_int_net_id_safe(k)
            if ki is None or not isinstance(sub, dict):
                return {}, True
            csub = {}
            for lk, lv in sub.items():
                if not isinstance(lk, str) or not lk:
                    return {}, True
                fv = _parse_pos_float_safe(lv)
                if fv is None:
                    return {}, True
                if lk in csub and abs(csub[lk] - fv) > 1e-12:
                    return {}, True
                csub[lk] = fv
            if ki in clean_nlw:
                for lk, fv in csub.items():
                    if lk in clean_nlw[ki] and abs(clean_nlw[ki][lk] - fv) > 1e-12:
                        return {}, True
                    clean_nlw[ki][lk] = fv
            else:
                clean_nlw[ki] = csub
        out['net_layer_widths'] = clean_nlw

    raw_cop = getattr(config, 'coplanar_net_ids', None)
    if raw_cop is None:
        out['coplanar_net_ids'] = set()
    elif not isinstance(raw_cop, (set, frozenset, list, tuple)):
        return {}, True
    else:
        clean_cop = set()
        for x in raw_cop:
            xi = _parse_int_net_id_safe(x)
            if xi is None:
                return {}, True
            clean_cop.add(xi)
        out['coplanar_net_ids'] = clean_cop

    raw_pb = getattr(config, 'pour_barriers', None)
    if raw_pb is None:
        out['pour_barriers'] = []
    elif not isinstance(raw_pb, (list, tuple)):
        return {}, True
    else:
        out['pour_barriers'] = list(raw_pb)

    return out, invalid


def stamp_layer_clearance_ownership(
    config,
    *,
    caller_lc: Optional[Dict[str, float]] = None,
    dru_lc: Optional[Dict[str, float]] = None,
    dru_stem: str = '',
    invalid: bool = False,
) -> None:
    """Stamp separated caller vs DRU layer-clearance ownership & provenance onto
    `config` (Codex P27-M4, P28-M2, P29-M5). Fresh valid installations reset
    historical `_lc_invalid` rather than letting stale invalidity stick."""
    if config is None:
        return
    c_lc, c_inv = _parse_lc_map_safe(caller_lc)
    d_lc, d_inv = _parse_lc_map_safe(dru_lc)
    eff, e_inv = _parse_lc_map_safe(getattr(config, 'layer_clearances', None))
    try:
        config._lc_caller_base = c_lc
        config._lc_dru_overlay = d_lc
        config._lc_dru_stem = str(dru_stem or '')
        config._lc_from_dru = bool(d_lc)
        config._lc_effective_snapshot = eff
        config._lc_invalid = bool(invalid or c_inv or d_inv or e_inv)
        config._wave86_caller_layer_clearances = dict(c_lc)
    except Exception:
        pass


def resolve_layer_clearance_state(config) -> Dict[str, object]:
    """Resolve separated caller-owned vs DRU-derived layer clearances on `config`,
    preserving in-place caller edits and reporting `invalid=True` without raising
    on malformed values (Codex P27-M4, P28-M2)."""
    if config is None:
        return {
            'caller_lc': {}, 'dru_lc': {}, 'dru_stem': '',
            'from_dru': False, 'effective_lc': {}, 'invalid': False,
        }
    live, live_inv = _parse_lc_map_safe(getattr(config, 'layer_clearances', None))
    flagged_inv = bool(getattr(config, '_lc_invalid', False))
    if hasattr(config, '_lc_effective_snapshot'):
        caller_base, cb_inv = _parse_lc_map_safe(getattr(config, '_lc_caller_base', None))
        dru_overlay, dr_inv = _parse_lc_map_safe(getattr(config, '_lc_dru_overlay', None))
        dru_stem = str(getattr(config, '_lc_dru_stem', '') or '')
        snap, sn_inv = _parse_lc_map_safe(getattr(config, '_lc_effective_snapshot', None))
        inv = bool(live_inv or flagged_inv or cb_inv or dr_inv or sn_inv)
        if not live_inv and live != snap:
            for k, v in live.items():
                if k not in snap or abs(snap[k] - v) > 1e-12:
                    caller_base[k] = v
            for k in list(caller_base):
                if k not in live:
                    caller_base.pop(k, None)
        return {
            'caller_lc': caller_base,
            'dru_lc': dru_overlay,
            'dru_stem': dru_stem,
            'from_dru': bool(dru_overlay),
            'effective_lc': live,
            'invalid': inv,
        }
    return {
        'caller_lc': dict(live),
        'dru_lc': {},
        'dru_stem': '',
        'from_dru': False,
        'effective_lc': live,
        'invalid': bool(live_inv or flagged_inv),
    }


def parse_dru_track_clearances(text: str) -> Tuple[List[TrackRule], List[str]]:
    """Parse .kicad_dru text -> ([TrackRule], notes) for the track
    channel. Copper layers are irrelevant to track rules; a synthetic list
    keeps the shared single-pass parser happy."""
    copper = ["F.Cu", "B.Cu"] + [f"In{i}.Cu" for i in range(1, 31)]
    _layers, track_rules, notes = _parse_dru(text, copper)
    return track_rules, notes


def read_board_layer_clearances(board_path: str, copper_layers: List[str],
                                fab_clearance_floor: Optional[float] = None,
                                ) -> Tuple[Dict[str, float], List[str]]:
    """Auto-read the sibling ``<board>.kicad_dru`` layer-clearance map.

    Returns ({} , []) when there is no dru file -- the feature is a strict
    no-op for boards without custom rules. ``fab_clearance_floor`` pins each
    value UP to the fab tier's physical minimum (the one thing that outranks
    the board's own rules), with a note.
    """
    _ps_lc = get_pinned_project_snapshot(path=board_path) if board_path else None
    if isinstance(_ps_lc, dict):
        if not _ps_lc.get('has_dru') or _ps_lc.get('dru_text') is None:
            return {}, []
        text = str(_ps_lc.get('dru_text'))
    else:
        dru, has_dru = resolve_sibling_project_file(board_path, ".kicad_dru")
        if not has_dru:
            return {}, []
        try:
            with open(dru, encoding="utf-8") as _f_lc:
                text = _f_lc.read()
        except OSError as e:
            return {}, [f"could not read {dru}: {e}"]
    result, notes = parse_dru_layer_clearances(text, copper_layers)
    if fab_clearance_floor:
        for l, v in list(result.items()):
            if v < fab_clearance_floor:
                notes.append(f"layer {l}: rule clearance {v}mm below the fab "
                             f"floor {fab_clearance_floor}mm -- pinned up")
                result[l] = fab_clearance_floor
    return result, notes


def read_board_track_clearances(board_path: str) -> Tuple[List[TrackRule], List[str]]:
    """Auto-read the sibling ``<board>.kicad_dru`` track rules (#735).

    Returns ([], []) when there is no dru file. Unlike the layer map there is
    deliberately NO fab pinning: the track channel is raise-only over the
    already-resolved pair clearance, so a rule below the resolved value is
    simply inert -- it can never drag copper under the fab floor."""
    _ps_tc = get_pinned_project_snapshot(path=board_path) if board_path else None
    if isinstance(_ps_tc, dict):
        if not _ps_tc.get('has_dru') or _ps_tc.get('dru_text') is None:
            return [], []
        text = str(_ps_tc.get('dru_text'))
    else:
        dru, has_dru = resolve_sibling_project_file(board_path, ".kicad_dru")
        if not has_dru:
            return [], []
        try:
            with open(dru, encoding="utf-8") as _f_tc:
                text = _f_tc.read()
        except OSError as e:
            return [], [f"could not read {dru}: {e}"]
    return parse_dru_track_clearances(text)


def track_pair_clearance(track_rules: List[TrackRule], a_cls, b_cls,
                         resolved: float, *, coupled: bool = False,
                         layer: Optional[str] = None
                         ) -> Tuple[float, Optional[TrackRule]]:
    """THE pair-exact track-rule resolver: (effective mm, the rule that RAISED
    it or None).

    ``resolved`` is the caller's already-resolved pair value -- class pairwise
    max with the #498 layer replacement applied -- and this is **raise-only**
    over it, so a rule at or below it is inert and the fab floor can never be
    dragged down. ``a_cls`` / ``b_cls`` are the two nets' class-membership sets
    from ``list_nets.net_class_memberships``.

    #1295: ``coupled`` says the two nets are a diff pair's P and N to KiCad
    (``nets_coupled``), which exempts them from an ``except_coupled`` rule;
    ``layer`` is where the two tracks meet, which a rule's layer clause must
    take in (None binds it everywhere, the over-requiring answer). A caller
    that passes neither gets the #735 answer for every rule shape.

    One site, deliberately. ``check_drc`` graded the seg-seg pair through a
    closure of this body and ``fanout_clearance``'s connector gate had no
    equivalent at all (#735), which is how the cap-repair pass could draw
    copper closer than the grader accepts. Both now call this.

    The rule identity comes back because check_drc's violation record uses it
    to tell a structural, rule-governed pair from a physical graze; a caller
    that only needs the number takes ``[0]``.
    """
    eff, rule = resolved, None
    if not track_rules:
        return eff, rule
    for r in track_rules:
        if r.except_coupled and coupled:
            continue
        if r.layer_clause is not None and not track_rule_on_layer(r, layer):
            continue
        a_in, b_in = r.cls in a_cls, r.cls in b_cls
        binds = ((a_in != b_in) or (a_in and b_in and not r.other_only))
        if binds and r.clearance_mm > eff:
            eff = r.clearance_mm
            rule = r
    return eff, rule


def board_track_rules(pcb_data, board_path: str = None):
    """([TrackRule], {net_id: frozenset of class names}) for a PCBData.

    The QUIET, pcb_data-shaped reader -- the track-channel twin of
    ``board_layer_clearance_map``, for engines that resolve pairs outside a
    GridRouteConfig (the placement passes). Path discovery is the #498 rule:
    the caller's ``board_path`` when it has one, else ``PCBData.source_path``.

    ``([], {})`` for no path, no sibling .kicad_dru, no rule, and for a
    membership resolution that comes back EMPTY -- a rule whose class has no
    members can never bind a pair, and returning it would leave a caller
    paying for a live channel that is arithmetically dead. That last case
    covers the ordinary "project declares no netclass_patterns" board, which
    `net_class_memberships` answers with ``{}`` rather than an exception.

    It does not raise for any input `net_class_memberships` can produce; the
    two expressions outside the guards are the ``source_path`` read and the
    final comprehension, and neither is reachable through that resolver. The
    point is that a board declaring nothing must cost its caller nothing, and
    a failed read must not become a crash in a pass that worked before the
    rules file appeared.
    """
    path = board_path or getattr(pcb_data, 'source_path', "") or ""
    if not path:
        return [], {}
    try:
        rules, _notes = read_board_track_clearances(path)
    except Exception:                                       # noqa: BLE001
        return [], {}
    if not rules:
        return [], {}
    try:
        from list_nets import net_class_memberships
        nets = {nid: n.name for nid, n in (pcb_data.nets or {}).items()
                if getattr(n, 'name', None)}
        raw = net_class_memberships(path, nets)
    except Exception:                                       # noqa: BLE001
        # The rules parsed but nobody can be said to be IN a class, so no pair
        # can bind. Drop the rules with them rather than keep a channel that
        # would silently grade every pair as a non-member. This mirrors
        # check_drc, which clears its own rule list on the same failure.
        return [], {}
    if not raw:
        return [], {}
    return rules, {nid: frozenset(cls) for nid, cls in raw.items()}


def effective_track_clearances(track_rules: List[TrackRule],
                               memberships: Dict[int, set],
                               all_net_ids, routed_net_ids
                               ) -> Dict[int, float]:
    """The per-obstacle-net {net_id: mm} map for THIS call's routed set.

    The obstacle map is SHARED across the routed nets, so a per-pair rule must
    be over-approximated per obstacle net: eff[nid] is the max clearance any
    ROUTED net requires against nid under the rules. For a rule on class C:

      * nid in C: applies when the routed set has NON-members (the pair
        member-vs-nonmember binds), or -- unless ``other_only`` -- when it has
        members (C-vs-C pairs bind too).
      * nid not in C: applies when the routed set has members of C.

    An XTAL-only run therefore does NOT inflate XTAL-vs-XTAL sibling stamps
    under an ``other_only`` rule -- the route-the-pair-tight-first workflow
    survives. Monolithic runs mixing classes over-block non-member pairs, the
    same over-approximation shape PR392 accepted; route a ruled class in its
    own invocation for exact pricing.

    #1295: a "keep pairs apart" rule (``except_coupled``) prices like a rule
    without the term -- a member's partner is a member too, so its stamp is
    raised for the partner as well; the P<->N pricing sites read the exact
    value from ``config.track_partner_clearances`` instead. A rule's layer
    clause is not read here either: one value per net prices it on every
    layer. Both over-block, neither under-blocks."""
    if not track_rules:
        return {}
    routed = set(routed_net_ids or ())
    eff: Dict[int, float] = {}
    for rule in track_rules:
        members = {nid for nid, cls in memberships.items() if rule.cls in cls}
        routed_has_member = bool(routed & members)
        routed_has_nonmember = bool(routed - members)
        for nid in all_net_ids:
            in_c = nid in members
            applies = ((in_c and (routed_has_nonmember
                                  or (not rule.other_only and routed_has_member)))
                       or (not in_c and routed_has_member))
            if applies and rule.clearance_mm > eff.get(nid, 0.0):
                eff[nid] = rule.clearance_mm
    return eff


_TRACK_ANNOUNCED = set()  # (board path, rules) already printed this process


_TRACK_CLEARANCES_GEN = 0


def _stat_sibling_strict(path: str) -> Tuple[Optional[tuple], bool]:
    """Stat `path` distinguishing genuine absence (`FileNotFoundError` on `lstat`)
    from dangling/looping symlinks, non-regular files, and permission / I/O errors.
    Returns `(stat_sig_or_None, is_error)` (Codex P43-M2, P43-H6, P58-H3)."""
    import errno as _en_s
    import stat as _stat_s
    if not path:
        return None, False
    try:
        ls = os.lstat(path)
    except FileNotFoundError:
        return None, False
    except NotADirectoryError:
        # Codex P59-H3: invalid non-directory parent is an unresolvable path error,
        # never genuine absence!
        return None, True
    except OSError as _le_s:
        if getattr(_le_s, 'errno', None) == _en_s.ENOENT:
            return None, False
        return None, True
    # Codex P58-H3 & P43-M2: after confirming existence via lstat, always call
    # os.stat(path) so dangling/looping symlinks AND stat PermissionError/EIO
    # are both reported as errors (never genuine absence!).
    try:
        st = os.stat(path)
    except OSError:
        return None, True
    if not _stat_s.S_ISREG(st.st_mode):
        return None, True
    return (
        getattr(st, 'st_dev', 0),
        getattr(st, 'st_ino', 0),
        getattr(st, 'st_size', 0),
        getattr(st, 'st_mtime_ns', int(getattr(st, 'st_mtime', 0) * 1e9)),
        getattr(st, 'st_ctime_ns', int(getattr(st, 'st_ctime', 0) * 1e9)),
    ), False


def resolve_sibling_project_file_strict(
    board_path: Optional[str], ext: str
) -> Tuple[str, bool, Optional[tuple], bool]:
    """Strict sibling resolver returning `(path, exists, stat_sig, is_error)`.
    Fails closed (`is_error=True`) when `os.stat()` raises `PermissionError` or
    another non-ENOENT error instead of treating the sibling as absent
    (Codex P43-M2)."""
    if not board_path:
        return '', False, None, False
    alias_cand = os.path.splitext(board_path)[0] + ext
    st_a, err_a = _stat_sibling_strict(alias_cand)
    if err_a:
        return alias_cand, False, None, True
    if st_a is not None:
        return alias_cand, True, st_a, False
    # Codex P60-H3: resolve physical board path using exception-preserving lstat/readlink
    # walk so transient EIO on alias resolution NEVER silently bypasses physical DRU/pro!
    import errno as _kd_en
    import stat as _kd_st
    try:
        _p_abs = os.path.abspath(board_path)
        _parts = _p_abs.split(os.sep)
        _cur = os.sep if _p_abs.startswith(os.sep) else ''
        _idx = 1 if _p_abs.startswith(os.sep) else 0
        _hops = 0
        _done = False
        while _idx < len(_parts):
            _comp = _parts[_idx]
            _idx += 1
            if not _comp or _comp == '.':
                continue
            if _comp == '..':
                _cur = os.path.dirname(_cur) or os.sep
                continue
            _nxt = os.path.join(_cur, _comp) if _cur else _comp
            try:
                _ls_b = os.lstat(_nxt)
            except FileNotFoundError:
                _rest = [_nxt] + _parts[_idx:]
                real_board = os.path.normpath(os.sep.join(r for r in _rest if r != ''))
                _done = True
                break
            except OSError as _re_b:
                if getattr(_re_b, 'errno', None) == _kd_en.ENOENT:
                    _rest = [_nxt] + _parts[_idx:]
                    real_board = os.path.normpath(os.sep.join(r for r in _rest if r != ''))
                    _done = True
                    break
                return alias_cand, False, None, True
            if _kd_st.S_ISLNK(_ls_b.st_mode):
                _hops += 1
                if _hops > 40:
                    return alias_cand, False, None, True
                _tgt_b = os.readlink(_nxt)
                if os.path.isabs(_tgt_b):
                    _cur = os.sep
                _tparts = [c for c in _tgt_b.split(os.sep) if c]
                _parts = _tparts + _parts[_idx:]
                _idx = 0
            else:
                _cur = _nxt
        if not _done:
            real_board = _cur or os.sep
    except OSError:
        return alias_cand, False, None, True
    real_cand = os.path.splitext(real_board)[0] + ext
    if real_cand != alias_cand:
        st_r, err_r = _stat_sibling_strict(real_cand)
        if err_r:
            return real_cand, False, None, True
        if st_r is not None:
            return real_cand, True, st_r, False
    return alias_cand, False, None, False


def resolve_sibling_project_file(board_path: Optional[str], ext: str) -> Tuple[str, bool]:
    """Locate a sibling ``.kicad_dru`` / ``.kicad_pro`` for ``board_path``.

    Precedence (Codex P18-H1):
    1. Alias-local sibling next to ``board_path`` itself if present;
    2. Canonical sibling next to ``os.path.realpath(board_path)`` if ``board_path``
       is a symlink into another directory;
    3. Otherwise ``(alias_candidate, False)``.
    """
    if not board_path:
        return '', False
    alias_cand = os.path.splitext(board_path)[0] + ext
    if os.path.isfile(alias_cand):
        return alias_cand, True
    try:
        real_board = os.path.realpath(board_path)
    except Exception:
        real_board = board_path
    real_cand = os.path.splitext(real_board)[0] + ext
    if real_cand != alias_cand and os.path.isfile(real_cand):
        return real_cand, True
    return alias_cand, False


def _project_stem(path: Optional[str]) -> str:
    """Normalize a board / project / DRU path to its symlink-resolved stem so
    ``foo.kicad_pcb``, ``foo.kicad_dru``, and ``foo.kicad_pro`` share one
    identity (Codex P17-H1)."""
    if not path:
        return ''
    try:
        return os.path.splitext(os.path.realpath(path))[0]
    except Exception:
        return os.path.splitext(str(path))[0]


def stamp_track_clearance_ownership(
    config,
    *,
    explicit_tc: dict,
    dru_tc: dict,
    explicit_tp: dict,
    dru_tp: dict,
    dru_forwarded: bool,
    dru_stem: str,
    bump_gen: bool = False,
    invalid: bool = False,
) -> None:
    """Single canonical ownership stamper shared by ``install_track_clearances``
    and Wave 86's ``_resolve_anchor_config`` so direct anchoring and finalize
    always see identical per-net and per-pair provenance (Codex P17-H2/H3/H5/M1)."""
    global _TRACK_CLEARANCES_GEN
    if bump_gen:
        _TRACK_CLEARANCES_GEN += 1
        config._track_clearances_gen = _TRACK_CLEARANCES_GEN
    _et, _et_i = _parse_tc_map_safe(explicit_tc)
    _dt, _dt_i = _parse_tc_map_safe(dru_tc)
    _ep, _ep_i = _parse_tp_map_safe(explicit_tp)
    _dp, _dp_i = _parse_tp_map_safe(dru_tp)
    _, _lt_i = _parse_tc_map_safe(getattr(config, 'track_clearances', None))
    _, _lp_i = _parse_tp_map_safe(getattr(config, 'track_partner_clearances', None))
    config._tc_explicit = _et
    config._tc_dru = _dt
    config._tp_explicit = _ep
    config._tp_dru = _dp
    config._tc_invalid = bool(invalid or _et_i or _dt_i or _ep_i or _dp_i or _lt_i or _lp_i)
    config._tc_dru_forwarded = bool(dru_forwarded and config._tc_dru)
    config._tc_dru_stem = str(dru_stem or '')
    config._track_clearances_from_dru = bool(config._tc_dru and not config._tc_explicit)
    config._track_clearances_forwarded = config._tc_dru_forwarded
    config._track_clearances_source = config._tc_dru_stem
    config._tc_snap_obj = config.track_clearances
    config._tc_snap_val = dict(config.track_clearances or {})
    config._tp_snap_obj = config.track_partner_clearances
    config._tp_snap_val = dict(config.track_partner_clearances or {})


def resolve_track_clearance_state(config):
    """Inspect ``config.track_clearances`` and ``config.track_partner_clearances``
    per-net and per-pair against the last canonical ownership stamp so direct
    reassignments and in-place ``.update(...)`` mutations on BOTH fresh
    installer configs and previously resolved Wave 86 configs produce exact
    separated explicit vs DRU maps (Codex P16-H2/H3/M1, P17-H2/H3/H5/M1)."""
    if config is None:
        return {
            'explicit_tc': {},
            'dru_tc': {},
            'explicit_tp': {},
            'dru_tp': {},
            'effective_tc': {},
            'effective_tp': {},
            'from_dru': False,
            'forwarded': False,
            'dru_forwarded': False,
            'dru_stem': '',
            'source': '',
            'tc_mutated': False,
            'tp_mutated': False,
            'invalid': False,
        }
    live_tc_obj = getattr(config, 'track_clearances', None)
    live_tc, _tc_live_inv = _parse_tc_map_safe(live_tc_obj)
    live_tp_obj = getattr(config, 'track_partner_clearances', None)
    live_tp, _tp_live_inv = _parse_tp_map_safe(live_tp_obj)
    _tc_any_inv = bool(_tc_live_inv or _tp_live_inv or getattr(config, '_tc_invalid', False))

    has_stamp = hasattr(config, '_tc_snap_val')
    if not has_stamp:
        base_from_dru = bool(getattr(config, '_track_clearances_from_dru', False))
        base_fwd = bool(getattr(config, '_track_clearances_forwarded', False))
        base_stem = _project_stem(getattr(config, '_track_clearances_source', '') or '')
        if base_from_dru:
            explicit_tc, dru_tc = {}, dict(live_tc)
            explicit_tp, dru_tp = {}, dict(live_tp)
        else:
            explicit_tc, dru_tc = dict(live_tc), {}
            explicit_tp, dru_tp = dict(live_tp), {}
        tc_mutated = False
        tp_mutated = False
    else:
        snap_tc_obj = getattr(config, '_tc_snap_obj', None)
        snap_tc_val = getattr(config, '_tc_snap_val', None) or {}
        snap_tp_obj = getattr(config, '_tp_snap_obj', None)
        snap_tp_val = getattr(config, '_tp_snap_val', None) or {}
        saved_exp_tc = dict(getattr(config, '_tc_explicit', None) or {})
        saved_dru_tc = dict(getattr(config, '_tc_dru', None) or {})
        saved_exp_tp = dict(getattr(config, '_tp_explicit', None) or {})
        saved_dru_tp = dict(getattr(config, '_tp_dru', None) or {})
        base_fwd = bool(getattr(config, '_tc_dru_forwarded', False))
        base_stem = str(getattr(config, '_tc_dru_stem', '') or '')

        explicit_tc = {}
        dru_tc = {}
        tc_mutated = False
        if snap_tc_obj is not None and live_tc_obj is not snap_tc_obj:
            # Dict object directly replaced by caller -> all live entries are explicit.
            tc_mutated = True
            explicit_tc = dict(live_tc)
        else:
            for k, v in live_tc.items():
                if k not in snap_tc_val or snap_tc_val[k] != v:
                    tc_mutated = True
                    explicit_tc[k] = v
                elif k in saved_exp_tc or k in saved_dru_tc:
                    # Codex P18-M1: preserve overlapping explicit and DRU baselines
                    # independently using their saved values (never promoting the
                    # overlaid DRU value into the caller's explicit floor!).
                    if k in saved_exp_tc:
                        explicit_tc[k] = saved_exp_tc[k]
                    if k in saved_dru_tc:
                        dru_tc[k] = saved_dru_tc[k]
                else:
                    explicit_tc[k] = v
            if any(k not in live_tc for k in snap_tc_val):
                tc_mutated = True

        explicit_tp = {}
        dru_tp = {}
        tp_mutated = False
        _tp_obj_replaced = (snap_tp_obj is not None and live_tp_obj is not snap_tp_obj)
        for pk, pv in live_tp.items():
            if pk not in snap_tp_val or snap_tp_val[pk] != pv:
                tp_mutated = True
                explicit_tp[pk] = pv
                # Codex P20-M1: preserve underlying derived DRU partner baseline
                # alongside an in-place explicit override so clearing explicit_tp
                # later via `{}` restores the original DRU exemption!
                if pk in saved_dru_tp:
                    dru_tp[pk] = saved_dru_tp[pk]
            elif pk in saved_exp_tp or pk in saved_dru_tp:
                if pk in saved_exp_tp:
                    explicit_tp[pk] = saved_exp_tp[pk]
                if pk in saved_dru_tp:
                    dru_tp[pk] = saved_dru_tp[pk]
            elif _tp_obj_replaced:
                tp_mutated = True
                explicit_tp[pk] = pv
            else:
                explicit_tp[pk] = pv
        # Codex P21-M3: restore derived DRU partner entries that were only
        # temporarily shadowed out of snap_tp_val by an earlier endpoint raise
        # (never deleted from live_tp by the caller).
        for pk, pv in saved_dru_tp.items():
            if pk not in dru_tp and pk not in snap_tp_val:
                dru_tp[pk] = pv
        if any(pk not in live_tp for pk in snap_tp_val):
            tp_mutated = True

    # Codex P17-M1, P19-M1: preserve derived DRU partner exemptions alongside
    # overlapping explicit endpoint track floors, clamping the effective partner
    # clearance by max(dru_pv, explicit_tc[a], explicit_tc[b]) and omitting it
    # from effective_tp only when the explicit floor already meets or exceeds
    # the pair's effective generic track clearance!
    effective_tc = dict(dru_tc)
    for k, v in explicit_tc.items():
        effective_tc[k] = max(float(effective_tc.get(k, 0.0)), float(v)) if k in effective_tc else float(v)

    filtered_dru_tp = {}
    effective_tp = {}
    for pk, pv in dru_tp.items():
        pair = tuple(pk)
        if len(pair) == 2:
            _ep_fl = max(float(explicit_tc.get(pair[0], 0.0)), float(explicit_tc.get(pair[1], 0.0)))
            _pair_gen = max(float(effective_tc.get(pair[0], 0.0)), float(effective_tc.get(pair[1], 0.0)))
            _clamped = max(float(pv), _ep_fl)
            if _pair_gen > _clamped + 1e-9:
                filtered_dru_tp[pk] = float(pv)
                effective_tp[pk] = _clamped
        else:
            filtered_dru_tp[pk] = float(pv)
            effective_tp[pk] = float(pv)
    for pk, pv in explicit_tp.items():
        pair = tuple(pk)
        _ep_fl = (max(float(explicit_tc.get(pair[0], 0.0)), float(explicit_tc.get(pair[1], 0.0)))
                  if len(pair) == 2 else 0.0)
        _base_v = effective_tp.get(pk, 0.0)
        effective_tp[pk] = max(float(pv), _ep_fl, _base_v)
    eff_from_dru = bool(dru_tc and not explicit_tc)
    eff_dru_fwd = bool(base_fwd and bool(dru_tc))
    return {
        'explicit_tc': explicit_tc,
        'dru_tc': dru_tc,
        'explicit_tp': explicit_tp,
        'dru_tp': dict(dru_tp),
        'effective_tc': effective_tc,
        'effective_tp': effective_tp,
        'from_dru': eff_from_dru,
        'forwarded': eff_dru_fwd,
        'dru_forwarded': eff_dru_fwd,
        'dru_stem': base_stem,
        'source': base_stem,
        'tc_mutated': tc_mutated,
        'tp_mutated': tp_mutated,
        'invalid': _tc_any_inv,
    }


def install_track_clearances(config, track_clearances, input_file,
                             pcb_data=None, routed_net_ids=None, *,
                             from_dru=None,
                             track_partner_clearances=None,
                             forwarded=None,
                             source_path=None,
                             track_state=None,
                             extra_explicit_tc=None):
    """Resolve and install the track-to-track clearance map on ``config``,
    engine-side so BOTH fronts inherit it (like install_layer_clearances: no
    flag, no GUI control -- the .kicad_dru is the single source of truth). An
    explicit {net_id: mm} dict (tests) wins and stops the auto-read; None ->
    read the sibling .kicad_dru, resolve class memberships through
    list_nets.net_class_memberships (the SAME resolver the netclass clearance
    map uses), and compute the effective per-obstacle map for this call's
    routed set. Announces what is honored, once per (board, rules).

    #1295: with a "keep pairs apart" rule, ``config.track_partner_clearances``
    ({frozenset({P, N}): mm}) carries the pair-exact track-rule value of each
    diff pair KiCad couples by name, for ``pair_clearance``'s P<->N sites --
    the per-net map above prices the partner too. Empty otherwise, and on the
    explicit-dict path, whose map a parent resolved (a nested sub-run then
    prices P<->N at that map, over-requiring)."""
    # Invalidate any legacy Wave 86 cached attributes when install_track_clearances runs.
    for _w86_attr in (
        '_wave86_caller_track_clearances',
        '_wave86_caller_dru_track_clearances',
        '_wave86_caller_dru_tc_forwarded',
        '_wave86_caller_dru_tc_source',
        '_wave86_caller_track_partner_clearances',
        '_wave86_caller_explicit_tp',
        '_wave86_owned_tc_gen',
        '_wave86_owned_tc_obj',
        '_wave86_owned_tc_val',
        '_wave86_owned_tp_obj',
        '_wave86_owned_tp_val',
    ):
        if hasattr(config, _w86_attr):
            try:
                delattr(config, _w86_attr)
            except Exception:
                pass

    config.track_partner_clearances = {}
    record_config_source_nets(config, pcb_data, source_path or input_file or '', family='track')
    if track_state is not None:
        # Codex P17-H2/H3/H5/M1, P30-M4: safely normalize all four state maps
        # before any float()/clamping/merging and preserve invalid status.
        if not isinstance(track_state, dict):
            config.track_clearances = {}
            config.track_partner_clearances = {}
            stamp_track_clearance_ownership(
                config, explicit_tc={}, dru_tc={}, explicit_tp={}, dru_tp={},
                dru_forwarded=False, dru_stem='', bump_gen=True, invalid=True,
            )
            return
        _exp_tc, _e_tc_i = _parse_tc_map_safe(track_state.get('explicit_tc'))
        _dru_tc, _d_tc_i = _parse_tc_map_safe(track_state.get('dru_tc'))
        _exp_tp, _e_tp_i = _parse_tp_map_safe(track_state.get('explicit_tp'))
        _dru_tp, _d_tp_i = _parse_tp_map_safe(track_state.get('dru_tp'))
        _ts_inv = bool(track_state.get('invalid', False) or _e_tc_i or _d_tc_i or _e_tp_i or _d_tp_i)
        _merged_tc = dict(_dru_tc)
        for _k, _v in _exp_tc.items():
            _merged_tc[_k] = max(_merged_tc.get(_k, 0.0), _v) if _k in _merged_tc else _v
        _merged_tp = {}
        for _pk_d, _pv_d in _dru_tp.items():
            _pr_d = tuple(_pk_d)
            _fl_d = (max(_exp_tc.get(_pr_d[0], 0.0), _exp_tc.get(_pr_d[1], 0.0))
                     if len(_pr_d) == 2 else 0.0)
            _gen_d = (max(_merged_tc.get(_pr_d[0], 0.0), _merged_tc.get(_pr_d[1], 0.0))
                      if len(_pr_d) == 2 else 0.0)
            _cl_d = max(_pv_d, _fl_d)
            if _gen_d > _cl_d + 1e-9:
                _merged_tp[_pk_d] = _cl_d
        for _pk_e, _pv_e in _exp_tp.items():
            _pr_e = tuple(_pk_e)
            _fl_e = (max(_exp_tc.get(_pr_e[0], 0.0), _exp_tc.get(_pr_e[1], 0.0))
                     if len(_pr_e) == 2 else 0.0)
            _mand_e = (
                _dru_tp[_pk_e] if _pk_e in _dru_tp
                else (max(_dru_tc.get(_pr_e[0], 0.0), _dru_tc.get(_pr_e[1], 0.0))
                      if len(_pr_e) == 2 else 0.0)
            )
            _merged_tp[_pk_e] = max(_pv_e, _fl_e, _mand_e)
        config.track_clearances = _merged_tc
        config.track_partner_clearances = _merged_tp
        _fwd_flag = bool(track_state.get('dru_forwarded', track_state.get('forwarded', False)))
        _stem_val = str(track_state['dru_stem'] or '') if 'dru_stem' in track_state else _project_stem(source_path or '')
        stamp_track_clearance_ownership(
            config,
            explicit_tc=_exp_tc,
            dru_tc=_dru_tc,
            explicit_tp=_exp_tp,
            dru_tp=_dru_tp,
            dru_forwarded=_fwd_flag,
            dru_stem=_stem_val,
            bump_gen=True,
            invalid=_ts_inv,
        )
        return

    def _clamp_explicit_tp(_tp_map, _tc_map):
        _out = {}
        for _pk_c, _pv_c in (_tp_map or {}).items():
            _pr_c = tuple(_pk_c)
            _fl_c = (max(_tc_map.get(_pr_c[0], 0.0), _tc_map.get(_pr_c[1], 0.0))
                     if len(_pr_c) == 2 else 0.0)
            _out[_pk_c] = max(_pv_c, _fl_c)
        return _out

    if track_clearances is not None:
        _clean_tc_in, _tc_in_inv = _parse_tc_map_safe(track_clearances)
        _raw_tp_src = (
            track_partner_clearances if track_partner_clearances is not None
            else getattr(config, 'track_partner_clearances', None)
        )
        _clean_tp_in, _tp_in_inv = _parse_tp_map_safe(_raw_tp_src)
        _direct_inv = bool(_tc_in_inv or _tp_in_inv)
        config.track_clearances = dict(_clean_tc_in)
        _is_dru = bool(from_dru) if from_dru is not None else False
        _is_fwd = bool(forwarded) if forwarded is not None else _is_dru
        _stem_val = _project_stem(source_path) if source_path else ('' if _is_fwd else _project_stem(input_file or ''))
        if track_partner_clearances is not None:
            config.track_partner_clearances = (
                dict(_clean_tp_in) if _is_dru else _clamp_explicit_tp(_clean_tp_in, config.track_clearances)
            )
        elif not _is_dru and _clean_tp_in:
            config.track_partner_clearances = _clamp_explicit_tp(_clean_tp_in, config.track_clearances)
        stamp_track_clearance_ownership(
            config,
            explicit_tc=({} if _is_dru else config.track_clearances),
            dru_tc=(config.track_clearances if _is_dru else {}),
            explicit_tp=({} if _is_dru else _clean_tp_in),
            dru_tp=(_clean_tp_in if _is_dru else {}),
            dru_forwarded=_is_fwd,
            dru_stem=_stem_val,
            bump_gen=True,
            invalid=_direct_inv,
        )
        return

    if not input_file:
        input_file = getattr(pcb_data, 'source_path', "") or ""
    _arg_exp_tc, _etc_in_inv = _parse_tc_map_safe(extra_explicit_tc)
    _arg_exp_tp, _etp_in_inv = _parse_tp_map_safe(track_partner_clearances)
    _auto_in_inv = bool(_etc_in_inv or _etp_in_inv)
    if not input_file or pcb_data is None:
        config.track_clearances = dict(_arg_exp_tc)
        config.track_partner_clearances = _clamp_explicit_tp(_arg_exp_tp, _arg_exp_tc)
        stamp_track_clearance_ownership(
            config, explicit_tc=_arg_exp_tc, dru_tc={}, explicit_tp=_arg_exp_tp, dru_tp={},
            dru_forwarded=False, dru_stem='', bump_gen=True, invalid=_auto_in_inv,
        )
        return
    rules, notes = read_board_track_clearances(input_file)
    if not rules:
        config.track_clearances = dict(_arg_exp_tc)
        config.track_partner_clearances = _clamp_explicit_tp(_arg_exp_tp, _arg_exp_tc)
        stamp_track_clearance_ownership(
            config, explicit_tc=_arg_exp_tc, dru_tc={}, explicit_tp=_arg_exp_tp, dru_tp={},
            dru_forwarded=False, dru_stem='', bump_gen=True, invalid=_auto_in_inv,
        )
        return
    nets = {nid: n.name for nid, n in pcb_data.nets.items() if n.name}
    _pro_sib, _has_pro_sib = resolve_sibling_project_file(input_file, '.kicad_pro')
    _pin_snap = get_pinned_project_snapshot(pcb_data, input_file)
    if (isinstance(_pin_snap, dict)
            and (_pin_snap.get('dst_path_abs') == os.path.abspath(input_file)
                 or (_has_pro_sib and _pro_sib and _pin_snap.get('pro_path') == os.path.abspath(_pro_sib)))):
        raw_memberships = dict(_pin_snap.get('memberships') or {})
    else:
        from list_nets import net_class_memberships
        _mems_board_path = (os.path.splitext(_pro_sib)[0] + '.kicad_pcb') if _has_pro_sib else input_file
        raw_memberships = net_class_memberships(_mems_board_path, nets)
    # Codex P17-H4: unassigned nets implicitly belong to KiCad's Default class,
    # matching DesignRules.from_project() and plane_region_connector.py.
    memberships = {
        nid: (frozenset(raw_memberships[nid]) if raw_memberships.get(nid) else frozenset({'Default'}))
        for nid in nets
    }
    eff = effective_track_clearances(rules, memberships, nets.keys(),
                                     routed_net_ids or nets.keys())
    config.track_clearances = eff
    if any(r.except_coupled for r in rules):
        config.track_partner_clearances = {
            frozenset((p, n)): float(_c_v)
            for p, n in coupled_net_pairs(nets) if p in eff or n in eff
            for _u_v, _c_v in ((
                track_pair_clearance(
                    rules, memberships.get(p, ()), memberships.get(n, ()), 0.0, coupled=False)[0],
                track_pair_clearance(
                    rules, memberships.get(p, ()), memberships.get(n, ()), 0.0, coupled=True)[0],
            ),)
            if _u_v > _c_v + 1e-9
        }
    _dru_tp_auto = dict(config.track_partner_clearances)
    # Codex P19-H2, P19-H3, P19-M2: reconcile caller track_partner_clearances on
    # the auto-read DRU path too; clamp every explicit pair by its mandatory DRU
    # pair minimum so partner lowering can NEVER defeat a mandatory DRU rule!
    if _arg_exp_tc:
        _merged_tc_auto = dict(eff)
        for _k_e, _v_e in _arg_exp_tc.items():
            _merged_tc_auto[_k_e] = max(float(_merged_tc_auto.get(_k_e, 0.0)), float(_v_e)) if _k_e in _merged_tc_auto else float(_v_e)
        config.track_clearances = _merged_tc_auto
    _merged_tp_auto = {}
    for _pk_d, _pv_d in _dru_tp_auto.items():
        _pr_d = tuple(_pk_d)
        _fl_d = (max(float(_arg_exp_tc.get(_pr_d[0], 0.0)), float(_arg_exp_tc.get(_pr_d[1], 0.0)))
                 if len(_pr_d) == 2 else 0.0)
        _gen_d = (max(float(config.track_clearances.get(_pr_d[0], 0.0)), float(config.track_clearances.get(_pr_d[1], 0.0)))
                  if len(_pr_d) == 2 else 0.0)
        _cl_d = max(float(_pv_d), _fl_d)
        if _gen_d > _cl_d + 1e-9:
            _merged_tp_auto[_pk_d] = _cl_d
    if _arg_exp_tp:
        _cpl_set = {frozenset((p, n)) for p, n in coupled_net_pairs(nets)}
        for _pk_e, _pv_e in _arg_exp_tp.items():
            _pr_e = tuple(_pk_e)
            _mand_e = 0.0
            _fl_e = 0.0
            if len(_pr_e) == 2:
                _is_c = (_pk_e in _cpl_set)
                _mand_e = track_pair_clearance(
                    rules, memberships.get(_pr_e[0], ()), memberships.get(_pr_e[1], ()),
                    0.0, coupled=_is_c)[0]
                _fl_e = max(float(_arg_exp_tc.get(_pr_e[0], 0.0)), float(_arg_exp_tc.get(_pr_e[1], 0.0)))
            _merged_tp_auto[_pk_e] = max(float(_pv_e), float(_mand_e), _fl_e)
    config.track_partner_clearances = _merged_tp_auto
    stamp_track_clearance_ownership(
        config,
        explicit_tc=_arg_exp_tc,
        dru_tc=eff,
        explicit_tp=_arg_exp_tp,
        dru_tp=_dru_tp_auto,
        dru_forwarded=False,
        dru_stem=_project_stem(input_file),
        bump_gen=True,
        invalid=_auto_in_inv,
    )
    _key = (os.path.abspath(input_file),
            tuple(sorted((r.name, r.cls, r.other_only, r.clearance_mm,
                          r.except_coupled, r.layer_clause or '')
                         for r in rules)))
    if _key not in _TRACK_ANNOUNCED:
        _TRACK_ANNOUNCED.add(_key)
        for r in rules:
            print(f"Track-to-track clearance rule from the board's .kicad_dru "
                  f"(raise-only on seg-seg pairs): '{r.name}' class "
                  f"'{r.cls}' {r.clearance_mm:g}mm"
                  f"{' (vs other classes only)' if r.other_only else ''}"
                  f"{' (its own coupled partner exempt)' if r.except_coupled else ''}"
                  f"{f' (on {r.layer_clause}; the router prices it on every layer)' if r.layer_clause else ''}"
                  f" -- {len(eff)} net(s) priced")


_ANNOUNCED = set()  # (board path, map items) already printed this process


def _install_rules_quietly(config, input_file, pcb_data, net_keepouts=False):
    """#530: attach the full DesignRules table as ``config.rules`` at the same
    chokepoint every engine already passes through for the layer map. Report-
    only in this phase (the resolver announces unsupported rules once per
    board); the legacy channels below keep deciding the copper until each
    consumer is migrated. Never raises into an engine."""
    if pcb_data is None:
        return
    try:
        from design_rules import install_design_rules
        from fab_tiers import fab_floors
        copper = list(getattr(getattr(pcb_data, 'board_info', None),
                              'copper_layers', None) or getattr(config, 'layers', []) or [])
        fab = None
        try:
            fab = fab_floors(len(copper) or 2)
        except Exception:                                       # noqa: BLE001
            fab = None
        install_design_rules(config, input_file, pcb_data, fab_floor=fab,
                             net_keepouts=net_keepouts)
    except Exception as e:                                      # noqa: BLE001
        print(f"  WARNING: design rules not installed ({e})")


def board_layer_clearance_map(pcb_data) -> Dict[str, float]:
    """Fab-pinned #498 layer-clearance map for a PCBData, discovered via its
    ``source_path`` sibling .kicad_dru. Quiet ({} when there is none) -- for
    engines that consume the map outside a GridRouteConfig (fanout scalars)."""
    path = getattr(pcb_data, 'source_path', "") or ""
    if not path:
        return {}
    copper = list(getattr(pcb_data.board_info, 'copper_layers', None) or [])
    if not copper:
        return {}
    try:
        from fab_tiers import fab_floors
        floor = fab_floors(len(copper)).get('clearance')
    except Exception:
        floor = None
    lmap, _ = read_board_layer_clearances(path, copper, fab_clearance_floor=floor)
    return lmap


def min_rule_clearance(board_path: str) -> Optional[float]:
    """Smallest honored .kicad_dru layer-rule clearance for ``board_path``'s
    project, or None (no dru / no layer clearance rules). The DRC-settings
    writeback caps ``rules.min_clearance`` at this: KiCad's board minimum is an
    ABSOLUTE floor that outranks custom rules, so leaving it above a RELAXING
    rule re-manufactures phantom violations on copper legally routed at the
    rule value. Uses a generous synthetic copper list -- for the minimum it
    only matters that every plausibly-referenced layer resolves.

    A coupled-pair rule (``AB.isCoupledDiffPair()``, #1293) counts too: KiCad
    grades a pair's gap at max(this minimum, its class diff_pair_gap), so a
    board minimum above the rule fails every pair built at the rule's value
    (measured on KiCad 10: 6 diff_pair_gap_out_of_range at 0.25, 0 at 0.15)."""
    copper = ["F.Cu", "B.Cu"] + [f"In{i}.Cu" for i in range(1, 31)]
    lmap, _ = read_board_layer_clearances(board_path, copper)
    vals = list(lmap.values())
    _ps_md = get_pinned_project_snapshot(path=board_path) if board_path else None
    if isinstance(_ps_md, dict):
        if _ps_md.get('has_dru') and _ps_md.get('dru_text') is not None:
            try:
                from design_rules import parse_dru
                rules, _ = parse_dru(str(_ps_md.get('dru_text')))
                vals += [r.constraints["clearance"]["min"] for r in rules
                         if r.coupled and not r.unsupported
                         and "min" in r.constraints.get("clearance", {})]
            except Exception:                                   # noqa: BLE001
                pass
    else:
        dru = os.path.splitext(board_path)[0] + ".kicad_dru" if board_path else ""
        if dru and os.path.isfile(dru):
            try:
                from design_rules import parse_dru
                with open(dru, encoding="utf-8") as fh:
                    rules, _ = parse_dru(fh.read())
                vals += [r.constraints["clearance"]["min"] for r in rules
                         if r.coupled and not r.unsupported
                         and "min" in r.constraints.get("clearance", {})]
            except Exception:                                   # noqa: BLE001
                pass
    return min(vals) if vals else None


def _record_board_copper(config, pcb_data) -> None:
    """Keep the board's copper list on `config` for
    `GridRouteConfig.pad_pair_clearance`; untouched without a board."""
    copper = list(getattr(getattr(pcb_data, 'board_info', None),
                          'copper_layers', None) or [])
    if copper:
        config.board_copper_layers = copper


def _read_layer_map(input_file, pcb_data, fallback_layers):
    """({layer: mm}, notes, copper) for the board: its sibling .kicad_dru
    expanded over the board's copper list (``fallback_layers`` without one)
    and pinned up to the fab tier's clearance floor."""
    copper = None
    if pcb_data is not None and getattr(pcb_data, 'board_info', None) is not None:
        copper = list(pcb_data.board_info.copper_layers or [])
    if not copper:
        copper = list(fallback_layers or [])
    try:
        from fab_tiers import fab_floors
        floor = fab_floors(len(copper)).get('clearance')
    except Exception:
        floor = None
    lmap, notes = read_board_layer_clearances(input_file or "", copper,
                                              fab_clearance_floor=floor)
    return lmap, notes, copper


def resolve_layer_clearances(layer_clearances, input_file, pcb_data=None,
                             fallback_layers=()) -> Dict[str, float]:
    """The #498 map `install_layer_clearances` installs, for a caller that
    needs it before it has a config (route_diff's coupling gap, #1145).
    Quiet; the same precedence: an explicit dict wins, else the sibling
    .kicad_dru of ``input_file`` (or ``PCBData.source_path``)."""
    if layer_clearances is not None:
        return dict(layer_clearances)
    if not input_file:
        input_file = getattr(pcb_data, 'source_path', "") or ""
    return _read_layer_map(input_file, pcb_data, fallback_layers)[0]


def pair_gap_rule_floor(layer_map: Dict[str, float], layers,
                        track_rules: List[TrackRule] = (),
                        p_cls=frozenset(), n_cls=frozenset(),
                        coupled: bool = False
                        ) -> Tuple[float, Optional[str]]:
    """The largest .kicad_dru clearance that binds a diff pair's P against
    its own N on a layer in ``layers``, and what set it: (mm, why), or
    (0.0, None) when no rule binds (#1145).

    KiCad grades P against N like any two nets, so a layer rule (#498) on a
    layer the pair routes on and a track rule (#735) whose class takes in
    the pair (``track_pair_clearance``, pair-exact: an ``other_only`` rule
    exempts a member's own partner, and so does a "keep pairs apart" rule
    when ``coupled`` -- the two names are a pair to KiCad, #1295) both bind
    the coupled run. The caller raises the coupling gap to this and never
    lowers it, so a rule that RELAXES its layer below the class changes
    nothing. One value over every layer: a per-layer gap would need
    per-layer geometry."""
    best, why = 0.0, None
    for layer in layers or ():
        v = layer_map.get(layer) if layer_map else None
        if v is not None and v > best:
            best, why = v, f"the .kicad_dru clearance rule on {layer}"
    if track_rules:
        for layer in list(layers or ()) or [None]:
            v, rule = track_pair_clearance(track_rules, p_cls, n_cls, best,
                                           coupled=coupled, layer=layer)
            if rule is not None:
                best, why = v, (f"the .kicad_dru track rule '{rule.name}' "
                                f"(class '{rule.cls}')")
    return best, why


def install_layer_clearances(config, layer_clearances, input_file, pcb_data=None,
                             net_keepouts=False):
    """Resolve and install the #498 per-layer map on ``config``, engine-side so
    BOTH fronts inherit it (the CLI passes nothing; the GUI passes nothing --
    there is deliberately no flag or control, the .kicad_dru is the single
    source of truth). An explicit dict (tests) wins and stops the auto-read,
    mirroring the net_clearances pattern; None -> read the sibling .kicad_dru
    of ``input_file``, expanded over the BOARD's full copper list (rules may
    target layers outside the routed subset -- via keep-outs still need them)
    and pinned up to the fab tier's clearance floor. Prints what is honored.
    ``net_keepouts``: the caller stamps net-filtered keep-outs (route.py /
    route_diff.py), so the design rules derive them (net_keepouts.py)."""
    record_config_source_nets(config, pcb_data, input_file or '', family='layer')
    if layer_clearances is not None:
        _clean_lc_in, _lc_in_inv = _parse_lc_map_safe(layer_clearances)
        config.layer_clearances = dict(_clean_lc_in)
        stamp_layer_clearance_ownership(
            config, caller_lc=_clean_lc_in, dru_lc={}, dru_stem='', invalid=_lc_in_inv
        )
        _install_rules_quietly(config, input_file, pcb_data, net_keepouts)
        _record_board_copper(config, pcb_data)
        _src_path = input_file or getattr(pcb_data, 'source_path', "") or ""
        if _src_path and not getattr(config, '_dru_skipped_rules', None):
            try:
                _, _notes_exp, _ = _read_layer_map(_src_path, pcb_data, config.layers)
                _pw_h_exp = {
                    m.get('rule') for m in (getattr(getattr(config, 'rules', None),
                                                    'pairwise_clearances', None) or ())
                    if isinstance(m, dict) and m.get('rule')
                }
                _sk_exp = []
                for _n_exp in _notes_exp:
                    _mr = re.match(r"rule '([^']+)':", _n_exp)
                    if _mr and "skipped, KiCad will still enforce it" in _n_exp:
                        _rn = _mr.group(1)
                        if _rn not in _pw_h_exp and _rn not in _sk_exp:
                            _sk_exp.append(_rn)
                config._dru_skipped_rules = tuple(_sk_exp)
            except Exception:
                pass
        return
    if not input_file:
        # Engines whose signatures carry no input path (planes, fanout, oracle
        # sub-configs) discover the board file via PCBData.source_path.
        input_file = getattr(pcb_data, 'source_path', "") or ""
    _install_rules_quietly(config, input_file, pcb_data, net_keepouts)
    lmap, notes, copper = _read_layer_map(input_file, pcb_data, config.layers)
    # The copper list the map is expanded over, for pad_pair_clearance (a
    # `*.Cu` pad's shared layers are the BOARD's, not the routed subset's).
    config.board_copper_layers = list(copper)
    # One announcement per (board, map) per process -- plane/fanout runs build
    # several configs for the same board and would repeat it.
    _key = (os.path.abspath(input_file) if input_file else "",
            tuple(sorted(lmap.items())))
    _pw_handled = {
        m.get('rule') for m in (getattr(getattr(config, 'rules', None),
                                        'pairwise_clearances', None) or ())
        if isinstance(m, dict) and m.get('rule')
    }
    _skipped_rules = []
    for note in notes:
        _m_rn = re.match(r"rule '([^']+)':", note)
        if _m_rn and "skipped, KiCad will still enforce it" in note:
            _rname = _m_rn.group(1)
            if _rname not in _pw_handled and _rname not in _skipped_rules:
                _skipped_rules.append(_rname)
    try:
        config._dru_skipped_rules = tuple(_skipped_rules)
    except Exception:
        pass
    if _key not in _ANNOUNCED:
        _ANNOUNCED.add(_key)
        for note in notes:
            _m_rn = re.match(r"rule '([^']+)':", note)
            if (_m_rn and _m_rn.group(1) in _pw_handled
                    and "skipped, KiCad will still enforce it" in note):
                note = note.replace(
                    "skipped, KiCad will still enforce it",
                    "enforced by pairwise clearance rules",
                )
            print(f"  .kicad_dru: {note}")
        if lmap:
            vals = ", ".join(f"{l}:{v:g}" for l, v in sorted(lmap.items()))
            print(f"Per-layer clearance rules from the board's .kicad_dru (#498, "
                  f"replace net/class values on their layers): {vals}")
    config.layer_clearances = lmap
    stamp_layer_clearance_ownership(
        config, caller_lc={}, dru_lc=dict(lmap), dru_stem=_project_stem(input_file)
    )

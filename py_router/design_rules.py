"""KiCad design rules, resolved in KiCad's own order (#530).

ONE resolver for every constraint the router, the graders, the placer and both
front-ends care about: copper clearance, hole/edge/hole-to-hole clearance,
track width, via diameter, hole size, annular width, diff-pair gap/width,
``disallow`` and ``via_count``. Its inputs are exactly what KiCad's DRC engine
reads and its evaluation is the order ``pcbnew/drc/drc_engine.cpp`` uses,
verified against the 9.0 and master sources on 2026-09-03:

    1  pad / footprint clearance OVERRIDE on a or b (clearance kinds only):
           max(overrides), floored at rules.min_clearance -> RETURN
           (KiCad returns before it looks at a single net class or rule)
    2  the constraint vector, walked FORWARD, min/opt/max applied PER FIELD,
       the last matching rule winning each field:
           [Board Setup minimum]                 rules.min_*   (SetMin)
         + [net-class implicit rules]            clearance = max(class a, class b)
                                                 (SetMin); track_width / via /
                                                 drill / diff_pair_* are SetOpt
                                                 -- the size KiCad DRAWS, never
                                                 a floor
         + [.kicad_dru rules, file order]        each matching rule overwrites
                                                 the fields it sets
    3  zone local clearance: max(result, zone clearance)
    4  kind in {clearance, diff_pair_gap}: max(result, rules.min_clearance)
       -- the ONLY kinds with a post-loop board floor, and MEASURED on the
       installed KiCad 10.0.0 it floors a net-class value and a pad override
       but NOT an explicit custom rule (tests/oracle/constraint_agreement.py).
       A later rule may take track_width / via_diameter / hole_size /
       hole_to_hole / hole_clearance / edge_clearance BELOW the Board Setup
       minimum too, and KiCad grades the rule.
    5  fab profile floor (THIS TOOL ONLY, raise-only, disclosed when it binds)

Net classes: a net in several classes gets an AGGREGATE class that takes each
property from the highest-priority (lowest ``priority`` number) member class
that sets it; Default has the lowest priority. Rules have no priority of their
own -- file order is the order.

Two loaders build the same table: ``DesignRules.from_project`` (the sibling
``.kicad_pro`` / ``.kicad_dru`` files, the CLI path) and
``DesignRules.from_pcbnew`` (the live board, the GUI path). A parity gate
diffs ``table()`` between them. A rule this module cannot model is kept in
the table marked UNSUPPORTED with the reason, reported once per board, and
never silently dropped -- the #770 finding was that the previous reader had
never bound on a real board and said nothing about it.

Vocabulary (``kind`` strings) is KiCad's ``.kicad_dru`` constraint token,
with two additions the net-class channel needs: ``diff_pair_width`` (a class
field, not a dru token) and ``via_drill`` as an alias of ``hole_size``.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    'Constraint', 'RuleItem', 'Rule', 'DesignRules', 'Unsupported',
    'parse_dru', 'parse_condition', 'CLEARANCE_KINDS', 'SIZE_KINDS',
    'BOARD_MIN_KEYS', 'NETCLASS_OPT_KEYS', 'FAB_FLOOR_KEYS',
    'install_design_rules', 'KIND_ALIASES',
]

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------

# Every constraint token the KiCad 9/10 parser accepts, so an unknown token is
# a parse note rather than a silent drop. Only a subset is CONSUMED (see
# CONSUMED_KINDS); the rest ride in the table for disclosure.
DRU_KINDS = frozenset({
    'assertion', 'clearance', 'creepage', 'hole_clearance', 'edge_clearance',
    'hole_size', 'hole_to_hole', 'courtyard_clearance', 'silk_clearance',
    'text_height', 'text_thickness', 'track_width', 'track_angle',
    'track_segment_length', 'connection_width', 'annular_width',
    'via_diameter', 'zone_connection', 'thermal_relief_gap',
    'thermal_spoke_width', 'min_resolved_spokes', 'disallow', 'length', 'skew',
    'via_count', 'diff_pair_gap', 'diff_pair_uncoupled', 'physical_clearance',
    'physical_hole_clearance',
    # master / KiCad 10 additions
    'via_dangling', 'microvia_stack_depth', 'microvia_aspect_ratio',
    'solder_mask_expansion', 'solder_mask_sliver', 'solder_paste_abs_margin',
    'solder_paste_rel_margin', 'stub_length', 'return_path',
    'net_chain_length', 'bridged_mask',
})

# Kinds resolved as a (pairwise) SPACING: the DRC-limit family.
CLEARANCE_KINDS = frozenset({
    'clearance', 'hole_clearance', 'edge_clearance', 'hole_to_hole',
    'physical_clearance', 'physical_hole_clearance', 'courtyard_clearance',
    'silk_clearance', 'diff_pair_gap',
})
# Kinds resolved as a SIZE of one item: the draw-default family. ``opt`` is
# what we draw when free to choose; ``min``/``max`` bound it.
SIZE_KINDS = frozenset({
    'track_width', 'via_diameter', 'hole_size', 'annular_width',
    'diff_pair_width', 'connection_width',
})
# The kinds a consumer in this tool actually honours. Anything else in a
# rule is reported as "parsed, not consumed".
CONSUMED_KINDS = CLEARANCE_KINDS | SIZE_KINDS | {'disallow', 'via_count'}

# Spellings a caller may use for a kind.
KIND_ALIASES = {
    'via_drill': 'hole_size', 'via_size': 'via_diameter',
    'board_edge_clearance': 'edge_clearance', 'board_edge': 'edge_clearance',
    'hole_to_hole_clearance': 'hole_to_hole', 'min_track_width': 'track_width',
}

# kind -> the Board Setup key (.kicad_pro board.design_settings.rules).
BOARD_MIN_KEYS = {
    'clearance': 'min_clearance',
    'track_width': 'min_track_width',
    'via_diameter': 'min_via_diameter',
    'hole_size': 'min_through_hole_diameter',
    'annular_width': 'min_via_annular_width',
    'hole_to_hole': 'min_hole_to_hole',
    'hole_clearance': 'min_hole_clearance',
    'edge_clearance': 'min_copper_edge_clearance',
    'connection_width': 'min_connection',
}
# kind -> the net-class field KiCad loads as SetOpt (a draw default).
NETCLASS_OPT_KEYS = {
    'track_width': 'track_width',
    'via_diameter': 'via_diameter',
    'hole_size': 'via_drill',
    'diff_pair_width': 'diff_pair_width',
    'diff_pair_gap': 'diff_pair_gap',
}
# kind -> fab_tiers FLOOR_KEYS entry (the tool's own raise-only floor).
FAB_FLOOR_KEYS = {
    'clearance': 'clearance',
    'track_width': 'track_width',
    'via_diameter': 'via_diameter',
    'hole_size': 'via_drill',
    'hole_to_hole': 'hole_to_hole',
    'edge_clearance': 'board_edge',
    'annular_width': 'annular',
    'diff_pair_gap': 'clearance',
    'diff_pair_width': 'track_width',
}

# KiCad's Default net class carries priority INT_MAX (lowest precedence).
_DEFAULT_PRIORITY = 2147483647


def canonical_kind(kind: str) -> str:
    return KIND_ALIASES.get(kind, kind)


class Unsupported(Exception):
    """A rule construct this module deliberately does not model."""


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Constraint:
    kind: str
    min: Optional[float] = None
    opt: Optional[float] = None
    max: Optional[float] = None
    source: str = 'none'
    # for kind == 'disallow': the item types the matching rules forbid
    disallow: FrozenSet[str] = frozenset()
    # True when the fab profile floor raised ``min`` above the KiCad answer.
    fab_bound: bool = False
    # ``min`` before the fab floor, so a caller can say what KiCad would accept.
    kicad_min: Optional[float] = None
    # the custom rule that set ``min`` (None: a class, an override, the board
    # minimum), and whether that rule is a coupled-pair rule (#1293)
    min_rule: Optional[str] = None
    min_rule_coupled: bool = False
    # Codex P64-M2: per-field provenance of `kicad_min` so max/opt-only custom
    # rules never overwrite 'board minimum' provenance for `min`!
    min_source: str = ''


@dataclass(frozen=True)
class RuleItem:
    """The A / B of a KiCad rule condition. Hashable so resolutions cache."""
    type: str = 'track'                      # track | via | pad | zone | hole | footprint | graphic | text
    net_id: int = 0
    net_name: str = ''
    netclasses: FrozenSet[str] = frozenset()  # every class the net is a member of
    effective_class: str = 'Default'         # the aggregate (priority-resolved) class name
    layers: FrozenSet[str] = frozenset()
    footprint_ref: Optional[str] = None
    pad_type: Optional[str] = None           # smd | thru_hole | np_thru_hole | connect
    via_type: Optional[str] = None           # through | micro | blind_buried
    groups: FrozenSet[str] = frozenset()
    diff_pair: Optional[str] = None
    xy: Optional[Tuple[float, float]] = None
    # pad/footprint (clearance ...) override -> KiCad's early-return path
    clearance_override: Optional[float] = None
    # zone (connect_pads (clearance ...)) -> KiCad's post-loop max path
    local_clearance: Optional[float] = None
    plated: bool = True
    # the rule areas the item lies in, for an areas=True condition only
    areas: FrozenSet[str] = frozenset()
    # drill/slot hole dimensions (mm) for Hole_Size_X / Hole_Size_Y rules (#15)
    hole_size_x: float = 0.0
    hole_size_y: float = 0.0


@dataclass
class Rule:
    name: str
    order: int
    constraints: Dict[str, dict] = field(default_factory=dict)  # kind -> {min,opt,max} | {'disallow': set}
    layer_clause: Optional[str] = None       # raw token: a layer name, 'outer', 'inner', '*.Cu'
    condition_src: Optional[str] = None
    condition: object = None                  # AST, or None for unconditioned
    severity: Optional[str] = None
    unsupported: Optional[str] = None         # reason this rule is NOT evaluated
    unconsumed_kinds: List[str] = field(default_factory=list)
    # A `disallow` rule's condition parsed WITH its rule-area predicates
    # (parse_condition(areas=True)); `condition` stays None and `unsupported`
    # stays set, so the resolver never evaluates it. net_keepouts reads it.
    area_condition: object = None
    # set by net_keepouts.derive_area_keepouts when the router honours the
    # rule as a net-filtered keep-out: what it honours, for the report
    honoured: Optional[str] = None
    # the condition ANDs in AB.isCoupledDiffPair() (#1293): the rule binds a
    # diff pair's P against its own N
    coupled: bool = False
    # the condition ANDs in !AB.isCoupledDiffPair() (#1295): KiCad's "keep
    # pairs apart" rule, which binds everything EXCEPT a pair's own partner
    keep_apart: bool = False

    def layers_for(self, copper_layers: Sequence[str]) -> Optional[List[str]]:
        """Concrete copper layers this rule's (layer ...) clause names, or None
        for "every layer" (no clause)."""
        lc = self.layer_clause
        if lc is None:
            return None
        outer = [l for l in copper_layers if l in ('F.Cu', 'B.Cu')]
        if lc == 'outer':
            return outer
        if lc == 'inner':
            return [l for l in copper_layers if l not in ('F.Cu', 'B.Cu')]
        if lc in ('*.Cu', '*'):
            return list(copper_layers)
        return [lc] if lc in copper_layers else []


# --------------------------------------------------------------------------
# .kicad_dru parsing (s-expression) -- reuses kicad_dru's tokenizer
# --------------------------------------------------------------------------

_VAL = re.compile(r"^(-?[0-9.]+)\s*(mm|mil|in|um|nm|deg)?$")
_UNIT_MM = {"mm": 1.0, "mil": 0.0254, "in": 25.4, "um": 0.001, "nm": 1e-6,
            "deg": 1.0, None: 1.0}


def _to_num(tok) -> Optional[float]:
    import math as _m_tn
    if isinstance(tok, list):
        return None
    m = _VAL.match(str(tok).strip())
    if not m:
        return None
    try:
        v = float(m.group(1)) * _UNIT_MM[m.group(2)]
    except (ValueError, KeyError, OverflowError):
        return None
    if not _m_tn.isfinite(v):
        return None
    return v


def validate_dru_structure(text: str) -> None:
    """Reject malformed rule containers before a consumer certifies coverage.

    The legacy list parser is permissive and can drop an unterminated rule.
    Quotes, escapes and line comments must not count as structural parentheses.
    This validates structure only, not KiCad's full rule grammar.
    """
    depth = 0
    quoted = escaped = comment = False
    for char in text:
        if comment:
            comment = char != '\n'
        elif escaped:
            escaped = False
        elif quoted:
            if char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '#':
            comment = True
        elif char == '"':
            quoted = True
        elif char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
            if depth < 0:
                raise ValueError('unmatched closing parenthesis in custom rules')
    if quoted:
        raise ValueError('unterminated quoted string in custom rules')
    if depth:
        raise ValueError('unclosed parenthesis in custom rules')
    from kicad_dru import _tokenize, _parse_nodes
    for node in _parse_nodes(_tokenize(text)):
        if (not isinstance(node, list) or not node
                or not isinstance(node[0], str) or node[0] not in ('version', 'rule')):
            raise ValueError('unsupported top-level form in custom rules')
        if len(node) < 2 or isinstance(node[1], list):
            raise ValueError('missing version or rule name in custom rules')
        if node[0] == 'version':
            if len(node) != 2:
                raise ValueError('malformed version in custom rules')
            continue
        _seen_by_kind = {}
        for clause in node[2:]:
            if (not isinstance(clause, list) or len(clause) < 2
                    or not isinstance(clause[0], str)
                    or clause[0] not in ('severity', 'layer', 'condition', 'constraint')
                    or isinstance(clause[1], list)):
                raise ValueError('unsupported rule clause in custom rules')
            # Codex P42-M1, P43-M1, P44-M1, P45-M1: strictly validate recognized
            # constraint grammar across ALL clauses of the same rule & kind!
            if clause[0] == 'constraint':
                _ck = canonical_kind(str(clause[1]))
                if _ck in DRU_KINDS:
                    if len(clause) < 3:
                        raise ValueError(f'empty constraint {_ck} in custom rules')
                    if _ck in ('disallow', 'zone_connection', 'assertion', 'return_path', 'bridged_mask'):
                        for _sub in clause[2:]:
                            if isinstance(_sub, list):
                                if not _sub or not isinstance(_sub[0], str):
                                    raise ValueError(f'malformed constraint {_ck} in custom rules')
                    else:
                        _seen_b = _seen_by_kind.setdefault(_ck, {})
                        for _sub in clause[2:]:
                            if (not isinstance(_sub, list) or len(_sub) != 2
                                    or not isinstance(_sub[0], str)
                                    or _sub[0] not in ('min', 'opt', 'max')
                                    or isinstance(_sub[1], list)):
                                raise ValueError(f'malformed constraint {_ck} bound {_sub!r} in custom rules')
                            _bval = _to_num(_sub[1])
                            if _bval is None:
                                raise ValueError(f'malformed constraint {_ck} bound {_sub!r} in custom rules')
                            if _sub[0] in _seen_b:
                                raise ValueError(f'duplicate constraint {_ck} bound {_sub[0]!r} in custom rules')
                            _seen_b[_sub[0]] = float(_bval)
                        if ('min' in _seen_b and 'opt' in _seen_b
                                and _seen_b['min'] > _seen_b['opt'] + 1e-9):
                            raise ValueError(f'inconsistent constraint {_ck} bounds (min > opt) in custom rules')
                        if ('opt' in _seen_b and 'max' in _seen_b
                                and _seen_b['opt'] > _seen_b['max'] + 1e-9):
                            raise ValueError(f'inconsistent constraint {_ck} bounds (opt > max) in custom rules')
                        if ('min' in _seen_b and 'max' in _seen_b
                                and _seen_b['min'] > _seen_b['max'] + 1e-9):
                            raise ValueError(f'inconsistent constraint {_ck} bounds (min > max) in custom rules')
            elif clause[0] == 'condition':
                _cond_s = str(clause[1]).strip()
                if not _cond_s:
                    raise ValueError('empty condition expression in custom rules')
                _ctoks = []
                _ci = 0
                _cn = len(_cond_s)
                while _ci < _cn:
                    _cc = _cond_s[_ci]
                    if _cc.isspace():
                        _ci += 1
                        continue
                    if _cc in ("'", '"'):
                        _q = _cc
                        _q_start = _ci + 1
                        _ci += 1
                        _closed_q = False
                        while _ci < _cn:
                            if _cond_s[_ci] == '\\':
                                _ci += 2
                                continue
                            if _cond_s[_ci] == _q:
                                _closed_q = True
                                _q_end = _ci
                                _ci += 1
                                break
                            _ci += 1
                        if not _closed_q:
                            raise ValueError('unterminated string in custom rule condition')
                        _ctoks.append(('STR', _cond_s[_q_start:_q_end]))
                        continue
                    if _cond_s[_ci:_ci + 2] in ('&&', '||', '==', '!=', '<=', '>='):
                        _ctoks.append(('BINOP', _cond_s[_ci:_ci + 2]))
                        _ci += 2
                        continue
                    if _cc in ('<', '>', '+', '-', '*', '/'):
                        _ctoks.append(('BINOP', _cc))
                        _ci += 1
                        continue
                    if _cc == '!':
                        _ctoks.append(('UNOP', '!'))
                        _ci += 1
                        continue
                    if _cc in ('(', ')', ','):
                        _ctoks.append((_cc, _cc))
                        _ci += 1
                        continue
                    _cj = _ci
                    while _cj < _cn and not _cond_s[_cj].isspace() and _cond_s[_cj] not in ('(', ')', ',', '!', '&', '|', '=', '<', '>', '+', '-', '*', '/', "'", '"'):
                        _cj += 1
                    if _cj == _ci:
                        raise ValueError('unexpected operator in custom rule condition')
                    _ctoks.append(('IDENT', _cond_s[_ci:_cj]))
                    _ci = _cj
                if not _ctoks:
                    raise ValueError('empty condition expression in custom rules')
                if _ctoks[0][0] in ('BINOP', ',', ')') or _ctoks[-1][0] in ('BINOP', 'UNOP', ',', '('):
                    raise ValueError('incomplete operator expression in custom rule condition')
                _ZERO_ARG_PRED = {'ismicrovia', 'isblindburiedvia', 'isplated', 'iscoupleddiffpair'}
                _ONE_STR_PRED = {
                    'hasnetclass', 'hasexactnetclass', 'onlayer', 'existsonlayer',
                    'memberoffootprint', 'memberofgroup', 'indiffpair',
                    'insidearea', 'intersectsarea', 'enclosedbyarea',
                }
                # Codex P47-M5: recognized predicate identifiers MUST be followed by '('
                for _ci_p, (_ptk, _ptv) in enumerate(_ctoks):
                    if _ptk == 'IDENT':
                        _p_fn = _ptv.rsplit('.', 1)[-1].lower()
                        if _p_fn in _ZERO_ARG_PRED or _p_fn in _ONE_STR_PRED:
                            if _ci_p + 1 >= len(_ctoks) or _ctoks[_ci_p + 1][0] != '(':
                                raise ValueError(f'predicate {_ptv} requires call parentheses ()')
                _paren_stack = []
                _prev_t = None
                _prev_v = None
                for _tk, _tv in _ctoks:
                    if _tk == '(':
                        if _prev_t in ('STR', ')'):
                            raise ValueError('missing operator before "(" in custom rule condition')
                        # Record nested '(' inside an enclosing call's argument list (Codex P45-M2)
                        if _paren_stack and _paren_stack[-1][0]:
                            if not _paren_stack[-1][2]:
                                _paren_stack[-1][2].append([])
                            _paren_stack[-1][2][-1].append(('(', '('))
                        if _prev_t == 'IDENT':
                            _paren_stack.append([True, str(_prev_v or ''), []])
                        else:
                            _paren_stack.append([False, '', None])
                    elif _tk == ')':
                        if not _paren_stack or _prev_t in ('BINOP', 'UNOP', ','):
                            raise ValueError('malformed parentheses in custom rule condition')
                        _is_call, _call_id, _call_args = _paren_stack.pop()
                        if _prev_t == '(' and not _is_call:
                            raise ValueError('empty parentheses in custom rule condition')
                        if _paren_stack and _paren_stack[-1][0]:
                            if not _paren_stack[-1][2]:
                                _paren_stack[-1][2].append([])
                            _paren_stack[-1][2][-1].append((')', ')'))
                        if _is_call:
                            _dot_parts = _call_id.split('.')
                            _single_dot = (len(_dot_parts) == 2 and bool(_dot_parts[0]) and bool(_dot_parts[1]))
                            _fn_base = _dot_parts[-1].lower() if _dot_parts else ''
                            _item_pfx = _dot_parts[0].upper() if _single_dot else ''
                            if _fn_base in _ZERO_ARG_PRED:
                                if not _single_dot:
                                    raise ValueError(f'predicate {_call_id}() requires single A/B/AB target prefix')
                                if _call_args:
                                    raise ValueError(f'predicate {_call_id}() takes no arguments')
                                if _fn_base == 'iscoupleddiffpair':
                                    if _item_pfx != 'AB':
                                        raise ValueError(f'predicate {_call_id}() requires AB')
                                elif _item_pfx not in ('A', 'B'):
                                    raise ValueError(f'predicate {_call_id}() requires A or B')
                            elif _fn_base in _ONE_STR_PRED:
                                if not _single_dot or _item_pfx not in ('A', 'B'):
                                    raise ValueError(f'predicate {_call_id}() requires single A or B target prefix')
                                if len(_call_args) != 1 or len(_call_args[0]) != 1 or _call_args[0][0][0] != 'STR' or not _call_args[0][0][1]:
                                    raise ValueError(f'predicate {_call_id}() requires one non-empty string argument')
                    elif _tk == ',':
                        if not _paren_stack or not _paren_stack[-1][0] or _prev_t in ('(', ',', 'BINOP', 'UNOP'):
                            raise ValueError('misplaced comma in custom rule condition')
                        _paren_stack[-1][2].append([])
                    else:
                        if _tk == 'BINOP':
                            if _prev_t in (None, 'BINOP', 'UNOP', '(', ','):
                                if _tv not in ('+', '-'):
                                    raise ValueError('consecutive operators in custom rule condition')
                        elif _tk == 'UNOP':
                            if _prev_t in ('IDENT', 'STR', ')'):
                                raise ValueError('missing operator before "!" in custom rule condition')
                        elif _tk in ('IDENT', 'STR'):
                            if _prev_t in ('IDENT', 'STR', ')'):
                                raise ValueError('adjacent operands without operator in custom rule condition')
                        if _paren_stack and _paren_stack[-1][0]:
                            if not _paren_stack[-1][2]:
                                _paren_stack[-1][2].append([])
                            _paren_stack[-1][2][-1].append((_tk, _tv))
                    _prev_t = _tk
                    _prev_v = _tv
                if _paren_stack:
                    raise ValueError('unclosed parenthesis in custom rule condition')


def _extract_dru_referenced_netclasses(rules) -> Set[str]:
    """Extract all netclass names referenced by supported KiCad DRU class
    predicates (`NetClass == '...'`, `NetClass != '...'`, `hasNetclass('...')`,
    `hasExactNetclass('...')`, case-insensitive on property/function names while
    preserving exact case of the class-name literal) from active rules
    (Codex P43-H3, P44-H2)."""
    out: Set[str] = set()

    def _walk_ast(node):
        if not isinstance(node, tuple) or not node:
            return
        op = node[0]
        if op == 'call' and len(node) >= 4:
            if node[2] in ('hasnetclass', 'hasexactnetclass'):
                _cargs = node[3]
                if _cargs and isinstance(_cargs[0], str) and _cargs[0]:
                    out.add(_cargs[0])
            return
        if op == 'cmp' and len(node) >= 4:
            _l, _r = node[2], node[3]
            if node[1] in ('==', '!='):
                if (isinstance(_l, tuple) and len(_l) >= 3 and _l[0] == 'prop' and _l[2] == 'netclass'
                        and isinstance(_r, tuple) and len(_r) >= 2 and _r[0] == 'lit' and isinstance(_r[1], str) and _r[1]):
                    out.add(_r[1])
                if (isinstance(_r, tuple) and len(_r) >= 3 and _r[0] == 'prop' and _r[2] == 'netclass'
                        and isinstance(_l, tuple) and len(_l) >= 2 and _l[0] == 'lit' and isinstance(_l[1], str) and _l[1]):
                    out.add(_l[1])
            # Codex P45-H1: always recurse into comparison operands so nested
            # calls like `A.hasNetclass('Ghost') != B.hasNetclass('Heavy')` are visited!
            if isinstance(_l, tuple):
                _walk_ast(_l)
            if isinstance(_r, tuple):
                _walk_ast(_r)
            return
        for _ch in node[1:]:
            if isinstance(_ch, tuple):
                _walk_ast(_ch)
            elif isinstance(_ch, (list, set, frozenset)):
                for _sub in _ch:
                    if isinstance(_sub, tuple):
                        _walk_ast(_sub)

    for _rr in (rules or ()):
        if getattr(_rr, 'severity', '') in ('ignore', 'exclusion'):
            continue
        _ast = getattr(_rr, 'condition', None)
        if _ast is not None:
            _walk_ast(_ast)
        _area_ast = getattr(_rr, 'area_condition', None)
        if _area_ast is not None:
            _walk_ast(_area_ast)
        if _ast is None and _area_ast is None:
            _cs = getattr(_rr, 'condition_src', None) or ''
            if not _cs:
                continue
            for _m in re.finditer(r"netclass\s*(?:==|!=)\s*['\"]([^'\"]+)['\"]", _cs, re.IGNORECASE):
                out.add(_m.group(1))
            for _m in re.finditer(r"['\"]([^'\"]+)['\"]\s*(?:==|!=)\s*[AB]\.netclass\b", _cs, re.IGNORECASE):
                out.add(_m.group(1))
            for _m in re.finditer(r"\b(?:hasnetclass|hasexactnetclass)\s*\(\s*['\"]([^'\"]+)['\"]\s*\)", _cs, re.IGNORECASE):
                out.add(_m.group(1))
    return out


def _referenced_assigned_classes(net_names: Dict[int, str], assigns: Dict[str, List[str]], pats: List[Tuple[str, str]]) -> Set[str]:
    """Return all non-Default netclass names assigned to any net in `net_names`."""
    ref: Set[str] = set()
    for _nm_r in (net_names or {}).values():
        for _cn_r in (assigns or {}).get(_nm_r, ()):
            if _cn_r and _cn_r != 'Default':
                ref.add(_cn_r)
        for _pat_r, _cn_r in (pats or ()):
            if not _pat_r or not _cn_r or _cn_r == 'Default':
                continue
            try:
                if fnmatch.fnmatchcase(_nm_r, _pat_r):
                    ref.add(_cn_r)
            except Exception:
                pass
    return ref


def parse_dru(text: str) -> Tuple[List[Rule], List[str]]:
    """Every rule in a .kicad_dru, in file order, with every constraint and
    every min/opt/max. Returns (rules, notes). A rule whose condition or layer
    clause is outside the modelled subset is returned with ``unsupported`` set
    (never dropped)."""
    from kicad_dru import _tokenize, _parse_nodes
    rules: List[Rule] = []
    notes: List[str] = []
    for order, node in enumerate(_parse_nodes(_tokenize(text))):
        if not isinstance(node, list) or not node or node[0] != 'rule':
            continue
        name = node[1] if len(node) > 1 and not isinstance(node[1], list) else '?'
        rule = Rule(name=str(name), order=order)
        for item in node[2:]:
            if not isinstance(item, list) or not item:
                continue
            head = item[0]
            if head == 'severity' and len(item) >= 2:
                rule.severity = str(item[1])
            elif head == 'layer' and len(item) >= 2:
                rule.layer_clause = str(item[1])
            elif head == 'condition' and len(item) >= 2:
                rule.condition_src = str(item[1])
            elif head == 'constraint' and len(item) >= 2:
                kind = canonical_kind(str(item[1]))
                if kind not in DRU_KINDS:
                    notes.append(f"rule '{rule.name}': unknown constraint "
                                 f"'{item[1]}' -- kept in the table, not evaluated")
                if kind == 'disallow':
                    rule.constraints['disallow'] = {
                        'disallow': {str(t).lower() for t in item[2:]
                                     if not isinstance(t, list)}}
                    continue
                spec = rule.constraints.setdefault(kind, {})
                for sub in item[2:]:
                    if isinstance(sub, list) and sub and sub[0] in ('min', 'opt', 'max') \
                            and len(sub) >= 2:
                        v = _to_num(sub[1])
                        if v is None:
                            rule.unsupported = (f"constraint {kind} {sub[0]} value "
                                                f"{sub[1]!r} is not a number")
                        elif sub[0] in spec:
                            rule.unsupported = f"duplicate constraint {kind} bound {sub[0]!r}"
                        else:
                            spec[sub[0]] = v
                    elif not isinstance(sub, list):
                        # bare token value (zone_connection solid, etc.)
                        spec.setdefault('tokens', []).append(str(sub))
                if rule.unsupported is None:
                    _mn, _op, _mx = spec.get('min'), spec.get('opt'), spec.get('max')
                    if ((_mn is not None and _op is not None and _mn > _op + 1e-9)
                            or (_op is not None and _mx is not None and _op > _mx + 1e-9)
                            or (_mn is not None and _mx is not None and _mn > _mx + 1e-9)):
                        rule.unsupported = f"inconsistent constraint {kind} bounds"
        if rule.severity in ('ignore', 'exclusion'):
            rule.unsupported = f"severity {rule.severity}"
        if rule.condition_src is not None and rule.unsupported is None:
            try:
                rule.condition = parse_condition(rule.condition_src)
                rule.coupled, rule.keep_apart = _coupled_terms(rule.condition)
            except Unsupported as e:
                rule.unsupported = f"condition: {e}"
                # A rule that only disallows, on a rule area: the routing
                # steps read it as a net-filtered keep-out (net_keepouts);
                # the resolver and every other step still do not.
                if set(rule.constraints) == {'disallow'}:
                    try:
                        rule.area_condition = parse_condition(rule.condition_src,
                                                              areas=True)
                    except Unsupported:
                        pass
                    else:
                        rule.unsupported = (f"condition: {e} here; route.py and "
                                            f"route_diff.py read it as a "
                                            f"net-filtered keep-out")
        if rule.layer_clause is not None and rule.unsupported is None:
            lc = rule.layer_clause
            if not (lc in ('outer', 'inner', '*.Cu', '*') or lc.endswith('.Cu')):
                rule.unsupported = f"layer clause {lc!r} (non-copper)"
        rule.unconsumed_kinds = sorted(k for k in rule.constraints
                                       if k not in CONSUMED_KINDS)
        rules.append(rule)
    return rules, notes


# --------------------------------------------------------------------------
# Condition expressions
# --------------------------------------------------------------------------
# Grammar (the KiCad rule language subset we evaluate):
#   expr   := or
#   or     := and ('||' and)*
#   and    := not ('&&' not)*
#   not    := '!' not | atom
#   atom   := '(' expr ')' | cmp
#   cmp    := term (('=='|'!=') term)?
#   term   := ITEM '.' NAME '(' args ')' | ITEM '.' NAME | STRING | NUMBER | 'L'
# Supported properties: NetClass, NetName, Net, Type, Layer, Pad_Type, Via_Type
# Supported functions: hasNetclass, hasExactNetclass, onLayer, existsOnLayer,
#   isMicroVia, isBlindBuriedVia, isPlated, memberOfFootprint, memberOfGroup,
#   inDiffPair('pattern') (#1295), and AB.isCoupledDiffPair() as a term of an
#   AND only, positive (#1293: the pair's own P<->N rule) or negated (#1295:
#   KiCad's "keep pairs apart" rule); OR'ed or compared it stays Unsupported
# Recognised but NOT modelled (-> Unsupported): intersectsArea, enclosedByArea,
#   insideArea (each modelled ONLY for a `disallow` rule's net-filtered keep-out:
#   parse_condition(areas=True), net_keepouts.derive_area_keepouts),
#   intersectsCourtyard, intersectsFrontCourtyard, intersectsBackCourtyard,
#   isCoupledDiffPair in any other position, fromTo, memberOfSheet,
#   memberOfSheetOrChildren, hasComponentClass, getField, and any numeric
#   comparison (<, >, arithmetic).

_TOKEN = re.compile(r"""
    \s*(?:
        (?P<str>'[^']*'|"[^"]*") |
        (?P<op>==|!=|&&|\|\||<=|>=|[<>!()+\-*/]) |
        (?P<num>-?\d+(?:\.\d+)?\s*(?:mm|mil|in|um|nm)?) |
        (?P<name>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?) |
        (?P<comma>,)
    )""", re.VERBOSE)

_SUPPORTED_PROPS = {'netclass', 'netname', 'net', 'type', 'layer', 'pad_type',
                    'via_type', 'hole_size_x', 'hole_size_y', 'hole_size', 'drill'}
_SUPPORTED_FUNCS = {'hasnetclass', 'hasexactnetclass', 'onlayer', 'existsonlayer',
                    'ismicrovia', 'isblindburiedvia', 'isplated',
                    'memberoffootprint', 'memberofgroup', 'indiffpair'}
# Canonical selector classification shared with pairwise_clearances.py (Codex P24-H1/H3).
LAYER_SELECTOR_PROPS = frozenset({'layer'})
LAYER_SELECTOR_FUNCS = frozenset({'onlayer', 'existsonlayer'})
ITEM_INSTANCE_PROPS = frozenset({'pad_type', 'via_type', 'hole_size_x', 'hole_size_y', 'hole_size', 'drill'})
ITEM_INSTANCE_FUNCS = frozenset({'ismicrovia', 'isblindburiedvia', 'isplated', 'memberoffootprint', 'memberofgroup'})
#: Rule-area predicates. KiCad's insideArea() is the older spelling of
#: intersectsArea() and KiCad 10 still grades it.
_AREA_FUNCS = {'insidearea', 'intersectsarea', 'enclosedbyarea'}
_KNOWN_UNSUPPORTED_FUNCS = {
    'insidearea', 'intersectsarea', 'enclosedbyarea', 'intersectscourtyard',
    'intersectsfrontcourtyard', 'intersectsbackcourtyard',
    'iscoupleddiffpair', 'fromto', 'memberofsheet', 'memberofsheetorchildren',
    'hascomponentclass', 'getfield', 'isbetween',
}


_LEN_UNIT_MM = {
    '': 1.0,
    'mm': 1.0,
    'mil': 0.0254,
    'in': 25.4,
    'um': 0.001,
    'nm': 1e-6,
}
_LEN_RE = re.compile(r'^(-?\d+(?:\.\d+)?)\s*(mm|mil|in|um|nm)?$')


def _parse_length_mm(tok: str) -> Optional[float]:
    m = _LEN_RE.match(tok.strip())
    if not m:
        return None
    return float(m.group(1)) * _LEN_UNIT_MM[m.group(2) or '']


def _tokens(src: str):
    pos = 0
    out = []
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m or m.end() == pos:
            if src[pos:].strip() == '':
                break
            raise Unsupported(f"cannot tokenize {src[pos:pos + 20]!r}")
        pos = m.end()
        kind = m.lastgroup
        if kind is None:
            continue
        out.append((kind, m.group(kind).strip()))
    return out


class _Parser:
    def __init__(self, src: str, areas: bool = False):
        self.toks = _tokens(src)
        self.i = 0
        self.areas = areas

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def take(self, kind=None, val=None):
        k, v = self.peek()
        if k is None or (kind and k != kind) or (val is not None and v != val):
            raise Unsupported(f"unexpected {v!r} (wanted {val or kind})")
        self.i += 1
        return v

    def parse(self):
        node = self.or_()
        if self.i != len(self.toks):
            raise Unsupported(f"trailing {self.peek()[1]!r}")
        return node

    def or_(self):
        node = self.and_()
        while self.peek() == ('op', '||'):
            self.take()
            node = ('or', node, self.and_())
        return node

    def and_(self):
        node = self.not_()
        while self.peek() == ('op', '&&'):
            self.take()
            node = ('and', node, self.not_())
        return node

    def not_(self):
        if self.peek() == ('op', '!'):
            self.take()
            return ('not', self.not_())
        return self.atom()

    def atom(self):
        if self.peek() == ('op', '('):
            self.take()
            node = self.or_()
            self.take('op', ')')
            return node
        return self.cmp()

    def cmp(self):
        lhs = self.term()
        k, v = self.peek()
        if k == 'op' and v in ('==', '!=', '<', '>', '<=', '>='):
            self.take()
            rhs = self.term()
            if v in ('<', '>', '<=', '>='):
                # Only allow numeric comparisons on modelled numeric props / numeric literals
                _num_props = {'hole_size_x', 'hole_size_y', 'hole_size', 'drill'}
                def _is_num_node(nd):
                    return (nd[0] == 'num'
                            or (nd[0] == 'prop' and nd[2] in _num_props))
                if not (_is_num_node(lhs) and _is_num_node(rhs)):
                    raise Unsupported(f"numeric comparison/arithmetic ({v})")
            return ('cmp', v, lhs, rhs)
        if k == 'op' and v in ('+', '-', '*', '/'):
            raise Unsupported(f"numeric comparison/arithmetic ({v})")
        return lhs

    def term(self):
        k, v = self.peek()
        if k == 'str':
            self.take()
            return ('lit', v[1:-1])
        if k == 'num':
            self.take()
            val_mm = _parse_length_mm(v)
            if val_mm is None:
                raise Unsupported(f"unparseable numeric literal {v!r}")
            return ('num', val_mm)
        if k == 'name':
            self.take()
            if '.' not in v:
                if v == 'L':
                    return ('L',)
                raise Unsupported(f"bare identifier {v!r}")
            item, name = v.split('.', 1)
            item_u = item.upper()
            if item_u not in ('A', 'B', 'AB'):
                raise Unsupported(f"item {item!r}")
            lname = name.lower()
            if self.peek() == ('op', '('):
                self.take()
                args = []
                while self.peek() != ('op', ')'):
                    ak, av = self.peek()
                    if ak == 'str':
                        args.append(av[1:-1])
                        self.take()
                    elif ak == 'comma':
                        self.take()
                    else:
                        raise Unsupported(f"argument {av!r} to {name}()")
                self.take('op', ')')
                if lname == 'iscoupleddiffpair':
                    if item_u != 'AB' or args:
                        raise Unsupported(f"{item}.{name}() takes no arguments on AB")
                    return ('coupled',)
                if self.areas and lname in _AREA_FUNCS:
                    if item_u == 'AB' or len(args) != 1 or not args[0]:
                        raise Unsupported(f"{name}() requires one non-empty area name")
                    return ('area', item_u, lname, args[0])
                if lname in _KNOWN_UNSUPPORTED_FUNCS or lname not in _SUPPORTED_FUNCS:
                    raise Unsupported(f"predicate {name}() not modelled")
                if item_u == 'AB':
                    raise Unsupported(f"{item}.{name}() invalid on AB")
                if lname in ('ismicrovia', 'isblindburiedvia', 'isplated'):
                    if args:
                        raise Unsupported(f"{item}.{name}() takes no arguments")
                else:
                    if len(args) != 1 or not args[0]:
                        raise Unsupported(f"{item}.{name}() requires one non-empty string argument")
                return ('call', item_u, lname, tuple(args))
            if lname not in _SUPPORTED_PROPS:
                raise Unsupported(f"property {name} not modelled")
            return ('prop', item_u, lname)
        raise Unsupported(f"unexpected token {v!r}")


def parse_condition(src: str, areas: bool = False):
    """AST for a rule condition, or raise Unsupported. With ``areas`` the
    rule-area predicates parse too, as ('area', item, fn, name) nodes that
    `_eval` answers from RuleItem.areas. Only net_keepouts asks for that, on
    a `disallow` rule: everywhere else an area predicate stays Unsupported,
    so a `!A.intersectsArea()` clearance rule is not read as matching
    every item on the board.

    AB.isCoupledDiffPair() parses only as a term of an AND, positive (#1293,
    the form that gives a pair its own P<->N clearance) or negated (#1295,
    KiCad's "keep pairs apart" rule, which binds everything but the pair's
    own partner). OR'ed or compared it raises Unsupported, so such a rule
    stays unread rather than half-read."""
    node = _Parser(src, areas=areas).parse()
    if _contains_coupled(node) and _coupled_terms(node) is None:
        raise Unsupported("AB.isCoupledDiffPair() is modelled only as a "
                          "term ANDed into the condition, or its negation")
    return node


def _contains_coupled(node) -> bool:
    if not isinstance(node, tuple) or not node:
        return False
    if node[0] == 'coupled':
        return True
    return any(_contains_coupled(c) for c in node[1:] if isinstance(c, tuple))


def _coupled_terms(node):
    """(positive, negated): whether the condition ANDs in AB.isCoupledDiffPair()
    and whether it ANDs in its negation, or None when a coupled node sits
    anywhere else (under an OR, a comparison, a double negation)."""
    if node is None or not _contains_coupled(node):
        return False, False
    if node == ('coupled',):
        return True, False
    if node == ('not', ('coupled',)):
        return False, True
    if node[0] == 'and':
        pos = neg = False
        for c in node[1:]:
            t = _coupled_terms(c)
            if t is None:
                return None
            pos, neg = pos or t[0], neg or t[1]
        return pos, neg
    return None


def match_dp_suffix(name: str) -> Tuple[int, str, str]:
    """KiCad's DRC_ENGINE::MatchDpSuffix, ported exactly (#1293; identical in
    9.0 and master): (polarity, complement net name, base name), or
    (0, '', '') for a name with no pair suffix.

    Scanning from the end, digits and '_' are skipped and the first other
    character decides: '+'/'P' is the positive side, '-'/'N' the negative
    one, case-sensitive. The base drops the polarity character and every
    digit or '_' after it; the complement puts them back around the opposite
    character. 'DATA_P_1' -> (1, 'DATA_N_1', 'DATA_'); 'D+1' -> (1, 'D-1',
    'D'). No separator is required, so 'SPIN' is the N side of 'SPI'."""
    rv, count, comp = 0, 0, ''
    for ch in reversed(name):
        if '0' <= ch <= '9' or ch == '_':
            count += 1
            continue
        if ch == '+':
            comp, rv = '-', 1
        elif ch == '-':
            comp, rv = '+', -1
        elif ch == 'N':
            comp, rv = 'P', -1
        elif ch == 'P':
            comp, rv = 'N', 1
        break
    if rv == 0:
        return 0, '', ''
    count += 1
    base = name[:len(name) - count]
    return rv, base + comp + name[len(name) - count + 1:], base


#: Constraint kinds KiCad evaluates "only in the context of a diffpair" and so
#: for which AB.isCoupledDiffPair() holds with no B when the complement net
#: exists (isCoupledDiffPairFunc; master adds net_chain_length).
_DP_CONTEXT_KINDS = frozenset({'diff_pair_gap', 'length', 'skew',
                               'net_chain_length'})


def _is_coupled(a: Optional['RuleItem'], b: Optional['RuleItem'], ctx) -> bool:
    """KiCad's isCoupledDiffPairFunc: B's net is the complement of A's."""
    if a is None or not a.net_name:
        return False
    rv, comp, _base = match_dp_suffix(a.net_name)
    if not rv:
        return False
    kind, nets = ctx if ctx is not None else (None, frozenset())
    if kind in _DP_CONTEXT_KINDS and comp in nets:
        return True
    return b is not None and b.net_name == comp


def _wx_matches(pattern: str, text: str) -> bool:
    """wxString::Matches: '*' and '?' are the only wildcards, case-sensitive
    (fnmatch would also read '[...]' as a character class)."""
    rx = ''.join('.*' if ch == '*' else '.' if ch == '?' else re.escape(ch)
                 for ch in pattern)
    return re.fullmatch(rx, text, re.DOTALL) is not None


def _in_diff_pair(it: 'RuleItem', pattern: str, ctx) -> bool:
    """KiCad's inDiffPairFunc (#1295; identical in 9.0 and master): the
    item's net has a pair suffix (MatchDpSuffix), its complement net exists on
    the board, and the pair's base name matches ``pattern`` -- or, when the
    base ends in '_', the base before that last '_' does."""
    if not it.net_name:
        return False
    rv, comp, base = match_dp_suffix(it.net_name)
    nets = ctx[1] if ctx is not None else frozenset()
    if not rv or comp not in nets:
        return False
    if _wx_matches(pattern, base):
        return True
    return base.endswith('_') and _wx_matches(pattern, base[:base.rfind('_')])


def _norm_type(t: Optional[str]) -> str:
    return (t or '').lower().replace('-', '_').replace(' ', '_')


_PAD_TYPE_NAMES = {'smd': 'smd', 'through_hole': 'thru_hole', 'thru_hole': 'thru_hole',
                   'connector': 'connect', 'connect': 'connect',
                   'npth,_mechanical': 'np_thru_hole', 'npth': 'np_thru_hole',
                   'np_thru_hole': 'np_thru_hole'}
_VIA_TYPE_NAMES = {'through': 'through', 'micro': 'micro', 'blind/buried': 'blind_buried',
                   'blind_buried': 'blind_buried'}


def _eval(node, a: RuleItem, b: Optional[RuleItem], layer: Optional[str],
          ctx=None):
    """``ctx`` is (constraint kind, the board's net names) -- what
    AB.isCoupledDiffPair() reads beyond A and B."""
    op = node[0]
    if op == 'or':
        return _eval(node[1], a, b, layer, ctx) or _eval(node[2], a, b, layer, ctx)
    if op == 'and':
        return _eval(node[1], a, b, layer, ctx) and _eval(node[2], a, b, layer, ctx)
    if op == 'not':
        return not _eval(node[1], a, b, layer, ctx)
    if op == 'coupled':
        return _is_coupled(a, b, ctx)
    if op == 'cmp':
        _, cop, lhs, rhs = node
        lv = _value(lhs, a, b, layer, ctx)
        rv = _value(rhs, a, b, layer, ctx)
        if cop in ('<', '>', '<=', '>='):
            if lv is None or rv is None:
                return False
            try:
                lf, rf = float(lv), float(rv)
            except (TypeError, ValueError):
                return False
            if cop == '<':
                return lf < rf - 1e-9
            if cop == '>':
                return lf > rf + 1e-9
            if cop == '<=':
                return lf <= rf + 1e-9
            return lf >= rf - 1e-9
        if lhs[0] == 'prop' and rhs[0] == 'prop' and lhs[2] == 'net' and rhs[2] == 'net':
            eq = (lv == rv)
        elif isinstance(lv, str) and isinstance(rv, str):
            eq = _cmp_strings(lhs, lv, rv)
        elif isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
            eq = abs(float(lv) - float(rv)) <= 1e-9
        else:
            eq = (lv == rv)
        return eq if cop == '==' else not eq
    if op == 'call':
        return bool(_call(node, a, b, layer, ctx))
    if op == 'area':
        it = _item(node[1], a, b)
        return it is not None and node[3] in it.areas
    if op == 'prop':
        v = _value(node, a, b, layer)
        return bool(v)
    if op == 'lit':
        return bool(node[1])
    if op == 'L':
        return bool(layer)
    raise Unsupported(f"node {op}")


def _cmp_strings(lhs_node, lv: str, rv: str) -> bool:
    prop = lhs_node[2] if lhs_node[0] == 'prop' else None
    if prop in ('type', 'pad_type', 'via_type'):
        return _norm_type(lv) == _norm_type(rv)
    if prop == 'netclass':
        # NetClass == 'X' is true for any class the net is a member of (its
        # aggregate class included); this is the lenient reading and agrees
        # with KiCad on every single-membership board.
        return lv == rv or rv in lv.split(',')
    if prop == 'layer':
        # KiCad accepts wildcards in layer names ('*.Cu').
        return fnmatch.fnmatchcase(lv, rv) if any(ch in rv for ch in '*?[') else lv == rv
    if prop in ('netname', 'net'):
        # KiCad uses wxString::Matches ('*' and '?' wildcards) on NetName / Net (GitHub #7).
        return _wx_matches(rv, lv) if ('*' in rv or '?' in rv) else lv == rv
    return lv == rv


def _item(which: str, a: RuleItem, b: Optional[RuleItem]) -> Optional[RuleItem]:
    if which == 'A':
        return a
    if which == 'B':
        return b
    return None


def _value(node, a, b, layer, ctx=None):
    op = node[0]
    if op == 'lit' or op == 'num':
        return node[1]
    if op == 'L':
        return layer or ''
    if op == 'prop':
        it = _item(node[1], a, b)
        if it is None:
            return None
        name = node[2]
        if name == 'netclass':
            # the aggregate name plus every membership, joined so the lenient
            # compare above can see both
            names = [it.effective_class] + sorted(it.netclasses - {it.effective_class})
            return ','.join(n for n in names if n)
        if name == 'netname':
            return it.net_name
        if name == 'net':
            return ('net', it.net_id)
        if name == 'type':
            return it.type
        if name == 'layer':
            if layer:
                return layer
            return next(iter(it.layers)) if len(it.layers) == 1 else ''
        if name == 'pad_type':
            return it.pad_type or ''
        if name == 'via_type':
            return it.via_type or ''
        if name == 'hole_size_x':
            return float(it.hole_size_x or 0.0)
        if name == 'hole_size_y':
            return float(it.hole_size_y or 0.0)
        if name in ('hole_size', 'drill'):
            return max(float(it.hole_size_x or 0.0), float(it.hole_size_y or 0.0))
    if op == 'call':
        return _call(node, a, b, layer, ctx)
    raise Unsupported(f"value of {op}")


def _call(node, a, b, layer, ctx=None):
    """``ctx`` is _eval's (constraint kind, the board's net names), which
    inDiffPair() reads to find the complement net."""
    _, which, fn, args = node
    if which == 'AB':
        raise Unsupported(f"AB.{fn}")
    it = _item(which, a, b)
    if it is None:
        return False
    if fn == 'hasnetclass':
        return bool(args) and (args[0] in it.netclasses or args[0] == it.effective_class)
    if fn == 'hasexactnetclass':
        return bool(args) and args[0] == it.effective_class
    if fn in ('onlayer', 'existsonlayer'):
        return bool(args) and (args[0] in it.layers or
                               (layer is not None and args[0] == layer and not it.layers))
    if fn == 'ismicrovia':
        return it.type == 'via' and it.via_type == 'micro'
    if fn == 'isblindburiedvia':
        return it.type == 'via' and it.via_type == 'blind_buried'
    if fn == 'isplated':
        return it.plated
    if fn == 'memberoffootprint':
        return bool(args) and it.footprint_ref is not None and \
            fnmatch.fnmatchcase(it.footprint_ref, args[0])
    if fn == 'memberofgroup':
        return bool(args) and args[0] in it.groups
    if fn == 'indiffpair':
        return bool(args) and _in_diff_pair(it, args[0], ctx)
    raise Unsupported(f"predicate {fn}()")


def _compile_condition(node):
    """Compile a KiCad DRU condition AST into a fast specialized Python closure
    with 100% exact parity to `_eval` (eliminates recursive AST dispatch and
    per-call NetClass string building/splitting)."""
    op = node[0]
    if op == 'or':
        f1 = _compile_condition(node[1])
        f2 = _compile_condition(node[2])
        return lambda a, b, layer, ctx: f1(a, b, layer, ctx) or f2(a, b, layer, ctx)
    if op == 'and':
        f1 = _compile_condition(node[1])
        f2 = _compile_condition(node[2])
        return lambda a, b, layer, ctx: f1(a, b, layer, ctx) and f2(a, b, layer, ctx)
    if op == 'not':
        f1 = _compile_condition(node[1])
        return lambda a, b, layer, ctx: not f1(a, b, layer, ctx)
    if op == 'coupled':
        return lambda a, b, layer, ctx: _is_coupled(a, b, ctx)
    if op == 'area':
        which = node[1]
        area_name = node[3]
        if which == 'A':
            return lambda a, b, layer, ctx: a is not None and area_name in a.areas
        if which == 'B':
            return lambda a, b, layer, ctx: b is not None and area_name in b.areas
        return lambda a, b, layer, ctx: False
    if op == 'call':
        _, which, fn, args = node
        if which in ('A', 'B') and args:
            arg0 = args[0]
            if fn == 'hasnetclass':
                if which == 'A':
                    return lambda a, b, layer, ctx: a is not None and (arg0 in a.netclasses or arg0 == a.effective_class)
                return lambda a, b, layer, ctx: b is not None and (arg0 in b.netclasses or arg0 == b.effective_class)
            if fn == 'hasexactnetclass':
                if which == 'A':
                    return lambda a, b, layer, ctx: a is not None and arg0 == a.effective_class
                return lambda a, b, layer, ctx: b is not None and arg0 == b.effective_class
            if fn in ('onlayer', 'existsonlayer'):
                if which == 'A':
                    return lambda a, b, layer, ctx: a is not None and (arg0 in a.layers or (layer is not None and arg0 == layer and not a.layers))
                return lambda a, b, layer, ctx: b is not None and (arg0 in b.layers or (layer is not None and arg0 == layer and not b.layers))
            if fn == 'memberofgroup':
                if which == 'A':
                    return lambda a, b, layer, ctx: a is not None and arg0 in a.groups
                return lambda a, b, layer, ctx: b is not None and arg0 in b.groups
        if which in ('A', 'B') and fn == 'isplated':
            if which == 'A':
                return lambda a, b, layer, ctx: a is not None and bool(a.plated)
            return lambda a, b, layer, ctx: b is not None and bool(b.plated)
        if which in ('A', 'B') and fn == 'ismicrovia':
            if which == 'A':
                return lambda a, b, layer, ctx: a is not None and a.type == 'via' and a.via_type == 'micro'
            return lambda a, b, layer, ctx: b is not None and b.type == 'via' and b.via_type == 'micro'
        if which in ('A', 'B') and fn == 'isblindburiedvia':
            if which == 'A':
                return lambda a, b, layer, ctx: a is not None and a.type == 'via' and a.via_type == 'blind_buried'
            return lambda a, b, layer, ctx: b is not None and b.type == 'via' and b.via_type == 'blind_buried'
    if op == 'cmp':
        _, cop, lhs, rhs = node
        if cop in ('==', '!='):
            want_eq = (cop == '==')
            if lhs[0] == 'prop' and rhs[0] == 'lit' and isinstance(rhs[1], str):
                which, prop = lhs[1], lhs[2]
                rv = rhs[1]
                if which in ('A', 'B'):
                    is_a = (which == 'A')
                    if prop == 'netclass':
                        # Exact parity with `_value(netclass)` + `_cmp_strings(netclass)`
                        # including comma-containing class names and `NetClass == ''` (M1),
                        # while keeping the zero-allocation fast path for normal names.
                        _rv_has_comma = (',' in rv)
                        def _cmp_nc(a, b, layer, ctx, _is_a=is_a, _rv=rv, _eq=want_eq, _rc=_rv_has_comma):
                            it = a if _is_a else b
                            if it is None:
                                return not _eq
                            ec = it.effective_class
                            ncs = it.netclasses
                            if not _rc and _rv:
                                if ec == _rv or _rv in ncs:
                                    return _eq
                                # Fast negative exit when no class name contains a comma
                                if (not isinstance(ec, str) or ',' not in ec) and all(
                                    (not isinstance(n, str) or ',' not in n) for n in ncs
                                ):
                                    return not _eq
                            names = [ec] + sorted(ncs - {ec})
                            lv = ','.join(n for n in names if n)
                            hit = (lv == _rv or _rv in lv.split(','))
                            return hit if _eq else not hit
                        return _cmp_nc
                    if prop == 'type':
                        rv_norm = _norm_type(rv)
                        def _cmp_type(a, b, layer, ctx, _is_a=is_a, _rv=rv, _rn=rv_norm, _eq=want_eq):
                            it = a if _is_a else b
                            if it is None:
                                return not _eq
                            lv = it.type
                            hit = (_norm_type(lv) == _rn) if isinstance(lv, str) else (lv == _rv)
                            return hit if _eq else not hit
                        return _cmp_type
                    if prop == 'pad_type':
                        rv_norm = _norm_type(rv)
                        def _cmp_ptype(a, b, layer, ctx, _is_a=is_a, _rv=rv, _rn=rv_norm, _eq=want_eq):
                            it = a if _is_a else b
                            if it is None:
                                return not _eq
                            lv = it.pad_type or ''
                            hit = (_norm_type(lv) == _rn) if isinstance(lv, str) else (lv == _rv)
                            return hit if _eq else not hit
                        return _cmp_ptype
                    if prop == 'via_type':
                        rv_norm = _norm_type(rv)
                        def _cmp_vtype(a, b, layer, ctx, _is_a=is_a, _rv=rv, _rn=rv_norm, _eq=want_eq):
                            it = a if _is_a else b
                            if it is None:
                                return not _eq
                            lv = it.via_type or ''
                            hit = (_norm_type(lv) == _rn) if isinstance(lv, str) else (lv == _rv)
                            return hit if _eq else not hit
                        return _cmp_vtype
                    if prop == 'netname':
                        has_wc = ('*' in rv or '?' in rv)
                        if has_wc:
                            def _cmp_nn_wc(a, b, layer, ctx, _is_a=is_a, _rv=rv, _eq=want_eq):
                                it = a if _is_a else b
                                if it is None:
                                    return not _eq
                                lv = it.net_name
                                hit = _wx_matches(_rv, lv) if isinstance(lv, str) else (lv == _rv)
                                return hit if _eq else not hit
                            return _cmp_nn_wc
                        else:
                            if is_a:
                                return lambda a, b, layer, ctx: (a is not None and a.net_name == rv) if want_eq else not (a is not None and a.net_name == rv)
                            return lambda a, b, layer, ctx: (b is not None and b.net_name == rv) if want_eq else not (b is not None and b.net_name == rv)
            if (lhs[0] == 'prop' and rhs[0] == 'prop'
                    and lhs[2] == 'net' and rhs[2] == 'net'
                    and lhs[1] in ('A', 'B') and rhs[1] in ('A', 'B')):
                if lhs[1] == rhs[1]:
                    return lambda a, b, layer, ctx: want_eq
                return lambda a, b, layer, ctx: ((a is not None and b is not None and a.net_id == b.net_id) or (a is None and b is None)) if want_eq else not ((a is not None and b is not None and a.net_id == b.net_id) or (a is None and b is None))
    return lambda a, b, layer, ctx: _eval(node, a, b, layer, ctx)


def _get_compiled_cond(rule: Rule):
    cached = getattr(rule, '_compiled_cond', None)
    cond = rule.condition
    if cached is not None and cached[0] is cond:
        return cached[1]
    if cond is None:
        return None
    fn = _compile_condition(cond)
    try:
        object.__setattr__(rule, '_compiled_cond', (cond, fn))
    except Exception:
        pass
    return fn


def _rule_matches(rule: Rule, a: RuleItem, b: Optional[RuleItem],
                  layer: Optional[str], copper_layers: Sequence[str],
                  ctx=None) -> bool:
    lay = rule.layers_for(copper_layers)
    if lay is not None:
        if layer is None:
            return False
        if layer not in lay:
            return False
    if rule.condition is None:
        return True
    fn = _get_compiled_cond(rule)
    # KiCad's DRC_RULE_CONDITION::EvaluateFor: "Conditions are commutative" --
    # a two-item condition that fails as (A, B) is tried again as (B, A).
    try:
        if fn(a, b, layer, ctx):
            return True
    except Unsupported:
        pass
    if b is not None:
        try:
            if fn(b, a, layer, ctx):
                return True
        except Unsupported:
            pass
    return False


# --------------------------------------------------------------------------
# The resolver
# --------------------------------------------------------------------------

@dataclass
class DesignRules:
    board_min: Dict[str, float] = field(default_factory=dict)      # rules.min_* (only >0)
    classes: Dict[str, dict] = field(default_factory=dict)        # name -> {clearance, track_width, ..., priority}
    memberships: Dict[int, FrozenSet[str]] = field(default_factory=dict)  # net_id -> classes
    net_names: Dict[int, str] = field(default_factory=dict)
    rules: List[Rule] = field(default_factory=list)
    copper_layers: List[str] = field(default_factory=list)
    fab_floor: Dict[str, float] = field(default_factory=dict)      # fab_tiers FLOOR_KEYS dict, or {}
    cli: Dict[str, float] = field(default_factory=dict)           # explicit CLI sizes by kind
    groups: Dict[str, FrozenSet[str]] = field(default_factory=dict)  # footprint ref -> group names
    source: str = ''
    dru_path: str = ''
    notes: List[str] = field(default_factory=list)
    # net_keepouts.derive_area_keepouts' regions (install_design_rules)
    net_keepouts: List[dict] = field(default_factory=list)
    pairwise_clearances: List[dict] = field(default_factory=list)
    _cache: dict = field(default_factory=dict, repr=False)
    _effective: Dict[int, str] = field(default_factory=dict, repr=False)

    # ---------------- construction ----------------

    @classmethod
    def from_project(cls, pcb_data, board_path: Optional[str] = None, *,
                     fab_floor: Optional[dict] = None, cli: Optional[dict] = None,
                     copper_layers: Optional[Sequence[str]] = None,
                     dru_text: Optional[str] = None) -> "DesignRules":
        """Build from the sibling .kicad_pro / .kicad_dru of ``board_path`` (or
        ``pcb_data.source_path``). A board with neither still gets a table
        (empty minimums, a Default class from routing_defaults is NOT invented
        -- absent means absent)."""
        path = board_path or getattr(pcb_data, 'source_path', '') or ''
        dr = cls()
        dr.source = path
        dr.copper_layers = list(copper_layers or
                                getattr(getattr(pcb_data, 'board_info', None),
                                        'copper_layers', None) or [])
        dr.fab_floor = dict(fab_floor or {})
        dr.cli = {canonical_kind(k): float(v) for k, v in (cli or {}).items()
                  if v is not None}
        dr.net_names = {nid: n.name for nid, n in (getattr(pcb_data, 'nets', None) or {}).items()
                        if getattr(n, 'name', None)}
        dr.groups = _groups_by_ref(pcb_data)
        dr._dru_text = None
        _pin_fp = None
        if pcb_data is not None or path:
            try:
                from kicad_dru import (
                    get_pinned_project_snapshot as _get_pin_dr,
                    resolve_sibling_project_file as _res_sib_dr,
                )
                _pin_fp = _get_pin_dr(pcb_data, path)
            except Exception:
                _pin_fp = None
        if not path and isinstance(_pin_fp, dict):
            path = str(_pin_fp.get('dst_path_abs') or _pin_fp.get('pcb_source_abs') or _pin_fp.get('pro_path') or '')
            if path:
                dr.source = path
        if path or isinstance(_pin_fp, dict):
            from kicad_dru import resolve_sibling_project_file as _res_sib_dr
            if isinstance(_pin_fp, dict):
                pro_f = str(_pin_fp.get('pro_path') or '')
                dru = str(_pin_fp.get('dru_path') or '')
                has_dru_f = bool(_pin_fp.get('has_dru'))
                _snap_dru_txt = _pin_fp.get('dru_text') if has_dru_f else None
            else:
                pro_f, _ = _res_sib_dr(path, '.kicad_pro')
                dru, has_dru_f = _res_sib_dr(path, '.kicad_dru')
                _snap_dru_txt = None
            dr._load_project_file(pro_f, path, snapshot=_pin_fp)
            if dru_text is not None:
                dr.dru_path = dru
                dr._dru_text = dru_text
                dr.rules, notes = parse_dru(dru_text)
                dr.notes.extend(notes)
            elif _snap_dru_txt is not None:
                dr.dru_path = dru
                dr._dru_text = str(_snap_dru_txt)
                dr.rules, notes = parse_dru(str(_snap_dru_txt))
                dr.notes.extend(notes)
            elif has_dru_f and not isinstance(_pin_fp, dict):
                dr.dru_path = dru
                try:
                    with open(dru, encoding='utf-8') as _df_dr:
                        text = _df_dr.read()
                except OSError as e:
                    dr.notes.append(f"could not read {dru}: {e}")
                else:
                    dr._dru_text = text
                    dr.rules, notes = parse_dru(text)
                    dr.notes.extend(notes)
        # Codex P43-H3: if local DRU rules filter on a netclass assigned to a
        # board net whose class definition is missing, mark invalid (fail closed)!
        if dr.rules:
            _loc_dru_cls = _extract_dru_referenced_netclasses(dr.rules)
            if _loc_dru_cls:
                _loc_ref_cls = _referenced_assigned_classes(
                    dr.net_names,
                    getattr(dr, '_nc_assignments', None) or {},
                    getattr(dr, '_nc_patterns', None) or (),
                )
                for _lrcn in _loc_ref_cls:
                    if _lrcn not in dr.classes and _lrcn in _loc_dru_cls:
                        dr._pro_invalid = True
                        break
        dr._finish()
        return dr

    @classmethod
    def from_pcbnew(cls, board, pcb_data, *, fab_floor: Optional[dict] = None,
                    cli: Optional[dict] = None) -> "DesignRules":
        """Build from a live pcbnew BOARD (GUI). Minimums and classes come from
        BOARD_DESIGN_SETTINGS so unsaved edits count; pattern/label assignments
        and the .kicad_dru come from the files beside board.GetFileName()
        (the SWIG API exposes neither the pattern text nor the rules)."""
        path = ''
        try:
            path = board.GetFileName() or ''
        except Exception:                                      # noqa: BLE001
            path = ''
        dr = cls.from_project(pcb_data, path or None, fab_floor=fab_floor, cli=cli)
        try:
            bds = board.GetDesignSettings()
        except Exception:                                      # noqa: BLE001
            dr.notes.append('pcbnew: no design settings; file values used')
            return dr
        live_min = {}
        for key, attr in (('min_clearance', 'm_MinClearance'),
                          ('min_track_width', 'm_TrackMinWidth'),
                          ('min_via_diameter', 'm_ViasMinSize'),
                          ('min_through_hole_diameter', 'm_MinThroughDrill'),
                          ('min_via_annular_width', 'm_ViasMinAnnularWidth'),
                          ('min_hole_to_hole', 'm_HoleToHoleMin'),
                          ('min_hole_clearance', 'm_HoleClearance'),
                          ('min_copper_edge_clearance', 'm_CopperEdgeClearance'),
                          ('min_connection', 'm_MinConn')):
            v = getattr(bds, attr, None)
            if isinstance(v, (int, float)) and v > 0:
                live_min[key] = v / 1e6           # divide, never multiply (#493)
        if live_min:
            dr.board_min = live_min
        # Net classes live: default + non-default (KiCad 10's GetNetclasses
        # omits Default, #782).
        try:
            ns = bds.m_NetSettings
            live_classes = {}
            dflt = ns.GetDefaultNetclass()
            if dflt is not None:
                live_classes['Default'] = _netclass_dict(dflt)
            others = ns.GetNetclasses()
            for name in others.keys():
                nc = others[name]
                if nc is not None and name != 'Default':
                    live_classes[str(name)] = _netclass_dict(nc)
            if live_classes:
                # keep file-only fields (priority when the API lacks it)
                for name, d in live_classes.items():
                    old = dr.classes.get(name, {})
                    merged = dict(old)
                    merged.update({k: v for k, v in d.items() if v is not None})
                    dr.classes[name] = merged
        except Exception as e:                                 # noqa: BLE001
            dr.notes.append(f'pcbnew: net classes from file ({e})')
        dr._cache.clear()
        dr._effective.clear()
        dr._finish()
        return dr

    def _load_project_file(self, pro_path: str, pcb_path: str, *, snapshot: Optional[dict] = None) -> None:
        import hashlib as _hl_dr
        # Codex P40-H1: if an immutable destination project snapshot is pinned
        # on pcb_data for this invocation, consume it directly (zero re-read!).
        _pro_abs_want = os.path.abspath(pro_path) if pro_path else ''
        _pcb_abs_want = os.path.abspath(pcb_path) if pcb_path else ''
        if isinstance(snapshot, dict) and (
            (_pcb_abs_want and snapshot.get('dst_path_abs') == _pcb_abs_want)
            or (_pro_abs_want and snapshot.get('pro_path') == _pro_abs_want)
        ):
            self._pro_path = str(snapshot.get('pro_path') or '')
            self._pro_digest = snapshot.get('pro_digest') or b''
            self._board_pro_path = self._pro_path
            self._board_pro_digest = self._pro_digest
            self._pro_source_path = _pcb_abs_want
            self._pro_invalid = bool(snapshot.get('invalid', False))
            self.classes = {k: dict(v) for k, v in (snapshot.get('classes') or {}).items()}
            if snapshot.get('pro_loaded'):
                self.board_min = dict(snapshot.get('board_min') or {})
            else:
                self.board_min.update(snapshot.get('board_min') or {})
            self._nc_assignments = {k: list(v) for k, v in (snapshot.get('assignments') or {}).items()}
            self._nc_patterns = list(snapshot.get('patterns') or ())
            self._pro_loaded = bool(snapshot.get('pro_loaded', False) or self._nc_assignments or self._nc_patterns)
            for nid, mset in (snapshot.get('memberships') or {}).items():
                if mset:
                    self.memberships[int(nid)] = frozenset(mset)
            return
        proj = None
        _pro_abs = ''
        _pro_digest = b''
        if os.path.isfile(pro_path):
            try:
                with open(pro_path, 'rb') as f:
                    _raw_pro = f.read()
                _pro_digest = _hl_dr.sha256(_raw_pro).digest()
                proj = json.loads(_raw_pro.decode('utf-8'))
                _pro_abs = os.path.abspath(pro_path)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
                self.notes.append(f"could not read {pro_path}: {e}")
        import math as _m_lpf
        self._pro_path = _pro_abs
        self._pro_digest = _pro_digest
        self._board_pro_path = _pro_abs
        self._board_pro_digest = _pro_digest
        self._pro_source_path = os.path.abspath(pcb_path) if pcb_path else ''
        self._pro_invalid = False
        assignments: Dict[str, List[str]] = {}
        patterns: List[Tuple[str, str]] = []
        if proj is not None:
            if not isinstance(proj, dict):
                self._pro_invalid = True
            else:
                ns_raw = proj.get('net_settings')
                if ns_raw is not None and not isinstance(ns_raw, dict):
                    self._pro_invalid = True
                ns = ns_raw if isinstance(ns_raw, dict) else {}
                raw_cls = ns.get('classes')
                if raw_cls is not None and not isinstance(raw_cls, list):
                    self._pro_invalid = True
                for c in (raw_cls if isinstance(raw_cls, list) else ()):
                    if not isinstance(c, dict):
                        self._pro_invalid = True
                        continue
                    name = c.get('name', 'Default')
                    if not isinstance(name, str) or not name:
                        self._pro_invalid = True
                        continue
                    d = {}
                    for k in ('clearance', 'track_width', 'via_diameter', 'via_drill',
                              'diff_pair_gap', 'diff_pair_width', 'diff_pair_via_gap',
                              'microvia_diameter', 'microvia_drill'):
                        if k not in c or c.get(k) is None:
                            continue
                        _v_k = c.get(k)
                        if isinstance(_v_k, bool) or not isinstance(_v_k, (int, float)):
                            self._pro_invalid = True
                            continue
                        try:
                            _fv_k = float(_v_k)
                        except (TypeError, ValueError, OverflowError):
                            self._pro_invalid = True
                            continue
                        if not _m_lpf.isfinite(_fv_k) or _fv_k < 0.0:
                            self._pro_invalid = True
                            continue
                        d[k] = _fv_k
                    from kicad_dru import parse_class_priority as _dr_parse_prio
                    _pr_v, _pr_bad = _dr_parse_prio(
                        c.get('priority', _DEFAULT_PRIORITY if name == 'Default' else 0),
                        _DEFAULT_PRIORITY if name == 'Default' else 0,
                    )
                    if _pr_bad or _pr_v is None:
                        self._pro_invalid = True
                        d['priority'] = _DEFAULT_PRIORITY if name == 'Default' else 0
                    else:
                        d['priority'] = _pr_v
                    self.classes[name] = d
                na = ns.get('netclass_assignments')
                if na is not None and not isinstance(na, dict):
                    self._pro_invalid = True
                elif isinstance(na, dict):
                    for net, cl in na.items():
                        if not isinstance(net, str):
                            self._pro_invalid = True
                            continue
                        if isinstance(cl, list):
                            if any(x is not None and not isinstance(x, str) for x in cl):
                                self._pro_invalid = True
                            assignments[net] = [x for x in cl if isinstance(x, str) and x]
                        elif isinstance(cl, str) and cl:
                            assignments[net] = [cl]
                        elif cl is not None and cl != '':
                            self._pro_invalid = True
                raw_pats = ns.get('netclass_patterns')
                if raw_pats is not None and not isinstance(raw_pats, list):
                    self._pro_invalid = True
                for pe in (raw_pats if isinstance(raw_pats, list) else ()):
                    if not isinstance(pe, dict):
                        self._pro_invalid = True
                        continue
                    try:
                        _pnc = pe.get('netclass')
                        if _pnc:
                            if not isinstance(_pnc, str):
                                self._pro_invalid = True
                                continue
                            _ppat = pe.get('pattern', '')
                            if not isinstance(_ppat, str):
                                self._pro_invalid = True
                                continue
                            patterns.append((_ppat, _pnc))
                    except (AttributeError, TypeError):
                        self._pro_invalid = True
                        continue
                _b_raw = proj.get('board')
                if _b_raw is not None and not isinstance(_b_raw, dict):
                    self._pro_invalid = True
                _ds_raw = _b_raw.get('design_settings') if isinstance(_b_raw, dict) else None
                if _ds_raw is not None and not isinstance(_ds_raw, dict):
                    self._pro_invalid = True
                _r_raw = _ds_raw.get('rules') if isinstance(_ds_raw, dict) else None
                if _r_raw is not None and not isinstance(_r_raw, dict):
                    self._pro_invalid = True
                rules = _r_raw if isinstance(_r_raw, dict) else {}
                for k, v in rules.items():
                    if not isinstance(k, str):
                        self._pro_invalid = True
                        continue
                    if k.startswith('min_'):
                        if v is None:
                            continue
                        if isinstance(v, bool) or not isinstance(v, (int, float)):
                            self._pro_invalid = True
                            continue
                        try:
                            _fvk = float(v)
                        except (TypeError, ValueError, OverflowError):
                            self._pro_invalid = True
                            continue
                        if not _m_lpf.isfinite(_fvk) or _fvk < 0:
                            self._pro_invalid = True
                            continue
                        if _fvk > 0:
                            self.board_min[k] = _fvk
        if not self.classes:
            # KiCad 6/7: (net_class ...) blocks in the board file.
            try:
                from list_nets import read_design_rules
                legacy = read_design_rules(pcb_path)
                for name, d in (legacy.get('classes') or {}).items():
                    dd = {k: float(v) for k, v in d.items() if isinstance(v, (int, float))}
                    dd['priority'] = _DEFAULT_PRIORITY if name == 'Default' else 0
                    self.classes[name] = dd
                for net, cl in (legacy.get('assignments') or {}).items():
                    assignments[net] = [cl]
            except Exception:                                  # noqa: BLE001
                pass
        # Codex P35-H2: preserve raw project assignments & patterns so
        # `rebind_for_board()` can accurately classify destination-only nets!
        self._nc_assignments = {k: list(v) for k, v in assignments.items()}
        self._nc_patterns = list(patterns)
        self._pro_loaded = bool(proj is not None or bool(assignments) or bool(patterns))
        # memberships: explicit assignment UNION every matching pattern (KiCad
        # merges), the same rule list_nets.net_class_memberships applies.
        _lit_pat_map: Dict[str, List[str]] = {}
        _glob_pats = []
        for pat, cname in patterns:
            if not pat:
                continue
            if '*' in pat or '?' in pat or '[' in pat:
                try:
                    _glob_pats.append((re.compile(fnmatch.translate(pat)).match, cname))
                except Exception:                              # noqa: BLE001
                    pass
            else:
                _lit_pat_map.setdefault(pat, []).append(cname)
        for nid, name in self.net_names.items():
            cand = set(assignments.get(name, []))
            _lits = _lit_pat_map.get(name)
            if _lits:
                cand.update(_lits)
            for _mfn, cname in _glob_pats:
                if _mfn(name):
                    cand.add(cname)
            cand = {c for c in cand if c in self.classes or c == 'Default'}
            if cand:
                self.memberships[nid] = frozenset(cand)

    def _finish(self) -> None:
        if 'Default' not in self.classes:
            self.classes['Default'] = {'priority': _DEFAULT_PRIORITY}
        self.classes['Default'].setdefault('priority', _DEFAULT_PRIORITY)
        self._cache.clear()
        self._rules_by_kind_cache = None
        self._effective.clear()

    def rebind_for_board(self, pcb_data, *, dst_path: Optional[str] = None) -> Tuple[Optional["DesignRules"], Dict[int, int]]:
        """Return `(rebound_rules, src_to_dst_net_id_map)` for `pcb_data` using
        stable net names, WITHOUT mutating `self` (Codex P34-H1, P35-H2).
        - Validates duplicate named nets independently on BOTH source and destination.
        - Resolves destination-only net memberships from destination `.kicad_pro`
          (when present) and preserved source `_nc_assignments` / `_nc_patterns`.
        - Fails closed (`(None, {})`) when duplicate net names exist or when
          authoritative membership for a destination-only net cannot be determined."""
        if pcb_data is None:
            return self, {sid: sid for sid in (self.net_names or {})}
        dst_names: Dict[int, str] = {}
        dst_by_name: Dict[str, List[int]] = {}
        for nid, net in (getattr(pcb_data, 'nets', None) or {}).items():
            nm = getattr(net, 'name', None)
            if nm:
                dst_names[int(nid)] = str(nm)
                dst_by_name.setdefault(str(nm), []).append(int(nid))
        src_names: Dict[int, str] = {int(k): str(v) for k, v in (self.net_names or {}).items() if v}
        src_by_name: Dict[str, List[int]] = {}
        for sid, nm in src_names.items():
            src_by_name.setdefault(nm, []).append(sid)

        # Codex P35-H2: reject duplicate named nets independently on BOTH boards!
        if any(len(sids) > 1 for sids in src_by_name.values()):
            return None, {}
        if any(len(dids) > 1 for dids in dst_by_name.values()):
            return None, {}

        src_to_dst: Dict[int, int] = {}
        for nm, sids in src_by_name.items():
            dids = dst_by_name.get(nm)
            if dids:
                src_to_dst[sids[0]] = dids[0]

        import hashlib as _hl_rb
        dst_groups = _groups_by_ref(pcb_data)
        dst_cu = list(
            getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
            or self.copper_layers or ()
        )
        # Codex P36-H3: resolve destination sibling .kicad_pro identity BEFORE
        # any early return so unchanged net IDs/names never bypass updated
        # destination netclasses or project membership tables!
        _dp = dst_path or getattr(pcb_data, 'source_path', '') or ''
        _dp_abs = os.path.abspath(_dp) if _dp else ''
        _dpro_abs = ''
        _dpro_digest = b''
        _dproj = None
        from kicad_dru import get_pinned_project_snapshot as _dr_get_pin
        _rb_pin = _dr_get_pin(pcb_data, _dp)
        _use_rb_pin = isinstance(_rb_pin, dict) and (
            (_dp_abs and _rb_pin.get('dst_path_abs') == _dp_abs)
            or (_rb_pin.get('pro_path') and _dp and os.path.abspath(os.path.splitext(_dp)[0] + '.kicad_pro') == _rb_pin.get('pro_path'))
        )
        if _use_rb_pin:
            if _rb_pin.get('invalid'):
                return None, {}
            _dpro_abs = str(_rb_pin.get('pro_path') or '')
            _dpro_digest = _rb_pin.get('pro_digest') or b''
        elif _dp:
            try:
                from kicad_dru import resolve_sibling_project_file as _rsf_rb
                _dpro, _has_dpro = _rsf_rb(_dp, '.kicad_pro')
                if _has_dpro and os.path.isfile(_dpro):
                    _dpro_abs = os.path.abspath(_dpro)
                    with open(_dpro, 'rb') as _f_dp:
                        _raw_dp = _f_dp.read()
                    _dpro_digest = _hl_rb.sha256(_raw_dp).digest()
                    _dproj = json.loads(_raw_dp.decode('utf-8'))
            except Exception:
                return None, {}

        _self_bpro_path = str(getattr(self, '_board_pro_path', getattr(self, '_pro_path', '')) or '')
        _self_bpro_dig = getattr(self, '_board_pro_digest', getattr(self, '_pro_digest', b''))
        _same_board_pro = (
            (not _dpro_abs)
            or (
                _dpro_abs == _self_bpro_path
                and bool(_dpro_digest)
                and _dpro_digest == _self_bpro_dig
            )
        )
        # Codex P43-H2, P44-H3 & P45-H2: whenever destination `.kicad_pro` lacks
        # its own class definitions (absent, `{}`, board-only, assignment-only,
        # OR pattern-only!), destination resolution depends on legacy KiCad 6/7
        # `(net_class ...)` blocks inside the destination `.kicad_pcb`, so include
        # legacy state in the `_same_pro` fast-path decision and merge legacy
        # definitions with project assignments/patterns on standalone rebind!
        _dst_leg_cls = None
        _dst_leg_assign = None
        _dst_leg_mems = None
        _dst_pro_has_classes = False
        if _use_rb_pin:
            _dst_pro_has_classes = (
                bool(_rb_pin.get('has_pro_net_settings'))
                and bool(_rb_pin.get('classes'))
                and not bool(_rb_pin.get('used_legacy_nc'))
            )
            if not _dst_pro_has_classes:
                if _rb_pin.get('used_legacy_nc') or _rb_pin.get('classes') or _rb_pin.get('assignments') or _rb_pin.get('memberships'):
                    _dst_leg_cls = _rb_pin.get('classes') or {}
                    _dst_leg_assign = _rb_pin.get('assignments') or {}
                    _dst_leg_mems = _rb_pin.get('memberships') or {}
        else:
            if isinstance(_dproj, dict):
                _dns_chk = _dproj.get('net_settings')
                if isinstance(_dns_chk, dict):
                    _dst_pro_has_classes = bool(_dns_chk.get('classes'))
            if not _dst_pro_has_classes and _dp:
                try:
                    from kicad_dru import _read_legacy_board_netclasses_strict as _rlb_rb
                    _lc_u, _la_u, _linv_u = _rlb_rb(_dp)
                    if _linv_u:
                        return None, {}
                    if _lc_u or _la_u:
                        _dst_leg_cls = _lc_u
                        _dst_leg_assign = _la_u
                except Exception:
                    return None, {}
        _same_legacy = True
        if not _dst_pro_has_classes:
            if _use_rb_pin:
                if _dst_leg_cls is not None or _dst_leg_assign is not None:
                    _same_legacy = (
                        dict(self.classes or {}) == dict(_dst_leg_cls or {})
                        and dict(getattr(self, '_nc_assignments', None) or {}) == dict(_dst_leg_assign or {})
                        and (_dst_leg_mems is None or dict(self.memberships or {}) == dict(_dst_leg_mems or {}))
                    )
                elif getattr(self, '_used_legacy_nc', False):
                    _same_legacy = False
            else:
                if _dst_leg_cls is not None or _dst_leg_assign is not None:
                    _prev_leg_sig = getattr(self, '_legacy_nc_sig', None)
                    _cur_leg_sig = (dict(_dst_leg_cls or {}), {k: list(v) for k, v in (_dst_leg_assign or {}).items()})
                    _same_legacy = (
                        _prev_leg_sig is not None
                        and _prev_leg_sig == _cur_leg_sig
                        and dict(self.classes or {}) == dict(_dst_leg_cls or {})
                    )
                elif getattr(self, '_used_legacy_nc', False):
                    _same_legacy = False
        _same_pro = _same_board_pro and _same_legacy and (
            (not _dpro_abs)
            or (
                bool(getattr(self, '_pro_loaded', False))
                and _dpro_abs == str(getattr(self, '_pro_path', '') or '')
                and bool(_dpro_digest)
                and _dpro_digest == getattr(self, '_pro_digest', b'')
            )
        )
        if (src_names == dst_names and self.groups == dst_groups
                and list(self.copper_layers or ()) == dst_cu
                and _same_pro):
            if getattr(self, '_pro_invalid', False):
                return None, {}
            return self, {sid: sid for sid in src_names}

        # Codex P46-H1: preserve original authoritative forwarded netclass state
        # separately from any destination-derived legacy `(net_class ...)` state so
        # removing legacy netclasses from a destination reconstructs memberships
        # from the original authoritative source instead of retaining stale legacy!
        _self_used_leg = bool(getattr(self, '_used_legacy_nc', False))
        _orig_fwd = getattr(self, '_orig_fwd_nc', None)
        if _self_used_leg:
            if _orig_fwd is not None:
                _base_cls, _base_assign, _base_pats, _base_pro_loaded, _base_pro_path, _base_pro_dig, _base_name_to_cls = _orig_fwd
            else:
                _base_cls = {'Default': dict(_DEFAULT_CLASS)}
                _base_assign = {}
                _base_pats = []
                _base_pro_loaded = False
                _base_pro_path = ''
                _base_pro_dig = b''
                _base_name_to_cls = {}
        else:
            _base_cls = {k: dict(v) for k, v in (self.classes or {}).items()}
            _base_assign = {k: list(v) for k, v in (getattr(self, '_nc_assignments', None) or {}).items()}
            _base_pats = list(getattr(self, '_nc_patterns', None) or ())
            _base_pro_loaded = bool(getattr(self, '_pro_loaded', False))
            _base_pro_path = str(getattr(self, '_pro_path', '') or '')
            _base_pro_dig = getattr(self, '_pro_digest', b'')
            _base_name_to_cls = {}
            for _bsid, _bcs in (self.memberships or {}).items():
                _bnm = src_names.get(int(_bsid))
                if _bnm and _bnm not in _base_name_to_cls:
                    _base_name_to_cls[_bnm] = frozenset(_bcs)
            _orig_fwd = (_base_cls, _base_assign, _base_pats, _base_pro_loaded, _base_pro_path, _base_pro_dig, _base_name_to_cls)

        dr = DesignRules(
            board_min=dict(self.board_min or {}),
            classes={k: dict(v) for k, v in _base_cls.items()},
            memberships={},
            net_names=dict(dst_names),
            rules=list(self.rules or ()),
            copper_layers=dst_cu,
            fab_floor=dict(self.fab_floor or {}),
            cli=dict(self.cli or {}),
            groups=dict(dst_groups),
            source=self.source,
            dru_path=self.dru_path,
            notes=list(self.notes or ()),
        )
        dr._orig_fwd_nc = _orig_fwd
        dr._dru_text = getattr(self, '_dru_text', None)
        dr._pro_source_path = (
            os.path.abspath(_dp) if _dp else str(getattr(self, '_pro_source_path', '') or '')
        )
        _src_assign = {k: list(v) for k, v in _base_assign.items()}
        _src_pats = list(_base_pats)
        _src_pro_loaded = bool(_base_pro_loaded)

        _dst_assign: Dict[str, List[str]] = {}
        _dst_pats: List[Tuple[str, str]] = []
        _dst_has_net_settings = False
        if _use_rb_pin:
            _dst_has_net_settings = bool(_rb_pin.get('has_pro_net_settings') or _rb_pin.get('has_authoritative_nc'))
            if _rb_pin.get('pro_loaded'):
                # Codex P41-H2: destination project's board_min is authoritative!
                dr.board_min = dict(_rb_pin.get('board_min') or {})
                dr._pro_path = str(_rb_pin.get('pro_path') or _dpro_abs)
                dr._pro_digest = _rb_pin.get('pro_digest') or _dpro_digest
            if _rb_pin.get('classes'):
                dr.classes = {k: dict(v) for k, v in (_rb_pin.get('classes') or {}).items()}
            _dst_assign = {k: list(v) for k, v in (_rb_pin.get('assignments') or {}).items()}
            _dst_pats = list(_rb_pin.get('patterns') or ())
        elif _dproj is not None:
            if not isinstance(_dproj, dict):
                return None, {}
            # Codex P41-H2 & P41-M4: strictly validate & rebind destination board_min
            _db_raw = _dproj.get('board')
            if _db_raw is not None and not isinstance(_db_raw, dict):
                return None, {}
            _dds_raw = _db_raw.get('design_settings') if isinstance(_db_raw, dict) else None
            if _dds_raw is not None and not isinstance(_dds_raw, dict):
                return None, {}
            _drules_raw = _dds_raw.get('rules') if isinstance(_dds_raw, dict) else None
            if _drules_raw is not None and not isinstance(_drules_raw, dict):
                return None, {}
            import math as _m_drb
            _new_bmin: Dict[str, float] = {}
            for _brk, _brv in (_drules_raw.items() if isinstance(_drules_raw, dict) else ()):
                if not isinstance(_brk, str):
                    return None, {}
                if _brk.startswith('min_'):
                    if _brv is None:
                        continue
                    if isinstance(_brv, bool) or not isinstance(_brv, (int, float)):
                        return None, {}
                    try:
                        _fbrv = float(_brv)
                    except (TypeError, ValueError, OverflowError):
                        return None, {}
                    if not _m_drb.isfinite(_fbrv) or _fbrv < 0.0:
                        return None, {}
                    if _fbrv > 0.0:
                        _new_bmin[_brk] = _fbrv
            dr.board_min = _new_bmin
            dr._pro_path = _dpro_abs
            dr._pro_digest = _dpro_digest
            _dns_raw = _dproj.get('net_settings')
            if _dns_raw is not None and not isinstance(_dns_raw, dict):
                return None, {}
            _dns = _dns_raw if isinstance(_dns_raw, dict) else {}
            _raw_classes = _dns.get('classes')
            _raw_assign = _dns.get('netclass_assignments')
            _raw_pats = _dns.get('netclass_patterns')
            # Codex P37-M3: validate net_settings records strictly; fail closed
            # with structured (None, {}) instead of raising AttributeError/TypeError.
            if _raw_classes is not None and not isinstance(_raw_classes, list):
                return None, {}
            if _raw_assign is not None and not isinstance(_raw_assign, dict):
                return None, {}
            if _raw_pats is not None and not isinstance(_raw_pats, list):
                return None, {}
            _dst_has_net_settings = bool(_raw_classes or _raw_assign or _raw_pats)
            if _raw_classes is not None:
                # Codex P37-M2: rebuild authoritative destination classes from
                # scratch (matching _load_project_file) so properties removed on
                # destination never stay stale from the source board!
                _fresh_classes: Dict[str, Dict[str, float]] = {}
                for _dc in _raw_classes:
                    if not isinstance(_dc, dict):
                        return None, {}
                    _dcn = _dc.get('name', 'Default')
                    if not isinstance(_dcn, str) or not _dcn:
                        return None, {}
                    _dd = {}
                    import math as _m_drn
                    for _dk in ('clearance', 'track_width', 'via_diameter', 'via_drill',
                                'diff_pair_gap', 'diff_pair_width', 'diff_pair_via_gap',
                                'microvia_diameter', 'microvia_drill'):
                        if _dk not in _dc or _dc.get(_dk) is None:
                            continue
                        _dv = _dc.get(_dk)
                        if isinstance(_dv, bool) or not isinstance(_dv, (int, float)):
                            return None, {}
                        try:
                            _fdv = float(_dv)
                        except (TypeError, ValueError, OverflowError):
                            return None, {}
                        if not _m_drn.isfinite(_fdv) or _fdv < 0.0:
                            return None, {}
                        _dd[_dk] = _fdv
                    from kicad_dru import parse_class_priority as _rb_parse_prio
                    _prio_v, _prio_bad = _rb_parse_prio(
                        _dc.get('priority', _DEFAULT_PRIORITY if _dcn == 'Default' else 0),
                        _DEFAULT_PRIORITY if _dcn == 'Default' else 0,
                    )
                    if _prio_bad or _prio_v is None:
                        return None, {}
                    _dd['priority'] = _prio_v
                    _fresh_classes[_dcn] = _dd
                if _fresh_classes:
                    dr.classes = _fresh_classes
            if isinstance(_raw_assign, dict):
                for _nn, _cl in _raw_assign.items():
                    if not isinstance(_nn, str):
                        return None, {}
                    if isinstance(_cl, list):
                        if any(c is not None and not isinstance(c, str) for c in _cl):
                            return None, {}
                        _dst_assign[_nn] = [c for c in _cl if c]
                    elif isinstance(_cl, str) and _cl:
                        _dst_assign[_nn] = [_cl]
                    elif _cl is not None and _cl != '':
                        return None, {}
            if isinstance(_raw_pats, list):
                for _dpe in _raw_pats:
                    if not isinstance(_dpe, dict):
                        return None, {}
                    _dnc = _dpe.get('netclass')
                    if _dnc:
                        if not isinstance(_dnc, str):
                            return None, {}
                        _dpat = _dpe.get('pattern', '')
                        if not isinstance(_dpat, str):
                            return None, {}
                        _dst_pats.append((_dpat, _dnc))

        _dr_used_legacy = bool(_use_rb_pin and _rb_pin.get('used_legacy_nc'))
        if (not _use_rb_pin and not _dst_pro_has_classes
                and (_dst_leg_cls or _dst_leg_assign)):
            _dst_has_net_settings = True
            _dr_used_legacy = True
            if _dst_leg_cls:
                dr.classes = {k: dict(v) for k, v in _dst_leg_cls.items()}
            for _lnm_u, _lcls_u in (_dst_leg_assign or {}).items():
                _cur_u = _dst_assign.setdefault(_lnm_u, [])
                for _lc_u2 in _lcls_u:
                    if _lc_u2 not in _cur_u:
                        _cur_u.append(_lc_u2)
            dr._legacy_nc_sig = (
                dict(_dst_leg_cls or {}),
                {k: list(v) for k, v in (_dst_leg_assign or {}).items()},
            )
        elif _dr_used_legacy:
            dr._legacy_nc_sig = (
                dict(_dst_leg_cls or {}),
                {k: list(v) for k, v in (_dst_leg_assign or {}).items()},
            )
        dr._used_legacy_nc = _dr_used_legacy

        if _dst_has_net_settings:
            _use_assign = {k: list(v) for k, v in _dst_assign.items()}
            _use_pats = list(_dst_pats)
            dr._nc_assignments = {k: list(v) for k, v in _use_assign.items()}
            dr._nc_patterns = list(_use_pats)
            dr._pro_loaded = True
            dr._pro_path = _dpro_abs
            dr._pro_digest = _dpro_digest
            # Codex P42-H2: if destination defined partial classes (e.g. Default only)
            # while assigning destination nets to a class defined in the authoritative
            # forwarded rules (`self.classes`), preserve those referenced class
            # definitions so class-filtered DRU rules stay active! If a referenced
            # class is undefined in BOTH destination and source AND filtered by an
            # active DRU rule, fail closed.
            _dst_ref_cls = _referenced_assigned_classes(dst_names, _use_assign, _use_pats)
            _dru_ref_cls = _extract_dru_referenced_netclasses(dr.rules)
            for _rcn in _dst_ref_cls:
                if _rcn not in dr.classes:
                    if _rcn in _base_cls:
                        dr.classes[_rcn] = dict(_base_cls[_rcn])
                    elif _rcn in _dru_ref_cls:
                        return None, {}
        else:
            _use_assign = {k: list(v) for k, v in _src_assign.items()}
            _use_pats = list(_src_pats)
            dr._nc_assignments = {k: list(v) for k, v in _use_assign.items()}
            dr._nc_patterns = list(_use_pats)
            if getattr(self, '_pro_invalid', False):
                return None, {}
            dr._pro_loaded = _src_pro_loaded
            dr._pro_path = _base_pro_path
            dr._pro_digest = _base_pro_dig

        # Codex P42-H1: preserve board-settings project provenance independently
        # of net_settings provenance so board-only project round trips (A->B->A)
        # never mis-hit the same-project fast path!
        _dst_pro_loaded_any = bool(
            (_use_rb_pin and _rb_pin.get('pro_loaded')) or (_dproj is not None)
        )
        if _dst_pro_loaded_any:
            dr._board_pro_path = _dpro_abs
            dr._board_pro_digest = _dpro_digest
        else:
            dr._board_pro_path = str(getattr(self, '_board_pro_path', getattr(self, '_pro_path', '')) or '')
            dr._board_pro_digest = getattr(self, '_board_pro_digest', getattr(self, '_pro_digest', b''))

        _lit_map: Dict[str, List[str]] = {}
        _glob_list = []
        for _pat, _cn in _use_pats:
            if not _pat:
                continue
            if '*' in _pat or '?' in _pat or '[' in _pat:
                try:
                    _glob_list.append((re.compile(fnmatch.translate(_pat)).match, _cn))
                except Exception:
                    pass
            else:
                _lit_map.setdefault(_pat, []).append(_cn)

        # Codex P47-H1: populate fallback name->classes from `_base_name_to_cls`
        # (authoritative forwarded memberships) rather than destination-legacy `self.memberships`!
        src_name_to_cls: Dict[str, FrozenSet[str]] = dict(_base_name_to_cls)

        _has_non_default_cls = any(c != 'Default' for c in (dr.classes or ()))
        for did, nm in dst_names.items():
            if _dst_has_net_settings:
                _ms = set()
                for _c in _use_assign.get(nm, ()):
                    if _c in dr.classes or _c == 'Default':
                        _ms.add(_c)
                for _c in _lit_map.get(nm, ()):
                    if _c in dr.classes or _c == 'Default':
                        _ms.add(_c)
                for _gm, _c in _glob_list:
                    if _gm(nm) and (_c in dr.classes or _c == 'Default'):
                        _ms.add(_c)
                if not _ms:
                    _ms.add('Default')
                dr.memberships[did] = frozenset(_ms)
            elif nm in src_name_to_cls:
                _ms = {c for c in src_name_to_cls[nm] if c in dr.classes or c == 'Default'}
                if not _ms:
                    _ms.add('Default')
                dr.memberships[did] = frozenset(_ms)
            else:
                # Destination-only net!
                if _has_non_default_cls and not dr._pro_loaded:
                    # Authoritative class membership for unseen destination net cannot be established
                    return None, {}
                _ms = set()
                for _c in _use_assign.get(nm, ()):
                    if _c in dr.classes or _c == 'Default':
                        _ms.add(_c)
                for _c in _lit_map.get(nm, ()):
                    if _c in dr.classes or _c == 'Default':
                        _ms.add(_c)
                for _gm, _c in _glob_list:
                    if _gm(nm) and (_c in dr.classes or _c == 'Default'):
                        _ms.add(_c)
                if not _ms:
                    _ms.add('Default')
                dr.memberships[did] = frozenset(_ms)
        dr._finish()
        return dr, src_to_dst

    # ---------------- net-class aggregate ----------------

    def effective_class(self, net_id: int) -> str:
        """The aggregate class NAME for a net: the highest-priority member
        class (Default when it belongs to none)."""
        e = self._effective.get(net_id)
        if e is None:
            members = [c for c in self.memberships.get(net_id, ()) if c in self.classes]
            members.sort(key=lambda c: (self.classes[c].get('priority', 0), c))
            e = members[0] if members else 'Default'
            self._effective[net_id] = e
        return e

    def class_value(self, net_id: int, prop: str) -> Optional[float]:
        """``prop`` from the aggregate class: the highest-priority member class
        that SETS it, else Default's, else None."""
        members = [c for c in self.memberships.get(net_id, ()) if c in self.classes]
        members.sort(key=lambda c: (self.classes[c].get('priority', 0), c))
        for c in members + ['Default']:
            v = self.classes.get(c, {}).get(prop)
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
        return None

    def item_for_net(self, net_id: int, type: str = 'track',
                     layer: Optional[str] = None, **facts) -> RuleItem:
        """A RuleItem for a net with the class facts filled in."""
        layers = facts.pop('layers', None)
        if layers is None:
            layers = frozenset([layer]) if layer else frozenset()
        return RuleItem(type=type, net_id=net_id,
                        net_name=self.net_names.get(net_id, ''),
                        netclasses=self.memberships.get(net_id, frozenset()),
                        effective_class=self.effective_class(net_id),
                        layers=frozenset(layers), **facts)

    def item_for_pad(self, pad, layer: Optional[str] = None) -> RuleItem:
        ref = getattr(pad, 'component_ref', None)
        _d = float(getattr(pad, 'drill', 0.0) or 0.0)
        _dw = float(getattr(pad, 'drill_w', 0.0) or 0.0)
        _dh = float(getattr(pad, 'drill_h', 0.0) or 0.0)
        _hsx = _dw if _dw > 0.0 else _d
        _hsy = _dh if _dh > 0.0 else _d
        _raw_plyrs = getattr(pad, 'layers', None) or ()
        _p_lyrs_set = set()
        for _pl in _raw_plyrs:
            _pls = str(_pl)
            if _pls == '*.Cu' and self.copper_layers:
                _p_lyrs_set.update(self.copper_layers)
            elif _pls == 'F&B.Cu' and self.copper_layers:
                for _cl in ('F.Cu', 'B.Cu'):
                    if _cl in self.copper_layers:
                        _p_lyrs_set.add(_cl)
            elif _pls.endswith('.Cu') and '*' not in _pls:
                _p_lyrs_set.add(_pls)
        _p_lyrs = frozenset(_p_lyrs_set)
        return RuleItem(
            type='pad', net_id=int(getattr(pad, 'net_id', 0) or 0),
            net_name=getattr(pad, 'net_name', '') or self.net_names.get(getattr(pad, 'net_id', 0), ''),
            netclasses=self.memberships.get(getattr(pad, 'net_id', 0), frozenset()),
            effective_class=self.effective_class(getattr(pad, 'net_id', 0)),
            layers=_p_lyrs,
            footprint_ref=ref, pad_type=getattr(pad, 'pad_type', None),
            groups=self.groups.get(ref, frozenset()),
            xy=(getattr(pad, 'global_x', None), getattr(pad, 'global_y', None))
            if getattr(pad, 'global_x', None) is not None else None,
            clearance_override=(getattr(pad, 'local_clearance', 0) or None),
            plated=(getattr(pad, 'pad_type', '') != 'np_thru_hole'),
            hole_size_x=_hsx,
            hole_size_y=_hsy)

    def item_for_via(self, via, copper_layers=None) -> RuleItem:
        nid = int(getattr(via, 'net_id', 0) or 0)
        v_lyrs = getattr(via, 'layers', None) or ()
        cu = list(copper_layers or self.copper_layers or ())
        if not v_lyrs or any(str(l) == '*.Cu' for l in v_lyrs):
            lyrs = frozenset(cu)
        elif len(v_lyrs) == 2 and cu and v_lyrs[0] in cu and v_lyrs[1] in cu:
            i0, i1 = cu.index(v_lyrs[0]), cu.index(v_lyrs[1])
            lo, hi = (i0, i1) if i0 <= i1 else (i1, i0)
            lyrs = frozenset(cu[lo:hi + 1])
        else:
            lyrs = frozenset(l for l in v_lyrs if str(l).endswith('.Cu'))
        vtype = str(getattr(via, 'via_type', 'through') or 'through').lower()
        if vtype in ('blind', 'buried'):
            vtype = 'blind_buried'
        d = float(getattr(via, 'drill', 0.0) or 0.0)
        return RuleItem(
            type='via', net_id=nid,
            net_name=self.net_names.get(nid, ''),
            netclasses=self.memberships.get(nid, frozenset()),
            effective_class=self.effective_class(nid),
            layers=lyrs,
            via_type=vtype,
            xy=(getattr(via, 'x', None), getattr(via, 'y', None))
            if getattr(via, 'x', None) is not None else None,
            plated=True,
            hole_size_x=d,
            hole_size_y=d,
        )

    def item_for_segment(self, seg) -> RuleItem:
        nid = int(getattr(seg, 'net_id', 0) or 0)
        lyr = getattr(seg, 'layer', None)
        return RuleItem(
            type='track', net_id=nid,
            net_name=self.net_names.get(nid, ''),
            netclasses=self.memberships.get(nid, frozenset()),
            effective_class=self.effective_class(nid),
            layers=frozenset({lyr}) if lyr else frozenset(),
        )

    def has_custom_hole_clearance_rules(self) -> bool:
        cached = getattr(self, '_has_custom_hc_rules', None)
        if cached is not None:
            return cached
        res = any(
            r.unsupported is None and 'hole_clearance' in (r.constraints or {})
            for r in (self.rules or ())
        )
        self._has_custom_hc_rules = res
        return res

    def pad_custom_hole_clearance(self, pad) -> float:
        """Minimum custom .kicad_dru `hole_clearance` (mm) targeting `pad`, or 0.0."""
        if not self.has_custom_hole_clearance_rules():
            return 0.0
        a = self.item_for_pad(pad)
        # Evaluate with a generic foreign track item B so single-item (A.*) and
        # pad-vs-copper rules both match cleanly.
        b = RuleItem(type='track', net_id=-1, net_name='__foreign__')
        best = 0.0
        for r in self.rules:
            if r.unsupported is not None or 'hole_clearance' not in r.constraints:
                continue
            spec = r.constraints['hole_clearance']
            mv = spec.get('min') if isinstance(spec, dict) else None
            if mv is None or mv <= best:
                continue
            if _rule_matches(r, a, b, None, self.copper_layers,
                             ('hole_clearance', self._net_name_set)):
                best = float(mv)
        return best

    # ---------------- resolution ----------------

    def resolve(self, kind: str, a: RuleItem, b: Optional[RuleItem] = None,
                layer: Optional[str] = None) -> Constraint:
        kind = canonical_kind(kind)
        key = (kind, a, b, layer)
        c = self._cache.get(key)
        if c is None:
            c = self._resolve(kind, a, b, layer)
            self._cache[key] = c
        return c

    def _resolve(self, kind: str, a: RuleItem, b: Optional[RuleItem],
                 layer: Optional[str]) -> Constraint:
        cur: Dict[str, Optional[float]] = {'min': None, 'opt': None, 'max': None}
        source = 'none'
        board_min_clr = self.board_min.get('min_clearance')

        # 1. pad / footprint override: KiCad returns before any rule.
        if kind in ('clearance', 'hole_clearance'):
            ovs = [x.clearance_override for x in (a, b)
                   if x is not None and x.clearance_override is not None]
            if ovs:
                v = max(ovs)
                floor_key = 'min_clearance' if kind == 'clearance' else 'min_hole_clearance'
                bm = self.board_min.get(floor_key)
                src = 'pad override'
                if bm is not None and v < bm:
                    v, src = bm, 'board minimum'
                return self._fab(kind, Constraint(kind, min=v, source=src, kicad_min=v))

        # 2a. board minimum -- the first rule in KiCad's vector.
        min_source = 'none'
        bkey = BOARD_MIN_KEYS.get(kind)
        if bkey and self.board_min.get(bkey):
            cur['min'] = self.board_min[bkey]
            source = 'board minimum'
            min_source = 'board minimum'

        # 2b. net-class implicit rules.
        if kind == 'clearance':
            vals = [self.class_value(x.net_id, 'clearance') for x in (a, b) if x is not None]
            vals = [v for v in vals if v is not None]
            if vals:
                v = max(vals)
                cur['min'] = v
                names = sorted({self.effective_class(x.net_id) for x in (a, b) if x is not None})
                source = 'netclass ' + '/'.join(names)
                min_source = source
        elif kind in NETCLASS_OPT_KEYS:
            v = self.class_value(a.net_id, NETCLASS_OPT_KEYS[kind])
            # KiCad's "netclass (diff pair)" implicit rule, conditioned on
            # A.inDiffPair('*'): a coupled-pair member's track is drawn at the
            # class diff_pair_width, and custom rules below still override it.
            if kind == 'track_width' and a.diff_pair:
                dv = self.class_value(a.net_id, 'diff_pair_width')
                if dv is not None:
                    v = dv
            if v is not None:
                cur['opt'] = v
                source = f'netclass {self.effective_class(a.net_id)}'

        # 2c. custom rules, file order, per field, last wins.
        disallow: set = set()
        min_from_rule = False
        min_rule = None
        ctx = (kind, self._net_name_set())
        _rbk = getattr(self, '_rules_by_kind_cache', None)
        _r_sig = (
            tuple((id(_r), _r.unsupported, _r.layer_clause, tuple(_r.constraints.keys()), id(_r.condition))
                  for _r in self.rules),
            tuple(self.copper_layers),
        )
        if _rbk is None or _rbk[0] != _r_sig:
            _by_k = {}
            for _r in self.rules:
                if _r.unsupported:
                    continue
                _rlay = _r.layers_for(self.copper_layers)
                _rfn = _get_compiled_cond(_r) if _r.condition is not None else None
                for _ck in _r.constraints:
                    _by_k.setdefault(_ck, []).append((_r, _rlay, _rfn))
            _rbk = (_r_sig, _by_k)
            try:
                self._rules_by_kind_cache = _rbk
            except Exception:
                pass
        for rule, _rlay, _rfn in _rbk[1].get(kind, ()):
            if _rlay is not None:
                if layer is None or layer not in _rlay:
                    continue
            if _rfn is not None:
                _matched = False
                try:
                    _matched = bool(_rfn(a, b, layer, ctx))
                except Unsupported:
                    pass
                if not _matched and b is not None:
                    try:
                        _matched = bool(_rfn(b, a, layer, ctx))
                    except Unsupported:
                        pass
                if not _matched:
                    continue
            spec = rule.constraints[kind]
            if kind == 'disallow':
                disallow |= set(spec.get('disallow', ()))
                source = f'rule "{rule.name}"'
                continue
            for f in ('min', 'opt', 'max'):
                if f in spec:
                    cur[f] = spec[f]
                    if f == 'min':
                        min_from_rule = True
                        min_rule = rule
                        min_source = f'rule "{rule.name}"'
            source = f'rule "{rule.name}"'

        if kind == 'disallow':
            return Constraint(kind, source=source, disallow=frozenset(disallow))

        # 3. zone local clearance: max with the rule result.
        if kind == 'clearance':
            for x in (a, b):
                if x is not None and x.local_clearance is not None:
                    if cur['min'] is None or x.local_clearance > cur['min']:
                        cur['min'] = x.local_clearance
                        source = 'zone clearance'
                        min_source = 'zone clearance'
                        min_from_rule = False
                        min_rule = None

        # 4. the ONLY post-loop board floors KiCad applies -- and MEASURED on
        # KiCad 10.0.0 (tests/oracle/constraint_agreement.py rows
        # board_min_clearance_floors_class / _vs_rule / pad_override_below_
        # board_min): rules.min_clearance floors a net-class value and a pad
        # override, but an EXPLICIT custom rule below it wins. (The 9.0
        # source reads as unconditional; the installed engine is the spec.)
        if kind in ('clearance', 'diff_pair_gap') and board_min_clr and not min_from_rule:
            if cur['min'] is None or cur['min'] < board_min_clr:
                cur['min'] = board_min_clr
                source = 'board minimum'
                min_source = 'board minimum'

        c = Constraint(kind, min=cur['min'], opt=cur['opt'], max=cur['max'],
                       source=source, kicad_min=cur['min'],
                       min_rule=min_rule.name if min_rule is not None else None,
                       min_rule_coupled=bool(min_rule is not None and min_rule.coupled),
                       min_source=min_source)
        return self._fab(kind, c)

    def _fab(self, kind: str, c: Constraint) -> Constraint:
        """5. this tool's fab-profile floor, raise-only and disclosed."""
        fk = FAB_FLOOR_KEYS.get(kind)
        if not fk or not self.fab_floor:
            return c
        fv = self.fab_floor.get(fk)
        if fv is None:
            return c
        if c.min is None or c.min < fv - 1e-9:
            return replace(c, min=fv, source=f'fab floor (over {c.source})',
                           fab_bound=True, kicad_min=c.min)
        return c

    def _net_name_set(self) -> FrozenSet[str]:
        s = self._cache.get('_net_name_set')
        if s is None:
            s = self._cache['_net_name_set'] = frozenset(self.net_names.values())
        return s

    def has_coupled_rules(self) -> bool:
        """A supported rule ANDs in AB.isCoupledDiffPair() (#1293)."""
        return any(r.coupled and not r.unsupported for r in self.rules)

    def coupled_pair_clearance(self, p_net_id: int, n_net_id: int,
                               layer: Optional[str],
                               types: Tuple[str, str] = ('track', 'track')
                               ) -> Optional[Constraint]:
        """The clearance KiCad grades a diff pair's P against its own N at on
        ``layer``, when the rule that sets it is a coupled-pair rule
        (``AB.isCoupledDiffPair()``, #1293); None when a class, an override,
        the board minimum or any other rule sets it -- the caller then keeps
        its own value. ``types`` are the two items' KiCad types (a rule may
        scope itself with ``A.Type == 'track'``). ``min`` carries the fab
        floor, ``kicad_min`` what KiCad accepts."""
        if not self.has_coupled_rules():
            return None
        a = self.item_for_net(p_net_id, types[0], layer)
        b = self.item_for_net(n_net_id, types[1], layer)
        c = self.resolve('clearance', a, b, layer)
        return c if c.min_rule_coupled and c.min is not None else None

    def resolve_stack(self, kind: str, a: RuleItem, b: Optional[RuleItem],
                      layers: Iterable[str]) -> Constraint:
        """A stack-spanning pair (via barrel, TH drill) binds on every layer
        both coppers exist on: the strictest layer wins."""
        best = None
        for l in layers:
            c = self.resolve(kind, a, b, l)
            if best is None or (c.min or 0) > (best.min or 0):
                best = c
        return best if best is not None else self.resolve(kind, a, b, None)

    def floor(self, kind: str, net_id: Optional[int] = None,
              layer: Optional[str] = None, type: str = 'track',
              b: Optional[RuleItem] = None) -> Optional[float]:
        """The smallest value DRC accepts for ``kind`` on this net/layer (with
        the fab floor applied). None when nothing declares one."""
        a = self.item_for_net(net_id or 0, type, layer)
        return self.resolve(kind, a, b, layer).min

    def draw_size(self, kind: str, net_id: int, layer: Optional[str] = None,
                  default: Optional[float] = None, type: Optional[str] = None,
                  diff_pair: Optional[str] = None) -> Optional[float]:
        """The size to DRAW: explicit CLI value (PNS 'custom size'), else the
        resolved ``opt`` (rule opt over the aggregate class value, PNS 'use
        netclass values'), else ``default``; then clamped into [min, max].
        ``diff_pair`` (the pair's name) marks the net a coupled-pair member,
        whose class track width is the class ``diff_pair_width``."""
        kind = canonical_kind(kind)
        if type is None:
            type = 'via' if kind in ('via_diameter', 'hole_size') else 'track'
        a = self.item_for_net(net_id, type, layer, diff_pair=diff_pair)
        c = self.resolve(kind, a, None, layer)
        v = self.cli.get(kind)
        if v is None:
            v = c.opt
        if v is None:
            v = default
        if v is None:
            return None
        if c.min is not None and v < c.min:
            v = c.min
        if c.max is not None and v > c.max:
            v = c.max
        return float(v)

    # ---------------- disclosure ----------------

    def unsupported(self) -> List[Tuple[str, str]]:
        return [(r.name, r.unsupported) for r in self.rules
                if r.unsupported and not r.honoured]

    def honoured_rules(self) -> List[Tuple[str, str]]:
        """Rules the resolver does not evaluate but another consumer honours
        (net_keepouts: a `disallow` rule on a named rule area)."""
        return [(r.name, r.honoured) for r in self.rules if r.honoured]

    def unconsumed(self) -> List[Tuple[str, List[str]]]:
        return [(r.name, r.unconsumed_kinds) for r in self.rules
                if not r.unsupported and r.unconsumed_kinds]

    def report_lines(self) -> List[str]:
        out = []
        for name, what in self.honoured_rules():
            out.append(f".kicad_dru rule '{name}': {what}")
        for name, why in self.unsupported():
            out.append(f".kicad_dru rule '{name}': NOT honoured ({why}); "
                       f"KiCad will still enforce it")
        for name, kinds in self.unconsumed():
            out.append(f".kicad_dru rule '{name}': parsed, but {', '.join(kinds)} "
                       f"has no consumer in this tool yet")
        out.extend(self.notes)
        return out

    def table(self) -> dict:
        """The whole rule table as plain data (loader parity, JSON)."""
        return {
            'board_min': dict(sorted(self.board_min.items())),
            'classes': {k: dict(sorted(v.items())) for k, v in sorted(self.classes.items())},
            'memberships': {int(k): sorted(v) for k, v in sorted(self.memberships.items())},
            'rules': [{
                'name': r.name, 'order': r.order,
                'constraints': {k: {kk: (sorted(vv) if isinstance(vv, set) else vv)
                                    for kk, vv in v.items()}
                                for k, v in sorted(r.constraints.items())},
                'layer': r.layer_clause, 'condition': r.condition_src,
                'severity': r.severity, 'unsupported': r.unsupported,
                'honoured': r.honoured,
                'unconsumed': list(r.unconsumed_kinds),
            } for r in self.rules],
            'fab_floor': dict(sorted(self.fab_floor.items())),
            'cli': dict(sorted(self.cli.items())),
        }


def override_clearance(base, board_min_clearance, *pads):
    """KiCad's pad/footprint clearance OVERRIDE semantics for a pair whose
    resolved (class / rule) clearance is ``base``: when any pad in ``pads``
    carries a positive ``local_clearance`` (its own or its footprint's
    ``(clearance ...)``), the pair clearance IS max(overrides), floored at
    rules.min_clearance -- the engine returns before it looks at a class or a
    rule, so an override BELOW the class wins (drc_engine.cpp, measured on
    KiCad 10.0.0 by tests/oracle/constraint_agreement.py rows
    pad_override_below_class / pad_override_beats_rule /
    pad_override_below_board_min). With no override, ``base``.

    Before this the whole tree priced a pad override as max(base, lc), which
    is right for a ZONE's local clearance and wrong for a pad's: 2932 pads on
    48 corpus boards declare an override below their class (fine-pitch
    BGA/QFN footprints), so those escapes were priced wider than KiCad
    requires and check_drc flagged copper KiCad accepts."""
    lc = 0.0
    for p in pads:
        if p is None:
            continue
        v = getattr(p, 'local_clearance', 0.0) or 0.0
        if v > lc:
            lc = v
    if lc <= 0.0:
        return base
    bm = board_min_clearance or 0.0
    return lc if lc >= bm else bm


def board_min_clearance_for(pcb_data, board_path=None):
    """rules.min_clearance of the board beside ``board_path`` /
    ``pcb_data.source_path`` (0.0 when undeclared or unreadable) -- the floor
    ``override_clearance`` applies. A stdlib JSON read, no parser."""
    path = board_path or getattr(pcb_data, 'source_path', '') or ''
    if not path:
        return 0.0
    pro = os.path.splitext(path)[0] + '.kicad_pro'
    try:
        with open(pro, encoding='utf-8') as f:
            proj = json.load(f)
        v = ((proj.get('board') or {}).get('design_settings') or {}).get('rules', {}).get('min_clearance')
        return float(v) if isinstance(v, (int, float)) and v > 0 else 0.0
    except (OSError, ValueError, AttributeError):
        return 0.0


def board_min_clearance_cached(pcb_data) -> float:
    """``board_min_clearance_for`` memoised on the PCBData object, for hot
    per-connector callers that have no GridRouteConfig in scope."""
    v = getattr(pcb_data, '_krt_board_min_clearance', None)
    if v is None:
        v = board_min_clearance_for(pcb_data)
        try:
            pcb_data._krt_board_min_clearance = v
        except Exception:                                      # noqa: BLE001
            pass
    return v


def _netclass_dict(nc) -> dict:
    """A live NETCLASS -> the same dict shape the file loader builds."""
    def g(name, has=None):
        try:
            if has and hasattr(nc, has) and not getattr(nc, has)():
                return None
            fn = getattr(nc, name, None)
            v = fn() if fn else None
            return v / 1e6 if isinstance(v, (int, float)) and v > 0 else None
        except Exception:                                      # noqa: BLE001
            return None
    d = {'clearance': g('GetClearance', 'HasClearance'),
         'track_width': g('GetTrackWidth', 'HasTrackWidth'),
         'via_diameter': g('GetViaDiameter', 'HasViaDiameter'),
         'via_drill': g('GetViaDrill', 'HasViaDrill'),
         'diff_pair_width': g('GetDiffPairWidth', 'HasDiffPairWidth'),
         'diff_pair_gap': g('GetDiffPairGap', 'HasDiffPairGap')}
    try:
        d['priority'] = int(nc.GetPriority())
    except Exception:                                          # noqa: BLE001
        pass
    return d


def _groups_by_ref(pcb_data) -> Dict[str, FrozenSet[str]]:
    out: Dict[str, set] = {}
    for gname, refs in (getattr(pcb_data, 'groups', None) or {}).items():
        for ref in refs or ():
            out.setdefault(ref, set()).add(gname)
    return {k: frozenset(v) for k, v in out.items()}


# --------------------------------------------------------------------------
# Engine-side install (both fronts, no flag)
# --------------------------------------------------------------------------

_ANNOUNCED = set()


def install_design_rules(config, input_file, pcb_data=None, *, fab_floor=None,
                         cli=None, board=None, net_keepouts=False):
    """Build the board's DesignRules and attach it as ``config.rules``. The
    .kicad_dru / .kicad_pro are discovered beside ``input_file`` (else
    ``pcb_data.source_path``), the same way install_layer_clearances does.
    Prints the unsupported-rule report once per (board, rules). Never raises
    into the engine: a failure leaves ``config.rules`` at None with a note."""
    try:
        path = input_file or getattr(pcb_data, 'source_path', '') or ''
        if board is not None:
            rules = DesignRules.from_pcbnew(board, pcb_data, fab_floor=fab_floor, cli=cli)
        else:
            rules = DesignRules.from_project(pcb_data, path or None, fab_floor=fab_floor,
                                             cli=cli, copper_layers=getattr(config, 'layers', None))
    except Exception as e:                                     # noqa: BLE001
        print(f"  WARNING: design rules not resolved ({e}); legacy channels only")
        try:
            config.rules = None
        except Exception:                                      # noqa: BLE001
            pass
        return None
    # Net-filtered keep-outs (``net_keepouts``: the routing engines, which
    # stamp them): the `disallow` rules on a named rule area, derived against
    # this board before the report, which says which are honoured. Never
    # raises into the engine either.
    if net_keepouts and pcb_data is not None:
        try:
            from net_keepouts import derive_area_keepouts
            rules.net_keepouts = derive_area_keepouts(rules, pcb_data)
        except Exception as e:                                 # noqa: BLE001
            rules.net_keepouts = []
            rules.notes.append(f"net-filtered keep-outs not derived ({e})")
        try:
            from pairwise_clearances import derive_pairwise_clearances
            rules.pairwise_clearances = derive_pairwise_clearances(rules, pcb_data)
        except Exception as e:                                 # noqa: BLE001
            rules.pairwise_clearances = []
            rules.notes.append(f"pairwise moat clearances not derived ({e})")
    try:
        config.rules = rules
    except Exception:                                          # noqa: BLE001
        pass
    key = (os.path.abspath(rules.source) if rules.source else '',
           tuple((r.name, r.unsupported, r.honoured) for r in rules.rules))
    if key not in _ANNOUNCED:
        _ANNOUNCED.add(key)
        for line in rules.report_lines():
            print(f"  {line}")
    return rules

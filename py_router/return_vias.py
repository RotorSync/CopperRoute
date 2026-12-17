"""Ground return-via coverage: which signal vias have a ground via or a
drilled ground pad of their OWN ground domain within a distance (#1816).

One read-only test with two callers, so the step and the check cannot drift:
`add_gnd_vias.add_gnd_vias_to_existing_board` (route_planes --add-gnd-vias and
the Planes tab) skips a covered via with it, and `py_tools/check_return_vias.py`
and board_score's `advisory.return_vias` report the vias it leaves uncovered.

A SIGNAL via is a via on a net that is neither ground nor power:
- ground is every ground domain (`net_queries.resolve_ground_domains`, #489)
  plus the resolved return net;
- power is `list_nets.power_net_evidence`: a rail NAME, power pins on two or
  more parts, or a pour the board draws for the net. A supply rail's via is
  not a signal and needs no return via of its own.
Return copper is the ground net's vias and its drilled pads (`pad.drill > 0`).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional


class ReturnViaModel:
    """The board's ground resolution, its signal vias and its return copper.

    gnd_net_name: an explicit return net (--gnd-via-net) pins every via to
    it; empty resolves each via's return net from its own ground domain.
    zones: the zones the board will hold, when `pcb_data.zones` does not hold
    this call's pours yet (they decide which nets read as power)."""

    def __init__(self, pcb_data, gnd_net_name: Optional[str] = None,
                 zones=None):
        from net_queries import resolve_ground_domains
        from mounting_holes import _normalized_pcb_for_transforms
        pcb_data = _normalized_pcb_for_transforms(pcb_data)
        self.pcb_data = pcb_data
        self.explicit_name = (gnd_net_name or "").strip() or None
        # An exact name match first (so an explicit --gnd-via-net is
        # honoured verbatim), then the GND-family resolver.
        self.gnd_net_id = None
        self.inexact_name = None    # resolved name when the explicit one missed
        if self.explicit_name:
            for net_id, net in pcb_data.nets.items():
                if net.name == self.explicit_name:
                    self.gnd_net_id = net_id
                    break
        if self.gnd_net_id is None:
            self.gnd_net_id, resolved = _resolve_gnd_net_id(pcb_data,
                                                            self.explicit_name)
            if self.gnd_net_id is not None and self.explicit_name:
                self.inexact_name = resolved
        self.domains = {nid: refs for nid, refs
                        in resolve_ground_domains(pcb_data).items() if refs}
        # Every ground DOMAIN's vias are excluded, not just the resolved one:
        # an AGND via is not a signal via needing a return path.
        self.ground_ids = set(self.domains) or {self.gnd_net_id}
        self.ground_ids.add(self.gnd_net_id)
        # {net_id: why it reads as power}, the ground nets left out.
        self.power_why = {nid: why for nid, why
                          in power_net_evidence(pcb_data, zones).items()
                          if nid not in self.ground_ids}
        self.power_ids = set(self.power_why)
        # Existing return copper, per ground net: a via only counts as having
        # a return if the ground copper is in the SAME domain (#489 §5).
        from mounting_holes import _normalized_pcb_for_transforms
        norm_pcb = _normalized_pcb_for_transforms(pcb_data)
        self.existing_by_net: Dict[int, List] = {}
        for nid in self.ground_ids:
            pts = [(v.x, v.y) for v in norm_pcb.vias if v.net_id == nid]
            # Drilled plated pads of that net act as return vias too; measure
            # to the plated barrel center (hole_x/hole_y when offset).
            for pad in norm_pcb.pads_by_net.get(nid, []):
                if getattr(pad, 'pad_type', '') == 'np_thru_hole':
                    continue
                if pad.drill and pad.drill > 0:
                    hx = getattr(pad, 'hole_x', None)
                    hy = getattr(pad, 'hole_y', None)
                    pts.append((hx if hx is not None else pad.global_x,
                                hy if hy is not None else pad.global_y))
            self.existing_by_net[nid] = pts

    @property
    def found(self) -> bool:
        return self.gnd_net_id is not None

    def return_net_for(self, via) -> int:
        """The ground net a signal via returns on: the pinned net, else its
        own domain's (single-domain boards resolve to the one ground)."""
        if self.explicit_name or len(self.domains) < 2:
            return self.gnd_net_id
        dom_id, _name = _resolve_return_net_id(self.pcb_data, via.net_id,
                                               self.explicit_name)
        return dom_id if dom_id is not None else self.gnd_net_id

    def is_signal(self, net_id) -> bool:
        return bool(net_id) and net_id not in self.ground_ids \
            and net_id not in self.power_ids

    def signal_vias(self, net_ids: Optional[Iterable[int]] = None) -> list:
        want = None if net_ids is None else set(net_ids)
        return [v for v in self.pcb_data.vias if self.is_signal(v.net_id)
                and (want is None or v.net_id in want)]

    def nearest_return(self, via, extra: Iterable = ()) -> float:
        """Distance from VIA to the nearest return point of its own return
        net (EXTRA: further points of that net, e.g. vias being placed);
        inf when there is none."""
        pts = self.existing_by_net.get(self.return_net_for(via), [])
        return min((math.hypot(via.x - x, via.y - y)
                    for x, y in (*pts, *extra)), default=math.inf)


def return_via_coverage(pcb_data, distance: float, net_ids=None,
                        gnd_net_name: Optional[str] = None) -> dict:
    """The coverage report: every signal via (on NET_IDS when given) with no
    return point of its own ground domain within DISTANCE mm.

    {'distance_mm', 'gnd_net', 'signal_vias', 'uncovered', 'power_vias',
     'power_nets': {name: {'vias', 'why'}},
     'by_net': {name: {'signal_vias', 'uncovered'}},
     'uncovered_vias': [{'net', 'x', 'y', 'return_net', 'nearest_mm'}]}
    `uncovered` is None, with a `reason`, when the board has no ground net.
    `power_vias` counts the vias left out as power (on NET_IDS when given),
    and `power_nets` names their nets, each with its via count and why it
    reads as power (`list_nets.power_net_evidence`)."""
    if isinstance(distance, bool) or not isinstance(distance, (int, float)):
        raise ValueError('distance must be a finite positive number')
    try:
        distance = float(distance)
    except OverflowError as e:
        raise ValueError('distance overflows float') from e
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError('distance must be a finite positive number')
    model = ReturnViaModel(pcb_data, gnd_net_name)
    nets = pcb_data.nets
    want = None if net_ids is None else set(net_ids)

    def name(nid):
        n = nets.get(nid)
        return n.name if n and n.name else str(nid)
    power_nets: Dict[str, dict] = {}
    for v in pcb_data.vias:
        if v.net_id in model.power_ids and (want is None or v.net_id in want):
            power_nets.setdefault(name(v.net_id), {
                'vias': 0, 'why': model.power_why[v.net_id]})['vias'] += 1
    sig = model.signal_vias(want)
    out = {'distance_mm': distance,
           'gnd_net': name(model.gnd_net_id) if model.found else None,
           'signal_vias': len(sig),
           'power_vias': sum(r['vias'] for r in power_nets.values()),
           'power_nets': dict(sorted(power_nets.items()))}
    if not model.found:
        target = model.explicit_name or 'GND family'
        return {**out, 'uncovered': None, 'by_net': {}, 'uncovered_vias': [],
                'reason': f"no ground net found ({target})"}
    by_net: Dict[str, Dict[str, int]] = {}
    bare = []
    for v in sig:
        row = by_net.setdefault(name(v.net_id),
                                {'signal_vias': 0, 'uncovered': 0})
        row['signal_vias'] += 1
        d = model.nearest_return(v)
        if d > distance:
            row['uncovered'] += 1
            bare.append({'net': name(v.net_id), 'x': round(v.x, 4),
                         'y': round(v.y, 4),
                         'return_net': name(model.return_net_for(v)),
                         'nearest_mm': None if math.isinf(d) else round(d, 3)})
    return {**out, 'uncovered': len(bare), 'by_net': by_net,
            'uncovered_vias': bare}


# ---------------------------------------------------------------------------
# Backport helpers from upstream list_nets.py / net_queries.py (92fc26591).
# Used when the host fork's list_nets / net_queries do not yet expose them.
# ---------------------------------------------------------------------------
import fnmatch as _fnmatch
import functools as _functools
import re as _re
from typing import Set, Tuple

_GND_STEMS = ('GND', 'VSS')
_RAIL_STEMS = ('VCC', 'VDD', 'VBUS', 'VBAT')
_EDGE_RAIL_STEMS = ('VIN',)
_SIGNED_RAILS = ('+3.3', '+5', '+12', '+1.8', '+2.5')
_RAIL_LEAF_RE = _re.compile(r'^[+-]?(\d+(\.\d+)?V\d*|\d+V\d+)$')
_SIGNAL_WORD_RE = _re.compile(
    r'(?:EN|ENA|ENABLE|NEN|PEN|PG|PGOOD|PGD|PWRGD|PWRGOOD|BAD|SENSE|SNS|DET'
    r'|DETECT|MON|ALERT|OK|CTRL|FLG|FLAG|FAULT|FB|OV|UV|DISCH|SEL|ON'
    r'|OFF|OVERRIDE|SCL|SDA|IRQ)\d*|SEN')
_CHUNK_RE = _re.compile(r'[A-Za-z0-9]+')
_CAMEL_RE = _re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+')


def _signal_word(token: str) -> bool:
    return bool(_SIGNAL_WORD_RE.fullmatch(token))


def power_name_kind(name: Optional[str]) -> Optional[str]:
    """'gnd', 'vcc' or None: what a net NAME alone says it is (#1835)."""
    if not name:
        return None
    leaf = name.rsplit('/', 1)[-1]
    up = leaf.upper()
    chunks = [c.upper() for c in _CHUNK_RE.findall(leaf)]
    tokens = set(chunks)
    for c in _CHUNK_RE.findall(leaf):
        if c != c.upper():
            tokens.update(p.upper() for p in _CAMEL_RE.findall(c))
    if any(_signal_word(t) for t in tokens):
        return None

    def stem_in(chunk: str, stems: Tuple[str, ...], edge: bool = False) -> bool:
        for s in stems:
            i = chunk.find(s)
            if i < 0:
                continue
            if edge and not (i == 0 or i + len(s) == len(chunk)):
                continue
            rest = chunk[i + len(s):]
            if rest and any(_signal_word(rest[k:]) for k in range(len(rest))
                            if len(rest) - k >= 2):
                return False
            return True
        return False

    if any(stem_in(c, _GND_STEMS) for c in chunks):
        return 'gnd'
    if (any(stem_in(c, _RAIL_STEMS) or stem_in(c, _EDGE_RAIL_STEMS, edge=True)
            for c in chunks)
            or any(v in up for v in _SIGNED_RAILS)
            or (name[0] in '+-' and any(ch.isdigit() for ch in name))
            or _RAIL_LEAF_RE.match(up)):
        return 'vcc'
    return None


def _power_pin_parts(net) -> Set[str]:
    """The parts with a `power_in` / `power_out` pin on NET."""
    return {p.component_ref for p in net.pads
            if getattr(p, 'pintype', None) in ('power_in', 'power_out')}


def power_net_evidence(pcb_data, zones=None) -> Dict[int, str]:
    """{net_id: why} for each net the general rules read as power or ground
    (upstream list_nets.power_net_evidence, #1743/#1835)."""
    try:
        from list_nets import power_net_evidence as _upstream_pne
        return _upstream_pne(pcb_data, zones=zones)
    except ImportError:
        pass
    from kicad_parser import pour_zones

    by_name: Dict[str, int] = {}
    for nid, net in pcb_data.nets.items():
        if nid and net.name:
            by_name.setdefault(net.name, nid)

    gnd_names: List[str] = []
    vcc_names: List[str] = []
    for net in pcb_data.nets.values():
        if not net.name:
            continue
        kind = power_name_kind(net.name)
        if kind == 'gnd':
            gnd_names.append(net.name)
        elif kind == 'vcc':
            vcc_names.append(net.name)

    why: Dict[int, str] = {}
    for names, text in ((gnd_names, 'its name reads as ground'),
                        (vcc_names, 'its name reads as a supply rail')):
        for name in names:
            if name in by_name:
                why.setdefault(by_name[name], text)
    for nid, net in pcb_data.nets.items():
        if nid and nid not in why and net.name:
            parts = _power_pin_parts(net)
            if len(parts) >= 2:
                why[nid] = f"power pins on {len(parts)} parts"
    for z in pour_zones(zones if zones is not None
                        else getattr(pcb_data, 'zones', None)):
        nid = getattr(z, 'net_id', 0)
        if nid and nid not in why and not getattr(z, 'in_footprint', False):
            why[nid] = 'the board pours it'
    return why


def _resolve_gnd_net_id(pcb_data,
                        preferred_name: Optional[str] = None
                        ) -> Tuple[Optional[int], Optional[str]]:
    """Resolve the board's ground net (#379), ranking namesake leaves by
    sheet depth, descending pad count, full name, and net ID."""
    from net_queries import _gnd_base, is_ground_net_name

    nets = [(nid, net) for nid, net in pcb_data.nets.items()
            if nid != 0 and net.name]
    _pbn = getattr(pcb_data, 'pads_by_net', None) or {}

    def rank(kv):
        nid, net = kv
        return (net.name.strip('/').count('/'),
                -len(_pbn.get(nid, ()) or ()),
                net.name,
                nid)

    if preferred_name:
        same = next(((nid, net.name) for nid, net in nets
                     if net.name == preferred_name), None)
        if same is not None:
            return same
        want = _gnd_base(preferred_name)
        matches = sorted(((nid, net) for nid, net in nets
                          if _gnd_base(net.name) == want), key=rank)
        if matches:
            return matches[0][0], matches[0][1].name
    exact = sorted(((nid, net) for nid, net in nets
                    if _gnd_base(net.name) == 'GND'), key=rank)
    if exact:
        return exact[0][0], exact[0][1].name
    fam = [(nid, net) for nid, net in nets if is_ground_net_name(net.name)]
    if fam:
        fam.sort(key=lambda kv: (len(kv[1].name), kv[0]))
        return fam[0][0], fam[0][1].name
    return None, None


def _resolve_return_net_id(pcb_data, net_id: Optional[int] = None,
                           preferred_name: Optional[str] = None
                           ) -> Tuple[Optional[int], Optional[str]]:
    """The ground net a given signal net should return to (#489 §5), using
    sheet-ranked global fallback when domains are ambiguous or unknown."""
    from net_queries import resolve_ground_domains

    if preferred_name:
        return _resolve_gnd_net_id(pcb_data, preferred_name)
    domains = resolve_ground_domains(pcb_data)
    if net_id is None or len([d for d in domains if domains[d]]) < 2:
        return _resolve_gnd_net_id(pcb_data)
    refs = {p.component_ref for p in pcb_data.pads_by_net.get(net_id, ()) or ()
            if p.component_ref}
    if not refs:
        return _resolve_gnd_net_id(pcb_data)
    hits = [nid for nid, members in sorted(domains.items()) if refs & members]
    if len(hits) == 1:
        net = pcb_data.nets.get(hits[0])
        return hits[0], (net.name if net else None)
    return _resolve_gnd_net_id(pcb_data)


_GLOB_ESCAPE = _re.compile(r'\[([*?\[])\]')


def _leaf(name: str) -> str:
    return name.rsplit('/', 1)[-1]


@_functools.lru_cache(maxsize=256)
def _pattern_names_a_net(pattern: str, known: frozenset) -> bool:
    """True when PATTERN, holding no '*' or '?', spells a net of KNOWN verbatim."""
    if pattern in known:
        return True
    return '/' not in pattern and any(_leaf(n) == pattern for n in known)


def _named_net(pattern: str, net_names) -> Optional[str]:
    """The ONE net a literal pattern with no path names on a board whose net
    names are `net_names`, or None (#493/#1641)."""
    if not net_names or '/' in pattern:
        return None
    bare = _GLOB_ESCAPE.sub('', pattern)
    if '*' in bare or '?' in bare:
        return None
    if '[' not in bare:
        pattern = _GLOB_ESCAPE.sub(r'\1', pattern)
    return pattern if pattern in net_names else None


def _net_pattern_matches(net_name: str, pattern: str,
                         known_net_names=None) -> bool:
    """Match one net name against one fnmatch pattern, sheet-path and literal
    bracket aware (#493/#1208/#1641)."""
    one = _named_net(pattern, known_net_names)
    if one is not None:
        return net_name == one
    unqualified = '/' not in pattern and '/' in net_name
    if net_name == pattern or (unqualified and _leaf(net_name) == pattern):
        return True
    if ('[' in pattern and '*' not in pattern and '?' not in pattern
            and known_net_names is not None):
        if not isinstance(known_net_names, frozenset):
            known_net_names = frozenset(known_net_names)
        if _pattern_names_a_net(pattern, known_net_names):
            return False
    if _fnmatch.fnmatchcase(net_name, pattern):
        return True
    if unqualified:
        return _fnmatch.fnmatchcase(_leaf(net_name), pattern)
    return False


def _board_net_names(pcb_data) -> Set[str]:
    """Every net name on the board: pcb.nets and the pads' own names."""
    names = {net.name for net in pcb_data.nets.values() if net.name}
    for pads in pcb_data.pads_by_net.values():
        for pad in pads:
            if pad.net_name:
                names.add(pad.net_name)
                break
    return names


def _matches_split(net_name: str, include_patterns: List[str],
                   exclude_patterns: List[str],
                   known_net_names=None) -> bool:
    if exclude_patterns:
        for pattern in exclude_patterns:
            if _net_pattern_matches(net_name, pattern, known_net_names):
                return False
    if include_patterns:
        for pattern in include_patterns:
            if _net_pattern_matches(net_name, pattern, known_net_names):
                return True
        return False
    return True


def _matches_net_filter(net_name: str, patterns: List[str],
                        net_names=None) -> bool:
    """Check if a net name matches a list of inclusion/exclusion patterns."""
    from net_queries import split_net_patterns

    if not patterns:
        return True
    known = (net_names if isinstance(net_names, (set, frozenset))
             else (frozenset(net_names) if net_names is not None else frozenset({net_name})))
    include_patterns, exclude_patterns = split_net_patterns(patterns, known)
    return _matches_split(net_name, include_patterns, exclude_patterns, known)


def _select_matching_nets(patterns: List[str], pcb_data) -> Tuple[Set[int], List[str]]:
    """Select matching net IDs and unmatched inclusion patterns in one linear
    pass (splits `patterns` once against `frozenset(board_net_names)`)."""
    from net_queries import split_net_patterns

    known = frozenset(_board_net_names(pcb_data))
    inc, exc = split_net_patterns(patterns, known)
    want = {n for n in known if _matches_split(n, inc, exc, known)}
    net_ids = {nid for nid, n in pcb_data.nets.items() if n.name in want}
    no_net, _matched = _account_net_patterns(patterns, pcb_data)
    return net_ids, no_net


def _account_net_patterns(patterns, pcb_data):
    """Each INCLUSION pattern of PATTERNS on its own against the board's nets
    (#1815): (unmatched inclusion patterns, {pattern: sorted matched names})."""
    from net_queries import split_net_patterns

    names = sorted(_board_net_names(pcb_data))
    known = frozenset(names)
    no_net, matched = [], {}
    for p in patterns:
        inc = split_net_patterns([p], known)[0]
        if not inc:
            continue
        hit = [n for n in names if _net_pattern_matches(n, inc[0], known)]
        if hit:
            matched[p] = hit
        else:
            no_net.append(p)
    return no_net, matched


def _no_net_patterns_note(no_net, flag: str, commas: bool = False) -> str:
    """Diagnostic naming unmatched patterns of FLAG, noting whitespace (#1553)."""
    note = (f"{flag} pattern(s) matching no net of the board: "
            + ', '.join(repr(p) for p in no_net))
    spaced = [p for p in no_net if any(ch.isspace() for ch in p)]
    if spaced:
        note += (f" ({', '.join(repr(p) for p in spaced)} was read as one "
                 f"pattern holding whitespace: give each pattern its own "
                 f"argument" + (", or join them with commas" if commas else "")
                 + ")")
    return note

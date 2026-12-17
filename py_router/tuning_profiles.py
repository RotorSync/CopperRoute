"""#1846: the project's tuning profiles -- KiCad 10's time-domain delays.

KiCad 10 stores, per tuning profile, a propagation delay for each signal layer
and one for a via barrel, and a net class names the profile its nets are timed
with (`.kicad_pro`: `tuning_profiles.tuning_profiles_impedance_geometric[]`
and `net_settings.classes[].tuning_profile`). Its DRC grades a `.kicad_dru`
length or skew bound written in ps/ns against the delay those give.

Measured on kicad-cli 10.0.8 (tests/test_1846_time_domain_rules.py):
  * a layer entry's `delay` and the profile's `via_prop_delay` are attoseconds
    per mm (6000000 is 6.00 ps/mm);
  * a net's delay is each track's length times its layer's delay, plus each
    via's barrel length (as the length DRC charges it) times the via delay,
    plus its pads' pad-to-die delays;
  * a `via_overrides` entry replaces that via term for the vias it names: a
    via whose signal joins it on `signal_layer_from` / `signal_layer_to` and
    whose own ends are `via_layer_from` / `via_layer_to` takes the entry's
    `delay` (attoseconds, for the whole via). KiCad looks an entry up with
    each pair upper layer first, so one stored the other way round never
    matches (read in 10.0.7's `getViaPropagationDelay`, measured on 10.0.8);
  * a track on a layer the profile has no entry for adds nothing;
  * a net whose class names no profile has a delay of 0 ps, its pads'
    pad-to-die delays included;
  * a net whose profile has `enable_time_domain_tuning` off gets no track or
    via delay, but its pads' pad-to-die delays still count (measured on
    kicad-cli 10.0.6: a 10 ps `die_delay` reads 10.00 ps);
  * a profile KiCad cannot read ends its load of the list: that profile and
    every one after it do not exist, so a net whose class names one has a
    delay of 0 ps, as with no profile (`_unreadable` has what was measured).
"""
import json
import math
import os
import sys
from typing import Dict, List, NamedTuple, Optional, Tuple

#: profile delays are stored in attoseconds per mm
_AS_PER_PS = 1e6
_DEFAULT_PRIORITY = 2147483647
_WARNED: set = set()


def _warn_once(key: str, text: str) -> None:
    """One warning per project per process: the profiles are read once per
    board, but a run may build several readers on one project."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    print(f"WARNING (tuning profiles, #1846): {text}", file=sys.stderr)


class TuningProfile(NamedTuple):
    name: str
    time_domain: bool                 # enable_time_domain_tuning
    layer_ps_per_mm: Dict[str, float]  # signal layer -> ps/mm
    via_ps_per_mm: float
    #: {(signal layer from, signal layer to, via layer from, via layer to): ps},
    #: each entry as the project stores it
    via_overrides: Dict[tuple, float]


def _is_num(v) -> bool:
    if not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


#: a profile's own fields, and what KiCad needs each to be
_PROFILE_FIELDS = (('profile_name', str), ('type', 'number'),
                   ('target_impedance', 'number'), ('enable_time_domain_tuning', bool),
                   ('via_prop_delay', 'number'))
_LAYER_FIELDS = (('signal_layer', str), ('top_reference_layer', str),
                 ('bottom_reference_layer', str), ('delay', 'number'),
                 ('diff_pair_gap', 'number'), ('width', 'number'))
_OVERRIDE_FIELDS = (('signal_layer_from', str), ('signal_layer_to', str),
                    ('via_layer_from', str), ('via_layer_to', str), ('delay', 'number'))


def _bad_field(obj: dict, fields) -> Optional[str]:
    for key, want in fields:
        if key not in obj:
            return f"has no `{key}`"
        v = obj[key]
        # a number may be a JSON boolean: KiCad reads true / false as 1 / 0
        good = (_is_num(v) if want == 'number'
                else isinstance(v, bool) if want is bool
                else isinstance(v, str))
        if not good:
            return f"`{key}` is {json.dumps(v)}"
    return None


def _unreadable(p) -> Optional[str]:
    """Why KiCad cannot read profile ``p``, or None when it can.

    Measured on kicad-cli 10.0.8, one field at a time on the profile of
    tests/test_1846_time_domain_rules.py: the profile's own five fields, a
    layer entry's six and a via override's five must each be present with the
    stored type (a number, a string, a JSON boolean for
    `enable_time_domain_tuning`); one missing, null or of another type and
    every net of the profile reads 0.00 ps. `layer_entries` and
    `via_overrides` may be absent, an entry that is not an object is passed
    over, and so is an override with no `signal_layer_from`. A layer name the
    board does not have loads; the entry then matches nothing."""
    if not isinstance(p, dict):
        return "is not an object"
    why = _bad_field(p, _PROFILE_FIELDS)
    if why:
        return why
    for kind, key, fields in (('layer entry', 'layer_entries', _LAYER_FIELDS),
                              ('via override', 'via_overrides', _OVERRIDE_FIELDS)):
        entries = p.get(key)
        for i, e in enumerate(entries if isinstance(entries, list) else []):
            if not isinstance(e, dict):
                continue
            if key == 'via_overrides' and 'signal_layer_from' not in e:
                continue
            why = _bad_field(e, fields)
            if why:
                return f"{kind} {i + 1} {why}"
    return None


def unread_tuning_profiles(board_path: str) -> Dict[str, str]:
    """{profile name: why KiCad does not load it} for the board's project:
    the first profile KiCad cannot read, and every profile after it."""
    return _read_project(board_path)[2]


def read_tuning_profiles(board_path: str
                         ) -> Tuple[Dict[str, TuningProfile], List[Tuple[int, str, str]]]:
    """(profiles by name, [(priority, class name, profile name)]) from the
    board's sibling `.kicad_pro`; ({}, []) when there is no project or it
    declares none. A project that exists but cannot be read or parsed also
    gives ({}, []), with a warning, so a ps rule or a time-matched net is not
    silently given no profile. The profiles are the ones KiCad loads: the
    list ends at the first profile it cannot read, with a warning that names
    the profile and the field (`unread_tuning_profiles`)."""
    return _read_project(board_path)[:2]


def _read_project_doc(board_path: str):
    """Like `_read_project`, plus the parsed JSON project dict (or None when
    absent/unreadable) so callers never parse the `.kicad_pro` twice."""
    board_str = (os.fsdecode(board_path)
                 if isinstance(board_path, (str, bytes, os.PathLike)) and board_path
                 else '')
    pro = os.path.splitext(board_str)[0] + '.kicad_pro' if board_str else ''
    if not pro or not os.path.isfile(pro):
        return {}, [], {}, None
    try:
        with open(pro, encoding='utf-8') as fh:
            proj = json.load(fh)
    except (OSError, ValueError) as e:
        _warn_once(pro, f"could not read {pro} ({e}); its tuning profiles are "
                        f"not read, so no net is timed with one")
        return {}, [], {}, None
    if not isinstance(proj, dict):
        _warn_once(pro, f"{pro} is not a JSON object; its tuning profiles are "
                        f"not read, so no net is timed with one")
        return {}, [], {}, None
    profiles: Dict[str, TuningProfile] = {}
    unread: Dict[str, str] = {}
    block = proj.get('tuning_profiles') or {}
    stored = (block.get('tuning_profiles_impedance_geometric') or []
              if isinstance(block, dict) else [])
    for i, p in enumerate(stored if isinstance(stored, list) else []):
        why = _unreadable(p)
        if why:
            def _name(q, j):
                n = q.get('profile_name') if isinstance(q, dict) else None
                return str(n) if isinstance(n, str) and n else f'#{j + 1}'
            rest = [_name(q, j) for j, q in enumerate(stored) if j > i]
            unread[_name(p, i)] = why
            for n in rest:
                unread.setdefault(n, f"it comes after profile '{_name(p, i)}', "
                                     f"which KiCad cannot read")
            _warn_once(pro + '|unread', (
                f"{pro}: tuning profile '{_name(p, i)}' {why}; KiCad cannot read "
                f"it and does not load it"
                + (f", nor the {len(rest)} profile(s) after it ({', '.join(rest)})"
                   if rest else '')
                + "; a net timed with one reads 0 ps, as in KiCad"))
            break
        if not p.get('profile_name'):
            continue
        layers = {}
        entries = p.get('layer_entries')
        for e in entries if isinstance(entries, list) else []:
            if isinstance(e, dict) and e.get('signal_layer') and _is_num(e.get('delay')):
                layers[str(e['signal_layer'])] = float(e['delay']) / _AS_PER_PS
        via = p.get('via_prop_delay')
        profiles[str(p['profile_name'])] = TuningProfile(
            str(p['profile_name']), bool(p.get('enable_time_domain_tuning')), layers,
            float(via) / _AS_PER_PS if _is_num(via) else 0.0,
            _via_overrides(p.get('via_overrides')))
    classes = []
    settings = proj.get('net_settings')
    cls_raw = (settings if isinstance(settings, dict) else {}).get('classes')
    for c in (cls_raw if isinstance(cls_raw, list) else []):
        if isinstance(c, dict) and c.get('tuning_profile'):
            name = str(c.get('name', 'Default'))
            prio = c.get('priority')
            classes.append((int(prio) if isinstance(prio, int) and name != 'Default'
                            else _DEFAULT_PRIORITY, name, str(c['tuning_profile'])))
    return profiles, sorted(classes), unread, proj


def _read_project(board_path: str):
    """`read_tuning_profiles`' pair, and {profile name: why it is not
    loaded}."""
    return _read_project_doc(board_path)[:3]


def _via_overrides(entries) -> Dict[tuple, float]:
    """A profile's `via_overrides` as {(signal from, signal to, via from, via
    to): ps}. The stored `delay` is attoseconds for the whole via."""
    out: Dict[tuple, float] = {}
    for e in entries if isinstance(entries, list) else []:
        if not isinstance(e, dict) or not _is_num(e.get('delay')):
            continue
        key = tuple(str(e.get(k) or '') for k in ('signal_layer_from', 'signal_layer_to',
                                                 'via_layer_from', 'via_layer_to'))
        if all(key):
            out[key] = float(e['delay']) / _AS_PER_PS
    return out


class DelayModel:
    """The delay KiCad's time-domain DRC gives each net of one board."""

    def __init__(self, board_path: str, pcb_data, memberships=None):
        from mounting_holes import _normalized_pcb_for_transforms
        self.pcb_data = _normalized_pcb_for_transforms(pcb_data)
        self.profiles, self._classes, self.unread, proj = _read_project_doc(board_path)
        if memberships is None:
            names = {nid: n.name for nid, n in pcb_data.nets.items() if nid and n.name}
            memberships = _net_class_memberships_from_proj(proj, names)
        self._member = memberships or {}

    def profile_of(self, net_id: int) -> Optional[TuningProfile]:
        """The profile of the net's class: the highest-priority class of the
        net that names one (Default last), or None."""
        mine = set(self._member.get(net_id) or ()) | {'Default'}
        for _prio, cls, prof in self._classes:
            if cls in mine:
                return self.profiles.get(prof)
        return None

    def unread_profile_of(self, net_id: int) -> Optional[Tuple[str, str]]:
        """(profile name, why) when the net's class names a profile KiCad
        does not load, else None."""
        mine = set(self._member.get(net_id) or ()) | {'Default'}
        for _prio, cls, prof in self._classes:
            if cls in mine:
                return (prof, self.unread[prof]) if prof in self.unread else None
        return None

    def net_delay(self, net_id: int) -> Tuple[Optional[float], str]:
        """(delay in ps, note) of one net as the time-domain DRC measures it.

        (None, why) when it cannot be measured: its pads are not joined by
        track copper (as `net_queries.net_match_length`). (ps, why) when KiCad
        gives the net no track or via delay: no profile (0 ps), or time-domain
        tuning off (its pads' pad-to-die delays alone, as kicad-cli 10.0.6
        measures it)."""
        from net_queries import net_match_pad_to_die
        kicad_net_length_parts_nm, _vp, net_pads_joined, _NM_PER_MM = _timing_helpers()
        pcb = self.pcb_data
        if not net_pads_joined(pcb, net_id):
            return None, 'pads not joined by track copper'
        prof = self.profile_of(net_id)
        if prof is None:
            lost = self.unread_profile_of(net_id)
            if lost:
                return 0.0, (f"its net class names tuning profile '{lost[0]}', "
                             f"which KiCad does not load ({lost[1]})")
            return 0.0, "its net class names no tuning profile"
        if not prof.time_domain:
            return (net_match_pad_to_die(pcb, net_id, 'total', attr='die_delay'),
                    f"tuning profile '{prof.name}' has time-domain tuning off "
                    f"(only pad-to-die delays count)")
        segs = [s for s in pcb.segments if s.net_id == net_id]
        vias = [v for v in pcb.vias if v.net_id == net_id]
        pads = (getattr(pcb, 'pads_by_net', None) or {}).get(net_id) or []
        by_layer, via_nm = kicad_net_length_parts_nm(pcb, segs, vias, pads)
        ps = sum(nm / _NM_PER_MM * prof.layer_ps_per_mm.get(layer, 0.0)
                 for layer, nm in by_layer.items())
        if prof.via_overrides:
            ps += self._via_delay(prof, segs, vias, pads)
        else:
            ps += via_nm / _NM_PER_MM * prof.via_ps_per_mm
        ps += net_match_pad_to_die(pcb, net_id, 'total', attr='die_delay')
        return ps, ''

    def _via_delay(self, prof: TuningProfile, segs, vias, pads) -> float:
        """The vias' delay (ps) under a profile with via overrides, as KiCad
        10.0.7 computes it (`TUNING_PROFILE_PARAMETERS_USER_DEFINED::
        getViaPropagationDelay`, and measured on kicad-cli 10.0.8): a via
        whose signal joins it on the two layers an override names, and whose
        own two end layers are the override's, takes the override's delay
        whole; every other via takes its barrel length times the via delay.
        KiCad looks the override up with each pair upper layer first, so an
        entry stored lower layer first never matches (measured)."""
        from geometry_utils import via_end_layers
        _lp, kicad_net_via_parts_nm, _npj, _NM_PER_MM = _timing_helpers()
        copper = list(self.pcb_data.board_info.copper_layers)
        rank = {l: i for i, l in enumerate(copper)}
        total = 0.0
        for v, (nm, span) in zip(vias, kicad_net_via_parts_nm(self.pcb_data, segs, vias, pads)):
            ps = nm / _NM_PER_MM * prof.via_ps_per_mm
            if span is not None:
                ends = sorted((l for l in via_end_layers(v) if l in rank), key=rank.get)
                if len(ends) == 2:
                    hit = prof.via_overrides.get((span[0], span[1], ends[0], ends[1]))
                    if hit is not None:
                        ps = hit
            total += ps
        return total


_MODEL_ATTR = '_tuning_delay_model'


def net_time_profile(pcb_data, net_id) -> Optional[TuningProfile]:
    """The tuning profile KiCad times ``net_id`` with, when the router can
    time the net the same way: its class names a profile, the profile has
    time-domain tuning on, and it carries no via overrides. None otherwise
    (the caller then times the net from the stackup, as before).

    The board's `DelayModel` is built once and kept on ``pcb_data``; a board
    with no file behind it, or no project, has no profiles. A project that
    cannot be read gives none either, with a warning (`read_tuning_profiles`);
    any other error is a bug and is raised, not turned into the stackup."""
    model = getattr(pcb_data, _MODEL_ATTR, None)
    if model is None:
        path = getattr(pcb_data, 'source_path', '') or ''
        try:
            model = DelayModel(path, pcb_data) if path else False
        except (OSError, ValueError) as e:
            # the net-class memberships' own read of the project
            _warn_once(path, f"could not read the net classes of {path} ({e}); "
                             f"--time-matching times every net from the stackup")
            model = False
        try:
            setattr(pcb_data, _MODEL_ATTR, model)
        except AttributeError:
            pass        # an object that takes no attributes: rebuilt per call
    if not model or not model.profiles or net_id is None:
        return None
    prof = model.profile_of(net_id)
    if prof is None or not prof.time_domain or prof.via_overrides:
        return None
    return prof


def route_delay_ps(pcb_data, prof: TuningProfile, segments, vias) -> float:
    """The delay ``prof`` gives one net's copper: each layer's track length
    times its delay, plus the via barrel length times the via delay, measured
    as the length DRC measures them (`kicad_net_length_parts_nm`, so the
    router's number is the checker's). Pad-to-die delays are the caller's."""
    kicad_net_length_parts_nm, _vp, _npj, _NM_PER_MM = _timing_helpers()
    by_layer, via_nm = kicad_net_length_parts_nm(pcb_data, list(segments or ()),
                                                 list(vias or ()), [])
    return (sum(nm / _NM_PER_MM * prof.layer_ps_per_mm.get(layer, 0.0)
                for layer, nm in by_layer.items())
            + via_nm / _NM_PER_MM * prof.via_ps_per_mm)


# ---------------------------------------------------------------------------
# Upstream KiCad 10 measurement, track-graph connectivity, and netclass
# backport helpers (92fc26591: net_queries.py & design_rules.py).
# Used when the host fork's net_queries / design_rules do not expose them.
# ---------------------------------------------------------------------------
import functools
import math
import re
from typing import Any, Set
from net_queries import expand_pad_layers

PCBData = Any
Pad = Any

def segment_length(seg) -> float:
    return math.hypot(seg.end_x - seg.start_x, seg.end_y - seg.start_y)

def via_height_in_length(pcb_data) -> bool:
    """Does a via's stackup height count toward a net's length on this board
    (#1731)? Checks live Boolean `PCBData.use_height_for_length_calcs`, else
    sibling `.kicad_pro` `board.design_settings.rules.use_height_for_length_calcs`,
    else True."""
    live = getattr(pcb_data, 'use_height_for_length_calcs', None)
    if isinstance(live, bool):
        return live
    raw = getattr(pcb_data, 'source_path', '') or ''
    if isinstance(raw, (str, bytes, os.PathLike)) and raw:
        try:
            path = os.fsdecode(raw)
            pro = os.path.splitext(path)[0] + '.kicad_pro' if path else ''
            if pro and os.path.isfile(pro):
                with open(pro, encoding='utf-8') as fh:
                    proj = json.load(fh)
                rules = (((proj if isinstance(proj, dict) else {}).get('board') or {})
                         .get('design_settings') or {}).get('rules') or {}
                v = rules.get('use_height_for_length_calcs') if isinstance(rules, dict) else None
                if isinstance(v, bool):
                    return v
        except Exception:
            pass
    return True


KICAD_LENGTH_CHANGES = (
    ('10.0.2', 'a via is charged half of each inner copper layer that ends '
               'its span'),
    ('10.0.4', 'a via joins every track that ends inside its pad, not only '
               'at its centre, and a run is cut at the via pad'),
    ('10.0.5', "a via's span takes in the side layer of the pad connected "
               "to it, and arcs merge into runs"),
    ('10.0.7', 'same-layer tracks merge where tracks of other layers also '
               'end'),
)
LENGTH_MEASURE_OLDEST = '10.0.0'
LENGTH_MEASURE_NEWEST = KICAD_LENGTH_CHANGES[-1][0]

_forced_release: Optional[str] = None


def _release_key(release: str) -> Tuple[int, int, int]:
    """'10.0.7' -> (10, 0, 7); a release string with fewer parts pads with 0."""
    parts = [int(p) for p in re.findall(r'\d+', release or '')[:3]]
    if not parts:
        raise ValueError(f"not a KiCad release: {release!r}")
    return tuple(parts + [0] * (3 - len(parts)))


def use_length_measure_release(release: Optional[str]) -> None:
    """Measure as KiCad `release` from now on, whichever kicad-cli is
    installed (a test, or a grade meant for a KiCad on another machine);
    None goes back to the installed kicad-cli's release."""
    global _forced_release
    if release is not None:
        _release_key(release)
    _forced_release = release


@functools.lru_cache(maxsize=None)
def installed_kicad_release() -> Optional[str]:
    """The installed kicad-cli's release (`kicad_oracle.kicad_cli_version`,
    falling back to `kicad_oracle.find_kicad_cli()` `--version`), or None
    without one. Read once per process."""
    try:
        from kicad_oracle import kicad_cli_version
        ver = kicad_cli_version()
        if ver:
            return ver
    except Exception:                                        # noqa: BLE001
        pass
    try:
        import shutil
        import subprocess
        cli = None
        try:
            from kicad_oracle import find_kicad_cli
            cli = find_kicad_cli()
        except Exception:                                    # noqa: BLE001
            cli = None
        if not cli:
            cli = shutil.which('kicad-cli')
        if not cli:
            return None
        r = subprocess.run([cli, '--version'], capture_output=True, text=True,
                           timeout=5, check=False)
        out = (r.stdout or r.stderr or '').strip()
        m = re.search(r'(\d+\.\d+(?:\.\d+)?)', out)
        return m.group(1) if m else None
    except Exception:                                        # noqa: BLE001
        return None


def length_measure_release(release: Optional[str] = None) -> str:
    """The KiCad release the length measure reproduces: `release`, else the
    one `use_length_measure_release` forced, else the installed kicad-cli's,
    held to the releases modelled (a newer one measures as
    LENGTH_MEASURE_NEWEST, an older one as LENGTH_MEASURE_OLDEST); with no
    kicad-cli, LENGTH_MEASURE_NEWEST."""
    want = release or _forced_release or installed_kicad_release()
    if not want:
        return LENGTH_MEASURE_NEWEST
    key = _release_key(want)
    if key > _release_key(LENGTH_MEASURE_NEWEST):
        return LENGTH_MEASURE_NEWEST
    if key < _release_key(LENGTH_MEASURE_OLDEST):
        return LENGTH_MEASURE_OLDEST
    return want


def length_measure_note() -> str:
    """One line saying which KiCad release the lengths are measured as, and
    -- when the installed kicad-cli is another release (outside the modelled
    range, or a forced release) -- which one is installed, so a verdict
    within a via barrel of a limit is read as uncertain rather than final."""
    used = length_measure_release()
    have = installed_kicad_release()
    note = (f"lengths are measured as KiCad {used} measures them (releases "
            f"{LENGTH_MEASURE_OLDEST} to {LENGTH_MEASURE_NEWEST} are modelled)")
    if not have:
        if not _forced_release:
            note += "; no kicad-cli found, so the newest modelled release"
    elif have != used:
        key = _release_key(have)
        if key > _release_key(LENGTH_MEASURE_NEWEST):
            why = ", newer than the newest release modelled"
        elif key < _release_key(LENGTH_MEASURE_OLDEST):
            why = ", older than the oldest release modelled"
        else:
            why = ""
        note += (f"; the installed kicad-cli is {have}{why} -- a net within "
                 f"about one via barrel of its limit may grade differently "
                 f"there")
    return note


# --- KiCad's LENGTH_DELAY_CALCULATION, release by release (#1313, #1432) -----
#
# KiCad's length DRC (pcbnew/drc/drc_test_provider_matched_length.cpp) feeds a
# net's tracks, arcs, vias and pads to LENGTH_DELAY_CALCULATION::
# CalculateLengthDetails with via optimisation, MergeTracks and
# OptimiseTracesInPads on. Reproduced here in integer nanometres, as KiCad
# computes it, so the 4-decimal figure it prints comes out the same:
#
#  1. Via span: the layers of the tracks that END at the via.
#     10.0.0: ends exactly at its centre. A via no track ends at keeps the
#       layers its tracks touch (one layer: from it to the via's far end;
#       none: the whole via). With one such track, a pad anchored at the via
#       centre and not on that track's layer adds its first copper layer (a
#       via-in-pad); with two or more, only the tracks' layers count.
#     10.0.4: ends anywhere inside the via pad count too, and a via no track
#       ends at is charged nothing.
#     10.0.5: the side layer of a pad connected to the via is always added
#       (an SMD or connector pad's first copper layer, a through-hole pad's
#       footprint side).
#     Fewer than two layers: no barrel.
#  2. Runs (mergeLines): two same-layer tracks whose ends meet form one run.
#     Before 10.0.7 they merge only where no other track still unmerged, on
#     any layer, ends, and before 10.0.5 an arc is never merged into a run;
#     from 10.0.7 they merge where exactly two same-layer track ends meet.
#  3. 10.0.4: a run whose first or last point lies inside a via pad is cut at
#     the pad edge and measured to the via centre (OptimiseTraceInVia).
#  4. Every release: a run that ends at a pad's anchor is cut where it leaves
#     the pad's outline polygon (ERROR_INSIDE: a circle is at least 16
#     inscribed sides) and measured to the anchor (OptimiseTraceInPad).
#  5. The via is charged BOARD_STACKUP::GetLayerDistance(first, last): the
#     stackup between them, from 10.0.2 with half of each INNER copper layer
#     that ends the span.
#     Every release: a board whose Board Setup does not "use stackup height
#     for length calculations" (`rules.use_height_for_length_calcs` off)
#     charges no via anything (#1731, `via_height_in_length`).
#
# Items are taken in board-file order; KiCad takes them in memory order, which
# matters only where a joint could merge either way. Not modelled: true arc
# length (an arc is measured on the parser's chords, within a few um), oval,
# custom and tilted pad outlines (the exact outline is used), and a board
# with no (stackup) block --
# KiCad builds a default stack from the board thickness; here the barrel is 0.
_NM_PER_MM = 1_000_000


def _nm(v: float) -> int:
    """mm -> integer nanometres, rounded half away from zero (KiROUND)."""
    return int(math.floor(v * _NM_PER_MM + 0.5)) if v >= 0 \
        else -int(math.floor(-v * _NM_PER_MM + 0.5))


def _kiround(v: float) -> int:
    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))


def _cdiv(a: int, b: int) -> int:
    """C integer division (truncates toward zero)."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _rescale(num: int, value: int, den: int) -> int:
    """KiCad's int64 rescale: num * value / den, rounded to nearest."""
    prod = num * value
    half = _cdiv(den, 2)
    if (prod < 0) != (den < 0):
        return _cdiv(prod - half, den)
    return _cdiv(prod + half, den)


def _vec_norm(dx: int, dy: int) -> int:
    """VECTOR2<integer>::EuclideanNorm."""
    ax, ay = abs(dx), abs(dy)
    if ax == ay:
        return _kiround(ax * math.sqrt(2.0))
    if dx == 0:
        return ay
    if dy == 0:
        return ax
    return _kiround(math.hypot(dx, dy))


def _seg_len(p, q) -> int:
    """SEG::Length: one track piece, rounded to a nanometre."""
    return _vec_norm(p[0] - q[0], p[1] - q[1])


def _chain_len(pts) -> int:
    return sum(_seg_len(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def _resize(dx: int, dy: int, new_len: int):
    """VECTOR2I::Resize."""
    if dx == 0 and dy == 0:
        return 0, 0
    if abs(dx) == abs(dy):
        nx = ny = abs(new_len) * math.sqrt(0.5)
    else:
        x_sq, y_sq = dx * dx, dy * dy
        l_sq = x_sq + y_sq
        n_sq = new_len * new_len
        nx = math.sqrt(_rescale(n_sq, x_sq, l_sq))
        ny = math.sqrt(_rescale(n_sq, y_sq, l_sq))
    sg = (new_len > 0) - (new_len < 0)
    return ((-_kiround(nx) if dx < 0 else _kiround(nx)) * sg,
            (-_kiround(ny) if dy < 0 else _kiround(ny)) * sg)


def _seg_sq_dist(a, b, p) -> int:
    """SEG::SquaredDistance(point)."""
    abx, aby = b[0] - a[0], b[1] - a[1]
    apx, apy = p[0] - a[0], p[1] - a[1]
    e = apx * abx + apy * aby
    if e <= 0:
        return apx * apx + apy * apy
    f = abx * abx + aby * aby
    if e >= f:
        bpx, bpy = p[0] - b[0], p[1] - b[1]
        return bpx * bpx + bpy * bpy
    g = (apx * apx + apy * apy) - (float(e) * e) / f
    return 0 if g < 0 else _kiround(g)


def _circle_seg_intersections(cx: int, cy: int, r: int, a, b):
    """CIRCLE::Intersect(SEG): the line's crossings that lie on the segment."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return []
    t = dx * (cx - a[0]) + dy * (cy - a[1])
    m = (a[0] + _rescale(t, dx, l2), a[1] + _rescale(t, dy, l2))
    om = _vec_norm(m[0] - cx, m[1] - cy)
    if om > r + 4:
        return []
    if om >= r - 4:
        pts = [m]
    else:
        half = int(math.sqrt(r * r - om * om))
        vx, vy = _resize(dx, dy, half)
        pts = [(vx + m[0], vy + m[1]), (-vx + m[0], -vy + m[1])]
    return [q for q in pts if _seg_sq_dist(a, b, q) <= 3]


def _disc_holds(cx: int, cy: int, r: int, p) -> bool:
    """SHAPE_CIRCLE::Collide(point, 0)."""
    d2 = (p[0] - cx) ** 2 + (p[1] - cy) ** 2
    return d2 == 0 or d2 < r * r


def _clip_run_to_via(pts, cx: int, cy: int, r: int, forward: bool):
    """LENGTH_DELAY_CALCULATION::clipLineToVia: cut a run that starts (or, not
    forward, ends) inside a via pad at the pad edge and measure it to the via
    centre. Returns the new point list (the same one when nothing is outside)."""
    n = len(pts)
    start = 0 if forward else n - 1
    delta = 1 if forward else -1
    v = start + delta
    while 0 <= v < n:
        if not _disc_holds(cx, cy, r, pts[v]):
            hits = _circle_seg_intersections(cx, cy, r, pts[v], pts[v - delta])
            best = None
            for q in hits:
                if best is None or ((q[0] - pts[v][0]) ** 2 + (q[1] - pts[v][1]) ** 2
                                    < (best[0] - pts[v][0]) ** 2 + (best[1] - pts[v][1]) ** 2):
                    best = q
            mid = [best] if best is not None else []
            if forward:
                return [(cx, cy)] + mid + pts[v:]
            return pts[:v + 1] + mid + [(cx, cy)]
        v += delta
    return pts


_KI_MAX_ERROR_NM = 5000            # ARC_HIGH_DEF, the board's default max error


def _ki_rotate(x: int, y: int, deg: float):
    """RotatePoint(VECTOR2I&, EDA_ANGLE), with EDA_ANGLE's exact sin and cos at
    multiples of 45 degrees."""
    a = deg % 360.0
    if a == 0.0:
        return x, y
    if a == 90.0:
        return y, -x
    if a == 180.0:
        return -x, -y
    if a == 270.0:
        return -y, x
    r2 = math.sqrt(0.5)
    sn = {45.0: r2, 135.0: r2, 225.0: -r2, 315.0: -r2}.get(a)
    cs = {45.0: r2, 315.0: r2, 135.0: -r2, 225.0: -r2}.get(a)
    if sn is None:
        sn, cs = math.sin(a * math.pi / 180.0), math.cos(a * math.pi / 180.0)
    return _kiround(y * sn + x * cs), _kiround(y * cs - x * sn)


def _circle_ring(cx: int, cy: int, radius: int):
    """TransformCircleToPolygon(..., ERROR_INSIDE, min 16 segments): the pad
    outline KiCad tests a track against (the vertices sit on the circle)."""
    from kicad_parser import _ki_arc_to_segment_count
    n = max(16, _ki_arc_to_segment_count(radius, _KI_MAX_ERROR_NM, 360.0))
    n = (n + 7) // 8 * 8
    delta = 360.0 / n
    ring = []
    k = 0
    while True:
        ang = delta / 2 + k * delta
        if ang >= 360.0:
            break
        dx, dy = _ki_rotate(radius, 0, ang)
        ring.append((cx + dx, cy + dy))
        k += 1
    return ring


def _roundrect_ring(cx: int, cy: int, w: int, h: int, radius: int):
    """TransformRoundChamferedRectToPolygon(..., ERROR_INSIDE) for a pad whose
    axes are the board's: corner arcs are polylines of at least 16 segments per
    turn, the first and last segment of an arc equal."""
    from kicad_parser import _ki_arc_to_segment_count
    sx, sy = w // 2, h // 2
    corners = [(-sx, -sy), (sx, -sy), (sx, sy), (-sx, sy)]
    if radius <= 0:
        return [(cx + x, cy + y) for x, y in corners]
    ring = []
    incoming = (corners[0][0] - corners[-1][0], corners[0][1] - corners[-1][1])
    for n, cur in enumerate(corners):
        nxt = corners[(n + 1) % 4]
        outgoing = (nxt[0] - cur[0], nxt[1] - cur[1])
        # every corner of a rectangle turns 90 degrees
        num_segs = max(16, _ki_arc_to_segment_count(radius, _KI_MAX_ERROR_NM, 360.0))
        ang_delta = 360.0 / num_segs
        last_seg = 90.0
        while last_seg > ang_delta:
            last_seg -= ang_delta
        ang_pos = ang_delta if last_seg == 0 else (ang_delta + last_seg) / 2
        d = radius                                   # tan(45) = 1: transition = radius
        ilen = _vec_norm(*incoming)
        ux, uy = incoming[0] / ilen, incoming[1] / ilen
        arc_start = (cur[0] - _kiround(ux * d), cur[1] - _kiround(uy * d))
        perp = (-incoming[1], incoming[0])
        plen = _vec_norm(*perp)
        center = (arc_start[0] + _kiround(perp[0] / plen * radius),
                  arc_start[1] + _kiround(perp[1] / plen * radius))
        origin = (arc_start[0] - center[0], arc_start[1] - center[1])
        ring.append((cx + arc_start[0], cy + arc_start[1]))
        end_angle = 90.0
        while ang_pos < end_angle:
            rx, ry = _ki_rotate(origin[0], origin[1], -ang_pos)
            ring.append((cx + center[0] + rx, cy + center[1] + ry))
            ang_pos += ang_delta
        # the arc ends where the outgoing edge begins: the corner reflected
        # through the arc centre line, i.e. start point + 2*(projection)
        ring.append((cx + cur[0] + _kiround(outgoing[0] / _vec_norm(*outgoing) * d),
                     cy + cur[1] + _kiround(outgoing[1] / _vec_norm(*outgoing) * d)))
        incoming = outgoing
    return ring


def _pad_ring_nm(pad):
    """The outline polygon KiCad tests tracks against for this pad (the
    ERROR_INSIDE polygon), in nm, or None for a shape not modelled (oval,
    custom, tilted: tested on the exact outline instead)."""
    if getattr(pad, 'polygons', None) or getattr(pad, 'rect_rotation', 0.0):
        return None
    cx, cy = _nm(pad.global_x), _nm(pad.global_y)
    w, h = _nm(pad.size_x), _nm(pad.size_y)
    if pad.shape == 'circle':
        return _circle_ring(cx, cy, w // 2)
    if pad.shape == 'rect':
        return _roundrect_ring(cx, cy, w, h, 0)
    if pad.shape == 'roundrect':
        return _roundrect_ring(cx, cy, w, h, _kiround(min(w, h) * pad.roundrect_rratio))
    return None


def _ring_holds(ring, p) -> bool:
    """SHAPE_LINE_CHAIN_BASE::PointInside(p, 0), which SHAPE_POLY_SET::Contains
    asks: integer ray casting, with no tolerance at the outline."""
    x, y = p
    inside = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if y2 == y1:
            continue
        if ((y1 >= y) != (y2 >= y)) and x - x1 < _rescale(x2 - x1, y - y1, y2 - y1):
            inside = not inside
    return inside


def _edge_cross(ea, eb, a, b):
    """SEG(ea, eb).NearestPoint(SEG(a, b)) when they cross: KiCad's integer
    intersection, taken along (a, b). None when they do not touch."""
    d1 = (eb[0] - ea[0], eb[1] - ea[1])
    d2 = (b[0] - a[0], b[1] - a[1])
    off = (a[0] - ea[0], a[1] - ea[1])
    det = d2[0] * d1[1] - d2[1] * d1[0]
    if det == 0:
        return None
    p2 = d2[0] * off[1] - d2[1] * off[0]
    p1 = d1[0] * off[1] - d1[1] * off[0]
    if det > 0:
        if p1 < 0 or p1 > det or p2 < 0 or p2 > det:
            return None
    elif p1 > 0 or p1 < det or p2 > 0 or p2 < det:
        return None
    return (a[0] + _rescale(p1, d2[0], det), a[1] + _rescale(p1, d2[1], det))


def _point_to_pad_distance():
    """check_drc.point_to_pad_distance (imported lazily: check_drc imports this
    module)."""
    from check_drc import point_to_pad_distance
    return point_to_pad_distance


def _pad_holds_nm(pad, p, ring=None) -> bool:
    """Is the nm point `p` inside the pad's outline?"""
    if ring is None:
        ring = _pad_ring_nm(pad)
    if ring:
        return _ring_holds(ring, p)
    return _point_to_pad_distance()(p[0] / _NM_PER_MM, p[1] / _NM_PER_MM, pad) <= 0.0


def _pad_edge_nm(pad, inside, outside, ring=None):
    """Where the straight track piece (outside -> inside) meets the pad outline,
    in nm: the first outline edge it crosses (SHAPE_POLY_SET::Collide's
    location), or -- for a pad outline not modelled -- found by bisection on
    the pad's distance function."""
    if ring:
        n = len(ring)
        for i in range(n):
            hit = _edge_cross(ring[i], ring[(i + 1) % n], outside, inside)
            if hit is not None:
                return hit
    lo, hi = 0.0, 1.0                    # fraction from `inside` toward `outside`
    for _ in range(50):
        mid = (lo + hi) / 2
        x = inside[0] + (outside[0] - inside[0]) * mid
        y = inside[1] + (outside[1] - inside[1]) * mid
        if _pad_holds_nm(pad, (x, y), ring):
            lo = mid
        else:
            hi = mid
    t = (lo + hi) / 2
    return (_kiround(inside[0] + (outside[0] - inside[0]) * t),
            _kiround(inside[1] + (outside[1] - inside[1]) * t))


def _clip_run_to_pad(pts, pad, pos, forward: bool):
    """LENGTH_DELAY_CALCULATION::clipLineToPad: a run that ends at a pad's
    anchor is cut where it leaves the pad outline and measured to the anchor."""
    ring = _pad_ring_nm(pad)
    n = len(pts)
    start = 0 if forward else n - 1
    delta = 1 if forward else -1
    v = start + delta
    while 0 <= v < n:
        if not _pad_holds_nm(pad, pts[v], ring):
            edge = _pad_edge_nm(pad, pts[v - delta], pts[v], ring)
            if forward:
                return [pos, edge] + pts[v:]
            return pts[:v + 1] + [edge, pos]
        v += delta
    return pts


class _Line:
    """One KiCad track item: a straight track, or an arc (which the parser
    hands over as consecutive chords sharing the arc's uuid), as a chain of
    nm points."""
    __slots__ = ('layer', 'pts', 'arc')

    def __init__(self, layer, pts, arc=False):
        self.layer, self.pts, self.arc = layer, pts, arc


def _line_items(segments) -> List[_Line]:
    items: List[_Line] = []
    prev_uuid = None
    for s in segments:
        a = (_nm(s.start_x), _nm(s.start_y))
        b = (_nm(s.end_x), _nm(s.end_y))
        last = items[-1] if items else None
        if (s.uuid and s.uuid == prev_uuid and last is not None
                and last.layer == s.layer and last.pts[-1] == a):
            last.pts.append(b)
            last.arc = True
        else:
            items.append(_Line(s.layer, [a, b]))
        prev_uuid = s.uuid
    return items


def _join_chains(pts, other, at_start: bool):
    """mergeShapeLineChains: `other` joined onto `pts` at its start or end."""
    if at_start:
        if other[0] == pts[0]:
            return other[::-1] + pts[1:]
        return other[:-1] + pts
    if other[0] == pts[-1]:
        return pts + other[1:]
    return pts + other[::-1][1:]


def _merge_runs(items: List[_Line], key) -> List[_Line]:
    """LENGTH_DELAY_CALCULATION::mergeLines as release `key` does it: the runs
    that stay in use."""
    at: Dict[Tuple[int, int], List[int]] = {}
    for i, it in enumerate(items):
        at.setdefault(it.pts[0], []).append(i)
        if it.pts[-1] != it.pts[0]:
            at.setdefault(it.pts[-1], []).append(i)
    static = key >= (10, 0, 7)      # 9198857b: the map is no longer pruned
    arcs_merge = key >= (10, 0, 5)  # 656bb88e

    def drop(j):
        for p in {items[j].pts[0], items[j].pts[-1]}:
            at[p].remove(j)

    merged = [False] * len(items)
    runs = []
    for i, it in enumerate(items):
        if merged[i]:
            continue
        merged[i] = True
        if not static:
            drop(i)
        pts = list(it.pts)
        while True:
            joined = False
            for at_start, pos in ((True, pts[0]), (False, pts[-1])):
                bucket = at.get(pos, ())
                if static:
                    same = [j for j in bucket if items[j].layer == it.layer]
                    cand = [j for j in same if j != i and not merged[j]]
                    if len(same) != 2 or not cand:
                        continue
                    j = cand[-1]
                else:
                    if len(bucket) != 1:
                        continue
                    j = bucket[0]
                    if (items[j].arc and not arcs_merge) \
                            or items[j].layer != it.layer:
                        continue
                merged[j] = True
                pts = _join_chains(pts, items[j].pts, at_start)
                if not static:
                    drop(j)
                joined = True
            if not joined:
                break
        runs.append(_Line(it.layer, pts, it.arc))
    return runs


def _stackup_height_nm(pcb_data, first: str, second: str, half_inner: bool) -> int:
    """BOARD_STACKUP::GetLayerDistance: the stackup from `first` to `second`
    inclusive -- with half of each INNER copper layer that ends the span when
    `half_inner` (KiCad 10.0.2, 848f6dcd). 0 when the board has no stackup or
    the layers are equal."""
    stackup = getattr(pcb_data.board_info, 'stackup', None) or []
    if not stackup or first == second:
        return 0
    idx = {}
    for i, layer in enumerate(stackup):
        idx.setdefault(layer.name, i)
    if first not in idx or second not in idx:
        return 0
    lo, hi = sorted((idx[first], idx[second]))
    total = 0
    for i in range(lo, hi + 1):
        layer = stackup[i]
        t = _nm(layer.thickness)
        if (half_inner and i in (lo, hi) and layer.name.endswith('.Cu')
                and layer.name not in ('F.Cu', 'B.Cu')):
            t //= 2
        total += t
    return total


def _copper_stack(pcb_data):
    copper = list(getattr(pcb_data.board_info, 'copper_layers', None) or [])
    if not copper:
        copper = [l.name for l in (getattr(pcb_data.board_info, 'stackup', None) or [])
                  if l.name.endswith('.Cu')]
    return copper


def _pad_anchor_nm(pad):
    """PAD::GetPosition, in nm: the drill position of a pad whose copper is
    offset from it, else the pad centre."""
    hx = getattr(pad, 'hole_x', None)
    hy = getattr(pad, 'hole_y', None)
    if hx is not None and hy is not None:
        return _nm(hx), _nm(hy)
    return _nm(pad.global_x), _nm(pad.global_y)


def _via_pad_side(via, pads, pcb_data, copper):
    """10.0.5: the side layer of the first pad KiCad's connectivity finds
    connected to `via` (a same-net pad whose copper overlaps the via pad on a
    shared layer), or None -- an SMD or connector pad's first copper layer, a
    through-hole pad's footprint side."""
    from geometry_utils import via_copper_layers
    on = set(via_copper_layers(via, copper))
    r = via.size / 2
    for p in pads:
        if p.pad_type == 'np_thru_hole':
            continue
        if not getattr(p, 'polygons', None) \
                and abs(p.global_x - via.x) > r + p.size_x + p.size_y:
            continue
        layers = expand_pad_layers(p.layers, copper)
        if not set(layers) & on:
            continue
        if _point_to_pad_distance()(via.x, via.y, p) >= r:
            continue
        if p.pad_type in ('smd', 'connect'):
            mine = [l for l in copper if l in set(layers)]
            return mine[0] if mine else None
        fp = (getattr(pcb_data, 'footprints', None) or {}).get(p.component_ref)
        side = getattr(fp, 'layer', None)
        return side if side in copper else (copper[0] if copper else None)
    return None


def _touched_via_layers(via, c, r, segments, copper):
    """10.0.0 to 10.0.3, a via no track ends at: the via layers on which a
    same-net track's copper touches the via pad (CalculateViaLayers, from
    KiCad's connectivity), in stack order."""
    from geometry_utils import via_copper_layers
    on = via_copper_layers(via, copper) if copper else list(via.layers or ())
    hit = set()
    for s in segments:
        if s.layer in hit or s.layer not in on:
            continue
        reach = r + _nm(s.width) // 2
        a = (_nm(s.start_x), _nm(s.start_y))
        b = (_nm(s.end_x), _nm(s.end_y))
        d2 = _seg_sq_dist(a, b, c)
        if d2 == 0 or d2 < reach * reach:
            hit.add(s.layer)
    return [l for l in on if l in hit]


def _via_charges_nm(pcb_data, vias, items: List[_Line], segments, pads,
                    key, spans: Optional[list] = None) -> List[int]:
    """The barrel KiCad charges each of `vias`, in nm, as release `key` does
    (step 1 and 5 of the block comment above). `spans`, when given, is
    filled with one entry per via: the (upper, lower) copper layers the
    charge was measured between, or None for a via charged nothing."""
    from geometry_utils import via_end_layers
    if not via_height_in_length(pcb_data):
        if spans is not None:
            spans.extend([None] * len(vias))
        return [0] * len(vias)       # #1731: Board Setup counts no via height
    copper = _copper_stack(pcb_data)
    rank = {l: i for i, l in enumerate(copper)}
    half = key >= (10, 0, 2)
    off_centre = key >= (10, 0, 4)       # 19cc51bd
    pad_side = key >= (10, 0, 5)         # e4f5c357

    _last = [None]

    def height(layers):
        span = sorted({l for l in layers if l in rank}, key=rank.get)
        if len(span) < 2:
            _last[0] = None
            return 0
        _last[0] = (span[0], span[-1])
        return _stackup_height_nm(pcb_data, span[0], span[-1], half)

    ends: Dict[Tuple[int, int], List[int]] = {}
    for i, it in enumerate(items):
        ends.setdefault(it.pts[0], []).append(i)
        if it.pts[-1] != it.pts[0]:
            ends.setdefault(it.pts[-1], []).append(i)
    # Track ends bucketed by a grid of the widest via pad, so a net with
    # thousands of vias and tracks is not searched via x track.
    cell = max([_nm(v.size) // 2 for v in vias] + [1])
    grid: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    if off_centre:
        for p in ends:
            grid.setdefault((p[0] // cell, p[1] // cell), []).append(p)
    out = []
    for v in vias:
        _last[0] = None
        c = (_nm(v.x), _nm(v.y))
        r = _nm(v.size) // 2
        joined = set(ends.get(c, ()))
        if off_centre:
            gx, gy = c[0] // cell, c[1] // cell
            for ix in (gx - 1, gx, gx + 1):
                for iy in (gy - 1, gy, gy + 1):
                    for p in grid.get((ix, iy), ()):
                        if p != c and _disc_holds(c[0], c[1], r, p):
                            joined.update(ends[p])
        elif not joined:
            # No track ends at the centre: the via keeps the span its own
            # connectivity gave it.
            touched = _touched_via_layers(v, c, r, segments, copper)
            top, bottom = via_end_layers(v)
            if len(touched) >= 2:
                top, bottom = touched[0], touched[-1]
            elif touched:
                top = touched[0]
            out.append(height((top, bottom)))
            if spans is not None:
                spans.append(_last[0])
            continue
        layers = {items[i].layer for i in joined}
        if pad_side:
            side = _via_pad_side(v, pads, pcb_data, copper)
            if side:
                layers.add(side)
            out.append(height(layers))
        elif len(joined) == 1:
            line_layer = next(iter(layers))
            anchored = [p for p in pads if _pad_anchor_nm(p) == c]
            pad_layers = (expand_pad_layers(anchored[0].layers, copper)
                          if len(anchored) == 1 else ())
            if pad_layers and line_layer not in pad_layers:
                first = [l for l in copper if l in set(pad_layers)][0]
                out.append(height((line_layer, first)))
            else:
                out.append(0)
        else:
            out.append(height(layers))
        if spans is not None:
            spans.append(_last[0])
    return out


def _clip_runs_at_vias(runs: List[_Line], vias) -> None:
    """10.0.4 OptimiseTraceInVia: a run whose first (else last) point lies in a
    via pad is cut at the pad edge and measured to the via centre."""
    if not vias:
        return
    vinfo = [(_nm(v.x), _nm(v.y), _nm(v.size) // 2) for v in vias]
    cell = max(max(r for _, _, r in vinfo), 1)
    vgrid: Dict[Tuple[int, int], List[int]] = {}
    for k, (cx, cy, _r) in enumerate(vinfo):
        vgrid.setdefault((cx // cell, cy // cell), []).append(k)

    def near(p):
        # a run end moves at most one via radius per cut, so two cells out
        # reach every via a cut end can land in
        gx, gy = p[0] // cell, p[1] // cell
        return {k for ix in range(gx - 2, gx + 3) for iy in range(gy - 2, gy + 3)
                for k in vgrid.get((ix, iy), ())}

    for run in runs:
        pts = run.pts
        for k in sorted(near(pts[0]) | near(pts[-1])):
            cx, cy, r = vinfo[k]
            if _disc_holds(cx, cy, r, pts[0]):
                pts = _clip_run_to_via(pts, cx, cy, r, True)
            elif _disc_holds(cx, cy, r, pts[-1]):
                pts = _clip_run_to_via(pts, cx, cy, r, False)
        run.pts = pts


def _clip_runs_in_pads(runs: List[_Line], pads, copper) -> None:
    """OptimiseTracesInPads: a run with an end at a pad's anchor, on a layer
    the pad has copper on, is cut from whichever end the pad holds (the start
    first)."""
    ends: Dict[Tuple[int, int], List[int]] = {}
    for k, run in enumerate(runs):
        ends.setdefault(run.pts[0], []).append(k)
        if run.pts[-1] != run.pts[0]:
            ends.setdefault(run.pts[-1], []).append(k)
    for pad in pads:
        if pad.pad_type == 'np_thru_hole':
            continue
        pos = _pad_anchor_nm(pad)
        if pos not in ends:
            continue
        layers = set(expand_pad_layers(pad.layers, copper))
        ring = _pad_ring_nm(pad)
        for k in ends[pos]:
            run = runs[k]
            if run.layer not in layers:
                continue
            if _pad_holds_nm(pad, run.pts[0], ring):
                run.pts = _clip_run_to_pad(run.pts, pad, pos, True)
            elif _pad_holds_nm(pad, run.pts[-1], ring):
                run.pts = _clip_run_to_pad(run.pts, pad, pos, False)


def _tracks(segments):
    """The net's track copper: graphic copper is not a track to KiCad's
    length DRC."""
    return [s for s in segments if not getattr(s, 'graphic', False)]


def kicad_net_length_nm(pcb_data, segments, vias, pads,
                        release: Optional[str] = None) -> int:
    """Track plus via length of ONE net, in integer nm, as the length DRC of
    KiCad `release` (default `length_measure_release()`) measures it (#1313,
    #1432): see the block comment above. `segments`, `vias` and `pads` are
    the net's. Pad-to-die is added by the caller."""
    by_layer, via_nm = kicad_net_length_parts_nm(pcb_data, segments, vias, pads, release)
    return sum(by_layer.values()) + via_nm


def kicad_net_length_parts_nm(pcb_data, segments, vias, pads,
                              release: Optional[str] = None
                              ) -> Tuple[Dict[str, int], int]:
    """`kicad_net_length_nm` in its parts (#1846): ({copper layer: track nm},
    via barrel nm). What a time-domain delay is summed from -- each layer's
    track length and the via length carry their own delay."""
    key = _release_key(length_measure_release(release))
    copper = _copper_stack(pcb_data)
    segments = _tracks(segments)
    items = _line_items(segments)
    via_nm = sum(_via_charges_nm(pcb_data, vias, items, segments, pads, key))
    runs = _merge_runs(items, key)
    if key >= (10, 0, 4):
        _clip_runs_at_vias(runs, vias)
    _clip_runs_in_pads(runs, pads, copper)
    by_layer: Dict[str, int] = {}
    for run in runs:
        by_layer[run.layer] = by_layer.get(run.layer, 0) + _chain_len(run.pts)
    return by_layer, via_nm


def kicad_net_via_parts_nm(pcb_data, segments, vias, pads,
                           release: Optional[str] = None) -> List[Tuple[int, Optional[tuple]]]:
    """Per via of `vias`, in their order: (the barrel nm KiCad charges it,
    the (upper, lower) copper layers the signal joins it on, or None). What a
    tuning profile's via override is looked up by: KiCad keys it on the
    signal's two layers and the via's own two."""
    key = _release_key(length_measure_release(release))
    segments = _tracks(segments)
    spans: list = []
    nm = _via_charges_nm(pcb_data, vias, _line_items(segments), segments, pads, key, spans)
    return list(zip(nm, spans))



def _pad_holds_point(pad: Pad, x: float, y: float, tol: float = 0.02) -> bool:
    """Is (x, y) inside the pad's copper (bbox test + tolerance)?"""
    hx = pad.size_x / 2 + tol
    hy = pad.size_y / 2 + tol
    return abs(x - pad.global_x) <= hx and abs(y - pad.global_y) <= hy



def _pad_has_copper(pad) -> bool:
    if getattr(pad, 'pad_type', '') == 'np_thru_hole':
        return False
    layers = getattr(pad, 'layers', None) or ()
    return any(l == '*.Cu' or l.endswith('.Cu') for l in layers)


def _copper_pads(pcb_data, net_id: int):
    return [p for p in (pcb_data.pads_by_net.get(net_id) or ()) if _pad_has_copper(p)]


def _upstream_net_pads_joined(pcb_data, net_id: int, pads=None,
                    tolerance: float = 0.02) -> bool:
    """Are ALL of the net's copper pads joined to each other by its TRACK copper? (#1246)

    The rule `pin_pair_path_length` applies to two pads, applied to every pad,
    on the same graph: segments, T-junctions and vias join, zones/pours do NOT.
    Copper joins where it touches, as check_connected and KiCad have it
    (#1629): a track whose round end reaches a pad's exact outline (a
    rotated pad, a cap that stops short of the edge), a via whose barrel
    overlaps a pad, two same-net pads whose copper overlaps, two same-layer
    tracks that cross mid-span (#1705). Before, it read a point inside the
    pad's axis box only, and an X crossing not at all, and check_drc and
    board_score skipped the skew of connected pairs KiCad graded out of range.
    False for an unrouted net, a net carrying only fanout stubs, a broken net,
    one whose pads meet only through a plane, and a net with fewer than two
    copper pads. `pads` overrides which pads must be joined (default: every
    copper pad of the net, NPTH and paste-only pads excluded).

    This is what makes a total-copper length MEAN something: total copper on a
    net whose pads are not joined is a stub length, or 0.0 with no copper at
    all, and neither is the length of anything.
    """
    pads = list(_copper_pads(pcb_data, net_id) if pads is None else pads)
    if len(pads) < 2:
        return False
    graph = _net_track_graph(pcb_data, net_id, pads, tolerance)
    if graph is None:
        return False
    adjacency, pad_nodes = graph
    seen = set(pad_nodes.get(id(pads[0])) or ())
    todo = list(seen)
    while todo:
        node = todo.pop()
        for nxt, _w in adjacency.get(node, ()):
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return all(seen.intersection(pad_nodes.get(id(p)) or ()) for p in pads[1:])




def _track_reaches_pad_at(pad, x: float, y: float, half_width: float,
                          tolerance: float) -> bool:
    """Does a track point at (x, y), half_width wide, touch `pad`'s copper?
    check_connected's endpoint rule (#1629): the round cap reaches the
    pad's exact outline (rotation, roundrect corners, custom polygons), not
    only the pad's axis box."""
    reach = max(half_width - 1e-6, tolerance)
    if abs(x - pad.global_x) > pad.size_x / 2 + pad.size_y / 2 + reach \
            or abs(y - pad.global_y) > pad.size_x / 2 + pad.size_y / 2 + reach:
        return False
    if not getattr(pad, 'shape', None) or (pad.size_x <= 0 and pad.size_y <= 0):
        return _pad_holds_point(pad, x, y, tolerance)
    return _point_to_pad_distance()(x, y, pad) <= reach


def _pad_outline_crossings(s, ux: float, uy: float, length: float, pad,
                           tolerance: float) -> List[float]:
    """The distances along segment `s` (unit direction (ux, uy), `length`
    mm) where its centreline crosses `pad`'s copper outline (#1867), the
    exact outline `check_drc.point_to_pad_distance` grades (rotation,
    rounded corners, custom polygons): sampled every 5 um inside the pad's
    bounding circle, each change from outside to inside bisected. A crossing
    within `tolerance` of either end is left out, as every other cut is."""
    dist = _point_to_pad_distance()
    reach = math.hypot(pad.size_x, pad.size_y) / 2
    for poly in getattr(pad, 'polygons', None) or ():
        for (x, y) in poly:
            reach = max(reach, math.hypot(x - pad.global_x, y - pad.global_y))
    fx, fy = s.start_x - pad.global_x, s.start_y - pad.global_y
    b = fx * ux + fy * uy
    disc = b * b - (fx * fx + fy * fy - reach * reach)
    if disc <= 0:
        return []
    lo = max(0.0, -b - math.sqrt(disc))
    hi = min(length, -b + math.sqrt(disc))
    if hi <= lo:
        return []

    def inside(t: float) -> bool:
        return dist(s.start_x + ux * t, s.start_y + uy * t, pad) <= 0.0

    out = []
    steps = max(2, int(math.ceil((hi - lo) / 0.005)))
    t_prev, in_prev = lo, inside(lo)
    for k in range(1, steps + 1):
        t = lo + (hi - lo) * k / steps
        in_t = inside(t)
        if in_t != in_prev:
            a, z = t_prev, t                 # a has in_prev, z has in_t
            for _ in range(50):
                mid = (a + z) / 2
                if inside(mid) == in_prev:
                    a = mid
                else:
                    z = mid
            cross = (a + z) / 2
            if tolerance < cross < length - tolerance:
                out.append(cross)
        t_prev, in_prev = t, in_t
    return out


def _segment_crossings(segments) -> Dict[int, List[Tuple[float, float]]]:
    """id(segment) -> the points where another segment of the same layer
    CROSSES its centreline (#1705).

    Two same-layer tracks that cross mid-span overlap in copper and KiCad
    joins them, but neither has an endpoint on the other, so a T-junction cut
    never meets them. check_connected unions such a pair with the same
    `segments_intersect` test (#1279 review)."""
    from geometry_utils import segments_intersect
    out: Dict[int, List[Tuple[float, float]]] = {}
    by_layer: Dict[str, list] = {}
    for s in segments:
        by_layer.setdefault(s.layer, []).append(
            (min(s.start_x, s.end_x), max(s.start_x, s.end_x),
             min(s.start_y, s.end_y), max(s.start_y, s.end_y), s))
    for items in by_layer.values():
        items.sort(key=lambda it: it[0])
        for i, (ax0, ax1, ay0, ay1, a) in enumerate(items):
            for bx0, bx1, by0, by1, b in items[i + 1:]:
                if bx0 > ax1:
                    break
                if by0 > ay1 or by1 < ay0:
                    continue
                if not segments_intersect(a.start_x, a.start_y, a.end_x, a.end_y,
                                          b.start_x, b.start_y, b.end_x, b.end_y):
                    continue
                dax, day = a.end_x - a.start_x, a.end_y - a.start_y
                dbx, dby = b.end_x - b.start_x, b.end_y - b.start_y
                den = dax * dby - day * dbx
                if abs(den) < 1e-15:
                    continue      # collinear overlap: the endpoint cuts meet it
                t = ((b.start_x - a.start_x) * dby - (b.start_y - a.start_y) * dbx) / den
                pt = (a.start_x + t * dax, a.start_y + t * day)
                out.setdefault(id(a), []).append(pt)
                out.setdefault(id(b), []).append(pt)
    return out


def _net_track_graph(pcb_data, net_id: int, pads,
                     tolerance: float = 0.02, detail: Optional[dict] = None,
                     through=frozenset()):
    """(adjacency, pad_nodes) over ONE net's track copper, with `pads` attached.

    The weighted graph `pin_pair_path_length` walks (see its docstring for the
    joining rules); `pad_nodes` maps id(pad) to the pad's per-layer hub nodes.
    None when the net has no segments at all.

    Copper joins where it touches, as check_connected and KiCad have it
    (#1629): a track node joins a pad when its round cap reaches the pad's
    exact outline, and a via when its copper reaches the via's -- a track
    passing the via mid-span is cut at the foot of the via's centre (#1969)
    -- a via joins a pad its copper overlaps, two of `pads`
    whose copper touches on a shared layer join each other, and two tracks
    of a layer whose centrelines cross meet at the crossing (#1705).

    `through` is the ids of the `pads` a walk only PASSES (#1867): a track
    is cut where its centreline crosses such a pad's outline (as at a via's
    edge), and each join to the pad -- a track node, a via, another passed
    pad -- is charged its straight distance to the pad's centre, as a via's
    is; a pad a walk starts or ends on joins at no cost, and so does a
    passed pad whose copper touches one (directly or through other passed
    pads: one terminal, #1629).

    `detail`, when given, is filled with what each edge IS, for a measure
    that reads the copper a walk selected (`_selected_copper_mm`):
    'edges' maps (low node, high node) to [(weight, info)], info one of
    ('track', segment, t0, t1) -- the piece of `segment` from t0 to t1 mm
    along it -- ('via_join', via, node), ('barrel', via), ('pad', pad),
    ('pad_pad',) or ('via_pad', via); 'node_xy' is each node's (x, y, layer)
    and 'hub_joins' maps a pad hub to the track nodes it joins.
    """
    segments = [s for s in pcb_data.segments if s.net_id == net_id]
    if not segments:
        return None

    # Point interning: endpoints within `tolerance` are ONE node (the same
    # coincidence rule check_connected unions at). Bucketing on round(x/tol)
    # would NOT do -- two points 2 um apart straddling a bucket edge land in
    # different buckets, which silently breaks the walk at a joint.
    q = max(tolerance, 1e-9)
    _buckets: Dict[Tuple[int, int, str], List[Tuple[float, float, int]]] = {}
    _node_xy: List[Tuple[float, float, str]] = []

    def key(x: float, y: float, layer: str) -> int:
        bx, by = int(math.floor(x / q)), int(math.floor(y / q))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (ex, ey, nid) in _buckets.get((bx + dx, by + dy, layer), ()):
                    if math.hypot(ex - x, ey - y) <= tolerance:
                        return nid
        nid = len(_node_xy)
        _node_xy.append((x, y, layer))
        _buckets.setdefault((bx, by, layer), []).append((x, y, nid))
        return nid

    adjacency: Dict[int, List[Tuple[int, float]]] = {}
    edge_infos = {} if detail is not None else None
    hub_joins: Dict[int, List[int]] = {}

    def add_edge(n1, n2, w: float, info=None):
        if n1 == n2:
            return
        adjacency.setdefault(n1, []).append((n2, w))
        adjacency.setdefault(n2, []).append((n1, w))
        if edge_infos is not None:
            edge_infos.setdefault((min(n1, n2), max(n1, n2)), []).append((w, info))

    # each track node's half width: a node's copper is its track's round cap
    half_w: Dict[int, float] = {}

    copper_layers = list(getattr(pcb_data.board_info, 'copper_layers', None) or [])
    from kicad_parser import pad_is_plated_through

    # Vias and the two pads are DISCS of copper, not points: a track ends
    # anywhere inside them, not on their centre (real boards miss the centre by
    # tens of um). Each disc is a landing zone -- any segment node inside it
    # joins (a via's at its distance from the centre, below), and a segment
    # passing THROUGH it gets split there so a via mid-run is reachable.
    discs = []  # (cx, cy, radius, layers, hit_test, kind, obj)
    for v in pcb_data.vias:
        if v.net_id != net_id or len(v.layers or ()) < 2:
            continue
        # The via's copper by its TYPE (found reviewing #1268): every layer
        # for a through via whatever its pair, the run between the ends for a
        # typed blind/micro one.
        from geometry_utils import via_copper_layers, via_end_layers
        spanned = (via_copper_layers(v, copper_layers) if copper_layers
                   else list(via_end_layers(v)))
        radius = max((getattr(v, 'size', 0) or 0) / 2, tolerance)
        # #1969: a track point `hw` wide joins where its copper reaches the
        # via's, the reach check_connected and a pad's join (above) use --
        # not only where its centreline is inside the via's radius
        discs.append((v.x, v.y, radius, spanned,
                      lambda x, y, hw=0.0, _v=v, _r=radius: math.hypot(
                          x - _v.x, y - _v.y) <= _r + max(hw - 1e-6, tolerance),
                      'via', v))
    for pad in pads:
        pad_layers = [l for l in expand_pad_layers(pad.layers, copper_layers)]
        radius = max(pad.size_x, pad.size_y) / 2
        discs.append((pad.global_x, pad.global_y, radius, pad_layers,
                      lambda x, y, hw=0.0, _p=pad: _track_reaches_pad_at(
                          _p, x, y, hw, tolerance),
                      'pad', pad))

    # #1629: two of `pads` whose copper touches on a shared copper layer are
    # one terminal (check_connected's _pads_join) -- a module's two
    # overlapping same-number pads, a pad stacked on another.
    pad_pad_contacts = []          # (pad, pad, [shared layers])
    _pad_discs = [d for d in discs if d[5] == 'pad']
    if len(_pad_discs) > 1:
        from check_connected import _pads_join
        for i, (ax, ay, ar, alayers, _ah, _ak, pa) in enumerate(_pad_discs):
            for (bx, by, br, blayers, _bh, _bk, pb) in _pad_discs[i + 1:]:
                if math.hypot(ax - bx, ay - by) > (math.hypot(pa.size_x, pa.size_y)
                                                   + math.hypot(pb.size_x, pb.size_y)) / 2 + tolerance:
                    continue
                common = [l for l in alayers if l in blayers]
                if common and _pads_join(pa, pb, tolerance):
                    pad_pad_contacts.append((pa, pb, common))
    if through:
        # #1867 with #1629: a passed pad whose copper touches a pad the walk
        # ends on -- directly or through other such pads -- is one terminal
        # with it (a module's overlapping twin of that pad), so it is that
        # end's copper and joins free, as the end pad does
        through = set(through)
        grew = True
        while grew:
            grew = False
            for pa, pb, _common in pad_pad_contacts:
                for passed_pad, other in ((pa, pb), (pb, pa)):
                    if id(passed_pad) in through and id(other) not in through:
                        through.discard(id(passed_pad))
                        grew = True

    # Cut each segment at every T-junction (another segment's endpoint on its
    # interior), at every point where another segment of the layer CROSSES it,
    # and at every disc it passes through, then chain the pieces.
    endpoints_by_layer: Dict[str, List[Tuple[float, float]]] = {}
    for s in segments:
        endpoints_by_layer.setdefault(s.layer, []).extend(
            [(s.start_x, s.start_y), (s.end_x, s.end_y)])
    crossings = _segment_crossings(segments)

    for s in segments:
        length = segment_length(s)
        if length < 1e-9:
            continue
        ux = (s.end_x - s.start_x) / length
        uy = (s.end_y - s.start_y) / length
        cuts = [0.0, length]

        def _project(px: float, py: float, max_perp: float):
            """Along-segment distance where (px, py) meets this segment, or
            None when it is farther off the line than max_perp."""
            t = (px - s.start_x) * ux + (py - s.start_y) * uy
            if t <= tolerance or t >= length - tolerance:
                return None
            perp = abs(-(px - s.start_x) * uy + (py - s.start_y) * ux)
            return t if perp <= max_perp else None

        for (px, py) in endpoints_by_layer.get(s.layer, ()) + crossings.get(id(s), []):
            t = _project(px, py, tolerance)
            if t is not None:
                cuts.append(t)
        for (cx, cy, radius, dlayers, _hit, kind, _obj) in discs:
            if s.layer not in dlayers:
                continue
            # #1969: a track whose copper overlaps a via's is cut at the foot
            # of the via's centre, so the via joins it there
            t = _project(cx, cy, radius + (max((s.width or 0.0) / 2 - 1e-6, tolerance)
                                           if kind == 'via' else tolerance))
            if t is not None:
                cuts.append(t)
            if kind == 'pad' and id(_obj) in through:
                # #1867: a passed pad is cut where the track crosses its
                # outline, as a via is at its edge, so a walk across it is
                # charged from that edge straight to the centre
                cuts.extend(_pad_outline_crossings(s, ux, uy, length, _obj,
                                                   tolerance))
            if kind == 'via':
                # #1583: and where it crosses the via's edge, so a run ending
                # inside the via reaches the centre in a straight line from
                # there -- the copper a via-centre bridge leaves
                # (close_soft_joints), and the line KiCad 10.0.4+ measures
                fx, fy = s.start_x - cx, s.start_y - cy
                b = fx * ux + fy * uy
                disc = b * b - (fx * fx + fy * fy - radius * radius)
                if disc > 0:
                    for t in (-b - math.sqrt(disc), -b + math.sqrt(disc)):
                        if tolerance < t < length - tolerance:
                            cuts.append(t)

        cuts.sort()
        for t1, t2 in zip(cuts, cuts[1:]):
            if t2 - t1 < 1e-9:
                continue
            n1 = key(s.start_x + ux * t1, s.start_y + uy * t1, s.layer)
            n2 = key(s.start_x + ux * t2, s.start_y + uy * t2, s.layer)
            add_edge(n1, n2, t2 - t1, ('track', s, t1, t2))
            for n in (n1, n2):
                half_w[n] = max(half_w.get(n, 0.0), (s.width or 0.0) / 2)

    # Attach each disc: one synthetic node per layer it spans, joined to every
    # segment node inside its copper on that layer -- a pad at no cost, a via
    # at the node's distance from its centre (#1583): KiCad runs a track into
    # a via only through the centre, so a track ending inside the barrel off
    # its centre is charged from where it enters the via's copper (cut above)
    # straight to the centre -- the bridge close_soft_joints lays there -- and
    # a matcher that joined it for free matched the pair to a length KiCad
    # never measures. A via's barrel then
    # links its own per-layer nodes at the stackup between them (so a walk
    # through it is charged the span it walks, once); a plated pad barrel
    # links its layers at no cost.
    def _new_node(x: float, y: float, layer: str) -> int:
        nid = len(_node_xy)
        _node_xy.append((x, y, layer))
        return nid

    # A via-in-pad (#1314): a via whose centre lies in one of `pads` -- the
    # same landing test a track end gets -- joins that pad on every layer
    # both carry. Without it the pad's hubs met only TRACK nodes, so a via
    # centred in an SMD pad whose tracks leave on an inner layer never reached
    # its pad: board_score read imx6ulz's DQ3/DQ7 as "not joined by track
    # copper" and left the whole length group ungraded, though KiCad measured
    # both nets. Since #1629 a via joins a pad its COPPER overlaps
    # (check_connected's via-in-pad rule): a barrel overlapping a pad's edge
    # with its centre outside joins it, as KiCad's connectivity has it.
    via_pad_contacts = []          # (via, pad, [layers both carry])
    via_contact_layers: Dict[int, set] = {}
    for (vx, vy, vr, vlayers, _vh, vkind, via) in discs:
        if vkind != 'via':
            continue
        for (_px, _py, _pr, players, _ph, pkind, pad) in discs:
            if pkind != 'pad' or not _track_reaches_pad_at(
                    pad, vx, vy, (getattr(via, 'size', 0) or 0) / 2, tolerance):
                continue
            common = [l for l in vlayers if l in players]
            if common:
                via_pad_contacts.append((via, pad, common))
                via_contact_layers.setdefault(id(via), set()).update(common)

    track_nodes = list(adjacency.keys())
    pad_nodes: Dict[int, List[int]] = {}
    hubs_by_obj: Dict[int, Dict[str, int]] = {}
    _half_inner = _release_key(length_measure_release()) >= (10, 0, 2)
    _via_height = via_height_in_length(pcb_data)     # #1731
    for (cx, cy, radius, dlayers, hit, kind, obj) in discs:
        layer_nodes: Dict[str, int] = {}
        for layer in dlayers:
            hub = _new_node(cx, cy, layer)
            joined = False
            for node in track_nodes:
                nx, ny, nlayer = _node_xy[node]
                if nlayer != layer:
                    continue
                if kind == 'via':
                    if hit(nx, ny, half_w.get(node, 0.0)):
                        add_edge(hub, node, math.hypot(nx - cx, ny - cy),
                                 ('via_join', obj, node))
                        joined = True
                elif hit(nx, ny, half_w.get(node, 0.0)):
                    add_edge(hub, node, math.hypot(nx - cx, ny - cy)
                             if id(obj) in through else 0.0, ('pad', obj))
                    hub_joins.setdefault(hub, []).append(node)
                    joined = True
            if joined or kind == 'pad' \
                    or layer in via_contact_layers.get(id(obj), ()):
                layer_nodes[layer] = hub

        if kind == 'via':
            # #1623: each step at the stackup between its two layers, as
            # KiCad charges a span (BOARD_STACKUP::GetLayerDistance, from
            # 10.0.2 half of each inner copper layer ending it -- so the steps
            # of a walk sum to its span), not a flat share of the via's whole
            # span; the flat share only where the stackup names a step's
            # layers no more
            steps = [_stackup_height_nm(pcb_data, l1, l2, _half_inner) / _NM_PER_MM
                     if _via_height else 0.0
                     for l1, l2 in zip(dlayers, dlayers[1:])]
            if _via_height and len(dlayers) > 1 and not all(steps):
                span = _stackup_height_nm(pcb_data, dlayers[0], dlayers[-1],
                                          _half_inner) / _NM_PER_MM
                steps = [span / (len(dlayers) - 1)] * len(steps)
            for (l1, l2), step in zip(zip(dlayers, dlayers[1:]), steps):
                if l1 in layer_nodes and l2 in layer_nodes:
                    add_edge(layer_nodes[l1], layer_nodes[l2], step, ('barrel', obj))
                elif l1 in layer_nodes or l2 in layer_nodes:
                    # An intermediate layer with no copper of this net still has
                    # to be walked THROUGH -- keep the chain intact.
                    for l in (l1, l2):
                        layer_nodes.setdefault(l, _new_node(cx, cy, l))
                    add_edge(layer_nodes[l1], layer_nodes[l2], step, ('barrel', obj))
        else:
            hubs = list(layer_nodes.values())
            if pad_is_plated_through(obj) and len(hubs) > 1:
                for other in hubs[1:]:
                    add_edge(hubs[0], other, 0.0, ('pad_pad',))
            pad_nodes[id(obj)] = hubs
        hubs_by_obj[id(obj)] = layer_nodes

    for via, pad, common in via_pad_contacts:
        vh, ph = hubs_by_obj.get(id(via), {}), hubs_by_obj.get(id(pad), {})
        for layer in common:
            if layer in vh and layer in ph:
                add_edge(vh[layer], ph[layer],
                         math.hypot(via.x - pad.global_x, via.y - pad.global_y)
                         if id(pad) in through else 0.0, ('via_pad', via))
    for pa, pb, common in pad_pad_contacts:
        ha, hb = hubs_by_obj.get(id(pa), {}), hubs_by_obj.get(id(pb), {})
        for layer in common:
            if layer in ha and layer in hb:
                add_edge(ha[layer], hb[layer],
                         math.hypot(pa.global_x - pb.global_x,
                                    pa.global_y - pb.global_y)
                         if id(pa) in through or id(pb) in through else 0.0,
                         ('pad_pad',))

    if detail is not None:
        detail.update(edges=edge_infos, node_xy=_node_xy, hub_joins=hub_joins,
                      half_w=half_w)
    return adjacency, pad_nodes




# resolves the listed nets to their class, 3 and 4 leave them Default (the key
# is no longer read), and a file with no ``meta`` loads no net_settings at all.
KICAD6_MEMBERS_MAX_SCHEMA = 2


def project_class_membership(net_settings) -> Tuple[Dict[str, List[str]],
                                                      List[Tuple[str, str]]]:
    """Net-class MEMBERSHIP from a .kicad_pro ``net_settings`` dict, in every
    form KiCad reads -- the one parser both project readers
    (``list_nets.read_design_rules`` and ``DesignRules.from_project``, so the
    router, the graders, the placer and the GUI's design-rule table) go
    through, so none of them can miss a form the others honour.

    Returns ``(assignments, patterns)``:

    * ``assignments`` -- {net name: [class, ...]} in file order: the explicit
      ``netclass_assignments`` (KiCad 7+; a value is one name or, KiCad 9+, a
      list), then the KiCad-6 ``classes[].nets`` lists when the schema is at
      most ``KICAD6_MEMBERS_MAX_SCHEMA`` (#1304). Those are exact net names:
      KiCad's migration makes each a pattern, and a pattern spelled as a whole
      net name matches that net.
    * ``patterns`` -- [(pattern, class)] from ``netclass_patterns``, file order,
      matched with ``netclass_pattern_matches`` (#2102).
    """
    ns = net_settings if isinstance(net_settings, dict) else {}
    assignments: Dict[str, List[str]] = {}

    def _add(net, cls):
        if not net or not cls:
            return
        lst = assignments.setdefault(str(net), [])
        if cls not in lst:
            lst.append(str(cls))

    na = ns.get('netclass_assignments') or {}
    if isinstance(na, dict):
        for net, cl in na.items():
            for c in (cl if isinstance(cl, list) else [cl]):
                _add(net, c)
    meta = ns.get('meta')
    version = meta.get('version') if isinstance(meta, dict) else None
    if (isinstance(version, int) and not isinstance(version, bool)
            and version <= KICAD6_MEMBERS_MAX_SCHEMA):
        _cls_raw = ns.get('classes')
        for c in (_cls_raw if isinstance(_cls_raw, list) else []):
            if not isinstance(c, dict):
                continue
            members = c.get('nets')
            if isinstance(members, list):
                for net in members:
                    if isinstance(net, str):
                        _add(net, c.get('name') or 'Default')
    patterns: List[Tuple[str, str]] = []
    _pat_raw = ns.get('netclass_patterns')
    for pe in (_pat_raw if isinstance(_pat_raw, list) else []):
        if not isinstance(pe, dict):
            continue
        nc = pe.get('netclass')
        pat = pe.get('pattern', '')
        if isinstance(nc, str) and nc and isinstance(pat, str):
            patterns.append((pat, nc))
    return assignments, patterns


# --------------------------------------------------------------------------
# Matching a netclass_patterns entry against a net name (#2102)
# --------------------------------------------------------------------------
#
# KiCad reads every pattern TWO ways and either one puts the net in the
# class (an EDA_COMBINED_MATCHER asked whether it matches at the start of
# the name). Measured on pcbnew 10.0.6, one pattern per project:
#
# * a regular expression, anchored by prepending '^' unless the pattern
#   starts with one and appending '$' unless it ends with one, then matched
#   at the START of the name -- so only the OUTER ends of a top-level '|'
#   are anchored: 'DP2|FOREIGN' takes every net starting DP2 plus FOREIGN,
#   'X|_N' takes nothing. Case-sensitive; '\d', lookahead, POSIX bracket
#   terms ('[[:alpha:]]') and inline flags ('(?i)', applying from where they
#   stand) all work, and a pattern that is not a valid expression adds
#   nothing through this reading.
# * a wildcard, anchored at both ends, whose only metacharacters are '*'
#   (any run, '/' included) and '?' (one character); every other character
#   is literal, '[' included, so 'DP[12]_?' matches no net named DP1_N.
#
# fnmatch read neither: '[...]' as a set in a wildcard, and a regular
# expression not at all, so the nets behind '/LED_.' routed and graded as
# Default while KiCad held them to their class.

_POSIX_CLASSES = {
    'alnum': 'a-zA-Z0-9', 'alpha': 'a-zA-Z', 'ascii': r'\x00-\x7f',
    'blank': r' \t', 'cntrl': r'\x00-\x1f\x7f', 'digit': '0-9',
    'graph': r'\x21-\x7e', 'lower': 'a-z', 'print': r'\x20-\x7e',
    'punct': r'\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e',
    'space': r' \t\n\r\x0b\x0c', 'upper': 'A-Z', 'word': r'\w',
    'xdigit': '0-9A-Fa-f',
}
# Python's messages for patterns KiCad cannot compile either: such a pattern
# adds nothing through its regular-expression reading in KiCad as here, and
# is usually a wildcard ('*_N', '(?i)*_n'), so it is not worth a note.
_SHARED_REGEX_ERRORS = ('nothing to repeat', 'multiple repeat',
                        'missing ), unterminated subpattern',
                        'unbalanced parenthesis', 'unterminated character set',
                        'bad character range')
_LEADING_FLAGS = re.compile(r'\(\?[imsx]+\)')
_NETCLASS_PATTERNS: Dict[str, Tuple[Optional['re.Pattern'], 're.Pattern',
                                    Optional[str]]] = {}


def _netclass_regex_body(body: str) -> Tuple[str, Optional[str]]:
    """``body`` (a pattern with its leading flags removed) in Python's
    dialect: POSIX bracket terms spelled out, a literal '[' inside a bracket
    escaped. Returns (text, problem); a problem is a construct KiCad reads
    that this translation does not (a flag group past the start, a negated or
    unknown POSIX term), and the caller then cannot evaluate the reading."""
    out: List[str] = []
    problem = None
    i, n = 0, len(body)
    while i < n:
        c = body[i]
        if c == '\\':
            out.append(body[i:i + 2])
            i += 2
            continue
        if c == '(' and body.startswith('(?', i):
            m = re.match(r'\(\?[a-zA-Z-]+\)', body[i:])
            if m:
                problem = (f"flag group '{m.group(0)}' (only a leading i, m, "
                           f"s or x flag group is read)")
        if c != '[':
            out.append(c)
            i += 1
            continue
        seg = ['[']
        j = i + 1
        if j < n and body[j] == '^':
            seg.append('^')
            j += 1
        if j < n and body[j] == ']':
            seg.append(r'\]')
            j += 1
        while j < n:
            ch = body[j]
            if ch == '\\':
                seg.append(body[j:j + 2])
                j += 2
                continue
            if ch == '[' and body.startswith('[:', j):
                k = body.find(':]', j + 2)
                name = body[j + 2:k] if k > 0 else ''
                if name in _POSIX_CLASSES:
                    seg.append(_POSIX_CLASSES[name])
                    j = k + 2
                    continue
                if k > 0:
                    problem = f"POSIX bracket term '[:{name}:]'"
            if ch == '[':
                seg.append(r'\[')
                j += 1
                continue
            seg.append(ch)
            j += 1
            if ch == ']':
                break
        out.extend(seg)
        i = j
    return ''.join(out), problem


def _compile_netclass_pattern(pattern: str):
    hit = _NETCLASS_PATTERNS.get(pattern)
    if hit is not None:
        return hit
    wildcard = re.compile(''.join(
        '.*' if ch == '*' else '.' if ch == '?' else re.escape(ch)
        for ch in pattern) + r'\Z', re.DOTALL)
    # KiCad's anchoring is decided on the pattern as written; Python wants
    # its leading flags ahead of the '^' KiCad would put in front of them.
    m = re.match(r'(?:%s)+' % _LEADING_FLAGS.pattern, pattern)
    flags, body = (m.group(0), pattern[m.end():]) if m else ('', pattern)
    body, problem = _netclass_regex_body(body)
    text = (flags + ('' if pattern.startswith('^') else '^') + body
            + ('' if pattern.endswith('$') else '$'))
    regex = None
    if problem is None:
        import warnings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                regex = re.compile(text)
        except re.error as e:
            msg = str(getattr(e, 'msg', e))
            if not msg.startswith(_SHARED_REGEX_ERRORS):
                problem = msg
    if problem is not None:
        problem = (f"netclass pattern '{pattern}': its regular-expression "
                   f"reading cannot be evaluated here ({problem}); it is "
                   f"matched as a wildcard only, and KiCad may put more nets "
                   f"in its class")
    hit = (regex, wildcard, problem)
    _NETCLASS_PATTERNS[pattern] = hit
    return hit


def netclass_pattern_matches(pattern: str, name: str) -> bool:
    """Does the .kicad_pro ``netclass_patterns`` entry ``pattern`` put the net
    ``name`` in its class, the way KiCad decides it (see above). The one
    matcher every membership reader uses; compiled patterns are cached."""
    if not pattern or not isinstance(pattern, str):
        return False
    regex, wildcard, _problem = _compile_netclass_pattern(pattern)
    return (wildcard.match(name) is not None
            or (regex is not None and regex.match(name) is not None))


def netclass_pattern_problem(pattern: str) -> Optional[str]:
    """A one-line note when ``pattern`` uses regular-expression syntax KiCad
    reads and this matcher cannot (its wildcard reading still applies), else
    None."""
    if not pattern or not isinstance(pattern, str):
        return None
    return _compile_netclass_pattern(pattern)[2]


_WARNED_NETCLASS_PATTERNS: Set[str] = set()


def warn_netclass_pattern(pattern: str) -> None:
    """Print ``netclass_pattern_problem`` once per pattern per process."""
    note = netclass_pattern_problem(pattern)
    if note and pattern not in _WARNED_NETCLASS_PATTERNS:
        _WARNED_NETCLASS_PATTERNS.add(pattern)
        print(f"WARNING: {note}")


# --------------------------------------------------------------------------
# The resolver



def _net_class_memberships_from_proj(proj, nets: Dict[int, str]) -> Dict[int, Set[str]]:
    """Resolve {net_id: set of net-class names} from an already-parsed `.kicad_pro`
    dict, matching upstream `list_nets.net_class_memberships`: explicit assignments
    normalized to the first non-Default class in file order, unioned with matching
    KiCad regex/wildcard patterns (and schema<=2 `classes[].nets`)."""
    if not isinstance(proj, dict):
        return {}
    raw_assignments, patterns = project_class_membership(proj.get('net_settings'))
    assignments: Dict[str, str] = {}
    for net_name, cls_list in raw_assignments.items():
        nd = [c for c in cls_list if c and c != 'Default']
        assignments[net_name] = nd[0] if nd else (cls_list[0] if cls_list else 'Default')
    for pat, _cname in patterns:
        warn_netclass_pattern(pat)
    out: Dict[int, Set[str]] = {}
    for nid, name in nets.items():
        if not name:
            continue
        cand: Set[str] = set()
        a = assignments.get(name)
        if a:
            cand.add(a)
        for pat, cname in patterns:
            if not pat:
                continue
            if netclass_pattern_matches(pat, name):
                cand.add(cname)
        if cand:
            out[nid] = cand
    return out


def _timing_helpers():
    """Return `(kicad_net_length_parts_nm, kicad_net_via_parts_nm, net_pads_joined, _NM_PER_MM)`
    from `net_queries` if upstream KiCad 10 helpers exist there, else our exact backport."""
    try:
        from net_queries import (
            kicad_net_length_parts_nm as _nq_len,
            kicad_net_via_parts_nm as _nq_via,
            net_pads_joined as _nq_joined,
            _NM_PER_MM as _nq_nm,
        )
        return _nq_len, _nq_via, _nq_joined, _nq_nm
    except ImportError:
        return (
            kicad_net_length_parts_nm,
            kicad_net_via_parts_nm,
            _upstream_net_pads_joined,
            _NM_PER_MM,
        )

#!/usr/bin/env python3
"""KiCad-oracle reconnect pass (#217): satisfy KiCad's own connectivity.

Our raster fill model over-credits (zone-outline union, coarse blocked-cell
stamping), so some gaps KiCad's REAL fill produces are invisible to region
detection: a fill island the model believes is attached (castor +3.3VA at
(45,99)), a pad in a clearance-carved pocket the fill never enters (lumenpnp
U5 GND). Chasing raster fidelity has diminishing returns; KiCad itself is
the authority. This pass runs `kicad-cli pcb drc --refill-zones`, takes each
reported unconnected pair's EXACT endpoints (position + layer), and routes
precisely those missing links with the plane-join router -- repeating until
KiCad reports the processed nets complete or a round makes no progress.

Shells out to kicad-cli (auto-detected; skipped with a note when absent).
Both fronts use it: the CLI runs it on the written file, and the GUI stages
its live board to a temp file (batch_route's stage_board_fn in-run;
gui_utils.run_kicad_oracle_on_live_board post-run) -- kicad-cli's exact fill
needs a real file either way.
"""
import env_knobs
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

from kicad_parser import Segment as _Seg, Via as _Via

KICAD_CLI_CANDIDATES = [
    shutil.which('kicad-cli'),
    '/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli',
    '/usr/lib/kicad/bin/kicad-cli',
]

# Per-round kicad-cli DRC timeout (#420). Was 600s: some boards
# (lily58: keyboard-shaped zones) made kicad-cli's DRC spend 10+ minutes in
# pathological polygon triangulation (SHAPE_POLY_SET::Collide ->
# cacheTriangulation, driven by the silk/copper-clearance providers), burning
# the whole timeout and losing the oracle data. With the fast-connectivity
# project below a normal DRC is seconds, so a genuinely stuck board is caught
# far sooner and its remaining rounds are skipped.
ORACLE_DRC_TIMEOUT = 240

# NO MODULE-GLOBAL TIMEOUT MEMO. There used to be one, `_ORACLE_TIMED_OUT`,
# keyed on a fill-cost signature so it survived a chain's fresh output board
# each step. #713 item 3 retires it, and the reason is worth stating because
# the issue's own reading of the situation was the opposite of the truth.
#
# The issue says a single slow DRC "disables the KiCad oracle for the rest of
# the run". It did not: the memo's ONLY read sat behind `env_knobs.LEGACY_ORACLE`
# (KICAD_LEGACY_ORACLE, default off and set by nothing in this repo), so the
# set was written and never consulted. The live defect was the INVERSE -- the
# 240 s was re-paid on every round of every oracle leg, which is the pathology
# the memo had been added to stop. (repair_planes:2316 records the compound
# form: a repair that cancelled cleanly at 45 s then sat in a KiCad child until
# an external kill.)
#
# A module-global fixes the re-pay at the price of making the result depend on
# RUN HISTORY -- which board happened to be opened first in this process. That
# is precisely what #713 is about, and it is not hypothetical: pcbnew is a
# long-lived process, so in the GUI one slow board would poison every board
# opened afterwards in the same session, and a fill-cost key (rather than a
# path) is exactly what makes that cross-board hit land.
#
# CALL-SCOPED state gets both halves. `oracle_reconnect` creates one set and
# passes it to every `kicad_unconnected` it makes, so a timeout in round 1
# stops rounds 2 and 3 re-paying -- while two runs of the same command on the
# same board still do the same thing, whatever ran before them.


def _fill_cost_key(board_file: str):
    """(zones, pads, footprints, outline-ish) -- stable across a routing chain.

    Falls back to the realpath when the board cannot be read, which restores the
    old behaviour rather than failing closed on a parse error.
    """
    try:
        from kicad_parser import parse_kicad_pcb
        pcb = parse_kicad_pcb(board_file)
        bb = pcb.board_info.board_bounds or (0, 0, 0, 0)
        return ('fill', len(getattr(pcb, 'zones', ()) or ()),
                sum(len(f.pads) for f in pcb.footprints.values()),
                len(pcb.footprints),
                tuple(round(v, 2) for v in bb))
    except Exception:                                          # noqa: BLE001
        return ('path', os.path.realpath(board_file))

# The oracle reads ONLY unconnected_items, which KiCad's connectivity engine
# computes independently of the geometric DRC rule providers. Forcing every
# such provider to "ignore" (#420) skips the expensive silk/copper-clearance
# polygon triangulation while leaving the ratsnest (unconnected_items) intact.
# Zone-fill geometry is unaffected -- only rule SEVERITIES change here, never
# the clearance values or net classes that drive the fill. Empirically this
# took a lily58 oracle DRC from 10+ min to ~6 s with an identical 13-item
# unconnected report.
_IGNORE_SEVERITIES = [
    "clearance", "creepage", "hole_clearance", "edge_clearance",
    "hole_near_hole", "hole_to_hole", "track_width", "annular_width",
    "drill_out_of_range", "via_diameter", "padstack",
    "microvia_drill_out_of_range", "courtyards_overlap", "malformed_courtyard",
    "pth_inside_courtyard", "npth_inside_courtyard", "item_on_disabled_layer",
    "invalid_outline", "duplicate_footprints", "missing_footprint",
    "net_conflict", "unresolved_variable", "assertion_failure",
    "via_dangling", "track_dangling",
    "copper_sliver", "silk_over_copper", "silk_overlap", "silk_edge_clearance",
    "text_height", "text_thickness", "length_out_of_range",
    "skew_out_of_range", "via_count_exceeded", "diff_pair_gap_out_of_range",
    "diff_pair_uncoupled_length_too_long", "footprint_type_mismatch",
    "through_hole_pad_without_hole", "extra_footprint", "solder_mask_bridge",
    "silk_mask_clearance", "starved_thermal", "connection_width",
    "zone_has_empty_net", "lib_footprint_issues", "lib_footprint_mismatch",
    "footprint", "holes_co_located",
]


def find_kicad_cli(warn: bool = True) -> Optional[str]:
    # `warn=False` resolves SILENTLY, for a module that looks kicad-cli up at
    # IMPORT and says the not-found warning itself later -- a CLI whose output
    # must start with its CMD banner (tests/stress/kicad_drc_compare.py).
    #
    # The ENV OVERRIDE GOES FIRST. It used to be checked after the unix
    # candidates, so `KICAD_CLI=/my/build/kicad-cli` was ignored on any machine
    # that also had a packaged one -- an override that the presence of a
    # default silently defeats is not an override.
    env = os.environ.get('KICAD_CLI', '')
    if env and os.path.exists(env):
        return env
    for c in KICAD_CLI_CANDIDATES:
        if c and os.path.exists(c):
            return c
    # Versioned Windows installs (not on PATH; newest wins). Run 5 silently
    # skipped every oracle recheck on Windows because none of the unix
    # candidates exist there. The single hard-coded root missed a 32-bit
    # install, a per-user install, and any non-C: drive -- all of which fail
    # exactly like "no KiCad", i.e. silently, because a missing oracle is
    # indistinguishable from a clean one downstream.
    if sys.platform == 'win32':
        import glob
        roots = [os.environ.get('ProgramFiles', r'C:\Program Files'),
                 os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)'),
                 os.environ.get('ProgramW6432', ''),
                 os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Programs'),
                 r'C:\Program Files']
        hits = []
        for root in roots:
            if not root:
                continue
            hits += glob.glob(os.path.join(root, 'KiCad', '*', 'bin',
                                           'kicad-cli.exe'))
        if hits:
            # Newest KiCad by version-ish directory name, de-duplicated: the
            # roots overlap (ProgramFiles and ProgramW6432 are usually equal).
            def _ver(p):
                try:
                    return tuple(int(x) for x in
                                 os.path.basename(os.path.dirname(
                                     os.path.dirname(p))).split('.'))
                except ValueError:
                    return (0,)
            return sorted(set(hits), key=_ver)[-1]
    if warn:
        _warn_no_kicad_cli()
    return None


_WARNED_NO_CLI = []


def _warn_no_kicad_cli() -> None:
    """Say loudly, ONCE per process, that KiCad is missing.

    KiCad is expected to be present now -- even the cloud image ships it --
    so its absence is an ENVIRONMENT DEFECT, not a supported mode. It is
    worth shouting about because of how it fails: every oracle leg returns
    available=False and becomes a NO-OP rather than degrading, so a run looks
    successful while the finalize audit, the #589 re-audit and the oracle-summary
    check all silently did nothing. A change that acts only through those legs
    then A/Bs as a PERFECT NULL -- the worst result shape, because it reads as
    a measurement (#650). Grades are affected too: check_drc's drc_real falls
    back to raw DRC without kicad-cli.
    """
    if _WARNED_NO_CLI:
        return
    _WARNED_NO_CLI.append(True)
    try:
        from terminal_colors import RED, RESET
    except Exception:
        RED = RESET = ''
    print(f"{RED}WARNING: kicad-cli NOT FOUND. This is not a supported mode "
          f"-- every KiCad-oracle leg becomes a NO-OP (not a degraded pass): "
          f"the plane-finalize audit, the #589 re-audit and the oracle-summary "
          f"check all silently do nothing, and check_drc's drc_real falls "
          f"back to raw DRC. A result measured here can be a perfect null "
          f"that looks like data (#650). Install KiCad, or set KICAD_CLI=/path/"
          f"to/kicad-cli if it lives somewhere non-standard; "
          f"KICAD_RASTER_ORACLE=1 substitutes a weaker KiCad-free link "
          f"source (#648).{RESET}")
    return None


def _fast_connectivity_project(board_file: str):
    """Stage `board_file` in a temp dir beside a .kicad_pro whose DRC rule
    severities are all 'ignore' except unconnected_items (#420), so kicad-cli
    skips the pathological silk/copper-clearance polygon triangulation and
    still reports the ratsnest opens the oracle consumes.

    The staged project preserves the real board's design rules and net
    classes (only severities are flipped), so `--refill-zones` produces the
    same fill geometry -- the connectivity result is identical, just fast.
    When the board has no sibling .kicad_pro yet (mid-chain, before the
    project is written), a minimal ignore-only project is synthesized, which
    matches kicad-cli's own default-rule fill it would have used anyway.

    Returns (staged_board_path, tempdir) on success, or (board_file, None) if
    staging fails (caller runs kicad-cli directly on the original board)."""
    try:
        sibling_pro = os.path.splitext(board_file)[0] + '.kicad_pro'
        proj = {}
        if os.path.exists(sibling_pro):
            with open(sibling_pro, 'r', encoding='utf-8') as f:
                proj = json.load(f)
        ds = proj.setdefault('board', {}).setdefault('design_settings', {})
        sev = dict(ds.get('rule_severities', {}))
        for k in _IGNORE_SEVERITIES:
            sev[k] = 'ignore'
        sev['unconnected_items'] = 'error'
        ds['rule_severities'] = sev
        if 'meta' not in proj:
            proj['meta'] = {'filename': 'oracle.kicad_pro', 'version': 1}

        tmpdir = tempfile.mkdtemp(prefix='oracle_drc_')
        stem = os.path.splitext(os.path.basename(board_file))[0]
        staged_pcb = os.path.join(tmpdir, stem + '.kicad_pcb')
        staged_pro = os.path.join(tmpdir, stem + '.kicad_pro')
        shutil.copyfile(board_file, staged_pcb)
        with open(staged_pro, 'w', encoding='utf-8') as f:
            json.dump(proj, f, indent=2)
        sibling_dru = os.path.splitext(board_file)[0] + '.kicad_dru'
        if os.path.isfile(sibling_dru):
            shutil.copyfile(sibling_dru, os.path.join(tmpdir, stem + '.kicad_dru'))
        return staged_pcb, tmpdir
    except Exception:
        return board_file, None


# Greedy: a net name may itself contain ']' (the old lazy match truncated
# 'BUS[3]' to 'BUS[3' and the link silently vanished). Descriptions carry
# exactly one bracket pair around the net, so greedy is safe.
_NET_RE = re.compile(r'\[(.*)\]')
_LAYER_RE = re.compile(r'\bon ([A-Za-z0-9_.]+\.Cu)\b(?!\s*-)')


def _parse_item(item: dict) -> Optional[Tuple[str, float, float, Optional[str]]]:
    """(net, x, y, layer_or_None) from one DRC unconnected sub-item."""
    desc = item.get('description', '')
    pos = item.get('pos') or {}
    m = _NET_RE.search(desc)
    if m is None or 'x' not in pos:
        return None
    lm = None if ' - ' in desc else _LAYER_RE.search(desc)
    kind = 'zone' if desc.startswith('Zone') else \
        'via' if desc.startswith('Via') else \
        'pad' if 'pad' in desc.lower().split('[')[0] else 'track'
    # Vias span layers ("on F.Cu - B.Cu"); layer None lets the router stamp
    # all layers at a via position.
    return (m.group(1), float(pos['x']), float(pos['y']),
            lm.group(1) if lm else None, kind)


# Content-keyed memo for kicad_unconnected (audit finding): one full
# kicad-cli DRC is seconds, and the re-audit path pays for two identical ones.
_UNCONNECTED_MEMO: Dict[Tuple, Optional[List[Tuple]]] = {}
_UNCONNECTED_MEMO_CAP = 8


def _board_has_copper_pour_zones(board_path: str) -> bool:
    """String-aware, nesting-aware S-expression check returning True iff `board_path`
    contains at least one copper pour `(zone ...)` block (excluding keepout / rule-area
    zones and ignoring quoted text). Used by Issue #33 to fail closed when KiCad 9
    pre-fill fails on a zoned board."""
    try:
        with open(board_path, "r", encoding="utf-8", errors="replace") as fh:
            txt = fh.read()
    except OSError:
        return False
    n = len(txt)

    def _find_close(pos: int) -> int:
        depth = 0
        in_str = False
        esc = False
        i = pos
        while i < n:
            ch = txt[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == '\\':
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        return i + 1
            i += 1
        return n

    def _read_tag(pos: int):
        i = pos + 1
        while i < n and txt[i] in " \t\r\n":
            i += 1
        j = i
        while j < n and txt[j] not in ' \t\r\n()"':
            j += 1
        return txt[i:j], j

    def _zone_is_copper_pour(z_start: int, z_end: int) -> bool:
        # Walk direct S-expr children of `(zone ...)`; ignore quoted text.
        _, j = _read_tag(z_start)
        limit = z_end - 1
        in_s = False
        es = False
        has_copper_layer = False
        has_nonzero_net = False
        while j < limit:
            c = txt[j]
            if in_s:
                if es:
                    es = False
                elif c == '\\':
                    es = True
                elif c == '"':
                    in_s = False
                j += 1
            elif c == '"':
                in_s = True
                j += 1
            elif c == "(":
                ctag, ctag_end = _read_tag(j)
                cend = _find_close(j)
                if ctag == "keepout":
                    return False
                if ctag in ("layer", "layers"):
                    # Check unquoted/quoted atoms inside `(layer ...)` / `(layers ...)`
                    body = txt[ctag_end:cend - 1]
                    if ".Cu" in body:
                        has_copper_layer = True
                elif ctag == "net":
                    body = txt[ctag_end:cend - 1].strip()
                    if body.isdigit() and int(body) > 0:
                        has_nonzero_net = True
                j = cend
            else:
                j += 1
        return has_copper_layer or has_nonzero_net

    # Scan top-level and footprint children (string-aware, matching _strip_non_target_nets_for_drc)
    root = txt.find("(")
    if root < 0:
        return False
    _, scan = _read_tag(root)
    root_end = _find_close(root) - 1

    def _scan_container(start: int, end: int, descend_fp: bool) -> bool:
        i = start
        in_s = False
        es = False
        while i < end:
            ch = txt[i]
            if in_s:
                if es:
                    es = False
                elif ch == '\\':
                    es = True
                elif ch == '"':
                    in_s = False
                i += 1
            elif ch == '"':
                in_s = True
                i += 1
            elif ch == "(":
                tag, tag_end = _read_tag(i)
                blk_end = _find_close(i)
                if tag == "zone":
                    if _zone_is_copper_pour(i, blk_end):
                        return True
                elif descend_fp and tag in ("footprint", "module"):
                    if _scan_container(tag_end, blk_end - 1, False):
                        return True
                i = blk_end
            else:
                i += 1
        return False

    return _scan_container(scan, root_end, True)


def _strip_non_target_nets_for_drc(board_text: str, target_nets: set) -> str:
    """String-aware, nesting-aware S-expression rewriter that clears non-target
    `(net ...)` declarations inside top-level footprint/segment/via/arc/gr_*
    blocks while preserving ALL `(zone ...)` (including nested footprint zones!)
    and `(filled_polygon ...)` blocks verbatim. Used by Issue #28 focused DRC
    recovery when `kicad-cli pcb drc` hits KiCad's 499-item global JSON cap."""
    from kicad_parser import _unescape_kicad_string as _unesc

    n = len(board_text)

    def _find_close(pos: int) -> int:
        depth = 0
        in_str = False
        esc = False
        i = pos
        while i < n:
            ch = board_text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == '\\':
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                    if depth == 0:
                        return i + 1
            i += 1
        return n

    def _read_tag(pos: int) -> Tuple[str, int]:
        # pos points at '('
        i = pos + 1
        while i < n and board_text[i] in ' \t\r\n':
            i += 1
        j = i
        while j < n and board_text[j] not in ' \t\r\n()"':
            j += 1
        return board_text[i:j], j

    def _read_atoms(start: int, end: int) -> List[Tuple[str, bool]]:
        # Parse atoms inside `(net ...)` body (between tag end and closing ')')
        atoms: List[Tuple[str, bool]] = []
        i = start
        while i < end:
            ch = board_text[i]
            if ch in ' \t\r\n':
                i += 1
            elif ch == '"':
                j = i + 1
                esc = False
                while j < end:
                    c = board_text[j]
                    if esc:
                        esc = False
                    elif c == '\\':
                        esc = True
                    elif c == '"':
                        break
                    j += 1
                atoms.append((board_text[i + 1:j], True))
                i = j + 1
            elif ch in '()':
                return []
            else:
                j = i
                while j < end and board_text[j] not in ' \t\r\n()"':
                    j += 1
                atoms.append((board_text[i:j], False))
                i = j
        return atoms

    # Pass 1: find direct children of top-level `(kicad_pcb ...)` and collect net table
    root_pos = board_text.find('(')
    if root_pos < 0:
        return board_text
    _, scan = _read_tag(root_pos)
    root_end = _find_close(root_pos) - 1

    top_children: List[Tuple[str, int, int]] = []
    id_to_name: Dict[int, str] = {}
    i = scan
    in_str = False
    esc = False
    while i < root_end:
        ch = board_text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
        elif ch == '"':
            in_str = True
            i += 1
        elif ch == '(':
            tag, tag_end = _read_tag(i)
            blk_end = _find_close(i)
            top_children.append((tag, i, blk_end))
            if tag == 'net':
                atoms = _read_atoms(tag_end, blk_end - 1)
                if len(atoms) >= 2 and not atoms[0][1] and atoms[0][0].isdigit():
                    nid = int(atoms[0][0])
                    nm = _unesc(atoms[1][0]) if atoms[1][1] else atoms[1][0]
                    id_to_name[nid] = nm
            i = blk_end
        else:
            i += 1

    target_ids = {nid for nid, nm in id_to_name.items() if nm in target_nets}
    _STRIP_TOP_TAGS = frozenset({
        'footprint', 'module', 'segment', 'via', 'arc',
        'gr_line', 'gr_arc', 'gr_rect', 'gr_poly', 'gr_circle',
    })

    def _rewrite_net_node(node_start: int, node_end: int, tag_end: int) -> Optional[str]:
        atoms = _read_atoms(tag_end, node_end - 1)
        if not atoms:
            return None
        if len(atoms) == 1:
            val, is_q = atoms[0]
            if not is_q and val.isdigit():
                nid = int(val)
                if nid == 0 or nid in target_ids:
                    return None
                return '(net 0)'
            nm = _unesc(val) if is_q else val
            if not nm or nm in target_nets:
                return None
            return '(net "")' if is_q else '(net "")'
        # Two-atom form: `(net N "name")` or `(net N bare_name)`
        v0, q0 = atoms[0]
        v1, q1 = atoms[1]
        if not q0 and v0.isdigit():
            nid = int(v0)
            nm = _unesc(v1) if q1 else v1
            if nid == 0 or nid in target_ids or (nm and nm in target_nets):
                return None
            return '(net 0 "")'
        return None

    def _rewrite_block(b_start: int, b_end: int) -> str:
        # Walk direct and nested S-expr children inside [b_start, b_end),
        # skipping quoted strings AND skipping any nested `(zone ...)` verbatim!
        parts: List[str] = []
        last = b_start
        # Advance past outer '(' + tag
        _, j = _read_tag(b_start)
        limit = b_end - 1
        in_s = False
        es = False
        while j < limit:
            c = board_text[j]
            if in_s:
                if es:
                    es = False
                elif c == '\\':
                    es = True
                elif c == '"':
                    in_s = False
                j += 1
            elif c == '"':
                in_s = True
                j += 1
            elif c == '(':
                ctag, ctag_end = _read_tag(j)
                cend = _find_close(j)
                if ctag == 'zone':
                    # Preserve nested footprint zones verbatim (H5)
                    j = cend
                elif ctag == 'net':
                    repl = _rewrite_net_node(j, cend, ctag_end)
                    if repl is not None:
                        parts.append(board_text[last:j])
                        parts.append(repl)
                        last = cend
                    j = cend
                elif ctag in ('pad', 'fp_line', 'fp_arc', 'fp_rect', 'fp_poly', 'fp_circle'):
                    # Descend into pad / footprint graphic children to rewrite their `(net ...)`
                    sub = _rewrite_block(j, cend)
                    if sub != board_text[j:cend]:
                        parts.append(board_text[last:j])
                        parts.append(sub)
                        last = cend
                    j = cend
                else:
                    j = cend
            else:
                j += 1
        if last == b_start:
            return board_text[b_start:b_end]
        parts.append(board_text[last:b_end])
        return ''.join(parts)

    out: List[str] = []
    pos = 0
    for tag, b_start, b_end in top_children:
        if tag not in _STRIP_TOP_TAGS:
            continue
        rewritten = _rewrite_block(b_start, b_end)
        if rewritten != board_text[b_start:b_end]:
            out.append(board_text[pos:b_start])
            out.append(rewritten)
            pos = b_end
    if pos == 0:
        return board_text
    out.append(board_text[pos:])
    return ''.join(out)


def kicad_unconnected(board_file: str, kicad_cli: str,
                      timeout: int = ORACLE_DRC_TIMEOUT,
                      timed_out: Optional[set] = None,
                      target_nets=None) -> Optional[List[Tuple]]:
    """[(net, (x,y,layer|None), (x,y,layer|None)), ...] per kicad-cli DRC
    unconnected item, after a zone refill. None on tool failure.

    Runs against a fast-connectivity staged project (#420) so the DRC skips
    the expensive geometric providers and returns in seconds.

    `timed_out` is a CALLER-OWNED set of fill-cost keys that already blew the
    timeout. Pass one to make a multi-round caller stop re-paying `timeout`
    per round; leave it None (every direct caller does) and each call decides
    for itself. It replaces a module-global that made the answer depend on
    what ran earlier in the same process -- see the note at the top of this
    module. A board named in the set is refused WITHOUT spawning anything.

    MEMOIZED on the board's CONTENT (audit finding): the #589/#659 re-audit
    runs this for its scope-widen and then oracle_reconnect immediately runs
    it again on the same unchanged file -- measured at 5.1s per call on
    daisho, paid twice for one answer. Keyed on the file bytes, so the moment
    the oracle rewrites the board between rounds the memo misses and a fresh
    DRC runs; there is no staleness window. refill_islands memoizes the same
    way for the same reason."""
    # `if timed_out and` -- truthiness, not `is not None`. The deleted
    # cross-call skip was criticised in this very change for evaluating
    # `_fill_cost_key` as its LEFT operand and parsing the whole board for a
    # test that could not matter. `timed_out is not None` is ALWAYS true
    # from oracle_reconnect, so the first draft of the replacement paid that
    # same parse on all three calls -- more of the cost it named, not less.
    # An EMPTY set short-circuits for free.
    if timed_out and _fill_cost_key(board_file) in timed_out:
        print(f"  KiCad-oracle recheck: kicad-cli DRC already timed out on "
              f"this board earlier in THIS call; not re-paying {timeout}s")
        return None
    _memo_key = None
    try:
        _tkey = tuple(sorted(set(target_nets))) if target_nets else None
        with open(board_file, 'rb') as _bf:
            _memo_key = (hashlib.sha1(_bf.read()).hexdigest(),
                         kicad_cli, timeout, _tkey)
        if _memo_key in _UNCONNECTED_MEMO:
            return _UNCONNECTED_MEMO[_memo_key]
    except OSError:
        _memo_key = None
    with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
        out = f.name
    staged, tmpdir = _fast_connectivity_project(board_file)
    t0 = time.monotonic()
    def _cli_has_refill_zones(cli_bin: str) -> bool:
        cache = getattr(_fast_connectivity_project, '_refill_flag_cache', None)
        if cache is None:
            cache = {}
            _fast_connectivity_project._refill_flag_cache = cache
        if cli_bin in cache:
            return cache[cli_bin]
        try:
            hr = subprocess.run([cli_bin, 'pcb', 'drc', '--help'],
                                capture_output=True, text=True, timeout=10)
            ok = '--refill-zones' in ((hr.stdout or '') + (hr.stderr or ''))
        except Exception:
            ok = False
        cache[cli_bin] = ok
        return ok

    _timeout_stage = "kicad-cli DRC"
    try:
        cmd = [kicad_cli, 'pcb', 'drc', staged, '--format', 'json',
               '-o', out, '--severity-all']
        _has_pours = _board_has_copper_pour_zones(staged)
        if _cli_has_refill_zones(kicad_cli):
            cmd.append('--refill-zones')
        else:
            # KiCad 9 kicad-cli rejects --refill-zones (Issue #10): pre-fill
            # the staged copy via pcbnew.ZONE_FILLER with transient signal-crash
            # retries (Issues #23, #33). Never silently run kicad-cli DRC on an
            # unfilled or stale zoned board if ZONE_FILLER did not succeed.
            _timeout_stage = "KiCad 9 pre-fill"
            _prefill_ok = False
            _prefill_why = "kicad python unavailable" if tmpdir else "staging tmpdir unavailable"
            try:
                from kicad_exact_fill import (
                    find_kicad_python,
                    _REFILL_SCRIPT,
                    _run_refill_with_retries,
                )
                kpy = find_kicad_python()
                if kpy and tmpdir:
                    rf_script = os.path.join(tmpdir, '_oracle_refill.py')
                    with open(rf_script, 'w', encoding='utf-8') as _rfh:
                        _rfh.write(_REFILL_SCRIPT)
                    _rf_stem = os.path.splitext(os.path.basename(staged))[0]
                    rf_dst = os.path.join(tmpdir, _rf_stem + '_rf.kicad_pcb')
                    _ok_rf, _rfr, _att_rf = _run_refill_with_retries(
                        kpy, rf_script, staged, rf_dst,
                        os.path.dirname(os.path.abspath(__file__)),
                        tmpdir, _rf_stem, min(timeout, 180), t0,
                    )
                    if _ok_rf and os.path.isfile(rf_dst) and os.path.getsize(rf_dst) > 64:
                        shutil.copyfile(rf_dst, staged)
                        _prefill_ok = True
                        if _att_rf > 1:
                            print(f"  KiCad-oracle recheck: KiCad 9 pre-fill retry "
                                  f"#{_att_rf - 1} succeeded")
                    else:
                        _prefill_why = f"rc={getattr(_rfr, 'returncode', None)} after {_att_rf} attempt(s)"
            except subprocess.TimeoutExpired:
                raise
            except Exception as _pfe:
                _prefill_why = str(_pfe)
            if _has_pours and not _prefill_ok:
                print(f"  KiCad-oracle recheck: WARNING KiCad 9 pre-fill failed "
                      f"({_prefill_why}) on a zoned board; skipping kicad-cli DRC "
                      f"rather than evaluating unfilled/stale zones (#33)")
                return None
            _timeout_stage = "kicad-cli DRC"
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode not in (0, 5):  # 5 = violations exist, still wrote json
            _err_s = (r.stderr or r.stdout or '').strip()[:200]
            if _err_s:
                print(f"  KiCad-oracle recheck: kicad-cli exited rc={r.returncode}: {_err_s}")
            return None
        with open(out) as f:
            data = json.load(f)
        _raw_u = data.get('unconnected_items', [])
        _focused_degraded = False
        if len(_raw_u) >= 499:
            print(f"  KiCad-oracle recheck: WARNING kicad-cli returned {len(_raw_u)} "
                  f"unconnected_items (KiCad's 499-item DRC cap; #28)")
            if target_nets and tmpdir and os.path.isfile(staged):
                _focused_degraded = True
                try:
                    _base_pcb = os.path.basename(staged)
                    _base_stem = os.path.splitext(_base_pcb)[0]
                    def _copy_staged_siblings(dst_dir: str):
                        os.makedirs(dst_dir, exist_ok=True)
                        from copy_board import SIBLING_EXTS as _SIBLING_EXTS
                        for _ext in _SIBLING_EXTS:
                            _sp = os.path.join(tmpdir, _base_stem + _ext)
                            if os.path.isfile(_sp):
                                shutil.copyfile(_sp, os.path.join(dst_dir, _base_stem + _ext))

                    # Re-fill in a same-stem subdir so KiCad loads the staged .kicad_pro/.kicad_dru (H2)
                    _src_focus = staged
                    _refill_ok = True
                    _refill_fail_why = ""
                    _focus_deadline = t0 + max(float(timeout) * 2.0, 180.0)
                    if _cli_has_refill_zones(kicad_cli):
                        _rf_dir = os.path.join(tmpdir, '_focus_refill')
                        _copy_staged_siblings(_rf_dir)
                        _refilled_copy = os.path.join(_rf_dir, _base_pcb)
                        shutil.copyfile(staged, _refilled_copy)
                        _rem_rf = max(15.0, min(float(timeout), _focus_deadline - time.monotonic()))
                        _rf_cmd = [kicad_cli, 'pcb', 'drc', _refilled_copy, '--format', 'json',
                                   '-o', out, '--severity-all', '--refill-zones', '--save-board']
                        _rfs = subprocess.run(_rf_cmd, capture_output=True, text=True, timeout=_rem_rf)
                        if _rfs.returncode in (0, 5) and os.path.isfile(_refilled_copy):
                            if _has_pours:
                                with open(_refilled_copy, 'r', encoding='utf-8', errors='replace') as _chkf:
                                    _has_saved_fills = '(filled_polygon' in _chkf.read()
                                if not _has_saved_fills:
                                    _refill_ok = False
                                    _refill_fail_why = "--save-board produced no filled_polygon on zoned board"
                            if _refill_ok:
                                _src_focus = _refilled_copy
                        else:
                            _refill_ok = False
                            _refill_fail_why = f"--refill-zones --save-board exited rc={_rfs.returncode}"

                    if not _refill_ok:
                        print(f"  KiCad-oracle recheck: focused DRC skipped ({_refill_fail_why}); "
                              f"keeping capped result")
                    else:
                        with open(_src_focus, 'r', encoding='utf-8') as _sfh:
                            _src_focus_txt = _sfh.read()

                        def _u_net(u_obj):
                            _its = u_obj.get('items') or ()
                            if len(_its) < 2:
                                return None
                            _pa = _parse_item(_its[0])
                            _pb = _parse_item(_its[1])
                            if _pa and _pb and _pa[0] == _pb[0]:
                                return _pa[0]
                            return _pa[0] if _pa else (_pb[0] if _pb else None)

                        _MAX_FOCUS_CALLS = 16
                        _focus_calls = [0]

                        def _run_focused_batch(batch_nets: List[str]):
                            """Run focused DRC on `batch_nets`, recursively bisecting
                            when a multi-net batch still hits KiCad's 499-item cap (#28).
                            Enforces hard call budget (_MAX_FOCUS_CALLS) and shared
                            monotonic deadline. Returns `(items_or_None, still_capped)`."""
                            if _focus_calls[0] >= _MAX_FOCUS_CALLS:
                                return None, True
                            _rem = _focus_deadline - time.monotonic()
                            if _rem <= 2.0:
                                return None, True
                            call_id = _focus_calls[0]
                            _focus_calls[0] += 1
                            bset = set(batch_nets)
                            _ftxt = _strip_non_target_nets_for_drc(_src_focus_txt, bset)
                            _fdir = os.path.join(tmpdir, f'_focus_drc_{call_id}')
                            _copy_staged_siblings(_fdir)
                            _fpcb = os.path.join(_fdir, _base_pcb)
                            _fout = os.path.join(_fdir, 'drc.json')
                            with open(_fpcb, 'w', encoding='utf-8') as _dfh:
                                _dfh.write(_ftxt)
                            _fcmd = [kicad_cli, 'pcb', 'drc', _fpcb, '--format', 'json',
                                     '-o', _fout, '--severity-all']
                            _rfoc = subprocess.run(
                                _fcmd, capture_output=True, text=True,
                                timeout=max(5.0, min(float(timeout), _rem)),
                            )
                            if _rfoc.returncode not in (0, 5) or not os.path.isfile(_fout):
                                return None, True
                            with open(_fout) as _f2:
                                _d2 = json.load(_f2)
                            _u_raw = _d2.get('unconnected_items', [])
                            _u_filt = [u for u in _u_raw if _u_net(u) in bset]
                            if len(_u_raw) >= 499:
                                # Only bisect when BOTH children fit within hard cap & deadline
                                if (len(batch_nets) > 1
                                        and _focus_calls[0] + 2 <= _MAX_FOCUS_CALLS
                                        and (_focus_deadline - time.monotonic()) > 5.0):
                                    mid = len(batch_nets) // 2
                                    left_u, left_cap = _run_focused_batch(batch_nets[:mid])
                                    if left_u is not None and _focus_calls[0] < _MAX_FOCUS_CALLS:
                                        right_u, right_cap = _run_focused_batch(batch_nets[mid:])
                                        if right_u is not None:
                                            return left_u + right_u, (left_cap or right_cap)
                                return _u_filt, True
                            return _u_filt, False

                        _tset = set(target_nets)
                        _u2, _still_capped = _run_focused_batch(sorted(_tset))
                        if _u2 is not None:
                            _kept = [u for u in _raw_u if _u_net(u) not in _tset]
                            data = {'unconnected_items': _kept + _u2}
                            _focused_degraded = _still_capped
                            if _still_capped:
                                print(f"  KiCad-oracle recheck: focused target-net DRC recovered "
                                      f"{len(_u2)} unconnected item(s) across {len(_tset)} net(s) "
                                      f"(WARNING: still hit KiCad's 499-item cap on >=1 batch; #28)")
                            else:
                                print(f"  KiCad-oracle recheck: focused target-net DRC recovered "
                                      f"{len(_u2)} uncapped unconnected item(s) across {len(_tset)} net(s)")
                        else:
                            print("  KiCad-oracle recheck: focused target-net DRC failed/exhausted; "
                                  "keeping capped result")
                except Exception as _fe:
                    print(f"  KiCad-oracle recheck: focused DRC fallback skipped ({_fe})")
    except subprocess.TimeoutExpired:
        dt = time.monotonic() - t0
        if timed_out is not None:
            timed_out.add(_fill_cost_key(board_file))
        print(f"  KiCad-oracle recheck: WARNING {_timeout_stage} timed out after "
              f"{dt:.0f}s (>{timeout}s) on {os.path.basename(board_file)}; "
              f"skipping the oracle for this board")
        return None
    except Exception:
        return None
    finally:
        try:
            os.unlink(out)
        except OSError:
            pass
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
    dt = time.monotonic() - t0
    if dt > 60:
        print(f"  KiCad-oracle recheck: WARNING kicad-cli DRC took {dt:.0f}s "
              f"on {os.path.basename(board_file)}")
    links = []
    for u in data.get('unconnected_items', []):
        items = u.get('items', [])
        if len(items) < 2:
            continue
        a = _parse_item(items[0])
        b = _parse_item(items[1])
        if a and b and a[0] == b[0]:
            links.append((a[0], (a[1], a[2], a[3], a[4]),
                          (b[1], b[2], b[3], b[4])))
    if _memo_key is not None and not _focused_degraded:
        if len(_UNCONNECTED_MEMO) >= _UNCONNECTED_MEMO_CAP:
            _UNCONNECTED_MEMO.clear()   # bounded; a chain re-derives cheaply
        _UNCONNECTED_MEMO[_memo_key] = links
    return links


def _net_track_components(pcb_data, net_id):
    """Track+via components of a net, graded with NO zone-fill credit.
    Returns (comp_of_seg: list[root per segment], comp_of_via, segs, vias,
    comp_len: {root: total_mm}).

    The two label lists are ALWAYS parallel to segs/vias -- callers index
    them by enumerate() position (`comp_of_via[j]`), so a short list is an
    IndexError, not a graceful degradation. The no-component paths below
    return `None` per item ("component unknown"), which every caller already
    handles as "fall back to the single reported point". Returning bare []
    crashed the oracle on any net whose copper is vias-only (no segments) --
    usp_obc_v7's Net-(U5-GND), 2 vias + 2 pads, fed entirely by zone fill --
    taking down both exact_clusters() and _cluster_points()'s own via scan.
    """
    from check_connected import check_net_connectivity
    from geometry_utils import UnionFind
    from collections import defaultdict
    segs = [s for s in pcb_data.segments if s.net_id == net_id]
    vias = [v for v in pcb_data.vias if v.net_id == net_id]
    if not segs:
        return [None] * len(segs), [None] * len(vias), segs, vias, {}
    _ntc_cache = getattr(pcb_data, '_oracle_ntc_cache', None)
    _ntc_key = None
    try:
        from grid_router import fast_copper_geom_digest as _fcgd_ntc
        _dig = _fcgd_ntc(segs, vias)
        if _dig is not None:
            _ntc_key = (net_id, _dig)
            if _ntc_cache is not None and _ntc_key in _ntc_cache:
                return _ntc_cache[_ntc_key]
    except Exception:
        pass
    r = check_net_connectivity(net_id, segs, vias, [], [], return_graph=True)
    graph = r.get('graph')
    if not graph:
        return [None] * len(segs), [None] * len(vias), segs, vias, {}
    uf = UnionFind()
    for a, b in graph.get('edges', []):
        uf.union(a, b)
    comp_of_seg = [uf.find(2 * i) for i in range(len(segs))]
    n2 = 2 * len(segs)
    via_ids = graph.get('via_index_repr', {})
    comp_of_via = []
    for j, v in enumerate(vias):
        rep = via_ids.get(j)
        comp_of_via.append(uf.find(rep) if rep is not None else None)
    comp_len = defaultdict(float)
    for i, s in enumerate(segs):
        comp_len[comp_of_seg[i]] += math.hypot(s.end_x - s.start_x,
                                               s.end_y - s.start_y)
    _res = (comp_of_seg, comp_of_via, segs, vias, comp_len)
    if _ntc_key is not None:
        if _ntc_cache is None:
            _ntc_cache = {}
            try:
                pcb_data._oracle_ntc_cache = _ntc_cache
            except (AttributeError, TypeError):
                _ntc_cache = None
        if _ntc_cache is not None:
            if len(_ntc_cache) > 64:
                _ntc_cache.clear()
            _ntc_cache[_ntc_key] = _res
    return _res


def _component_points(segs, vias, comp_of_seg, comp_of_via, root,
                      max_pts: int = 40):
    """Sample (x, y, layer) / (x, y) points across one component.

    Never on a protected sense branch's member copper (#1279): the branch
    is part of the component (it carries the connectivity), but a link that
    attaches to it off the join pad taps the sense trace."""
    pts = []
    for i, s in enumerate(segs):
        if comp_of_seg[i] == root and not getattr(s, 'sense', ''):
            pts.append((s.start_x, s.start_y, s.layer))
            pts.append((s.end_x, s.end_y, s.layer))
    for j, v in enumerate(vias):
        if comp_of_via[j] == root and not getattr(v, 'sense', ''):
            pts.append((v.x, v.y))  # via: all layers
    if len(pts) > max_pts:
        stride = len(pts) // max_pts + 1
        pts = pts[::stride]
    return pts


def _pad_cluster_rung(pcb_data, net_id, x, y, layer, comps, tol):
    """Pad rung of _cluster_points (see its docstring for the motivation).

    Returns (root, pts): a comps root when the containing pad's copper
    reaches tracked copper (weld anywhere on that component), else
    (None, pad-group extent points) when the point sits on a bare pad
    group, else (None, []) when no pad contains the point.
    """
    from check_drc import point_to_pad_distance
    from check_connected import _pads_join
    comp_of_seg, comp_of_via, segs, vias, _ = comps

    def _pad_on_layer(p):
        if p.drill > 0 or '*.Cu' in p.layers:
            return True
        return layer is None or layer in p.layers

    pads = [p for p in pcb_data.pads_by_net.get(net_id, [])
            if p.pad_type != 'np_thru_hole' and _pad_on_layer(p)]
    hit = None
    for p in pads:
        if point_to_pad_distance(x, y, p) <= tol:
            hit = p
            break
    if hit is None:
        return None, []

    def _share_layer(a, b):
        if a.drill > 0 or b.drill > 0:
            return True
        la, lb = set(a.layers), set(b.layers)
        return bool(la & lb) or '*.Cu' in la or '*.Cu' in lb

    # Overlap group: the hit pad plus same-net pads its copper touches
    # (transitive, but these groups are tiny -- dual-pad footprints).
    # Cheap bounding-circle prefilter before the exact test, which is
    # physical as exact_clusters' is (#1157): a sibling 15 um away is
    # another cluster, and a weld on it would not reach this one.
    group, stack, seen = [hit], [hit], {id(hit)}
    while stack:
        base = stack.pop()
        b_r = math.hypot(base.size_x, base.size_y) / 2
        for p in pads:
            if id(p) in seen or not _share_layer(base, p):
                continue
            reach = b_r + math.hypot(p.size_x, p.size_y) / 2 + tol
            if math.hypot(p.global_x - base.global_x,
                          p.global_y - base.global_y) > reach:
                continue
            if _pads_join(base, p, tol):
                seen.add(id(p))
                group.append(p)
                stack.append(p)

    # Does the pad group reach TRACKED copper (a seg endpoint or via barrel
    # on/at the pad)? Then the pad is part of that component and any of its
    # points is a valid attachment.
    for p in group:
        p_r = math.hypot(p.size_x, p.size_y) / 2
        for i, s in enumerate(segs):
            if comp_of_seg[i] is None:
                continue
            if p.drill <= 0 and '*.Cu' not in p.layers \
                    and s.layer not in p.layers:
                continue
            reach = p_r + s.width / 2 + tol
            for ex, ey in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
                if abs(ex - p.global_x) <= reach \
                        and abs(ey - p.global_y) <= reach \
                        and point_to_pad_distance(ex, ey, p) \
                        <= s.width / 2 + tol:
                    return comp_of_seg[i], []
        for j, v in enumerate(vias):
            if comp_of_via[j] is None:
                continue
            if point_to_pad_distance(v.x, v.y, p) <= v.size / 2 + tol:
                return comp_of_via[j], []

    # Bare pad group (no tracked copper): its centers stand in for its
    # copper extent -- still better than the single reported nib. A sense
    # pad is never one of them (#1279, as in _component_points).
    pts = []
    for p in group:
        if getattr(p, 'sense', ''):
            continue
        if p.drill > 0 or '*.Cu' in p.layers:
            pts.append((p.global_x, p.global_y))  # spans all layers
        else:
            cu = [l for l in p.layers if l.endswith('.Cu')]
            pl = layer if (layer is not None and layer in p.layers) \
                else (cu[0] if cu else None)
            pts.append((p.global_x, p.global_y, pl) if pl
                       else (p.global_x, p.global_y))
    return None, pts


def _cluster_points(pcb_data, net_id, x, y, layer, comps, tol=0.06):
    """Expand a reported endpoint to its WHOLE copper cluster: any copper
    of the island is an equally good attachment, and the reported nib is
    often the worst (boxed into the very pocket that caused the gap).

    Pad-aware (2026-08-05, dilemma-class boards): a reported endpoint can
    land on a bare PAD with no track/via within tol -- dual-pad footprints
    and via-in-pad twins where KiCad's ratsnest anchors on the pad copper
    itself. The a0907dd exact_clusters pad-union fixed link GENERATION for
    these; this rung fixes weld ATTACHMENT quality: previously such a point
    fell through to the bare single-point fallback (root=None), so the weld
    attached at the worst nib instead of anywhere on the cluster. Pads are
    checked shape-accurately (check_drc.point_to_pad_distance <= tol, the
    same geometry check_connected._pads_copper_touch applies to degenerate
    points). A containing pad resolves to a comps component when it -- or
    an overlapping same-net sibling pad (_pads_join) -- reaches
    tracked copper; a bare pad group instead contributes its pads' centers
    as the copper extent (still root=None: pads carry no comps label).

    Falls back to the single point when nothing contains it (bare fill)."""
    comp_of_seg, comp_of_via, segs, vias, _ = comps
    root = None
    for i, s in enumerate(segs):
        if layer is not None and s.layer != layer:
            continue
        dx, dy = s.end_x - s.start_x, s.end_y - s.start_y
        L2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((x - s.start_x) * dx + (y - s.start_y) * dy) / L2)) if L2 else 0.0
        if math.hypot(x - (s.start_x + t * dx),
                      y - (s.start_y + t * dy)) <= s.width / 2 + tol:
            root = comp_of_seg[i]
            break
    if root is None:
        for j, v in enumerate(vias):
            if math.hypot(x - v.x, y - v.y) <= v.size / 2 + tol:
                root = comp_of_via[j]
                break
    if root is None:
        try:
            root, _pad_pts = _pad_cluster_rung(
                pcb_data, net_id, x, y, layer, comps, tol)
        except Exception:
            root, _pad_pts = None, []
        if root is None and _pad_pts:
            return _pad_pts, None
    if root is None:
        return [(x, y, layer)] if layer else [(x, y)], None
    return (_component_points(segs, vias, comp_of_seg, comp_of_via, root)
            or ([(x, y, layer)] if layer else [(x, y)])), root


def _polygon_index(poly):
    """Exact acceleration structure for point_in_polygon over one polygon.

    NOT an approximation -- it returns the identical boolean for identical
    arithmetic. The even-odd ray cast only ever flips on edges that straddle
    the query's y ((yi > y) != (yj > y)), and the flip count's PARITY is
    order-independent, so restricting the scan to the edges a y-bucket holds
    (plus rejecting y outside [miny, maxy)) changes nothing but the work:

      * a horizontal edge (yi == yj) can never satisfy the straddle test, so
        dropping it is exact;
      * an edge straddles y iff min(yi, yj) <= y < max(yi, yj), so bucketing
        each edge over the buckets its half-open y-span touches (inclusive of
        the end bucket -- conservative, never lossy) keeps every edge that
        could flip;
      * y < miny has no edge with ylo <= y, and y >= maxy has no edge with
        y < yhi, so both are provably zero flips == False.

    The surviving per-edge test below is copied term for term from
    check_connected.point_in_polygon, so it is float-identical, not merely
    close. Deliberately no x-bounds early-out: the "left of the bbox implies
    an even flip count" argument is only true up to rounding of the
    interpolated crossing, and the y index already carries the speedup.
    """
    n = len(poly)
    if n < 3:
        return None
    ys = [p[1] for p in poly]
    miny, maxy = min(ys), max(ys)
    span = maxy - miny
    if span <= 0:
        return None                      # all-horizontal: never inside
    nb = max(16, min(1024, n // 4))
    bh = span / nb
    buckets = [[] for _ in range(nb)]
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        j = i
        if yi == yj:
            continue
        ylo, yhi = (yi, yj) if yi < yj else (yj, yi)
        k0 = int((ylo - miny) / bh)
        k1 = int((yhi - miny) / bh)
        # Clamp BOTH ends into range. ylo < maxy strictly holds for every
        # non-horizontal edge, so k0 == nb is unreachable in real arithmetic
        # -- but it is reachable by rounding when ylo sits an ulp under maxy,
        # and an unclamped k0 would make range(k0, k1 + 1) empty and drop the
        # edge from the index entirely (a silently wrong containment answer).
        k0 = 0 if k0 < 0 else (nb - 1 if k0 >= nb else k0)
        k1 = 0 if k1 < 0 else (nb - 1 if k1 >= nb else k1)
        if k1 < k0:
            k1 = k0
        e = (xi, yi, xj, yj)
        for k in range(k0, k1 + 1):
            buckets[k].append(e)
    return (miny, maxy, bh, buckets)


def _pip_indexed(x, y, idx):
    """point_in_polygon(x, y, poly) through a _polygon_index -- same result."""
    if idx is None:
        return False
    miny, maxy, bh, buckets = idx
    if y < miny or y >= maxy:
        return False
    k = int((y - miny) / bh)
    if k < 0:
        k = 0
    elif k >= len(buckets):
        k = len(buckets) - 1
    inside = False
    for xi, yi, xj, yj in buckets[k]:
        if ((yi > y) != (yj > y)) and \
                (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
    return inside


class _OrderedFrozenCells(frozenset):
    """Immutable frozenset subclass preserving exact BFS set iteration order
    so cached `_trace_real_island` hits are O(1), mutation-safe, and bit-exact
    under `_island_seed_points` striding (Wave 75 Codex H1)."""
    __slots__ = ('_order',)

    def __new__(cls, cells_set):
        obj = super().__new__(cls, cells_set)
        obj._order = tuple(cells_set)
        return obj

    def __iter__(self):
        return iter(self._order)


def _trace_real_island(start, net_id, layer, pcb_data, zone_polys, margin,
                       step=0.25, max_cells=40000, cache=None,
                       order_independent=False, copper_epoch=None):
    """Flood-fill the real copper of one zone island from `start`, staying
    inside `zone_polys` and at least `margin` away from foreign copper
    (vias, same-layer tracks, foreign pads touching `layer`). Returns the
    grid cell set {(gx, gy)} representing the island's actual reachable fill.

    Optional `cache` (a caller-owned dict; invalidated by caller on non-append
    board mutations, cleared at end of round) memoizes polygon indexes,
    incremental spatial buckets of foreign copper (bounded LRU), and previously
    traced components keyed on exact bucket/polygon generations (Wave 75).

    `order_independent=False` (default) preserves bit-exact BFS iteration order
    for callers like `_island_seed_points` that stride `cells`: component reuse
    only hits on the exact same starting `seed` cell, returning an immutable
    `_OrderedFrozenCells` snapshot. `order_independent=True` (used by
    `_snap_zone_anchor`, which only takes `min(cells)` and `len(cells)`) reuses
    any cached uncapped component containing `seed`.

    When `copper_epoch` is provided (trusted caller owning `pcb_data`, e.g.
    `oracle_reconnect`), bucket validation uses O(1) append-only checks gated on
    `copper_epoch` + head/tail identities + pad count. When `copper_epoch` is
    `None` (standalone callers that may mutate `pcb_data` in place), an exact
    foreign-geometry signature guards both spatial buckets and components so
    middle replacements, in-place field edits, and pad/zone edits can never
    return stale results.
    """
    from collections import deque
    from check_drc import point_to_pad_distance

    segs = pcb_data.segments
    vias = pcb_data.vias
    n_segs = len(segs)
    n_vias = len(vias)
    seg_head_id = id(segs[0]) if n_segs else 0
    via_head_id = id(vias[0]) if n_vias else 0

    # Zone-outline indexes: invalidate if polygon list or vertices change.
    if copper_epoch is not None:
        _poly_sig = (
            id(zone_polys),
            tuple((id(p), len(p), p[0], p[-1]) if p else (id(p), 0)
                  for p in zone_polys),
        )
    else:
        _poly_sig = tuple(tuple(p) for p in zone_polys)
    idxs = None
    _pgen = 0
    if cache is not None:
        _got = cache.get(('polys', net_id, layer))
        if _got is not None and _got[0] == _poly_sig:
            idxs = _got[1]
            _pgen = _got[2]
    if idxs is None:
        idxs = [_polygon_index(p) for p in zone_polys]
        if cache is not None:
            _pgen = cache.get('_pgen', 0) + 1
            cache['_pgen'] = _pgen
            cache[('polys', net_id, layer)] = (_poly_sig, idxs, _pgen)

    def _add_span(bkt, x1, y1, x2, y2, reach, obj):
        bx0 = int((x1 if x1 <= x2 else x2) - reach) - 1
        bx1 = int((x1 if x1 >= x2 else x2) + reach) + 2
        by0 = int((y1 if y1 <= y2 else y2) - reach) - 1
        by1 = int((y1 if y1 >= y2 else y2) + reach) + 2
        _sd = bkt.setdefault
        for bx in range(bx0, bx1):
            for by in range(by0, by1):
                _sd((bx, by), []).append(obj)

    def _insert_via(bkt, v):
        if v.net_id != net_id:
            r = v.size / 2 + margin
            _add_span(bkt, v.x, v.y, v.x, v.y, r, ('c', v.x, v.y, r, r * r))
            return 1
        return 0

    def _insert_seg(bkt, s):
        if s.net_id != net_id and s.layer == layer:
            sx1, sy1, sx2, sy2 = s.start_x, s.start_y, s.end_x, s.end_y
            dx, dy = sx2 - sx1, sy2 - sy1
            l2 = dx * dx + dy * dy
            r = s.width / 2 + margin
            _add_span(bkt, sx1, sy1, sx2, sy2, r,
                      ('s', sx1, sy1, dx, dy, l2, r, r * r))
            return 1
        return 0

    def _evict_comp_for_bgen(_old_bgen):
        if cache is None or _old_bgen is None:
            return
        _bmap = cache.get('_comp_by_bgen')
        if not _bmap:
            return
        _ckeys = _bmap.pop(_old_bgen, None)
        if _ckeys:
            for _ck in _ckeys:
                cache.pop(('comp_seed', _ck), None)
                cache.pop(('comp_any', _ck), None)

    _bkey = ('inc_buckets', net_id, layer, margin)
    _bstate = cache.get(_bkey) if cache is not None else None
    _bgen = 0
    _rebuilt = False

    if copper_epoch is not None:
        _n_pads = sum(len(pl) for pl in pcb_data.pads_by_net.values())
        _can_inc = (
            _bstate is not None
            and _bstate[0] is True  # trusted mode
            and _bstate[1] == copper_epoch
            and _bstate[2] == _n_pads
            and _bstate[3] <= n_segs
            and _bstate[4] <= n_vias
            and (_bstate[3] == 0 or _bstate[5] == seg_head_id)
            and (_bstate[4] == 0 or _bstate[6] == via_head_id)
            and (_bstate[3] == 0 or _bstate[7] == id(segs[_bstate[3] - 1]))
            and (_bstate[4] == 0 or _bstate[8] == id(vias[_bstate[4] - 1]))
        )
        if _can_inc:
            prev_ns = _bstate[3]
            prev_nv = _bstate[4]
            _bgen = _bstate[9]
            buckets = _bstate[10]
            _added_f = 0
            if n_vias > prev_nv:
                for vi in range(prev_nv, n_vias):
                    _added_f += _insert_via(buckets, vias[vi])
            if n_segs > prev_ns:
                for si in range(prev_ns, n_segs):
                    _added_f += _insert_seg(buckets, segs[si])
            if n_segs != prev_ns or n_vias != prev_nv:
                _bstate[3] = n_segs
                _bstate[4] = n_vias
                _bstate[5] = seg_head_id
                _bstate[6] = via_head_id
                _bstate[7] = id(segs[n_segs - 1]) if n_segs else 0
                _bstate[8] = id(vias[n_vias - 1]) if n_vias else 0
                if _added_f:
                    _evict_comp_for_bgen(_bgen)
                    _bgen = cache.get('_bgen', 0) + 1
                    cache['_bgen'] = _bgen
                    _bstate[9] = _bgen
        else:
            _rebuilt = True
            _geo_sig = None
    else:
        # Standalone / untrusted mode: exact foreign-geometry signature so any
        # middle replacement, in-place field edit, or pad edit invalidates.
        _geo_sig = (
            tuple((v.x, v.y, v.size, v.net_id)
                  for v in vias if v.net_id != net_id),
            tuple((s.start_x, s.start_y, s.end_x, s.end_y, s.width, s.layer, s.net_id)
                  for s in segs if s.net_id != net_id and s.layer == layer),
            tuple(
                (p.global_x, p.global_y, p.size_x, p.size_y, p.drill,
                 getattr(p, 'rotation', 0.0), getattr(p, 'shape', ''),
                 p.net_id, tuple(p.layers))
                for pads in pcb_data.pads_by_net.values()
                for p in pads
                if p.net_id != net_id
                and (p.drill > 0 or layer in p.layers or '*.Cu' in p.layers)
            ),
        )
        if _bstate is not None and _bstate[0] is False and _bstate[1] == _geo_sig:
            _bgen = _bstate[2]
            buckets = _bstate[3]
        else:
            _rebuilt = True

    if _rebuilt:
        buckets = {}
        for v in vias:
            _insert_via(buckets, v)
        for s in segs:
            _insert_seg(buckets, s)
        for pads in pcb_data.pads_by_net.values():
            for p in pads:
                if p.net_id == net_id:
                    continue
                if p.drill <= 0 and layer not in p.layers                         and '*.Cu' not in p.layers:
                    continue
                r = max(p.size_x, p.size_y) / 2
                _add_span(buckets, p.global_x, p.global_y, p.global_x, p.global_y,
                          r + margin, ('p', p))
        if cache is not None:
            if _bstate is not None:
                _old_bg = _bstate[9] if _bstate[0] is True else _bstate[2]
                _evict_comp_for_bgen(_old_bg)
            _bgen = cache.get('_bgen', 0) + 1
            cache['_bgen'] = _bgen
            # Bound spatial bucket entries in cache to 4 (LRU) to cap peak RSS (Codex M1).
            _lru = cache.setdefault('_b_lru', [])
            if _bkey in _lru:
                _lru.remove(_bkey)
            while len(_lru) >= 4:
                _ev_key = _lru.pop(0)
                _ev_st = cache.pop(_ev_key, None)
                if _ev_st is not None:
                    _evict_comp_for_bgen(_ev_st[9] if _ev_st[0] is True else _ev_st[2])
            _lru.append(_bkey)
            if copper_epoch is not None:
                cache[_bkey] = [
                    True, copper_epoch, _n_pads,
                    n_segs, n_vias, seg_head_id, via_head_id,
                    id(segs[n_segs - 1]) if n_segs else 0,
                    id(vias[n_vias - 1]) if n_vias else 0,
                    _bgen, buckets,
                ]
            else:
                cache[_bkey] = [False, _geo_sig, _bgen, buckets]
    elif cache is not None:
        _lru = cache.get('_b_lru')
        if _lru is not None and _bkey in _lru and _lru[-1] != _bkey:
            _lru.remove(_bkey)
            _lru.append(_bkey)

    _ckey = (net_id, layer, margin, step, max_cells, _bgen, _pgen)
    _bkt_get = buckets.get
    _hypot = math.hypot
    _pip = _pip_indexed
    _p2p = point_to_pad_distance

    def clear(x, y):
        _in_any = False
        for ix in idxs:
            if (_pip(x, y, ix)
                    and _pip(x + margin, y, ix)
                    and _pip(x - margin, y, ix)
                    and _pip(x, y + margin, ix)
                    and _pip(x, y - margin, ix)):
                _in_any = True
                break
        if not _in_any:
            return False
        cell_objs = _bkt_get((int(x), int(y)))
        if cell_objs:
            for obj in cell_objs:
                kind = obj[0]
                if kind == 'c':
                    _, cx, cy, r, r2 = obj
                    dx = x - cx
                    dy = y - cy
                    if r >= 1e-100:
                        if dx * dx + dy * dy <= r2 * 1.0000001 and _hypot(dx, dy) < r:
                            return False
                    elif _hypot(dx, dy) < r:
                        return False
                elif kind == 's':
                    _, sx1, sy1, dx, dy, l2, r, r2 = obj
                    if l2:
                        t = ((x - sx1) * dx + (y - sy1) * dy) / l2
                        if t < 0.0:
                            t = 0.0
                        elif t > 1.0:
                            t = 1.0
                        ex = x - (sx1 + t * dx)
                        ey = y - (sy1 + t * dy)
                    else:
                        ex = x - sx1
                        ey = y - sy1
                    if r >= 1e-100:
                        if ex * ex + ey * ey <= r2 * 1.0000001 and _hypot(ex, ey) < r:
                            return False
                    elif _hypot(ex, ey) < r:
                        return False
                else:
                    if _p2p(x, y, obj[1]) < margin:
                        return False
        return True

    # The ratsnest anchor often sits at the island EDGE and fails the
    # conservative disc test; spiral to the nearest clear cell within ~1mm.
    g0 = (round(start[0] / step), round(start[1] / step))
    seed = None
    for rr in range(0, 5):
        for dgx in range(-rr, rr + 1):
            for dgy in range(-rr, rr + 1):
                if max(abs(dgx), abs(dgy)) != rr:
                    continue
                gx, gy = g0[0] + dgx, g0[1] + dgy
                if clear(gx * step, gy * step):
                    seed = (gx, gy)
                    break
            if seed:
                break
        if seed:
            break
    if seed is None:
        return set()
    # Exact-seed cache hit: identical predicate + identical start seed =>
    # bit-exact BFS cell set AND exact iteration order (_OrderedFrozenCells).
    if cache is not None:
        _by_seed = cache.get(('comp_seed', _ckey))
        if _by_seed is not None:
            _hit = _by_seed.get(seed)
            if _hit is not None:
                return _hit
        if order_independent:
            for _comp in cache.get(('comp_any', _ckey), ()):
                if seed in _comp:
                    return _comp
    cells = {seed}
    seen = {seed}
    q = deque([seed])
    _cells_add = cells.add
    _seen_add = seen.add
    _q_append = q.append
    _q_popleft = q.popleft
    while q and len(cells) < max_cells:
        gx, gy = _q_popleft()
        for n in ((gx, gy + 1), (gx, gy - 1), (gx + 1, gy), (gx - 1, gy)):
            if n in seen:
                continue
            _seen_add(n)
            if clear(n[0] * step, n[1] * step):
                _cells_add(n)
                _q_append(n)
    if cache is not None:
        _frozen = _OrderedFrozenCells(cells)
        cache.setdefault(('comp_seed', _ckey), {})[seed] = _frozen
        if len(cells) < max_cells:
            cache.setdefault(('comp_any', _ckey), []).append(_frozen)
        cache.setdefault('_comp_by_bgen', {}).setdefault(_bgen, set()).add(_ckey)
        return _frozen
    return cells

def _island_seed_points(cells, step, pcb_data, net_id, layer,
                        routing_layers, start, max_cell_pts=24,
                        track_half=0.0):
    """Seeds across the traced island: every existing via and THT pad on it
    (the best join points -- they already bond the fill), SMD pads and track
    ends on the zone layer, a subsample of the fill itself, and the reported
    point. Multi-source A* then attaches wherever is cheapest.

    Seeds are stamped source/target cells and override the obstacle map's
    NPTH drill keep-out, so bare-fill seeds (and the raw reported point) are
    filtered to the NPTH-to-track fab floor at `track_half` (#390) -- zone
    fill lawfully sits closer to a no-copper hole than track copper may.
    Existing vias/pads/track-ends are kept as-is: they are already copper."""
    from plane_region_connector import _npth_holes, resolve_hole_clearance as _rhc_isp
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE as _NPTH_CLR

    _npth_floor = max(_NPTH_CLR, _rhc_isp(pcb_data, None)) + track_half
    _holes = [
        (hx, hy, hdia / 2.0 + _npth_floor)
        for hx, hy, hdia in _npth_holes(pcb_data)
    ]
    _hypot = math.hypot

    def inside(x, y):
        return (round(x / step), round(y / step)) in cells

    def floor_ok(x, y):
        for hx, hy, lim in _holes:
            dx = x - hx
            if -lim < dx < lim:
                dy = y - hy
                if -lim < dy < lim and _hypot(dx, dy) < lim:
                    return False
        return True

    pts = []
    for v in pcb_data.vias:
        if v.net_id == net_id and inside(v.x, v.y):
            pts.append((v.x, v.y))  # via: all layers
    for p in pcb_data.pads_by_net.get(net_id, []):
        if not inside(p.global_x, p.global_y):
            continue
        if p.drill > 0 or '*.Cu' in p.layers:
            pts.append((p.global_x, p.global_y, routing_layers[0]))
            pts.append((p.global_x, p.global_y, routing_layers[-1]))
        elif layer in p.layers:
            pts.append((p.global_x, p.global_y, layer))
    for s in pcb_data.segments:
        if s.net_id == net_id and s.layer == layer \
                and inside(s.start_x, s.start_y):
            pts.append((s.start_x, s.start_y, layer))
    if not _holes:
        cell_pts = [(gx * step, gy * step, layer) for gx, gy in cells]
    else:
        cell_pts = [(gx * step, gy * step, layer) for gx, gy in cells
                    if floor_ok(gx * step, gy * step)]
    if len(cell_pts) > max_cell_pts:
        stride = len(cell_pts) // max_cell_pts + 1
        cell_pts = cell_pts[::stride]
    pts.extend(cell_pts)
    if not _holes or floor_ok(start[0], start[1]):
        pts.append((start[0], start[1], layer))
    return pts


def _snap_zone_anchor(pcb_data, net_id, x, y, layer, clearance, cache=None,
                      copper_epoch=None):
    """Canonicalize a kicad-reported Zone anchor to a stable point on its
    fill island. kicad-cli's fill/ratsnest anchor coordinates wobble from
    run to run (its zone fill is threaded), and every downstream decision
    keyed on the raw coordinates -- the same-position test, the Zone|Zone
    split, the attempted-retry cap keys, the routed seed sets -- wobbles
    with them, so identical invocations ship different copper. Trace the
    island the anchor lands on and return the lexicographically smallest
    fill cell's center: the same island always yields the same point.

    The trace's margin ladder can succeed at different rungs for different
    anchor positions on the same island (a pocketed anchor needs a finer
    rung than a clear one), which would change the traced cell set -- so
    one refinement pass re-traces from the canonical candidate (open fill,
    coarse rung) to make the result rung-independent. Returns (x, y)
    unchanged when no island is traceable or the trace over-floods.

    `cache` is forwarded to _trace_real_island (see its docstring). Snapping a
    round's anchors is the oracle's single hottest phase -- every anchor
    re-flooded its island from scratch, and a plane net's links overwhelmingly
    share a handful of islands, so the identical flood ran dozens of times
    (storm_tracker: 362 anchors, 155s -> 1.3s).
    """
    if not layer:
        return x, y
    zp = [z.polygon for z in (getattr(pcb_data, 'zones', []) or [])
          if z.net_id == net_id and z.layer == layer
          and getattr(z, 'polygon', None)]
    if not zp:
        return x, y
    _cap = 40000

    def _trace(sx, sy):
        for _m in (max(clearance, 0.2) + 0.1, 0.2, 0.15):
            cells = _trace_real_island((sx, sy), net_id, layer, pcb_data,
                                       zp, _m, max_cells=_cap, cache=cache,
                                       order_independent=True,
                                       copper_epoch=copper_epoch)
            if cells:
                return cells
        return None

    cells = _trace(x, y)
    if not cells or len(cells) >= _cap:
        return x, y
    gx, gy = min(cells)
    cells2 = _trace(gx * 0.25, gy * 0.25)
    if cells2 and len(cells2) < _cap:
        gx, gy = min(cells2)
    return gx * 0.25, gy * 0.25


def _merge_collinear(route_points, keep=frozenset()):
    """Collapse same-layer collinear runs of raw grid steps into single
    long segments, matching how other tracks are written. Points in `keep`
    (via positions) always stay as vertices so every via sits on a segment
    endpoint."""
    if len(route_points) < 3:
        return route_points
    out = [route_points[0]]
    for p in route_points[1:]:
        if len(out) >= 2:
            x1, y1, l1 = out[-2]
            x2, y2, l2 = out[-1]
            x3, y3, l3 = p
            if (round(x2, 3), round(y2, 3)) in keep:
                pass  # via vertex: never merged away
            elif l1 == l2 == l3:
                cross = (x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2)
                dot = (x2 - x1) * (x3 - x2) + (y2 - y1) * (y3 - y2)
                if abs(cross) < 1e-9 and dot >= 0:
                    out[-1] = p
                    continue
        out.append(p)
    return out


def clamp_emitted_width(route_points, extra_conn, used_width, nominal_width,
                        pcb_data, net_id, config, ladder=(0.2, 0.4, 0.8)):
    """The widest width <= `used_width` at which the copper ABOUT TO BE WRITTEN
    (`route_points` plus the same-net weld connectors `extra_conn`) actually
    clears foreign copper, the board edge and NPTH drills. Floors at
    `nominal_width`.

    Issue #495/#496. The oracle's width upgrade validates the route the ladder
    produced, but that is not always the route that ships:

    * A DEGENERATE wide route (fewer than 2 points) has no same-layer legs, and
      wide_route_clear returns True vacuously for a leg-less route -- so the
      upgrade is accepted on an empty check. The caller then re-routes with
      track_margin=0 (geometry sized for the NOMINAL width) and that real path
      inherits the upgraded width. The exact-fill tier re-routes after the
      ladder for the same reason.
    * The weld connectors are synthesized after the ladder and were never
      clearance-checked at all.

    On rp2350_fpga_eensy that shipped 8 GND straps 0.026-0.361mm inside J1's
    0.65mm USB-C mounting hole, emitted at 0.8mm against a map stamped for
    0.0762. Stepping DOWN only ever declines the upgrade -- the nominal width is
    what the route was planned at -- so this can never lose a link that would
    otherwise have shipped.
    """
    if used_width <= nominal_width:
        return used_width
    w = used_width
    while w > nominal_width and not emitted_copper_clear(
            route_points, extra_conn, w, pcb_data, net_id, config):
        lower = [c for c in (nominal_width,) + tuple(ladder) if c < w]
        w = max(lower)
    return w


def widen_link_legs(route_points, used_width, pcb_data, net_id, config,
                    piece_mm=None):
    """An oracle link's legs as ``[(x1, y1, x2, y2, layer, width)]`` (#1169):
    each at the NET's own requested width wherever that copper clears, and at
    ``used_width`` only through the pinch.

    The width ladder above re-routes the WHOLE link at each width and stops at
    the first that does not fit, and the exact-fill tier has no ladder at all,
    so one pinch anywhere shipped the whole strap at the class width
    (complex_hierarchy: GND 74.0 of 92.9 mm under its requested 0.6, all of it
    oracle copper, where 58.6 mm of it fits at 0.6). This is the bulk route's
    piecewise rule (#1033, ``_widen_fitting_pieces``) applied to the copper
    about to be written, judged by the same exact check every oracle width
    decision uses (``wide_route_clear``: foreign copper, board edge, NPTH
    drills): a leg that clears whole ships wide whole; otherwise it is cut
    into ``_WIDEN_PIECE_MM`` pieces and each is judged with its own end caps.
    Both tiers emit through it."""
    from plane_region_connector import wide_route_clear
    from plane_fill_model import _pin_pfm_copper_grid
    from single_ended_routing import _WIDEN_PIECE_MM
    piece = piece_mm or _WIDEN_PIECE_MM
    bec = getattr(config, 'board_edge_clearance', 0.0)
    out = []
    with _pin_pfm_copper_grid(pcb_data):
        for k in range(len(route_points) - 1):
            x1, y1, l1 = route_points[k]
            x2, y2, l2 = route_points[k + 1]
            if l1 != l2 or (abs(x1 - x2) < 1e-9 and abs(y1 - y2) < 1e-9):
                continue
            try:
                want = float(config.get_net_track_width(net_id, l1))
            except Exception:                                   # noqa: BLE001
                want = used_width
            if want <= used_width + 1e-9:
                out.append((x1, y1, x2, y2, l1, used_width))
                continue

            def _ok(a, b, _l=l1, _w=want):
                if not wide_route_clear([(a[0], a[1], _l), (b[0], b[1], _l)], _w,
                                        pcb_data, net_id, config,
                                        board_edge_clearance=bec):
                    return False
                if _l not in ('F.Cu', 'B.Cu'):
                    from types import SimpleNamespace as _WLL_NS
                    from plane_fragility import find_starved_foreign_thermals_by_route as _wll_st
                    if _wll_st(
                        pcb_data,
                        [_WLL_NS(start_x=a[0], start_y=a[1], end_x=b[0], end_y=b[1],
                                 width=_w, layer=_l, net_id=net_id)],
                        [], {net_id},
                        check_isolated_islands=False,
                    ):
                        return False
                return True
            if _ok((x1, y1), (x2, y2)):
                out.append((x1, y1, x2, y2, l1, want))
                continue
            n = int(math.ceil(math.hypot(x2 - x1, y2 - y1) / piece))
            if n <= 1:
                out.append((x1, y1, x2, y2, l1, used_width))
                continue
            pts = [(x1 + (x2 - x1) * i / n, y1 + (y2 - y1) * i / n) for i in range(n)]
            pts.append((x2, y2))
            flags = [_ok(pts[i], pts[i + 1]) for i in range(n)]
            i = 0
            while i < n:
                j = i
                while j < n and flags[j] == flags[i]:
                    j += 1
                out.append((pts[i][0], pts[i][1], pts[j][0], pts[j][1], l1,
                            want if flags[i] else used_width))
                i = j
    return out


def emitted_copper_clear(route_points, extra_conn, width, pcb_data, net_id,
                         config):
    """True when the copper about to be written -- `route_points` at `width`
    PLUS the same-net weld connectors `extra_conn` -- clears foreign copper,
    the board edge and NPTH drills.

    Split out of clamp_emitted_width so the caller can also ask the question at
    the NOMINAL width, where there is no lower rung left to fall back to.
    """
    from plane_region_connector import wide_route_clear
    from plane_fill_model import _pin_pfm_copper_grid
    bec = getattr(config, 'board_edge_clearance', 0.0)
    with _pin_pfm_copper_grid(pcb_data):
        if not wide_route_clear(route_points, width, pcb_data, net_id, config,
                                board_edge_clearance=bec):
            return False
        for (p1, p2, layer) in (extra_conn or []):
            if not wide_route_clear([(p1[0], p1[1], layer), (p2[0], p2[1], layer)],
                                    width, pcb_data, net_id, config,
                                    board_edge_clearance=bec):
                return False
    return True


def _largest_track_component_points(pcb_data, net_id, max_pts: int = 40):
    """Sample points (x, y, layer) on the net's largest track+via copper
    component, graded WITHOUT any zone-fill credit. The biggest genuine
    copper harness is the best available proxy for 'the main cluster'."""
    from check_connected import check_net_connectivity
    from geometry_utils import UnionFind
    segs = [s for s in pcb_data.segments if s.net_id == net_id]
    vias = [v for v in pcb_data.vias if v.net_id == net_id]
    if not segs:
        return []
    r = check_net_connectivity(net_id, segs, vias, [], [], return_graph=True)
    graph = r.get('graph')
    if not graph:
        return []
    uf = UnionFind()
    for a, b in graph.get('edges', []):
        uf.union(a, b)
    from collections import defaultdict
    comp_len = defaultdict(float)
    comp_segs = defaultdict(list)
    for i, s in enumerate(segs):
        if getattr(s, 'sense', ''):
            continue  # #1279: sense copper connects, it is never a target
        root = uf.find(2 * i)
        comp_len[root] += math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
        comp_segs[root].append(s)
    if not comp_len:
        return []
    best = max(comp_len, key=comp_len.get)
    pts = []
    for s in comp_segs[best]:
        pts.append((s.start_x, s.start_y, s.layer))
        pts.append((s.end_x, s.end_y, s.layer))
    if len(pts) > max_pts:
        stride = len(pts) // max_pts + 1
        pts = pts[::stride]
    return pts


def _via_abuts_graphic(vias_, segs) -> bool:
    """True if any of `vias_` overlaps a same-net GRAPHIC in `segs` (#337 art).

    Graphics do not conduct in our connectivity graph (#513) but ARE copper to
    KiCad, so a barrel touching one is joined to the net through it. Every
    debris deleter has to honour this or it removes a real connection: the
    segment-based guards test `any(seg.graphic)` over the cluster, which is
    vacuous for a cluster that has no segments. No layer test -- a barrel
    spans them.
    """
    art = [g for g in segs if getattr(g, 'graphic', False)]
    if not art:
        return False
    for v in vias_:
        for g in art:
            dx, dy = g.end_x - g.start_x, g.end_y - g.start_y
            L2 = dx * dx + dy * dy
            t = (max(0.0, min(1.0, ((v.x - g.start_x) * dx
                                    + (v.y - g.start_y) * dy) / L2))
                 if L2 else 0.0)
            if math.hypot(v.x - (g.start_x + t * dx),
                          v.y - (g.start_y + t * dy)) \
                    <= v.size / 2.0 + g.width / 2 + 1e-6:
                return True
    return False


def _delete_stranded_link_fragment(pcb_data, net_id, pt_a, pt_b):
    """When either link endpoint sits on a PAD-LESS copper cluster of the
    net (per the authoritative connectivity graph, vias/zone credit
    included), return (segments, vias) of that cluster for deletion; else
    None. A pad-less cluster is invisible to our pads-only "connected"
    verdict and protected as input copper by every cleanup, so KiCad
    demands a link to it forever -- deleting the dead fragment IS the
    resolution (no cluster, no ratsnest demand). Graphics-art components
    are never touched."""
    import math
    from check_connected import check_net_connectivity
    from geometry_utils import UnionFind
    segs = [s for s in pcb_data.segments if s.net_id == net_id]
    vias = [v for v in pcb_data.vias if v.net_id == net_id]
    pads = pcb_data.pads_by_net.get(net_id, [])
    zones = [z for z in (getattr(pcb_data, 'zones', None) or [])
             if z.net_id == net_id]
    # VIA-ONLY copper counts (#659 audit): a failed reroute strips a net's
    # tracks and keeps the barrels, so `not segs` is a live case, not an
    # empty one. Measured on spartan6_4layer step 6, this early return plus
    # the segment-only search below refused ALL 10 of the net's bare orphan
    # vias -- and the caller then falls through to the WELD path and routes
    # copper to dead metal, the outcome #659 exists to stop.
    if not pads or (not segs and not vias):
        return None
    r = check_net_connectivity(net_id, segs, vias, pads, zones,
                               return_graph=True, pcb_data=pcb_data)
    g = r.get('graph')
    if not g:
        return None
    uf = UnionFind()
    for a, b in g.get('edges', []):
        uf.union(a, b)
    pad_roots = {uf.find(rep)
                 for rep in (g.get('pad_index_repr') or {}).values()}
    zone_roots = {uf.find(rep)
                  for rep in (g.get('zone_index_repr') or {}).values()}
    via_reprs = g.get('via_index_repr') or {}

    def _cluster_at(pt):
        px, py = pt
        best, bd = None, 0.35
        for i, s in enumerate(segs):
            dx, dy = s.end_x - s.start_x, s.end_y - s.start_y
            L2 = dx * dx + dy * dy
            t = max(0.0, min(1.0, ((px - s.start_x) * dx
                                   + (py - s.start_y) * dy) / L2)) \
                if L2 else 0.0
            d = math.hypot(px - (s.start_x + t * dx),
                           py - (s.start_y + t * dy))
            if d < bd:
                best, bd = i, d
        if best is not None:
            return uf.find(2 * best)
        # No segment within reach: the endpoint can be a BARE VIA (#659
        # audit). Match the barrel itself, nearest first.
        vbest, vbd = None, None
        for j, v in enumerate(vias):
            rep = via_reprs.get(j)
            if rep is None:
                continue
            d = math.hypot(px - v.x, py - v.y)
            if d <= max(0.35, v.size / 2.0 + 0.05) and (vbd is None or d < vbd):
                vbest, vbd = j, d
        return None if vbest is None else uf.find(via_reprs[vbest])

    for pt in (pt_a, pt_b):
        root = _cluster_at(pt)
        if root is None or root in pad_roots or root in zone_roots:
            continue
        csegs = [s for i, s in enumerate(segs) if uf.find(2 * i) == root]
        if any(getattr(s, 'graphic', False) for s in csegs):
            continue
        # ...and a VIA-ONLY cluster has no csegs at all, so the test above is
        # vacuous for it (#659 audit follow-up). A barrel sitting on same-net
        # ART is joined to it in copper -- KiCad credits the graphic, we do
        # not -- so deleting it breaks a connection that existed. Measured on
        # openstint /A-: 0 unconnected items became 2.
        _cv = [v for j, v in enumerate(vias)
               if via_reprs.get(j) is not None and uf.find(via_reprs[j]) == root]
        if _cv and _via_abuts_graphic(_cv, segs):
            continue
        cvias = [v for j, v in enumerate(vias)
                 if via_reprs.get(j) is not None
                 and uf.find(via_reprs[j]) == root]
        if csegs or cvias:
            return csegs, cvias
    return None


def _seed_edge_clearance(config):
    """The edge keep-out the obstacle map stamps for `config`: its
    board_edge_clearance, else its clearance (obstacle_map's own fallback)."""
    bec = getattr(config, 'board_edge_clearance', 0.0) or 0.0
    return bec if bec > 0 else (getattr(config, 'clearance', 0.0) or 0.0)


def seeds_clear_of_edge(seeds, pcb_data, edge_clearance, track_half):
    """`seeds` ((x, y[, layer]) tuples) without those a strap could not START
    at: within `edge_clearance + track_half` of the board edge (#1168).

    A source/target cell OVERRIDES the static board-edge keep-out in the
    obstacle map (it has to: a seed is where the route must be allowed to
    begin), so a seed inside the band hands the A* a start in copper the
    run's own edge floor forbids. The exact-fill tier's seeds are fill
    interior points, and the fill they come from is refilled against the
    PROJECT's edge rule -- sonde_xilinx declares 0.01 mm, the run pins 0.2,
    and its GND strap ended 0.0275 mm inside the band. Measured against
    every Edge.Cuts ring (outlines and cutouts), else the board bounds."""
    if not seeds or not edge_clearance or edge_clearance <= 0:
        return list(seeds or ())
    need = edge_clearance + track_half - 1e-9
    import numpy as np
    xy = np.asarray([(p[0], p[1]) for p in seeds], dtype=float)
    from check_drc import board_edge_geometry
    rings, _outer, _cuts = board_edge_geometry(pcb_data.board_info)
    if rings:
        import shapely
        from shapely.geometry import LineString, MultiLineString
        lines = MultiLineString([LineString(list(r) + [r[0]]) for r in rings])
        d = shapely.distance(lines, shapely.points(xy))
    else:
        bb = getattr(pcb_data.board_info, 'board_bounds', None)
        if not bb:
            return list(seeds)
        d = np.minimum.reduce([xy[:, 0] - bb[0], bb[2] - xy[:, 0],
                               xy[:, 1] - bb[1], bb[3] - xy[:, 1]])
    return [p for p, dd in zip(seeds, d) if dd >= need]


def _exact_fill_endpoints(pcb_data, net_id, net_name, A, B, exact_map,
                          track_half=0.1, edge_clearance=0.0):
    """Strap endpoints from KiCad's EXACT fill (kicad_exact_fill): the two
    clusters' nearest approach, as (src_seeds, tgt_seeds, pa, pb, layer).

    The approximate island tracer fails on marginal pinches: it walks
    straight through the very gap KiCad's polygon math splits, seeds both
    sides as one island, and the weld bonds an island to itself. Exact
    filled_polygon islands make the split unambiguous: a same-point
    zone|zone link resolves to (its island) vs (every OTHER island + the
    main track cluster); a distinct-endpoint link resolves each end to its
    containing island when one exists. Returns None when exact geometry
    cannot separate two clusters (both ends in one island = the refill
    flicker class; no fill on this net; approach implausibly far), and the
    string 'cross-board' when the two clusters lie on DIFFERENT board
    outlines: on a multi-outline panel Edge.Cuts clips the fill per
    sub-board, the link is board-to-board and no copper can ever join it
    (g474's pad-less Earth pour, len42's per-board GND -- pad-less nets
    never enter the pad-based per-outline grading, so they surface here).
    Without the guard the A* burns its whole budget against the outline
    gap (546k iterations on g474)."""
    import math as _m
    import numpy as np
    from kicad_exact_fill import point_in_poly, sample_poly_edges
    from check_connected import point_in_polygon as _pip
    ax, ay, al, ak = A
    bx, by, bl, bk = B
    _outlines = pcb_data.board_info.board_outlines or []
    _multi = len(_outlines) >= 2

    def _outline_of(x, y):
        if not _multi:
            return None
        for _oi, _o in enumerate(_outlines):
            if _pip(x, y, _o):
                return _oi
        return None

    islands = []
    for (nn, layer), polys in exact_map.items():
        if nn != net_name:
            continue
        for p in polys:
            islands.append((layer, p))
    if not islands:
        return None

    samples_cache = {}

    def _samples(idx):
        if idx not in samples_cache:
            layer, poly = islands[idx]
            samples_cache[idx] = [(x, y, layer)
                                  for x, y in sample_poly_edges(poly)]
        return samples_cache[idx]

    def _containing(x, y, prefer):
        best = None
        for i, (layer, poly) in enumerate(islands):
            if point_in_poly(x, y, poly):
                if layer == prefer:
                    return i
                if best is None:
                    best = i
        if best is not None:
            return best
        # Edge quantization: the ratsnest anchor can sit ON the island
        # boundary; take the island whose edge passes within 1mm, nearest
        # first, preferring the anchor's layer.
        cand = []
        for i, (layer, poly) in enumerate(islands):
            d = min((_m.hypot(px - x, py - y)
                     for px, py, _ in _samples(i)), default=float('inf'))
            if d <= 1.0:
                cand.append((0 if layer == prefer else 1, d, i))
        return min(cand)[2] if cand else None

    same_pt = abs(ax - bx) < 1e-6 and abs(ay - by) < 1e-6

    def _island_outline(idx):
        s = _samples(idx)
        return _outline_of(s[0][0], s[0][1]) if s else None

    # CLUSTER MODE (#648/#666): a coincident zone|zone anchor is an
    # OUTLINE-VERTEX artifact (kicad-cli anchors both ends at each zone
    # outline's first corner), not the gap. Anchor containment then names
    # whichever island's edge passes nearest the artifact -- on the #589
    # champion the 340mm2 main flood at the board corner -- so every strap
    # bonded already-connected copper while the real orphan (a 0.5mm2
    # BGA-ball sliver 30mm away, {island F8, pad U3.B16}) survived six
    # surgical placements. Derive the split from KiCad's own islands plus
    # the copper union-find (exact_clusters) instead: strap the secondary
    # cluster with the SMALLEST gap to the main cluster (weldable first,
    # deterministic; later rounds pick up any remaining orphans).
    a_pts = b_pts = None
    _pref_pair = None
    if same_pt:
        try:
            from kicad_exact_fill import exact_clusters
            _cl = exact_clusters(pcb_data, net_id, islands)
        except Exception:
            _cl = None
        if _cl and len(_cl) >= 2:
            def _tagged(c):
                pts = [(x, y, l, None) for x, y, l in c['points']]
                for ii in c['islands']:
                    pts += [(x, y, l, ii) for x, y, l in _samples(ii)]
                return pts
            from scipy.spatial import cKDTree as _KD
            _main_pts = _tagged(_cl[0])
            _mt = _KD(np.asarray([(p[0], p[1]) for p in _main_pts]))
            _best = None
            for _sc in _cl[1:]:
                _sp = _tagged(_sc)
                if not _sp:
                    continue
                _dq, _ = _mt.query(np.asarray([(p[0], p[1]) for p in _sp]),
                                   k=1)
                _dm = float(np.min(_dq))
                if _best is None or _dm < _best[0]:
                    _best = (_dm, _sp)
            if _best is not None:
                a_pts, b_pts = _best[1], _main_pts
                # LAYER-AWARE pairing: the global nearest approach is often
                # a CROSS-LAYER overlap (distance 0 where the orphan island
                # overlaps another layer's fill) whose only bond is a via --
                # frequently infeasible in the very pocket that stranded the
                # island (#589 champ: In2/In4 tracks fence every via site,
                # while a SAME-LAYER 0.036mm gap two pads over takes a plain
                # 0.2mm track weld). Prefer a same-layer gap within welding
                # range; layer-None points (vias) match any layer.
                _lay_best = None
                _mxy = np.asarray([(p[0], p[1]) for p in b_pts])
                for _L in sorted({p[2] for p in a_pts if p[2]}):
                    _mi = [j for j, p in enumerate(b_pts)
                           if p[2] == _L or p[2] is None]
                    _si = [i for i, p in enumerate(a_pts)
                           if p[2] == _L or p[2] is None]
                    if not _mi or not _si:
                        continue
                    _mt2 = _KD(_mxy[_mi])
                    _sxy = np.asarray([(a_pts[i][0], a_pts[i][1])
                                       for i in _si])
                    _dq2, _jq2 = _mt2.query(_sxy, k=1)
                    _k = int(np.argmin(_dq2))
                    _dm2 = float(_dq2[_k])
                    if _lay_best is None or _dm2 < _lay_best[0]:
                        _lay_best = (_dm2, a_pts[_si[_k]],
                                     b_pts[_mi[int(_jq2[_k])]])
                if _lay_best is not None and _lay_best[0] <= 3.0:
                    _pref_pair = (_lay_best[1], _lay_best[2])

    ia = _containing(ax, ay, al) if a_pts is None else None
    ib = None if (same_pt or a_pts is not None) else _containing(bx, by, bl)
    if a_pts is None and ia is None and ib is None:
        return None
    if not same_pt and ia is not None and ia == ib:
        return None  # both ends inside ONE exact island: flicker class

    # (x, y, layer, origin_island_or_None) point lists per side.
    if a_pts is not None:
        pass  # cluster mode resolved both sides above
    elif same_pt:
        if ia is None:
            return None
        a_pts = [(x, y, l, ia) for x, y, l in _samples(ia)]
        a_out = _island_outline(ia)
        b_pts = []
        _dropped_cross = 0
        for j in range(len(islands)):
            if j == ia:
                continue
            if _multi and _island_outline(j) != a_out:
                _dropped_cross += 1
                continue
            b_pts += [(x, y, l, j) for x, y, l in _samples(j)]
        for x, y, l in _largest_track_component_points(pcb_data, net_id):
            if _multi and _outline_of(x, y) != a_out:
                continue
            b_pts.append((x, y, l, None))
        if not b_pts:
            return 'cross-board' if _dropped_cross else None
    else:
        a_pts = [(x, y, l, ia) for x, y, l in _samples(ia)] \
            if ia is not None else \
            ([(ax, ay, al, None)] if al else [(ax, ay, None, None)])
        b_pts = [(x, y, l, ib) for x, y, l in _samples(ib)] \
            if ib is not None else \
            ([(bx, by, bl, None)] if bl else [(bx, by, None, None)])
        if _multi:
            a_out = _island_outline(ia) if ia is not None \
                else _outline_of(ax, ay)
            b_out = _island_outline(ib) if ib is not None \
                else _outline_of(bx, by)
            if a_out is not None and b_out is not None and a_out != b_out:
                return 'cross-board'
    if not a_pts or not b_pts:
        return None

    aa = np.asarray([(p[0], p[1]) for p in a_pts])
    bb = np.asarray([(p[0], p[1]) for p in b_pts])
    # Nearest approach via KD-tree, not an all-pairs distance matrix (#499).
    # The brute force materialised a (2000 x len(bb)) matrix per chunk: on
    # kbic65 that is aa=3.9k x bb=82k = 317M pairs, 25-90s PER CALL, and the
    # oracle calls it once per missing link (483 of them, mostly for the SAME
    # island pair) -- 99% of that board's 6876s chain. scipy is a declared
    # dependency (requirements.txt) and already used by plane_fill_model.
    #
    # Tie-breaks are resolved explicitly to keep the choice deterministic and
    # identical to the old row-major argmin: smallest aa index among the
    # minimum distances, then smallest bb index among ITS minima.
    if _pref_pair is not None:
        pa, pb = _pref_pair
    else:
        from scipy.spatial import cKDTree
        _d, _j = cKDTree(bb).query(aa, k=1)
        _dmin = float(np.min(_d))
        i_best = int(np.flatnonzero(_d <= _dmin + 1e-12)[0])
        _dj = ((bb - aa[i_best]) ** 2).sum(axis=1)
        j_best = int(np.flatnonzero(_dj <= float(np.min(_dj)) + 1e-18)[0])
        pa, pb = a_pts[i_best], b_pts[j_best]
    if _m.hypot(pb[0] - pa[0], pb[1] - pa[1]) > 60.0:
        return None
    # Cluster mode can pair copper across panel sub-boards (each outline's
    # fill is its own cluster) -- same exemption as the anchor paths.
    if _multi:
        _ao2 = _outline_of(pa[0], pa[1])
        _bo2 = _outline_of(pb[0], pb[1])
        if _ao2 is not None and _bo2 is not None and _ao2 != _bo2:
            return 'cross-board'

    # Seed WINDOW: the pinch corridor, pa..pb expanded 8mm each way. The
    # geometric nearest approach can be walled (uhk: the carving /MOTION
    # track's crossing is only legal 4mm south of the minimum-distance
    # point) -- seeding the islands' full interiors within the window lets
    # the A* pick ANY crossing along the facing boundary, not just the
    # closest one. Interior cells (inset by the strap's half-width) because
    # fill-EDGE points are illegal starts: the edge sits exactly zone
    # clearance from the foreign copper that carved it.
    from kicad_exact_fill import rasterize_interior
    _win = (min(pa[0], pb[0]) - 8.0, min(pa[1], pb[1]) - 8.0,
            max(pa[0], pb[0]) + 8.0, max(pa[1], pb[1]) + 8.0)

    def _side_seeds(pt, pts):
        origin = pt[3]
        if origin is not None:
            layer, poly = islands[origin]
            cells = rasterize_interior(
                poly, _win, 0.25, inset=track_half + 0.05,
                edge_samples=_samples(origin))
            if cells:
                return [(x, y, layer) for x, y in cells][:1500]
            # Sliver island with no interior at track width: edge samples.
            return [(x, y, l) for x, y, l in _samples(origin)
                    if _win[0] <= x <= _win[2]
                    and _win[1] <= y <= _win[3]][:400]
        return [(px, py, pl) if pl else (px, py)
                for px, py, pl, _o in pts
                if _win[0] <= px <= _win[2]
                and _win[1] <= py <= _win[3]][:400]

    # #1168: never a seed the run's own edge floor forbids.
    src = seeds_clear_of_edge(_side_seeds(pa, a_pts), pcb_data,
                              edge_clearance, track_half)
    tgt = seeds_clear_of_edge(_side_seeds(pb, b_pts), pcb_data,
                              edge_clearance, track_half)
    if not src or not tgt:
        return None
    layer = pa[2] if pa[2] else (al or bl)
    # pa/pb carry their own layers (index [2], may be None for via points):
    # the caller's cluster-mode rebind needs BOTH endpoint layers, and every
    # older consumer indexes only [0]/[1].
    return src, tgt, (pa[0], pa[1], pa[2]), (pb[0], pb[1], pb[2]), layer


def _direct_sliver_weld(pcb_data, net_id, ax, ay, bx, by, layer, config,
                        islands_map=None, net_name=None):
    """#648/#666 sub-mm SAME-LAYER weld: a straight track across a fill
    pinch the A* cannot thread (the corridor is off-grid -- the #589
    champion's 0.036mm F.Cu gap sits in a 0.092mm lane between 0.5mm-pitch
    BGA pads). Endpoints are the gap's nearest-approach pair extended one
    track-width INTO each fill (so the weld overlaps both islands), and the
    whole segment is exact-checked against foreign copper with shape-aware
    pad distances (a circumscribed-radius test false-blocks every BGA
    corridor: 0.23mm pads at 0.25mm offset leave 8um of real margin that a
    0.163mm circumradius eats). Returns a kicad_parser.Segment or None.

    Each foreign item is priced at the value check_drc grades the pair at
    (#1137): `config.pair_clearance` for a track (kind 'track': the weld IS a
    track) or a via (met on `layer`), and for a pad the class and the layer
    rule on `layer` (`pad_pair_clearance_before_override`), raised to the
    pad's override as before. An NPTH hole has no net and keeps the flat
    clearance. With no class map and no .kicad_dru rule every term is what
    it was."""
    import math as _m
    from kicad_parser import Segment, pad_is_plated_through
    from geometry_utils import point_to_segment_distance
    from net_queries import expand_pad_layers
    d = _m.hypot(bx - ax, by - ay)
    if d > 1.0:
        return None
    ux, uy = ((bx - ax) / d, (by - ay) / d) if d > 1e-9 else (1.0, 0.0)
    w = config.track_width
    clr = config.clearance
    ext = max(0.05, w)
    x1, y1 = ax - ux * ext, ay - uy * ext
    x2, y2 = bx + ux * ext, by + uy * ext
    # Both extended ends must land on same-net fill (any island on `layer`)
    # or the weld dangles in carved space (measured: an endpoint 0.15mm past
    # a sliver's real edge left the link open with 0 DRC).
    if islands_map is not None and net_name is not None:
        from kicad_exact_fill import point_in_poly
        polys = [p for (nn, ll), ps in islands_map.items()
                 if nn == net_name and ll == layer for p in ps]
        for _px, _py in ((x1, y1), (x2, y2)):
            if not any(point_in_poly(_px, _py, p) for p in polys):
                return None
    cu_layers = pcb_data.board_info.copper_layers

    def _pt_pad_dist(px, py, pad):
        dx, dy = px - pad.global_x, py - pad.global_y
        rot = getattr(pad, 'rect_rotation', 0) or 0
        if rot:
            th = _m.radians(-rot)
            dx, dy = (dx * _m.cos(th) - dy * _m.sin(th),
                      dx * _m.sin(th) + dy * _m.cos(th))
        sx, sy = pad.size_x, pad.size_y
        if pad.shape == 'circle':
            return _m.hypot(dx, dy) - sx / 2.0
        if pad.shape == 'oval' and abs(sx - sy) > 1e-9:
            if sx > sy:
                cx = max(abs(dx) - (sx - sy) / 2.0, 0.0)
                return _m.hypot(cx, dy) - sy / 2.0
            cy = max(abs(dy) - (sy - sx) / 2.0, 0.0)
            return _m.hypot(dx, cy) - sx / 2.0
        ox = max(abs(dx) - sx / 2.0, 0.0)
        oy = max(abs(dy) - sy / 2.0, 0.0)
        return _m.hypot(ox, oy)

    # Dense point sampling of the weld's centerline (segment is <= ~1.2mm);
    # 0.02mm step bounds the sampling error well under the 5um safety pad.
    n = max(2, int(_m.hypot(x2 - x1, y2 - y1) / 0.02) + 1)
    pts = [(x1 + (x2 - x1) * i / (n - 1), y1 + (y2 - y1) * i / (n - 1))
           for i in range(n)]
    reach = w / 2.0 + 0.005
    for s in pcb_data.segments:
        if s.net_id == net_id or s.layer != layer:
            continue
        need = reach + s.width / 2.0 + config.pair_clearance(
            net_id, s.net_id, layer, kind='track')
        for px, py in pts:
            if point_to_segment_distance(px, py, s.start_x, s.start_y,
                                         s.end_x, s.end_y) < need:
                return None
    for v in pcb_data.vias:
        if v.net_id == net_id:
            continue
        need = reach + v.size / 2.0 + config.pair_clearance(
            net_id, v.net_id, layer)
        for px, py in pts:
            if _m.hypot(v.x - px, v.y - py) < need:
                return None
    for fp in pcb_data.footprints.values():
        for pad in fp.pads:
            if pad.net_id == net_id:
                continue
            if pad.pad_type == 'np_thru_hole':
                if pad.drill and pad.drill > 0:
                    need = reach + pad.drill / 2.0 + clr
                    hx = pad.hole_x if pad.hole_x is not None else pad.global_x
                    hy = pad.hole_y if pad.hole_y is not None else pad.global_y
                    for px, py in pts:
                        if _m.hypot(hx - px, hy - py) < need:
                            return None
                continue
            on_layer = pad_is_plated_through(pad) or \
                layer in expand_pad_layers(pad.layers, cu_layers)
            if not on_layer:
                continue
            # the pad's override only RAISES the value here, as it always
            # did: the class and rule term is what #1137 changes
            need = reach + max(
                config.pad_pair_clearance_before_override(pad, net_id,
                                                          layer=layer),
                getattr(pad, 'local_clearance', 0) or 0)
            for px, py in pts:
                if _pt_pad_dist(px, py, pad) < need:
                    return None
    # #1279: the net's own protected sense branch is foreign copper off its
    # join pad; a weld never lands on or crosses it.
    from sense_branch import terminal_sense_dist
    if terminal_sense_dist(pcb_data, net_id, x1, y1, x2, y2, layer, w / 2.0) \
            < reach + config.layer_clearance(layer, config.obstacle_clearance(net_id)):
        return None
    return Segment(start_x=x1, start_y=y1, end_x=x2, end_y=y2,
                   width=w, layer=layer, net_id=net_id)


def _weld_touches_endpoints(segs, vias, x0, y0, x1, y1,
                            tol: float = 1.0) -> bool:
    """#648 sharpening of the #570 guard: the rescue was handed EXACT gap
    endpoints (strict), so its copper must actually REACH both. Copper
    merely inside the corridor box can be an unrelated fragment join -- the
    rescue's own component model credited three In3 debris segments ~2.8mm
    from either endpoint of an F.Cu zone link, three rounds running, while
    KiCad re-reported the identical link. `tol` is deliberately loose (the
    rescue may walk an endpoint to an adjacent legal cell)."""
    def _near(x, y):
        for s in segs:
            from geometry_utils import point_to_segment_distance as _p2s
            if _p2s(x, y, s.start_x, s.start_y, s.end_x, s.end_y) \
                    <= s.width / 2.0 + tol:
                return True
        for v in vias:
            if math.hypot(v.x - x, v.y - y) <= v.size / 2.0 + tol:
                return True
        return False
    return bool(segs or vias) and _near(x0, y0) and _near(x1, y1)


def _copper_in_corridor(segs, vias, x0, y0, x1, y1, pad: float = 3.0) -> bool:
    """#570 guard: True iff every emitted seg/via lies inside the link's
    corridor box (inflated by `pad` mm). An escalated weld whose copper lands
    outside the corridor did not weld THIS link -- it routed something else
    (the ecp5 false-claim class) and must not be credited."""
    bx0, bx1 = min(x0, x1) - pad, max(x0, x1) + pad
    by0, by1 = min(y0, y1) - pad, max(y0, y1) + pad
    for s in segs:
        if not (bx0 <= s.start_x <= bx1 and by0 <= s.start_y <= by1
                and bx0 <= s.end_x <= bx1 and by0 <= s.end_y <= by1):
            return False
    for v in vias:
        if not (bx0 <= v.x <= bx1 and by0 <= v.y <= by1):
            return False
    return True


def _via_drill_radius(via, fallback: float) -> float:
    """Half the drill of an EXISTING via, for the hole-to-hole gates (#754).

    Every via has a hole, so a via whose drill the board does not carry must
    NOT be priced as if it had none: `(v.drill or 0) / 2` made the gate weaker
    for exactly the barrel it could not measure, so a candidate was accepted at
    a separation the fab floor forbids. Fall back on the drill the CALLER is
    working at (`config.via_drill` / the ladder's `used_via_drill`) -- the shape
    the sibling gate 250 lines below already used.

    Guarded as `not d or d <= 0` rather than `or`, so a NEGATIVE drill cannot
    take a different branch in the two gates (#732/#750 shape). A fallback that
    is itself unusable yields 0.0 -- there is nothing left to measure with.
    """
    d = getattr(via, 'drill', None)
    if not d or d <= 0:
        d = fallback
    if not d or d <= 0:
        return 0.0
    return d / 2.0


#: The per-net WIDTH maps a GridRouteConfig keys by net id, which a caller
#: hands the oracle by NAME (#1133): the weld's power-layer discipline
#: (power_net_widths membership) and its width ladder (get_net_track_width).
ORACLE_WIDTH_MAPS = ('power_net_widths', 'net_track_widths', 'net_layer_widths')


def oracle_net_widths_by_name(config, nets, fields=ORACLE_WIDTH_MAPS) -> dict:
    """``config``'s per-net width maps keyed by net NAME, for
    ``oracle_reconnect(net_widths_by_name=...)``: {field: {net name: value}},
    only the non-empty ones. ``nets`` is the run's ``pcb_data.nets``, the id
    space the maps are keyed in (on the GUI, pcbnew's netcodes, which the
    staged save the oracle parses does not keep, #1133)."""
    out = {}
    for f in fields:
        named = {}
        for nid, v in (getattr(config, f, None) or {}).items():
            name = getattr(nets.get(nid), 'name', None)
            if name:
                named[name] = dict(v) if isinstance(v, dict) else v
        if named:
            out[f] = named
    return out


def oracle_net_ids_by_name(nets) -> dict:
    """{net name: net id} of the CALLER's board (``pcb_data.nets``), for
    ``oracle_reconnect(net_ids_by_name=...)``. The no-net name '' is 0."""
    out = {'': 0}
    for nid, net in nets.items():
        name = getattr(net, 'name', None)
        if name:
            out[name] = nid
    return out


def rekey_by_name(by_name, nets) -> dict:
    """A {net name: value} map re-keyed onto ``nets``' own ids
    ({net_id: Net}, a parsed board's ``pcb_data.nets``). Names the board does
    not carry are dropped. The oracle re-parses its board every round, and on
    the GUI path that board is a pcbnew save whose ids need not be the
    caller's (#1137/#1133), so every per-net map crosses into it by name."""
    out = {}
    if not by_name:
        return out
    for nid, net in nets.items():
        name = getattr(net, 'name', None)
        if name and name in by_name:
            out[nid] = by_name[name]
    return out


def _stitch_via_clear(pcb_data, net_id, x, y, config, h2h) -> bool:
    """#649b: may a stitching via of `net_id` (config.via_size /
    config.via_drill, the whole stack) go at (x, y)? False when it comes
    within clearance of a foreign segment, via or pad, or within `h2h`
    hole-to-hole of any drill.

    Each foreign item is priced at the value check_drc grades the pair at
    (#1137): a track meets the via on the track's layer
    (`config.pair_clearance`, kind 'layer'), a via meets it on every layer
    (kind 'stack'), a pad on the copper layers it shares with a through via
    (`pad_pair_clearance_before_override`: class and layer rules; this check
    never read a pad override and still does not). The pad keeps its
    circumscribed radius; hole-to-hole is a different term and stays as it
    was. With no class map and no .kicad_dru rule every clearance term is
    `config.clearance`, as before."""
    from geometry_utils import point_to_segment_distance
    vr = config.via_size / 2.0
    vdr = config.via_drill / 2.0
    for s2 in pcb_data.segments:
        if s2.net_id != net_id and point_to_segment_distance(
                x, y, s2.start_x, s2.start_y, s2.end_x, s2.end_y) < (
                vr + s2.width / 2
                + config.pair_clearance(net_id, s2.net_id, s2.layer)):
            return False
    for v2 in pcb_data.vias:
        d2 = math.hypot(v2.x - x, v2.y - y)
        if d2 < vdr + _via_drill_radius(v2, config.via_drill) + h2h:
            return False
        if v2.net_id != net_id and d2 < (
                vr + v2.size / 2
                + config.pair_clearance(net_id, v2.net_id, kind='stack')):
            return False
    for fp2 in pcb_data.footprints.values():
        for pd2 in fp2.pads:
            d2 = math.hypot(pd2.global_x - x, pd2.global_y - y)
            if pd2.net_id != net_id and d2 < (
                    vr + max(pd2.size_x, pd2.size_y) / 2
                    + config.pad_pair_clearance_before_override(pd2, net_id)):
                return False
            if pd2.drill and pd2.drill > 0 and d2 < vdr + pd2.drill / 2 + h2h:
                return False
    return True


def oracle_via_rungs(config, pcb_data, net_id):
    """The via sizes an oracle link tries, largest first (#1170): its own,
    then the first rung ``fab_tiers.escalation_rungs`` allows when that is
    smaller -- the tier's standard floor under ``fab`` (0.45/0.2, the literal
    this replaces), the board's own declared floor under ``board``, and
    nothing under ``off``, where the link fails and is reported instead of
    shipping a via the policy forbids. One descent rung, as before: deeper
    rungs are the rescue ladder's."""
    out = [(config.via_size, config.via_drill)]
    try:
        from fab_tiers import escalation_rungs
        n = len(getattr(getattr(pcb_data, 'board_info', None),
                        'copper_layers', None) or ()) or 2
        _rf = getattr(config, 'rule_floors', None)
        rungs = escalation_rungs(
            n, extra_floors=_rf(net_id) if callable(_rf) else None)
    except Exception:                                   # noqa: BLE001
        rungs = []
    if rungs:
        vs = round(float(rungs[0]['via_diameter']), 4)
        vd = round(float(rungs[0]['via_drill']), 4)
        if vs < config.via_size - 1e-9:
            out.append((vs, vd))
    return out


def _oracle_seg_key(net_id, layer, x1, y1, x2, y2, width):
    a = (round(float(x1), 5), round(float(y1), 5))
    b = (round(float(x2), 5), round(float(y2), 5))
    lo, hi = (a, b) if a <= b else (b, a)
    return (int(net_id), str(layer), lo, hi, round(float(width), 5))


def _oracle_seg_endpoint_key(net_id, layer, x1, y1, x2, y2):
    """Orientation-invariant 6-decimal endpoint key ignoring width (GitHub #49)."""
    fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
    if not (math.isfinite(fx1) and math.isfinite(fy1)
            and math.isfinite(fx2) and math.isfinite(fy2)):
        return None
    a = (round(fx1, 6), round(fy1, 6))
    b = (round(fx2, 6), round(fy2, 6))
    lo, hi = (a, b) if a <= b else (b, a)
    return (int(net_id), str(layer), lo, hi)


class _OracleSegDedup:
    """Per-round width-ignoring endpoint deduplicator for oracle_reconnect (GitHub #49).

    Prevents emitting coincident same-net/same-layer segments of different widths:
    drops any candidate equal or narrower than an already-present segment at the
    same endpoints, and when a wider candidate supersedes a narrower non-locked
    segment, replaces the earlier new_sexprs entry (or schedules the narrower
    segment for removal from board text). Tracks emitted_seg_ids across flushes
    and rounds so superseding an earlier oracle-emitted segment removes it from
    emitted_segments + board text without reporting it as a removed input segment.
    """

    def __init__(self, existing_segments, emitted_seg_ids=None, emitted_seg_counts=None):
        self._emitted_seg_ids = emitted_seg_ids if emitted_seg_ids is not None else set()
        # Value-keyed (ck, w_round6) counts survive parse_kicad_pcb reparses across rounds (Codex H3)
        self._emitted_seg_counts = emitted_seg_counts if emitted_seg_counts is not None else {}
        self.reset(existing_segments)

    def reset(self, existing_segments):
        from kicad_parser import is_immutable_copper as _is_imm
        self._max_w = {}
        self._existing_unlocked = {}
        self._new_slot = {}  # key -> (sexpr_idx, seg_obj_or_None)
        self.strip_existing = []      # pre-existing input segments to remove & report
        self.strip_temp_only = []     # earlier-round oracle-emitted segments to strip from temp text only
        self._strip_ids = set()
        for _s in existing_segments:
            ck = _oracle_seg_endpoint_key(
                _s.net_id, _s.layer, _s.start_x, _s.start_y, _s.end_x, _s.end_y)
            wf = float(_s.width)
            if ck is None or not math.isfinite(wf):
                continue
            w = round(wf, 6)
            if w > self._max_w.get(ck, -1.0):
                self._max_w[ck] = w
            if not (getattr(_s, 'locked', False) or getattr(_s, 'graphic', False) or _is_imm(_s)):
                self._existing_unlocked.setdefault(ck, []).append((_s, w))

    def try_emit(self, net_id, layer, x1, y1, x2, y2, width, sexpr,
                 new_sexprs, pcb_data=None, emitted_segments=None, seg_obj=None) -> bool:
        ck = _oracle_seg_endpoint_key(net_id, layer, x1, y1, x2, y2)
        wf = float(width)
        if ck is None or not math.isfinite(wf) or wf <= 0.0:
            # Codex M11: never emit non-finite/non-positive segments
            return False
        w = round(wf, 6)
        prev_w = self._max_w.get(ck, -1.0)
        if prev_w >= 0.0 and w <= prev_w + 1e-9:
            return False
        # Strictly wider than any previously seen segment at these endpoints:
        # replace earlier new_sexprs entry in place if present, and schedule any
        # narrower non-locked board segments for removal.
        _mutated_board = False
        if ck in self._new_slot:
            old_idx, old_obj = self._new_slot[ck]
            if 0 <= old_idx < len(new_sexprs):
                new_sexprs[old_idx] = sexpr
            else:
                old_idx = len(new_sexprs)
                new_sexprs.append(sexpr)
            if old_obj is not None:
                self._emitted_seg_ids.discard(id(old_obj))
                _old_vk = (ck, round(float(old_obj.width), 6))
                if self._emitted_seg_counts.get(_old_vk, 0) > 0:
                    self._emitted_seg_counts[_old_vk] -= 1
                if pcb_data is not None:
                    _prev_n = len(pcb_data.segments)
                    pcb_data.segments[:] = [x for x in pcb_data.segments if x is not old_obj]
                    if len(pcb_data.segments) != _prev_n:
                        _mutated_board = True
                if emitted_segments is not None:
                    emitted_segments[:] = [x for x in emitted_segments if x is not old_obj]
            self._new_slot[ck] = (old_idx, seg_obj)
        else:
            slot_idx = len(new_sexprs)
            new_sexprs.append(sexpr)
            self._new_slot[ck] = (slot_idx, seg_obj)
        if seg_obj is not None:
            self._emitted_seg_ids.add(id(seg_obj))
        _new_vk = (ck, w)
        self._emitted_seg_counts[_new_vk] = self._emitted_seg_counts.get(_new_vk, 0) + 1
        if ck in self._existing_unlocked:
            rem_ids = set()
            rem_emitted_ids = set()
            rem_emitted_vkeys = []
            for ex_s, ex_w in self._existing_unlocked[ck]:
                _eid = id(ex_s)
                _evk = (ck, ex_w)
                if ex_w < w - 1e-9 and _eid not in self._strip_ids:
                    self._strip_ids.add(_eid)
                    rem_ids.add(_eid)
                    if _eid in self._emitted_seg_ids:
                        self.strip_temp_only.append(ex_s)
                        self._emitted_seg_ids.discard(_eid)
                        if self._emitted_seg_counts.get(_evk, 0) > 0:
                            self._emitted_seg_counts[_evk] -= 1
                        rem_emitted_ids.add(_eid)
                    elif self._emitted_seg_counts.get(_evk, 0) > 0:
                        # Reparsed segment from an earlier oracle round (Codex H3)
                        self.strip_temp_only.append(ex_s)
                        self._emitted_seg_counts[_evk] -= 1
                        rem_emitted_vkeys.append(_evk)
                    else:
                        self.strip_existing.append(ex_s)
            if rem_ids and pcb_data is not None:
                _prev_n = len(pcb_data.segments)
                pcb_data.segments[:] = [x for x in pcb_data.segments if id(x) not in rem_ids]
                if len(pcb_data.segments) != _prev_n:
                    _mutated_board = True
            if emitted_segments is not None:
                if rem_emitted_ids:
                    emitted_segments[:] = [x for x in emitted_segments if id(x) not in rem_emitted_ids]
                for _rvk in rem_emitted_vkeys:
                    for _ri in range(len(emitted_segments) - 1, -1, -1):
                        _es = emitted_segments[_ri]
                        _eck = _oracle_seg_endpoint_key(
                            _es.net_id, _es.layer, _es.start_x, _es.start_y, _es.end_x, _es.end_y)
                        if (_eck, round(float(_es.width), 6)) == _rvk:
                            emitted_segments.pop(_ri)
                            break
            self._existing_unlocked[ck] = [
                (ex_s, ex_w) for ex_s, ex_w in self._existing_unlocked[ck]
                if id(ex_s) not in rem_ids
            ]
        if _mutated_board and pcb_data is not None:
            pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1
        self._max_w[ck] = w
        return True


def oracle_reconnect(board_file: str, net_names, config,
                     track_via_clearance: float,
                     hole_to_hole_clearance: float,
                     max_rounds: int = 3,
                     max_iterations: int = 1_000_000,
                     verbose: bool = False,
                     progress_callback=None,
                     cancel_check=None,
                     project_from: str = None,
                     net_clearances_by_name: Optional[Dict[str, float]] = None,
                     net_widths_by_name: Optional[Dict[str, dict]] = None,
                     net_ids_by_name: Optional[Dict[str, int]] = None
                     ) -> dict:
    """Route the exact missing links kicad-cli reports for `net_names` on
    `board_file`, in place, until KiCad is satisfied or no progress.

    `net_clearances_by_name` (#1137) is the caller's RESOLVED net-class map
    ({net name: mm}, after its --clearance-ceiling clamp). It travels by NAME
    because this function re-parses `board_file` every round, and on the GUI
    path that file is a pcbnew save whose nets are numbered afresh: an
    id-keyed map would land on other nets. It is re-keyed onto each parse's
    own ids (`rekey_by_name`), so the weld obstacle maps, the escalation and
    the admission checks price every foreign net at its class, and each
    link's routing floor is its own net's class. None or {}: the config's own
    map, i.e. the flat clearance when the caller's config carries none.
    `net_widths_by_name` (#1133) carries the per-net width maps the same way
    ({field: {net name: value}} for the fields in ORACLE_WIDTH_MAPS, built by
    `oracle_net_widths_by_name`); each one given replaces the config's own.
    `net_ids_by_name` ({net name: id} of the CALLER's board,
    `oracle_net_ids_by_name`) is the way back: every object returned in
    new_segments / new_vias / removed_segments / removed_vias then carries
    the caller's net id instead of the id of the parse that made it (an
    object whose net the caller does not have is dropped, never shipped on a
    guessed net). None: the parse's ids, as before.
    The board's .kicad_dru track-to-track rules (#735) are installed on every
    parse too (#1135), read beside `project_from` (else `board_file`) and
    resolved against the parse's own nets, over this call's scope nets.
    `config` is never mutated: the oracle works on a private copy.

    progress_callback(current, total, label) fires per round (0, 0, label:
    the kicad-cli DRC run is indeterminate) and per link (k, N, label) --
    issue #364. cancel_check() returning True aborts between links/rounds.

    Returns {'available': bool, 'rounds': n, 'links_routed': n,
             'links_failed': n, 'remaining': n}.
    """
    oracle_reconnect._last_write_meta = None
    from dataclasses import replace
    from kicad_parser import parse_kicad_pcb, board_uses_name_nets
    from kicad_writer import generate_segment_sexpr, generate_via_sexpr
    from plane_region_connector import (build_base_obstacles,
                                        route_plane_connection_wide)
    from sense_branch import join_link_end

    # CALL-SCOPED timeout memo (#713 item 3). One set per oracle_reconnect,
    # shared by every kicad_unconnected this call makes -- the union demand
    # gate inside the rounds loop, the exact-source fallback, and the final
    # count. A timeout in round 1 therefore stops rounds 2 and 3 re-paying
    # ORACLE_DRC_TIMEOUT, which is the measured pathology; and because it dies
    # with the call, the same command on the same board does the same thing
    # whatever ran before it in this process.
    _timed_out = set()
    kicad_cli = find_kicad_cli()
    # Bail iff NOTHING could serve as a link source. The ladder is
    # exact-fill (pcbnew; tried unless LEGACY_ORACLE) -> kicad-cli -> raster
    # (opt-in), so kicad-cli being absent only matters when it is the ONLY
    # rung left.
    if (kicad_cli is None and env_knobs.LEGACY_ORACLE
            and not env_knobs.RASTER_ORACLE):
        # Only bail when kicad-cli really is the only source we could use
        # (audit finding 7). The DEFAULT source is exact_unconnected ->
        # pcbnew's ZONE_FILLER, which does not need kicad-cli at all, so this
        # early return used to throw away a working leg on any machine whose
        # kicad-cli sits outside the three hard-coded candidates -- a custom
        # build, nix, an AppImage. Measured: with find_kicad_cli patched to
        # None, exact_unconnected still returned 2 links on daisho while
        # oracle_reconnect reported available=False.
        print("  KiCad-oracle recheck: kicad-cli not found and no other "
              "source is enabled, skipping")
        # `reason` (#713 item 3): `available: False` was a bare bool, and the
        # ONE caller that printed anything about it (repair_planes) blamed
        # "kicad-cli not found" for every cause. A verdict the run did not get
        # must say why it did not get it.
        return {'available': False, 'reason': 'no_link_source',
                'why': 'kicad-cli not found and no other source is enabled',
                'rounds': 0, 'links_routed': 0,
                'links_failed': 0, 'remaining': -1}

    # The cross-call skip that used to sit here is gone (#713 item 3). It read
    # a module-global behind `env_knobs.LEGACY_ORACLE`, which nothing sets, so
    # it never fired -- while `_fill_cost_key(board_file)`, its LEFT operand,
    # parsed the whole board on EVERY call to decide a membership test that
    # could not matter. What it was reaching for is now `_timed_out` below:
    # call-scoped, always live, and unable to carry a verdict between boards.
    # Board-setup copper-to-edge rule (#338): the oracle links route through
    # build_base_obstacles, whose edge band comes from config.board_edge_clearance
    # (0.0 default -> track-clearance fallback). Callers that construct a bare
    # GridRouteConfig shipped oracle copper deep inside the board's edge band
    # (rp2350_dev: 30mm of GND strap 0.375mm from a 0.5mm-rule edge). Resolve
    # from the board's sibling .kicad_pro when present (final boards; a temp
    # save without a project reads 0.0 = no-op, and the explicit config value
    # still wins via max). In-band pads stay reachable through the #338 spoke
    # exemption in obstacle_map.add_board_edge_obstacles.
    try:
        from fix_kicad_drc_settings import effective_board_edge_clearance
        _eff_edge = effective_board_edge_clearance(
            board_file, config.board_edge_clearance)
        if _eff_edge > (config.board_edge_clearance or 0.0):
            print(f"  KiCad-oracle recheck: board edge clearance {_eff_edge}mm "
                  f"(project min_copper_edge_clearance)")
            config = replace(config, board_edge_clearance=_eff_edge)
    except Exception:
        pass
    # A private copy (#1137): the class map is re-keyed per round and the
    # routing floor set per link below, and the caller's config must not
    # carry either away. A field-for-field copy, so a board with no map
    # routes exactly as before.
    config = replace(config)
    _ncl_by_name = dict(net_clearances_by_name or {})
    _bad_fields = set(net_widths_by_name or {}) - set(ORACLE_WIDTH_MAPS)
    if _bad_fields:
        raise ValueError(f"net_widths_by_name: unknown field(s) "
                         f"{sorted(_bad_fields)}; expected {ORACLE_WIDTH_MAPS}")
    _w_by_name = {f: dict(m) for f, m in (net_widths_by_name or {}).items()}
    # #1135: the .kicad_dru track-to-track rules. Read from the rules source
    # the caller names (`project_from`: the real project, as the exact-fill
    # refill stages it -- a GUI staged save has no .kicad_dru sibling) and
    # resolved on each parse below, so the map is keyed by THAT board's ids
    # whichever front staged it. No rules file: nothing is installed.
    _track_src = project_from or board_file
    try:
        from kicad_dru import read_board_track_clearances
        _track_live = bool(read_board_track_clearances(_track_src)[0])
    except Exception:                                       # noqa: BLE001
        _track_live = False

    def _install_net_maps(pcb):
        """Install the by-name maps on the board just parsed, by ITS ids."""
        if _ncl_by_name:
            config.net_clearances = rekey_by_name(_ncl_by_name, pcb.nets)
        # #1133: the weld's power-layer discipline and width ladder read
        # these by net id, so they follow the parse too
        for _f, _m in _w_by_name.items():
            setattr(config, _f, rekey_by_name(_m, pcb.nets))
        if _track_live:
            # #1135: effective over this call's scope nets, as batch_route's
            # is over its routed set (raise-only on seg-vs-seg pairs: the
            # weld router's maps, the escalation, the sliver weld)
            from kicad_dru import install_track_clearances
            try:
                install_track_clearances(
                    config, None, _track_src, pcb,
                    routed_net_ids=[nid for nid, n in pcb.nets.items()
                                    if n.name in names])
            except Exception as _te:                        # noqa: BLE001
                # the leg is an earner, never a blocker: route on without
                # the raise rather than lose the whole recheck
                print(f"  KiCad-oracle recheck: .kicad_dru track rules not "
                      f"installed ({_te})")
        # `pad_pair_clearance` resolves a `*.Cu` pad's shared layers over the
        # BOARD's copper list, as check_drc does; the callers' configs record
        # their routed subset (or the default two) when they had no board.
        _cu = list(getattr(pcb.board_info, 'copper_layers', None) or [])
        if _cu:
            config.board_copper_layers = _cu

    names = set(net_names)
    routed = failed = rounds = cross_board = 0
    collapsed_dups = 0  # duplicate work entries dropped (see the round loop)
    remaining = -1
    links = None
    _last_cli_links = None  # Issue #34: latest pure kicad-cli DRC link list on board_file
    # True when we never obtained a trustworthy link list (source failure or
    # cancel): `remaining` may then be a STALE count from a previous round,
    # so remaining_links must report None ("unknown"), never [] ("none").
    _links_unavailable = False
    emitted_segments = []
    _emitted_seg_ids = set()
    _emitted_seg_counts = {}  # parser objects, for callers that apply results
    emitted_vias = []      # to a live board instead of reading the file
    # Stranded-fragment deletions (#508 findings 4+15): copper deleted from
    # pcb_data/the file that a live-board caller (planes_gui) must ALSO
    # delete -- the file strip has no pcbnew equivalent.
    removed_board_segments = []
    removed_board_vias = []
    # #1133: the NET NAME of every returned object, read off the parse that
    # made it (keyed by id(): the objects live in the lists above for the
    # whole call), so `net_ids_by_name` can put it back on the caller's ids.
    _obj_net_names = {}

    def _note_net_names(pcb):
        by_id = {nid: n.name for nid, n in pcb.nets.items()}
        by_id.setdefault(0, '')
        for _o in (emitted_segments + emitted_vias + removed_board_segments
                   + removed_board_vias):
            if id(_o) not in _obj_net_names:
                _obj_net_names[id(_o)] = by_id.get(_o.net_id)
    attempted = {}  # (net, endpoints) -> attempt count (graduated retries)
    # #562 custody: links no copper can ever join (cross-board) stay in
    # `links` and keep counting in `remaining`, so a caller that treats
    # `remaining > 0` as "put these nets in custody" would retry a doomed
    # net on EVERY run -- with rip authority. Record their keys and filter
    # them out of remaining_links.
    exempt_keys = set()

    def _link_key(l):
        """The same (net, rounded endpoints) key `attempted` uses."""
        try:
            _n, (_ax, _ay, _al, _ak), (_bx, _by, _bl, _bk) = l
            return (_n, round(_ax, 2), round(_ay, 2),
                    round(_bx, 2), round(_by, 2))
        except Exception:
            return None
    for rnd in range(max_rounds):
        if cancel_check and cancel_check():
            print("  KiCad-oracle recheck: cancelled")
            _links_unavailable = True
            break
        if progress_callback:
            # Name the link source that actually runs: the default is the
            # deterministic exact-fill refill (#490), not kicad-cli, and a
            # label naming the wrong tool sends anyone profiling a slow run
            # (this leg is the longest in the chain) after the wrong process.
            progress_callback(0, 0,
                              f"KiCad-oracle: finding missing links via "
                              f"{'kicad-cli DRC' if env_knobs.LEGACY_ORACLE else 'KiCad zone refill'} "
                              f"(round {rnd + 1})...")
        links = None
        # DETERMINISTIC link source (#490): kicad-cli DRC's threaded
        # connectivity reported three different link sets on one unchanged
        # board (rp2040); welds chased a different report each round and
        # orangecrab's repair graded 103/65/92 across identical-input runs.
        # pcbnew's ZONE_FILLER is measured-deterministic -- exact_unconnected
        # clusters its fill truth reproducibly and anchors each link at the
        # true nearest approach. KICAD_LEGACY_ORACLE=1 restores kicad-cli.
        _links_from_exact = False
        _cli648_pre = None
        if not env_knobs.LEGACY_ORACLE:
            try:
                from kicad_exact_fill import exact_unconnected
                if env_knobs.ORACLE_UNION and kicad_cli:
                    import concurrent.futures as _cf_ko
                    with _cf_ko.ThreadPoolExecutor(max_workers=2) as _ex_ko:
                        _f_ex = _ex_ko.submit(exact_unconnected, board_file, names, project_from=project_from)
                        _f_cl = _ex_ko.submit(kicad_unconnected, board_file, kicad_cli, timed_out=_timed_out, target_nets=names)
                        links = _f_ex.result()
                        _cli648_pre = _f_cl.result()
                else:
                    links = exact_unconnected(board_file, names,
                                              project_from=project_from)
                _links_from_exact = links is not None
                if links is not None and rnd == 0:
                    print("  KiCad-oracle recheck: deterministic exact-fill "
                          "link source (pcbnew refill)")
            except Exception as _xe:
                print(f"  (exact link source failed: {_xe}; falling back "
                      f"to kicad-cli)")
                links = None
        # SOURCE UNION (#648): kicad-cli DRC is the DEMAND gate, the exact
        # source the deterministic GEOMETRY. Measured divergences, one in
        # each direction: (a) blindness -- the island-derived source saw 6
        # links where kicad-cli saw 66 (7 on GND alone, sub-mm surface
        # gaps), and every unseen link survived a whole repair pass
        # untouched; (b) over-report -- at HEAD the exact clusters split
        # thermal-spoke-bonded pads KiCad grades connected (champ: 4 links
        # on P1.1V/RAM_VDD that KiCad never demanded -> junk welds).
        # Reconciliation per processed net: KiCad demands nothing -> emit
        # nothing; exact has links -> they carry the true-gap geometry,
        # plus any cli link the exact enumeration doesn't cover (both
        # endpoints >=2mm from every exact link -- a bonding disagreement,
        # not a cluster split; coincident zone|zone cli anchors are
        # outline-vertex artifacts and count as covered whenever the net
        # has any exact link); exact has none -> the cli links stand.
        # KICAD_ORACLE_UNION=0 restores the pure exact source for A/B.
        if links is not None and _links_from_exact \
                and env_knobs.ORACLE_UNION:
            _cli648 = (_cli648_pre if _cli648_pre is not None
                       else kicad_unconnected(board_file, kicad_cli,
                                              timed_out=_timed_out,
                                              target_nets=names))
            if _cli648 is not None:
                _last_cli_links = _cli648
                # Out-of-scope links from BOTH sources (#659 audit). The
                # exact source's foreign links were already kept here, but
                # kicad-cli's were not: `_cli648` is whole-board, yet it is
                # only consulted `for _net648 in sorted(names)` below, so a
                # foreign-net link kicad-cli alone reports was dropped by
                # construction -- and the DEBRIS PASS's "remaining links on
                # ANY net" promise died with it. Measured on daisho: the one
                # link kicad-cli reported board-wide (/ddr2/DM6) was out of
                # scope and discarded.
                _out648 = [l for l in links if l[0] not in names]
                _seen_out648 = {(l[0], round(l[1][0], 3), round(l[1][1], 3),
                                 round(l[2][0], 3), round(l[2][1], 3))
                                for l in _out648}
                for _c in _cli648:
                    if _c[0] in names:
                        continue        # in-scope: reconciled per net below
                    _k = (_c[0], round(_c[1][0], 3), round(_c[1][1], 3),
                          round(_c[2][0], 3), round(_c[2][1], 3))
                    if _k not in _seen_out648:
                        _seen_out648.add(_k)
                        _out648.append(_c)
                _dropped648 = _added648 = 0
                for _net648 in sorted(names):
                    _exn = [l for l in links if l[0] == _net648]
                    _cln = [l for l in _cli648 if l[0] == _net648]
                    if not _cln:
                        _dropped648 += len(_exn)
                        continue
                    if not _exn:
                        _out648.extend(_cln)
                        _added648 += len(_cln)
                        continue
                    _out648.extend(_exn)
                    for _c648 in _cln:
                        _n_, (_cax, _cay, *_r1), (_cbx, _cby, *_r2) = _c648
                        _coinc = (abs(_cax - _cbx) < 1e-6
                                  and abs(_cay - _cby) < 1e-6)
                        if _coinc:
                            continue  # artifact anchors: cluster
                            # enumeration owns zone splits
                        _cov = False
                        for _e648 in _exn:
                            _n2_, (_eax, _eay, *_s1), (_ebx, _eby, *_s2) \
                                = _e648
                            if (math.hypot(_cax - _eax, _cay - _eay) < 2.0
                                    and math.hypot(_cbx - _ebx,
                                                   _cby - _eby) < 2.0) or \
                               (math.hypot(_cax - _ebx, _cay - _eby) < 2.0
                                    and math.hypot(_cbx - _eax,
                                                   _cby - _eay) < 2.0):
                                _cov = True
                                break
                        if not _cov:
                            _out648.append(_c648)
                            _added648 += 1
                if _dropped648 or _added648:
                    print(f"  KiCad-oracle recheck: source union -- "
                          f"{_dropped648} exact link(s) dropped (KiCad "
                          f"does not demand them), {_added648} kicad-cli "
                          f"link(s) added (unseen by the exact source)")
                links = _out648
        if links is None and kicad_cli:
            links = kicad_unconnected(board_file, kicad_cli,
                                       timed_out=_timed_out,
                                       target_nets=names)
            if links is not None:
                _last_cli_links = links
        if links is None and env_knobs.RASTER_ORACLE:
            # THIRD BRANCH (#648): our own fill-aware model, no KiCad at all.
            # OPT-IN, and deliberately not a silent fallback: making the leg
            # run off a different source when KiCad is absent would make
            # COPPER depend on what is installed, which is the exact failure
            # #675 reverted the B-1 check for. Opt in and you accept a weaker
            # source knowingly. Validated against kicad-cli on daisho (1 link,
            # identical), spartan6_4layer (61 of 87 nets) and openstint (0/0):
            # a strict SUBSET every time -- it never invents demand, it only
            # misses the model-over-credit class it cannot see by construction.
            try:
                from kicad_parser import parse_kicad_pcb as _pk648
                from check_connected import raster_unconnected as _ru648
                links = _ru648(_pk648(board_file), names)
                if rnd == 0:
                    print(f"  KiCad-oracle recheck: RASTER link source "
                          f"(KICAD_RASTER_ORACLE=1, no KiCad needed) -- "
                          f"{len(links)} link(s)")
            except Exception as _re648:
                print(f"  (raster link source failed: {_re648})")
                links = None
        if links is None:
            print("  KiCad-oracle recheck: no link source available "
                  "(kicad-cli DRC failed or absent; KICAD_RASTER_ORACLE=1 "
                  "enables the KiCad-free raster source), skipping")
            _links_unavailable = True
            break
        ours = [l for l in links if l[0] in names]
        remaining = len(ours)
        if not ours:
            if rnd == 0:
                print("  KiCad-oracle recheck: KiCad reports all processed "
                      "nets complete")
            break
        rounds += 1
        print(f"  KiCad-oracle recheck round {rnd + 1}: KiCad reports "
              f"{len(ours)} missing link(s) on processed nets")

        pcb_data = parse_kicad_pcb(board_file)
        from net_keepouts import ensure_attached as _nk_ensure_ko
        _nk_ensure_ko(pcb_data, board_file)
        name_to_id = {net.name: nid for nid, net in pcb_data.nets.items()}
        _install_net_maps(pcb_data)
        routing_layers = pcb_data.board_info.copper_layers
        layer_map = {name: i for i, name in enumerate(routing_layers)}

        # EXACT-FILL cache (one pcbnew refill per round, fetched lazily only
        # when some link exhausts the approximate tiers below): KiCad's own
        # filled_polygon islands, for nearest-approach strapping.
        _exact_cache = {'fetched': False, 'islands': None}

        def _exact_islands_map():
            if not _exact_cache['fetched']:
                _exact_cache['fetched'] = True
                if not env_knobs.NO_EXACT_FILL:
                    try:
                        from kicad_exact_fill import refill_islands
                        print("  KiCad-oracle recheck: fetching exact fill "
                              "islands (pcbnew refill)...")
                        # A whole-board pcbnew refill: seconds to minutes on a
                        # dense board, and it used to run with no status of its
                        # own (the caller's last per-link label stayed frozen
                        # on screen for its whole duration).
                        if progress_callback:
                            progress_callback(
                                0, 0, "KiCad-oracle: refilling zones for "
                                      "exact fill islands...")
                        _exact_cache['islands'] = refill_islands(
                            board_file, verbose=verbose)
                        if _exact_cache['islands'] is not None:
                            _ni = sum(len(v) for v in
                                      _exact_cache['islands'].values())
                            print(f"    exact fill: {_ni} island(s) across "
                                  f"{len(_exact_cache['islands'])} "
                                  f"zone-layer(s)")
                    except Exception as _xe:
                        print(f"    (exact fill unavailable: {_xe})")
            return _exact_cache['islands']
        with open(board_file, 'r', encoding='utf-8') as f:
            content = f.read()
        v10 = board_uses_name_nets(content)
        # #749 B: every via the oracle emits below -- the exact-fill strap weld,
        # the escalated/sliver weld, the main link route -- is NEW copper. It
        # emits no protection token and inherits the board's `(setup ...)`
        # policy; None is spelled out rather than omitted so the three call
        # sites state the decision instead of relying on a default.
        _new_via_attrs = None
        new_sexprs = []
        _seg_dedup = _OracleSegDedup(pcb_data.segments, emitted_seg_ids=_emitted_seg_ids, emitted_seg_counts=_emitted_seg_counts)
        content_dirty = False
        progress = False

        # Determinism (#365): kicad-cli's reported anchors jitter between
        # identical invocations (threaded fill/ratsnest). Snap every Zone
        # anchor to its island's canonical point so reports differing only
        # by jitter drive identical decisions (same-pos test, split, retry
        # cap, seeds), then order the links canonically so processing order
        # doesn't depend on the report's ordering either.
        # Island-trace cache, scoped to EXACTLY this loop: pcb_data was just
        # parsed and no copper lands until the link loop below, so the traced
        # components cannot go stale here. Dropped on exit rather than kept
        # per-round -- these are cell sets, and the link loop mutates copper.
        if progress_callback:
            progress_callback(0, 0, f"KiCad-oracle round {rnd + 1}: "
                                    f"canonicalizing {len(ours)} anchor(s)...")
        _snap_cache = {}
        _snapped = []
        for net_name, A, B in ours:
            nid = name_to_id.get(net_name)
            # #648: snap ONLY kicad-cli anchors. The snap canonicalizes that
            # source's threaded-ratsnest jitter; EXACT-source anchors are
            # already deterministic TRUE nearest-approach geometry, and
            # snapping one to its raster island's lex-min cell moved a
            # 0.036mm gap anchor 1.26mm away (the weld then fought the
            # wrong corridor for three rounds).
            if nid is not None and not _links_from_exact:
                ax_, ay_, al_, ak_ = A
                bx_, by_, bl_, bk_ = B
                _snap_ep = getattr(pcb_data, '_copper_epoch', 0)
                if ak_ == 'zone':
                    ax_, ay_ = _snap_zone_anchor(pcb_data, nid, ax_, ay_,
                                                 al_, config.clearance,
                                                 cache=_snap_cache,
                                                 copper_epoch=_snap_ep)
                    A = (ax_, ay_, al_, ak_)
                if bk_ == 'zone':
                    bx_, by_ = _snap_zone_anchor(pcb_data, nid, bx_, by_,
                                                 bl_, config.clearance,
                                                 cache=_snap_cache,
                                                 copper_epoch=_snap_ep)
                    B = (bx_, by_, bl_, bk_)
            if nid is not None:
                # #1279: an end on a protected sense branch off its join pad
                # lands on the join pad (KiCad's ratsnest and the exact
                # source's nearest approach do not know the rule).
                A, B = (join_link_end(pcb_data, nid, A),
                        join_link_end(pcb_data, nid, B))
            _snapped.append((net_name, A, B))
        del _snap_cache
        ours = sorted(_snapped,
                      key=lambda l: (l[0], l[1][:2], l[2][:2],
                                     l[1][3], l[2][3]))

        # A Zone|Zone link with two DISTINCT ratsnest anchors can span the
        # whole board (castor +3.3V: opposite corners, 63mm -- the A*
        # exhausts 1M iterations twice). Both islands bonding to the net's
        # main track harness connects them transitively with two SHORT
        # links instead of one impossible haul.
        work = []
        for net_name, A, B in ours:
            ax_, ay_, al_, ak_ = A
            bx_, by_, bl_, bk_ = B
            if ak_ == 'zone' and bk_ == 'zone' and \
                    (abs(ax_ - bx_) > 1e-6 or abs(ay_ - by_) > 1e-6):
                work.append((net_name, A, (ax_, ay_, al_, 'main')))
                work.append((net_name, B, (bx_, by_, bl_, 'main')))
            else:
                work.append((net_name, A, B))

        # Collapse duplicate work entries. Canonicalizing anchors to their
        # island's lex-min cell (above) maps MANY distinct links onto the same
        # endpoint pair -- storm_tracker's last round: 400 links, 372 of them
        # degenerate after snapping, collapsing onto just 24 distinct retry
        # keys (255 GND links all became (82.50,60.25)<->(82.50,60.25)). The
        # loop below keys its retry cap on exactly this rounded pair, so the
        # 3rd and later copies of a key can ONLY reach the `already attempted,
        # leaving flagged` branch: no copper, one log line, one `failed`.
        # Dropping them here is copper-identical and makes both the progress
        # total and `links_failed` mean something (759 was one link counted
        # 255 times).
        #
        # Keep TWO per key, not one: the first drives the smart-expansion
        # attempt and the second is what triggers the force_raw retry
        # (`force_raw = _attempt == 1`), so collapsing to a single copy would
        # silently delete that retry -- and its copper.
        _dup_seen: dict = {}
        _deduped, _collapsed = [], 0
        for _w in work:
            _dk = (_w[0], round(_w[1][0], 2), round(_w[1][1], 2),
                   round(_w[2][0], 2), round(_w[2][1], 2))
            _dc = _dup_seen.get(_dk, 0)
            if _dc >= 2:
                _collapsed += 1
                continue
            _dup_seen[_dk] = _dc + 1
            _deduped.append(_w)
        if _collapsed:
            print(f"  KiCad-oracle recheck round {rnd + 1}: collapsed "
                  f"{_collapsed} duplicate link(s) onto {len(_dup_seen)} "
                  f"distinct endpoint pair(s)")
            collapsed_dups += _collapsed
        work = _deduped

        # Obstacle-map memo (#499). The base map is a pure function of
        # (net_id, the board's copper, config) and route_plane_connection_wide
        # CLONES it (`clone_fresh`) rather than mutating, so it is reusable
        # across links until copper actually lands. It was rebuilt PER LINK.
        # Measured on kbic65: each rebuild is 0.4-1.9s -- secondary to the
        # nearest-approach fix above, not the main cost -- but it is pure waste
        # on the links that add no copper (93% of that board's links have
        # identical endpoints). Keyed on the copper counts so any route that
        # DOES land invalidates it; cleared on miss so only one map is ever
        # alive (these maps are hundreds of MB).
        _obs_memo = {}
        _rung_obs_memo = {}
        _island_cache = {}
        _comp_memo = {}
        _obs_gen = 0
        _prev_work_net = None

        def _cur_copper_epoch():
            return _obs_gen + getattr(pcb_data, '_copper_epoch', 0)

        # Maintain exact per-net segment counts for O(1) foreign-seg-count lookup:
        # `build_base_obstacles(exclude_net_ids={net_id}, ...)` ignores `net_id`'s
        # own segments, so adding 0-via same-net segments preserves `base_obstacles`
        # AND `_rung_obs_memo` bit-for-bit! Any non-append mutation increments
        # `_cur_copper_epoch()` and forces a full recount (Wave 75 Codex M2).
        _seg_cnt_by_net = {}
        for _s0 in pcb_data.segments:
            _sn0 = _s0.net_id
            _seg_cnt_by_net[_sn0] = _seg_cnt_by_net.get(_sn0, 0) + 1
        _seg_cnt_tracked = len(pcb_data.segments)
        _seg_cnt_epoch = _cur_copper_epoch()

        def _sync_seg_counts():
            nonlocal _seg_cnt_tracked, _seg_cnt_epoch
            _cur_n = len(pcb_data.segments)
            _ep = _cur_copper_epoch()
            if _ep != _seg_cnt_epoch or _cur_n < _seg_cnt_tracked:
                _seg_cnt_by_net.clear()
                for _s1 in pcb_data.segments:
                    _sn = _s1.net_id
                    _seg_cnt_by_net[_sn] = _seg_cnt_by_net.get(_sn, 0) + 1
                _seg_cnt_tracked = _cur_n
                _seg_cnt_epoch = _ep
            elif _cur_n > _seg_cnt_tracked:
                for _si in range(_seg_cnt_tracked, _cur_n):
                    _sn = pcb_data.segments[_si].net_id
                    _seg_cnt_by_net[_sn] = _seg_cnt_by_net.get(_sn, 0) + 1
                _seg_cnt_tracked = _cur_n

        def _get_rung_obstacles(_rcfg, _vs_r, _vd_r):
            _rk = (net_id, _vs_r, _vd_r, _rcfg.track_width, _rcfg.clearance)
            _hit = _rung_obs_memo.get(_rk)
            if _hit is not None:
                return _hit
            # Cap at 1 rung map alongside base_obstacles to bound peak RSS (Wave 75 Codex L2).
            if _rung_obs_memo:
                _rung_obs_memo.clear()
            _ro, _ = build_base_obstacles(
                exclude_net_ids={net_id},
                routing_layers=routing_layers,
                pcb_data=pcb_data,
                config=_rcfg,
                track_width=_rcfg.track_width,
                track_via_clearance=track_via_clearance,
                hole_to_hole_clearance=hole_to_hole_clearance)
            _rung_obs_memo[_rk] = _ro
            return _ro

        for _w_idx, (net_name, (ax, ay, al, akind), (bx, by, bl, bkind)) \
                in enumerate(work):
            if net_name != _prev_work_net:
                # Work is sorted by net; evict prior net's island spatial
                # buckets immediately to cap peak RSS (Wave 75 Codex M1).
                _island_cache.clear()
                _prev_work_net = net_name
            if cancel_check and cancel_check():
                print("  KiCad-oracle recheck: cancelled")
                break
            if progress_callback:
                progress_callback(_w_idx + 1, len(work),
                                  f"KiCad-oracle round {rnd + 1}: "
                                  f"routing {net_name} link")
            net_id = name_to_id.get(net_name)
            if net_id is None:
                failed += 1
                continue
            if config.net_clearances:
                # #1137: this link's own class is the floor its obstacle maps
                # price every foreign net from, so `obstacle_clearance` is
                # the pair value max(own, foreign); `_obs_key` below carries
                # net_id, so a map built at one net's floor is never reused
                # for another's.
                config.net_clearance_floor = max(
                    config.clearance,
                    config.net_clearances.get(net_id, 0.0))
            _key = (net_name, round(ax, 2), round(ay, 2),
                    round(bx, 2), round(by, 2))
            _attempt = attempted.get(_key, 0)
            if _attempt >= 99:
                continue  # cross-board exempt: accounted once, stay silent
            if _attempt >= 2:
                # Two strategies already spent (expanded, then raw): stacking
                # more copper each round helps nobody. Leave it flagged.
                print(f"    {net_name}: ({ax:.2f},{ay:.2f})"
                      f"<->({bx:.2f},{by:.2f})  already attempted, leaving "
                      f"flagged")
                failed += 1
                continue
            attempted[_key] = _attempt + 1
            force_raw = _attempt == 1  # smart expansion didn't satisfy KiCad
            if force_raw and abs(ax - bx) < 1e-6 and abs(ay - by) < 1e-6:
                # A raw retry of a COINCIDENT link is a zero-length bridge at
                # an artifact anchor -- meaningless copper (#648). The smart
                # copy's cluster-mode strap is the only meaningful attempt;
                # leave the link for the next audit round.
                print(f"    {net_name}: ({ax:.2f},{ay:.2f}) coincident link "
                      f"-- skipping the raw retry (zero-length bridge, #648)")
                failed += 1
                continue
            if force_raw:
                print(f"    {net_name}: ({ax:.2f},{ay:.2f})"
                      f"<->({bx:.2f},{by:.2f})  retry with raw endpoints")
            _sync_seg_counts()
            _cur_ep = _cur_copper_epoch()
            _foreign_segs_n = len(pcb_data.segments) - _seg_cnt_by_net.get(net_id, 0)
            _obs_key = (net_id, _foreign_segs_n, len(pcb_data.vias), _cur_ep)
            base_obstacles = _obs_memo.get(_obs_key)
            if base_obstacles is None:
                rung_obstacles = None
                _obs_memo.clear()   # keep exactly one map alive
                _rung_obs_memo.clear()
                base_obstacles, _ = build_base_obstacles(
                    exclude_net_ids={net_id},
                    routing_layers=routing_layers,
                    pcb_data=pcb_data,
                    config=config,
                    track_width=config.track_width,
                    track_via_clearance=track_via_clearance,
                    hole_to_hole_clearance=hole_to_hole_clearance)
                _obs_memo[_obs_key] = base_obstacles
            net_vias = [(v.x, v.y) for v in pcb_data.vias
                        if v.net_id == net_id]
            # #479 reuse-audit gap 1: plated THT barrels are reusable layer
            # transitions for reconnect links exactly as for region joins --
            # route_plane_connection_wide's free-via registration and
            # is_at_via suppression only see what this list carries, so
            # without the barrels the oracle pays a fresh via beside one.
            from kicad_parser import pad_is_plated_through as _pipt
            for _p in pcb_data.pads_by_net.get(net_id, []):
                if _pipt(_p):
                    net_vias.append((_p.global_x, _p.global_y))
            island_fallback = False
            # True when the #648 cluster mode rebound this link to its true
            # gap: the tier's anchor re-derivation is then strictly WORSE
            # geometry (measured: it strapped two already-connected islands
            # and false-credited the link) -- such links fail honestly.
            _cluster_link = False
            _tried_ae_gap = None
            _ck_comp = (net_id, len(pcb_data.segments), len(pcb_data.vias),
                        id(pcb_data.segments[-1]) if pcb_data.segments else 0,
                        id(pcb_data.vias[-1]) if pcb_data.vias else 0,
                        _cur_copper_epoch())
            comps = _comp_memo.get(_ck_comp)
            if comps is None:
                _comp_memo.clear()
                comps = _net_track_components(pcb_data, net_id)
                _comp_memo[_ck_comp] = comps
            src, root_a = _cluster_points(pcb_data, net_id, ax, ay, al, comps)
            tgt, root_b = _cluster_points(pcb_data, net_id, bx, by, bl, comps)

            def _try_exact_tier():
                """EXACT-FILL TIER (last resort, reachable from BOTH failure
                paths -- the not-routable tail and the degenerate raw-retry):
                ask KiCad for its actual fill polygons (one refill per round,
                cached) and strap the true nearest approach between the two
                exact clusters. Fixes zero-length zone|zone pinch links (no
                geometry to route) and island traces that walk through the
                real split. Returns ('exempt'|'welded'|'route', payload) or
                (None, None); 'route' payload = (result, cfg, obstacles) for
                the shared emission path."""
                nonlocal cross_board, routed, progress

                def _plain_failed():
                    print(f"    {net_name}: ({ax:.2f},{ay:.2f})"
                          f"<->({bx:.2f},{by:.2f})  FAILED")
                    return None, None

                _ex_map = _exact_islands_map()
                if _ex_map is None:
                    return _plain_failed()
                try:
                    _ex = _exact_fill_endpoints(
                        pcb_data, net_id, net_name,
                        (ax, ay, al, akind), (bx, by, bl, bkind),
                        _ex_map, track_half=config.track_width / 2,
                        edge_clearance=_seed_edge_clearance(config))
                except Exception as _xe2:
                    if verbose:
                        print(f"    (exact-fill tier error: {_xe2})")
                    return _plain_failed()
                if _ex == 'cross-board':
                    print(f"    {net_name}: ({ax:.2f},{ay:.2f})"
                          f"<->({bx:.2f},{by:.2f})  EXEMPT (clusters on "
                          f"different board outlines -- board-to-board "
                          f"link, no copper can join it)")
                    attempted[_key] = 99  # never retry
                    exempt_keys.add(_key)
                    cross_board += 1
                    return 'exempt', None
                if _ex is None:
                    return _plain_failed()
                _esrc, _etgt, _pa, _pb, _elayer = _ex
                print(f"    {net_name}: exact-fill tier: strapping "
                      f"nearest approach ({_pa[0]:.2f},{_pa[1]:.2f})<->"
                      f"({_pb[0]:.2f},{_pb[1]:.2f}) [{_elayer}]")
                # Via ladder like the main path: nominal, then the first
                # rung the escalation policy allows (a 0.71 via has nowhere
                # to drop in a dense pocket).
                for _vs, _vd in oracle_via_rungs(config, pcb_data, net_id):
                    # #658: the tier routes with the same per-net power
                    # layer discipline as the main ladder (closure over
                    # _pw_cfg, bound per link before any tier call).
                    _ecfg = _pw_cfg if _vs == config.via_size else \
                        replace(_pw_cfg, via_size=_vs, via_drill=_vd)
                    _eobst = base_obstacles
                    if _vs != config.via_size:
                        _eobst = _get_rung_obstacles(_ecfg, _vs, _vd)
                    _eres, _ = route_plane_connection_wide(
                        _esrc, _etgt,
                        plane_layer_idx=layer_map.get(_elayer, anchor_layer),
                        routing_layers=routing_layers,
                        base_obstacles=_eobst,
                        config=_ecfg,
                        net_vias=net_vias,
                        track_margin=0,
                        max_iterations=max_iterations,
                        verbose=verbose,
                        pcb_data=pcb_data,
                        net_id=net_id,
                        candidate_track_width=_ecfg.track_width)
                    if _eres and (len(_eres[0]) >= 2 or _eres[1]):
                        return 'route', (_eres, _ecfg, _eobst)
                # Rescue-ladder the approach gap (scoped window, fine grid,
                # fab-floor escalation). Wave 82E: skip exact duplicate call if
                # the main tail already ran _attempt_edge on identical endpoints
                # without mutating pcb_data.
                _esc2 = None
                _same_as_tried = (
                    _tried_ae_gap is not None
                    and not env_knobs.RESCUE_DEBUG_VIA
                    and (_pa[0], _pa[1], _pb[0], _pb[1]) == _tried_ae_gap[:4]
                    and len(pcb_data.segments) == _tried_ae_gap[4]
                    and len(pcb_data.vias) == _tried_ae_gap[5]
                    and _cur_copper_epoch() == _tried_ae_gap[6]
                )
                if not _same_as_tried:
                    try:
                        from net_rescue import _attempt_edge
                        _gap2 = (math.hypot(_pb[0] - _pa[0], _pb[1] - _pa[1]),
                                 _pa[0], _pa[1], _pb[0], _pb[1])
                        # #1137: the round's re-keyed class map (None when there
                        # is none), so the escalation's own obstacle map prices
                        # foreign nets at their class too
                        _esc2, _esc2_cfg = _attempt_edge(
                            pcb_data, net_id, _gap2, config,
                            config.net_clearances or None,
                            strict_endpoints=True)
                    except Exception:
                        _esc2 = None
                if _esc2 and not _esc2.get('failed'):
                    _fl2 = {i for i, _c in
                            enumerate(_pw_cfg.layer_costs or [])
                            if _c is not None and _c < 0}
                    if _fl2 and any(
                            layer_map.get(_s.layer) in _fl2
                            for _s in (_esc2.get('new_segments') or [])):
                        print(f"    {net_name}: exact-fill strap REJECTED "
                              f"(copper on a layer forbidden for this "
                              f"net, #658)")
                        _esc2 = None
                if _esc2 and not _esc2.get('failed') \
                        and (not _copper_in_corridor(
                            _esc2.get('new_segments') or [],
                            _esc2.get('new_vias') or [],
                            _pa[0], _pa[1], _pb[0], _pb[1])
                            or not _weld_touches_endpoints(
                            _esc2.get('new_segments') or [],
                            _esc2.get('new_vias') or [],
                            _pa[0], _pa[1], _pb[0], _pb[1])):
                    print(f"    {net_name}: exact-fill strap REJECTED "
                          f"(emitted copper outside the link corridor -- "
                          f"#570/#648 false-claim guard)")
                    _esc2 = None
                if _esc2 and not _esc2.get('failed'):
                    _e2segs = _esc2.get('new_segments') or []
                    _e2vias = _esc2.get('new_vias') or []
                    from plane_pad_tap import note_clearance_used
                    note_clearance_used(pcb_data, _esc2_cfg.clearance,
                                        net_id=net_id,
                                        requested=config.clearance,
                                        site='oracle rescue')
                    _n_e2_new = 0
                    for _s in _e2segs:
                        _sexpr = generate_segment_sexpr(
                            (_s.start_x, _s.start_y), (_s.end_x, _s.end_y),
                            _s.width, _s.layer, net_id,
                            net_name if v10 else None)
                        if not _seg_dedup.try_emit(
                            net_id, _s.layer, _s.start_x, _s.start_y,
                            _s.end_x, _s.end_y, _s.width, _sexpr,
                            new_sexprs, pcb_data=pcb_data,
                            emitted_segments=emitted_segments, seg_obj=_s,
                        ):
                            continue
                        pcb_data.segments.append(_s)
                        emitted_segments.append(_s)
                        _n_e2_new += 1
                    for _v in _e2vias:
                        new_sexprs.append(generate_via_sexpr(
                            _v.x, _v.y, _v.size, _v.drill,
                            ['F.Cu', 'B.Cu'], net_id,
                            net_name=net_name if v10 else None,
                            tenting_attrs=_new_via_attrs,
                            via_type=_v.via_type))
                        pcb_data.vias.append(_v)
                        emitted_vias.append(_v)
                    if _n_e2_new or _e2vias:
                        print(f"    {net_name}: exact-fill strap OK (escalated: "
                              f"{_n_e2_new} seg(s), {len(_e2vias)} via(s))")
                        routed += 1
                        progress = True
                        return 'welded', None
                print(f"    {net_name}: ({ax:.2f},{ay:.2f})"
                      f"<->({bx:.2f},{by:.2f})  FAILED "
                      f"(exact-fill strap unroutable)")
                return None, None

            def _zone_expand(x, y, layer):
                # A Zone endpoint is a whole fill island, wherever KiCad
                # anchored the ratsnest -- trace the REAL fill and seed from
                # everything on it (vias, THT, track ends, fill cells). The
                # same-pos-only trigger missed the two-distinct-points form
                # and shipped a raw 15mm point-to-point shot (castor wave).
                if not layer:
                    return None
                zp = [z.polygon for z in (getattr(pcb_data, 'zones', []) or [])
                      if z.net_id == net_id and z.layer == layer
                      and getattr(z, 'polygon', None)]
                if not zp:
                    return None
                # Fill-flow margin ladder: KiCad's fill cannot pass a neck
                # narrower than its clearance + min_thickness, so the trace
                # prefers a wide disc (0.15 walked straight across the very
                # gap that splits the islands). But a ratsnest anchor in a
                # tight pocket finds NO clear cell at the wide margin
                # (castor +3.3V corner) -- ladder down, and when a trace
                # runs away to the max_cells cap (over-flood), trust only
                # the BFS-local cells near the reported point.
                _cap = 40000
                cells = None
                for _m in (max(config.clearance, 0.2) + 0.1, 0.2, 0.15):
                    cells = _trace_real_island((x, y), net_id, layer,
                                               pcb_data, zp, _m,
                                               max_cells=_cap,
                                               cache=_island_cache,
                                               copper_epoch=_cur_copper_epoch())
                    if cells:
                        break
                if not cells:
                    return None
                if len(cells) >= _cap:
                    step_ = 0.25
                    cells = {(gx, gy) for (gx, gy) in cells
                             if abs(gx * step_ - x) <= 10
                             and abs(gy * step_ - y) <= 10}
                    if not cells:
                        return None
                return _island_seed_points(cells, 0.25, pcb_data, net_id,
                                           layer, routing_layers, (x, y),
                                           track_half=config.track_width / 2)

            if force_raw:
                # The expanded attempt routed copper KiCad still grades as
                # unconnected (an over-flooded trace can attach island-to-
                # same-island). The RAW reported points are guaranteed to
                # lie on the two real clusters; a direct bridge is ugly but
                # bonding, and only fires after the smart attempt failed.
                src = [(ax, ay, al)] if al else [(ax, ay)]
                if bkind != 'main':
                    tgt = [(bx, by, bl)] if bl else [(bx, by)]
            elif akind == 'zone':
                src = _zone_expand(ax, ay, al) or src
            if bkind == 'main':
                tgt = _largest_track_component_points(pcb_data, net_id)
                if not tgt:
                    from connectivity import routable as _routable1279
                    for p in _routable1279(pcb_data.pads_by_net.get(net_id, [])):
                        cu = [l for l in p.layers if l.endswith('.Cu')]
                        if p.drill > 0 or '*.Cu' in p.layers:
                            tgt.append((p.global_x, p.global_y, routing_layers[0]))
                            tgt.append((p.global_x, p.global_y, routing_layers[-1]))
                        elif cu:
                            tgt.append((p.global_x, p.global_y, cu[0]))
                if not tgt:
                    failed += 1
                    continue
            elif not force_raw and bkind == 'zone':
                tgt = _zone_expand(bx, by, bl) or tgt
            if root_a is not None and root_a == root_b:
                # Both reported points sit on the same track cluster; the
                # split must be fill-side. Fall back to the raw points.
                src = [(ax, ay, al)] if al else [(ax, ay)]
                tgt = [(bx, by, bl)] if bl else [(bx, by)]
            if abs(ax - bx) < 1e-6 and abs(ay - by) < 1e-6 and not force_raw:
                # Zone|Zone items carry ONE ratsnest position for both ends
                # (the isolated island). Target copper provably in the MAIN
                # cluster: the net's largest track+via component, graded
                # with NO fill credit (routing to the nearest pad connected
                # the castor island to RV4.3 -- itself a dangling pad -- and
                # the merged cluster still floated). Pads are the fallback
                # when a net has no track copper, on their outer layers only
                # (remove_unused_layers can strip inner PTH annuli).
                island_fallback = True
                # #648/#666 CLUSTER MODE FIRST: the coincident anchor is an
                # outline-vertex ARTIFACT, so every anchor-seeded expansion
                # below starts from the WRONG island (#589 champion: the
                # anchor named the main flood; the true orphan -- a 0.5mm2
                # BGA-ball sliver -- sat 30mm away and survived six straps).
                # Derive the true gap from KiCad's own islands + the copper
                # union-find, and REBIND the link endpoints to it so the
                # weld router, the escalation ladder, the #570 corridor
                # guard and the #649b stitch all act at the real split.
                _cg = None
                _exm6 = _exact_islands_map()
                if _exm6 is not None:
                    try:
                        _cg = _exact_fill_endpoints(
                            pcb_data, net_id, net_name,
                            (ax, ay, al, akind), (bx, by, bl, bkind),
                            _exm6, track_half=config.track_width / 2,
                            edge_clearance=_seed_edge_clearance(config))
                    except Exception as _ce:
                        if verbose:
                            print(f"    (cluster gap derivation failed: "
                                  f"{_ce})")
                        _cg = None
                if _cg == 'cross-board':
                    print(f"    {net_name}: ({ax:.2f},{ay:.2f})"
                          f"<->({bx:.2f},{by:.2f})  EXEMPT (clusters on "
                          f"different board outlines -- board-to-board "
                          f"link, no copper can join it)")
                    attempted[_key] = 99
                    exempt_keys.add(_key)
                    cross_board += 1
                    continue
                if _cg:
                    _cluster_link = True
                    src, tgt, _pa6, _pb6, _lay6 = _cg
                    ax, ay = _pa6[0], _pa6[1]
                    bx, by = _pb6[0], _pb6[1]
                    if len(_pa6) > 2 and _pa6[2]:
                        al = _pa6[2]
                    if len(_pb6) > 2 and _pb6[2]:
                        bl = _pb6[2]
                    print(f"    {net_name}: cluster mode: true gap "
                          f"({ax:.2f},{ay:.2f})[{al}] <-> "
                          f"({bx:.2f},{by:.2f})[{bl}]")
                    # src/tgt are the cluster seeds; the anchor-seeded
                    # derivation in the else-branch is skipped entirely.
                else:
                    tgt = _largest_track_component_points(pcb_data, net_id)
                    if not tgt:
                        for p in pcb_data.pads_by_net.get(net_id, []):
                            cu = [l for l in p.layers if l.endswith('.Cu')]
                            if p.drill > 0 or '*.Cu' in p.layers:
                                tgt.append((p.global_x, p.global_y,
                                            routing_layers[0]))
                                tgt.append((p.global_x, p.global_y,
                                            routing_layers[-1]))
                            elif cu:
                                tgt.append((p.global_x, p.global_y, cu[0]))
                    if not tgt:
                        failed += 1
                        continue
                    if al:
                        zone_polys = [z.polygon for z in
                                      (getattr(pcb_data, 'zones', []) or [])
                                      if z.net_id == net_id and z.layer == al
                                      and getattr(z, 'polygon', None)]
                        if zone_polys:
                            _margin = max(config.clearance, 0.2) + 0.1
                            _cells = _trace_real_island(
                                (ax, ay), net_id, al, pcb_data, zone_polys,
                                _margin, cache=_island_cache,
                                copper_epoch=_cur_copper_epoch())
                            if _cells:
                                src = _island_seed_points(
                                    _cells, 0.25, pcb_data, net_id, al,
                                    routing_layers, (ax, ay),
                                    track_half=config.track_width / 2)
            anchor_layer = layer_map.get(al or bl or routing_layers[0], 0)
            # #658: per-net POWER layer discipline reaches the weld leg --
            # the oracle config carries the chain's base layer costs
            # (73a1b15b); a power net's KICAD_POWER_LAYER_COSTS multipliers
            # apply on top here, exactly as at the four routing hook sites.
            # Helper lives in the plan module; guarded for trees without it.
            # Layer costs are router-side only, so the obstacle-map memo and
            # rung rebuilds key off the VIA SIZE as before.
            _pw_cfg = config
            try:
                from global_plan import power_layer_config
                _pw_cfg = power_layer_config(config, config, net_id)
            except Exception:
                _pw_cfg = config
            result = None
            used_via_size, used_via_drill = config.via_size, config.via_drill
            # Via-size ladder: a 0.5 via has nowhere to drop in a QFN pocket
            # (lumenpnp U5); the descent rung is the escalation policy's
            # (#1170), as at the fine-pitch tap escalation.
            for vs, vd in oracle_via_rungs(config, pcb_data, net_id):
                rung_cfg = _pw_cfg if vs == config.via_size else \
                    replace(_pw_cfg, via_size=vs, via_drill=vd)
                rung_obstacles = base_obstacles
                if vs != config.via_size:
                    rung_obstacles = _get_rung_obstacles(rung_cfg, vs, vd)
                result, _iters = route_plane_connection_wide(
                    src, tgt,
                    plane_layer_idx=anchor_layer,
                    routing_layers=routing_layers,
                    base_obstacles=rung_obstacles,
                    config=rung_cfg,
                    net_vias=net_vias,
                    track_margin=0,
                    max_iterations=max_iterations,
                    verbose=verbose,
                    pcb_data=pcb_data,
                    net_id=net_id,
                    candidate_track_width=rung_cfg.track_width)
                if result:
                    used_via_size, used_via_drill = vs, vd
                    break
                rung_obstacles = None
            used_width = config.track_width
            if result:
                # Width upgrade (join-style): the narrow route found the
                # corridor; a plane link should carry the widest copper that
                # fits (0.127 signal width on an open plane bridge is
                # needlessly thin). Same quantization-guarded margin as the
                # region joins; stop at the first width that no longer fits.
                from single_ended_routing import _track_margin_for_width
                # #1033: the NET's own requested width is a rung too -- a
                # 0.3 power net used to land at 0.2 whenever 0.4 did not
                # fit, below what it asked for. Same validated upgrade path.
                try:
                    _net_w = float(config.get_net_track_width(
                        net_id, config.layers[0]))
                except Exception:                           # noqa: BLE001
                    _net_w = used_width
                for w in sorted({0.2, 0.4, 0.8, round(_net_w, 4)}):
                    if w <= used_width:
                        continue
                    # +1.0 = the #268 stamp-shell quantization guard (see the
                    # region-join caller in plane_region_connector); #156 made
                    # _track_margin_for_width itself exact/fractional. The #505
                    # lattice snap was tried here and reverted -- see that
                    # function's docstring: on the plane ladders it cost trunk
                    # copper and changed no DRC.
                    margin = 1.0 + _track_margin_for_width(
                        w, rung_cfg.track_width, rung_cfg.grid_step)
                    wider, _ = route_plane_connection_wide(
                        src, tgt,
                        plane_layer_idx=anchor_layer,
                        routing_layers=routing_layers,
                        base_obstacles=rung_obstacles,
                        config=rung_cfg,
                        net_vias=net_vias,
                        track_margin=margin,
                        max_iterations=max_iterations,
                        verbose=verbose,
                        pcb_data=pcb_data,
                        net_id=net_id,
                        candidate_track_width=w)
                    if not wider:
                        break
                    # Seed cells are exemption-cleared (clone_fresh), so the
                    # margin cannot protect upgraded copper anchored on them
                    # -- verify the wide route's real geometry and refuse the
                    # upgrade on any conflict (orangecrab RAM-via overlaps,
                    # crkbd edge band). Narrow validated copper always wins.
                    from plane_region_connector import wide_route_clear
                    if not wide_route_clear(
                            wider[0], w, pcb_data, net_id, rung_cfg,
                            board_edge_clearance=rung_cfg.board_edge_clearance):
                        break
                    result, used_width = wider, w
            if not result:
                # ESCALATION (quickfeather U6-pocket class): the weld router
                # runs at the step's nominal parameters, and a sub-mm link
                # inside a dense escape field can be provably unroutable
                # there (0.15 track at 0.09 clearance cannot pass a 0.5mm
                # QFN pitch) while trivially routable at the rescue ladder's
                # fine grid / escalated fab floor. Reuse net_rescue's scoped
                # window machinery verbatim: bounded map, fenced A*, its own
                # rung ladder. Below-nominal clearance goes to the ledger so
                # check_drc grades at the true floor (#226).
                _esc = None
                try:
                    from net_rescue import _attempt_edge
                    _gap = (math.hypot(bx - ax, by - ay), ax, ay, bx, by)
                    # #1137: the round's re-keyed class map (see above)
                    _esc, _esc_cfg = _attempt_edge(
                        pcb_data, net_id, _gap, config,
                        config.net_clearances or None,
                        strict_endpoints=True)
                    if _esc is None or _esc.get('failed'):
                        _tried_ae_gap = (
                            ax, ay, bx, by,
                            len(pcb_data.segments), len(pcb_data.vias),
                            _cur_copper_epoch(),
                        )
                except Exception as _ee:
                    if verbose:
                        print(f"    (weld escalation unavailable: {_ee})")
                    _esc = None
                if _esc and not _esc.get('failed') \
                        and not _copper_in_corridor(
                            _esc.get('new_segments') or [],
                            _esc.get('new_vias') or [], ax, ay, bx, by):
                    print(f"    {net_name}: weld escalation REJECTED "
                          f"(emitted copper outside the link corridor -- "
                          f"#570 false-claim guard)")
                    _esc = None
                if _esc and not _esc.get('failed') \
                        and not _weld_touches_endpoints(
                            _esc.get('new_segments') or [],
                            _esc.get('new_vias') or [], ax, ay, bx, by):
                    print(f"    {net_name}: weld escalation REJECTED "
                          f"(copper reaches neither/only one gap endpoint "
                          f"-- unrelated fragment join, #648)")
                    _esc = None
                # #658: the rescue's scoped fine router has no layer-cost
                # plumbing, so a FORBIDDEN layer (cost -1, e.g. power
                # discipline banning the GND plane layer) is enforced on
                # its output instead. Soft multipliers stay advisory here
                # -- escalated welds are sub-mm and the discipline concern
                # is trunk-scale copper, which the main ladder now prices.
                if _esc and not _esc.get('failed'):
                    _fl658 = {i for i, _c in
                              enumerate(_pw_cfg.layer_costs or [])
                              if _c is not None and _c < 0}
                    if _fl658 and any(
                            layer_map.get(_s.layer) in _fl658
                            for _s in (_esc.get('new_segments') or [])):
                        print(f"    {net_name}: weld escalation REJECTED "
                              f"(copper on a layer forbidden for this "
                              f"net, #658)")
                        _esc = None
                # #649: the scoped-window escalation is LAYER-BLIND (its
                # gap is xy-only), so it can "close" a cross-layer link --
                # e.g. an F.Cu island <-> an In1 zone -- with same-layer
                # copper and no via, satisfying its own model while KiCad
                # re-reports the identical link every round (measured:
                # three rounds re-welding one GND link with 1 seg / 0
                # vias). A weld for a link whose endpoint layers differ
                # must carry at least one via; otherwise fail the link
                # honestly so the rip/custody ladders engage.
                if (_esc and not _esc.get('failed') and al and bl
                        and al != bl and not (_esc.get('new_vias') or [])):
                    print(f"    {net_name}: weld escalation REJECTED "
                          f"(link spans {al}<->{bl} but the weld has no "
                          f"via -- same-layer copper cannot join them, "
                          f"#649)")
                    _esc = None
                # #649b: an xy-coincident cross-layer ZONE link is the
                # stitching-via case -- both fills cover this point, so
                # ONE legal through-via joins them (measured: the last
                # GND splits on the campaign boards were exactly this,
                # re-reported every round while the guard correctly
                # refused the vialess weld and nothing tried the via).
                if ((_esc is None or _esc.get('failed')) and al and bl
                        and al != bl and abs(ax - bx) < 0.2
                        and abs(ay - by) < 0.2):
                    _vx, _vy = (ax + bx) / 2.0, (ay + by) / 2.0
                    # The coincident endpoint is the islands' NEAREST-
                    # APPROACH anchor (often the board corner) -- neither
                    # fill necessarily covers it (measured: a via there is
                    # itself unconnected AND violates edge clearance). Walk
                    # toward a point BOTH fills actually cover.
                    try:
                        # #648: KiCad's EXACT fill islands are the truth --
                        # the raster model covers corner slivers the real
                        # fill (pullback/clearance rules) does not
                        # (measured: a both-models-covered point whose via
                        # still missed the F.Cu fill). Use the oracle's
                        # already-fetched exact map; raster is the fallback.
                        _exm649 = None
                        try:
                            _exm649 = _exact_islands_map()
                        except Exception:
                            _exm649 = None
                        if _exm649 is not None:
                            from kicad_exact_fill import point_in_poly \
                                as _pip649
                            _pa649 = [pp for (nn, ll), ps in _exm649.items()
                                      if nn == net_name and ll == al
                                      for pp in ps]
                            _pb649 = [pp for (nn, ll), ps in _exm649.items()
                                      if nn == net_name and ll == bl
                                      for pp in ps]

                            class _PolyProbe:
                                def __init__(self, polys):
                                    self._p = polys

                                def query_component(self, x, y, size=0.0):
                                    r = size / 2.0 * 0.8
                                    pts = [(x, y), (x + r, y), (x - r, y),
                                           (x, y + r), (x, y - r)]
                                    for i, poly in enumerate(self._p):
                                        if all(_pip649(px, py, poly)
                                               for px, py in pts):
                                            return i + 1
                                    return 0
                            _ma = [_PolyProbe(_pa649)] if _pa649 else []
                            _mb = [_PolyProbe(_pb649)] if _pb649 else []
                        else:
                            from plane_fill_model import get_fill_models
                            _ma = get_fill_models(pcb_data, net_id).get(al, [])
                            _mb = get_fill_models(pcb_data, net_id).get(bl, [])
                        _bb = pcb_data.board_info.board_bounds
                        _bec = getattr(config, 'board_edge_clearance', 0.3) \
                            + config.via_size / 2.0
                        _found = None
                        for _r in [0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0]:
                            for _th in range(0, 360, 30):
                                _px = _vx + _r * math.cos(math.radians(_th))
                                _py = _vy + _r * math.sin(math.radians(_th))
                                if _bb and not (_bb[0] + _bec <= _px <= _bb[2] - _bec
                                                and _bb[1] + _bec <= _py <= _bb[3] - _bec):
                                    continue
                                if any((m.query_component(_px, _py,
                                                          size=config.via_size) or 0) > 0
                                       for m in _ma) and \
                                   any((m.query_component(_px, _py,
                                                          size=config.via_size) or 0) > 0
                                       for m in _mb):
                                    _found = (_px, _py)
                                    break
                            if _found:
                                break
                        if _found:
                            _vx, _vy = _found
                    except Exception:
                        pass
                    _h2h = getattr(config, 'hole_to_hole_clearance', 0.2)
                    _ok649 = _stitch_via_clear(pcb_data, net_id, _vx, _vy,
                                               config, _h2h)
                    if _ok649:
                        from kicad_parser import Via as _Via649
                        _esc = {'failed': False, 'new_segments': [],
                                'new_vias': [_Via649(
                                    x=_vx, y=_vy, size=config.via_size,
                                    drill=config.via_drill,
                                    layers=['F.Cu', 'B.Cu'],
                                    net_id=net_id)]}
                        _esc_cfg = config
                        print(f"    {net_name}: stitching via placed at "
                              f"({_vx:.2f},{_vy:.2f}) joining "
                              f"{al}<->{bl} (#649b)")
                # #648/#666: a sub-mm SAME-LAYER pinch the A* and the rescue
                # ladder could not thread -- the corridor is off-grid (#589
                # champion: a 0.092mm lane between 0.5mm-pitch BGA pads).
                # Lay the direct exact-checked weld segment across the gap.
                # Deliberately EXEMPT from the #658 forbidden-layer guard:
                # an island join has no layer freedom (the gap dictates it,
                # like the #649b via), so a forbid here could only strand
                # the island, never redirect the copper.
                if ((_esc is None or _esc.get('failed')) and al and bl
                        and al == bl
                        and math.hypot(bx - ax, by - ay) < 1.0):
                    _ws = None
                    try:
                        _ws = _direct_sliver_weld(
                            pcb_data, net_id, ax, ay, bx, by, al, config,
                            islands_map=_exact_islands_map(),
                            net_name=net_name)
                    except Exception as _we:
                        if verbose:
                            print(f"    (sliver weld error: {_we})")
                        _ws = None
                    if _ws is not None:
                        _esc = {'failed': False, 'new_segments': [_ws],
                                'new_vias': []}
                        _esc_cfg = config
                        print(f"    {net_name}: sliver weld laid "
                              f"({_ws.start_x:.2f},{_ws.start_y:.2f})->"
                              f"({_ws.end_x:.2f},{_ws.end_y:.2f}) on {al} "
                              f"(#648)")
                if _esc and not _esc.get('failed'):
                    _esegs = _esc.get('new_segments') or []
                    _evias = _esc.get('new_vias') or []
                    from plane_pad_tap import note_clearance_used
                    note_clearance_used(pcb_data, _esc_cfg.clearance,
                                        net_id=net_id,
                                        requested=config.clearance,
                                        site='oracle rescue')
                    _n_e1_new = 0
                    for _s in _esegs:
                        _sexpr = generate_segment_sexpr(
                            (_s.start_x, _s.start_y), (_s.end_x, _s.end_y),
                            _s.width, _s.layer, net_id,
                            net_name if v10 else None)
                        if not _seg_dedup.try_emit(
                            net_id, _s.layer, _s.start_x, _s.start_y,
                            _s.end_x, _s.end_y, _s.width, _sexpr,
                            new_sexprs, pcb_data=pcb_data,
                            emitted_segments=emitted_segments, seg_obj=_s,
                        ):
                            continue
                        pcb_data.segments.append(_s)
                        emitted_segments.append(_s)
                        _n_e1_new += 1
                    for _v in _evias:
                        new_sexprs.append(generate_via_sexpr(
                            _v.x, _v.y, _v.size, _v.drill,
                            ['F.Cu', 'B.Cu'], net_id,
                            net_name=net_name if v10 else None,
                            tenting_attrs=_new_via_attrs,
                            via_type=_v.via_type))
                        pcb_data.vias.append(_v)
                        emitted_vias.append(_v)
                    if _n_e1_new or _evias:
                        print(f"    {net_name}: ({ax:.2f},{ay:.2f})"
                              f"<->({bx:.2f},{by:.2f})  OK (escalated: grid "
                              f"{_esc_cfg.grid_step}, clearance "
                              f"{_esc_cfg.clearance:.4g}, track "
                              f"{_esc_cfg.track_width:.4g}; {_n_e1_new} "
                              f"seg(s), {len(_evias)} via(s))")
                        routed += 1
                        progress = True
                        continue
                # STRANDED-FRAGMENT DELETION (quickfeather XTAL_O class):
                # a link whose cluster is PAD-LESS copper (rip/reroute debris
                # the connectivity verdict never counts -- "connected" is
                # pads-only -- and cleanup never removes when it is input
                # copper) can never be graded broken by our checker, so no
                # router pass ever touches it, and KiCad demands the link
                # forever. Deleting the dead fragment resolves the link
                # exactly: no cluster, no ratsnest demand. Authoritative
                # graph decides pad-less-ness (vias/zone credit included);
                # graphics-art components are never touched.
                _deleted = _delete_stranded_link_fragment(
                    pcb_data, net_id, (ax, ay), (bx, by))
                if _deleted:
                    _dsegs, _dvias = _deleted
                    from kicad_writer import (remove_segments_from_content,
                                              remove_vias_from_content)
                    # #508 finding 4: the fragment may include copper EMITTED
                    # EARLIER THIS ROUND, whose sexprs are still pending in
                    # new_sexprs (spliced into content only at round end) --
                    # a text removal against `content` cannot see them, so
                    # the round-end splice would resurrect the deleted
                    # copper. Flush the pending emissions first so the
                    # removal below operates on the complete text.
                    if new_sexprs:
                        _idx = content.rfind(')')
                        # '\n'-join + trailing '\n' (#523): the sexprs start
                        # with '\t(' and end with '\t)', so a bare ''.join
                        # emitted ')\t(segment' joined lines and a '\t))'
                        # final line -- legal s-expr that KiCad reads, but it
                        # broke every line-based text walker downstream
                        # (filter_nets_from_content swallowed to EOF and ate
                        # the root paren).
                        content = (content[:_idx] + '\n'.join(new_sexprs)
                                   + '\n' + content[_idx:])
                        new_sexprs = []
                        content_dirty = True
                    content, _nrs = remove_segments_from_content(
                        content, _dsegs,
                        net_id_to_name={net_id: net_name} if v10 else None)
                    if _dvias:
                        content, _nrv = remove_vias_from_content(
                            content, _dvias,
                            net_id_to_name={net_id: net_name} if v10 else None)
                    _ds_ids = {id(x) for x in _dsegs}
                    _dv_ids = {id(x) for x in _dvias}
                    pcb_data.segments[:] = [s for s in pcb_data.segments
                                            if id(s) not in _ds_ids]
                    if _seg_dedup.strip_existing or _seg_dedup.strip_temp_only:
                        _mid_net_map = {_nid: _n.name for _nid, _n in pcb_data.nets.items()} if v10 else None
                        if _seg_dedup.strip_existing:
                            _mid_unmatched = []
                            content, _mid_n = remove_segments_from_content(
                                content, _seg_dedup.strip_existing,
                                net_id_to_name=_mid_net_map,
                                unmatched_out=_mid_unmatched, match_width=True)
                            if _mid_n:
                                _mid_unm_ids = {id(x) for x in _mid_unmatched}
                                removed_board_segments.extend(
                                    x for x in _seg_dedup.strip_existing if id(x) not in _mid_unm_ids
                                )
                                content_dirty = True
                        if _seg_dedup.strip_temp_only:
                            content, _mid_nt = remove_segments_from_content(
                                content, _seg_dedup.strip_temp_only,
                                net_id_to_name=_mid_net_map, match_width=True)
                            if _mid_nt:
                                content_dirty = True
                    _seg_dedup.reset(pcb_data.segments)
                    pcb_data.vias[:] = [v for v in pcb_data.vias
                                        if id(v) not in _dv_ids]
                    _obs_gen += 1
                    _obs_memo.clear()
                    _rung_obs_memo.clear()
                    _island_cache.clear()
                    _comp_memo.clear()
                    _seg_cnt_tracked = len(pcb_data.segments) + 1  # force full resync
                    # Mirror the deletion into the RESULT emit lists too --
                    # the GUI applies new_segments/new_vias to the live
                    # board, and a deleted object left there ships copper
                    # pcb_data no longer has (#508 findings 4+15).
                    emitted_segments[:] = [s for s in emitted_segments
                                           if id(s) not in _ds_ids]
                    emitted_vias[:] = [v for v in emitted_vias
                                       if id(v) not in _dv_ids]
                    removed_board_segments.extend(_dsegs)
                    removed_board_vias.extend(_dvias)
                    content_dirty = True
                    print(f"    {net_name}: ({ax:.2f},{ay:.2f})"
                          f"<->({bx:.2f},{by:.2f})  RESOLVED (deleted "
                          f"stranded pad-less fragment: {len(_dsegs)} "
                          f"seg(s), {len(_dvias)} via(s))")
                    routed += 1
                    progress = True
                    continue
                if _cluster_link:
                    # Cluster mode already owns the TRUE gap; the tier's
                    # anchor re-derivation is strictly worse geometry.
                    print(f"    {net_name}: ({ax:.2f},{ay:.2f})"
                          f"<->({bx:.2f},{by:.2f})  FAILED (cluster-mode "
                          f"gap unroutable)")
                    failed += 1
                    continue
                _outcome, _payload = _try_exact_tier()
                if _outcome in ('exempt', 'welded'):
                    continue
                if _outcome == 'route':
                    result, rung_cfg, rung_obstacles = _payload
                    _payload = None
                    used_via_size = rung_cfg.via_size
                    used_via_drill = rung_cfg.via_drill
                    # fall through to the shared emission path below
                else:
                    failed += 1
                    continue
            route_points, via_positions = result
            if len(route_points) < 2 and not via_positions:
                # Degenerate 'success' (source and target expansion overlap:
                # an over-flooded island trace, or a stale report): no copper
                # would be emitted. Retry once with the RAW reported points
                # before giving up -- a point-to-point bridge is better than
                # a silent no-op marked as success.
                raw_src = [(ax, ay, al)] if al else [(ax, ay)]
                raw_tgt = [(bx, by, bl)] if bl else [(bx, by)]
                result2, _ = route_plane_connection_wide(
                    raw_src, raw_tgt,
                    plane_layer_idx=anchor_layer,
                    routing_layers=routing_layers,
                    base_obstacles=rung_obstacles,
                    config=rung_cfg,
                    net_vias=net_vias,
                    track_margin=0,
                    max_iterations=max_iterations,
                    verbose=verbose,
                    pcb_data=pcb_data,
                    net_id=net_id,
                    candidate_track_width=rung_cfg.track_width)
                if result2 and (len(result2[0]) >= 2 or result2[1]):
                    result = result2
                    route_points, via_positions = result
                else:
                    # The degenerate path is how over-flooded island traces
                    # die (source and target expansion overlap) -- exactly
                    # the shape the exact-fill tier resolves. Try it before
                    # giving up; previously this exit bypassed the tier
                    # entirely (scalenode/corax56 never reached it).
                    if _cluster_link:
                        print(f"    {net_name}: ({ax:.2f},{ay:.2f})"
                              f"<->({bx:.2f},{by:.2f})  FAILED "
                              f"(cluster-mode gap degenerate)")
                        failed += 1
                        continue
                    _outcome, _payload = _try_exact_tier()
                    if _outcome in ('exempt', 'welded'):
                        continue
                    if _outcome == 'route':
                        result, rung_cfg, rung_obstacles = _payload
                        _payload = None
                        used_via_size = rung_cfg.via_size
                        used_via_drill = rung_cfg.via_drill
                        route_points, via_positions = result
                    else:
                        print(f"    {net_name}: ({ax:.2f},{ay:.2f})"
                              f"<->({bx:.2f},{by:.2f})  FAILED (degenerate)")
                        failed += 1
                        continue
            # Release per-rung obstacle map now that width upgrade and degenerate
            # raw retry are done (GitHub #45/#50).
            rung_obstacles = None
            # Same-net drill guard (#282 class): the link's obstacle map
            # excludes the net's OWN copper, so a new via can land within
            # hole-to-hole of an existing same-net via (0.355mm overlaps on
            # splitflap GND). Reuse the existing via instead: skip the new
            # hole and bridge to the existing barrel with short connectors
            # on the two layers the path changes between (#340 style).
            _own_vias = [v for v in pcb_data.vias if v.net_id == net_id]
            # #479 reuse-audit gap 1: same-net PAD barrels are drill holes
            # too -- a new via within hole-to-hole of one is the same #282
            # class (KiCad's hole_to_hole is net-independent). Weld to the
            # barrel exactly like an existing via; its annular ring carries
            # the connectors on every layer.
            from types import SimpleNamespace as _SN
            from kicad_parser import pad_is_plated_through as _pipt2
            for _p in pcb_data.pads_by_net.get(net_id, []):
                if _pipt2(_p):
                    _own_vias.append(_SN(
                        x=(_p.hole_x if _p.hole_x is not None else _p.global_x),
                        y=(_p.hole_y if _p.hole_y is not None else _p.global_y),
                        drill=_p.drill))
            _extra_conn = []
            _kept_vias = []
            for vx, vy in via_positions:
                _near = None
                for _ev in _own_vias:
                    _lim = used_via_drill / 2.0 + _via_drill_radius(
                        _ev, used_via_drill) + hole_to_hole_clearance
                    if math.hypot(vx - _ev.x, vy - _ev.y) < _lim:
                        _near = _ev
                        break
                if _near is None or (abs(_near.x - vx) < 1e-6
                                     and abs(_near.y - vy) < 1e-6):
                    _kept_vias.append((vx, vy))
                    continue
                _lys = set()
                for k in range(len(route_points) - 1):
                    x1, y1, l1 = route_points[k]
                    x2, y2, l2 = route_points[k + 1]
                    if (abs(x1 - vx) < 1e-6 and abs(y1 - vy) < 1e-6) or \
                            (abs(x2 - vx) < 1e-6 and abs(y2 - vy) < 1e-6):
                        _lys.add(l1)
                        _lys.add(l2)
                for _l in _lys:
                    _extra_conn.append(((vx, vy), (_near.x, _near.y), _l))
            via_positions = _kept_vias
            _via_keys = {(round(vx, 3), round(vy, 3)) for vx, vy in via_positions}
            route_points = _merge_collinear(route_points, keep=_via_keys)
            # #495/#496: the width ladder validates the route IT produced, which
            # is not always the route that ships (degenerate re-route, exact-fill
            # tier, unvalidated weld connectors). Re-check the exact copper about
            # to be written and step the width back down if it does not clear.
            used_width = clamp_emitted_width(
                route_points, _extra_conn, used_width, config.track_width,
                pcb_data, net_id, config)
            # Even at the nominal width the copper can graze: a `force_raw`
            # retry seeds the A* on KiCad's RAW reported point, and a
            # source/target cell is exemption-cleared in the obstacle map, so
            # the first segment out of that seed can sit inside the clearance
            # floor no matter how thin it is (rp2350: a GND link seeded 0.1414
            # from a +1V1 diagonal needing 0.1662, a 25um graze that survived
            # every width rung). Nothing thinner is left to fall back to, and
            # nudge_grazing_microshift rightly refuses to move the seed vertex
            # because that would detach the link from the island it must bond
            # to -- so DECLINE the link. KiCad already reports it unconnected;
            # shipping a short in its place trades a ratsnest line for a DRC
            # violation, which is the wrong way round (same call as #396's
            # rescue: decline cleanly rather than ship a false connection).
            if not emitted_copper_clear(route_points, _extra_conn, used_width,
                                        pcb_data, net_id, config):
                print(f"    {net_name}: ({ax:.2f},{ay:.2f})<->({bx:.2f},{by:.2f})"
                      f"  DECLINED (copper would violate clearance at "
                      f"{used_width:.4g}mm; left unconnected)")
                failed += 1
                continue
            n_segs = 0
            # #1169: wide where the net's own width fits, narrow at the pinch.
            _legs = widen_link_legs(route_points, used_width, pcb_data,
                                    net_id, config)
            for x1, y1, x2, y2, l1, _lw in _legs:
                _sobj = _Seg(start_x=x1, start_y=y1, end_x=x2, end_y=y2,
                             width=_lw, layer=l1, net_id=net_id)
                _sexpr = generate_segment_sexpr(
                    (x1, y1), (x2, y2), _lw, l1, net_id,
                    net_name if v10 else None)
                if not _seg_dedup.try_emit(
                    net_id, l1, x1, y1, x2, y2, _lw, _sexpr,
                    new_sexprs, pcb_data=pcb_data,
                    emitted_segments=emitted_segments, seg_obj=_sobj,
                ):
                    continue
                pcb_data.segments.append(_sobj)
                emitted_segments.append(_sobj)
                n_segs += 1
            for (p1, p2, _l) in _extra_conn:
                _cobj = _Seg(start_x=p1[0], start_y=p1[1],
                             end_x=p2[0], end_y=p2[1],
                             width=used_width, layer=_l, net_id=net_id)
                _sexpr = generate_segment_sexpr(
                    p1, p2, used_width, _l, net_id,
                    net_name if v10 else None)
                if not _seg_dedup.try_emit(
                    net_id, _l, p1[0], p1[1], p2[0], p2[1], used_width, _sexpr,
                    new_sexprs, pcb_data=pcb_data,
                    emitted_segments=emitted_segments, seg_obj=_cobj,
                ):
                    continue
                pcb_data.segments.append(_cobj)
                emitted_segments.append(_cobj)
                n_segs += 1
            for vx, vy in via_positions:
                new_sexprs.append(generate_via_sexpr(
                    vx, vy, used_via_size, used_via_drill,
                    ['F.Cu', 'B.Cu'], net_id,
                    net_name=net_name if v10 else None,
                    tenting_attrs=_new_via_attrs,
                    via_type=None))   # a via the oracle adds: through
            if via_positions and used_via_size < config.via_size - 1e-9:
                # #1170: a smaller via is a descent, disclosed in
                # design_rules like every other site's.
                try:
                    from fab_tiers import note_narrowing
                    note_narrowing(net_id, 'via_diameter', config.via_size,
                                   used_via_size, 'oracle reconnect',
                                   count=len(via_positions), net_name=net_name)
                except Exception:                           # noqa: BLE001
                    pass
            # Same-round visibility (cross-net short fix): later links in
            # this round rebuild their obstacle maps from pcb_data, so the
            # copper just routed must exist there -- two different-net links
            # squeezing through one congested pocket otherwise cross.
            # (_legs objects appended inline above with _seg_dedup tracking)
            for vx, vy in via_positions:
                _vobj = _Via(x=vx, y=vy, size=used_via_size,
                             drill=used_via_drill,
                             layers=['F.Cu', 'B.Cu'],
                             net_id=net_id)
                pcb_data.vias.append(_vobj)
                emitted_vias.append(_vobj)
            _ws = sorted({round(_l[5], 4) for _l in _legs}) or [used_width]
            print(f"    {net_name}: ({ax:.2f},{ay:.2f})<->({bx:.2f},{by:.2f})"
                  f"  OK {n_segs} seg(s), {len(via_positions)} via(s), "
                  f"w={_ws[0]:.2f}mm" + (f"..{_ws[-1]:.2f}mm" if len(_ws) > 1 else ''))
            # #1033/#1169: say so when the link ships below the net's own
            # requested width (a power net's --power-nets-widths), from what
            # actually ships -- either tier.
            try:
                from fab_tiers import note_narrowing
                note_narrowing(net_id, 'track_width',
                               config.get_net_track_width(net_id, config.layers[0]),
                               _ws[0], 'oracle reconnect')
            except Exception:                               # noqa: BLE001
                pass
            # Report the WELD, not just the intent. The per-link callback
            # above fires BEFORE the route and never says what happened, so a
            # GUI user watching a long leg sees "routing GND link (k/N)" and
            # no evidence any copper landed -- the counter moves, the outcome
            # never appears. This is the only place a weld is confirmed.
            if progress_callback:
                progress_callback(_w_idx + 1, len(work),
                                  f"KiCad-oracle round {rnd + 1}: welded "
                                  f"{net_name} ({n_segs} seg, "
                                  f"{len(via_positions)} via)")
            if n_segs > 0 or via_positions:
                routed += 1
                progress = True
            else:
                failed += 1

        if _seg_dedup.strip_existing or _seg_dedup.strip_temp_only:
            from kicad_writer import remove_segments_from_content as _rm_segs_dedup
            _end_net_map = {_nid: _n.name for _nid, _n in pcb_data.nets.items()} if v10 else None
            if _seg_dedup.strip_existing:
                _end_unmatched = []
                content, _n_strip_dup = _rm_segs_dedup(
                    content, _seg_dedup.strip_existing,
                    net_id_to_name=_end_net_map,
                    unmatched_out=_end_unmatched, match_width=True)
                if _n_strip_dup:
                    content_dirty = True
                    _end_unm_ids = {id(x) for x in _end_unmatched}
                    removed_board_segments.extend(
                        x for x in _seg_dedup.strip_existing if id(x) not in _end_unm_ids
                    )
            if _seg_dedup.strip_temp_only:
                content, _n_strip_tmp = _rm_segs_dedup(
                    content, _seg_dedup.strip_temp_only,
                    net_id_to_name=_end_net_map, match_width=True)
                if _n_strip_tmp:
                    content_dirty = True
        _note_net_names(pcb_data)   # #1133: this round's ids, by name
        if new_sexprs or content_dirty:
            if new_sexprs:
                idx = content.rfind(')')
                # '\n'-join + trailing '\n' (#523), same as the flush above.
                content = (content[:idx] + '\n'.join(new_sexprs) + '\n'
                           + content[idx:])
            import hashlib as _hl_ko1
            _ko1_bytes = content.encode('utf-8')
            with open(board_file, 'wb') as f:
                f.write(_ko1_bytes)
                f.flush()
                _ko1_st = os.fstat(f.fileno())
            oracle_reconnect._last_write_meta = {
                'alias_abs': os.path.abspath(board_file),
                'dev_ino': (_ko1_st.st_dev, _ko1_st.st_ino),
                'stat_sig': (_ko1_st.st_dev, _ko1_st.st_ino, _ko1_st.st_size, _ko1_st.st_mtime_ns, _ko1_st.st_ctime_ns),
                'digest': _hl_ko1.sha256(_ko1_bytes).hexdigest(),
            }
            _last_cli_links = None  # board mutated: invalidate prior CLI snapshot (#34)
        _obs_memo.clear()
        _rung_obs_memo.clear()
        _island_cache.clear()
        _comp_memo.clear()
        if not progress:
            break
    else:
        # ran all rounds; get the final count (same source as the rounds)
        # Issue #34: when kicad_cli is available, also fetch the pure kicad-cli DRC
        # count in parallel with exact_unconnected so the end-of-run summary reports
        # the exact KiCad unconnected count without a separate DRC pass.
        links = None
        _final_cli_pre = None
        if not env_knobs.LEGACY_ORACLE:
            try:
                from kicad_exact_fill import exact_unconnected
                if env_knobs.ORACLE_UNION and kicad_cli and not _timed_out:
                    import concurrent.futures as _cf_fin
                    with _cf_fin.ThreadPoolExecutor(max_workers=2) as _ex_fin:
                        _f_ex = _ex_fin.submit(exact_unconnected, board_file, names, project_from=project_from)
                        _f_cl = _ex_fin.submit(kicad_unconnected, board_file, kicad_cli, timed_out=_timed_out, target_nets=names)
                        links = _f_ex.result()
                        _final_cli_pre = _f_cl.result()
                else:
                    links = exact_unconnected(board_file, names,
                                              project_from=project_from)
            except Exception:
                links = None
        if _final_cli_pre is not None:
            _last_cli_links = _final_cli_pre
        if links is None:
            links = (_final_cli_pre if _final_cli_pre is not None
                     else kicad_unconnected(board_file, kicad_cli,
                                            timed_out=_timed_out,
                                            target_nets=names))
            if links is not None:
                _last_cli_links = links
        if links is not None:
            remaining = len([l for l in links if l[0] in names])
        else:
            # A FAILED fetch is not an all-clear (audit finding). Without
            # this the caller sees remaining_links == [] -- empty, not None --
            # and route.py's `_has_custody = (_rl9 is None and remaining > 0)
            # or bool(_rl9)` reads falsy-not-None as "no links left", then
            # declares `_zone_complete9 = set(_zna)`: EVERY zone net marked
            # hands-off for the final reconciliation on the strength of a
            # tool failure. The flag exists precisely to stop that; this is
            # the one exit that forgot to set it.
            _links_unavailable = True

    # DEBRIS PASS (quickfeather XTAL_O class): remaining links on ANY net --
    # including nets outside this pass's scope -- whose cluster is pad-less
    # stranded copper. Deletion only, never routing (foreign nets belong to
    # their own steps; deleting provably-dead copper is net-safe): the
    # fragment is invisible to the pads-only "connected" verdict, protected
    # as input copper by every cleanup, so nothing else will EVER touch it
    # and KiCad demands the link on every future run.
    _debris_resolved = set()
    # Bind the board this pass reads (#678 fix-up). The rounds loop binds
    # pcb_data / name_to_id at the top of each round it RUNS, so on the
    # round-0 exit ("KiCad reports all processed nets complete") neither was
    # ever bound -- and `if links` below is true whenever the unioned link
    # report names ANY other net (an unrouted signal net, say). The block
    # then died on an unbound local, and because the plane finalize wraps
    # this whole call in one try, the FINALIZE died with it: "plane finalize
    # pass FAILED: cannot access local variable 'name_to_id'", every zone
    # net left unverified, custody empty. Reproduced on the #678 fixture (a
    # complete GND pour beside eight unrouted signal nets).
    if links and rounds == 0:
        pcb_data = parse_kicad_pcb(board_file)
        name_to_id = {net.name: nid for nid, net in pcb_data.nets.items()}
        _install_net_maps(pcb_data)
    # NOT `if rounds and links` (#659 audit): `rounds` counts rounds the weld
    # loop ran on ITS OWN scope nets, and it is 0 whenever those were already
    # complete -- the common healthy case. daisho step 9 printed "KiCad
    # reports all processed nets complete", swept nothing, and shipped a
    # 7.35mm pad-less fragment that then survived eleven chain steps. Debris
    # deletion has nothing to do with whether the weld had work to do.
    if links:
        _stranded_deleted = 0
        _content2 = None
        for lk in links:
            _lnet = lk[0]
            _lax, _lay = lk[1][0], lk[1][1]
            _lbx, _lby = lk[2][0], lk[2][1]
            _lnid = name_to_id.get(_lnet)
            if _lnid is None:
                continue
            _del = _delete_stranded_link_fragment(
                pcb_data, _lnid, (_lax, _lay), (_lbx, _lby))
            if not _del:
                continue
            _dsegs, _dvias = _del
            from kicad_writer import (remove_segments_from_content,
                                      remove_vias_from_content)
            if _content2 is None:
                with open(board_file, 'r', encoding='utf-8') as f:
                    _content2 = f.read()
                _v10_debris = board_uses_name_nets(_content2)
            _nm_map = {_lnid: _lnet} if _v10_debris else None
            _content2, _n1 = remove_segments_from_content(
                _content2, _dsegs, net_id_to_name=_nm_map)
            if _dvias:
                _content2, _n2 = remove_vias_from_content(
                    _content2, _dvias, net_id_to_name=_nm_map)
            _ds = {id(x) for x in _dsegs}
            _dv = {id(x) for x in _dvias}
            pcb_data.segments[:] = [s for s in pcb_data.segments
                                    if id(s) not in _ds]
            pcb_data.vias[:] = [v for v in pcb_data.vias if id(v) not in _dv]
            # #508 finding 15: a deleted fragment can include copper this
            # oracle run emitted in an earlier round -- the GUI applies the
            # returned new_segments/new_vias to the live board, so leaving
            # the deleted objects in the emit lists ships copper pcb_data
            # (and the file, stripped above) no longer has.
            emitted_segments[:] = [s for s in emitted_segments
                                   if id(s) not in _ds]
            emitted_vias[:] = [v for v in emitted_vias if id(v) not in _dv]
            removed_board_segments.extend(_dsegs)
            removed_board_vias.extend(_dvias)
            _stranded_deleted += 1
            print(f"    {_lnet}: link resolved by deleting stranded "
                  f"pad-less fragment ({len(_dsegs)} seg(s), "
                  f"{len(_dvias)} via(s))")
            if _lnet in names:
                remaining = max(0, remaining - 1)
                _debris_resolved.add(id(lk))
        if _content2 is not None:
            import hashlib as _hl_ko2
            _ko2_bytes = _content2.encode('utf-8')
            with open(board_file, 'wb') as f:
                f.write(_ko2_bytes)
                f.flush()
                _ko2_st = os.fstat(f.fileno())
            oracle_reconnect._last_write_meta = {
                'alias_abs': os.path.abspath(board_file),
                'dev_ino': (_ko2_st.st_dev, _ko2_st.st_ino),
                'stat_sig': (_ko2_st.st_dev, _ko2_st.st_ino, _ko2_st.st_size, _ko2_st.st_mtime_ns, _ko2_st.st_ctime_ns),
                'digest': _hl_ko2.sha256(_ko2_bytes).hexdigest(),
            }
            _last_cli_links = None  # board mutated: invalidate prior CLI snapshot (#34)
            if env_knobs.ORACLE_UNION and kicad_cli and not _timed_out:
                _post_debris_cli = kicad_unconnected(
                    board_file, kicad_cli, timed_out=_timed_out, target_nets=names)
                if _post_debris_cli is not None:
                    _last_cli_links = _post_debris_cli
        _note_net_names(pcb_data)   # #1133

    # #1133: hand every returned object back on the CALLER's net ids. The
    # GUI applies them to its live board by id (SetNetCode), and the staged
    # save's parse numbers nets afresh, so a parse id there is another net.
    _out_lists = (emitted_segments, emitted_vias, removed_board_segments,
                  removed_board_vias)
    if net_ids_by_name is not None:
        _dropped_ids = 0
        for _lst in _out_lists:
            _keep = []
            for _o in _lst:
                _cid = net_ids_by_name.get(_obj_net_names.get(id(_o)))
                if _cid is None:
                    _dropped_ids += 1
                    continue
                _o.net_id = _cid
                _keep.append(_o)
            _lst[:] = _keep
        if _dropped_ids:
            print(f"  KiCad-oracle recheck: {_dropped_ids} returned copper "
                  f"item(s) whose net the caller's board does not carry -- "
                  f"dropped from the result, not shipped on a guessed net")

    _kdrc_by_net = None
    _kdrc_total = None
    if _last_cli_links is not None:
        _kdrc_by_net = {}
        for _lk34 in _last_cli_links:
            _n34 = _lk34[0]
            if _n34 in names:
                _kdrc_by_net[_n34] = _kdrc_by_net.get(_n34, 0) + 1
        _kdrc_by_net = dict(sorted(_kdrc_by_net.items()))
        _kdrc_total = sum(_kdrc_by_net.values())

    if rounds and remaining > 0:
        _xb = f" ({cross_board} cross-board exempt)" if cross_board else ""
        if _kdrc_total is not None and _kdrc_total != remaining:
            _kb = ", ".join(f"{k}: {v}" for k, v in _kdrc_by_net.items())
            _kb_s = f" ({_kb})" if _kb else ""
            print(f"  KiCad-oracle recheck: {remaining} exact-fill/union link(s) "
                  f"[{_kdrc_total} kicad-cli DRC item(s){_kb_s}] still "
                  f"unconnected after {rounds} round(s){_xb}")
        else:
            print(f"  KiCad-oracle recheck: {remaining} link(s) still "
                  f"unconnected per KiCad after {rounds} round(s){_xb}")
    return {'available': True,
            'reason': 'timed_out' if _timed_out else 'ok',
            # A leg that RAN but lost its kicad-cli source to the clock part
            # way through is not the same as one that ran clean, and the
            # difference was previously invisible to every consumer.
            'why': ('kicad-cli DRC timed out during this call; the remaining '
                    'rounds used the exact-fill source only'
                    if _timed_out else 'the oracle ran'),
            'rounds': rounds, 'links_routed': routed,
            'links_failed': failed, 'remaining': remaining,
            'kicad_drc_unconnected': _kdrc_total,
            'kicad_drc_unconnected_by_net': _kdrc_by_net,
            # Duplicate work entries dropped before the link loop -- disclosed
            # rather than silently swallowed, since `links_failed` used to
            # carry them (one link counted once per duplicate).
            'collapsed_duplicate_links': collapsed_dups,
            # #562 order swap: the FINAL flagged links with net names, so the
            # caller can scope custody to exactly the stubborn nets and keep
            # the reconcile's hands off KiCad-verified-complete plane nets
            # (ux pf7: a stale failure bucket re-touched gate-connected +3V3
            # and broke it).
            'remaining_links': (None if _links_unavailable else
                                [l for l in (links or [])
                                 if l[0] in names
                                 and id(l) not in _debris_resolved
                                 and _link_key(l) not in exempt_keys]),
            'cross_board': cross_board,
            'new_segments': emitted_segments, 'new_vias': emitted_vias,
            # #508 finding 15: stranded-fragment copper deleted from the
            # file/pcb_data; a live-board caller must delete it too.
            'removed_segments': removed_board_segments,
            'removed_vias': removed_board_vias}


_ORACLE_RAW_COPPER_KEYS = ('new_segments', 'new_vias', 'removed_segments', 'removed_vias')


def _json_safe_oracle_val(v, _seen=None):
    """Recursively coerce any non-JSON-native container/value in an oracle
    summary dict so `JSON_ORACLE:` serialization never silently fails (#55).
    Normalizes non-finite floats to None, breaks cycles, deterministically
    orders sets, and avoids silent key collisions (Wave 75 Codex M3)."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, (dict, list, tuple, set, frozenset)):
        if _seen is None:
            _seen = set()
        _vid = id(v)
        if _vid in _seen:
            return '<cycle>'
        _seen.add(_vid)
        try:
            if isinstance(v, dict):
                out = {}
                for k, val in v.items():
                    if isinstance(k, str):
                        out[k] = _json_safe_oracle_val(val, _seen)
                for k, val in v.items():
                    if not isinstance(k, str):
                        sk = str(k)
                        if sk in out:
                            _n = 1
                            while f"{sk}__{type(k).__name__}_{_n}" in out:
                                _n += 1
                            sk = f"{sk}__{type(k).__name__}_{_n}"
                        out[sk] = _json_safe_oracle_val(val, _seen)
                return out
            if isinstance(v, (set, frozenset)):
                items = [_json_safe_oracle_val(x, _seen) for x in v]
                items.sort(key=lambda x: (type(x).__name__, repr(x)))
                return items
            return [_json_safe_oracle_val(x, _seen) for x in v]
        finally:
            _seen.discard(_vid)
    return str(v)


def serialize_oracle_summary(orc: dict) -> str:
    """Serialize `oracle_reconnect` summary dict to strict compact JSON for the
    `JSON_ORACLE:` log line (GitHub #55). Excludes raw copper object lists
    (`new_segments`, `new_vias`, `removed_segments`, `removed_vias`) that
    contain non-JSON `Segment`/`Via` dataclasses and records explicit counts."""
    import json as _json_orc
    if not isinstance(orc, dict):
        return _json_orc.dumps(
            {
                'available': False,
                'reason': 'invalid_result',
                'why': f'expected dict from oracle_reconnect, got {type(orc).__name__}',
            },
            allow_nan=False,
        )
    _seen = {id(orc)}
    payload = {}
    for k, v in orc.items():
        if k in _ORACLE_RAW_COPPER_KEYS:
            continue
        if isinstance(k, str):
            payload[k] = _json_safe_oracle_val(v, _seen)
    for k, v in orc.items():
        if k in _ORACLE_RAW_COPPER_KEYS or isinstance(k, str):
            continue
        sk = str(k)
        if sk in payload:
            _n = 1
            while f"{sk}__{type(k).__name__}_{_n}" in payload:
                _n += 1
            sk = f"{sk}__{type(k).__name__}_{_n}"
        payload[sk] = _json_safe_oracle_val(v, _seen)
    if 'removed_segments' in orc:
        _rs = orc.get('removed_segments')
        payload['removed_segments_count'] = len(_rs) if hasattr(_rs, '__len__') else 0
    if 'removed_vias' in orc:
        _rv = orc.get('removed_vias')
        payload['removed_vias_count'] = len(_rv) if hasattr(_rv, '__len__') else 0
    return _json_orc.dumps(payload, allow_nan=False)

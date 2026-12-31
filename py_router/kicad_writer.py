"""
KiCad PCB Writer - Writes routing results to .kicad_pcb files.
"""
from __future__ import annotations

import re
import uuid
from typing import List, Dict, Tuple, Optional

from kicad_parser import Pad, is_kicad_10, _unescape_kicad_string
from routing_utils import pos_key, POSITION_DECIMALS
from geometry_utils import PARTIAL_VIA_TYPES


def _escape_net_name(name: Optional[str]) -> Optional[str]:
    """Escape a net name for a quoted KiCad S-expr token — the exact inverse of
    kicad_parser._unescape_kicad_string (backslash then quote).

    The parser stores each net's DISPLAY name unescaped, but keys name-based net
    dedup on the RAW file text (kicad_parser.extract_nets). So a net whose name
    contains a literal backslash or quote -- e.g. `/GPIO24\\SPI1_RX(MISO)` -- must
    be re-escaped on write, or route.py emits `(net "/GPIO24\\SPI1...")` with a
    SINGLE backslash where the original board had it DOUBLE-escaped. The two raw
    tokens then parse to two different synthetic net_ids for one net, so the
    routed segment lands on a duplicate net and check_drc flags a phantom
    pad-segment/via short against the pad (still on the original id). Compounds
    every route.py step (issue #312, neo6502). Escape backslash FIRST, then quote.
    """
    if name is None:
        return None
    return name.replace('\\', '\\\\').replace('"', '\\"')


def move_copper_text_to_silkscreen(content: str) -> str:
    """
    Move gr_text elements from copper layers to silkscreen layers.

    Text on F.Cu is moved to F.SilkS, text on B.Cu is moved to B.SilkS.
    This prevents text from interfering with routing while preserving it visually.

    Args:
        content: Raw PCB file content

    Returns:
        Modified content with text layers changed
    """
    count = 0

    # Find all gr_text blocks by finding "(gr_text" and matching to closing paren
    i = 0
    result_parts = []
    last_end = 0

    while True:
        # Find next gr_text
        start = content.find('(gr_text', i)
        if start == -1:
            break

        # Find the matching closing paren by counting nesting
        depth = 0
        end = start
        for j in range(start, len(content)):
            if content[j] == '(':
                depth += 1
            elif content[j] == ')':
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break

        # Extract the gr_text block
        block = content[start:end]

        # Check if it's on F.Cu or B.Cu
        layer_match = re.search(r'\(layer\s+"(F\.Cu|B\.Cu)"\)', block)
        if layer_match:
            layer = layer_match.group(1)
            new_layer = 'F.SilkS' if layer == 'F.Cu' else 'B.SilkS'
            new_block = block.replace(f'(layer "{layer}")', f'(layer "{new_layer}")')

            # Add content before this block, then the modified block
            result_parts.append(content[last_end:start])
            result_parts.append(new_block)
            last_end = end
            count += 1

        i = end

    # Add remaining content
    result_parts.append(content[last_end:])

    if count > 0:
        print(f"  Moved {count} text element(s) from copper layers to silkscreen")

    return ''.join(result_parts)


# Graphic primitives that make up copper logos/artwork (no net). Functional copper
# is zones / segments / vias / pads — never standalone graphics — so moving these
# off copper is safe and only affects decoration.
#
# ...with ONE exception, #908: a footprint's own `fp_*` copper (a SOT89 tab, a
# PCB antenna, a solder-jumper bridge) IS functional, and the net guard below
# cannot see that, because a footprint shape cannot carry a `(net ...)` in
# KiCad at all. The tags stay listed -- they are still handled -- but the
# DECISION is now owner-aware: see `footprint_copper_is_functional`.
#: The footprint tags the PARSER models as copper (kicad_parser._FP_SHAPE_TAGS).
#: The keep decision below is scoped to exactly these: `fp_curve` is in the tag
#: list above but the parser emits nothing for it, so keeping one on copper
#: would leave it UNMODELLED there -- strictly worse than #146's relocation,
#: and reported to the user as successfully "kept". Keep the two lists in step.
_FP_MODELLED_TAGS = ('fp_poly', 'fp_line', 'fp_arc', 'fp_rect', 'fp_circle')

_COPPER_GRAPHIC_TAGS = (
    'fp_poly', 'gr_poly', 'fp_line', 'gr_line', 'fp_circle', 'gr_circle',
    'fp_arc', 'gr_arc', 'fp_rect', 'gr_rect', 'fp_curve', 'gr_curve',
)


def strip_zero_length_edge_cuts(content: str) -> str:
    """Drop null-length Edge.Cuts primitives from board content.

    A segment whose start equals its end draws nothing and mills nothing, but
    KiCad treats it as a MALFORMED OUTLINE: it reports one `invalid_outline`
    violation per occurrence ("segment has null or very small length: 0 nm") and
    then grinds. Measured on the pinci corpus board, which carries 335 of them
    (12 board-level, 323 inside footprints):

        kicad-cli pcb drc, as-is                    656 s
        kicad-cli pcb drc, --refill-zones           543 s
        kicad-cli pcb drc, these primitives removed 2.7 s      (~280x)

    with the real findings unchanged -- the 199 phantom invalid_outline vanish
    and every other violation is byte-identical (shorting_items 8->8,
    solder_mask_bridge 16->16, unconnected 101->101).

    Applied on WRITE, beside move_copper_*_to_silkscreen, because our writers
    copy the input file's text: without this, garbage in the user's source
    passes straight through into the routed board we hand back, and THEIR KiCad
    DRC pays the same cost. The read side already tolerates these (see the
    degenerate-line guard in kicad_parser._extract_board_contours), so this is
    purely about not propagating them.

    Deliberately ONLY the zero-length class. Repairing genuinely OPEN outlines
    (bridging gaps, culling fragments) is a real geometry change that made DRC
    worse on both corpus boards that needed it, and stays opt-in in
    tests/stress/fix_outline_gaps.py.
    """
    removed = 0
    out = []
    i = 0
    for m in re.finditer(r'\((gr_line|fp_line)\b', content):
        if m.start() < i:
            continue
        s0 = m.start()
        depth = 0
        end = None
        for j in range(s0, min(s0 + 4000, len(content))):
            if content[j] == '(':
                depth += 1
            elif content[j] == ')':
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
        if end is None:
            continue
        blk = content[s0:end]
        if '"Edge.Cuts"' in blk:
            a = re.search(r'\(start ([-\d.]+) ([-\d.]+)\)', blk)
            b = re.search(r'\(end ([-\d.]+) ([-\d.]+)\)', blk)
            if a and b and float(a.group(1)) == float(b.group(1)) \
                    and float(a.group(2)) == float(b.group(2)):
                out.append(content[i:s0])
                i = end
                removed += 1
    if not removed:
        return content
    out.append(content[i:])
    print(f"Dropped {removed} zero-length Edge.Cuts primitive(s) "
          f"(KiCad grades these as invalid_outline and slows to a crawl)")
    return ''.join(out)


def _functional_footprint_spans(content: str):
    """`[(start, end)]` of every footprint block whose copper this tool must
    not relocate -- i.e. every footprint that has pads (#908).

    Byte spans rather than references, because the caller works on raw text
    offsets and a reference cannot say WHICH block on a board that spells one
    reference twice.
    """
    if '(fp_' not in content:
        return []
    from kicad_parser import (_footprint_blocks_by_key, footprint_pad_count,
                              footprint_copper_is_functional)
    from kicad_parser import release_text_caches
    spans = []
    for start, end, _key in _footprint_blocks_by_key(content):
        if footprint_copper_is_functional(
                footprint_pad_count(content[start:end])):
            spans.append((start, end))
    release_text_caches()
    return spans


def _in_any_span(pos: int, spans) -> bool:
    """Is `pos` inside one of `spans`? Linear; the list is one entry per
    pad-bearing footprint and the caller asks once per graphic primitive."""
    for a, b in spans:
        if a <= pos < b:
            return True
    return False


def move_copper_graphics_to_silkscreen(content: str) -> str:
    """Move graphic primitives (logos / artwork drawn as polys, lines, arcs, ...)
    from copper layers to silkscreen, mirroring move_copper_text_to_silkscreen:
    F.Cu -> F.SilkS, B.Cu -> B.SilkS.

    Only NET-LESS copper graphics (e.g. a copper OSHW logo, net 0 / no net) are
    moved: unmodelled by the router, plane pours and routed copper run straight
    over them and short (orangecrab: one F.Cu logo shorted ~30 plane traces/vias);
    relocating to silkscreen preserves them visually while taking them out of
    copper. A NET-TIED copper graphic is real functional copper (#337 models it
    as an immutable obstacle and DRC treats it as copper) and is LEFT IN PLACE --
    moving it would delete a real connection.

    #908: that net guard is a NO-OP for footprint shapes, because a footprint
    shape cannot carry a `(net ...)` in KiCad -- so until now EVERY `fp_*`
    copper shape was relocated, and the corpus says what that costs: esp_prog
    1, watchy 12, tigard 1, ulx3s 6, orangecrab_ext_pll 4 shapes moved off
    copper on every single write. watchy's is a PCB antenna; esp_prog's is the
    SOT89 tab under U2. Deleting a component's own land-pattern copper from a
    board this tool was asked to route is not a routing decision to make.

    The owner decides instead (`footprint_copper_is_functional`): a footprint
    WITH pads owns functional copper, which stays and is now modelled by the
    parser; a footprint with NO pads is a logo, which keeps #146's treatment
    exactly. Board-level `gr_*` is untouched by this change.
    """
    kept = 0
    count = 0
    for tag in _COPPER_GRAPHIC_TAGS:
        # RECOMPUTED per tag pass, not hoisted: this loop rewrites `content`
        # at the end of every iteration and each relocation grows the text by
        # 3 bytes (F.Cu -> F.SilkS), so spans taken once from the original
        # text drift out of alignment from the second tag onward. Measured:
        # past ~33 relocated board-level logos a pad-bearing footprint's own
        # land-pattern copper was relocated anyway -- the exact deletion this
        # gate exists to stop, and silently, because the "Kept ..." line
        # drifts away with it.
        _keep_spans = _functional_footprint_spans(content)
        token = '(' + tag
        tlen = len(token)
        result_parts = []
        last_end = 0
        i = 0
        while True:
            start = content.find(token, i)
            if start == -1:
                break
            # Require a token boundary so '(gr_line' doesn't match '(gr_linex'.
            nxt = content[start + tlen: start + tlen + 1]
            if nxt and (nxt.isalnum() or nxt == '_'):
                i = start + tlen
                continue
            depth = 0
            end = start
            for j in range(start, len(content)):
                if content[j] == '(':
                    depth += 1
                elif content[j] == ')':
                    depth -= 1
                    if depth == 0:
                        end = j + 1
                        break
            block = content[start:end]
            layer_match = re.search(r'\(layer\s+"(F\.Cu|B\.Cu)"\)', block)
            # #337: a NET-TIED copper graphic is FUNCTIONAL copper (the router
            # models it as an immutable obstacle and check_drc treats it as
            # copper) -- relocating it to silk would DELETE a real connection and
            # re-expose the shorts #337 catches. Only net-less decoration (a
            # copper logo, net 0 / no net) is safe to move off copper.
            net_match = re.search(r'\(net\s+(\d+)(?:\s+"([^"]*)")?\)', block)
            net_tied = net_match and (int(net_match.group(1)) != 0
                                      or (net_match.group(2) or '') != '')
            # #369 A6: KiCad 10 boards reference nets by NAME only -- the
            # numeric-first regex missed (net "GND") entirely, classing real
            # net-tied copper as decoration and deleting the connection the
            # router still models (#337 immutable-copper class).
            if not net_tied:
                name_match = re.search(r'\(net\s+"((?:[^"\\]|\\.)*)"\)', block)
                net_tied = bool(name_match and name_match.group(1) != '')
            if (layer_match and not net_tied and tag in _FP_MODELLED_TAGS
                    and _in_any_span(start, _keep_spans)):
                # #908: this footprint has pads, so its copper is the part's
                # own land pattern, not decoration. Leave it on copper -- the
                # parser models it, so nothing routes over it any more.
                kept += 1
                layer_match = None
            if layer_match and not net_tied:
                layer = layer_match.group(1)
                new_layer = 'F.SilkS' if layer == 'F.Cu' else 'B.SilkS'
                block = block.replace(f'(layer "{layer}")', f'(layer "{new_layer}")')
                count += 1
            result_parts.append(content[last_end:start])
            result_parts.append(block)
            last_end = end
            i = end
        result_parts.append(content[last_end:])
        content = ''.join(result_parts)

    if count > 0:
        print(f"  Moved {count} copper graphic(s)/logo(s) to silkscreen")
    if kept > 0:
        # Disclose what was KEPT, not only what was moved: this copper used to
        # disappear from the deliverable silently (#908).
        print(f"  Kept {kept} footprint copper shape(s) on copper "
              f"(a part's own land pattern, not decoration)")

    return content


def _validate_item_uuid(item_uuid: str = None) -> str:
    """Return a validated S-expression-safe UUID/identifier or allocate a fresh UUID4 (Codex P82-H5, P83-M6)."""
    if item_uuid is None or item_uuid == '':
        return str(uuid.uuid4())
    if not isinstance(item_uuid, str):
        raise ValueError(f"Unsafe or malformed S-expression item_uuid: {item_uuid!r}")
    # Codex P83-M6: validate BEFORE any stripping so leading/trailing whitespace
    # cannot silently diverge between live copper objects and serialized S-exprs!
    if any((c.isspace() or c in '"\\()' or ord(c) < 0x20 or ord(c) == 0x7f) for c in item_uuid):
        raise ValueError(f"Unsafe or malformed S-expression item_uuid: {item_uuid!r}")
    return item_uuid


def generate_segment_sexpr(start: Tuple[float, float], end: Tuple[float, float],
                           width: float, layer: str, net_id: int,
                           net_name: str = None, locked: bool = False,
                           item_uuid: str = None) -> str:
    """Generate KiCad S-expression for a track segment.

    Args:
        net_name: If provided, output KiCad 10 format (net "name") instead of (net id).
        locked: If True, emit ``(locked yes)`` so locked segments round-trip faithfully (Codex P74-M1).
    """
    net_str = f'(net "{_escape_net_name(net_name)}")' if net_name is not None else f'(net {net_id})'
    locked_str = "\n\t\t(locked yes)" if locked else ""
    _u_emit = _validate_item_uuid(item_uuid)
    return f'''	(segment
		(start {start[0]:.6f} {start[1]:.6f})
		(end {end[0]:.6f} {end[1]:.6f})
		(width {width})
		(layer "{layer}"){locked_str}
		{net_str}
		(uuid "{_u_emit}")
	)'''


def generate_gr_line_sexpr(start: Tuple[float, float], end: Tuple[float, float],
                           width: float, layer: str) -> str:
    """Generate KiCad S-expression for a graphic line (for non-copper layers)."""
    return f'''	(gr_line
		(start {start[0]:.6f} {start[1]:.6f})
		(end {end[0]:.6f} {end[1]:.6f})
		(stroke
			(width {width})
			(type solid)
		)
		(layer "{layer}")
		(uuid "{uuid.uuid4()}")
	)'''


DEFAULT_VIA_TENTING = {'tenting': '(front yes) (back yes)'}

VIA_PROTECTION_TOKEN_ORDER = ('tenting', 'covering', 'plugging', 'capping', 'filling')




def via_protection_sexpr(tenting_attrs: dict = None,
                         net_name: str = None,
                         inherit_when_unspecified: bool = False) -> str:
    """The `(tenting ...)` / `(covering ...)` / ... fragment to emit for a via.

    `tenting_attrs` is a Via's parsed spec ({token: raw inner text}); passing it
    keeps what the board actually specified. Without one, NOTHING is emitted,
    in either dialect, so the via inherits the board's `(setup ...)` (see the
    comment below for why the old front+back default was retired). The one
    spec the tool itself decides is #962's Type VII on a via it added in a pad
    or paste opening, and that arrives here as an ordinary `tenting_attrs`
    (`fab_notes.via_protection_stamps`).

      a real spec, either way   -> emit it
      no spec                   -> emit NOTHING (the via inherits the board)

    `inherit_when_unspecified` no longer changes the output (#741 made
    inheriting the behaviour in all cases). Callers still pass True whenever
    they RE-PLACE a via -- rip-up, sub-grid nudge, tap relocation -- because it
    records at the call site that the via ALREADY EXISTED.

    A KEYWORD rather than a sentinel value, deliberately. A sentinel object has
    to survive being copied, and the copy idiom this repo actually uses for a
    spec is `dict(via.tenting_attrs or {})` (fanout_clearance.py, plane_io.py)
    -- which turns any dict-shaped sentinel back into a plain `{}` and silently
    restores the bug. Carrying the DECISION separately from the VALUE cannot be
    undone by copying the value.
    """
    # No spec -> emit NOTHING, in either dialect. The via then carries no
    # protection token, which in KiCad means `*_MODE_FROM_BOARD`: it follows the
    # board's own `(setup ...)` policy.
    #
    # This used to fall through to DEFAULT_VIA_TENTING on KiCad-10 output, and
    # that was wrong in KiCad's own terms. Probed against pcbnew 10.0.0: a via
    # left at FROM_BOARD serialises with NO token, and the token appears ONLY
    # when the via explicitly overrides -- so stamping one converted an
    # inheriting via into an OVERRIDE, which is not a thing this tool was ever
    # asked to decide.
    #
    # Measured cost of the old behaviour, over 886 corpus boards: three
    # (nanovoltmeter_marge, hexberry_fpga, pedal_404) declare
    # `(tenting (front no) (back no))` board-wide -- do not tent -- and every
    # via the tool added to them was stamped `(front yes) (back yes)`, silently
    # contradicting the board. Tenting a via meant to stay exposed is a fab
    # error, not a cosmetic one. On a board whose policy is KiCad's factory
    # default the two agree, which is why this hid for so long.
    #
    # `inherit_when_unspecified` is therefore now the behaviour in ALL cases.
    # The parameter is kept because callers pass it and it still records, at the
    # call site, that a via ALREADY EXISTED -- see generate_via_sexpr.
    spec = tenting_attrs if tenting_attrs else {}
    if not spec:
        return ""
    def _one(token: str, inner: str) -> str:
        # The parsed inner text keeps the source file's line breaks and tabs;
        # collapse them so the re-emitted token reads on one line. Same s-expr.
        inner = " ".join((inner or '').split())
        return f"({token} {inner})" if inner else f"({token})"

    parts = [_one(t, spec[t]) for t in VIA_PROTECTION_TOKEN_ORDER if t in spec]
    # Emit an unrecognised token rather than dropping it -- losing the spec is
    # the bug being fixed.
    parts += [_one(t, v) for t, v in spec.items()
              if t not in VIA_PROTECTION_TOKEN_ORDER]
    return "".join(f"\n\t\t{p}" for p in parts)


def stamp_via_protection_in_content(content: str, stamps_by_uuid: dict):
    """Insert a protection spec into the `(via ...)` blocks named by uuid (#962).

    `stamps_by_uuid` is {via uuid: {token: inner}}. The tokens are inserted
    where `generate_via_sexpr` writes them, just before the block's `(net ...)`.
    Only tokens the block does NOT already carry are inserted: a token in the
    file is the designer's or an earlier stamp and is never rewritten, so a
    tenting-only via gains just the capping/filling it lacked (the stamp rule,
    `fab_notes.via_protection_stamps`, has already declined any via that decides
    capping or filling itself). Blocks come from the parser's own
    paren-balanced `_via_blocks` scan, so a stamp cannot land in the wrong via
    (#748). Returns `(content, n_stamped)`.
    """
    if not stamps_by_uuid:
        return content, 0
    from kicad_parser import _via_blocks, _block_uuid, _via_spec_from_block
    # Codex P82-M5: use structural `_block_uuid` (handles `( uuid ...)` and `(  tstamp ...)`)
    # and structural `_via_spec_from_block` (ignores quoted net names containing fake tokens),
    # and locate the depth-1 `(net ...)` / `(uuid ...)` / `(tstamp ...)` insertion offset structurally!
    def _find_depth1_child_offset(blk: str, want_tags):
        n_b = len(blk)
        depth = 0
        in_str = False
        i = 0
        found = {}
        while i < n_b:
            c = blk[i]
            if in_str:
                if c == '\\':
                    i += 2
                    continue
                if c == '"':
                    in_str = False
                i += 1
                continue
            if c == '"':
                in_str = True
                i += 1
                continue
            if c == '#':
                while i < n_b and blk[i] not in '\r\n':
                    i += 1
                continue
            if c == '(':
                depth += 1
                if depth == 2:
                    p_t = i + 1
                    while p_t < n_b:
                        _cd1 = blk[p_t]
                        if _cd1 in ' \t\r\n':
                            p_t += 1
                        elif _cd1 == '#':
                            while p_t < n_b and blk[p_t] not in '\r\n':
                                p_t += 1
                        else:
                            break
                    q_t = p_t
                    while q_t < n_b and blk[q_t] not in ' \t\r\n()"#':
                        q_t += 1
                    tok = blk[p_t:q_t]
                    if tok in want_tags and tok not in found:
                        found[tok] = i
            elif c == ')':
                if depth > 0:
                    depth -= 1
            i += 1
        for wt in want_tags:
            if wt in found:
                return found[wt]
        return -1

    edits = []
    for start, blk in _via_blocks(content):
        bu = _block_uuid(blk)
        if not bu or bu not in stamps_by_uuid:
            continue
        existing_spec = _via_spec_from_block(blk)
        missing = {t: v for t, v in stamps_by_uuid[bu].items()
                   if t not in existing_spec}
        if not missing:
            continue
        k = _find_depth1_child_offset(blk, ('net', 'uuid', 'tstamp'))
        if k < 0:
            continue
        edits.append((start + k, via_protection_sexpr(missing).lstrip() + '\n\t\t'))
    if not edits:
        return content, 0
    out, pos = [], 0
    for at, text in sorted(edits):
        out.append(content[pos:at])
        out.append(text)
        pos = at
    out.append(content[pos:])
    return ''.join(out), len(edits)


def via_net_name(net_id: int, net_id_to_name: dict) -> Optional[str]:
    """This board's name for a net id, or None to mean "use the numeric dialect".

    THE one resolver for every via emit site (#749 D). `net_id_to_name` has no
    key `0` on any board -- `extract_nets` records `name_to_id[""] = 0` but never
    builds a Net for id 0 -- so a legitimate no-net via missed the lookup at
    every site and fell back to numeric. Measured: orangecrab_ext_pll resolves
    169 nets and has no key 0.

    That mattered more than a cosmetic dialect slip. `generate_via_sexpr` picks
    the net dialect from `net_name` and the protection tokens from
    `tenting_attrs` INDEPENDENTLY, so a numeric `(net N)` emitted alongside a
    spec used to be a shape `extract_vias` could not read back at all -- the
    barrel vanished from the model rather than merely losing its spec (#748,
    fixed in the parser; this keeps the writer from producing the shape in the
    first place). It also keeps a name-net board from acquiring numeric refs,
    the mixed-dialect state `tests/stress/fix_mixed_net_refs.py` exists to undo.

    An id the map genuinely does not know still answers None: that is a caller
    passing an id from another board, and guessing a name for it would be worse
    than the numeric ref.
    """
    if not net_id_to_name:
        return None
    name = net_id_to_name.get(net_id)
    return '' if name is None and net_id == 0 else name


def prevailing_via_protection(vias) -> Optional[dict]:
    """The protection spec most of a board's existing vias carry, or None.

    Used as the default for vias this tool ADDS, so a new via follows the
    board's own convention instead of a hardcoded front+back tenting (#489 §8).
    hackrf_one is the motivating case: all 498 of its vias explicitly declare
    covering/plugging/capping/filling = no, and the tool would have stamped
    tenting yes on every via it added to that board.

    Deterministic: ties break on the canonical spec text, not dict order.
    """
    from collections import Counter

    counts = Counter()
    canonical = {}
    for via in vias or ():
        spec = getattr(via, 'tenting_attrs', None)
        if not spec:
            continue
        key = tuple(sorted((t, " ".join((v or '').split())) for t, v in spec.items()))
        counts[key] += 1
        canonical[key] = dict(spec)
    if not counts:
        return None
    best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return canonical[best]


def prevailing_via_protection_in_text(content: str) -> Optional[dict]:
    """`prevailing_via_protection` for a writer that holds the board TEXT rather
    than parsed Via objects (the plane / repair writers work on file text)."""
    from kicad_parser import _extract_via_protection_attrs

    class _V:
        __slots__ = ('tenting_attrs',)

        def __init__(self, spec):
            self.tenting_attrs = spec

    specs = _extract_via_protection_attrs(content)
    if not specs:
        return None
    return prevailing_via_protection([_V(s) for s in specs.values()])


def generate_via_sexpr(x: float, y: float, size: float, drill: float,
                       layers: List[str], net_id: int, free: bool = False,
                       net_name: str = None, tenting_attrs: dict = None,
                       inherit_when_unspecified: bool = False,
                       via_type: str = None, locked: bool = False,
                       item_uuid: str = None) -> str:
    """Generate KiCad S-expression for a via.

    Args:
        free: If True, adds (free yes) to prevent KiCad from auto-assigning net based on overlapping tracks.
        net_name: If provided, output KiCad 10 format (net "name") instead of (net id).
        tenting_attrs: The via's own protection spec as parsed from the board
            (Via.tenting_attrs). Pass it for any via that already existed so a
            ripped-and-re-placed via keeps its real tenting/plugging/filling
            instead of being re-stamped with front+back tenting (#489 §8).
        inherit_when_unspecified: Pass True alongside it for a RE-PLACED via.
            An empty spec then emits nothing, so a via that was inheriting the
            board's `(setup (tenting ...))` keeps inheriting it rather than
            gaining an explicit token it never had (#741). See
            via_protection_sexpr.
        via_type: The via's own Via.via_type. 'blind' / 'buried' / 'micro'
            writes KiCad's type word; anything else writes none, which KiCad
            loads as a THROUGH via whatever `layers` says. Pass it for any via
            that already existed: without the word a re-emitted microvia ships
            as a through via (found reviewing #1268). A via the tool adds is a
            through via and passes None. The word is written verbatim, so a
            `buried` (KiCad 10's word, which KiCad 9 refuses to load) only ever
            goes back into the KiCad 10 file it was read from.
    """
    layers_str = '" "'.join(layers)
    type_word = f' {via_type}' if via_type in PARTIAL_VIA_TYPES else ''
    free_str = "\n\t\t(free yes)" if free else ""
    locked_str = "\n\t\t(locked yes)" if locked else ""
    net_str = f'(net "{_escape_net_name(net_name)}")' if net_name is not None else f'(net {net_id})'
    # KiCad 10 adds structured tenting/covering/plugging fields after layers
    tenting_str = via_protection_sexpr(tenting_attrs, net_name,
                                      inherit_when_unspecified)
    _u_emit = _validate_item_uuid(item_uuid)
    return f'''	(via{type_word}
		(at {x:.6f} {y:.6f})
		(size {size})
		(drill {drill})
		(layers "{layers_str}"){tenting_str}{free_str}{locked_str}
		{net_str}
		(uuid "{_u_emit}")
	)'''


def generate_gr_text_sexpr(text: str, x: float, y: float, layer: str,
                           size: float = 0.5, angle: float = 0) -> str:
    """Generate KiCad S-expression for a graphic text label."""
    return f'''	(gr_text "{text}"
		(at {x:.6f} {y:.6f} {angle})
		(layer "{layer}")
		(uuid "{uuid.uuid4()}")
		(effects
			(font
				(size {size} {size})
				(thickness 0.1)
			)
		)
	)'''


def _polygon_area(poly) -> float:
    """Unsigned shoelace area of a polygon given as [(x, y), ...]."""
    a = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i][0], poly[i][1]
        x2, y2 = poly[(i + 1) % n][0], poly[(i + 1) % n][1]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def _point_in_polygon(x: float, y: float, poly) -> bool:
    """Even-odd ray cast. Boundary cases are don't-care here: this only feeds
    the overlap test, and a zone grazing another's edge needs no tie-break."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i][0], poly[i][1]
        x2, y2 = poly[(i + 1) % n][0], poly[(i + 1) % n][1]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _segments_properly_cross(p1, p2, p3, p4) -> bool:
    """True only when p1p2 and p3p4 cross TRANSVERSALLY. Collinear or merely
    touching segments are excluded on purpose -- see _polygons_overlap."""
    def orient(a, b, c):
        v = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        # int(), not bare bool arithmetic: zone points reach here as numpy
        # scalars on some boards, and numpy 2.x REMOVED np.bool_ - np.bool_
        # (TypeError). That killed route_planes outright -- the step wrote no
        # board, downstream steps hit FileNotFoundError, and the board was
        # dropped from grading as chain=BROKEN rather than reported. Identical
        # for Python floats (bool is an int subclass).
        return int(v > 1e-12) - int(v < -1e-12)
    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def _overlap_area(pa, pb, samples: int = 64) -> float:
    """Approximate shared area (mm^2) of two outlines, by sampling a fixed grid
    over their bounding-box intersection.

    Deliberately NOT exact polygon clipping: all we need is "is the contested
    region big enough to hold copper", and an exact clipper (shapely) is only
    LAZILY importable here -- KiCad's bundled Python may not have it, and a
    silent fallback would let the GUI and CLI assign DIFFERENT priorities,
    which is the CLI/GUI drift this codebase keeps getting bitten by. A fixed
    grid is pure Python, dependency-free and deterministic, so both front ends
    always agree.
    """
    ax1 = min(p[0] for p in pa); ax2 = max(p[0] for p in pa)
    ay1 = min(p[1] for p in pa); ay2 = max(p[1] for p in pa)
    bx1 = min(p[0] for p in pb); bx2 = max(p[0] for p in pb)
    by1 = min(p[1] for p in pb); by2 = max(p[1] for p in pb)
    x1, x2 = max(ax1, bx1), min(ax2, bx2)
    y1, y2 = max(ay1, by1), min(ay2, by2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    box = (x2 - x1) * (y2 - y1)
    hits = 0
    for i in range(samples):
        x = x1 + (i + 0.5) * (x2 - x1) / samples
        for j in range(samples):
            y = y1 + (j + 0.5) * (y2 - y1) / samples
            if _point_in_polygon(x, y, pa) and _point_in_polygon(x, y, pb):
                hits += 1
    return box * hits / float(samples * samples)


def _polygons_overlap(pa, pb, eps: float = 0.02,
                      min_area: float = 0.01) -> bool:
    """True when two zone outlines contend for a MEANINGFUL patch of copper.

    Two things must not count as overlap, and each bit us in turn:

    * ADJACENCY. route_planes' split regions tile the layer, so neighbours
      share a boundary and their vertices lie exactly ON each other's edges --
      where the even-odd rule is undefined, so a plain point-in-polygon test
      calls adjacent pairs "overlapping".
    * NUMERICAL SLIVERS. Those shared boundaries are floating point, so
      neighbouring edges routinely cross by nanometres. Topology alone
      (transversal crossing / vertex containment) flags those too: on
      scalenode_cm4 it reported 31 contending pairs of which exactly ONE had
      real area -- 29 were under 1e-4 mm^2. Re-prioritising those would have
      changed the fill of zone pairs that were never ambiguous.

    So: cheap topology first (bbox reject, transversal crossing, or a vertex
    nudged INWARD toward its own centroid -- which catches nesting, where no
    edges cross), then an AREA test. `min_area` = 0.01 mm^2 is a 0.1x0.1mm
    patch, min_thickness scale: a thinner contested region is opened away by
    the fill's own minimum-thickness rule, so who "wins" it cannot matter.
    Measured corpus areas separate cleanly either side of it (noise <= 1e-4,
    real >= 0.01), so the threshold is not near anything.
    """
    if not pa or not pb:
        return False
    ax1 = min(p[0] for p in pa); ax2 = max(p[0] for p in pa)
    ay1 = min(p[1] for p in pa); ay2 = max(p[1] for p in pa)
    bx1 = min(p[0] for p in pb); bx2 = max(p[0] for p in pb)
    by1 = min(p[1] for p in pb); by2 = max(p[1] for p in pb)
    if ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1:
        return False

    na, nb = len(pa), len(pb)
    topo = False
    for i in range(na):
        if topo:
            break
        a1, a2 = pa[i], pa[(i + 1) % na]
        for j in range(nb):
            if _segments_properly_cross(a1, a2, pb[j], pb[(j + 1) % nb]):
                topo = True
                break

    if not topo:
        def nudged_inside(poly, other):
            cx = sum(p[0] for p in poly) / len(poly)
            cy = sum(p[1] for p in poly) / len(poly)
            for p in poly:
                x, y = p[0], p[1]
                dx, dy = cx - x, cy - y
                n = (dx * dx + dy * dy) ** 0.5
                if n < 1e-12:
                    continue
                if _point_in_polygon(x + dx / n * eps, y + dy / n * eps, other):
                    return True
            return False
        topo = nudged_inside(pa, pb) or nudged_inside(pb, pa)

    return topo and _overlap_area(pa, pb) >= min_area


def zone_overlap_priorities(zones) -> List[int]:
    """Priorities that make an overlapping set of zones fill DETERMINISTICALLY.

    `zones` is a list of (layer, net_id, polygon_points); the return value is a
    parallel list of priorities.

    KiCad fills higher-priority zones first and only lower-priority zones pull
    back, so overlapping zones left at the SAME priority have no defined winner
    and KiCad falls back to KIID (UUID) order. We mint a fresh uuid4 for every
    zone we write, so that made the fill -- and therefore island topology and
    connectivity -- vary between runs over identical copper (usp_obc_v7: a
    nested Net-(U5-GND) pour inside the GND pour, both priority 0 on In1.Cu,
    graded "1 net unconnected" on 4 of 6 UUID rolls). Emitting distinct
    priorities removes the ambiguity at the source.

    SMALLER area wins (higher priority). A pour nested inside a bigger one is
    there precisely because it must own that patch -- give the big pour the tie
    and the small one gets carved up, which is the failure we started from.
    Ties break on (net_id, index) so the result never depends on dict order.
    Zones that overlap nothing keep priority 0, so boards that never had the
    ambiguity are byte-for-byte unaffected.
    """
    n = len(zones)
    prio = [0] * n
    # Group by layer: zones on different layers never contend.
    by_layer: Dict[str, List[int]] = {}
    for i, (layer, _nid, _poly) in enumerate(zones):
        by_layer.setdefault(layer, []).append(i)

    for _layer, idxs in by_layer.items():
        # Connected components of the "overlaps" relation: only zones that
        # actually contend need separated priorities.
        parent = {i: i for i in idxs}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for pos, i in enumerate(idxs):
            for j in idxs[pos + 1:]:
                if zones[i][1] == zones[j][1]:
                    continue  # same net: overlap is harmless, they merge
                if _polygons_overlap(zones[i][2], zones[j][2]):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj

        groups: Dict[int, List[int]] = {}
        for i in idxs:
            groups.setdefault(find(i), []).append(i)

        for members in groups.values():
            if len(members) < 2:
                continue  # no contention -> leave at 0
            ordered = sorted(members,
                             key=lambda i: (-_polygon_area(zones[i][2]),
                                            zones[i][1], i))
            for rank, i in enumerate(ordered):
                prio[i] = rank
    return prio


def generate_zone_sexpr(
    net_id: int,
    net_name: str,
    layer: str,
    polygon_points: List[Tuple[float, float]],
    clearance: float = 0.2,
    min_thickness: float = 0.1,
    thermal_gap: float = 0.2,
    thermal_bridge_width: float = 0.2,
    direct_connect: bool = True,
    use_net_name: bool = False,
    priority: int = 0
) -> str:
    """Generate KiCad S-expression for a filled copper zone.

    Args:
        net_id: Net ID (e.g., 690 for GND)
        net_name: Net name string (e.g., "GND")
        layer: Copper layer (e.g., "B.Cu", "In1.Cu")
        polygon_points: List of (x, y) coordinates defining zone boundary
        clearance: Clearance from other copper in mm
        min_thickness: Minimum copper thickness in mm
        thermal_gap: Gap for thermal relief spokes
        thermal_bridge_width: Width of thermal bridges
        direct_connect: If True, use solid/direct pad connections; if False, use thermal relief
        use_net_name: If True, output KiCad 10 format (net "name") instead of (net id)
        priority: Fill priority. KiCad fills HIGHER priority zones first and only
            LOWER-priority zones pull back, so two OVERLAPPING zones left at the
            same priority have no defined winner -- KiCad tie-breaks on the zones'
            KIIDs, i.e. on their UUIDs. Since we mint a fresh uuid4 per run, that
            made the FILL itself vary run to run over bit-identical copper:
            usp_obc_v7 (a Net-(U5-GND) pour nested wholly inside the GND pour,
            both priority 0 on In1.Cu) graded "1 net unconnected" on 4 of 6 UUID
            rolls. Overlapping zones must therefore be emitted at DISTINCT
            priorities -- see zone_overlap_priorities().

    Returns:
        S-expression string for the zone
    """
    # Format polygon points
    pts_lines = []
    for x, y in polygon_points:
        pts_lines.append(f"(xy {x:.6f} {y:.6f})")
    pts_str = " ".join(pts_lines)

    # Connect pads mode: "yes" for direct solid connection, omit for thermal relief
    if direct_connect:
        connect_pads_str = f'''(connect_pads yes
		(clearance {clearance})
	)'''
    else:
        connect_pads_str = f'''(connect_pads
		(clearance {clearance})
	)'''

    # KiCad 10: (net "name"), no (net_name ...) line; KiCad 9: (net id) + (net_name "name")
    if use_net_name:
        net_lines = f'(net "{_escape_net_name(net_name)}")'
    else:
        net_lines = f'(net {net_id})\n\t\t(net_name "{_escape_net_name(net_name)}")'

    # KiCad 10 removes (filled_areas_thickness no) and adds (island_removal_mode 0) in fill
    if use_net_name:
        fill_block = f'''(fill yes
			(thermal_gap {thermal_gap})
			(thermal_bridge_width {thermal_bridge_width})
			(island_removal_mode 0)
		)'''
        extra_zone_props = ''
    else:
        fill_block = f'''(fill yes
			(thermal_gap {thermal_gap})
			(thermal_bridge_width {thermal_bridge_width})
		)'''
        extra_zone_props = '\n\t\t(filled_areas_thickness no)'

    priority_str = f'\n\t\t(priority {int(priority)})' if priority else ''

    return f'''	(zone
		{net_lines}
		(layer "{layer}")
		(uuid "{uuid.uuid4()}")
		(hatch edge 0.5){priority_str}
		{connect_pads_str}
		(min_thickness {min_thickness}){extra_zone_props}
		{fill_block}
		(polygon
			(pts
				{pts_str}
			)
		)
	)'''


def npth_slot_keepout_polygons(pcb_data, dilate: float,
                               arc_segments: int = 32) -> List[Tuple[str, List[Tuple[float, float]]]]:
    """[(ref, polygon_points)] outlining every NPTH SLOT (oval-drill) hole's
    capsule dilated by ``dilate`` mm (#448).

    KiCad's DRC edge provider treats milled NPTH slots as board edge
    (copper_edge_clearance), but its zone FILLER pulls fill back from them at
    only the hole clearance -- so a plane zone poured over a slotted footprint
    (keyboard switches, USB shields) self-flags against the board's edge rule.
    These polygons back copper_pour keepout rule areas that make the filler
    honor the edge clearance. Round NPTH drills are excluded: KiCad grades
    those under hole_clearance, which the filler already honors.

    ``dilate`` should be the board's effective copper-to-edge clearance. A
    small sagitta allowance for the inscribed arc polygons is added here so
    the chord error cannot re-expose sub-clearance fill.
    """
    import math as _math
    from kicad_parser import pad_drill_capsule
    dilate = dilate + 0.01  # inscribed-polygon sagitta allowance
    out = []
    for fp in pcb_data.footprints.values():
        for pad in fp.pads:
            if getattr(pad, 'pad_type', '') != 'np_thru_hole' or pad.drill <= 0:
                continue
            (x1, y1), (x2, y2), r = pad_drill_capsule(pad)
            if _math.hypot(x2 - x1, y2 - y1) <= 1e-9:
                continue  # round drill: not part of the milled edge
            rr = r + dilate
            a0 = _math.atan2(y2 - y1, x2 - x1)
            pts = []
            for i in range(arc_segments + 1):  # cap around (x2, y2)
                ang = a0 - _math.pi / 2 + _math.pi * i / arc_segments
                pts.append((x2 + rr * _math.cos(ang), y2 + rr * _math.sin(ang)))
            for i in range(arc_segments + 1):  # cap around (x1, y1)
                ang = a0 + _math.pi / 2 + _math.pi * i / arc_segments
                pts.append((x1 + rr * _math.cos(ang), y1 + rr * _math.sin(ang)))
            ref = f"{pad.component_ref}.{pad.pad_number}".rstrip('.')
            # Index into the name: split keyboards repeat footprint refs
            # (two SW25 halves), and rule-area names must be unique.
            out.append((f"{ref}-{len(out)}", pts))
    return out


#: The five keep-out flags of a KiCad rule area, in the order KiCad writes them.
RULE_AREA_FLAGS = ('tracks', 'vias', 'pads', 'copperpour', 'footprints')


def generate_rule_area_sexpr(layers: List[str],
                             polygon_points: List[Tuple[float, float]],
                             name: str,
                             not_allowed=('tracks', 'vias', 'copperpour'),
                             use_net_name: bool = False) -> str:
    """A KiCad keep-out rule area: `(zone ... (keepout ...))` on `layers`,
    forbidding each RULE_AREA_FLAGS member in `not_allowed` and allowing the
    rest. The parser reads it back into ``board_info.keepouts``, which the
    router stamps (`add_rule_area_keepout_obstacles`) and placement grades.
    use_net_name=True emits the KiCad 10 net header (same switch as
    generate_zone_sexpr)."""
    bad = set(not_allowed)
    unknown = bad - set(RULE_AREA_FLAGS)
    if unknown:
        raise ValueError(f"unknown rule-area flag(s): {sorted(unknown)}")
    pts_str = " ".join(f"(xy {x:.6f} {y:.6f})" for x, y in polygon_points)
    layers_str = " ".join(f'"{l}"' for l in layers)
    net_lines = '(net "")' if use_net_name else '(net 0)\n\t\t(net_name "")'
    flags = "\n".join(f"\t\t\t({k} {'not_allowed' if k in bad else 'allowed'})"
                      for k in RULE_AREA_FLAGS)
    return f'''	(zone
		{net_lines}
		(layers {layers_str})
		(uuid "{uuid.uuid4()}")
		(name "{name}")
		(hatch edge 0.5)
		(connect_pads
			(clearance 0)
		)
		(min_thickness 0.25)
		(keepout
{flags}
		)
		(fill
			(thermal_gap 0.5)
			(thermal_bridge_width 0.5)
		)
		(polygon
			(pts
				{pts_str}
			)
		)
	)'''


def generate_keepout_zone_sexpr(layers: List[str],
                                polygon_points: List[Tuple[float, float]],
                                name: str,
                                use_net_name: bool = False) -> str:
    """Rule-area zone blocking only copper POUR (tracks/vias/pads stay
    allowed -- the router enforces its own clearances). Used for the NPTH
    slot edge keepouts (#448). use_net_name=True emits the KiCad 10 net
    header (same switch as generate_zone_sexpr)."""
    return generate_rule_area_sexpr(layers, polygon_points, name,
                                    not_allowed=('copperpour',),
                                    use_net_name=use_net_name)


def add_tracks_to_pcb(input_path: str, output_path: str, tracks: List[Dict],
                      net_id_to_name: Dict[int, str] = None) -> bool:
    """
    Add track segments to a PCB file.

    Args:
        input_path: Path to original .kicad_pcb file
        output_path: Path for output file
        tracks: List of track dicts with keys: start, end, width, layer, net_id
        net_id_to_name: For KiCad 10, mapping of synthetic net IDs to net names

    Returns:
        True if successful
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Match the input board's net-token format (see add_tracks_and_vias_to_pcb):
    # name-only refs only for name-net boards, numeric (net <id>) for KiCad 9.
    from kicad_parser import board_uses_name_nets, detect_kicad_version, extract_nets
    if board_uses_name_nets(content):
        if net_id_to_name is None:
            nets, _ = extract_nets(content, detect_kicad_version(content))
            net_id_to_name = {nid: n.name for nid, n in nets.items()}
    else:
        net_id_to_name = None

    # Move text from copper layers to silkscreen (prevents routing interference)
    content = move_copper_text_to_silkscreen(content)
    # Move copper logos/artwork to silkscreen too (net-less copper graphics would
    # otherwise short against routed/poured copper).
    content = move_copper_graphics_to_silkscreen(content)
    content = strip_zero_length_edge_cuts(content)

    # Generate segment S-expressions
    segments = []
    for track in tracks:
        track_net_name = net_id_to_name.get(track['net_id']) if net_id_to_name else None
        seg = generate_segment_sexpr(
            track['start'],
            track['end'],
            track['width'],
            track['layer'],
            track['net_id'],
            net_name=track_net_name
        )
        segments.append(seg)

    routing_text = '\n'.join(segments)

    if not routing_text.strip():
        print("Warning: No routing elements to add")
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return True

    # Find the last closing parenthesis
    last_paren = content.rfind(')')

    if last_paren == -1:
        print("Error: Could not find closing parenthesis in PCB file")
        return False

    # Insert routing before the final closing paren
    new_content = content[:last_paren] + '\n' + routing_text + '\n' + content[last_paren:]

    # Write output file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(new_content)

    return True


def add_tracks_and_vias_to_pcb(input_path: str, output_path: str,
                               tracks: List[Dict], vias: List[Dict] = None,
                               remove_vias: List[Dict] = None,
                               net_id_to_name: Dict[int, str] = None,
                               add_teardrops: bool = False) -> bool:
    """
    Add track segments and vias to a PCB file, optionally removing existing vias.

    Args:
        input_path: Path to original .kicad_pcb file
        output_path: Path for output file
        tracks: List of track dicts with keys: start, end, width, layer, net_id
        vias: List of via dicts with keys: x, y, size, drill, layers, net_id;
            optionally free, and the two protection keys (#749 A):
            tenting_attrs (the via's own parsed spec) and
            inherit_when_unspecified (True for a via that ALREADY EXISTED, so
            one carrying no spec keeps inheriting the board's `(setup ...)`
            rather than gaining a token). A via with neither key is new copper
            and gets no token, so it inherits the board's `(setup ...)` --
            unless #962's Type VII stamp already set its `tenting_attrs`. See
            docs/api-kicad-writer.md.
        remove_vias: List of via dicts with keys: x, y (position to match for removal)
        add_teardrops: Add teardrop settings to every pad and via in the output.
            Here rather than in each fanout main() so bga_fanout and qfn_fanout
            share one implementation with the other writers (#489 §9).

    Returns:
        True if successful
    """
    # Seed the output's sibling .kicad_pro before the board exists (#513 item
    # 12): a kill between this write and the post-write floor writeback must
    # not strand the DRC floor (stock-netclass fallback, the #441/#338 class).
    from fix_kicad_drc_settings import seed_project_for_output
    seed_project_for_output(output_path, input_path)
    with open(input_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Keep the output's net-token format consistent with the input board. Only
    # emit name-only (net "name") refs when the board actually uses them; for a
    # KiCad 9 numeric board write (net <id>) and IGNORE any name map the caller
    # passed (the fanout tools pass one unconditionally - issue #80 fix went the
    # other way and injected KiCad-10 name nets into KiCad-9 boards, producing a
    # hybrid file KiCad 9 reads as net-less).
    from kicad_parser import board_uses_name_nets, detect_kicad_version, extract_nets
    if board_uses_name_nets(content):
        if net_id_to_name is None:
            nets, _ = extract_nets(content, detect_kicad_version(content))
            net_id_to_name = {nid: n.name for nid, n in nets.items()}
    else:
        net_id_to_name = None

    # Move text from copper layers to silkscreen (prevents routing interference)
    content = move_copper_text_to_silkscreen(content)
    # Move copper logos/artwork to silkscreen too (net-less copper graphics would
    # otherwise short against routed/poured copper).
    content = move_copper_graphics_to_silkscreen(content)
    content = strip_zero_length_edge_cuts(content)

    # Remove existing vias if specified
    if remove_vias:
        import re

        # #369 A9: match ANY numeric spelling of the coordinate. Our own writer
        # emits %.6f WITH trailing zeros ("104.140000") while the old
        # zero-stripped pattern only matched KiCad-normalized short forms
        # ("104.14"), so a re-run's stale-via removal silently no-op'd on this
        # tool's own previous output (bga_fanout --check-for-previous) and the
        # stale via shipped under the pad.
        def _num_pat(v):
            s = f"{v:.6f}".rstrip('0').rstrip('.')
            if '.' in s:
                return re.escape(s) + '0*'
            return re.escape(s) + r'(?:\.0+)?'

        removed_count = 0
        for via_to_remove in remove_vias:
            x, y = via_to_remove['x'], via_to_remove['y']
            want_net = via_to_remove.get('net_id')
            pattern = re.compile(
                rf'\t\(via\s*\n\s*\(at\s+{_num_pat(x)}\s+{_num_pat(y)}\)[\s\S]*?\n\t\)')
            for m in pattern.finditer(content):
                block = m.group(0)
                # Net gate (was net-blind): never delete a DIFFERENT net's via
                # that happens to sit at the requested position. Soft -- if the
                # block's net can't be determined, keep the old match-by-
                # position behavior.
                if want_net is not None:
                    nm = re.search(r'\(net\s+(\d+)\)', block)
                    if nm is not None and int(nm.group(1)) != want_net:
                        continue
                    if nm is None and net_id_to_name:
                        nn = re.search(r'\(net\s+"((?:[^"\\]|\\.)*)"\)', block)
                        want_name = net_id_to_name.get(want_net)
                        if nn is not None and want_name is not None \
                                and _unescape_kicad_string(nn.group(1)) != want_name:
                            continue
                # Remove exactly this one block: the old re.sub removed EVERY
                # match at the position while counting a single removal.
                content = content[:m.start()] + content[m.end():]
                removed_count += 1
                break
        if removed_count > 0:
            print(f"  Removed {removed_count} vias from file")

    elements = []

    # Generate segment S-expressions
    for track in tracks:
        track_net_name = net_id_to_name.get(track['net_id']) if net_id_to_name else None
        seg = generate_segment_sexpr(
            track['start'],
            track['end'],
            track['width'],
            track['layer'],
            track['net_id'],
            net_name=track_net_name
        )
        elements.append(seg)

    # Generate via S-expressions
    if vias:
        for via in vias:
            # #749 A: this writer had NO tenting_attrs parameter at all, and it
            # also takes remove_vias -- so a via removed and re-added round-trips
            # through here and comes back re-stamped. Which behaviour is right
            # depends on the caller, so the via dict carries the answer:
            #
            #   fanout / route_planes  -> new copper, no keys: prevailing spec
            #   route.py's #666 re-emit -> PRE-EXISTING copper the written file
            #                              lost, so its own spec, and inherit
            #                              when it had none
            #
            # `inherit_when_unspecified` is the second half and not redundant:
            # {} is what Via.tenting_attrs holds for a via that inherits the
            # board's `(setup ...)`, so without it such a via would silently
            # GAIN the prevailing spec on the way back in.
            # A via this call ADDS carries no spec and so emits no token: it
            # INHERITS the board's `(setup ...)` policy, which is what pcbnew
            # does for a via the GUI adds and what KiCad does for one the user
            # places. Copying the board's PREVAILING per-via spec onto it (the
            # #489 s8 rule) is retired -- measured over 886 corpus boards, a
            # prevailing spec never once disagreed with the board's own setup,
            # so it only ever wrote a redundant token that turned an inheriting
            # via into an override. Worse, the tool then read its OWN stamps
            # back as "the board's convention" on the next run.
            existing = bool(via.get('inherit_when_unspecified'))
            attrs = via.get('tenting_attrs')
            v = generate_via_sexpr(
                via['x'],
                via['y'],
                via['size'],
                via['drill'],
                via['layers'],
                via['net_id'],
                via.get('free', False),
                # #749 D: the ONE resolver, so a no-net via does not fall to the
                # numeric dialect on a name-net board (net 0 is missing from
                # every map).
                net_name=via_net_name(via['net_id'], net_id_to_name),
                tenting_attrs=attrs,
                inherit_when_unspecified=existing,
                # A re-emitted blind/micro via keeps its type word.
                via_type=via.get('via_type'),
            )
            elements.append(v)

    routing_text = '\n'.join(elements)

    # Teardrops on pads, if asked (#489 §9). Pads are never ADDED here, so this
    # runs on the input text; the VIA pass waits until the new copper is in.
    if add_teardrops:
        print("Adding teardrop settings to pads and vias...")
        content, _td = add_teardrops_to_pads(content)
        print(f"  Added teardrops to {_td} pads" if _td
              else "  All pads already have teardrop settings")

    def _finish(text: str) -> str:
        # Via teardrops LAST so THIS run's vias get them too -- for a fanout that
        # is the whole point (a 0.1mm trace meeting a 0.25mm via pad).
        if not add_teardrops:
            return text
        text, _vtd = add_teardrops_to_vias(text)
        print(f"  Added teardrops to {_vtd} vias" if _vtd
              else "  No vias needed teardrops (none present, or all already set)")
        return text

    if not routing_text.strip():
        print("Warning: No routing elements to add")
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(_finish(content))
        return True

    # Find the last closing parenthesis
    last_paren = content.rfind(')')

    if last_paren == -1:
        print("Error: Could not find closing parenthesis in PCB file")
        return False

    # Insert routing before the final closing paren
    new_content = content[:last_paren] + '\n' + routing_text + '\n' + content[last_paren:]

    # Write output file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(_finish(new_content))

    return True


def modify_segment_layers(content: str, segment_mods: List[Dict],
                          unapplied_out: List[Dict] = None) -> Tuple[str, int]:
    """
    Modify the layer of existing segments in the KiCad PCB content.

    Args:
        content: KiCad PCB file content
        segment_mods: List of dicts with keys:
            - start: (x, y) tuple
            - end: (x, y) tuple
            - net_id: int
            - old_layer: str (optional, for verification)
            - new_layer: str

    Returns:
        (modified_content, count_of_modified_segments)
    """
    if not segment_mods:
        return content, 0

    # Build a lookup for segment modifications
    def coord_key(x, y):
        return (round(x, POSITION_DECIMALS), round(y, POSITION_DECIMALS))

    # Per-net lookups: KiCad 9 segments carry a numeric net id, KiCad 10 segments
    # carry the net NAME, so index mods under both. Values are LISTS in append
    # order so chained swaps resolve to the final layer (last mod wins per net).
    mod_lookup_by_id = {}
    mod_lookup_by_name = {}
    # Coordinate-only fallback (net changed between mod recording and writing,
    # e.g. target swaps reassigned the stub's net).
    mod_lookup_by_coords = {}
    for mod in segment_mods:
        # #340 reuse-connector bookkeeping (an added NEW segment, emitted via
        # the all_swap_segments channel) rides in segment_mods for revert only;
        # it is not a file-text layer change, so skip it here.
        if 'start' not in mod:
            continue
        start_key = coord_key(mod['start'][0], mod['start'][1])
        end_key = coord_key(mod['end'][0], mod['end'][1])
        # Also store reverse order since segment endpoints can be swapped
        for ckey in ((start_key, end_key), (end_key, start_key)):
            mod_lookup_by_id.setdefault(ckey + (mod['net_id'],), []).append(mod)
            if mod.get('net_name'):
                mod_lookup_by_name.setdefault(ckey + (mod['net_name'],), []).append(mod)
            mod_lookup_by_coords.setdefault(ckey, []).append(mod)

    count = 0

    # Pattern to match segment blocks - handle both KiCad 9 (net <id>) and
    # KiCad 10 (net "name"). (locked yes) is optional at the same two spots the
    # parser's segment patterns allow it (#150 / #369 A7): without it a LOCKED
    # segment silently never matched, the mod no-op'd, and the in-memory model
    # said the copper moved layers while the file kept it on the old one.
    segment_pattern = re.compile(
        r'(\(segment\s*\n?\s*'
        r'\(start\s+([\d.-]+)\s+([\d.-]+)\)\s*\n?\s*'
        r'\(end\s+([\d.-]+)\s+([\d.-]+)\)\s*\n?\s*'
        r'\(width\s+[\d.]+\)\s*\n?\s*'
        r'(?:\(locked\s+yes\)\s*\n?\s*)?'
        r'\(layer\s+")([^"]+)("\)\s*\n?\s*'
        r'(?:\(locked\s+yes\)\s*\n?\s*)?'
        r'\(net\s+(?:(\d+)|"((?:[^"\\]|\\.)*)")\))',
        re.MULTILINE
    )

    def replace_layer(match):
        nonlocal count
        full_match = match.group(0)
        start_x = float(match.group(2))
        start_y = float(match.group(3))
        end_x = float(match.group(4))
        end_y = float(match.group(5))
        layer = match.group(6)
        net_id = int(match.group(8)) if match.group(8) else None
        # KiCad 10: (net "name") -- unescape the raw file text before the
        # name lookup, or backslash-named nets fall to the coordinate-only
        # fallback (ambiguous on stacked identical-geometry stubs, #264).
        net_name = _unescape_kicad_string(match.group(9)) if match.group(9) else None

        start_key = coord_key(start_x, start_y)
        end_key = coord_key(end_x, end_y)
        coord_only_key = (start_key, end_key)

        # First try an exact per-net match (numeric id for KiCad 9 files, net
        # name for KiCad 10 files). Take the LAST mod so chained swaps land on
        # the final layer. Matching by net matters: two nets can carry
        # identical-geometry stub segments (stacked fanout escapes), and the
        # coordinate-only fallback then applies one net's mod to the other's
        # segment, leaving copper on the wrong layer mid-run (issue #264).
        mods = None
        if net_id is not None:
            mods = mod_lookup_by_id.get(coord_only_key + (net_id,))
        if mods is None and net_name is not None:
            mods = mod_lookup_by_name.get(coord_only_key + (net_name,))
        # Prefer a mod whose old_layer IS this block's current layer. A mod
        # says "the copper on old_layer moves to new_layer", so old_layer is
        # part of its identity -- taking mods[-1] blindly mis-assigns when ONE
        # net owns twin segments of identical geometry on different layers
        # (the #264 ambiguity, which is not limited to twins of DIFFERENT
        # nets). cynthion shipped the failure this guards: VCCRAM's stub
        # (138.425,92.1)-(138.5,92.1) stayed In1.Cu in the file while pcb_data
        # moved it to In3.Cu, leaving a 0.075mm In1 sliver between two In3
        # segments with NO via -- a broken track plus stray copper.
        mod = None
        chain = []
        if mods and any(m.get('old_layer') for m in mods):
            # FOLLOW THE CHAIN from THIS block's current layer: repeatedly take
            # the mod whose old_layer is where the copper currently sits. That
            # satisfies both cases at once -- chained swaps on one segment
            # (In1->In2->B lands on B) and twin disambiguation (a twin already
            # on In3 has no In3-rooted mod, so it is left alone).
            cur = layer
            seen = {layer}
            while True:
                cands = [m for m in mods if m.get('old_layer') == cur]
                if not cands:
                    break
                step = cands[-1]
                chain.append(step)
                nxt = step['new_layer']
                if nxt in seen:      # cycle guard (a true A<->B swap)
                    cur = nxt
                    break
                seen.add(nxt)
                cur = nxt
            if chain:
                mod = dict(chain[-1])
                mod['new_layer'] = cur
        elif mods:
            # No old_layer recorded anywhere -> legacy "last mod wins".
            mod = mods[-1]
        # Fallback: coordinate match with the net left unmatched (the net was
        # reassigned between recording and writing, e.g. by target swaps). Only
        # accept mods whose old_layer equals THIS segment's current layer, so a
        # twin segment of another net (different layer) never steals the mod.
        if mod is None and coord_only_key in mod_lookup_by_coords:
            cands = [m for m in mod_lookup_by_coords[coord_only_key]
                     if m.get('old_layer') == layer]
            mod = cands[-1] if cands else None

        if mod:
            new_layer = mod['new_layer']
            # Credit every mod the chain consumed (mod itself may be a
            # synthesized end-of-chain dict). Satisfied either way: a layer
            # that already reads correctly needs no edit.
            for _m in (chain or [mod]):
                satisfied.add(id(_m))
            if layer != new_layer:
                count += 1
                # Replace the layer in the match
                return full_match.replace(f'(layer "{layer}")', f'(layer "{new_layer}")')
        return full_match

    satisfied = set()
    result = segment_pattern.sub(replace_layer, content)
    # A mod that matched NO block in the file is the dangerous case: the
    # in-memory board already moved the copper (stub_layer_switching mutates
    # seg.layer at decision time), so a silent miss ships a file that
    # disagrees with pcb_data -- exactly the break cynthion shipped. Surface
    # it; the FILE_LEDGER only catches it when that audit is enabled.
    if unapplied_out is not None:
        unapplied_out.extend(m for m in segment_mods
                             if 'start' in m and id(m) not in satisfied)
    return result, count


def _find_all_depth1_net_child_spans(blk: str):
    """Return list of (start, end) offsets of ALL depth-2 ``(net ...)`` children
    inside a top-level S-expr block ``blk`` (comment- and string-aware)."""
    n = len(blk)
    depth = 0
    in_str = False
    spans = []
    i = 0
    while i < n:
        c = blk[i]
        if in_str:
            if c == '\\':
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            i += 1
            continue
        if c == '#':
            while i < n and blk[i] not in '\r\n':
                i += 1
            continue
        if c == '(':
            depth += 1
            if depth == 2:
                p_t = i + 1
                # Codex P93-M4: skip whitespace AND `# ...` comments before child keyword,
                # and treat `#` as a bare-token delimiter matching kicad_parser!
                while p_t < n:
                    _c_nt = blk[p_t]
                    if _c_nt in ' \t\r\n':
                        p_t += 1
                    elif _c_nt == '#':
                        while p_t < n and blk[p_t] not in '\r\n':
                            p_t += 1
                    else:
                        break
                q_t = p_t
                while q_t < n and blk[q_t] not in ' \t\r\n()"#':
                    q_t += 1
                if blk[p_t:q_t] == 'net':
                    d2 = 1
                    j = i + 1
                    ins2 = False
                    while j < n and d2 > 0:
                        ch = blk[j]
                        if ins2:
                            if ch == '\\':
                                j += 2
                                continue
                            if ch == '"':
                                ins2 = False
                            j += 1
                            continue
                        if ch == '"':
                            ins2 = True
                        elif ch == '#':
                            while j < n and blk[j] not in '\r\n':
                                j += 1
                            continue
                        elif ch == '(':
                            d2 += 1
                        elif ch == ')':
                            d2 -= 1
                        j += 1
                    if d2 == 0:
                        spans.append((i, j))
                        depth -= 1
                        i = j
                        continue
        elif c == ')':
            if depth > 0:
                depth -= 1
        i += 1
    return spans


def _find_pad_net_spans_structural(content: str, component_ref: str, pad_number: str,
                                   strict: bool = False, name_to_id: Optional[Dict[str, int]] = None):
    """Structurally find every ``(net ...)`` child span for ``component_ref:pad_number``
    (comment-, string-, and whitespace-aware; supports spaced ``( pad ... )`` and
    ``( net "N1" )``, escaped quotes, bare names, and numeric net forms; Codex P86-H1, P87-H3).
    Returns list of ``(abs_start, abs_end, net_sexpr, parsed_net_id)``."""
    from kicad_parser import iter_footprint_blocks, _sexpr_children, _child_net
    spans = []
    for fp_start, _fp_end, fp_text, _raw_ref, key in iter_footprint_blocks(content):
        if key != component_ref:
            continue
        n = len(fp_text)
        depth = 0
        in_str = False
        i = 0
        while i < n:
            c = fp_text[i]
            if in_str:
                if c == '\\':
                    i += 2
                    continue
                if c == '"':
                    in_str = False
                i += 1
                continue
            if c == '"':
                in_str = True
                i += 1
                continue
            if c == '#':
                while i < n and fp_text[i] not in '\r\n':
                    i += 1
                continue
            if c == '(':
                depth += 1
                if depth == 2:
                    p = i + 1
                    while p < n:
                        _cp = fp_text[p]
                        if _cp in ' \t\r\n':
                            p += 1
                        elif _cp == '#':
                            while p < n and fp_text[p] not in '\r\n':
                                p += 1
                        else:
                            break
                    q = p
                    while q < n and fp_text[q] not in ' \t\r\n()"#':
                        q += 1
                    if fp_text[p:q] == 'pad' and q < n and fp_text[q] in ' \t\r\n#"':
                        d2 = 1
                        j = i + 1
                        ins2 = False
                        while j < n and d2 > 0:
                            ch = fp_text[j]
                            if ins2:
                                if ch == '\\':
                                    j += 2
                                    continue
                                if ch == '"':
                                    ins2 = False
                                j += 1
                                continue
                            if ch == '"':
                                ins2 = True
                            elif ch == '#':
                                while j < n and fp_text[j] not in '\r\n':
                                    j += 1
                                continue
                            elif ch == '(':
                                d2 += 1
                            elif ch == ')':
                                d2 -= 1
                            j += 1
                        if d2 != 0:
                            if strict:
                                raise RuntimeError(f"Unclosed (pad ...) block in footprint {component_ref!r}")
                            break
                        pad_text = fp_text[i:j]
                        k = q
                        while k < j:
                            _ck = fp_text[k]
                            if _ck in ' \t\r\n':
                                k += 1
                            elif _ck == '#':
                                while k < j and fp_text[k] not in '\r\n':
                                    k += 1
                            else:
                                break
                        parsed_num = None
                        if k < j and fp_text[k] == '"':
                            k += 1
                            buf = []
                            while k < j and fp_text[k] != '"':
                                if fp_text[k] == '\\' and k + 1 < j:
                                    buf.append(fp_text[k + 1])
                                    k += 2
                                else:
                                    buf.append(fp_text[k])
                                    k += 1
                            if k < j and fp_text[k] == '"':
                                parsed_num = ''.join(buf)
                        else:
                            k2 = k
                            while k2 < j and fp_text[k2] not in ' \t\r\n()"#':
                                k2 += 1
                            if k2 > k:
                                parsed_num = fp_text[k:k2]
                        if parsed_num == pad_number:
                            nspans = _find_all_depth1_net_child_spans(pad_text)
                            if len(nspans) == 1:
                                ns, ne = nspans[0]
                                _nsexpr = pad_text[ns:ne]
                                _pch, _ = _sexpr_children(pad_text)
                                _cn_p = _child_net(_pch, name_to_id or {})
                                _pnid = int(_cn_p[0]) if _cn_p is not None else None
                                spans.append((fp_start + i + ns, fp_start + i + ne, _nsexpr, _pnid))
                            elif strict:
                                raise RuntimeError(
                                    f"Pad {component_ref}:{pad_number} has {len(nspans)} (net ...) children (expected 1)"
                                )
                        depth -= 1
                        i = j
                        continue
            elif c == ')':
                if depth > 0:
                    depth -= 1
            i += 1
        if spans:
            return spans
    return spans


def apply_planned_stub_net_swaps_in_content(
    content: str,
    transitions,
    net_id_to_name: Optional[Dict[int, str]] = None,
    pad_pairs=None,
) -> Tuple[str, int, int]:
    """Transactionally relabel exact planned stub segments/vias (and optional pad pairs)
    in serialized ``.kicad_pcb`` content (Codex P85-H1, P86-H1, P86-H2, P86-M3, P86-M4)."""
    from collections import Counter as _SwWCounter
    from kicad_parser import (
        _track_blocks, _track_from_tokens, _track_locked,
        _via_blocks, _via_geometry_from_tokens, _via_type_from_block,
        _sexpr_children, _block_uuid, _VIA_PREFIX_RE,
        _child_net, extract_nets as _en_sw, board_uses_name_nets as _is_named_sw,
    )

    if not isinstance(transitions, (list, tuple)):
        raise RuntimeError(f"Malformed transitions container: {type(transitions).__name__}")
    if pad_pairs is not None and not isinstance(pad_pairs, (list, tuple)):
        raise RuntimeError(f"Malformed pad_pairs container: {type(pad_pairs).__name__}")

    board_nets, board_name_to_id = _en_sw(content)
    board_is_named = _is_named_sw(content)

    # Codex P87-M2 & P88-M2: board_nets is strictly authoritative.
    # - On numeric-net boards, integer net IDs come strictly from board_nets;
    #   caller net_id_to_name cannot disagree with board_nets or invent unknown IDs.
    # - On KiCad 10 name-only boards, synthetic integer IDs depend on first-appearance
    #   order, which can shift after an earlier swap transaction in the same run.
    #   Validate caller net_id_to_name against the authoritative set of board net NAMES,
    #   reject unknown/forged names or duplicate non-empty name bindings, and use the
    #   caller's validated synthetic ID mapping consistently across sequential swaps.
    if not board_is_named or net_id_to_name is None:
        auth_id_to_name = {nid: net.name for nid, net in board_nets.items()}
        auth_id_to_name.setdefault(0, "")
        # Codex P90-M4: bind exact canonical net names first; escaped aliases only
        # when they do not collide with any exact canonical name or another alias.
        _exact_names_num = {net.name for net in board_nets.values()} | {""}
        name_to_id = dict(board_name_to_id)
        for _bnid, _bnet in board_nets.items():
            name_to_id[_bnet.name] = _bnid
        _esc_counts_num: Dict[str, int] = {}
        for _bnet in board_nets.values():
            _en = _escape_net_name(_bnet.name)
            _esc_counts_num[_en] = _esc_counts_num.get(_en, 0) + 1
        for _bnid, _bnet in board_nets.items():
            _en = _escape_net_name(_bnet.name)
            if _en not in _exact_names_num and _esc_counts_num.get(_en) == 1:
                name_to_id[_en] = _bnid
        if net_id_to_name is not None:
            if not isinstance(net_id_to_name, dict):
                raise RuntimeError(f"Malformed net_id_to_name mapping: {type(net_id_to_name).__name__}")
            for _nid, _nname in net_id_to_name.items():
                if not (isinstance(_nid, int) and not isinstance(_nid, bool) and _nid >= 0 and isinstance(_nname, str)):
                    raise RuntimeError(f"Invalid net_id_to_name entry: {_nid!r}: {_nname!r}")
                if _nid in auth_id_to_name:
                    _auth_nm = auth_id_to_name[_nid]
                    _auth_esc = _escape_net_name(_auth_nm)
                    _valid_alias = (_auth_esc not in _exact_names_num and _esc_counts_num.get(_auth_esc) == 1)
                    if _nname != _auth_nm and not (_valid_alias and _nname == _auth_esc):
                        raise RuntimeError(
                            f"Caller net_id_to_name disagrees with board net {_nid}: "
                            f"got {_nname!r}, board has {_auth_nm!r}"
                        )
    else:
        if not isinstance(net_id_to_name, dict):
            raise RuntimeError(f"Malformed net_id_to_name mapping: {type(net_id_to_name).__name__}")
        # Codex P90-M4: resolve exact canonical net names FIRST; accept an escaped
        # alias ONLY when it is not itself a canonical board net name and maps to
        # exactly one canonical net unambiguously (prevents `A"B` vs `A"B` collision!).
        exact_canon_names = {bnet.name for bnet in board_nets.values()} | {""}
        escaped_to_canons: Dict[str, List[str]] = {}
        for _bnet in board_nets.values():
            _en = _escape_net_name(_bnet.name)
            if _en not in exact_canon_names:
                escaped_to_canons.setdefault(_en, []).append(_bnet.name)
        unambig_escaped_alias = {
            _en: _cs[0] for _en, _cs in escaped_to_canons.items() if len(_cs) == 1
        }
        auth_id_to_name = {0: ""}
        name_to_id = {"": 0}
        seen_canon: Dict[str, int] = {"": 0}
        for _nid, _nname in net_id_to_name.items():
            if not (isinstance(_nid, int) and not isinstance(_nid, bool) and _nid >= 0 and isinstance(_nname, str)):
                raise RuntimeError(f"Invalid net_id_to_name entry: {_nid!r}: {_nname!r}")
            if _nid == 0:
                if _nname != "":
                    raise RuntimeError(f"Invalid net_id_to_name entry for net 0: {_nname!r}")
                auth_id_to_name[0] = ""
                continue
            if _nname == "":
                raise RuntimeError(
                    f"Caller net_id_to_name references unknown board net {_nid}: {_nname!r}"
                )
            if _nname in exact_canon_names:
                _canon = _nname
            elif _nname in unambig_escaped_alias:
                _canon = unambig_escaped_alias[_nname]
            else:
                raise RuntimeError(
                    f"Caller net_id_to_name references unknown board net {_nid}: {_nname!r}"
                )
            if _canon in seen_canon and seen_canon[_canon] != _nid:
                raise RuntimeError(
                    f"Duplicate synthetic net IDs for board net {_canon!r}: "
                    f"{seen_canon[_canon]} vs {_nid}"
                )
            seen_canon[_canon] = _nid
            auth_id_to_name[_nid] = _canon
            name_to_id[_canon] = _nid
        _next_id = (max(auth_id_to_name.keys()) + 1) if auth_id_to_name else 1
        for _bnet in board_nets.values():
            if _bnet.name not in seen_canon:
                while _next_id in auth_id_to_name:
                    _next_id += 1
                seen_canon[_bnet.name] = _next_id
                auth_id_to_name[_next_id] = _bnet.name
                name_to_id[_bnet.name] = _next_id
                _next_id += 1
        for _en, _canon in unambig_escaped_alias.items():
            if _canon in seen_canon:
                name_to_id[_en] = seen_canon[_canon]

    # Codex P90-M4 & P91-H7: build a bijective RAW-escaped lookup table for parsing
    # serialized `(net "...")` tokens out of `content` so distinct nets `A"B` and `A\"B`
    # NEVER collide during structural pad/segment/via verification!
    raw_name_to_id: Dict[str, int] = {"": 0}
    for _anid, _anm in auth_id_to_name.items():
        raw_name_to_id[_escape_net_name(_anm)] = _anid
        if _anm not in raw_name_to_id:
            raw_name_to_id[_anm] = _anid

    def _is_strict_nonneg_int(v):
        return isinstance(v, int) and not isinstance(v, bool) and v >= 0

    def _validate_transition(tr):
        if not isinstance(tr, (list, tuple)) or len(tr) != 5:
            raise RuntimeError(f"Malformed stub swap transition (expected 5-tuple): {tr!r}")
        stub_items, old_nid, new_nid, old_nname, new_nname = tr
        if not isinstance(stub_items, (list, tuple)):
            raise RuntimeError(f"Malformed stub_items in transition (must be list/tuple, not None): {stub_items!r}")
        if not _is_strict_nonneg_int(old_nid) or not _is_strict_nonneg_int(new_nid):
            raise RuntimeError(f"Invalid transition net IDs: old={old_nid!r}, new={new_nid!r}")
        if old_nid != 0 and old_nid not in auth_id_to_name:
            raise RuntimeError(f"Transition source net ID {old_nid} does not exist in board nets")
        if new_nid != 0 and new_nid not in auth_id_to_name:
            raise RuntimeError(f"Transition destination net ID {new_nid} does not exist in board nets")
        if old_nname is not None or new_nname is not None:
            if not isinstance(old_nname, str) or not isinstance(new_nname, str):
                raise RuntimeError(f"Invalid transition net names: old={old_nname!r}, new={new_nname!r}")
            if old_nid in auth_id_to_name and old_nname not in (auth_id_to_name[old_nid], _escape_net_name(auth_id_to_name[old_nid])):
                raise RuntimeError(f"Inconsistent old net name {old_nname!r} for net {old_nid} (board has {auth_id_to_name[old_nid]!r})")
            if new_nid in auth_id_to_name and new_nname not in (auth_id_to_name[new_nid], _escape_net_name(auth_id_to_name[new_nid])):
                raise RuntimeError(f"Inconsistent new net name {new_nname!r} for net {new_nid} (board has {auth_id_to_name[new_nid]!r})")
        if board_is_named:
            # Codex P89-M2 & P89-M3: always serialize the canonical board net name
            # from auth_id_to_name[new_nid] (never re-escaping a caller's pre-escaped
            # alias, and enforcing net 0 == "").
            eff_new_name = auth_id_to_name.get(new_nid)
            if not isinstance(eff_new_name, str):
                raise RuntimeError(f"Name-based board requires valid net name for destination net {new_nid}")
            if new_nid == 0 and eff_new_name != "":
                raise RuntimeError(f"Name-based board net 0 must have empty name, got {eff_new_name!r}")
            if new_nid > 0 and not eff_new_name:
                raise RuntimeError(f"Name-based board requires non-empty net name for destination net {new_nid}")
            new_net_sexpr = f'(net "{_escape_net_name(eff_new_name)}")'
        else:
            new_net_sexpr = f'(net {new_nid})'
        return stub_items, old_nid, new_nid, new_net_sexpr

    validated = [_validate_transition(tr) for tr in transitions]

    has_copper_work = any(bool(v[0]) for v in validated)
    has_pad_work = bool(pad_pairs)
    if not has_copper_work and not has_pad_work:
        return content, 0, 0

    seg_records = []
    via_records = []
    if has_copper_work:
        t_blocks, _ = _track_blocks(content)
        for kind, off, blk in t_blocks:
            if kind != 'segment':
                continue
            f, _why = _track_from_tokens('segment', blk, raw_name_to_id)
            if f is None:
                continue
            p0 = (round(float(f['start'][0]), 6), round(float(f['start'][1]), 6))
            p1 = (round(float(f['end'][0]), 6), round(float(f['end'][1]), 6))
            seg_records.append({
                'off': off, 'blk': blk,
                'p0': min(p0, p1), 'p1': max(p0, p1),
                'layer': str(f['layer']),
                'width': round(float(f['width']), 6),
                'net_id': int(f['net_id']),
                'locked': bool(f['locked']),
                'uuid': str(f['uuid'] or '').strip().lower(),
            })

        for off, blk in _via_blocks(content):
            m = _VIA_PREFIX_RE.match(blk)
            if m:
                geom = (m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), m.group(6))
            else:
                geom, _why = _via_geometry_from_tokens(blk)
                if geom is None:
                    continue
            ch, _bw = _sexpr_children(blk)
            cn = _child_net(ch, raw_name_to_id)
            vn_id = int(cn[0]) if cn is not None else 0
            vt = _via_type_from_block(blk)
            via_records.append({
                'off': off, 'blk': blk,
                'pos': (round(float(geom[0]), 6), round(float(geom[1]), 6)),
                'size': round(float(geom[2]), 6),
                'drill': round(float(geom[3]), 6),
                'layers': tuple(sorted((str(geom[4]), str(geom[5])))),
                'via_type': str(vt or 'through').lower(),
                'net_id': vn_id,
                'locked': bool(_track_locked(blk)),
                'uuid': str(_block_uuid(blk) or '').strip().lower(),
            })

    edits = []
    used_seg_offs = set()
    used_via_offs = set()
    seg_swapped = 0
    via_swapped = 0

    for stub_items, old_nid, new_nid, new_net_sexpr in validated:
        if not stub_items:
            continue
        specs = []
        for rec in stub_items:
            if not isinstance(rec, (list, tuple)) or not rec:
                raise RuntimeError(f"Unsupported planned stub record: {rec!r}")
            kind = rec[0]
            if kind == 'seg' and len(rec) >= 4:
                p0 = (round(float(rec[1][0]), 6), round(float(rec[1][1]), 6))
                p1 = (round(float(rec[2][0]), 6), round(float(rec[2][1]), 6))
                lyr = str(rec[3])
                w = round(float(rec[4]), 6) if len(rec) >= 5 and rec[4] is not None else None
                lk = bool(rec[5]) if len(rec) >= 6 and rec[5] is not None else None
                u = str(rec[6]).strip().lower() if len(rec) >= 7 and rec[6] else ''
                specs.append(('seg', min(p0, p1), max(p0, p1), lyr, w, lk, u))
            elif kind == 'via' and len(rec) >= 2:
                vp = (round(float(rec[1][0]), 6), round(float(rec[1][1]), 6))
                sz = round(float(rec[2]), 6) if len(rec) >= 3 and rec[2] is not None else None
                dr = round(float(rec[3]), 6) if len(rec) >= 4 and rec[3] is not None else None
                vl = tuple(sorted((str(rec[4][0]), str(rec[4][-1])))) if len(rec) >= 5 and rec[4] else None
                vt = str(rec[5]).lower() if len(rec) >= 6 and rec[5] else None
                lk = bool(rec[6]) if len(rec) >= 7 and rec[6] is not None else None
                u = str(rec[7]).strip().lower() if len(rec) >= 8 and rec[7] else ''
                raw_nid = None
                if len(rec) >= 9 and rec[8] is not None:
                    if not _is_strict_nonneg_int(rec[8]):
                        raise RuntimeError(f"Invalid via raw_net_id in planned stub record: {rec!r}")
                    raw_nid = rec[8]
                specs.append(('via', vp, sz, dr, vl, vt, lk, u, raw_nid))
            else:
                raise RuntimeError(f"Unsupported planned stub record: {rec!r}")

        for sp, need in _SwWCounter(specs).items():
            if sp[0] == 'seg':
                _, sp0, sp1, slyr, sw, slk, su = sp
                cands = []
                for sr in seg_records:
                    if sr['off'] in used_seg_offs or sr['net_id'] != old_nid:
                        continue
                    if sr['p0'] != sp0 or sr['p1'] != sp1 or sr['layer'] != slyr:
                        continue
                    if sw is not None and sr['width'] != sw:
                        continue
                    if slk is not None and sr['locked'] != slk:
                        continue
                    if su and sr['uuid'] != su:
                        continue
                    cands.append(sr)
                if len(cands) != need:
                    raise RuntimeError(
                        f"Serialized swap segment mismatch for net {old_nid}: "
                        f"found {len(cands)}, expected {need} for {sp!r}"
                    )
                for sr in cands:
                    nspans = _find_all_depth1_net_child_spans(sr['blk'])
                    if len(nspans) != 1:
                        raise RuntimeError(
                            f"Serialized swap segment has {len(nspans)} (net ...) children (expected 1) at offset {sr['off']}"
                        )
                    used_seg_offs.add(sr['off'])
                    edits.append((sr['off'] + nspans[0][0], sr['off'] + nspans[0][1], new_net_sexpr))
                    seg_swapped += 1
            else:
                _, svp, ssz, sdr, svl, svt, slk, su, sraw_nid = sp
                match_nid = sraw_nid if sraw_nid is not None else old_nid
                cands = []
                for vr in via_records:
                    if vr['off'] in used_via_offs or vr['net_id'] != match_nid:
                        continue
                    if vr['pos'] != svp:
                        continue
                    if ssz is not None and vr['size'] != ssz:
                        continue
                    if sdr is not None and vr['drill'] != sdr:
                        continue
                    if svl is not None and vr['layers'] != svl:
                        continue
                    if svt is not None and vr['via_type'] != svt:
                        continue
                    if slk is not None and vr['locked'] != slk:
                        continue
                    if su and vr['uuid'] != su:
                        continue
                    cands.append(vr)
                if len(cands) != need:
                    raise RuntimeError(
                        f"Serialized swap via mismatch for net {match_nid} (planned {old_nid}): "
                        f"found {len(cands)}, expected {need} for {sp!r}"
                    )
                for vr in cands:
                    nspans = _find_all_depth1_net_child_spans(vr['blk'])
                    if len(nspans) != 1:
                        raise RuntimeError(
                            f"Serialized swap via has {len(nspans)} (net ...) children (expected 1) at offset {vr['off']}"
                        )
                    used_via_offs.add(vr['off'])
                    edits.append((vr['off'] + nspans[0][0], vr['off'] + nspans[0][1], new_net_sexpr))
                    via_swapped += 1

    # Codex P86-H1 & P87-H3: include pad-net swaps in the SAME atomic transaction against
    # immutable content, rejecting duplicate same-number pads AND stale/mismatched source nets!
    if pad_pairs:
        for pair in pad_pairs:
            # Codex P88-M3: EVERY transactional pad swap MUST specify strict non-negative
            # integer expected source net IDs (no 2-tuples, no None bypasses).
            if (not isinstance(pair, (list, tuple)) or len(pair) != 4
                    or pair[0] is None or pair[1] is None
                    or not _is_strict_nonneg_int(pair[2])
                    or not _is_strict_nonneg_int(pair[3])):
                raise RuntimeError(
                    f"Malformed pad swap pair (expected 4-tuple with int expected net IDs): {pair!r}"
                )
            p1, p2, exp_nid1, exp_nid2 = pair[0], pair[1], pair[2], pair[3]
            if exp_nid1 != 0 and exp_nid1 not in auth_id_to_name:
                raise RuntimeError(f"Expected pad source net ID {exp_nid1} does not exist in board nets")
            if exp_nid2 != 0 and exp_nid2 not in auth_id_to_name:
                raise RuntimeError(f"Expected pad source net ID {exp_nid2} does not exist in board nets")
            sp1 = _find_pad_net_spans_structural(content, p1.component_ref, p1.pad_number, strict=True, name_to_id=raw_name_to_id)
            sp2 = _find_pad_net_spans_structural(content, p2.component_ref, p2.pad_number, strict=True, name_to_id=raw_name_to_id)
            if len(sp1) != 1 or len(sp2) != 1:
                raise RuntimeError(
                    f"Ambiguous or missing pad net span(s) for swap: "
                    f"{p1.component_ref}:{p1.pad_number} (found {len(sp1)}), "
                    f"{p2.component_ref}:{p2.pad_number} (found {len(sp2)})"
                )
            if sp1[0][3] != exp_nid1:
                raise RuntimeError(
                    f"Stale serialized source net on pad {p1.component_ref}:{p1.pad_number}: "
                    f"found net {sp1[0][3]!r}, expected {exp_nid1!r}"
                )
            if sp2[0][3] != exp_nid2:
                raise RuntimeError(
                    f"Stale serialized source net on pad {p2.component_ref}:{p2.pad_number}: "
                    f"found net {sp2[0][3]!r}, expected {exp_nid2!r}"
                )
            net1_text = sp1[0][2]
            net2_text = sp2[0][2]
            edits.append((sp1[0][0], sp1[0][1], net2_text))
            edits.append((sp2[0][0], sp2[0][1], net1_text))

    edits_asc = sorted(edits, key=lambda e: (e[0], e[1]))
    for idx_e in range(1, len(edits_asc)):
        if edits_asc[idx_e][0] < edits_asc[idx_e - 1][1]:
            raise RuntimeError(
                f"Overlapping transactional swap edits: {edits_asc[idx_e - 1][:2]} vs {edits_asc[idx_e][:2]}"
            )
    for a, b, repl in reversed(edits_asc):
        content = content[:a] + repl + content[b:]
    return content, seg_swapped, via_swapped

def swap_segment_nets_at_positions(content: str, positions: set,
                                   old_net_id: int, new_net_id: int,
                                   layer: str = None,
                                   old_net_name: str = None,
                                   new_net_name: str = None) -> Tuple[str, int]:
    """
    Swap net IDs of segments that have endpoints at the given positions.

    Args:
        content: KiCad file content
        positions: Set of position keys to match
        old_net_id: Net ID to replace
        new_net_id: Net ID to replace with
        layer: Optional layer name to filter segments. When specified, only segments
               on this layer are swapped. This prevents incorrectly swapping
               stubs that share XY coordinates but are on different layers.
        old_net_name: For KiCad 10, the net name to match/replace
        new_net_name: For KiCad 10, the replacement net name

    Returns (modified_content, count_of_swapped_segments).
    """
    use_names = old_net_name is not None and new_net_name is not None

    if use_names:
        # KiCad 10: match (net "name")
        segment_pattern = r'\(segment\s+\(start\s+([\d.-]+)\s+([\d.-]+)\)\s+\(end\s+([\d.-]+)\s+([\d.-]+)\)\s+\(width[^)]*\)\s+\(layer\s+"?([^")]+)"?\).*?\(net\s+"((?:[^"\\]|\\.)*)"\)'
    else:
        # KiCad 9: match (net <id>)
        segment_pattern = r'\(segment\s+\(start\s+([\d.-]+)\s+([\d.-]+)\)\s+\(end\s+([\d.-]+)\s+([\d.-]+)\)\s+\(width[^)]*\)\s+\(layer\s+"?([^")]+)"?\).*?\(net\s+(\d+)\)'

    count = 0

    def replace_net(match):
        nonlocal count
        start_x, start_y = float(match.group(1)), float(match.group(2))
        end_x, end_y = float(match.group(3)), float(match.group(4))
        seg_layer = match.group(5)

        start_key = pos_key(start_x, start_y)
        end_key = pos_key(end_x, end_y)

        # Check if this segment has endpoints in our position set and correct net
        if use_names:
            # group(6) is the RAW escaped file text; the caller's names are the
            # parser's unescaped display names (#312/#264 escaping family --
            # without this, backslash-named nets silently evade the swap).
            raw_net = match.group(6)
            matches_net = _unescape_kicad_string(raw_net) == old_net_name
        else:
            seg_net_id = int(match.group(6))
            matches_net = seg_net_id == old_net_id

        if matches_net and (start_key in positions or end_key in positions):
            if layer is None or seg_layer == layer:
                count += 1
                if use_names:
                    # Replace the raw token as it appears in the file; write the
                    # new name RE-ESCAPED or a backslash name ships under-escaped.
                    return match.group(0).replace(
                        f'(net "{raw_net}")',
                        f'(net "{_escape_net_name(new_net_name)}")')
                else:
                    return match.group(0).replace(f'(net {old_net_id})', f'(net {new_net_id})')
        return match.group(0)

    result = re.sub(segment_pattern, replace_net, content, flags=re.DOTALL)
    return result, count


_SEXPR_TOK_RE = re.compile(r'"(?:[^"\\]|\\.)*"|[()"]')

try:
    import os as _kw_os
    import sys as _kw_sys
    _kw_rust_dir = _kw_os.path.abspath(
        _kw_os.path.join(_kw_os.path.dirname(__file__), '..', 'rust_router'))
    if _kw_rust_dir not in _kw_sys.path:
        _kw_sys.path.insert(0, _kw_rust_dir)
    from grid_router import (
        assert_balanced_sexpr_fast as _rust_assert_balanced_sexpr,
        strip_segments_fast as _rust_strip_segments_fast,
        strip_vias_fast as _rust_strip_vias_fast,
    )
except Exception:
    _rust_assert_balanced_sexpr = None
    _rust_strip_segments_fast = None
    _rust_strip_vias_fast = None


def assert_balanced_sexpr(text: str, label: str = 'board'):
    """#523 backstop: refuse to write a structurally broken board.

    Quote-aware paren balance of the full text must be non-negative at every
    prefix and exactly zero at EOF, with no unclosed string; a text transform
    that ate or duplicated a paren otherwise ships a file KiCad cannot load
    while check_drc/check_connected (text parsers) grade it normally -- the
    worst kind of corruption, invisible to our own checkers.
    Raises ValueError; callers must NOT catch-and-continue.
    """
    if _rust_assert_balanced_sexpr is not None:
        ok, depth, in_str = _rust_assert_balanced_sexpr(text)
        if not ok:
            raise ValueError(
                f"{label}: refusing to write structurally broken s-expression "
                f"(paren depth {depth}, in_string={in_str}) -- a text transform "
                f"corrupted the board (#523)")
        return
    depth = 0
    for m in _SEXPR_TOK_RE.finditer(text):
        tok = m.group(0)
        ch = tok[0]
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth < 0:
                raise ValueError(
                    f"{label}: refusing to write structurally broken s-expression "
                    f"(paren depth {depth}, in_string=False) -- a text transform "
                    f"corrupted the board (#523)")
        elif len(tok) == 1:  # unclosed opening quote '"' -> fail immediately, O(N)
            raise ValueError(
                f"{label}: refusing to write structurally broken s-expression "
                f"(paren depth {depth}, in_string=True) -- a text transform "
                f"corrupted the board (#523)")
    if depth != 0:
        raise ValueError(
            f"{label}: refusing to write structurally broken s-expression "
            f"(paren depth {depth}, in_string=False) -- a text transform "
            f"corrupted the board (#523)")


def _iter_top_level_blocks(content: str, keyword: str):
    """Yield (start, end) spans of structural board-level `(<keyword> ...)` blocks
    using a whole-document quote-and-escape-aware S-expression walker (Codex P77-H1).
    NEVER matches `(<keyword> ...)` appearing inside quoted strings such as
    `(gr_text "(segment ...)")` or nested inside `(footprint ...)`!"""
    n = len(content)
    kw_len = len(keyword)
    target_depth = 2 if re.match(r'(?:\s|#[^\r\n]*)*\(\s*kicad_pcb\b', content) else 1
    depth = 0
    in_str = False
    i = 0
    while i < n:
        ch = content[i]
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
        if ch == '#':
            while i < n and content[i] not in '\r\n':
                i += 1
            continue
        if ch == '(':
            depth += 1
            if depth == target_depth:
                p = i + 1
                # Codex P92-M3: skip BOTH whitespace AND `# ...` comments before keyword!
                while p < n:
                    _ch_k = content[p]
                    if _ch_k in ' \t\r\n':
                        p += 1
                    elif _ch_k == '#':
                        while p < n and content[p] not in '\r\n':
                            p += 1
                    else:
                        break
                if (content.startswith(keyword, p)
                        and p + kw_len < n
                        and content[p + kw_len] in ' \t\r\n()#'):
                    start = i
                    i += 1
                    while i < n and depth >= target_depth:
                        c2 = content[i]
                        if in_str:
                            if c2 == '\\':
                                i += 2
                                continue
                            if c2 == '"':
                                in_str = False
                        elif c2 == '"':
                            in_str = True
                        elif c2 == '#':
                            while i < n and content[i] not in '\r\n':
                                i += 1
                            continue
                        elif c2 == '(':
                            depth += 1
                        elif c2 == ')':
                            depth -= 1
                        i += 1
                    yield start, i
                    continue
            i += 1
            continue
        if ch == ')':
            if depth > 0:
                depth -= 1
            i += 1
            continue
        i += 1


def remove_segments_from_content(content: str, segments: List,
                                 net_id_to_name: Dict = None,
                                 unmatched_out: List = None,
                                 match_width: bool = False,
                                 match_exact: bool = False) -> Tuple[str, int]:
    """Delete whole ``(segment ...)`` blocks matching the given segments.

    Used by the dead-end sweep (issue #84) to strip original input-file copper
    that prune_dead_end_segments flagged as a dead end -- copper the writer would
    otherwise carry into the output verbatim. A segment is matched by its
    unordered endpoint pair plus layer and net, which uniquely identifies it
    (a duplicate with the same endpoints/layer/net is interchangeable). The whole
    block (including its trailing uuid) is removed, not just the net token.

    Returns ``(modified_content, count_removed)``.
    """
    if not segments:
        return content, 0

    _has_locked_text = 'locked' in content
    _has_target_uuid = any(bool(getattr(_s, 'uuid', '')) for _s in segments)
    _has_noncanon_s = ('#' in content or '( ' in content or '(\t' in content or '(\n' in content or '(\r' in content)
    if (_rust_strip_segments_fast is not None
            and not _has_locked_text and not _has_target_uuid and not match_width and not match_exact and not _has_noncanon_s):
        _nmap = ({int(k): str(v) for k, v in net_id_to_name.items()}
                 if net_id_to_name else None)
        _targets = []
        for _s in segments:
            _nid = int(_s.net_id)
            _nm = _nmap.get(_nid) if _nmap else None
            _targets.append((
                float(_s.start_x), float(_s.start_y),
                float(_s.end_x), float(_s.end_y),
                str(_s.layer), _nm, _nid,
            ))
        _out, _count, _unm_idx = _rust_strip_segments_fast(
            content, _targets, _nmap, POSITION_DECIMALS)
        if unmatched_out is not None and _unm_idx:
            for _i in _unm_idx:
                unmatched_out.append(segments[_i])
        return _out, _count

    # Net tokens are resolved PER BLOCK, in whichever dialect that block
    # uses -- never from a file-level gate. The #369 A1 gate (match by the
    # format the file "uses") still assumed a HOMOGENEOUS file; a MIXED-
    # dialect board -- which this repo's own chain produces (#748/#749:
    # segments `(net 6)` beside name-ref pads) -- reads as name-style, so
    # every numeric segment block silently evaded the strip. Measured on
    # the #622 bench: a force-rerouted net's stale input diagonal shipped
    # verbatim and CROSSED the net routed into its vacated corridor (a
    # hard short at (128.6, 64.2), the route.py same-call-shorts class).
    # Both a numeric and a name ref now canonicalize to the same key.
    def _canon(nid):
        return net_id_to_name.get(nid, nid) if net_id_to_name else nid

    def seg_key(p1, p2, layer, net_token):
        return (frozenset((p1, p2)), layer, net_token)

    def _seg_exact_key(x1, y1, x2, y2, layer, net_token, width, locked):
        a0 = (round(float(x1), 6), round(float(y1), 6))
        a1 = (round(float(x2), 6), round(float(y2), 6))
        return (min(a0, a1), max(a0, a1), str(layer or ''), net_token, round(float(width or 0.0), 6), bool(locked))

    # COUNTED multiset, not a set (#318 follow-up): a board can legitimately
    # carry N identical-span segments with only K < N of them strip-listed
    # (sechzig /PWR1V35: two byte-identical slivers, cleanup removed one). A
    # set-based match deleted EVERY block with the key, including the keeper.
    from collections import Counter
    targets = Counter()
    by_key = {}
    target_by_uuid = {}
    for s in segments:
        if match_exact:
            k = _seg_exact_key(
                s.start_x, s.start_y, s.end_x, s.end_y,
                s.layer, _canon(s.net_id), getattr(s, 'width', 0.0),
                getattr(s, 'locked', False),
            )
        else:
            k = seg_key(pos_key(s.start_x, s.start_y),
                        pos_key(s.end_x, s.end_y), s.layer, _canon(s.net_id))
        targets[k] += 1
        by_key.setdefault(k, []).append(s)
        _su = (getattr(s, 'uuid', '') or '').strip()
        if _su:
            target_by_uuid[_su] = (k, s)

    start_re = re.compile(r'\(start\s+([\d.-]+)\s+([\d.-]+)\s*\)')
    end_re = re.compile(r'\(end\s+([\d.-]+)\s+([\d.-]+)\s*\)')
    width_re = re.compile(r'\(width\s+([\d.-]+)\s*\)')
    uuid_re = re.compile(r'\((?:uuid|tstamp)\s+"?([^"\s)]+)"?\s*\)')
    locked_re = re.compile(r'\(locked(?:\s+(?:yes|true))?\s*\)|(?<=\s)locked(?=[\s)])')
    # Singular, or KiCad 9's mask-exposed (layers "F.Cu" "F.Mask"), which the
    # parser models on its copper layer (#1158) -- so the strip must find it.
    layer_re = re.compile(r'\(layer\s+"?([^"\s)]+)"?\s*\)|\(layers\s+(?:"[^"]*"\s+)*"([^"]+\.Cu)"')
    net_name_re = re.compile(r'\(net\s+"((?:[^"\\]|\\.)*)"\s*\)')
    net_id_re = re.compile(r'\(net\s+(\d+)\s*\)')
    if match_exact:
        from kicad_parser import (
            _track_locked as _kp_seg_locked,
            _sexpr_children as _kp_seg_children,
            kiid_from_tstamp as _kp_kiid_from_tstamp,
        )
    else:
        _kp_seg_locked = None
        _kp_seg_children = None
        _kp_kiid_from_tstamp = None

    # Scan structural top-level (segment ...) blocks via whole-document walker (Codex P77-H1).
    out = []
    pos = 0
    count = 0
    for j, k in _iter_top_level_blocks(content, 'segment'):
        out.append(content[pos:j])
        block = content[j:k]
        keep = True
        if match_exact:
            # Codex P76-H1: parse exact segment tokens via kicad_parser._sexpr_children
            # so any valid KiCad whitespace/ordering/layer syntax matches the parser 100%!
            def _unq_seg_tok(_t):
                if len(_t) >= 2 and _t[0] == '"' and _t[-1] == '"':
                    return _unescape_kicad_string(_t[1:-1])
                return _t
            _sch, _ = _kp_seg_children(block)
            _s_arg = (_sch.get('start') or [None])[0]
            _e_arg = (_sch.get('end') or [None])[0]
            _l_arg = (_sch.get('layer') or [None])[0]
            _ls_arg = (_sch.get('layers') or [None])[0]
            _lyr_val = None
            if _l_arg and len(_l_arg) >= 1:
                _lyr_val = _unq_seg_tok(_l_arg[0])
            elif _ls_arg:
                for _lt in _ls_arg:
                    _u = _unq_seg_tok(_lt)
                    if _u.endswith('.Cu'):
                        _lyr_val = _u
                        break
            if _s_arg and len(_s_arg) >= 2 and _e_arg and len(_e_arg) >= 2 and _lyr_val:
                try:
                    _sx_v, _sy_v = float(_s_arg[0]), float(_s_arg[1])
                    _ex_v, _ey_v = float(_e_arg[0]), float(_e_arg[1])
                    _w_arg = (_sch.get('width') or [None])[0]
                    blk_w_raw = float(_w_arg[0]) if (_w_arg and len(_w_arg) >= 1) else 0.0
                    _n_arg = (_sch.get('net') or [None])[0]
                    if _n_arg and len(_n_arg) >= 1:
                        _nt0 = _n_arg[0]
                        if len(_nt0) >= 2 and _nt0[0] == '"' and _nt0[-1] == '"':
                            _unq_n = _unescape_kicad_string(_nt0[1:-1])
                            net_token = _canon(0) if _unq_n == '' else _unq_n
                        elif _nt0.isdigit():
                            net_token = _canon(int(_nt0))
                        else:
                            net_token = _nt0
                    else:
                        net_token = None
                    _u_arg = (_sch.get('uuid') or [None])[0]
                    if _u_arg and len(_u_arg) >= 1:
                        blk_uuid = _unq_seg_tok(_u_arg[0]).strip()
                    else:
                        _t_arg = (_sch.get('tstamp') or [None])[0]
                        blk_uuid = (_kp_kiid_from_tstamp(_unq_seg_tok(_t_arg[0]).strip()) if (_t_arg and len(_t_arg) >= 1) else '').strip()
                    blk_locked = bool(_kp_seg_locked(block))
                    key = _seg_exact_key(
                        _sx_v, _sy_v, _ex_v, _ey_v, _lyr_val, net_token, blk_w_raw, blk_locked,
                    )
                    # Codex P75-H3 & P75-M1: require UUID + exact 6-decimal geometry + symmetric lock agreement!
                    if blk_uuid and blk_uuid in target_by_uuid:
                        uk, us = target_by_uuid[blk_uuid]
                        if uk == key and targets.get(uk, 0) > 0:
                            target_by_uuid.pop(blk_uuid, None)
                            targets[uk] -= 1
                            lst = by_key.get(uk)
                            if lst and us in lst:
                                lst.remove(us)
                            keep = False
                            count += 1
                    elif targets.get(key, 0) > 0:
                        cand_list = by_key.get(key) or []
                        chosen = None
                        for idx_c, cs in enumerate(cand_list):
                            _csu0 = (getattr(cs, 'uuid', '') or '').strip()
                            if _csu0 and _csu0 != blk_uuid:
                                continue
                            chosen = idx_c
                            break
                        if chosen is not None:
                            cs = cand_list.pop(chosen)
                            _csu = (getattr(cs, 'uuid', '') or '').strip()
                            if _csu:
                                target_by_uuid.pop(_csu, None)
                            targets[key] -= 1
                            keep = False
                            count += 1
                except (ValueError, TypeError):
                    pass
        else:
            from kicad_parser import _normalize_sexpr_delims as _kw_norm_s
            _blk_s = _kw_norm_s(block) if ('#' in block or '( ' in block or ' )' in block or '(\t' in block or '(\n' in block) else block
            ms, me, ml = start_re.search(_blk_s), end_re.search(_blk_s), layer_re.search(_blk_s)
            if ms and me and ml:
                mn = net_name_re.search(_blk_s)
                if mn:
                    _unq_sn = _unescape_kicad_string(mn.group(1))
                    net_token = _canon(0) if _unq_sn == '' else _unq_sn
                else:
                    mi = net_id_re.search(_blk_s)
                    net_token = _canon(int(mi.group(1))) if mi else None
                mu = uuid_re.search(_blk_s)
                blk_uuid = (mu.group(1) if mu else '').strip()
                blk_locked = bool(locked_re.search(_blk_s))
                mw = width_re.search(_blk_s)
                blk_w_raw = float(mw.group(1)) if mw else 0.0
                blk_w = round(blk_w_raw, 4) if mw else None
                key = seg_key(pos_key(float(ms.group(1)), float(ms.group(2))),
                              pos_key(float(me.group(1)), float(me.group(2))),
                              ml.group(1) or ml.group(2), net_token)
                if blk_uuid and blk_uuid in target_by_uuid:
                    uk, us = target_by_uuid.pop(blk_uuid)
                    if targets.get(uk, 0) > 0:
                        targets[uk] -= 1
                        lst = by_key.get(uk)
                        if lst and us in lst:
                            lst.remove(us)
                        keep = False
                        count += 1
                elif targets.get(key, 0) > 0:
                    cand_list = by_key.get(key) or []
                    chosen = None
                    for idx_c, cs in enumerate(cand_list):
                        if blk_locked and not getattr(cs, 'locked', False):
                            continue
                        _csu0 = getattr(cs, 'uuid', '') or ''
                        if blk_uuid and _csu0 and blk_uuid != _csu0:
                            continue
                        _csw = getattr(cs, 'width', None)
                        if blk_w is not None and _csw is not None and abs(round(float(_csw), 4) - blk_w) <= 1e-4:
                            chosen = idx_c
                            break
                    if chosen is None:
                        for idx_c, cs in enumerate(cand_list):
                            if blk_locked and not getattr(cs, 'locked', False):
                                continue
                            _csu0 = getattr(cs, 'uuid', '') or ''
                            if blk_uuid and _csu0 and blk_uuid != _csu0:
                                continue
                            _csw = getattr(cs, 'width', None)
                            if blk_w is not None and _csw is not None:
                                continue
                            chosen = idx_c
                            break
                    if chosen is not None:
                        cs = cand_list.pop(chosen)
                        _csu = getattr(cs, 'uuid', '') or ''
                        if _csu:
                            target_by_uuid.pop(_csu, None)
                        targets[key] -= 1
                        keep = False
                        count += 1
        if keep:
            out.append(block)
        pos = k
    out.append(content[pos:])
    if unmatched_out is not None:
        # Strip targets whose block was NOT found (e.g. its layer/net token in
        # the text only matches after the writer's later transforms). The
        # residual post-transform pass retries EXACTLY these -- passing the
        # full list again would let round 2 consume a same-key KEEPER block
        # that round 1 legitimately left (the counted-multiset guarantee).
        for k, n in targets.items():
            if n > 0:
                unmatched_out.extend(by_key[k][:n])
    return ''.join(out), count


def remove_vias_from_content(content: str, vias: List,
                             net_id_to_name: Dict = None,
                             unmatched_out: List = None,
                             match_exact: bool = False) -> Tuple[str, int]:
    """Delete whole ``(via ...)`` blocks matching the given vias.

    Via twin of remove_segments_from_content: strips original input-file vias
    of a ripped/re-routed net that are no longer on the final board (#103 rip-
    existing; without this the old via AND its reroute's replacement both ship,
    stacking same-net drill pairs). Matched by position + net token by default;
    when ``match_exact=True`` (Codex P74-H4), matches by UUID first and then by
    exact counted identity ``(pos, net, size, drill, via_type, layers, locked, free)``
    so removing one stacked micro/blind/buried via NEVER strips the surviving via!
    Returns ``(modified_content, count_removed)``.
    """
    if not vias:
        return content, 0

    _has_noncanon_v = ('#' in content or '( ' in content or '(\t' in content or '(\n' in content or '(\r' in content)
    if _rust_strip_vias_fast is not None and not match_exact and not _has_noncanon_v:
        _nmap = ({int(k): str(v) for k, v in net_id_to_name.items()}
                 if net_id_to_name else None)
        _targets = []
        for _v in vias:
            _nid = int(_v.net_id)
            _nm = _nmap.get(_nid) if _nmap else None
            _targets.append((float(_v.x), float(_v.y), _nm, _nid))
        _out, _count, _unm_idx = _rust_strip_vias_fast(
            content, _targets, _nmap, POSITION_DECIMALS)
        if unmatched_out is not None and _unm_idx:
            for _i in _unm_idx:
                unmatched_out.append(vias[_i])
        return _out, _count

    # Net tokens resolved PER BLOCK in either dialect -- see the segment
    # twin above for the mixed-dialect hole this closes (#748/#749 boards:
    # numeric refs on copper beside name refs elsewhere read as name-style,
    # so every numeric block evaded the strip).
    def _canon(nid):
        return net_id_to_name.get(nid, nid) if net_id_to_name else nid

    # Counted multiset like the segment strip (#318 follow-up): only remove as
    # many blocks per key as were actually strip-listed.
    from collections import Counter
    targets = Counter()
    _v_by_key = {}
    target_by_uuid = {}

    if match_exact:
        from geometry_utils import _copper_order as _kw_cu_ord
        from kicad_parser import (
            _via_geometry_from_tokens as _kp_via_geom,
            _via_type_from_block as _kp_via_type,
            _track_locked as _kp_via_locked,
            _via_spec_from_block as _kp_via_spec,
            _VIA_FREE_RE as _kp_via_free_re,
            _sexpr_children as _kp_via_children,
            uuid_or_tstamp as _kp_via_uuid,
            kiid_from_tstamp as _kp_via_kiid,
        )
    else:
        _kw_cu_ord = None

    def _norm_tent(ta):
        if not ta:
            return ()
        if isinstance(ta, dict):
            return tuple(sorted((str(k), ' '.join(str(v).split())) for k, v in ta.items() if v is not None and str(v).strip()))
        if isinstance(ta, (list, tuple)):
            return tuple(str(x) for x in ta)
        return (str(ta),)

    def _exact_vkey(vx, vy, net_tok, vsz, vdr, vtype, vlyrs, vlocked, vfree, vtent):
        # Codex P75-H2 & P75-M1: match kicad_parser's exact canonicalization
        # (through -> ('F.Cu','B.Cu'), partial -> _copper_order-sorted 2-tuple,
        # 6-decimal coords/dims, symmetric locked/free, normalized tenting_attrs)!
        _vt = str(vtype or 'through').strip() or 'through'
        if _vt not in PARTIAL_VIA_TYPES:
            _vt = 'through'
        if _vt == 'through':
            _vl = ('F.Cu', 'B.Cu')
        else:
            _raw_l = [str(l) for l in (vlyrs or ('F.Cu', 'B.Cu'))]
            _pair = [_raw_l[0], _raw_l[-1]] if len(_raw_l) >= 2 else _raw_l
            if _kw_cu_ord is not None and len(_pair) == 2:
                _pair.sort(key=_kw_cu_ord)
            _vl = tuple(_pair)
        return (
            round(float(vx), 6),
            round(float(vy), 6),
            net_tok,
            round(float(vsz), 6),
            round(float(vdr), 6),
            _vt,
            _vl,
            bool(vlocked),
            bool(vfree),
            _norm_tent(vtent),
        )

    for v in vias:
        if match_exact:
            # Codex P76-H2: use raw on-disk net_id when propagate_via_cluster_nets
            # reassigned v.net_id in memory so exact file stripping matches the raw token!
            _raw_nid = getattr(v, '_raw_net_id', None)
            _nid_match = v.net_id if _raw_nid is None else _raw_nid
            _vk = _exact_vkey(
                v.x, v.y, _canon(_nid_match),
                getattr(v, 'size', 0.0), getattr(v, 'drill', 0.0),
                getattr(v, 'via_type', 'through'),
                getattr(v, 'layers', None),
                getattr(v, 'locked', False),
                getattr(v, 'free', False),
                getattr(v, 'tenting_attrs', None),
            )
            targets[_vk] += 1
            _v_by_key.setdefault(_vk, []).append(v)
            _vu = str(getattr(v, 'uuid', None) or '').strip()
            if _vu:
                target_by_uuid[_vu] = (_vk, v)
        else:
            _vk = (pos_key(v.x, v.y), _canon(v.net_id))
            targets[_vk] += 1
            _v_by_key.setdefault(_vk, []).append(v)

    at_re = re.compile(r'\(at\s+([\d.-]+)\s+([\d.-]+)\s*\)')
    net_name_re = re.compile(r'\(net\s+"((?:[^"\\]|\\.)*)"\s*\)')
    net_id_re = re.compile(r'\(net\s+(\d+)\s*\)')
    uuid_re = re.compile(r'\((?:uuid|tstamp)\s+"?([^"\s)]+)"?\s*\)')

    out = []
    pos = 0
    count = 0
    for j, k in _iter_top_level_blocks(content, 'via'):
        out.append(content[pos:j])
        block = content[j:k]
        keep = True
        if match_exact:
            _geom, _why = _kp_via_geom(block)
            if _geom is not None:
                _vch, _ = _kp_via_children(block)
                _vn_arg = (_vch.get('net') or [None])[0]
                if _vn_arg and len(_vn_arg) >= 1:
                    _vnt0 = _vn_arg[0]
                    if len(_vnt0) >= 2 and _vnt0[0] == '"' and _vnt0[-1] == '"':
                        _unq_vn = _unescape_kicad_string(_vnt0[1:-1])
                        net_token = _canon(0) if _unq_vn == '' else _unq_vn
                    elif _vnt0.isdigit():
                        net_token = _canon(int(_vnt0))
                    else:
                        net_token = _vnt0
                else:
                    net_token = _canon(0)
                _vu_arg = (_vch.get('uuid') or [None])[0]
                if _vu_arg and len(_vu_arg) >= 1:
                    _ut0 = _vu_arg[0]
                    _bu = (_unescape_kicad_string(_ut0[1:-1]) if (len(_ut0) >= 2 and _ut0[0] == '"' and _ut0[-1] == '"') else _ut0).strip()
                else:
                    _vt_arg = (_vch.get('tstamp') or [None])[0]
                    if _vt_arg and len(_vt_arg) >= 1:
                        _ut0 = _vt_arg[0]
                        _raw_ts = (_unescape_kicad_string(_ut0[1:-1]) if (len(_ut0) >= 2 and _ut0[0] == '"' and _ut0[-1] == '"') else _ut0).strip()
                        _bu = _kp_via_kiid(_raw_ts).strip()
                    else:
                        _bu = (_kp_via_uuid(block) or '').strip()
                _bvt = _kp_via_type(block)
                _blk_lyrs = [_geom[4], _geom[5]]
                _blk_spec = _kp_via_spec(block)
                # Codex P78-M1: read `(free ...)` strictly from structural `_vch`
                # so quoted net names like `(net "SIG2(free)")` NEVER spoof free=True!
                _b_free = any(
                    (not _fa) or (_fa[0].strip('"') not in ('no', 'false', '0'))
                    for _fa in _vch.get('free', ())
                )
                _vk = _exact_vkey(
                    float(_geom[0]), float(_geom[1]), net_token,
                    float(_geom[2]), float(_geom[3]),
                    _bvt, _blk_lyrs,
                    bool(_kp_via_locked(block)),
                    _b_free,
                    _blk_spec,
                )
                # Codex P75-H3: UUID must agree with canonical geometry!
                if _bu and _bu in target_by_uuid:
                    _uk, _uv = target_by_uuid[_bu]
                    if _uk == _vk and targets.get(_uk, 0) > 0:
                        target_by_uuid.pop(_bu, None)
                        targets[_uk] -= 1
                        _lst = _v_by_key.get(_uk)
                        if _lst and _uv in _lst:
                            _lst.remove(_uv)
                        keep = False
                        count += 1
                elif targets.get(_vk, 0) > 0:
                    _clst = _v_by_key.get(_vk) or []
                    _chosen = None
                    for _ci, _cv in enumerate(_clst):
                        _cvu = str(getattr(_cv, 'uuid', None) or '').strip()
                        if _cvu and _cvu != _bu:
                            continue
                        _chosen = _ci
                        break
                    if _chosen is not None:
                        _cv = _clst.pop(_chosen)
                        _cvu = str(getattr(_cv, 'uuid', None) or '').strip()
                        if _cvu:
                            target_by_uuid.pop(_cvu, None)
                        targets[_vk] -= 1
                        keep = False
                        count += 1
        else:
            from kicad_parser import _normalize_sexpr_delims as _kw_norm_v
            _blk_v = _kw_norm_v(block) if ('#' in block or '( ' in block or ' )' in block or '(\t' in block or '(\n' in block) else block
            ma = at_re.search(_blk_v)
            if ma:
                mn = net_name_re.search(_blk_v)
                if mn:
                    _unq_vn2 = _unescape_kicad_string(mn.group(1))
                    net_token = _canon(0) if _unq_vn2 == '' else _unq_vn2
                else:
                    mi = net_id_re.search(_blk_v)
                    net_token = _canon(int(mi.group(1))) if mi else None
                _vk = (pos_key(float(ma.group(1)), float(ma.group(2))), net_token)
                if targets.get(_vk, 0) > 0:
                    targets[_vk] -= 1
                    keep = False
                    count += 1
        if keep:
            out.append(block)
        pos = k
    out.append(content[pos:])
    if unmatched_out is not None:
        for _vk, cnt in targets.items():
            if cnt > 0:
                unmatched_out.extend(_v_by_key[_vk][:cnt])
    return ''.join(out), count


def swap_via_nets_at_positions(content: str, positions: set,
                               old_net_id: int, new_net_id: int,
                               tolerance: float = 0.02,
                               old_net_name: str = None,
                               new_net_name: str = None) -> Tuple[str, int]:
    """
    Swap net IDs of vias that are at the given positions.

    Uses tolerance-based matching to handle slight coordinate differences
    between vias and segment endpoints (e.g., original vias may be slightly
    off-grid from routed segments).

    Args:
        old_net_name: For KiCad 10, the net name to match/replace
        new_net_name: For KiCad 10, the replacement net name

    Returns (modified_content, count_of_swapped_vias).
    """
    use_names = old_net_name is not None and new_net_name is not None

    if use_names:
        via_pattern = r'\(via\s+\(at\s+([\d.-]+)\s+([\d.-]+)\).*?\(net\s+"((?:[^"\\]|\\.)*)"\)'
    else:
        via_pattern = r'\(via\s+\(at\s+([\d.-]+)\s+([\d.-]+)\).*?\(net\s+(\d+)\)'

    count = 0

    def is_near_any_position(x, y, positions, tol):
        """Check if (x, y) is within tolerance of any position in the set."""
        for px, py in positions:
            if abs(x - px) < tol and abs(y - py) < tol:
                return True
        return False

    def replace_net(match):
        nonlocal count
        via_x, via_y = float(match.group(1)), float(match.group(2))

        if use_names:
            # Raw escaped file text vs unescaped display name (see the
            # segment twin above).
            raw_net = match.group(3)
            matches_net = _unescape_kicad_string(raw_net) == old_net_name
        else:
            via_net_id = int(match.group(3))
            matches_net = via_net_id == old_net_id

        if matches_net and is_near_any_position(via_x, via_y, positions, tolerance):
            count += 1
            if use_names:
                return match.group(0).replace(
                    f'(net "{raw_net}")',
                    f'(net "{_escape_net_name(new_net_name)}")')
            else:
                return match.group(0).replace(f'(net {old_net_id})', f'(net {new_net_id})')
        return match.group(0)

    result = re.sub(via_pattern, replace_net, content, flags=re.DOTALL)
    return result, count


def add_teardrops_to_pads(content: str,
                          best_length_ratio: float = 0.5,
                          max_length: float = 1.0,
                          best_width_ratio: float = 1.0,
                          max_width: float = 2.0,
                          curved_edges: bool = False,
                          filter_ratio: float = 0.9,
                          allow_two_segments: bool = True,
                          prefer_zone_connections: bool = True) -> tuple[str, int]:
    """
    Add teardrop settings to all pads that don't already have them.

    Teardrops are added before the (uuid ...) line in each pad definition.

    Args:
        content: KiCad PCB file content
        best_length_ratio: Target length as ratio of track width (default 0.5)
        max_length: Maximum teardrop length in mm (default 1.0)
        best_width_ratio: Target width as ratio of pad size (default 1.0)
        max_width: Maximum teardrop width in mm (default 2.0)
        curved_edges: Use curved teardrop edges (default False)
        filter_ratio: Min ratio of teardrop to pad size to apply (default 0.9)
        allow_two_segments: Allow teardrops with two segments (default True)
        prefer_zone_connections: Prefer zone connections over teardrops (default True)

    Returns:
        (modified_content, count_of_pads_with_teardrops_added)
    """
    curved_str = "yes" if curved_edges else "no"
    two_seg_str = "yes" if allow_two_segments else "no"
    zone_str = "yes" if prefer_zone_connections else "no"

    teardrop_block = f'''(teardrops
				(best_length_ratio {best_length_ratio})
				(max_length {max_length})
				(best_width_ratio {best_width_ratio})
				(max_width {max_width})
				(curved_edges {curved_str})
				(filter_ratio {filter_ratio})
				(enabled yes)
				(allow_two_segments {two_seg_str})
				(prefer_zone_connections {zone_str})
			)
			'''

    count = 0
    result_parts = []
    last_end = 0
    i = 0

    while True:
        # Find next pad definition
        pad_start = content.find('(pad ', i)
        if pad_start == -1:
            break

        # Find the end of this pad block by counting parens
        depth = 0
        pad_end = pad_start
        for j in range(pad_start, len(content)):
            if content[j] == '(':
                depth += 1
            elif content[j] == ')':
                depth -= 1
                if depth == 0:
                    pad_end = j + 1
                    break

        pad_block = content[pad_start:pad_end]

        # Check if this pad already has teardrops
        if '(teardrops' not in pad_block:
            # Find the (uuid line to insert before it
            uuid_pos = pad_block.find('(uuid ')
            if uuid_pos != -1:
                # Insert teardrop block before uuid
                new_pad_block = pad_block[:uuid_pos] + teardrop_block + pad_block[uuid_pos:]
                result_parts.append(content[last_end:pad_start])
                result_parts.append(new_pad_block)
                last_end = pad_end
                count += 1

        i = pad_end

    # Add remaining content
    result_parts.append(content[last_end:])

    return ''.join(result_parts), count


def add_teardrops_to_vias(content: str,
                          best_length_ratio: float = 0.5,
                          max_length: float = 1.0,
                          best_width_ratio: float = 1.0,
                          max_width: float = 2.0,
                          curved_edges: bool = False,
                          filter_ratio: float = 0.9,
                          allow_two_segments: bool = True,
                          prefer_zone_connections: bool = True) -> tuple[str, int]:
    """Add teardrop settings to every via that does not already have them.

    `--add-teardrops` reached PADS only: `add_teardrops_to_pads` above, with zero
    teardrop references anywhere near via emission, so vias got teardrops on NO
    path (#489 §9). Track-to-via teardrops matter most exactly where this tool is
    weakest -- fine-pitch BGA escape, where a 0.1mm trace meets a 0.25mm via pad --
    and they are the standard mitigation for drill breakout under layer-to-layer
    registration error.

    KiCad accepts the same 9-field `(teardrops ...)` block on a via as on a pad
    (verified by round-tripping SetTeardropsEnabled through pcbnew). The block is
    inserted AFTER `(uuid ...)`, as the via's last child: KiCad's parser does not
    care about child order, while this repo's own via regexes require
    layers -> (free)? -> net -> uuid to be contiguous, so inserting earlier would
    make the boards we write unparseable BY US.

    Returns (modified_content, count_of_vias_given_teardrops).
    """
    curved_str = "yes" if curved_edges else "no"
    two_seg_str = "yes" if allow_two_segments else "no"
    zone_str = "yes" if prefer_zone_connections else "no"

    teardrop_block = f'''
		(teardrops
			(best_length_ratio {best_length_ratio})
			(max_length {max_length})
			(best_width_ratio {best_width_ratio})
			(max_width {max_width})
			(curved_edges {curved_str})
			(filter_ratio {filter_ratio})
			(enabled yes)
			(allow_two_segments {two_seg_str})
			(prefer_zone_connections {zone_str})
		)'''

    count = 0
    result_parts = []
    last_end = 0
    i = 0

    while True:
        via_start = content.find('(via', i)
        if via_start == -1:
            break
        # '(via' must be the whole token, not a prefix of something else.
        nxt = content[via_start + 4:via_start + 5]
        if nxt and nxt not in ' \t\r\n(':
            i = via_start + 4
            continue

        depth = 0
        via_end = via_start
        for j in range(via_start, len(content)):
            if content[j] == '(':
                depth += 1
            elif content[j] == ')':
                depth -= 1
                if depth == 0:
                    via_end = j + 1
                    break

        via_block = content[via_start:via_end]

        if '(teardrops' not in via_block:
            uuid_match = re.search(r'\(uuid\s+"[^"]*"\)', via_block)
            if uuid_match:
                cut = uuid_match.end()
                new_via_block = via_block[:cut] + teardrop_block + via_block[cut:]
                result_parts.append(content[last_end:via_start])
                result_parts.append(new_via_block)
                last_end = via_end
                count += 1

        i = via_end

    result_parts.append(content[last_end:])
    return ''.join(result_parts), count


def swap_pad_nets_in_content(content: str, pad1: Pad, pad2: Pad, strict: bool = False) -> str:
    """
    Swap the net assignments of two pads in the KiCad PCB file content.

    Finds each pad by its component reference and pad number, then swaps their (net ...) declarations.
    """
    def find_pad_net_spans(content: str, component_ref: str, pad_number: str) -> List[Tuple[int, int, str]]:
        """(start, end, match_text) of EVERY matching pad's (net ...) token.

        #369 A8: returns ALL same-number pads, not just the first -- connector
        shields / split EP paddles legally repeat one pad number, and swapping
        only the first left the twins on the old net (half-applied swap =
        short/open at the target).

        #726: the footprint is located by the PARSER's key rather than by its
        Reference string, so the KiCad 6/7 `(fp_text reference ...)` form is
        handled for free and a duplicated reference resolves to the one block
        the pad actually belongs to. Bailing here AFTER the segment/via
        relabels have applied ships mixed-net copper, so a silent miss is the
        expensive failure."""
        from kicad_parser import iter_footprint_blocks
        spans = []

        # Blocks are resolved by the PARSER's key (#726). `component_ref` comes
        # off a `kicad_parser.Pad`, so on a board with two blocks named `TP4`
        # it is `TP4~2` -- a name the old Reference-string match could never
        # find, which made this a SILENT no-op after the segment/via relabels
        # had already applied. Matching the string was equally wrong the other
        # way: it took the first block carrying the name, which is a different
        # physical part than the one the pad belongs to.
        for fp_start, fp_end, fp_text, _raw_ref, key in iter_footprint_blocks(
                content):
            if key != component_ref:
                continue

            # Find every pad with this number in this footprint, quoted or in
            # the older unquoted spelling KiCad still reads (#1290)
            _num = re.escape(pad_number)
            _bare = (f'|{_num}(?=\\s)'
                     if pad_number and re.fullmatch(r'[^\s()"]+', pad_number) else '')
            pad_pattern = rf'\(pad\s+(?:"{_num}"{_bare})\s+\w+\s+\w+'
            for pad_match in re.finditer(pad_pattern, fp_text):
                pad_start_rel = pad_match.start()
                # Find end of this pad block
                depth = 0
                pad_end_rel = pad_start_rel
                for i, char in enumerate(fp_text[pad_start_rel:], pad_start_rel):
                    if char == '(':
                        depth += 1
                    elif char == ')':
                        depth -= 1
                        if depth == 0:
                            pad_end_rel = i + 1
                            break

                pad_text = fp_text[pad_start_rel:pad_end_rel]

                # Find the (net id "name") or (net "name") in this pad
                net_match = re.search(r'\(net\s+\d+\s+"(?:[^"\\]|\\.)*"\)', pad_text)
                if not net_match:
                    # KiCad 10: (net "name") with no numeric ID
                    net_match = re.search(r'\(net\s+"(?:[^"\\]|\\.)*"\)', pad_text)
                if not net_match:
                    # the older spelling's bare name, (net 3 GND) / (net GND)
                    net_match = re.search(r'\(net\s+(?:\d+\s+)?(?!\d+\))[^\s()"]+\)',
                                          pad_text)
                if net_match:
                    # Convert to absolute positions in content
                    abs_start = fp_start + pad_start_rel + net_match.start()
                    abs_end = fp_start + pad_start_rel + net_match.end()
                    spans.append((abs_start, abs_end, net_match.group()))
            if spans:
                return spans  # the right footprint was found; done

        return spans

    # Codex P86-H1: structural comment-/whitespace-aware pad net span lookup!
    spans1 = _find_pad_net_spans_structural(content, pad1.component_ref, pad1.pad_number, strict=strict)
    spans2 = _find_pad_net_spans_structural(content, pad2.component_ref, pad2.pad_number, strict=strict)

    if not spans1 or not spans2:
        msg = []
        if not spans1:
            msg.append(f"{pad1.component_ref} pad {pad1.pad_number}")
        if not spans2:
            msg.append(f"{pad2.component_ref} pad {pad2.pad_number}")
        if strict:
            raise RuntimeError(f"Could not find pad(s) to swap nets: {', '.join(msg)}")
        print(f"  WARNING: Could not find pad(s) to swap nets")
        for _m in msg:
            print(f"    Missing: {_m}")
        return content

    net1_text = spans1[0][2]
    net2_text = spans2[0][2]

    # Swap every span, highest file position first so indices stay valid
    repls = ([(sp[0], sp[1], net2_text) for sp in spans1]
             + [(sp[0], sp[1], net1_text) for sp in spans2])
    for s, e, txt in sorted(repls, key=lambda r: r[0], reverse=True):
        content = content[:s] + txt + content[e:]

    return content

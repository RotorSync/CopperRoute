"""Where the ``kicad_routing_tools`` records live, and which copy a reader gets.

THE RECORDS. Everything this repo carries down a chain beside the DRC floors
sits in one namespace: ``fab_floor_origin`` (ad7f24de), ``protected_nets`` and
``net_impedance`` (#521), ``pour_served_pads`` (#678),
``same_net_pad_clearance`` (#581), ``class_clearance_relaxed`` (#1160) and
``saved_severities`` (#856). The CLI keeps it in the sibling ``.kicad_pro``
under ``"kicad_routing_tools"``, and every chain step carries the project.

WHY A SECOND HOME. KiCad's own project save rewrites the ``.kicad_pro`` from
the copy it loaded when the board was opened. Measured on KiCad 10.0.0: a
board loaded, its project then given a ``kicad_routing_tools`` record on disk,
then saved through pcbnew, came back WITHOUT the record. So whatever the GUI
writes into the project mid-session -- the origin, protected nets, impedance
specs, pour promises -- is gone after the user's next save, and a later CLI
step baselines on what is left: the ad7f24de silence, reached from the GUI.

The board itself is the one in-memory home pcbnew saves. ``BOARD::
SetProperties`` persists into the ``.kicad_pcb`` as a top-level
``(property "kicad_routing_tools" "<json>")`` (written after ``(setup ...)``),
reloads with the board, and survives the project rewrite -- measured the same
way. The project's text variables, the other candidate, live on a PROJECT
object SWIG does not wrap. So the GUI keeps the whole namespace on the board
as well as in the project, and every reader takes the newer of the two.

WHICH COPY WINS. Each copy carries ``records_rev``. A writer starts from the
winning copy and stores it with ``records_rev + 1``; the newer copy wins, a
tie goes to the project (the two then hold the same content), and a project
with no namespace at all loses to a board copy that has one. So: after a GUI
step and a KiCad save, the board's copy wins (the project was rewritten from
what KiCad loaded); after a CLI step the project wins (its writer bumped past
the board copy the output ``.kicad_pcb`` carried from its input); a project
nothing ever wrote a revision into reads as before.

Nothing here imports pcbnew. The board functions take any object with
``GetFileName`` / ``GetProperties`` / ``SetProperties``, and fall back to an
in-memory copy for one without the property calls.
"""
import copy
import json
import math
import os
import re

NAMESPACE = "kicad_routing_tools"
REV_KEY = "records_rev"
BOARD_PROPERTY = "kicad_routing_tools"

# A depth-1 board property: KiCad 10 indents it one tab, KiCad 6-9 two spaces.
# Footprint properties sit deeper and never carry this name.
_PROP_RE = re.compile(
    r'^(?:\t| {2})\(property\s+"' + re.escape(BOARD_PROPERTY)
    + r'"\s+"((?:[^"\\]|\\.)*)"\s*\)', re.M)


def _stamp(path):
    try:
        st = os.stat(path)
    except (OSError, ValueError, TypeError):
        return None
    return (st.st_mtime_ns, getattr(st, 'st_ctime_ns', 0), st.st_size, st.st_ino, st.st_dev)


def extract_board_namespace_from_text(text: str):
    """Extract the top-level (depth-1) board ``(property "kicad_routing_tools" "<json>")``
    namespace using structural S-expression nesting rather than indentation
    (Codex P65-H5). Matches any indentation or inline formatting at depth 1 and
    ignores nested footprint/group properties at depth >= 2."""
    if not text or BOARD_PROPERTY not in text:
        return None
    n = len(text)
    i = 0
    depth = 0

    def _read_quoted(pos: int):
        # pos points at opening '"'
        j = pos + 1
        while j < n:
            ch = text[j]
            if ch == '\\':
                j += 2
                continue
            if ch == '"':
                return text[pos + 1:j], j + 1
            j += 1
        return None, n

    while i < n:
        c = text[i]
        if c == '"':
            _, i = _read_quoted(i)
            continue
        if c == '(':
            depth += 1
            i += 1
            if depth == 2:
                # Top-level child of (kicad_pcb ...): check if head atom is `property`
                while i < n and text[i] in ' \t\r\n':
                    i += 1
                if text.startswith('property', i):
                    after_kw = i + 8
                    if after_kw < n and text[after_kw] in ' \t\r\n"':
                        j = after_kw
                        while j < n and text[j] in ' \t\r\n':
                            j += 1
                        if j < n and text[j] == '"':
                            key_raw, j = _read_quoted(j)
                            if key_raw is not None and kicad_unescape(key_raw) == BOARD_PROPERTY:
                                while j < n and text[j] in ' \t\r\n':
                                    j += 1
                                if j < n and text[j] == '"':
                                    val_raw, j = _read_quoted(j)
                                    if val_raw is not None:
                                        try:
                                            v = json.loads(kicad_unescape(val_raw))
                                            if isinstance(v, dict):
                                                return v
                                        except ValueError:
                                            pass
                        i = j
                        continue
            continue
        if c == ')':
            if depth > 0:
                depth -= 1
            i += 1
            continue
        i += 1
    return None


def kicad_unescape(s: str) -> str:
    """A KiCad s-expression string's content: ``\\"`` and ``\\\\`` as KiCad
    writes them, ``\\n`` / ``\\r`` / ``\\t`` as the characters."""
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == '\\' and i + 1 < len(s):
            n = s[i + 1]
            out.append({'n': '\n', 'r': '\r', 't': '\t'}.get(n, n))
            i += 2
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def kicad_escape(s: str) -> str:
    """The inverse of :func:`kicad_unescape`, as KiCad quotes a string."""
    return (s.replace('\\', '\\\\').replace('"', '\\"')
            .replace('\n', '\\n').replace('\r', '\\r'))


def board_property_sexpr(ns: dict) -> str:
    """The ``(property ...)`` node KiCad writes for ``ns`` -- for fixtures
    that must not need pcbnew to put a board copy on a file."""
    return (f'(property "{BOARD_PROPERTY}" '
            f'"{kicad_escape(json.dumps(ns, sort_keys=True, separators=(",", ":")))}")')


def parse_positive_finite(v):
    """Parse a strictly positive, finite, non-boolean numeric value (Codex P67-M5).
    Returns ``float(v)`` when valid, else ``None`` (never raises OverflowError)."""
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return fv if (math.isfinite(fv) and fv > 0.0) else None


def is_malformed_fab_floor_value(v) -> bool:
    """Return True when a declared fab_floor_origin entry is malformed (boolean,
    non-numeric, non-finite, or overflowing — e.g. 1e500 / NaN / true) (Codex P67-M5)."""
    if v is None:
        return False
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return True
    try:
        fv = float(v)
    except (TypeError, ValueError, OverflowError):
        return True
    return (not math.isfinite(fv)) or fv < 0.0


def is_malformed_same_net_pad_clearance_value(v) -> bool:
    """Return True when a declared same_net_pad_clearance entry is malformed
    (boolean, non-numeric, non-finite, negative, or overflowing) (Codex P68-M2)."""
    return is_malformed_fab_floor_value(v)


def validate_authoritative_namespace(ns) -> bool:
    """Validate persisted/live kicad_routing_tools records before candidate
    generation or obstacle construction (Codex P67-M5, P68-M2).
    Returns True when valid (absent/None/valid non-negative finite numbers),
    False when any fab_floor_origin or same_net_pad_clearance entry is malformed."""
    if ns is None:
        return True
    if not isinstance(ns, dict):
        return False
    ffo = ns.get('fab_floor_origin')
    if ffo is not None:
        if not isinstance(ffo, dict):
            return False
        for fv in ffo.values():
            if is_malformed_fab_floor_value(fv):
                return False
    if 'same_net_pad_clearance' in ns:
        if is_malformed_same_net_pad_clearance_value(ns.get('same_net_pad_clearance')):
            return False
    return True


def revision(ns) -> int:
    v = (ns or {}).get(REV_KEY)
    if v is None or isinstance(v, bool):
        return 0
    try:
        if isinstance(v, float) and not math.isfinite(v):
            return 0
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return 0


def _pick(ns_pro, ns_board):
    """The winning copy (see the module docstring)."""
    ns_pro = ns_pro if isinstance(ns_pro, dict) else {}
    if not isinstance(ns_board, dict) or not ns_board:
        return ns_pro
    rp, rb = revision(ns_pro), revision(ns_board)
    if rb > rp or (rb == rp and not ns_pro):
        return ns_board
    return ns_pro


_BOARD_CACHE: dict = {}
_PRO_CACHE: dict = {}


def board_namespace(pcb_path: str, *, ignore_pin: bool = False):
    """The namespace stored on the board FILE (its top-level property), or
    None. Honors pinned PCB raw bytes when active unless ``ignore_pin=True``
    (Codex P65-H3, P65-H4, P68-M4), otherwise uses structural depth-1 parsing
    (Codex P65-H5) cached by the file's ctime-aware stamp."""
    if not pcb_path:
        return None
    if not ignore_pin:
        try:
            from kicad_dru import get_pinned_pcb_records as _tr_pin_rec
            _prec = _tr_pin_rec(path=pcb_path)
            if isinstance(_prec, dict) and isinstance(_prec.get('pcb_raw_bytes'), (bytes, bytearray)):
                return extract_board_namespace_from_text(
                    _prec['pcb_raw_bytes'].decode('utf-8', errors='replace')
                )
        except Exception:
            pass
    stamp = _stamp(pcb_path)
    hit = _BOARD_CACHE.get(pcb_path)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    ns = None
    if stamp is not None:
        try:
            with open(pcb_path, 'r', encoding='utf-8', errors='replace') as f:
                text = f.read()
            ns = extract_board_namespace_from_text(text)
        except (OSError, ValueError):
            ns = None
    _BOARD_CACHE[pcb_path] = (stamp, ns)
    return ns


def project_namespace(pro_path: str, *, ignore_pin: bool = False) -> dict:
    """The namespace in a ``.kicad_pro`` (``{}`` when absent/unreadable),
    cached by the file's stamp. Pass ``ignore_pin=True`` to bypass active TLS
    pins for isolated disk reads (Codex P68-M4)."""
    if not pro_path:
        return {}
    if not ignore_pin:
        try:
            from kicad_dru import get_pinned_project_snapshot as _tr_pin
            _ps = _tr_pin(path=pro_path)
            if _ps is not None:
                _tns = _ps.get('tool_namespace')
                return dict(_tns) if isinstance(_tns, dict) else {}
        except Exception:
            pass
    stamp = _stamp(pro_path)
    hit = _PRO_CACHE.get(pro_path)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    ns = {}
    if stamp is not None:
        try:
            with open(pro_path, 'r', encoding='utf-8') as f:
                v = (json.load(f) or {}).get(NAMESPACE)
            ns = v if isinstance(v, dict) else {}
        except (OSError, ValueError, AttributeError):
            ns = {}
    _PRO_CACHE[pro_path] = (stamp, ns)
    return ns


def _paths(path: str):
    base = os.path.splitext(path)[0]
    return base + '.kicad_pcb', base + '.kicad_pro'


def effective_namespace(path: str) -> dict:
    """THE reader: the records for the board at ``path`` (a ``.kicad_pcb`` or
    ``.kicad_pro`` path) -- honoring any pinned live_records_provider, pinned
    project snapshot, and pinned PCB raw bytes (Codex P65-H3, P65-H4), else the
    newer of the project's copy and the board file's. A copy: mutating it
    changes nothing on disk."""
    if not path:
        return {}
    try:
        from kicad_dru import get_pinned_pcb_records as _tr_pin_eff
        _prec = _tr_pin_eff(path=path)
        if isinstance(_prec, dict):
            if _prec.get('has_live_records_snapshot') and isinstance(_prec.get('live_records_snapshot'), dict):
                return copy.deepcopy(_prec['live_records_snapshot'])
            if callable(_prec.get('live_records_provider')):
                _lns = _prec['live_records_provider']()
                if isinstance(_lns, dict):
                    return copy.deepcopy(_lns)
    except Exception:
        pass
    pcb, pro = _paths(path)
    return copy.deepcopy(_pick(project_namespace(pro), board_namespace(pcb)))


def resolve_authoritative_namespace(
    pcb_data=None, pcb_path: str = '', pro_snap=None, *, ignore_pin: bool = False,
) -> dict:
    """Unified authoritative tool-records resolution (Codex P65-H3, P65-H4,
    P65-H5, P66-M3, P67-H2): prefers active immutable invocation-pinned records
    (captured live_records_snapshot + pinned pcb_raw_bytes + pinned pro_snap)
    BEFORE reading mutable ``pcb_data`` attributes or disk. Pass
    ``ignore_pin=True`` for isolated disk-board comparison."""
    _eff_path = pcb_path or (getattr(pcb_data, 'source_path', None) if pcb_data is not None else '') or ''
    _prec = None
    if not ignore_pin:
        try:
            from kicad_dru import get_pinned_pcb_records as _tr_pin_ra
            _prec = _tr_pin_ra(pcb_data=pcb_data, path=_eff_path)
        except Exception:
            _prec = None
    if isinstance(_prec, dict) and _prec.get('pinned'):
        if _prec.get('has_live_records_snapshot') and isinstance(_prec.get('live_records_snapshot'), dict):
            return copy.deepcopy(_prec['live_records_snapshot'])
    else:
        _lrp = getattr(pcb_data, 'live_records_provider', None) if pcb_data is not None else None
        if callable(_lrp):
            try:
                _lns = _lrp()
                if isinstance(_lns, dict):
                    return copy.deepcopy(_lns)
            except Exception:
                pass
    _snap = pro_snap if isinstance(pro_snap, dict) else None
    if _snap is None and not ignore_pin:
        try:
            from kicad_dru import get_pinned_project_snapshot as _tr_pin_ps
            _snap = _tr_pin_ps(pcb_data=pcb_data, path=_eff_path)
        except Exception:
            _snap = None
    if isinstance(_snap, dict):
        _tn = _snap.get('tool_namespace')
        if isinstance(_tn, dict):
            _ns_pro = _tn
        else:
            _pr = (_snap.get('pro_raw') or {}).get(NAMESPACE)
            _ns_pro = _pr if isinstance(_pr, dict) else {}
    elif _eff_path:
        _, _pro_p = _paths(_eff_path)
        _ns_pro = project_namespace(_pro_p, ignore_pin=ignore_pin)
    else:
        _ns_pro = {}
    _raw_b = None
    if isinstance(_prec, dict) and _prec.get('pinned') and isinstance(_prec.get('pcb_raw_bytes'), (bytes, bytearray)):
        _raw_b = _prec['pcb_raw_bytes']
    elif pcb_data is not None and isinstance(getattr(pcb_data, '_wave86_raw_bytes', None), (bytes, bytearray)):
        _raw_b = pcb_data._wave86_raw_bytes
    if isinstance(_raw_b, (bytes, bytearray)):
        _ns_brd = extract_board_namespace_from_text(_raw_b.decode('utf-8', errors='replace'))
    elif _eff_path:
        _pcb_p, _ = _paths(_eff_path)
        _ns_brd = board_namespace(_pcb_p, ignore_pin=ignore_pin)
    else:
        _ns_brd = None
    return copy.deepcopy(_pick(_ns_pro, _ns_brd))


def load_project(pro_path: str) -> dict:
    """``json.load`` of a ``.kicad_pro`` whose namespace is the EFFECTIVE one
    (the board file's copy when that is newer), for a writer to modify and
    store with :func:`stamp_revision`. Raises like ``json.load``."""
    with open(pro_path, 'r', encoding='utf-8') as f:
        proj = json.load(f)
    pcb, _pro = _paths(pro_path)
    mine = proj.get(NAMESPACE) if isinstance(proj.get(NAMESPACE), dict) else {}
    win = _pick(mine, board_namespace(pcb))
    if win is not mine:
        proj[NAMESPACE] = json.loads(json.dumps(win))
    return proj


def stamp_revision(proj: dict) -> None:
    """Before a writer stores ``proj``: the namespace's revision becomes one
    past the copy it started from, so it outranks the board copy the file
    beside it may still carry. A project with no namespace is left alone."""
    ns = proj.get(NAMESPACE)
    if isinstance(ns, dict) and ns:
        ns[REV_KEY] = revision(ns) + 1


# --- the LIVE board (the GUI) -------------------------------------------------

#: Board copies for an object with no property calls (a test stand-in, or a
#: pcbnew without SetProperties), by its file or identity.
_FALLBACK: dict = {}


def _board_key(board) -> str:
    try:
        path = board.GetFileName() or ""
    except Exception:                                           # noqa: BLE001
        path = ""
    return os.path.normcase(os.path.abspath(path)) if path else f"id:{id(board)}"


def live_board_namespace(board):
    """The namespace on the LIVE board (its in-memory property), or None."""
    try:
        props = board.GetProperties()
    except Exception:                                           # noqa: BLE001
        return _FALLBACK.get(_board_key(board))
    try:
        for k, v in props.items():
            if str(k) == BOARD_PROPERTY:
                ns = json.loads(str(v))
                return ns if isinstance(ns, dict) else None
    except Exception:                                           # noqa: BLE001
        return None
    return None


def set_live_board_namespace(board, ns: dict) -> None:
    """Store ``ns`` on the live board, where pcbnew's next save persists it."""
    text = json.dumps(ns, sort_keys=True, separators=(',', ':'))
    try:
        props = board.GetProperties()
        props[BOARD_PROPERTY] = text
        board.SetProperties(props)
    except Exception:                                           # noqa: BLE001
        _FALLBACK[_board_key(board)] = json.loads(text)


def _board_pro(board) -> str:
    try:
        path = board.GetFileName() or ""
    except Exception:                                           # noqa: BLE001
        path = ""
    return os.path.splitext(path)[0] + '.kicad_pro' if path else ""


def live_namespace(board) -> dict:
    """The records for a LIVE board: the newer of its project's copy on disk
    and its in-memory copy (which is newer than the board file's: it is what
    the next save writes). A copy."""
    return json.loads(json.dumps(_pick(project_namespace(_board_pro(board)),
                                       live_board_namespace(board))))


def write_live_namespace(board, ns: dict) -> None:
    """Store ``ns`` (one revision past what it was read from) on the live
    board, and into its project file when it has one -- where an in-session
    CLI step or a later read sees it before any save."""
    ns = json.loads(json.dumps(ns))
    ns[REV_KEY] = revision(ns) + 1
    pro = _board_pro(board)
    if pro and os.path.isfile(pro):
        try:
            with open(pro, 'r', encoding='utf-8') as f:
                proj = json.load(f)
            proj[NAMESPACE] = ns
            tmp = pro + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(proj, f, indent=2)
                f.write('\n')
            os.replace(tmp, pro)
        except Exception:                                       # noqa: BLE001
            pass
    set_live_board_namespace(board, ns)


def update_live_namespace(board, update) -> bool:
    """Apply ``update(ns) -> changed`` to the live board's records and store
    them when it changed anything. The GUI's one write path."""
    ns = live_namespace(board)
    if not update(ns):
        return False
    write_live_namespace(board, ns)
    return True


def mirror_project_to_live_board(board) -> bool:
    """After a FILE writer (fix_project_for_output) wrote the live board's
    project in-process: put what it wrote on the board too, or the user's
    next save drops it. True when the board copy changed."""
    ns = live_namespace(board)
    if not ns or ns == (live_board_namespace(board) or {}):
        return False
    set_live_board_namespace(board, ns)
    return True

"""
beautify_labels engine (#481, Wave 51 pro-PCB overhaul): tidy reference-designator silkscreen.

Places every in-scope silkscreen Reference label at a uniform font size and
orientation, near its own part, without overlapping pads, drill holes, exposed
vias, other labels, visible Value / board silk text, or the board edge, while
avoiding drawn silkscreen artwork & polarity/pin-1 markers and keeping passive
arrays cleanly aligned. Copper is never touched; a label that cannot be placed
legally is reported `unchanged` and its bytes are left exactly as they were.
"""
from __future__ import annotations

import fnmatch
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, Collection, Dict, List, Optional, Tuple

from kicad_parser import DUP_REF_SEP, _global_to_local, local_to_global
from placement.legality import (BoardOutlineGate, build_part_pads,
                                side_of_layer,
                                footprint_side, rect_gap, rect_overlap_area,
                                rotate_local_bounds)
from placement.parser import (courtyard_for_side, extract_courtyard_sides,
                              extract_silk_primitives)

EPS = 1e-6

# --- label geometry ---------------------------------------------------------

CHAR_ADVANCE = 1.2
HEIGHT_FACTOR = 1.1
DESCENDER_HEIGHT_FACTOR = 1.55  # covers lowercase descenders (g, j, p, q, y)
MULTILINE_LINE_STEP = 1.65      # line-to-line pitch factor for multi-line text
THICKNESS_FLOOR = 0.1   # mm; ratio-scaling a shrunk label never goes below
SLIDE_STEP = 0.25       # mm along the courtyard side
RING_STEP = 0.25        # mm of anchor-gap growth per ring
ANCHORS = ('above', 'below', 'left', 'right')

# Scoring weights (all non-negative so base_score is a strict lower bound for pruning)
RANK_WEIGHT = 0.35          # mild preference for above > below > left > right
RING_WEIGHT = 2.5           # strongly prefer staying close to parent courtyard
SLIDE_WEIGHT = 0.6          # prefer centered along courtyard side
COURTYARD_PENALTY = 4.0     # mm score per mm^2 overlap over a neighbor courtyard
AMBIGUITY_PENALTY = 6.0     # mm score per mm closer to a neighbor than own courtyard
SILK_GRAPHIC_PENALTY = 50.0 # high penalty for overlapping drawn silkscreen artwork
SILK_MARKER_PENALTY = 150.0 # extra protection for pin-1 dots & polarity bars
TENTED_VIA_PENALTY = 8.0    # prefer stepping off tented via bumps when space exists
BANK_MISALIGN_PENALTY = 1.2 # gentle preference to align passive rows/columns

SILK_LAYERS = frozenset({'F.SilkS', 'B.SilkS', 'F.Silkscreen', 'B.Silkscreen'})
_DUP_SUFFIX_RE = re.compile(re.escape(DUP_REF_SEP) + r'\d+$')
_NAT_REF_RE = re.compile(r'^([A-Za-z_]+?)(\d+)(.*)$')
_BANK_PREFIXES = frozenset({'R', 'C', 'L', 'D', 'FB', 'TP', 'RN', 'LED'})
_GRID_CELL_MM = 2.5
_MAX_LADDER_RUNGS = 256


def _display_ref(ref: str, known_refs: Optional[Collection[str]] = None) -> str:
    """Displayed silkscreen text for a parser reference key.

    Only strips a trailing `~<digits>` disambiguation suffix when the base name
    is also present in `known_refs` (proving `kicad_parser.disambiguate_references`
    synthesized the suffix rather than a literal reference ending in `~2`).
    """
    if known_refs is not None and DUP_REF_SEP in ref:
        m = _DUP_SUFFIX_RE.search(ref)
        if m:
            base = ref[:m.start()]
            if base and base in known_refs:
                return base
    return ref


def _natural_ref_key(ref: str, known_refs: Optional[Collection[str]] = None) -> Tuple[str, int, str, str]:
    """Natural sort key so R1, R2, ..., R9, R10 stay in human schematic order."""
    disp = _display_ref(ref, known_refs)
    m = _NAT_REF_RE.match(disp)
    if m:
        return (m.group(1), int(m.group(2)), m.group(3), ref)
    return (disp, -1, '', ref)


def fold_upright(angle: float) -> float:
    """Keep-upright fold into (-90, 90], matching PCB_FIELD.GetDrawRotation()."""
    a = angle % 360.0
    while a > 90.0:
        a -= 180.0
    while a <= -90.0:
        a += 180.0
    return a


def label_world_angle(fp, label) -> float:
    """The angle the label is actually DRAWN at on the board."""
    return fold_upright(label.rotation)


def label_file_angle(world_angle: float, fp=None) -> float:
    """Inverse of `label_world_angle` for writing: absolute storage."""
    return world_angle % 360.0


def label_box(text: str, size: float, thickness: float,
              size_w: Optional[float] = None) -> Tuple[float, float]:
    """(width_along_text, height) of the drawn label, mm. The shared
    estimator both front-ends decide with (see CHAR_ADVANCE above)."""
    sw = size if size_w is None else size_w
    h_fac = DESCENDER_HEIGHT_FACTOR if any(c in 'gjpqy' for c in text) else HEIGHT_FACTOR
    if '\n' in text:
        lines = text.splitlines() or ['']
        max_len = max(len(ln) for ln in lines)
        w = max_len * CHAR_ADVANCE * sw + thickness
        h = (h_fac + max(0, len(lines) - 1) * MULTILINE_LINE_STEP) * size + thickness
        return (w, h)
    return (len(text) * CHAR_ADVANCE * sw + thickness,
            h_fac * size + thickness)


def label_world_anchor(fp, label) -> Tuple[float, float]:
    """World center of the label text."""
    return local_to_global(fp.x, fp.y, fp.rotation, label.at_x, label.at_y)


def label_side(label) -> str:
    """'F' or 'B' from the label's own layer."""
    return side_of_layer(label.layer)


def _text_world_rect(cx: float, cy: float, rotation: float, text: str,
                     size_h: float, size_w: float, thickness: float,
                     justify: str = '',
                     keep_upright: bool = True) -> Tuple[float, float, float, float]:
    """Axis-aligned world bounding box for arbitrary KiCad text with optional
    non-square size, justify alignment tokens, keep_upright mode, and
    non-cardinal rotation."""
    w, h = label_box(text, size_h, thickness, size_w=size_w)
    dx_loc = 0.0
    dy_loc = 0.0
    if justify:
        toks = set(justify.split())
        mirrored = 'mirror' in toks
        if 'left' in toks:
            dx_loc = -w / 2.0 if mirrored else w / 2.0
        elif 'right' in toks:
            dx_loc = w / 2.0 if mirrored else -w / 2.0
        if 'top' in toks:
            dy_loc = h / 2.0
        elif 'bottom' in toks:
            dy_loc = -h / 2.0
    ang = fold_upright(rotation) if keep_upright else (rotation % 360.0)
    # Fast exact cardinal paths
    ang_mod = ang % 360.0
    if abs(ang_mod) < 1e-6 or abs(ang_mod - 360.0) < 1e-6:
        ccx, ccy = cx + dx_loc, cy + dy_loc
        return (ccx - w / 2.0, ccy - h / 2.0, ccx + w / 2.0, ccy + h / 2.0)
    if abs(ang_mod - 180.0) < 1e-6:
        ccx, ccy = cx - dx_loc, cy - dy_loc
        return (ccx - w / 2.0, ccy - h / 2.0, ccx + w / 2.0, ccy + h / 2.0)
    if abs(ang_mod - 90.0) < 1e-6:
        ccx, ccy = cx + dy_loc, cy - dx_loc
        return (ccx - h / 2.0, ccy - w / 2.0, ccx + h / 2.0, ccy + w / 2.0)
    if abs(ang_mod - 270.0) < 1e-6:
        ccx, ccy = cx - dy_loc, cy + dx_loc
        return (ccx - h / 2.0, ccy - w / 2.0, ccx + h / 2.0, ccy + w / 2.0)
    rad = math.radians(-ang)
    c = math.cos(rad)
    s = math.sin(rad)
    ccx = cx + dx_loc * c - dy_loc * s
    ccy = cy + dx_loc * s + dy_loc * c
    aw = abs(w * c) + abs(h * s)
    ah = abs(w * s) + abs(h * c)
    return (ccx - aw / 2.0, ccy - ah / 2.0, ccx + aw / 2.0, ccy + ah / 2.0)


def label_world_rect(fp, label, text: Optional[str] = None,
                     size: Optional[float] = None,
                     thickness: Optional[float] = None,
                     known_refs: Optional[Collection[str]] = None):
    """Axis-aligned world rect of a label at its CURRENT stored pose."""
    cx, cy = label_world_anchor(fp, label)
    txt = _display_ref(fp.reference, known_refs) if text is None else text
    sh = label.size_h if size is None else size
    sw = label.size_w if size is None else size
    th = label.thickness if thickness is None else thickness
    return _text_world_rect(cx, cy, label.rotation, txt, sh, sw, th,
                            getattr(label, 'justify', ''), keep_upright=True)


# --- config / result --------------------------------------------------------

@dataclass
class LabelConfig:
    """Knobs for `beautify_labels`. The GUI builds one from its options
    panel dict; the CLI from argparse. All lengths in mm."""
    size: float = 1.0                 # target font size (height == width)
    thickness: float = 0.15           # stroke width at target size
    min_size: float = 0.7             # shrink ladder floor
    size_step: float = 0.05           # shrink ladder step
    orientation: str = 'horizontal'   # preferred: 'horizontal' | 'vertical'
    allow_rotate_fallback: bool = True
    max_distance: float = 2.0         # max anchor gap growth from courtyard
    anchor_gap: float = 0.2           # base gap between courtyard and label
    silk_pad_clearance: float = 0.15  # label ink to pad copper / hole / exposed via
    label_clearance: float = 0.15     # label ink to other label ink
    board_edge_clearance: Optional[float] = None  # None -> board's own floor
    include_hidden: bool = False      # place hidden labels too
    skip_locked: bool = False         # leave locked footprints' labels alone
    refs: Optional[List[str]] = None  # glob patterns; None = every label
    silk_layers_only: bool = True     # only move F.SilkS / B.SilkS (never F.Fab/B.Fab)
    avoid_vias: bool = True           # avoid exposed vias (hard) and tented vias (soft)
    avoid_tented_vias: bool = False   # treat tented vias as hard obstacles too
    avoid_silk_graphics: bool = True  # avoid drawn silkscreen artwork & visible Value text
    align_passive_banks: bool = True  # align rows/columns of passive arrays
    respect_project_floors: bool = True  # honour .kicad_pro min_text_height/thickness


@dataclass
class LabelResult:
    """One label's outcome. File-frame fields feed `write_label_output`;
    world-frame fields feed the GUI's direct pcbnew apply."""
    reference: str
    action: str            # 'placed' | 'rotated' | 'shrunk' | 'shrunk_rotated'
    #                        | 'unchanged' | 'skipped_hidden' | 'skipped_locked'
    #                        | 'skipped_multiline' | 'skipped_non_silk'
    reason: str = ""
    at_x: float = 0.0      # writer input: local-frame (at ...) values
    at_y: float = 0.0
    file_rotation: float = 0.0  # writer input: stored angle (ABSOLUTE, probed)
    world_x: float = 0.0   # GUI apply input: world center / drawn angle
    world_y: float = 0.0
    world_angle: float = 0.0    # folded to {0, 90} by construction
    size: float = 1.0
    thickness: float = 0.15
    old: Dict = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return self.action in ('placed', 'rotated', 'shrunk', 'shrunk_rotated')


# --- validation & project floor helpers -------------------------------------

def _validate_config(config: LabelConfig) -> None:
    """Fail fast on invalid/non-finite numeric configuration values."""
    for name in ('size', 'thickness', 'min_size', 'size_step',
                 'max_distance', 'anchor_gap', 'silk_pad_clearance',
                 'label_clearance'):
        val = getattr(config, name)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"LabelConfig.{name} must be a finite number, got {val!r}")
    if config.board_edge_clearance is not None:
        v = config.board_edge_clearance
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"LabelConfig.board_edge_clearance must be finite or None, got {v!r}")
        if v < 0.0:
            raise ValueError(f"LabelConfig.board_edge_clearance must be >= 0, got {v}")
    if config.size <= 0.0:
        raise ValueError(f"LabelConfig.size must be > 0, got {config.size}")
    if config.thickness <= 0.0:
        raise ValueError(f"LabelConfig.thickness must be > 0, got {config.thickness}")
    if config.min_size <= 0.0:
        raise ValueError(f"LabelConfig.min_size must be > 0, got {config.min_size}")
    if config.size_step < 1e-4:
        raise ValueError(
            f"LabelConfig.size_step must be >= 1e-4 mm, got {config.size_step}")
    if config.min_size > config.size + EPS:
        raise ValueError(
            f"LabelConfig.min_size ({config.min_size}) cannot exceed size ({config.size})")
    if config.max_distance < 0.0:
        raise ValueError(f"LabelConfig.max_distance must be >= 0, got {config.max_distance}")
    if config.anchor_gap < 0.0:
        raise ValueError(f"LabelConfig.anchor_gap must be >= 0, got {config.anchor_gap}")
    if config.silk_pad_clearance < 0.0:
        raise ValueError(
            f"LabelConfig.silk_pad_clearance must be >= 0, got {config.silk_pad_clearance}")
    if config.label_clearance < 0.0:
        raise ValueError(
            f"LabelConfig.label_clearance must be >= 0, got {config.label_clearance}")
    if config.orientation not in ('horizontal', 'vertical'):
        raise ValueError(
            f"LabelConfig.orientation must be 'horizontal' or 'vertical', got {config.orientation!r}")


def _read_project_silk_floors(pcb_file: Optional[str]) -> Dict[str, float]:
    """Read `min_text_height`, `min_text_thickness`, `min_silk_clearance` from
    sibling `.kicad_pro` if present."""
    if not pcb_file:
        return {}
    pro_path = os.path.splitext(pcb_file)[0] + '.kicad_pro'
    if not os.path.isfile(pro_path):
        return {}
    try:
        with open(pro_path, 'r', encoding='utf-8') as f:
            doc = json.load(f)
        rules = doc.get('board', {}).get('design_settings', {}).get('rules', {})
        if not isinstance(rules, dict):
            return {}
        out = {}
        for k in ('min_text_height', 'min_text_thickness', 'min_silk_clearance'):
            v = rules.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0.0:
                out[k] = float(v)
        return out
    except Exception:
        return {}


# --- via exposure helpers ---------------------------------------------------

def _via_reaches_side(via, side: str) -> bool:
    vtype = getattr(via, 'via_type', 'through') or 'through'
    if vtype == 'through':
        return True
    if vtype == 'buried':
        return False
    target_cu = 'F.Cu' if side == 'F' else 'B.Cu'
    return target_cu in (getattr(via, 'layers', None) or ())


def _side_token_answer(spec: Optional[str], side_word: str) -> Optional[bool]:
    """Parse per-side protection token (`tenting`/`covering`/`plugging`).
    Returns True (protected), False (explicitly unprotected), or None (unset)."""
    if spec is None:
        return None
    s = spec.strip()
    if not s:
        return None
    if f'({side_word} yes)' in s:
        return True
    if f'({side_word} no)' in s:
        return False
    toks = s.split()
    if toks == ['none']:
        return False
    if side_word in toks:
        return True
    # Bare legacy token naming only the OTHER side (e.g. `(tenting front)`):
    # back is explicitly NOT tented in KiCad 9 legacy syntax.
    other = 'back' if side_word == 'front' else 'front'
    if other in toks and f'({other}' not in s:
        return False
    return None


def _via_side_protected(via, board_setup: Dict[str, str], side: str) -> bool:
    """True when `via` is solder-mask covered on `side` (tented, covered,
    plugged, or capped; inherits per-side from `board_setup` when via leaves
    that side unset). Bare `filling yes` without capping/tenting does NOT
    establish solder-mask coverage."""
    side_word = 'front' if side == 'F' else 'back'
    v_attrs = getattr(via, 'tenting_attrs', None) or {}
    # Whole-via capping `(capping yes)` covers both sides
    cap_v = v_attrs.get('capping')
    cap_spec = cap_v if cap_v is not None else (board_setup.get('capping') or '')
    if cap_spec.strip() == 'yes' or f'({side_word} yes)' in cap_spec:
        return True
    for tok in ('tenting', 'covering', 'plugging'):
        ans = _side_token_answer(v_attrs.get(tok), side_word)
        if ans is None:
            ans = _side_token_answer(board_setup.get(tok), side_word)
        if ans is True:
            return True
    return False


# --- fast geometry & 2D spatial index ---------------------------------------

def _circle_rect_gap(cx: float, cy: float, radius: float, rect) -> float:
    """Distance from a circle's EDGE to a rect (negative = penetrating)."""
    dx = max(rect[0] - cx, 0.0, cx - rect[2])
    dy = max(rect[1] - cy, 0.0, cy - rect[3])
    return math.hypot(dx, dy) - radius


def _circle_rect_closer_than(cx: float, cy: float, thresh: float, rect) -> bool:
    """Squared-distance check: True iff circle-center-to-rect distance < thresh."""
    if thresh <= 0.0:
        return False
    dx = 0.0
    if cx < rect[0]:
        dx = rect[0] - cx
    elif cx > rect[2]:
        dx = cx - rect[2]
    if dx >= thresh:
        return False
    dy = 0.0
    if cy < rect[1]:
        dy = rect[1] - cy
    elif cy > rect[3]:
        dy = cy - rect[3]
    if dy >= thresh:
        return False
    return (dx * dx + dy * dy) < (thresh * thresh)


def _rect_rect_closer_than(a, b, clearance: float) -> bool:
    """Exact Euclidean rect-to-rect clearance check matching `rect_gap(a, b) < clearance`
    for ALL clearances, including clearance == 0 (where `clearance = -EPS`)."""
    gx = b[0] - a[2] if a[2] < b[0] else (a[0] - b[2] if b[2] < a[0] else max(b[0] - a[2], a[0] - b[2]))
    gy = b[1] - a[3] if a[3] < b[1] else (a[1] - b[3] if b[3] < a[1] else max(b[1] - a[3], a[1] - b[3]))
    if gx <= 0.0 and gy <= 0.0:
        # Overlapping or touching: rect_gap == max(gx, gy) <= 0
        return (gx if gx > gy else gy) < clearance
    if clearance <= 0.0:
        return False
    dx = gx if gx > 0.0 else 0.0
    if dx >= clearance:
        return False
    dy = gy if gy > 0.0 else 0.0
    if dy >= clearance:
        return False
    if dx == 0.0 or dy == 0.0:
        return True
    return (dx * dx + dy * dy) < (clearance * clearance)


def _point_seg_dist_sq(px: float, py: float, ax: float, ay: float,
                       bx: float, by: float) -> float:
    vx = bx - ax
    vy = by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-18:
        dx = px - ax
        dy = py - ay
        return dx * dx + dy * dy
    t = ((px - ax) * vx + (py - ay) * vy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    dx = px - (ax + t * vx)
    dy = py - (ay + t * vy)
    return dx * dx + dy * dy


def _seg_intersects_rect(ax: float, ay: float, bx: float, by: float,
                         x0: float, y0: float, x1: float, y1: float) -> bool:
    """Liang-Barsky segment vs AABB intersection."""
    dx = bx - ax
    dy = by - ay
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
        if p == 0.0:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _seg_rect_closer_than(ax: float, ay: float, bx: float, by: float,
                          rect, thresh: float) -> bool:
    """True iff distance from segment (a, b) to AABB `rect` is < thresh."""
    x0, y0, x1, y1 = rect
    if max(ax, bx) < x0 - thresh or min(ax, bx) > x1 + thresh:
        return False
    if max(ay, by) < y0 - thresh or min(ay, by) > y1 + thresh:
        return False
    if _seg_intersects_rect(ax, ay, bx, by, x0, y0, x1, y1):
        return True
    if thresh <= 0.0:
        return False
    t2 = thresh * thresh
    if _circle_rect_closer_than(ax, ay, thresh, rect):
        return True
    if _circle_rect_closer_than(bx, by, thresh, rect):
        return True
    if (_point_seg_dist_sq(x0, y0, ax, ay, bx, by) < t2
            or _point_seg_dist_sq(x1, y0, ax, ay, bx, by) < t2
            or _point_seg_dist_sq(x1, y1, ax, ay, bx, by) < t2
            or _point_seg_dist_sq(x0, y1, ax, ay, bx, by) < t2):
        return True
    return False


def _zero_margin_outline_breach(rect, gate: BoardOutlineGate, gate_edges) -> bool:
    """Extra check for `board_edge_clearance == 0.0` when a rect's 4 corners are
    on-board yet the rect bridges across a narrow cutout or concave notch
    (including cutouts with collinear vertices on the rect boundary)."""
    from check_drc import _point_on_board
    x0, y0, x1, y1 = rect
    mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    for px, py in ((mx, my), (mx, y0), (mx, y1), (x0, my), (x1, my)):
        if not _point_on_board(px, py, gate.outer, gate.cutouts):
            return True
    edges = gate.edges() if gate_edges is None else gate_edges
    eps = 1e-9
    for ex1, ey1, ex2, ey2 in edges:
        if max(ex1, ex2) <= x0 + eps or min(ex1, ex2) >= x1 - eps:
            continue
        if max(ey1, ey2) <= y0 + eps or min(ey1, ey2) >= y1 - eps:
            continue
        # Any outline/cutout edge whose midpoint or clipped interior segment lies
        # strictly inside the open rectangle breaches the board outline.
        emx, emy = (ex1 + ex2) * 0.5, (ey1 + ey2) * 0.5
        if x0 + eps < emx < x1 - eps and y0 + eps < emy < y1 - eps:
            return True
        # Strict Liang-Barsky against open interior (x0+eps, y0+eps, x1-eps, y1-eps)
        if _seg_intersects_rect(ex1, ey1, ex2, ey2,
                                x0 + eps, y0 + eps, x1 - eps, y1 - eps):
            return True
    return False


class _SpatialGrid:
    """Fast 2D uniform hash grid for static & dynamic obstacle queries."""

    def __init__(self, cell_size: float = _GRID_CELL_MM):
        self.inv = 1.0 / cell_size
        self.cells: Dict[Tuple[int, int], list] = {}
        self._item_cells: Dict[object, List[Tuple[int, int]]] = {}

    def _cell_range(self, x0: float, y0: float, x1: float, y1: float):
        inv = self.inv
        return (int(math.floor(x0 * inv)), int(math.floor(y0 * inv)),
                int(math.floor(x1 * inv)), int(math.floor(y1 * inv)))

    def insert_static(self, bbox: Tuple[float, float, float, float], item) -> None:
        ix0, iy0, ix1, iy1 = self._cell_range(*bbox)
        cells = self.cells
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                k = (ix, iy)
                lst = cells.get(k)
                if lst is None:
                    cells[k] = [item]
                else:
                    lst.append(item)

    def insert_dynamic(self, key, bbox: Tuple[float, float, float, float], item) -> None:
        ix0, iy0, ix1, iy1 = self._cell_range(*bbox)
        cells = self.cells
        keys = []
        # Create ONE shared entry tuple so query()'s id()-based dedup works across cells
        entry = (key, item)
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                k = (ix, iy)
                keys.append(k)
                lst = cells.get(k)
                if lst is None:
                    cells[k] = [entry]
                else:
                    lst.append(entry)
        self._item_cells[key] = keys

    def remove_dynamic(self, key) -> None:
        keys = self._item_cells.pop(key, None)
        if not keys:
            return
        cells = self.cells
        for k in keys:
            lst = cells.get(k)
            if lst is not None:
                cells[k] = [pair for pair in lst if pair[0] != key]

    def query(self, x0: float, y0: float, x1: float, y1: float) -> list:
        ix0, iy0, ix1, iy1 = self._cell_range(x0, y0, x1, y1)
        cells = self.cells
        if ix0 == ix1 and iy0 == iy1:
            return cells.get((ix0, iy0)) or ()
        out = []
        seen = set()
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                lst = cells.get((ix, iy))
                if not lst:
                    continue
                for item in lst:
                    iid = id(item)
                    if iid not in seen:
                        seen.add(iid)
                        out.append(item)
        return out

    def any_rect_conflict(self, x0: float, y0: float, x1: float, y1: float,
                          clr: float, qpad: float) -> bool:
        """Zero-allocation early-exit check matching `rect_gap(rect, r) < clr`."""
        cells = self.cells
        if not cells:
            return False
        inv = self.inv
        floor = math.floor
        ix0 = int(floor((x0 - qpad) * inv))
        iy0 = int(floor((y0 - qpad) * inv))
        ix1 = int(floor((x1 + qpad) * inv))
        iy1 = int(floor((y1 + qpad) * inv))
        clr_pos = clr > 0.0
        clr_sq = clr * clr
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                lst = cells.get((ix, iy))
                if not lst:
                    continue
                for r in lst:
                    gx = r[0] - x1 if x1 < r[0] else (x0 - r[2] if r[2] < x0 else (r[0] - x1 if (r[0] - x1) > (x0 - r[2]) else x0 - r[2]))
                    gy = r[1] - y1 if y1 < r[1] else (y0 - r[3] if r[3] < y0 else (r[1] - y1 if (r[1] - y1) > (y0 - r[3]) else y0 - r[3]))
                    if gx <= 0.0 and gy <= 0.0:
                        if (gx if gx > gy else gy) < clr:
                            return True
                        continue
                    if not clr_pos:
                        continue
                    dx = gx if gx > 0.0 else 0.0
                    if dx >= clr:
                        continue
                    dy = gy if gy > 0.0 else 0.0
                    if dy >= clr:
                        continue
                    if dx == 0.0 or dy == 0.0 or (dx * dx + dy * dy) < clr_sq:
                        return True
        return False

    def any_dynamic_rect_conflict(self, x0: float, y0: float, x1: float, y1: float,
                                  clr: float, qpad: float) -> bool:
        """Zero-allocation early-exit check against dynamic (key, rect) entries."""
        cells = self.cells
        if not cells:
            return False
        inv = self.inv
        floor = math.floor
        ix0 = int(floor((x0 - qpad) * inv))
        iy0 = int(floor((y0 - qpad) * inv))
        ix1 = int(floor((x1 + qpad) * inv))
        iy1 = int(floor((y1 + qpad) * inv))
        clr_pos = clr > 0.0
        clr_sq = clr * clr
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                lst = cells.get((ix, iy))
                if not lst:
                    continue
                for _k, r in lst:
                    gx = r[0] - x1 if x1 < r[0] else (x0 - r[2] if r[2] < x0 else (r[0] - x1 if (r[0] - x1) > (x0 - r[2]) else x0 - r[2]))
                    gy = r[1] - y1 if y1 < r[1] else (y0 - r[3] if r[3] < y0 else (r[1] - y1 if (r[1] - y1) > (y0 - r[3]) else y0 - r[3]))
                    if gx <= 0.0 and gy <= 0.0:
                        if (gx if gx > gy else gy) < clr:
                            return True
                        continue
                    if not clr_pos:
                        continue
                    dx = gx if gx > 0.0 else 0.0
                    if dx >= clr:
                        continue
                    dy = gy if gy > 0.0 else 0.0
                    if dy >= clr:
                        continue
                    if dx == 0.0 or dy == 0.0 or (dx * dx + dy * dy) < clr_sq:
                        return True
        return False

    def any_circle_conflict(self, x0: float, y0: float, x1: float, y1: float,
                            clr: float, qpad: float) -> bool:
        """Zero-allocation early-exit check against static (cx, cy, r) circles."""
        cells = self.cells
        if not cells:
            return False
        inv = self.inv
        floor = math.floor
        ix0 = int(floor((x0 - qpad) * inv))
        iy0 = int(floor((y0 - qpad) * inv))
        ix1 = int(floor((x1 + qpad) * inv))
        iy1 = int(floor((y1 + qpad) * inv))
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                lst = cells.get((ix, iy))
                if not lst:
                    continue
                for cx, cy, cr in lst:
                    th = cr + clr
                    if th <= 0.0:
                        continue
                    dx = x0 - cx if cx < x0 else (cx - x1 if cx > x1 else 0.0)
                    if dx >= th:
                        continue
                    dy = y0 - cy if cy < y0 else (cy - y1 if cy > y1 else 0.0)
                    if dy >= th:
                        continue
                    if (dx * dx + dy * dy) < (th * th):
                        return True
        return False


# --- candidate & passive-bank helpers ---------------------------------------

def _slide_offsets(half_span: float):
    """0, +s, -s, +2s, -2s, ... out to half_span (deterministic order)."""
    yield 0.0
    k = 1
    while k * SLIDE_STEP <= half_span + EPS:
        yield k * SLIDE_STEP
        yield -k * SLIDE_STEP
        k += 1


def _world_courtyard(fp, courtyard_sides, part_pads):
    """World-frame courtyard rect for a part, with the same fallbacks the
    quench uses: own-side courtyard, any-side courtyard, else the pad/hole
    extent, else a 1 mm box."""
    local = courtyard_for_side(courtyard_sides.get(fp.reference),
                               footprint_side(fp))
    if local is not None:
        x0, y0, x1, y1 = rotate_local_bounds(*local, fp.rotation)
        return (fp.x + x0, fp.y + y0, fp.x + x1, fp.y + y1)
    pp = part_pads.get(fp.reference)
    if pp is not None:
        ext = pp.extent(fp.x, fp.y, fp.rotation)
        if ext is not None:
            return ext
    return (fp.x - 0.5, fp.y - 0.5, fp.x + 0.5, fp.y + 0.5)


def _candidates(courtyard, gap, w, h, bank_info=None):
    """Yield (anchor_rank, slide_abs, cx, cy, bank_pen) for one ring at `gap`.

    When `bank_info` shifts the preferred anchor to a shared `bank_edge` that
    differs from the individual courtyard edge, BOTH the bank-aligned position
    (bank_pen=0) and the individual courtyard position (bank_pen=BANK_MISALIGN_PENALTY)
    are yielded so bank alignment never suppresses a valid closer anchor.
    """
    x0, y0, x1, y1 = courtyard
    mid_x, mid_y = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    half_w, half_h = (x1 - x0) * 0.5, (y1 - y0) * 0.5
    pref_anchor = bank_info[0] if bank_info is not None else None
    bank_edge = bank_info[1] if bank_info is not None else None
    for rank, anchor in enumerate(ANCHORS):
        is_pref = (pref_anchor is not None and anchor == pref_anchor)
        b_pen = 0.0 if (pref_anchor is None or is_pref) else BANK_MISALIGN_PENALTY
        if anchor in ('above', 'below'):
            own_edge = y0 if anchor == 'above' else y1
            own_cy = (own_edge - gap - h * 0.5) if anchor == 'above' \
                else (own_edge + gap + h * 0.5)
            if is_pref and bank_edge is not None and abs(bank_edge - own_edge) > 1e-4:
                bank_cy = (bank_edge - gap - h * 0.5) if anchor == 'above' \
                    else (bank_edge + gap + h * 0.5)
                for dx in _slide_offsets(half_w + w * 0.5):
                    yield rank, abs(dx), mid_x + dx, bank_cy, 0.0
                    yield rank, abs(dx), mid_x + dx, own_cy, BANK_MISALIGN_PENALTY
            else:
                for dx in _slide_offsets(half_w + w * 0.5):
                    yield rank, abs(dx), mid_x + dx, own_cy, b_pen
        else:
            own_edge = x0 if anchor == 'left' else x1
            own_cx = (own_edge - gap - w * 0.5) if anchor == 'left' \
                else (own_edge + gap + w * 0.5)
            if is_pref and bank_edge is not None and abs(bank_edge - own_edge) > 1e-4:
                bank_cx = (bank_edge - gap - w * 0.5) if anchor == 'left' \
                    else (bank_edge + gap + w * 0.5)
                for dy in _slide_offsets(half_h + h * 0.5):
                    yield rank, abs(dy), bank_cx, mid_y + dy, 0.0
                    yield rank, abs(dy), own_cx, mid_y + dy, BANK_MISALIGN_PENALTY
            else:
                for dy in _slide_offsets(half_h + h * 0.5):
                    yield rank, abs(dy), own_cx, mid_y + dy, b_pen


def _detect_passive_banks(targets: List[str], footprints: Dict,
                          courtyards: Dict[str, Tuple[float, float, float, float]],
                          side_of_ref: Dict[str, str],
                          pad_grids: Dict[str, _SpatialGrid],
                          gate: BoardOutlineGate,
                          max_distance: float,
                          known_refs: Collection[str]) -> Tuple[Dict[str, Tuple[str, float]], List[Tuple[str, List[str]]]]:
    """Identify aligned rows/columns of >= 3 similarly-sized small passives with
    the same prefix and side.

    Returns:
      - `bank_prefs`: `{ref: (preferred_anchor, shared_bank_edge_coord)}`
      - `bank_groups`: `[(axis, [ref1, ref2, ...]), ...]` for post-placement alignment tally.
    """
    max_shift = min(0.6, max(0.0, max_distance))
    by_group: Dict[Tuple[str, str], List[Tuple[str, float, float, Tuple[float, float, float, float]]]] = {}
    for ref in targets:
        disp = _display_ref(ref, known_refs)
        m = _NAT_REF_RE.match(disp)
        if not m:
            continue
        prefix = m.group(1).upper()
        if prefix not in _BANK_PREFIXES:
            continue
        c = courtyards[ref]
        cw = c[2] - c[0]
        ch = c[3] - c[1]
        if max(cw, ch) > 6.5:
            continue
        mx = (c[0] + c[2]) * 0.5
        my = (c[1] + c[3]) * 0.5
        by_group.setdefault((side_of_ref[ref], prefix), []).append((ref, mx, my, c))

    bank_prefs: Dict[str, Tuple[str, float]] = {}
    bank_groups: List[Tuple[str, List[str]]] = []

    def _side_clear_score(side: str, anchor: str, members, shared_edge: float) -> float:
        band_h = 1.1
        pen = 0.0
        pgrid = pad_grids[side]
        for _r, _mx, _my, c in members:
            if anchor == 'above':
                probe = (c[0], shared_edge - 0.2 - band_h, c[2], shared_edge - 0.2)
            elif anchor == 'below':
                probe = (c[0], shared_edge + 0.2, c[2], shared_edge + 0.2 + band_h)
            elif anchor == 'left':
                probe = (shared_edge - 0.2 - band_h, c[1], shared_edge - 0.2, c[3])
            else:
                probe = (shared_edge + 0.2, c[1], shared_edge + 0.2 + band_h, c[3])
            if gate.active and gate.rect_blocked(probe):
                pen += 10.0
            elif gate.usable is not None and (
                probe[0] < gate.usable[0] or probe[1] < gate.usable[1]
                or probe[2] > gate.usable[2] or probe[3] > gate.usable[3]
            ):
                pen += 10.0
            if pgrid.any_rect_conflict(probe[0], probe[1], probe[2], probe[3], 0.15, 0.15):
                pen += 1.0
        return pen

    assigned = set()
    for (side, _prefix), items in sorted(by_group.items()):
        if len(items) < 3:
            continue
        # Horizontal rows: cluster by Y within 0.35mm, then sort by X (strictly non-negative pitch)
        items_by_y = sorted(items, key=lambda t: (t[2], t[1], t[0]))
        y_clusters: List[list] = []
        for it in items_by_y:
            if y_clusters and abs(it[2] - y_clusters[-1][0][2]) <= 0.35:
                y_clusters[-1].append(it)
            else:
                y_clusters.append([it])
        for cluster in y_clusters:
            if len(cluster) < 3:
                continue
            cluster.sort(key=lambda t: (t[1], t[0]))
            i = 0
            while i < len(cluster):
                row = [cluster[i]]
                j = i + 1
                while j < len(cluster):
                    dx_pitch = cluster[j][1] - row[-1][1]
                    if 0.0 <= dx_pitch <= 5.5:
                        row.append(cluster[j])
                        j += 1
                    else:
                        break
                if len(row) >= 3 and all(m[0] not in assigned for m in row):
                    top_edge = min(m[3][1] for m in row)
                    bot_edge = max(m[3][3] for m in row)
                    top_ok = all((m[3][1] - top_edge) <= max_shift + EPS for m in row)
                    bot_ok = all((bot_edge - m[3][3]) <= max_shift + EPS for m in row)
                    if top_ok or bot_ok:
                        if top_ok and bot_ok:
                            s_above = _side_clear_score(side, 'above', row, top_edge)
                            s_below = _side_clear_score(side, 'below', row, bot_edge)
                            pref = ('above', top_edge) if s_above <= s_below else ('below', bot_edge)
                        elif top_ok:
                            pref = ('above', top_edge)
                        else:
                            pref = ('below', bot_edge)
                        refs_in_row = [m[0] for m in row]
                        for r in refs_in_row:
                            bank_prefs[r] = pref
                            assigned.add(r)
                        bank_groups.append(('y', refs_in_row))
                i = j

        # Vertical columns for remaining parts: cluster by X within 0.35mm, then sort by Y
        rem = [t for t in items if t[0] not in assigned]
        if len(rem) < 3:
            continue
        items_by_x = sorted(rem, key=lambda t: (t[1], t[2], t[0]))
        x_clusters: List[list] = []
        for it in items_by_x:
            if x_clusters and abs(it[1] - x_clusters[-1][0][1]) <= 0.35:
                x_clusters[-1].append(it)
            else:
                x_clusters.append([it])
        for cluster in x_clusters:
            if len(cluster) < 3:
                continue
            cluster.sort(key=lambda t: (t[2], t[0]))
            i = 0
            while i < len(cluster):
                col = [cluster[i]]
                j = i + 1
                while j < len(cluster):
                    dy_pitch = cluster[j][2] - col[-1][2]
                    if 0.0 <= dy_pitch <= 5.5:
                        col.append(cluster[j])
                        j += 1
                    else:
                        break
                if len(col) >= 3 and all(m[0] not in assigned for m in col):
                    left_edge = min(m[3][0] for m in col)
                    right_edge = max(m[3][2] for m in col)
                    left_ok = all((m[3][0] - left_edge) <= max_shift + EPS for m in col)
                    right_ok = all((right_edge - m[3][2]) <= max_shift + EPS for m in col)
                    if left_ok or right_ok:
                        if left_ok and right_ok:
                            s_left = _side_clear_score(side, 'left', col, left_edge)
                            s_right = _side_clear_score(side, 'right', col, right_edge)
                            pref = ('left', left_edge) if s_left <= s_right else ('right', right_edge)
                        elif left_ok:
                            pref = ('left', left_edge)
                        else:
                            pref = ('right', right_edge)
                        refs_in_col = [m[0] for m in col]
                        for r in refs_in_col:
                            bank_prefs[r] = pref
                            assigned.add(r)
                        bank_groups.append(('x', refs_in_col))
                i = j

    return bank_prefs, bank_groups


def _transform_silk_prim(fp, prim):
    """Transform a footprint-local silk primitive to world coords + bbox."""
    kind = prim[0]
    if kind == 'seg':
        _, x1, y1, x2, y2, hw, is_marker = prim
        wx1, wy1 = local_to_global(fp.x, fp.y, fp.rotation, x1, y1)
        wx2, wy2 = local_to_global(fp.x, fp.y, fp.rotation, x2, y2)
        bbox = (min(wx1, wx2) - hw, min(wy1, wy2) - hw,
                max(wx1, wx2) + hw, max(wy1, wy2) + hw)
        return bbox, ('seg', wx1, wy1, wx2, wy2, hw, is_marker)
    if kind == 'circle':
        _, cx, cy, r, hw, filled, is_marker = prim
        wcx, wcy = local_to_global(fp.x, fp.y, fp.rotation, cx, cy)
        rad = r + hw
        bbox = (wcx - rad, wcy - rad, wcx + rad, wcy + rad)
        return bbox, ('circle', wcx, wcy, r, hw, filled, is_marker)
    _, x0, y0, x1, y1, hw, is_marker = prim
    rx0, ry0, rx1, ry1 = rotate_local_bounds(x0, y0, x1, y1, fp.rotation)
    wx0, wy0, wx1, wy1 = fp.x + rx0, fp.y + ry0, fp.x + rx1, fp.y + ry1
    bbox = (wx0 - hw, wy0 - hw, wx1 + hw, wy1 + hw)
    return bbox, ('rect', wx0, wy0, wx1, wy1, hw, is_marker)


def _world_prim_with_bbox(prim):
    """Return (bbox, prim) for an already-world-frame board silk primitive."""
    kind = prim[0]
    if kind == 'seg':
        _, wx1, wy1, wx2, wy2, hw, _ = prim
        return (min(wx1, wx2) - hw, min(wy1, wy2) - hw,
                max(wx1, wx2) + hw, max(wy1, wy2) + hw), prim
    if kind == 'circle':
        _, wcx, wcy, r, hw, _, _ = prim
        rad = r + hw
        return (wcx - rad, wcy - rad, wcx + rad, wcy + rad), prim
    _, wx0, wy0, wx1, wy1, hw, _ = prim
    return (wx0 - hw, wy0 - hw, wx1 + hw, wy1 + hw), prim


def _silk_prim_penalty(rect, prim, silk_clr: float) -> float:
    """Return non-negative penalty if `rect` violates `prim` within `silk_clr`."""
    kind = prim[0]
    if kind == 'seg':
        _, ax, ay, bx, by, hw, is_marker = prim
        thresh = hw + silk_clr
        if _seg_rect_closer_than(ax, ay, bx, by, rect, thresh):
            return SILK_MARKER_PENALTY if is_marker else SILK_GRAPHIC_PENALTY
        return 0.0
    if kind == 'circle':
        _, cx, cy, r, hw, filled, is_marker = prim
        thresh = r + hw + silk_clr
        if not _circle_rect_closer_than(cx, cy, thresh, rect):
            return 0.0
        if not filled and r > hw + silk_clr + 0.25:
            max_d = max(
                math.hypot(rect[0] - cx, rect[1] - cy),
                math.hypot(rect[2] - cx, rect[1] - cy),
                math.hypot(rect[2] - cx, rect[3] - cy),
                math.hypot(rect[0] - cx, rect[3] - cy),
            )
            if max_d <= r - hw - silk_clr:
                return 0.0
        return SILK_MARKER_PENALTY if is_marker else SILK_GRAPHIC_PENALTY
    _, x0, y0, x1, y1, hw, is_marker = prim
    if _rect_rect_closer_than(rect, (x0, y0, x1, y1), hw + silk_clr):
        return SILK_MARKER_PENALTY if is_marker else SILK_GRAPHIC_PENALTY
    return 0.0


# --- the engine -------------------------------------------------------------

def beautify_labels(pcb_data, pcb_file: Optional[str],
                    config: LabelConfig,
                    cancel_check: Optional[Callable[[], bool]] = None,
                    progress_callback: Optional[Callable] = None) -> Dict:
    """Compute new poses for every in-scope silkscreen Reference label.

    Pure computation: nothing is written (that is `write_label_output`'s
    job), so the GUI can apply the same results directly to a live board.
    `cancel_check`/`progress_callback` follow the quench protocol (zero-arg
    cancel probe; `(current, total, label)` progress).

    Returns ``{'results': [LabelResult...], 'summary': {...}}``.
    """
    _validate_config(config)

    footprints = pcb_data.footprints
    known_refs = set(footprints.keys())
    results_by_ref: Dict[str, LabelResult] = {}

    # -- project fab floors (.kicad_pro) -------------------------------------
    proj_floors = _read_project_silk_floors(pcb_file) if config.respect_project_floors else {}
    proj_min_h = proj_floors.get('min_text_height', 0.0)
    proj_min_t = proj_floors.get('min_text_thickness', 0.0)
    proj_silk_clr = proj_floors.get('min_silk_clearance', 0.0)

    eff_min_size = min(max(config.min_size, proj_min_h), config.size)
    eff_thickness_floor = max(THICKNESS_FLOOR, proj_min_t)
    eff_label_clearance = max(config.label_clearance, proj_silk_clr)
    silk_graphic_clr = max(0.05, proj_silk_clr)

    # -- scope ---------------------------------------------------------------
    targets: List[str] = []
    for ref in sorted(footprints, key=lambda r: _natural_ref_key(r, known_refs)):
        fp = footprints[ref]
        label = fp.ref_label
        if label is None or ref.startswith('#'):
            continue
        if config.refs and not any(fnmatch.fnmatchcase(ref, p)
                                   for p in config.refs):
            continue
        if config.silk_layers_only and label.layer not in SILK_LAYERS:
            results_by_ref[ref] = LabelResult(
                ref, 'skipped_non_silk',
                reason=f'label is on non-silk layer {label.layer!r}',
                old=asdict(label))
            continue
        if label.hidden and not config.include_hidden:
            results_by_ref[ref] = LabelResult(
                ref, 'skipped_hidden',
                reason='label is hidden',
                old=asdict(label))
            continue
        if config.skip_locked and fp.locked:
            results_by_ref[ref] = LabelResult(
                ref, 'skipped_locked',
                reason='footprint is locked',
                old=asdict(label))
            continue
        if '\n' in ref or '\\n' in ref:
            results_by_ref[ref] = LabelResult(
                ref, 'skipped_multiline',
                reason='multi-line reference text',
                old=asdict(label))
            continue
        targets.append(ref)

    lbl_clr = eff_label_clearance - EPS
    lbl_q = eff_label_clearance + EPS

    # Seed live label spatial index up front so even the empty-target path
    # audits pre-existing overlaps honestly without touching board files.
    label_grids = {'F': _SpatialGrid(), 'B': _SpatialGrid()}
    live_label_rects: Dict[str, Tuple[str, Tuple[float, float, float, float]]] = {}
    for ref, fp in footprints.items():
        label = fp.ref_label
        if label is None or label.hidden:
            continue
        if config.silk_layers_only and label.layer not in SILK_LAYERS:
            continue
        side = label_side(label)
        r = label_world_rect(fp, label, known_refs=known_refs)
        label_grids[side].insert_dynamic(ref, r, r)
        live_label_rects[ref] = (side, r)

    if not targets:
        pre_ovl = 0
        for side in ('F', 'B'):
            side_labels = sorted(
                (r, rect) for r, (s, rect) in live_label_rects.items() if s == side
            )
            for ref_a, rect_a in side_labels:
                x0, y0, x1, y1 = rect_a
                for _lkey, rect_b in label_grids[side].query(
                        x0 - lbl_q, y0 - lbl_q, x1 + lbl_q, y1 + lbl_q):
                    if _lkey <= ref_a:
                        continue
                    if _rect_rect_closer_than(rect_a, rect_b, lbl_clr):
                        pre_ovl += 1
        results = [results_by_ref[r] for r in sorted(results_by_ref,
                                                     key=lambda k: _natural_ref_key(k, known_refs))]
        tally = {a: 0 for a in ('placed', 'rotated', 'shrunk', 'shrunk_rotated',
                                'unchanged', 'skipped_hidden', 'skipped_locked',
                                'skipped_multiline', 'skipped_non_silk')}
        for res in results:
            tally[res.action] = tally.get(res.action, 0) + 1
        summary = {
            'labels_total': len(results),
            'unchanged_refs': [],
            'size': config.size,
            'thickness': config.thickness,
            'effective_min_size': eff_min_size,
            'effective_thickness_floor': eff_thickness_floor,
            'orientation': config.orientation,
            'canceled': False,
            'silk_graphics_checked': False,
            'vias_checked': False,
            'passive_banks_aligned': 0,
            'audit_label_overlaps': pre_ovl,
            'audit_new_label_overlaps': 0,
            'audit_pad_overlaps': 0,
            'audit_exposed_via_overlaps': 0,
            'audit_silk_graphic_overlaps': 0,
            'mean_parent_dist_mm': 0.0,
            'closer_to_neighbor_count': 0,
            'neighbor_courtyard_overlap_count': 0,
        }
        summary.update(tally)
        return {'results': results, 'summary': summary}

    # -- static obstacles (spatial grids) ------------------------------------
    edge_margin = config.board_edge_clearance
    if edge_margin is None and pcb_file:
        from list_nets import board_floor_knobs
        _, edge_margin, _ = board_floor_knobs(pcb_file, None, None)
    if edge_margin is None:
        edge_margin = 0.55

    part_pads = build_part_pads(footprints, config.silk_pad_clearance,
                                copper_holes=False)
    pad_grids = {'F': _SpatialGrid(), 'B': _SpatialGrid()}
    hole_grid = _SpatialGrid()
    for ref, pp in part_pads.items():
        fp = footprints[ref]
        for (x0, y0, x1, y1, _net, pside) in pp.pad_rects(fp.x, fp.y,
                                                          fp.rotation):
            r = (x0, y0, x1, y1)
            for s in (('F', 'B') if pside is None else (pside,)):
                pad_grids[s].insert_static(r, r)
        for (hx, hy, hr) in pp.hole_circles(fp.x, fp.y, fp.rotation):
            hc = (hx, hy, hr)
            hole_grid.insert_static((hx - hr, hy - hr, hx + hr, hy + hr), hc)

    # Exposed vs tented vias
    exposed_via_grids = {'F': _SpatialGrid(), 'B': _SpatialGrid()}
    tented_via_grids = {'F': _SpatialGrid(), 'B': _SpatialGrid()}
    vias_checked = False
    if config.avoid_vias:
        board_via_setup = getattr(pcb_data.board_info, 'via_protection_setup', None) or {}
        vias = getattr(pcb_data, 'vias', None) or ()
        vias_checked = True
        for v in vias:
            vr = max(float(getattr(v, 'size', 0.0) or 0.0),
                     float(getattr(v, 'drill', 0.0) or 0.0)) * 0.5
            if vr <= 0.0:
                continue
            vc = (float(v.x), float(v.y), vr)
            vbbox = (vc[0] - vr, vc[1] - vr, vc[0] + vr, vc[1] + vr)
            for side in ('F', 'B'):
                if not _via_reaches_side(v, side):
                    continue
                protected = _via_side_protected(v, board_via_setup, side)
                if (not protected) or config.avoid_tented_vias:
                    exposed_via_grids[side].insert_static(vbbox, vc)
                else:
                    tented_via_grids[side].insert_static(vbbox, vc)

    gate = BoardOutlineGate(pcb_data.board_info, edge_margin)

    courtyard_sides = extract_courtyard_sides(pcb_file) if pcb_file else {}
    courtyards = {ref: _world_courtyard(footprints[ref], courtyard_sides,
                                        part_pads)
                  for ref in footprints}
    courtyard_grids = {'F': _SpatialGrid(), 'B': _SpatialGrid()}
    for ref, fp in footprints.items():
        s = footprint_side(fp)
        c = courtyards[ref]
        courtyard_grids[s].insert_static(c, (ref, c))

    # Drawn silkscreen primitives + visible Value / board silk text (atomic build)
    silk_prim_grids = {'F': _SpatialGrid(), 'B': _SpatialGrid()}
    other_text_grids = {'F': _SpatialGrid(), 'B': _SpatialGrid()}
    silk_graphics_checked = False
    if config.avoid_silk_graphics and pcb_file and os.path.isfile(pcb_file):
        try:
            silk_data = extract_silk_primitives(pcb_file)
            tmp_sp = {'F': _SpatialGrid(), 'B': _SpatialGrid()}
            tmp_ot = {'F': _SpatialGrid(), 'B': _SpatialGrid()}
            for ref, by_side in silk_data.get('fp_silk', {}).items():
                fp = footprints.get(ref)
                if fp is None:
                    continue
                for side, plist in by_side.items():
                    g = tmp_sp[side]
                    for prim in plist:
                        bbox, wprim = _transform_silk_prim(fp, prim)
                        g.insert_static(bbox, wprim)
            for side, plist in silk_data.get('board_silk', {}).items():
                g = tmp_sp[side]
                for prim in plist:
                    bbox, wprim = _world_prim_with_bbox(prim)
                    g.insert_static(bbox, wprim)
            for ref, tlist in silk_data.get('fp_texts', {}).items():
                fp = footprints.get(ref)
                if fp is None:
                    continue
                for (side, lx, ly, rot, txt, sh, sw, th, just) in tlist:
                    wx, wy = local_to_global(fp.x, fp.y, fp.rotation, lx, ly)
                    tr = _text_world_rect(wx, wy, rot, txt, sh, sw, th, just,
                                          keep_upright=True)
                    tmp_ot[side].insert_static(tr, tr)
            for side, tlist in silk_data.get('board_texts', {}).items():
                g = tmp_ot[side]
                for (wx, wy, rot, txt, sh, sw, th, just) in tlist:
                    # Board gr_text defaults to keep-upright OFF in KiCad
                    tr = _text_world_rect(wx, wy, rot, txt, sh, sw, th, just,
                                          keep_upright=False)
                    g.insert_static(tr, tr)
            silk_prim_grids = tmp_sp
            other_text_grids = tmp_ot
            silk_graphics_checked = True
        except Exception:
            silk_graphics_checked = False

    # -- passive bank detection (P1.2) ---------------------------------------
    side_of_target = {ref: label_side(footprints[ref].ref_label) for ref in targets}
    if config.align_passive_banks and len(targets) >= 3:
        bank_prefs, bank_groups = _detect_passive_banks(
            targets, footprints, courtyards, side_of_target, pad_grids, gate,
            config.max_distance, known_refs)
    else:
        bank_prefs, bank_groups = {}, []

    # -- the degradation ladder ----------------------------------------------
    pref_vertical = (config.orientation == 'vertical')
    rungs: List[Tuple[str, float, bool]] = [('placed', config.size,
                                             pref_vertical)]
    if config.allow_rotate_fallback:
        rungs.append(('rotated', config.size, not pref_vertical))
    s = config.size - config.size_step
    while s >= eff_min_size - EPS and len(rungs) < _MAX_LADDER_RUNGS:
        rungs.append(('shrunk', round(s, 6), pref_vertical))
        if config.allow_rotate_fallback:
            rungs.append(('shrunk_rotated', round(s, 6), not pref_vertical))
        next_s = s - config.size_step
        if next_s >= s:
            break
        s = next_s

    def _thickness_for(size: float) -> float:
        return max(eff_thickness_floor,
                   round(config.thickness * size / config.size, 4))

    pad_clr = config.silk_pad_clearance - EPS
    pad_q = config.silk_pad_clearance + EPS
    silk_q = silk_graphic_clr + EPS

    def _search_ref(ref: str):
        fp = footprints[ref]
        side = side_of_target[ref]
        courtyard = courtyards[ref]
        disp = _display_ref(ref, known_refs)
        bank_info = bank_prefs.get(ref)

        bank_extra = 0.0
        if bank_info is not None:
            pa, be = bank_info
            own_e = (courtyard[1] if pa == 'above' else
                     courtyard[3] if pa == 'below' else
                     courtyard[0] if pa == 'left' else courtyard[2])
            bank_extra = abs(be - own_e)

        max_w, max_h = label_box(disp, config.size, config.thickness)
        max_dim = max(max_w, max_h)
        reach = (config.anchor_gap + config.max_distance + bank_extra + max_dim
                 + max(config.silk_pad_clearance, eff_label_clearance))
        near = (courtyard[0] - reach, courtyard[1] - reach,
                courtyard[2] + reach, courtyard[3] + reach)
        gate_edges = gate.edges_near(('label', ref), near, 0.0) \
            if gate.active else None

        pgrid = pad_grids[side]
        evgrid = exposed_via_grids[side]
        tvgrid = tented_via_grids[side]
        lgrid = label_grids[side]
        otgrid = other_text_grids[side]
        spgrid = silk_prim_grids[side]
        cgrid = courtyard_grids[side]

        def _legal(rect) -> bool:
            x0, y0, x1, y1 = rect
            if gate.active:
                if gate.rect_blocked(rect, gate_edges):
                    return False
                if edge_margin == 0.0 and _zero_margin_outline_breach(rect, gate, gate_edges):
                    return False
            elif gate.usable is not None:
                u = gate.usable
                if x0 < u[0] or y0 < u[1] or x1 > u[2] or y1 > u[3]:
                    return False
            if pgrid.any_rect_conflict(x0, y0, x1, y1, pad_clr, pad_q):
                return False
            if lgrid.any_dynamic_rect_conflict(x0, y0, x1, y1, lbl_clr, lbl_q):
                return False
            if hole_grid.any_circle_conflict(x0, y0, x1, y1, pad_clr, pad_q):
                return False
            if evgrid.any_circle_conflict(x0, y0, x1, y1, pad_clr, pad_q):
                return False
            if otgrid.any_rect_conflict(x0, y0, x1, y1, lbl_clr, lbl_q):
                return False
            return True

        def _soft_penalty(rect, own_gap: float) -> float:
            x0, y0, x1, y1 = rect
            pen = 0.0
            min_nb_gap = float('inf')
            nb_q = max(own_gap, 0.5)
            for oref, oc in cgrid.query(x0 - nb_q, y0 - nb_q, x1 + nb_q, y1 + nb_q):
                if oref == ref:
                    continue
                g = rect_gap(rect, oc)
                if g < min_nb_gap:
                    min_nb_gap = g
                if g < 0.0:
                    pen += COURTYARD_PENALTY * rect_overlap_area(rect, oc)
            if min_nb_gap < own_gap:
                pen += AMBIGUITY_PENALTY * (own_gap - min_nb_gap)
            if spgrid.cells:
                for prim in spgrid.query(x0 - silk_q, y0 - silk_q,
                                         x1 + silk_q, y1 + silk_q):
                    pen += _silk_prim_penalty(rect, prim, silk_graphic_clr)
            if tvgrid.cells:
                for (vx, vy, vr) in tvgrid.query(x0 - pad_q, y0 - pad_q,
                                                 x1 + pad_q, y1 + pad_q):
                    if _circle_rect_closer_than(vx, vy, vr + pad_clr, rect):
                        pen += TENTED_VIA_PENALTY
            return pen

        for rung_idx, (action, size, vertical) in enumerate(rungs):
            th = _thickness_for(size)
            w, h = label_box(disp, size, th)
            if vertical:
                w, h = h, w
            best = None  # (score, rect, cx, cy)
            ring = 0.0
            while ring <= config.max_distance + EPS:
                ring_cost = ring * RING_WEIGHT
                if best is not None and ring_cost >= best[0] - EPS:
                    break
                gap = config.anchor_gap + ring
                for rank, slide, cx, cy, bank_pen in _candidates(
                        courtyard, gap, w, h, bank_info=bank_info):
                    base_score = (rank * RANK_WEIGHT + ring_cost
                                  + slide * SLIDE_WEIGHT + bank_pen)
                    if best is not None and base_score >= best[0] - EPS:
                        continue
                    rect = (cx - w * 0.5, cy - h * 0.5,
                            cx + w * 0.5, cy + h * 0.5)
                    if not _legal(rect):
                        continue
                    own_g = max(0.0, rect_gap(rect, courtyard))
                    score = base_score + _soft_penalty(rect, own_g)
                    if best is None or score < best[0] - EPS:
                        best = (score, rect, cx, cy)
                ring += RING_STEP
            if best is not None:
                return (rung_idx, best[0], action, size, vertical,
                        best[1], best[2], best[3])
        return None

    def _commit_placement(ref: str, placed):
        fp = footprints[ref]
        label = fp.ref_label
        side = side_of_target[ref]
        _rung_idx, _score, action, size, vertical, rect, cx, cy = placed
        world_angle = 90.0 if vertical else 0.0
        lx, ly = _global_to_local(fp.x, fp.y, fp.rotation, cx, cy)
        results_by_ref[ref] = LabelResult(
            ref, action,
            at_x=round(lx, 6), at_y=round(ly, 6),
            file_rotation=label_file_angle(world_angle, fp),
            world_x=cx, world_y=cy, world_angle=world_angle,
            size=size, thickness=_thickness_for(size),
            old=asdict(label))
        label_grids[side].insert_dynamic(ref, rect, rect)
        live_label_rects[ref] = (side, rect)

    # -- Pass 1: greedy natural-order placement with live obstacle grid ------
    canceled = False
    placement_meta: Dict[str, Tuple[int, float]] = {}
    for i, ref in enumerate(targets):
        if cancel_check is not None and cancel_check():
            canceled = True
            break
        if progress_callback is not None:
            progress_callback(i, len(targets), f'label {ref}')
        side = side_of_target[ref]
        prev_entry = live_label_rects.get(ref)
        if prev_entry is not None:
            label_grids[side].remove_dynamic(ref)

        placed = _search_ref(ref)
        if placed is None:
            if prev_entry is not None:
                label_grids[side].insert_dynamic(ref, prev_entry[1], prev_entry[1])
            n_rungs = len(rungs)
            results_by_ref[ref] = LabelResult(
                ref, 'unchanged',
                reason=(f'no legal position within {config.max_distance}mm '
                        f'of the courtyard at any of {n_rungs} '
                        f'size/orientation rung(s) (>= {eff_min_size}mm)'),
                old=asdict(footprints[ref].ref_label))
            continue

        placement_meta[ref] = (placed[0], placed[1])
        _commit_placement(ref, placed)

    # -- Pass 2: bounded recovery pass for unchanged / degraded labels -------
    if not canceled:
        retry_refs = [
            ref for ref in targets
            if ref in results_by_ref and (
                results_by_ref[ref].action == 'unchanged'
                or (ref in placement_meta and (
                    placement_meta[ref][0] > 0
                    or placement_meta[ref][1] >= SILK_GRAPHIC_PENALTY))
            )
        ]
        for ref in retry_refs:
            if cancel_check is not None and cancel_check():
                canceled = True
                break
            side = side_of_target[ref]
            prev_entry = live_label_rects.get(ref)
            if prev_entry is not None:
                label_grids[side].remove_dynamic(ref)
            placed = _search_ref(ref)
            cur_res = results_by_ref[ref]
            improved = False
            if placed is not None:
                if cur_res.action == 'unchanged':
                    improved = True
                else:
                    old_rung, old_score = placement_meta[ref]
                    if placed[0] < old_rung or (
                        placed[0] == old_rung and placed[1] < old_score - EPS
                    ):
                        improved = True
            if improved:
                placement_meta[ref] = (placed[0], placed[1])
                _commit_placement(ref, placed)
            elif prev_entry is not None:
                label_grids[side].insert_dynamic(ref, prev_entry[1], prev_entry[1])

    if progress_callback is not None and not canceled:
        progress_callback(len(targets), len(targets), 'labels done')

    # -- Post-placement aligned passive bank count ---------------------------
    passive_banks_aligned = 0
    for axis, member_refs in bank_groups:
        coords = []
        for r in member_refs:
            res = results_by_ref.get(r)
            if res is not None and res.changed:
                coords.append(res.world_y if axis == 'y' else res.world_x)
        if len(coords) < 3:
            continue
        # Count largest cluster within 0.05 mm shared baseline
        coords.sort()
        best_run = 1
        cur_run = 1
        base = coords[0]
        for c in coords[1:]:
            if c - base <= 0.05 + EPS:
                cur_run += 1
                if cur_run > best_run:
                    best_run = cur_run
            else:
                base = c
                cur_run = 1
        if best_run >= 3:
            passive_banks_aligned += 1

    # -- Final whole-board collision & quality audit -------------------------
    changed_refs = {r for r, res in results_by_ref.items() if res.changed}
    audit_label_overlaps = 0
    audit_new_label_overlaps = 0
    audit_pad_overlaps = 0
    audit_exposed_via_overlaps = 0
    audit_silk_graphic_overlaps = 0
    parent_dists = []
    closer_to_neighbor_count = 0
    neighbor_courtyard_overlap_count = 0

    for side in ('F', 'B'):
        side_labels = sorted(
            (r, rect) for r, (s, rect) in live_label_rects.items() if s == side
        )
        for ref_a, rect_a in side_labels:
            x0, y0, x1, y1 = rect_a
            for (_lkey, rect_b) in label_grids[side].query(
                    x0 - lbl_q, y0 - lbl_q, x1 + lbl_q, y1 + lbl_q):
                if _lkey <= ref_a:
                    continue
                if _rect_rect_closer_than(rect_a, rect_b, lbl_clr):
                    audit_label_overlaps += 1
                    if ref_a in changed_refs or _lkey in changed_refs:
                        audit_new_label_overlaps += 1
            if ref_a not in changed_refs:
                continue
            if pad_grids[side].any_rect_conflict(x0, y0, x1, y1, pad_clr, pad_q):
                audit_pad_overlaps += 1
            if exposed_via_grids[side].any_circle_conflict(x0, y0, x1, y1, pad_clr, pad_q):
                audit_exposed_via_overlaps += 1
            if silk_prim_grids[side].cells:
                for prim in silk_prim_grids[side].query(
                        x0 - silk_q, y0 - silk_q, x1 + silk_q, y1 + silk_q):
                    if _silk_prim_penalty(rect_a, prim, silk_graphic_clr) > 0.0:
                        audit_silk_graphic_overlaps += 1
                        break
            own_c = courtyards[ref_a]
            own_g = max(0.0, rect_gap(rect_a, own_c))
            parent_dists.append(own_g)
            nb_q = max(own_g, 0.5)
            min_nb = float('inf')
            hits_nb = False
            for oref, oc in courtyard_grids[side].query(
                    x0 - nb_q, y0 - nb_q, x1 + nb_q, y1 + nb_q):
                if oref == ref_a:
                    continue
                g = rect_gap(rect_a, oc)
                if g < min_nb:
                    min_nb = g
                if g < -EPS:
                    hits_nb = True
            if hits_nb:
                neighbor_courtyard_overlap_count += 1
            if min_nb < own_g - EPS:
                closer_to_neighbor_count += 1

    results = [results_by_ref[r] for r in sorted(results_by_ref,
                                                 key=lambda k: _natural_ref_key(k, known_refs))]

    tally = {a: 0 for a in ('placed', 'rotated', 'shrunk', 'shrunk_rotated',
                            'unchanged', 'skipped_hidden', 'skipped_locked',
                            'skipped_multiline', 'skipped_non_silk')}
    for res in results:
        tally[res.action] = tally.get(res.action, 0) + 1
    summary = {
        'labels_total': len(results),
        'unchanged_refs': sorted(r.reference for r in results
                                 if r.action == 'unchanged'),
        'size': config.size,
        'thickness': config.thickness,
        'effective_min_size': eff_min_size,
        'effective_thickness_floor': eff_thickness_floor,
        'orientation': config.orientation,
        'canceled': canceled,
        'silk_graphics_checked': silk_graphics_checked,
        'vias_checked': vias_checked,
        'passive_banks_aligned': passive_banks_aligned,
        'audit_label_overlaps': audit_label_overlaps,
        'audit_new_label_overlaps': audit_new_label_overlaps,
        'audit_pad_overlaps': audit_pad_overlaps,
        'audit_exposed_via_overlaps': audit_exposed_via_overlaps,
        'audit_silk_graphic_overlaps': audit_silk_graphic_overlaps,
        'mean_parent_dist_mm': (
            round(sum(parent_dists) / len(parent_dists), 4)
            if parent_dists else 0.0),
        'closer_to_neighbor_count': closer_to_neighbor_count,
        'neighbor_courtyard_overlap_count': neighbor_courtyard_overlap_count,
    }
    summary.update(tally)
    return {'results': results, 'summary': summary}

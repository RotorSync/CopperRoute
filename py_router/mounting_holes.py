"""Mounting holes and the copper keep-out a screw needs around them (#1442).

KiCad checks a mounting hole against the ordinary hole and pad clearance and
nothing more. The screw head, washer, nut or standoff that sits on the hole is
not in the board file, so a route can lay a track right up to the hole's
copper and every DRC passes while the head lands on it.

This leaf module is the one definition of both questions:

  * ``mounting_holes(pcb)`` -- which footprints are mounting holes, and
    which Edge.Cuts circles inside the outline are (#1502) -- up to an M6
    clearance hole; a wider circle is a window, not a mounting hole (#1648);
  * ``hole_copper(pcb)`` -- the other-net tracks and vias inside each hole's
    screw-head ring (``check_mounting_holes.py`` reports it); the same
    question at any site is ``copper_near``, and ``pads_near`` asks it of
    pads (a declared cover's own hole sites, #1537);
  * ``keepout_polygon(hole)`` -- that ring as a polygon, which
    ``add_rule_area.py --mounting-holes`` writes as a copper keep-out the
    router and the plane steps already honour like any rule area.

The ring is derived from the drill: a screw's head reaches about 0.4 x the
drill past the hole's edge for every metric size (ISO 7380 button heads, M2 to
M5: 0.8, 1.3, 1.65 and 2.1 mm past drills of 2.2, 3.2, 4.3 and 5.3 mm). A
washer or standoff reaches further; ``ring`` overrides it.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, NamedTuple, Optional, Tuple

#: A drill at least this wide is a mounting hole, not a via or a pin.
MOUNT_HOLE_MIN_DRILL = 2.0
#: Footprints with more pads than this are a connector or a module, whatever
#: their drills (KiCad's own ``MountingHole_*_Pad_Via`` is the hole plus 8
#: stitching vias).
MOUNT_HOLE_MAX_PADS = 9
#: How far a screw head reaches past the hole's edge, as a fraction of the drill.
RING_PER_DRILL = 0.4
#: A stitching via-pad beside the hole drills at most this fraction of it.
STITCH_MAX_DRILL_FRACTION = 0.5
#: Two drills (or a drill and drill-less copper) this close are one position.
SAME_CENTRE_MM = 0.01

_NO_SIGNAL_NET = re.compile(r'(^$|^unconnected-|.*GND)', re.I)
#: KiCad's name for a net of one unconnected pin: no net, for a hole.
_UNCONNECTED_NET = re.compile(r'^unconnected-', re.I)


class MountingHole(NamedTuple):
    ref: str            # footprint key
    x: float            # hole centre, board mm
    y: float
    drill: float        # the screw hole's drill (the widest of its pads)
    nets: frozenset     # net ids its pads carry (a GND ring), usually empty;
                        # an ``unconnected-*`` pin net is not one

    def ring(self, override: Optional[float] = None) -> float:
        """How far past the hole's edge the screw head reaches, mm."""
        return override if override is not None else RING_PER_DRILL * self.drill


def _hole_centre(p) -> Tuple[float, float]:
    """Where a pad's drill is, which is not always where its copper is (an
    offset drill)."""
    return (p.hole_x if p.hole_x is not None else p.global_x,
            p.hole_y if p.hole_y is not None else p.global_y)


def _round_drill(p) -> bool:
    """A round hole, not a milled slot (``(drill oval w h)``)."""
    w = getattr(p, 'drill_w', 0.0) or 0.0
    h = getattr(p, 'drill_h', 0.0) or 0.0
    return w <= 0 or h <= 0 or abs(w - h) < 1e-6


def _copper_radius(p) -> float:
    """How far a round pad's copper reaches from its drill: the pad's extent,
    never less than the drill itself (an NPTH's size is its mask opening)."""
    return max(p.size_x or 0.0, p.size_y or 0.0, p.drill or 0.0) / 2.0


def _main_hole(pads):
    """The footprint's screw hole, or None: its widest drilled pad, a ROUND
    drill of MOUNT_HOLE_MIN_DRILL or more, and every other pad one of

      * copper at the same position -- the same hole drawn again (front and
        back pads, KiCad's ``_Pad_TopBottom``: drill-less ``connect``/SMD
        pads on F.Cu and B.Cu over a drilled one), drilled or drill-less;
      * a small PLATED via-pad lying inside the hole's pad copper (KiCad's
        ``_Pad_Via`` stitching ring), at most STITCH_MAX_DRILL_FRACTION of
        the hole's drill and under MOUNT_HOLE_MIN_DRILL.

    A slot, a second large drill anywhere else (a stabilizer, a bracket of
    mixed holes) or loose copper off the hole is not a screw hole."""
    drilled = [p for p in pads if (p.drill or 0.0) > 0]
    if not drilled:
        return None
    p0 = max(drilled, key=lambda p: p.drill)
    if p0.drill < MOUNT_HOLE_MIN_DRILL or not _round_drill(p0):
        return None
    hx, hy = _hole_centre(p0)
    reach = _copper_radius(p0)
    for q in pads:
        if q is p0:
            continue
        drill = q.drill or 0.0
        if drill > 0 and not _round_drill(q):
            return None
        qx, qy = _hole_centre(q) if drill > 0 else (q.global_x, q.global_y)
        d = math.hypot(qx - hx, qy - hy)
        if d <= SAME_CENTRE_MM:
            continue                        # the same hole, drawn again
        if (drill > 0 and q.pad_type == 'thru_hole'
                and drill < MOUNT_HOLE_MIN_DRILL
                and drill <= STITCH_MAX_DRILL_FRACTION * p0.drill
                and d + drill / 2.0 <= reach + 1e-6):
            continue                        # a stitching via in the hole's pad
        return None
    return p0


#: An Edge.Cuts circle's bounding box this close to the board's is the board's
#: own outline (a round board), not a hole in it.
OUTLINE_MATCH_MM = 0.05
#: An Edge.Cuts circle wider than this is a WINDOW (a lens, a tube, a cable
#: cut-out), not a screw hole, and gets no head ring (#1648): ISO 273's
#: coarse-series clearance hole for M6, the widest clearance any of its
#: series gives the largest screw the ring derivation is read for (M2-M5
#: above, fine series 2.2-5.3 mm). A footprint hole is not limited by it.
EDGE_CUT_MAX_SCREW_DIAMETER = 7.0


def edge_cut_holes(pcb) -> List[MountingHole]:
    """Every circle drawn on Edge.Cuts (a ``gr_circle``, a board cut-out with
    no footprint) of MOUNT_HOLE_MIN_DRILL to EDGE_CUT_MAX_SCREW_DIAMETER
    across that is a hole IN the board rather than its outline (#1502): the
    same screw hole, drawn with the outline instead of as a part. A wider
    circle is a window, not a screw hole (#1648). Read off the board file
    (``pcb.source_path``) with the parser's own circle pattern, since the
    parser keeps the circle only as outline segments; named ``CUT1``,
    ``CUT2`` ... in file order, on no net. [] without a board file."""
    import os
    path = getattr(pcb, 'source_path', '') or ''
    if not path or not os.path.isfile(path):
        return []
    try:
        from kicad_parser import _GR_CIRCLE_PATTERN
        with open(path, encoding='utf-8', errors='replace') as fh:
            text = fh.read()
    except Exception:                                        # noqa: BLE001
        return []
    bounds = getattr(getattr(pcb, 'board_info', None), 'board_bounds', None)
    out = []
    for m in re.finditer(_GR_CIRCLE_PATTERN, text, re.DOTALL):
        cx, cy, ex, ey = (float(v) for v in m.groups())
        r = math.hypot(ex - cx, ey - cy)
        if 2.0 * r < MOUNT_HOLE_MIN_DRILL:
            continue
        if 2.0 * r > EDGE_CUT_MAX_SCREW_DIAMETER + 1e-6:
            continue                        # a window, not a screw hole (#1648)
        if bounds is not None and all(
                abs(a - b) <= OUTLINE_MATCH_MM
                for a, b in zip((cx - r, cy - r, cx + r, cy + r), bounds)):
            continue                        # the board's own round outline
        out.append(MountingHole(f'CUT{len(out) + 1}', cx, cy, round(2.0 * r, 4), frozenset()))
    return out


def _check_finite_num(val, label: str, allow_zero: bool = True) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        fv = float(val)
    except OverflowError as e:
        raise ValueError(f"{label} overflows float") from e
    if not math.isfinite(fv) or (fv < 0 if allow_zero else fv <= 0):
        raise ValueError(f"{label} must be finite and " + ("non-negative" if allow_zero else "positive"))
    return fv


_AT_NUM = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
_UNIT = r'1(?:\.0*)?'
_TRANSFORM_POSE_RE = re.compile(
    r'\(\s*transform\s*\(\s*translate\s+(' + _AT_NUM + r')\s+(' + _AT_NUM + r')\s*\)'
    r'(?:\s*\(\s*rotate\s+(' + _AT_NUM + r')\s*\))?'
    r'(?:\s*\(\s*scale\s+' + _UNIT + r'\s+' + _UNIT + r'\s*\))?\s*\)')


def _transform_poses_from_source(pcb_data) -> Dict[str, Tuple[float, float, float]]:
    """For boards written with KiCad 10 `(transform (translate x y) ...)`
    footprint poses that the fork parser left at (0, 0), extract
    `{fp_key: (tx, ty, rot)}` using `kicad_parser.iter_footprint_blocks` keys."""
    sentinel = object()
    cached = getattr(pcb_data, '_wt3_fp_transform_poses', sentinel)
    if cached is not sentinel:
        return cached
    import os
    out: Dict[str, Tuple[float, float, float]] = {}
    raw = getattr(pcb_data, 'source_path', None)
    if isinstance(raw, (str, bytes, os.PathLike)):
        try:
            path = os.fsdecode(raw)
        except (TypeError, ValueError):
            path = ''
        if path and os.path.isfile(path):
            try:
                with open(path, encoding='utf-8', errors='replace') as fh:
                    text = fh.read()
            except OSError:
                text = ''
            if '(transform' in text:
                from kicad_parser import find_matching_paren, iter_footprint_blocks
                for _s, _e, blk, _raw_ref, fp_key in iter_footprint_blocks(text):
                    pose = None
                    has_at = False
                    i = 1
                    n = len(blk)
                    while i < n and not blk[i].isspace() and blk[i] not in '()':
                        i += 1
                    in_s = False
                    esc = False
                    while i < n:
                        ch = blk[i]
                        if in_s:
                            if esc:
                                esc = False
                            elif ch == '\\':
                                esc = True
                            elif ch == '"':
                                in_s = False
                            i += 1
                            continue
                        if ch == '"':
                            in_s = True
                            i += 1
                        elif ch == '(':
                            c_end = find_matching_paren(blk, i)
                            sub = blk[i:c_end]
                            if sub.startswith('(at ') or sub.startswith('(at\n'):
                                has_at = True
                            elif sub.startswith('(transform'):
                                mt = _TRANSFORM_POSE_RE.match(sub)
                                if mt:
                                    pose = (float(mt.group(1)), float(mt.group(2)),
                                            float(mt.group(3)) if mt.group(3) else 0.0)
                            i = max(c_end, i + 1)
                        else:
                            i += 1
                    if fp_key and pose is not None and not has_at:
                        out[fp_key] = pose
    try:
        setattr(pcb_data, '_wt3_fp_transform_poses', out)
    except AttributeError:
        pass
    return out


def _apply_transform_if_unpositioned(ref: str, fp, cx: float, cy: float,
                                     poses: Dict[str, Tuple[float, float, float]]
                                     ) -> Tuple[float, float]:
    """Apply `(tx, ty, rot)` when the fork parser left footprint `ref` at (0, 0)."""
    pose = poses.get(ref)
    if pose is None:
        return cx, cy
    tx, ty, rot = pose
    fp_x = getattr(fp, 'x', 0.0) or 0.0
    fp_y = getattr(fp, 'y', 0.0) or 0.0
    if math.hypot(fp_x - tx, fp_y - ty) < 1e-3 and (abs(tx) > 1e-3 or abs(ty) > 1e-3):
        return cx, cy
    rad = math.radians(-rot)
    cos_r, sin_r = math.cos(rad), math.sin(rad)
    rx = cx * cos_r - cy * sin_r + tx
    ry = cx * sin_r + cy * cos_r + ty
    return rx, ry


class _TransformedBoardProxy:
    """Lightweight read-only board proxy whose `footprints`, `pads_by_net`, and
    `_plane_fill_models` carry shallow-copied pads with KiCad 10 `(transform ...)`
    poses applied (without mutating the caller's `PCBData`)."""

    _isolated_fill = True

    def __init__(self, base, footprints, pads_by_net, orig_id_map):
        self._base = base
        self.footprints = footprints
        self.pads_by_net = pads_by_net
        self._wt3_orig_pad_ids = orig_id_map
        self._wt3_transforms_normalized = True
        self._plane_fill_models = {}

    def __getattr__(self, name):
        return getattr(self._base, name)


def _normalized_pcb_for_transforms(pcb_data):
    """Return `pcb_data` unchanged when no unpositioned `(transform ...)` footprints
    exist (or when already normalized), else a lightweight proxy with normalized pad
    coordinates everywhere (terminals, foreign obstacles in fill models, and
    return-via pads)."""
    if isinstance(pcb_data, _TransformedBoardProxy) or getattr(pcb_data, '_wt3_transforms_normalized', False):
        return pcb_data
    poses = _transform_poses_from_source(pcb_data)
    if not poses:
        return pcb_data
    import copy
    new_fps = {}
    pad_clone_by_oid: Dict[int, object] = {}
    orig_id_map: Dict[int, int] = {}
    changed = False
    for fp_key, fp in (getattr(pcb_data, 'footprints', None) or {}).items():
        if fp_key not in poses:
            new_fps[fp_key] = fp
            continue
        tx, ty, rot = poses[fp_key]
        fp_x = getattr(fp, 'x', 0.0) or 0.0
        fp_y = getattr(fp, 'y', 0.0) or 0.0
        if math.hypot(fp_x - tx, fp_y - ty) < 1e-3 and (abs(tx) > 1e-3 or abs(ty) > 1e-3):
            new_fps[fp_key] = fp
            continue
        changed = True
        fp_copy = copy.copy(fp)
        fp_copy.x = tx
        fp_copy.y = ty
        new_fp_pads = []
        for p in (getattr(fp, 'pads', None) or ()):
            pc = copy.copy(p)
            old_hx = getattr(p, 'hole_x', None)
            old_hy = getattr(p, 'hole_y', None)
            if old_hx is not None and old_hy is not None:
                # Offset pad: hole_x/hole_y is the pad anchor (unrotated by fp
                # transform), while global_x/global_y already adds the copper
                # offset rotated by the pad's absolute board angle. Transform
                # the anchor and translate copper + polygons by the anchor delta.
                nhx, nhy = _apply_transform_if_unpositioned(fp_key, fp, old_hx, old_hy, poses)
                dx, dy = nhx - old_hx, nhy - old_hy
                pc.hole_x = nhx
                pc.hole_y = nhy
                pc.global_x = p.global_x + dx
                pc.global_y = p.global_y + dy
            else:
                old_gx, old_gy = p.global_x, p.global_y
                nx, ny = _apply_transform_if_unpositioned(fp_key, fp, old_gx, old_gy, poses)
                dx, dy = nx - old_gx, ny - old_gy
                pc.global_x = nx
                pc.global_y = ny
            if getattr(pc, 'polygons', None):
                # Pad angle is already an absolute board angle in KiCad, so
                # translate the resolved copper polygons with the pad anchor
                # without double-rotating them by the footprint angle.
                pc.polygons = [
                    [(vx + dx, vy + dy) for vx, vy in poly]
                    for poly in pc.polygons
                ]
            pad_clone_by_oid[id(p)] = pc
            orig_id_map[id(pc)] = id(p)
            new_fp_pads.append(pc)
        fp_copy.pads = new_fp_pads
        new_fps[fp_key] = fp_copy
    if not changed:
        return pcb_data
    new_pbn = {}
    for nid, plist in (getattr(pcb_data, 'pads_by_net', None) or {}).items():
        new_pbn[nid] = [pad_clone_by_oid.get(id(p), p) for p in (plist or ())]
    return _TransformedBoardProxy(pcb_data, new_fps, new_pbn, orig_id_map)


def mounting_holes(pcb) -> List[MountingHole]:
    """Every footprint that is ONE round screw hole: at most
    MOUNT_HOLE_MAX_PADS pads, the widest drill ROUND and MOUNT_HOLE_MIN_DRILL
    or more, every other pad the same hole drawn again (a hole drawn as front
    and back pads is one hole) or a small plated stitching via inside its pad
    (``_main_hole``), none on a signal net (none, ``unconnected-*`` or a
    ground-named net). A milled slot or cut-out is not a screw hole, and
    neither is a part whose several holes take no screw (a keyboard
    stabilizer's four, a bracket of mixed holes). The hole's centre and drill
    are the screw hole's own, so the head ring is centred on it. A hole
    drawn as an Edge.Cuts circle is one too (``edge_cut_holes``, #1502)."""
    pcb = _normalized_pcb_for_transforms(pcb)
    out = []
    for ref, fp in sorted(pcb.footprints.items()):
        pads = fp.pads
        if not pads or len(pads) > MOUNT_HOLE_MAX_PADS:
            continue
        p0 = _main_hole(pads)
        if p0 is None:
            continue
        if any(not _NO_SIGNAL_NET.match(p.net_name or '') for p in pads):
            continue
        hx, hy = _hole_centre(p0)
        out.append(MountingHole(
            ref, hx, hy, p0.drill,
            frozenset(p.net_id for p in pads
                      if p.net_id and not _UNCONNECTED_NET.match(p.net_name or ''))))
    # #1502: a hole drawn on Edge.Cuts, unless a footprint hole sits on it
    for h in edge_cut_holes(pcb):
        if not any(math.hypot(h.x - o.x, h.y - o.y) <= SAME_CENTRE_MM for o in out):
            out.append(h)
    return out


def _seg_dist(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def reach(drill: float, ring: Optional[float] = None) -> float:
    """How far from a hole's centre its screw-head ring reaches, mm."""
    drill = _check_finite_num(drill, 'drill', allow_zero=True)
    if ring is not None:
        ring = _check_finite_num(ring, 'ring', allow_zero=True)
    return drill / 2.0 + (ring if ring is not None else RING_PER_DRILL * drill)


def copper_near(pcb, x: float, y: float, drill: float, ring: Optional[float] = None,
                nets=frozenset()) -> List[dict]:
    """The tracks and vias of a net not in ``nets`` whose copper comes within
    the screw-head ring of a ``drill`` hole at (x, y), nearest first: each
    ``{kind, layer, net, gap}``, ``gap`` the copper-to-hole-edge distance in
    mm (negative: into the drill)."""
    names = {nid: n.name for nid, n in pcb.nets.items()}
    far = reach(drill, ring)
    hits = []
    for s in pcb.segments:
        if getattr(s, 'graphic', False) or s.net_id in nets:
            continue
        d = _seg_dist(x, y, s.start_x, s.start_y, s.end_x, s.end_y)
        if d - s.width / 2.0 < far:
            hits.append({'kind': 'track', 'layer': s.layer,
                         'net': names.get(s.net_id, str(s.net_id)),
                         'gap': d - s.width / 2.0 - drill / 2.0})
    for v in pcb.vias:
        if v.net_id in nets:
            continue
        d = math.hypot(v.x - x, v.y - y)
        if d - v.size / 2.0 < far:
            hits.append({'kind': 'via', 'layer': '*',
                         'net': names.get(v.net_id, str(v.net_id)),
                         'gap': d - v.size / 2.0 - drill / 2.0})
    hits.sort(key=lambda h: h['gap'])
    return hits


def pads_near(pcb, x: float, y: float, drill: float, ring: Optional[float] = None,
              skip_refs=()) -> List[dict]:
    """The pads, of footprints not in ``skip_refs``, whose copper (or, for an
    NPTH, its opening) comes within the screw-head ring of a ``drill`` hole at
    (x, y), nearest first: each ``{ref, pad, net, gap}``, ``gap`` as
    ``copper_near``'s. Every face: the screw passes through the board, and its
    head, nut or standoff sits on both."""
    from check_drc import point_to_pad_distance, pad_copper_layers
    pcb = _normalized_pcb_for_transforms(pcb)
    copper = list(getattr(pcb.board_info, 'copper_layers', None) or [])
    far = reach(drill, ring)
    hits = []
    for key, fp in (pcb.footprints or {}).items():
        if key in skip_refs:
            continue
        for p in fp.pads or ():
            if not pad_copper_layers(p, copper) and not ((getattr(p, 'drill', 0.0) or 0.0) > 0.0):
                continue
            d = point_to_pad_distance(x, y, p)
            if d < far:
                hits.append({'ref': key, 'pad': str(p.pad_number or ''),
                             'net': p.net_name or '', 'gap': d - drill / 2.0})
    hits.sort(key=lambda h: (h['gap'], h['ref'], h['pad']))
    return hits


def hole_copper(pcb, ring: Optional[float] = None
                ) -> List[Tuple[MountingHole, List[dict]]]:
    """``[(hole, hits)]`` for every mounting hole, ``hits`` being the tracks
    and vias of another net whose copper comes within the screw-head ring of
    the hole's edge, nearest first (``copper_near``)."""
    if ring is not None:
        ring = _check_finite_num(ring, 'ring', allow_zero=True)
    return [(hole, copper_near(pcb, hole.x, hole.y, hole.drill, hole.ring(ring), hole.nets))
            for hole in mounting_holes(pcb)]


def keepout_polygon(hole: MountingHole, ring: Optional[float] = None,
                    sides: int = 24) -> List[Tuple[float, float]]:
    """The screw-head ring as a regular polygon that CONTAINS the circle (its
    edges sit at the ring, its corners a little past it)."""
    r = (hole.drill / 2.0 + hole.ring(ring)) / math.cos(math.pi / sides)
    return [(hole.x + r * math.cos(2 * math.pi * k / sides),
             hole.y + r * math.sin(2 * math.pi * k / sides))
            for k in range(sides)]

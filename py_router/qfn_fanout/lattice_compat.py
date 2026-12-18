"""Compatibility shims bridging upstream 92fc26591 QFN lattice modules onto this fork.

Supplies the five helper interfaces present in upstream check_drc / list_nets /
joint_escape without modifying any existing fork files outside Wave 5A ownership.
"""
import collections
import math
from typing import List, Optional, Tuple

import check_drc
from check_drc import (
    _into_pad_frame,
    _segment_to_polys_distance,
    _segment_to_rings_distance,
    filled_graphic_lift_nets,
    filled_graphic_shapes,
    graphic_own_pad_nets,
    segment_to_rect_distance,
)


def _point_to_segment_distance(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    dx = x2 - x1
    dy = y2 - y1
    len2 = dx * dx + dy * dy
    if len2 <= 1e-18:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / len2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def copper_width(seg) -> float:
    """Width of a segment copper stroke (handles graphic drawn_width)."""
    if getattr(seg, "graphic", False):
        dw = getattr(seg, "drawn", None)
        if dw is None:
            dw = getattr(seg, "drawn_width", None)
        if dw is not None:
            return dw
    return seg.width or 0.0


def pad_corner_radius(pad) -> float:
    """Corner radius of a pad copper shape (exact for circle/oval/roundrect)."""
    if pad.shape in ("circle", "oval"):
        return min(pad.size_x, pad.size_y) / 2.0
    if pad.shape == "roundrect":
        return pad.roundrect_rratio * min(pad.size_x, pad.size_y)
    return 0.0


def segment_to_pad_copper_distance(
    x1: float, y1: float, x2: float, y2: float, pad
) -> float:
    """Edge distance from segment (x1, y1)-(x2, y2) to pad copper."""
    polys = getattr(pad, "polygons", None)
    if polys:
        return _segment_to_polys_distance(x1, y1, x2, y2, polys)[0]
    rot = getattr(pad, "rect_rotation", 0.0) or 0.0
    if rot:
        rad = math.radians(rot)
        cr, sr = math.cos(rad), math.sin(rad)
        x1, y1 = _into_pad_frame(x1, y1, pad, cr, sr)
        x2, y2 = _into_pad_frame(x2, y2, pad, cr, sr)
    return segment_to_rect_distance(
        x1, y1, x2, y2,
        pad.global_x, pad.global_y,
        pad.size_x / 2.0, pad.size_y / 2.0,
        pad_corner_radius(pad),
    )[0]


class FilledCopperGate:
    """Filled copper graphics collision gate matching upstream check_drc.FilledCopperGate."""

    INDEX_MIN = 64
    INDEX_CELL = 1.0

    def __init__(self, pcb_data):
        self.pcb_data = pcb_data
        self.shapes = filled_graphic_shapes(pcb_data)
        self._lift = {}
        self._own_pad_nets = None
        self._hw = None
        self._grid = None

    def __bool__(self):
        return bool(self.shapes)

    def _half_widths(self):
        if self._hw is None:
            self._hw = [
                (max((m.width for m in sh.members), default=0.0) / 2.0)
                for sh in self.shapes
            ]
        return self._hw

    def _near(self, x0, y0, x1, y1, q):
        c = self.INDEX_CELL
        if self._grid is None:
            grid = {}
            for k, (sh, hw) in enumerate(zip(self.shapes, self._half_widths())):
                bx0, by0, bx1, by1 = self._shape_bbox(sh)
                for i in range(int(math.floor((bx0 - hw) / c)), int(math.floor((bx1 + hw) / c)) + 1):
                    for j in range(int(math.floor((by0 - hw) / c)), int(math.floor((by1 + hw) / c)) + 1):
                        grid.setdefault((i, j), []).append(k)
            self._grid = grid
        q += 1e-6
        got = set()
        grid = self._grid
        for i in range(int(math.floor((x0 - q) / c)), int(math.floor((x1 + q) / c)) + 1):
            for j in range(int(math.floor((y0 - q) / c)), int(math.floor((y1 + q) / c)) + 1):
                ks = grid.get((i, j))
                if ks:
                    got.update(ks)
        return sorted(got)

    def track_nets(self, shape) -> frozenset:
        hit = self._lift.get(id(shape))
        if hit is None:
            nets = set()
            if shape.owner_ref:
                if self._own_pad_nets is None:
                    self._own_pad_nets = graphic_own_pad_nets(self.pcb_data)
                nets |= filled_graphic_lift_nets(
                    shape,
                    self._own_pad_nets,
                    getattr(self.pcb_data, "footprints", None) or {},
                )
            if shape.net_id:
                nets.add(shape.net_id)
            hit = self._lift[id(shape)] = frozenset(nets)
        return hit

    def via_nets(self, shape) -> frozenset:
        fp = (
            (getattr(self.pcb_data, "footprints", None) or {}).get(shape.owner_ref)
            if shape.owner_ref
            else None
        )
        if fp is not None and getattr(fp, "net_tie_groups", None):
            return frozenset({shape.net_id}) if shape.net_id else frozenset()
        return self.track_nets(shape)

    def _order(self, x0, y0, x1, y1, q, clearance):
        hw = self._half_widths()
        if callable(clearance) or len(self.shapes) < self.INDEX_MIN:
            return zip(range(len(self.shapes)), self.shapes, hw)
        shapes = self.shapes
        return ((k, shapes[k], hw[k]) for k in self._near(x0, y0, x1, y1, q + clearance))

    def via_hit(self, x, y, size, net_id, clearance):
        for _k, sh, hw in self._order(x, y, x, y, size / 2.0, clearance):
            x0, y0, x1, y1 = self._shape_bbox(sh)
            need = size / 2.0 + (hw + (clearance(sh) if callable(clearance) else clearance))
            if x < x0 - need or x > x1 + need or y < y0 - need or y > y1 + need:
                continue
            if net_id in self.via_nets(sh):
                continue
            if sh.contains(x, y) or sh.boundary_distance(x, y) < need - 1e-6:
                return sh
        return None

    @staticmethod
    def _shape_bbox(sh):
        circle = getattr(sh, "circle", None)
        if circle is not None:
            cx, cy, cr = circle
            return (cx - cr, cy - cr, cx + cr, cy + cr)
        return sh._bbox

    def segment_hit(self, x1, y1, x2, y2, width, layer, net_id, clearance):
        for _k, sh, hw in self._order(
            min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), width / 2.0, clearance
        ):
            if sh.layer != layer:
                continue
            x0, y0, xe, ye = self._shape_bbox(sh)
            need = width / 2.0 + (hw + (clearance(sh) if callable(clearance) else clearance))
            if (
                max(x1, x2) < x0 - need
                or min(x1, x2) > xe + need
                or max(y1, y2) < y0 - need
                or min(y1, y2) > ye + need
            ):
                continue
            if net_id in self.track_nets(sh):
                continue
            if sh.contains(x1, y1) or sh.contains(x2, y2):
                return sh
            circle = getattr(sh, "circle", None)
            if circle is not None:
                cx, cy, cr = circle
                d_edge = _point_to_segment_distance(cx, cy, x1, y1, x2, y2) - cr
                if d_edge < need - 1e-6:
                    return sh
                continue
            if _segment_to_rings_distance(x1, y1, x2, y2, [list(sh.ring)]) < need - 1e-6:
                return sh
        return None


def board_edge_geometry(
    board_info, rect_ring: bool = False
) -> Tuple[
    List[List[Tuple[float, float]]],
    Optional[List[List[Tuple[float, float]]]],
    List[List[Tuple[float, float]]],
]:
    """Board edge geometry supporting rect_ring=True for rectangular outlines."""
    outlines = [
        o for o in (getattr(board_info, "board_outlines", None) or [])
        if len(o) >= 3
    ]
    if not outlines:
        outline = getattr(board_info, "board_outline", None) or []
        outlines = [outline] if len(outline) >= 3 else []
    if not outlines and rect_ring:
        bb = getattr(board_info, "parent_board_bounds", None) or getattr(
            board_info, "board_bounds", None
        )
        if bb:
            x0, y0, x1, y1 = bb
            outlines = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
    cutouts = [
        c for c in (getattr(board_info, "board_cutouts", None) or [])
        if len(c) >= 3
    ]
    outer = outlines or None
    rings = list(outlines)
    rings.extend(cutouts)
    rings.extend(
        c for c in (getattr(board_info, "board_edge_contours", None) or [])
        if len(c) >= 3
    )
    return rings, outer, cutouts


def power_pin_parts(net):
    return {
        p.component_ref
        for p in net.pads
        if getattr(p, "pintype", None) in ("power_in", "power_out")
    }


def power_net_evidence(pcb_data, zones=None):
    """{net_id: why} for nets identified as power or ground."""
    from kicad_parser import pour_zones
    from list_nets import find_power_nets

    gnd, vcc, _cand = find_power_nets(pcb_data)
    by_name = {}
    for nid, net in pcb_data.nets.items():
        if nid and net.name:
            by_name.setdefault(net.name, nid)
    why = {}
    for names, text in (
        (gnd, "its name reads as ground"),
        (vcc, "its name reads as a supply rail"),
    ):
        for name, _n in names:
            if name in by_name:
                why.setdefault(by_name[name], text)
    for nid, net in pcb_data.nets.items():
        if nid and nid not in why and net.name:
            parts = power_pin_parts(net)
            if len(parts) >= 2:
                why[nid] = f"power pins on {len(parts)} parts"
    for z in pour_zones(
        zones if zones is not None else getattr(pcb_data, "zones", None)
    ):
        nid = getattr(z, "net_id", 0)
        if nid and nid not in why and not getattr(z, "in_footprint", False):
            why[nid] = "the board pours it"
    return why


def _point_in_ring(x: float, y: float, poly) -> bool:
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i][0], poly[i][1]
        xj, yj = poly[j][0], poly[j][1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def zone_regions_with_keepouts(pcb):
    """{layer: [(net_id, priority, outline, holes)]} including zone holes and
    pour-forbidding keepouts (with their holes) so plane-drop checks never credit
    copper inside a pour hole or suppress sites inside an annular keepout hole."""
    out = collections.defaultdict(list)
    for z in pcb.zones or ():
        if z.net_id and len(z.polygon) >= 3:
            holes = [
                [tuple(q[:2]) for q in h]
                for h in (getattr(z, "holes", None) or ())
                if len(h) >= 3
            ]
            out[z.layer].append((z.net_id, z.priority or 0, z.polygon, holes))
    for k in getattr(pcb.board_info, "keepouts", None) or ():
        poly = [tuple(q[:2]) for q in (k.get("polygon") or ())]
        if k.get("copper_pour_allowed", True) or len(poly) < 3:
            continue
        k_holes = [
            [tuple(q[:2]) for q in h]
            for h in (k.get("holes") or ())
            if len(h) >= 3
        ]
        layers = set(k.get("layers") or ())
        for layer in list(out):
            if (
                layer in layers
                or "*.Cu" in layers
                or ("F&B.Cu" in layers and layer in ("F.Cu", "B.Cu"))
            ):
                out[layer].append((-1, float("inf"), poly, k_holes))
    return out


def on_own_plane_with_holes(regions, net_id: int, xy: Tuple[float, float]) -> bool:
    """Hole-aware equivalent of joint_escape.on_own_plane: returns True iff at
    least one layer has net_id as the highest-priority pour covering xy (outside
    the pour own holes and outside any pour-forbidding keepout polygon)."""
    x, y = xy
    for _layer, items in regions.items():
        best_pri = None
        best_net = None
        for entry in items:
            if len(entry) >= 4:
                nid, pri, poly, holes = entry[0], entry[1], entry[2], entry[3]
            else:
                nid, pri, poly, holes = entry[0], entry[1], entry[2], ()
            if not _point_in_ring(x, y, poly):
                continue
            if holes and any(_point_in_ring(x, y, h) for h in holes):
                continue
            if best_pri is None or pri > best_pri:
                best_pri = pri
                best_net = nid
        if best_net == net_id:
            return True
    return False

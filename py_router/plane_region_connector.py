"""
Plane Region Connector - Detects and routes between disconnected plane regions.

After power planes are created, regions may be effectively split due to vias and
traces from other nets cutting through the plane. This module detects disconnected
regions and routes wide, short tracks between them to ensure electrical continuity.
"""
from __future__ import annotations

import env_knobs
from typing import List, Optional, Tuple, Dict, Set
from collections import deque
import math

import numpy as np

from kicad_parser import (PCBData, Via, Segment, Pad, POSITION_DECIMALS,
                          pad_drill_circles, pad_is_plated_through)
from net_queries import expand_pad_layers as _expand_pad_layers
from routing_config import GridRouteConfig, GridCoord
from routing_utils import (point_in_pad_rect, pad_rect_halfspan, filter_cells_in_pad_rect,
                           segment_blocked_cells_array)
from geometry_utils import UnionFind
from bresenham_utils import walk_line
from obstacle_map import (add_board_edge_obstacles, add_user_keepout_obstacles,
                          add_rule_area_keepout_obstacles,
                          _batch_cells_one_layer, _batch_vias,
                          block_track_cells_near_drills, resolve_hole_clearance,
                          block_track_cells_near_override_pad_holes, _pad_has_copper)
from plane_obstacle_builder import (
    _precompute_circle_offsets,
    _batch_block_circles_via, _batch_block_circles_cell
)

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'rust_router')))
import rust_alloc  # noqa: E402,F401  # issue #419: set MIMALLOC_PURGE_DELAY before grid_router loads
from grid_router import GridObstacleMap, GridRouter
from single_ended_routing import _track_margin_for_width
import routing_defaults as defaults


def _collect_anchor_points(
    net_id: int,
    zone_bounds: Tuple[float, float, float, float],
    pcb_data: PCBData,
    coord: GridCoord,
    zone_layers: Set[str],
    routing_layers: List[str]
) -> Tuple[List[Tuple[float, float]], List[Tuple[int, int]]]:
    """
    Collect anchor points (vias and pads) for flood fill connectivity analysis.

    Args:
        net_id: Net ID of the plane
        zone_bounds: (min_x, min_y, max_x, max_y) of the zone area
        pcb_data: PCB data with vias and pads
        coord: Grid coordinate converter
        zone_layers: Layers that have zones for this net
        routing_layers: All copper layers for routing

    Returns:
        Tuple of (anchor_points, anchor_grid_points)
    """
    min_x, min_y, max_x, max_y = zone_bounds
    anchor_points: List[Tuple[float, float]] = []
    anchor_grid_points: List[Tuple[int, int]] = []
    seen_anchors: Set[Tuple[float, float]] = set()

    def via_connects_layer(via, layer: str) -> bool:
        """Check if a via connects to a given layer -- by its TYPE (found
        reviewing #1268): a through via on every routing layer whatever pair
        it carries, a typed blind/micro via on the run between its ends."""
        from geometry_utils import via_on_layer
        return via_on_layer(via, layer) and (
            layer in routing_layers or layer in (via.layers or ()))

    # Add vias of our net that touch any zone layer
    for via in pcb_data.vias:
        # #1279: a protected sense branch joins its net at its join pad only,
        # so its member vias and sense pads never anchor a region.
        if via.net_id != net_id or getattr(via, 'sense', ''):
            continue
        touches_zone = any(via_connects_layer(via, zl) for zl in zone_layers)
        if not touches_zone:
            continue
        if min_x <= via.x <= max_x and min_y <= via.y <= max_y:
            key = (round(via.x, POSITION_DECIMALS), round(via.y, POSITION_DECIMALS))
            if key not in seen_anchors:
                seen_anchors.add(key)
                anchor_points.append((via.x, via.y))
                anchor_grid_points.append(coord.to_grid(via.x, via.y))

    # Add pads of our net on any zone layer
    for pad in pcb_data.pads_by_net.get(net_id, []):
        if getattr(pad, 'sense', ''):
            continue    # #1279 (see the vias above)
        # #1046: the shared token expansion, so an F&B.Cu pad is seen.
        touches_zone = any(zl in _expand_pad_layers(pad.layers, [zl])
                           for zl in zone_layers)
        if not touches_zone:
            continue
        if min_x <= pad.global_x <= max_x and min_y <= pad.global_y <= max_y:
            key = (round(pad.global_x, POSITION_DECIMALS), round(pad.global_y, POSITION_DECIMALS))
            if key not in seen_anchors:
                seen_anchors.add(key)
                anchor_points.append((pad.global_x, pad.global_y))
                anchor_grid_points.append(coord.to_grid(pad.global_x, pad.global_y))

    return anchor_points, anchor_grid_points


def _collect_cross_layer_points(
    net_id: int,
    pcb_data: PCBData,
    routing_layers: List[str]
) -> List[Tuple[float, float, Set[str]]]:
    """
    Collect cross-layer connection points (vias and through-hole pads) for connectivity analysis.

    Args:
        net_id: Net ID of the plane
        pcb_data: PCB data with vias and pads
        routing_layers: All copper layers for routing

    Returns:
        List of (x, y, connected_layers) tuples
    """
    def get_via_connected_layers(via) -> Set[str]:
        """Get all layers a via connects to -- by its TYPE (found reviewing
        #1268): every routing layer for a through via whatever pair it carries,
        the run between the ends of a typed blind/micro via (not just its two
        ends)."""
        from geometry_utils import via_copper_layers
        return set(via_copper_layers(via, routing_layers))

    cross_layer_points: List[Tuple[float, float, Set[str]]] = []

    # #1279: a protected sense branch's member vias and sense pads never carry
    # the plane from one layer to another (they join the net at the join pad).
    for via in pcb_data.vias:
        if via.net_id == net_id and not getattr(via, 'sense', ''):
            cross_layer_points.append((via.x, via.y, get_via_connected_layers(via)))

    for pad in pcb_data.pads_by_net.get(net_id, []):
        if getattr(pad, 'sense', ''):
            continue
        # #1046: the shared token expansion, so an F&B.Cu pad is seen.
        _pl = _expand_pad_layers(pad.layers, routing_layers)
        if len(_pl) > 1:  # Through-hole pad (spans more than one copper layer)
            cross_layer_points.append((pad.global_x, pad.global_y, set(_pl)))

    return cross_layer_points


def _zone_interior_cells(
    net_id: int,
    layer: str,
    pcb_data: PCBData,
    coord: GridCoord,
    bounds_grid: Tuple[int, int, int, int],
) -> Optional[Set[Tuple[int, int]]]:
    """Grid cells whose centers lie inside ANY of this net's zone OUTLINES on
    `layer` (scanline rasterization, O(rows x edges) per polygon).

    The connectivity flood used to traverse every unblocked cell in the zone
    BOUNDS -- including empty space with no copper at all -- so a plane split
    into multiple outline islands (castor_pollux +3.3V: 3 outlines sharing
    In2.Cu with +3.3VA) graded as ONE region and the repair never bridged it
    (#217/#189 false 'fully connected'). Zone-layer traversal must stay
    inside the net's own outlines; same-net tracks crossing the gaps remain
    traversable via net_segment_cells.

    Returns None when the net has no zone polygons on the layer (caller keeps
    the legacy unrestricted flood -- e.g. zones not present in pcb_data).
    """
    polys = [z.polygon for z in (getattr(pcb_data, 'zones', None) or [])
             if z.net_id == net_id and z.layer == layer
             and getattr(z, 'polygon', None) and len(z.polygon) >= 3]
    if not polys:
        return None
    min_gx, max_gx, min_gy, max_gy = bounds_grid
    inside: Set[Tuple[int, int]] = set()
    for poly in polys:
        for gy in range(min_gy, max_gy + 1):
            _, y = coord.to_float(0, gy)
            xs = []
            n = len(poly)
            for i in range(n):
                x1, y1 = poly[i]
                x2, y2 = poly[(i + 1) % n]
                if (y1 <= y < y2) or (y2 <= y < y1):
                    xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
            xs.sort()
            for k in range(0, len(xs) - 1, 2):
                gx_lo, _ = coord.to_grid(xs[k], y)
                gx_hi, _ = coord.to_grid(xs[k + 1], y)
                for gx in range(max(gx_lo, min_gx), min(gx_hi, max_gx) + 1):
                    inside.add((gx, gy))
    return inside


def _build_layer_blocked_set(
    layer: str,
    net_id: int,
    pcb_data: PCBData,
    coord: GridCoord,
    layer_clearance: float
) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
    """
    Build blocked set and net segment cells for a single layer.

    Args:
        layer: Layer name to build blocked set for
        net_id: Net ID of the plane (excluded from blocking)
        pcb_data: PCB data
        coord: Grid coordinate converter
        layer_clearance: Clearance for zone fill

    Returns:
        Tuple of (blocked_cells, net_segment_cells)
    """
    blocked: Set[Tuple[int, int]] = set()

    # Block cells for other nets' vias
    for via in pcb_data.vias:
        if via.net_id == net_id:
            continue
        via_block_radius = max(1, coord.to_grid_dist(via.size / 2 + layer_clearance))
        gx, gy = coord.to_grid(via.x, via.y)
        for dx in range(-via_block_radius, via_block_radius + 1):
            for dy in range(-via_block_radius, via_block_radius + 1):
                if dx * dx + dy * dy <= via_block_radius * via_block_radius:
                    blocked.add((gx + dx, gy + dy))

    # Block cells for other nets' segments on this layer
    for seg in pcb_data.segments:
        if seg.net_id == net_id:
            continue
        if seg.layer != layer:
            continue
        seg_block_radius = max(1, coord.to_grid_dist(seg.width / 2 + layer_clearance))
        _block_segment_cells(blocked, seg, coord, seg_block_radius)

    # Block cells for other nets' pads that touch this layer
    for pad_net_id, pads in pcb_data.pads_by_net.items():
        if pad_net_id == net_id:
            continue
        for pad in pads:
            if layer not in pad.layers and '*.Cu' not in pad.layers:
                continue
            _block_pad_cells(blocked, pad, coord, layer_clearance)

    # Mark cells along same-net segments as connected
    net_segment_cells: Set[Tuple[int, int]] = set()
    for seg in pcb_data.segments:
        if seg.net_id != net_id:
            continue
        if seg.layer != layer:
            continue
        _add_segment_cells(net_segment_cells, seg, coord)

    return blocked, net_segment_cells


def _point_in_copperpour_keepout(pcb_data, x: float, y: float,
                                 plane_layer: str) -> bool:
    """Is (x,y) inside a (copperpour not_allowed) rule area on `plane_layer`?

    Even-odd over outline + holes, the same rule ZoneFillModel stamps with.
    """
    from check_connected import point_in_polygon
    for ko in (getattr(pcb_data.board_info, 'keepouts', None) or []):
        if ko.get('copper_pour_allowed', True):
            continue
        kls = ko.get('layers') or set()
        if kls and plane_layer not in kls and '*.Cu' not in kls and \
                not (plane_layer in ('F.Cu', 'B.Cu') and
                     ({'F&B.Cu', 'F&B'} & kls)):
            continue
        outline = ko.get('polygon') or []
        if len(outline) < 3 or not point_in_polygon(x, y, outline):
            continue
        inside = True
        for hole in (ko.get('holes') or []):
            if len(hole) >= 3 and point_in_polygon(x, y, hole):
                inside = not inside
        if inside:
            return True
    return False


def _net_has_pourable_anchor(pcb_data, net_id: int, plane_layer: str) -> bool:
    """Can the pour on `plane_layer` reach ANY same-net anchor? (#499)

    KiCad's island removal only runs when at least one fill island is anchored.
    With nothing anchored it keeps EVERY island rather than deleting the whole
    fill -- verified against KiCad 10 on a kbic65-geometry board: with a GND pad
    F.Cu fills as 1 island (4 unanchored strips deleted), with the pad removed
    the same board fills as 5 (none deleted).

    kbic65 is exactly that case: GND has 3 pads and 0 vias, and ALL THREE sit
    inside the board's copperpour keep-out band (y 35.7-67.5), so no island can
    ever touch an anchor. All 482 of its islands survive and 199 are DRC-flagged
    isolated_copper -- while we assumed mode 0 had deleted them, so plane repair
    skipped them and the post-write kicad-oracle inherited 483 links to weld one
    at a time (the board's 6905s chain).

    An anchor inside a copperpour keep-out anchors NOTHING: no copper is poured
    there to touch it.
    """
    # #803: this answer is COPPER-DEPENDENT -- it tallies pcb_data.vias and
    # pcb_data.segments below -- and the comment further down says so outright
    # ("the ordinary mid-chain state of an inner plane BEFORE its stitching vias
    # exist"). It was cached with NO invalidation at all, so the first answer,
    # computed before that copper existed, was frozen for the rest of the run.
    # Token it on copper content, exactly like _tap_spatial_index and
    # _net_conn_graph: counts alone are not enough because the stub-debris trim
    # and rip/restore both REMOVE copper, so a count can return to a cached
    # value with different content.
    segs, vias = pcb_data.segments, pcb_data.vias
    token = (len(segs), len(vias), id(segs), id(vias),
             sum(map(id, segs)), sum(map(id, vias)))
    cache = getattr(pcb_data, '_pourable_anchor_cache', None)
    if cache is None or cache[0] != token:
        cache = (token, {})
        try:
            pcb_data._pourable_anchor_cache = cache
        except Exception:
            pass
    cache = cache[1]
    key = (net_id, plane_layer)
    if key in cache:
        return cache[key]

    # Count anchors on this layer, and how many are POURABLE (outside every
    # copperpour keep-out). The distinction matters: a net with NO anchors at
    # all on this layer is the ordinary mid-chain state of an inner plane
    # before its stitching vias exist, and must keep the existing behaviour --
    # flipping it would enable orphan joining across the corpus (measured: 24
    # of 176 net/layer pairs, on boards with no keep-outs at all) and ship the
    # copper clutter the mode-0 policy exists to avoid. Only a net whose
    # anchors ALL sit inside a keep-out is the kbic65 case.
    total = pourable = 0

    def _tally(x, y):
        nonlocal total, pourable
        total += 1
        if not _point_in_copperpour_keepout(pcb_data, x, y, plane_layer):
            pourable += 1

    for v in getattr(pcb_data, 'vias', []) or []:
        if v.net_id == net_id:
            _tally(v.x, v.y)
    for pad in (pcb_data.pads_by_net.get(net_id, []) or []):
        lay = pad.layers or []
        if pad.drill > 0 or plane_layer in lay or '*.Cu' in lay:
            _tally(pad.global_x, pad.global_y)
    for sg in getattr(pcb_data, 'segments', []) or []:
        if sg.net_id == net_id and sg.layer == plane_layer:
            _tally(sg.start_x, sg.start_y)

    # "Has a pourable anchor" is True when there is nothing to judge (total 0),
    # so callers fall back to the existing mode-0 policy in that case.
    found = pourable > 0 or total == 0
    cache[key] = found
    return found


def _island_kept_by_filler(pcb_data, net_id: int, plane_layer: str, patch,
                           coord, analysis_grid_step: float) -> bool:
    """Would KiCad's filler KEEP the fill at this modeled orphan patch? (#350)

    island_removal_mode deletes only ISOLATED fragments -- a fragment touching
    even one same-net pad/via/track is kept (and then DRC-flagged against the
    rest of the net). The sweep's real-world catch (#217 castor +3.3VA, a
    mode-0 zone!) is exactly that class: the anchor exists physically but its
    cells are blocked in the coarse model, so the flood never seeds and the
    patch LOOKS bare. So: a patch with a same-net item on or near it is
    joinable under ANY mode; only a truly bare patch follows the zone's
    removal mode (mode 0, the KiCad default, deletes it -- joining would ship
    copper to fill that will never be poured; mode 1 keeps it; mode 2 keeps
    it at or above island_area_min). The owning zone is the highest-priority
    own-net zone containing the patch; a patch outside every parsed outline
    keeps the old always-join behavior.
    """
    from check_connected import point_in_polygon

    # Same-net item on/near the patch => not an isolated island, always kept.
    # Anchors sit in cells the model BLOCKS (that is why the flood never saw
    # them), so probe a 2-cell neighborhood around each item, not membership.
    def _near_patch(x, y) -> bool:
        cgx, cgy = coord.to_grid(x, y)
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                if (cgx + dx, cgy + dy) in patch:
                    return True
        return False

    for v in pcb_data.vias:
        if v.net_id == net_id and _near_patch(v.x, v.y):
            return True
    for p in pcb_data.pads_by_net.get(net_id, []):
        if (p.drill > 0 or plane_layer in (p.layers or [])
                or '*.Cu' in (p.layers or [])) and _near_patch(p.global_x, p.global_y):
            return True
    for s in pcb_data.segments:
        if s.net_id == net_id and s.layer == plane_layer and (
                _near_patch(s.start_x, s.start_y) or _near_patch(s.end_x, s.end_y)):
            return True

    # Owner lookup samples SEVERAL spread cells, not one arbitrary cell
    # (#612): raster patches include cells rounded onto the zone outline,
    # where point_in_polygon returns False -- an unlucky single sample then
    # found no owner and defaulted to "keep", promoting filler-erased
    # islands to joinable regions. The median-of-sorted cells are interior.
    _cells = sorted(patch)
    _samples = {_cells[len(_cells) // 2], _cells[len(_cells) // 4],
                _cells[(3 * len(_cells)) // 4], _cells[0], _cells[-1]}
    owner = None
    for (sgx, sgy) in _samples:
        x, y = coord.to_float(sgx, sgy)
        for z in (getattr(pcb_data, 'zones', []) or []):
            if z.net_id == net_id and z.layer == plane_layer \
                    and getattr(z, 'polygon', None) \
                    and point_in_polygon(x, y, z.polygon):
                if owner is None or getattr(z, 'priority', 0) > getattr(owner, 'priority', 0):
                    owner = z
        if owner is not None:
            break
    if owner is None:
        return True
    mode = getattr(owner, 'island_removal_mode', 0)
    if mode == 1:
        return True
    if mode == 2:
        patch_area = len(patch) * analysis_grid_step * analysis_grid_step
        return patch_area >= getattr(owner, 'island_area_min', 0.0)
    # mode 0 deletes truly isolated islands -- but ONLY when the net has an
    # island to keep. KiCad's removal is relative to the net's anchored fill;
    # with NO reachable anchor it keeps every island instead of erasing the
    # whole pour (#499, verified on KiCad 10). Assuming deletion there hides
    # real disconnected copper from plane repair.
    if not _net_has_pourable_anchor(pcb_data, net_id, plane_layer):
        return True
    return False  # mode 0: the filler deletes truly isolated islands


def _regions_from_fill_models(net_id, pcb_data, coord, plane_layer,
                              zone_layers, models_by_layer, anchor_points,
                              zone_bounds, analysis_grid_step):
    """Regions from the cached ZoneFillModel components (#479): fill-fidelity
    islands, unioned through same-net copper (segments on zone layers, vias,
    plated THT barrels), with anchors grouped by island and pad-less orphan
    islands kept above the same area bar as the raster path. Returns
    (region_anchors, region_cells) or None to fall back to the raster floods.
    Perf: models are already cached (the _comp_at gate builds them); the
    coarse region-cell sets come from one vectorized label gather per model.
    """
    from kicad_parser import pad_is_plated_through
    plane_models = models_by_layer.get(plane_layer) or []
    if not plane_models:
        return None

    min_x, min_y, max_x, max_y = zone_bounds
    min_gx, min_gy = coord.to_grid(min_x, min_y)
    max_gx, max_gy = coord.to_grid(max_x, max_y)

    def _comp_key_at(layer, x, y, size=0.7):
        for m in models_by_layer.get(layer, []):
            c = m.query_component(x, y, size=size)
            if c is not None and c > 0:
                return (id(m), c)
        return None

    gxs = np.arange(min_gx, max_gx + 1)
    gys = np.arange(min_gy, max_gy + 1)
    if gxs.size == 0 or gys.size == 0:
        return None

    def _gather_cells(models, colocated=None):
        """Coarse-grid cells per fill component: one vectorized gather of
        each model's label array at the analysis-grid cell centres.

        `colocated`, when given, also collects (key_a, key_b) pairs for
        components that share a coarse cell: on ONE net and ONE layer that is
        one conductor split across two fills, so the caller unions them.
        Storing the first key per cell (union is transitive) instead of a set
        per cell costs ~60MB less on a board-wide pour, for the same answer.
        Coarse sampling can only MISS an overlap -- the over-split direction
        this module already prefers -- never invent one. Off for the #612
        raster-fallback sweep, which only needs the cell map.
        """
        out: Dict[tuple, Set[Tuple[int, int]]] = {}
        first_key_by_cell: Dict[Tuple[int, int], tuple] = {}
        for m in models:
            ix = ((gxs * coord.grid_step - m.x0) / m.cell).astype(np.int64)
            iy = ((gys * coord.grid_step - m.y0) / m.cell).astype(np.int64)
            ok_x = (ix >= 0) & (ix < m.nx)
            ok_y = (iy >= 0) & (iy < m.ny)
            lab = np.zeros((gxs.size, gys.size), dtype=m.labels.dtype)
            sel_x = np.where(ok_x)[0]
            sel_y = np.where(ok_y)[0]
            if sel_x.size == 0 or sel_y.size == 0:
                continue
            lab[np.ix_(sel_x, sel_y)] = m.labels[ix[sel_x][:, None], iy[sel_y]]
            nz = np.nonzero(lab)
            for ii, jj in zip(nz[0].tolist(), nz[1].tolist()):
                _key = (id(m), int(lab[ii, jj]))
                _cell = (int(gxs[ii]), int(gys[jj]))
                out.setdefault(_key, set()).add(_cell)
                if colocated is not None:
                    _prev = first_key_by_cell.setdefault(_cell, _key)
                    if _prev != _key:
                        colocated.append((_prev, _key))
        return out

    # Coarse-grid cells per plane-layer fill component. Regions/join seeds
    # are built from THESE only; other poured layers are gathered later for
    # the #611 report-only orphan scan.
    colocated_pairs: List[Tuple[tuple, tuple]] = []
    cells_by_comp = _gather_cells(plane_models, colocated_pairs)

    if not cells_by_comp:
        return None

    # Union islands through same-net copper. #513 item 8: the old per-segment
    # test (both endpoints on fill) could never credit a MULTI-segment join
    # strap -- its middle endpoints sit in the gap on no fill -- so a rerun on
    # an already-repaired plane re-detected the same regions and laid the
    # same straps again, every time (peaksat +154 segments per pass;
    # din41612 even re-introduced a fixed pinch). Build point-connectivity
    # CHAINS over the net's segments (all layers -- a strap may jog through a
    # non-zone layer) with vias joining layers at their position, then union
    # every island any single chain touches.
    uf = UnionFind()
    _pt_uf = UnionFind()

    # CO-LOCATED islands are ONE piece of copper. A ZoneFillModel is built per
    # ZONE and labels that zone's fill in isolation, but KiCad merges the fills
    # of same-net zones on the same layer into a single pour -- so a patch pour
    # dropped inside a board-wide pour yields two island keys over the very same
    # copper, and nothing below ever unions them (the segment-chain and barrel
    # passes both credit one key per layer). The join loop then sees a split
    # that does not exist: it picks the pair at distance ~0, the A* answers with
    # a zero-length or 0.1mm "strap", and the pair is burned as UNVERIFIED.
    # Measured on neo6502 GND (27 sub-mm priority-16962 patch pours inside the
    # board-wide F.Cu pour): 42 model regions where the fill-aware grader counts
    # 13 components. Two models predicting fill at the SAME point means copper
    # exists there in both fills, which on one net and one layer is one
    # conductor -- so union them. Coarse sampling can only MISS an overlap
    # (the over-split direction this module already prefers), never invent one.
    # KEPT (with the material-predicate seeding below, deliberately as a PAIR).
    # Both answer "what counts as one region": this unions two fills that
    # predict copper at the same point on one net and one layer, and the
    # `validity`/`_on_material` predicates gate a join seed on being ON that
    # region. They were developed and tuned together; reverting one half
    # leaves the predicate judging a more-fragmented region view than it was
    # measured against -- a combination that existed in neither branch.
    _colo_uf = UnionFind()          # co-located unions ONLY, for the log line
    for _ka, _kb in colocated_pairs:
        uf.union(_ka, _kb)
        _colo_uf.union(_ka, _kb)
    n_islands = len({_colo_uf.find(_ck) for _ck in cells_by_comp})

    def _pk(layer, x, y):
        return (layer, round(x, 3), round(y, 3))

    _net_segs = [s for s in pcb_data.segments
                 if s.net_id == net_id and not getattr(s, 'graphic', False)]
    _chain_layers = {s.layer for s in _net_segs} | set(zone_layers)
    for s in _net_segs:
        _pt_uf.union(_pk(s.layer, s.start_x, s.start_y),
                     _pk(s.layer, s.end_x, s.end_y))
    for v in pcb_data.vias:
        if v.net_id != net_id:
            continue
        _ks = [_pk(l, v.x, v.y) for l in _chain_layers]
        for _k2 in _ks[1:]:
            _pt_uf.union(_ks[0], _k2)
    _islands_by_chain: Dict[tuple, Set[tuple]] = {}
    for s in _net_segs:
        if s.layer not in zone_layers:
            continue  # island-touch tests only make sense on zone layers
        _chain = _pt_uf.find(_pk(s.layer, s.start_x, s.start_y))
        for (ex, ey) in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
            k = _comp_key_at(s.layer, ex, ey, size=s.width)
            if k is not None:
                _islands_by_chain.setdefault(_chain, set()).add(k)
    for _ik in _islands_by_chain.values():
        _il = sorted(_ik)
        for _k2 in _il[1:]:
            uf.union(_il[0], _k2)
    _th_pts = [(v.x, v.y) for v in pcb_data.vias if v.net_id == net_id]
    for p in pcb_data.pads_by_net.get(net_id, []):
        if pad_is_plated_through(p):
            _th_pts.append((p.global_x, p.global_y))
    for (tx, ty) in _th_pts:
        touched = []
        for layer in zone_layers:
            k = _comp_key_at(layer, tx, ty)
            if k is not None:
                touched.append(k)
        for i in range(1, len(touched)):
            uf.union(touched[0], touched[i])

    # Group anchors by island; anchors on no island stay singleton regions
    # (an off-fill pad the join pass must still reach). NEAR-EXACT query
    # (size 0.15, not the 0.7 gate halo): a wide halo credits an anchor
    # sitting ON one island to a NEIGHBOR island whose fill lies within
    # reach, and the poisoned point set then makes the closest-pair scan
    # find phantom sub-mm "gaps" inside a single island -- quickfeather's
    # joins routed 0.28mm straps that started and ended on the same island
    # (correctly rejected by endpoint verification, so the region never
    # got its real join).
    groups: Dict[tuple, Dict] = {}
    singletons = []
    for (ax, ay) in anchor_points:
        k = None
        for layer in ([plane_layer] + [l for l in zone_layers
                                       if l != plane_layer]):
            k = _comp_key_at(layer, ax, ay, size=0.15)
            if k is not None:
                break
        if k is None:
            singletons.append((ax, ay))
            continue
        root = uf.find(k)
        groups.setdefault(root, {'anchors': [], 'cells': set()})
        groups[root]['anchors'].append((ax, ay))
    # Attach coarse cells to their group (plane layer only, as before).
    for ck, cset in cells_by_comp.items():
        root = uf.find(ck)
        if root in groups:
            groups[root]['cells'] |= cset

    region_anchors: List[List[Tuple[float, float]]] = []
    region_cells: List[Set[Tuple[int, int]]] = []
    # Per-region fill-island keys ((id(model), component)) so the join's
    # endpoint verification can test landings against the MODEL itself --
    # the coarse 0.5mm cell gather starves thin-but-real islands of cells,
    # and a legitimate strap onto real fill then failed the material test
    # (quickfeather U6.29's island joins died UNVERIFIED for exactly this).
    region_islands: List[Set[tuple]] = []
    islands_by_root: Dict[tuple, Set[tuple]] = {}
    for ck in cells_by_comp:
        islands_by_root.setdefault(uf.find(ck), set()).add(ck)
    for root, g in groups.items():
        region_anchors.append(g['anchors'])
        region_cells.append(g['cells'])
        region_islands.append(islands_by_root.get(root, set()))
    for (ax, ay) in singletons:
        region_anchors.append([(ax, ay)])
        region_cells.append({coord.to_grid(ax, ay)})
        region_islands.append(set())

    # Orphan policy follows the ZONE's island-removal mode: mode 0 (the
    # KiCad default, and what route_planes writes) DELETES pad-less islands
    # on refill, so joining them only rescues copper KiCad would drop --
    # pure clutter (duodyne: 23 orphan joins for islands that would never
    # survive). Mode 1 keeps islands; mode 2 keeps those above
    # island_area_min -- join orphans only then, above the bar.
    _zones = [z for z in (getattr(pcb_data, 'zones', None) or [])
              if z.net_id == net_id and z.layer == plane_layer]
    _modes = {getattr(z, 'island_removal_mode', 0) or 0 for z in _zones} or {0}
    # ...but mode 0 only DELETES when the net has an island worth keeping.
    # KiCad's removal is relative to the anchored fill; with no reachable
    # anchor it keeps EVERY island rather than erasing the pour (#499,
    # verified on KiCad 10). kbic65 is that case -- GND's only 3 pads sit
    # inside the copperpour keep-out band, so all 482 of its islands survive
    # and 199 are DRC-flagged isolated_copper, while we skipped every one as
    # "the filler will delete it" and left them to the post-write oracle.
    # #609: decide PER ISLAND with the same filler-aware test the raster path
    # uses, instead of a blanket mode-0 skip. The old gate was
    # `if _modes != {0} or _unanchored:` -- under the KiCad-DEFAULT mode 0
    # (which is also what route_planes writes) it appended NOTHING, so every
    # pad-less island vanished from the region list with no area bar and no
    # per-island judgement. `len(region_anchors) < 2` then printed "Zone is
    # fully connected" over a plane the model had just found split: a signal
    # net routed across a pour islands it, and the pass whose job is to find
    # exactly that reported the zone whole and exited satisfied.
    #
    # _island_kept_by_filler answers the real question -- would KiCad KEEP this
    # fill? An island with any same-net pad/via/track on or near it is not
    # isolated, so the filler keeps it under ANY mode (the #217 castor +3.3VA
    # class, itself a mode-0 zone) and it must be joined. Only a TRULY bare
    # island follows the zone's removal mode, which preserves the duodyne
    # finding that joining islands the filler deletes is pure clutter.
    _amin = max([getattr(z, 'island_area_min', 0.0) or 0.0
                 for z in _zones] + [0.0])
    orphan_min_mm2 = max(25.0, _amin)
    anchored_roots = set(groups.keys())
    min_patch_cells = max(100, int(orphan_min_mm2
                                   / (analysis_grid_step * analysis_grid_step)))
    orphan_cells: Dict[tuple, Set[Tuple[int, int]]] = {}
    for ck, cset in cells_by_comp.items():
        root = uf.find(ck)
        if root in anchored_roots:
            continue
        orphan_cells.setdefault(root, set())
        orphan_cells[root] |= cset
    # Islands the filler will DELETE are still skipped -- but they are counted
    # and reported, because "the filler will erase this" is not the same claim
    # as "the zone is whole", and the caller was making the second one.
    dropped_cells = 0
    dropped_islands = 0
    # #611: KEPT islands that are real KiCad missing-connections but not
    # join-eligible from THIS analysis -- below the join area bar, or on a
    # non-primary poured layer (joins seed from plane_layer geometry only).
    # KiCad keeps them on refill and flags 'Missing connection between
    # items'; they must at least be REPORTED. Report-only: never appended to
    # the region list, so routed copper is unchanged.
    _cell_mm2 = analysis_grid_step * analysis_grid_step
    kept_unjoined = 0
    kept_unjoined_mm2 = 0.0
    kept_layers: Set[str] = set()
    kept_details: List[Tuple[str, float, float, float]] = []  # (layer, mm2, x, y)

    def _kept_note(layer, cset):
        cx = sum(c[0] for c in cset) / len(cset) * analysis_grid_step
        cy = sum(c[1] for c in cset) / len(cset) * analysis_grid_step
        kept_details.append((layer, len(cset) * _cell_mm2,
                             round(cx, 1), round(cy, 1)))
    # A kept island is a DRC item at any size, but sub-mm^2 patches are model
    # quantization noise -- floor the report at 1 mm^2.
    kept_floor_cells = max(4, int(round(1.0 / _cell_mm2)))

    def _connected_through_a_via(layer, cset):
        """#611 false-alarm guard (the #217 blocked-anchor class): a same-net
        via ON/NEAR this island that also lands on ANCHORED fill of another
        poured layer means the island is genuinely connected through the
        stack -- the union gate just missed it because the model blocks cells
        at the barrel. Suppress the split report for it."""
        for v in pcb_data.vias:
            if v.net_id != net_id:
                continue
            cgx, cgy = coord.to_grid(v.x, v.y)
            if not any((cgx + dx, cgy + dy) in cset
                       for dx in range(-2, 3) for dy in range(-2, 3)):
                continue
            for l2 in zone_layers:
                if l2 == layer:
                    continue
                k2 = _comp_key_at(l2, v.x, v.y)
                if k2 is not None and uf.find(k2) in anchored_roots:
                    return True
        return False

    for root, cset in orphan_cells.items():
        if len(cset) < min_patch_cells:
            # Below the JOIN bar. A bare sliver is noise (the filler deletes
            # it silently, as KiCad itself does), but a KEPT one is a real
            # missing connection KiCad will flag forever -- make it a REGION
            # so the join runs (#611 follow-up). The area bar exists to stop
            # clutter joins for copper the filler ERASES (duodyne); that
            # argument does not apply to kept islands, and the join here is
            # cheaper and more exact than leaving it to the post-write
            # kicad-cli oracle (a last resort).
            if (len(cset) >= kept_floor_cells
                    and _island_kept_by_filler(pcb_data, net_id, plane_layer,
                                               cset, coord, analysis_grid_step)
                    and not _connected_through_a_via(plane_layer, cset)):
                region_anchors.append([])
                region_cells.append(cset)
                region_islands.append(islands_by_root.get(root, set()))
            continue
        if _island_kept_by_filler(pcb_data, net_id, plane_layer, cset,
                                  coord, analysis_grid_step):
            region_anchors.append([])
            region_cells.append(cset)
            region_islands.append(islands_by_root.get(root, set()))
        else:
            dropped_islands += 1
            dropped_cells += len(cset)

    # #611: the scan above only sees plane_layer's fill. On a multi-layer
    # plane the repair pass makes ONE call with plane_layer = the first
    # poured layer, so a pad-less island cut off on any OTHER poured layer
    # was structurally invisible -- no region, no tally -- and the caller
    # printed "Zone is fully connected" while KiCad flagged the missing link
    # (the #611 5-layer GND). Scan the remaining layers' models too.
    # REPORT-ONLY: kept islands go into the kept_unjoined tally, and
    # filler-deleted ones above the area bar into the dropped tally.
    _judged_roots = set(orphan_cells.keys())
    # #611 audit gap 4: an ANCHORED region whose fill lives entirely on
    # non-primary layers (groups[root]['cells'] empty -- e.g. an SMD-pad
    # island on another poured layer when pad repair is off) gets no join
    # seeds and no model-island verification from THIS call, and a non-via
    # seed is stamped on the PRIMARY layer, so its strap lands on the wrong
    # layer's copper. Flag its layer(s) for the per-layer follow-up join,
    # which analyses with that layer primary and joins it correctly.
    followup_layers: Set[str] = set()
    _off_primary: Dict[tuple, Dict[str, Set[Tuple[int, int]]]] = {}
    for _layer in sorted(set(zone_layers) - {plane_layer}):
        for ck, cset in _gather_cells(
                models_by_layer.get(_layer) or []).items():
            root = uf.find(ck)
            if root in _judged_roots:
                continue     # already judged via its plane_layer fragment
            if root in anchored_roots:
                if not groups.get(root, {}).get('cells'):
                    followup_layers.add(_layer)
                continue     # connected (or an anchored region handled above)
            _lay = _off_primary.setdefault(root, {})
            _lay.setdefault(_layer, set()).update(cset)

    _all_net_zones = [z for z in (getattr(pcb_data, 'zones', None) or [])
                      if z.net_id == net_id]

    def _drop_bar_cells(layers_involved):
        # #611 audit gap 8: the dropped-island area bar follows the involved
        # LAYERS' zones' island_area_min, not the primary layer's.
        amin = 0.0
        for z in _all_net_zones:
            if z.layer in layers_involved:
                amin = max(amin, getattr(z, 'island_area_min', 0.0) or 0.0)
        return max(100, int(max(25.0, amin) / _cell_mm2))

    for root, bylayer in _off_primary.items():
        total_cells = sum(len(c) for c in bylayer.values())
        if total_cells < kept_floor_cells:
            continue
        kept = any(_island_kept_by_filler(pcb_data, net_id, l, c, coord,
                                          analysis_grid_step)
                   and not _connected_through_a_via(l, c)
                   for l, c in bylayer.items())
        if kept:
            kept_unjoined += 1
            kept_unjoined_mm2 += total_cells * _cell_mm2
            kept_layers.update(bylayer.keys())
            for l, c in bylayer.items():
                _kept_note(l, c)
        elif total_cells >= _drop_bar_cells(bylayer.keys()):
            dropped_islands += 1
            dropped_cells += total_cells

    # dropped = islands the FILLER will erase. Carried out (not just skipped)
    # so the caller can say what actually happened instead of "fully
    # connected" -- see the #609 note above. kept_report = kept-but-unjoined
    # islands (#611), same reason.
    dropped = (dropped_islands, dropped_cells * _cell_mm2)
    # Layers may include follow-up-only entries (anchored regions with no
    # primary cells, audit gap 4) beyond the kept-island count -- the repair
    # loop keys its per-layer follow-up joins off this tuple's layer list.
    kept_report = (kept_unjoined, kept_unjoined_mm2,
                   tuple(sorted(kept_layers | followup_layers)),
                   tuple(kept_details[:8]))
    if len(region_anchors) < 2:
        return ([region_anchors[0] if region_anchors else []],
                [region_cells[0] if region_cells else set()],
                [region_islands[0] if region_islands else set()],
                dropped, kept_report)
    # Report the island count AFTER the co-located union -- the raw
    # len(cells_by_comp) counts one key per (zone model, label), so overlapping
    # same-net zones inflate it next to a region count that already merged them.
    _colo = len(cells_by_comp) - n_islands
    _colo_note = f", {_colo} co-located key(s) fused" if _colo > 0 else ""
    print(f"  Region discovery from fill model: {len(region_anchors)} "
          f"region(s) ({n_islands} fill island(s){_colo_note}, "
          f"{len(singletons)} off-fill anchor(s), "
          f"{sum(1 for a in region_anchors if not a)} orphan island(s))")
    return region_anchors, region_cells, region_islands, dropped, kept_report


def find_disconnected_zone_regions(
    net_id: int,
    plane_layer: str,
    zone_bounds: Tuple[float, float, float, float],  # min_x, min_y, max_x, max_y
    pcb_data: PCBData,
    config: GridRouteConfig,
    zone_clearance: float = 0.2,
    analysis_grid_step: float = 0.5,  # Coarser grid for faster analysis
    routing_layers: Optional[List[str]] = None,  # All copper layers to check for cross-layer connectivity
    zone_layers: Optional[Set[str]] = None,  # Layers that have zones for this net (allow flood fill)
    debug: bool = False,  # If True, return debug paths showing connectivity
    zone_clearances: Optional[Dict[str, float]] = None  # Per-layer zone clearances (layer -> clearance)
) -> Tuple[List[List[Tuple[float, float]]], List[Set[Tuple[int, int]]], List[Tuple[List[Tuple[float, float]], str]]]:
    """
    Find disconnected regions within a zone using flood fill on a grid.

    Checks connectivity across copper layers - regions are considered connected if
    they can reach each other through vias, through-hole pads, or segments.

    On layers WITH zones: flood fill through unblocked copper
    On layers WITHOUT zones: only traverse along same-net segments

    Args:
        net_id: Net ID of the plane
        plane_layer: Layer of the plane (e.g., 'B.Cu')
        zone_bounds: (min_x, min_y, max_x, max_y) of the zone area
        pcb_data: PCB data with vias, segments, pads
        config: Routing configuration
        zone_clearance: Default clearance for zone fill around obstacles
        analysis_grid_step: Grid step for connectivity analysis (coarser = faster)
        routing_layers: All copper layers to check for cross-layer connectivity
        zone_layers: Layers that have zones for this net (if None, only plane_layer)
        debug: If True, return debug paths showing how regions are connected
        zone_clearances: Per-layer zone clearances (layer -> clearance). Falls back to zone_clearance if not specified.

    Returns:
        Tuple of:
        - List of anchor point lists (vias/pads positions) per region
        - List of grid cell sets per region (for finding closest points)
        - List of (path, layer) tuples showing connectivity paths (if debug=True, else empty)
    """
    # #609: cleared per call -- this is a function attribute and one run
    # analyses many (net, layer) pairs, so a previous zone's dropped-island
    # tally must never be read as this one's. #611: same for the
    # kept-but-unjoined tally (islands KiCad KEEPS -- below the join bar or
    # on a non-primary poured layer). #612: the raster fallback sets both
    # too (its own per-layer orphan sweep), at a coarser 25mm^2 floor.
    find_disconnected_zone_regions._last_dropped = (0, 0.0)
    find_disconnected_zone_regions._last_kept_unjoined = (0, 0.0, (), ())

    # Use a coarser grid for connectivity analysis (much faster)
    coord = GridCoord(analysis_grid_step)
    min_x, min_y, max_x, max_y = zone_bounds

    # Convert bounds to grid
    min_gx, min_gy = coord.to_grid(min_x, min_y)
    max_gx, max_gy = coord.to_grid(max_x, max_y)

    # If no routing layers specified, just use the plane layer (legacy behavior)
    if routing_layers is None:
        routing_layers = [plane_layer]

    # If no zone layers specified, only the plane_layer has a zone
    if zone_layers is None:
        zone_layers = {plane_layer}

    # Fill-COMPONENT gate (#region-joiner upgrade): the coarse analysis grid
    # cannot represent a sub-cell pour pinch, so the floods below POURED
    # THROUGH it and falsely merged a pinched island's anchors into the main
    # region -- no join was ever attempted for exactly the islands that need
    # one (ottercast N4/R5 GND balls). When the validator-parity fill model
    # is available, a flood step on a zone layer may only enter fill cells
    # of the SAME component it started on (own segment cells stay exempt --
    # tracks are real copper regardless of fill).
    try:
        from plane_fill_model import get_fill_models
        _models_by_layer = get_fill_models(pcb_data, net_id)
    except Exception:
        _models_by_layer = {}

    def _comp_at(_layer, _x, _y, _size=0.0):
        for _m in _models_by_layer.get(_layer, []):
            _c = _m.query_component(_x, _y, size=_size)
            if _c is not None and _c > 0:
                return (id(_m), _c)
        return None

    def _make_thick(blocked_set, inside_set):
        """#479 conservative thickness: a fill cell CONDUCTS connectivity
        only when some fully-filled 2x2 block contains it, so a single-cell
        neck -- which KiCad's real pour may not even fill (duodyne: 15
        island pairs the coarse raster merged and KiCad separates) -- can
        never merge two islands. The model over-splits rather than
        over-merges: a real split always gets a join planned, and an
        unnecessary extra strap is harmless same-net copper. Net SEGMENT
        cells stay exempt in the callers -- tracks are exact copper and
        legitimately conduct at any width."""
        cache: Dict[Tuple[int, int], bool] = {}

        def _fill(c):
            return (c not in blocked_set
                    and (inside_set is None or c in inside_set))

        def _thick(c):
            v = cache.get(c)
            if v is None:
                cx, cy = c
                v = any(
                    _fill((cx + ox, cy + oy))
                    and _fill((cx + ox + 1, cy + oy))
                    and _fill((cx + ox, cy + oy + 1))
                    and _fill((cx + ox + 1, cy + oy + 1))
                    for ox in (0, -1) for oy in (0, -1))
                cache[c] = v
            return v
        return _thick

    # Collect anchor points using helper function
    anchor_points, anchor_grid_points = _collect_anchor_points(
        net_id, zone_bounds, pcb_data, coord, zone_layers, routing_layers
    )

    if len(anchor_points) < 2:
        # Not enough anchors to have disconnected regions
        return [anchor_points], [set(anchor_grid_points)], [], None

    # Fill-model-based discovery (#479 duodyne over-joining): the coarse
    # 0.5mm raster floods below over-split badly relative to the real pour
    # (duodyne: 45 raster regions vs KiCad's 19 surviving islands; the join
    # pass then stitched copper the pour already provides). When the
    # validator-parity fill models are available -- ALREADY built and cached
    # for the _comp_at gate, so this costs no extra model build -- derive
    # regions directly from their components at fill fidelity (~0.05mm)
    # instead of flooding the raster. Region CELLS stay on the coarse
    # analysis grid (vectorized label gather, no giant Python sets), so the
    # joiner's seed machinery is unchanged. The raster floods remain the
    # fallback when no model built (and for debug path tracing).
    if _models_by_layer.get(plane_layer) and not debug:
        _res = _regions_from_fill_models(
            net_id, pcb_data, coord, plane_layer, zone_layers,
            _models_by_layer, anchor_points, zone_bounds,
            analysis_grid_step)
        if _res is not None:
            # #609/#611: stash what the FILLER will erase (dropped) and what
            # it KEEPS but this pass cannot join (kept_unjoined) so the
            # caller reports the split instead of "fully connected".
            # Attributes, not extra return values: this function's 4-tuple
            # is consumed positionally.
            find_disconnected_zone_regions._last_dropped = _res[3]
            find_disconnected_zone_regions._last_kept_unjoined = _res[4]
            return _res[0], _res[1], [], _res[2]

    # Collect cross-layer connection points using helper function
    cross_layer_points = _collect_cross_layer_points(net_id, pcb_data, routing_layers)

    # Build map from grid position to cross-layer point index
    grid_to_crosslayer: Dict[Tuple[int, int], List[int]] = {}
    for i, (x, y, layers) in enumerate(cross_layer_points):
        gp = coord.to_grid(x, y)
        if gp not in grid_to_crosslayer:
            grid_to_crosslayer[gp] = []
        grid_to_crosslayer[gp].append(i)

    # Union-find for cross-layer points
    cl_uf = UnionFind()

    # Union-find for anchors (will merge based on cross-layer connectivity)
    anchor_uf = UnionFind()

    # Debug paths: list of (path_points, layer_name) showing connectivity
    debug_paths: List[Tuple[List[Tuple[float, float]], str]] = []

    # First pass: connect cross-layer points that are at the same location
    # (e.g., a via and a pad at the same spot)
    for gp, indices in grid_to_crosslayer.items():
        for i in range(1, len(indices)):
            cl_uf.union(indices[0], indices[i])

    # Connect cross-layer points via same-net segments (segments directly connect points)
    for seg in pcb_data.segments:
        if seg.net_id != net_id:
            continue
        # Find cross-layer points at segment endpoints
        start_gp = coord.to_grid(seg.start_x, seg.start_y)
        end_gp = coord.to_grid(seg.end_x, seg.end_y)
        start_cls = grid_to_crosslayer.get(start_gp, [])
        end_cls = grid_to_crosslayer.get(end_gp, [])
        # Union any cross-layer points at start with any at end (if segment is on their layer)
        for si in start_cls:
            if seg.layer in cross_layer_points[si][2]:
                for ei in end_cls:
                    if seg.layer in cross_layer_points[ei][2]:
                        cl_uf.union(si, ei)

    # For each layer, do flood fill to find connectivity through the plane
    # Cache the blocked set and segment cells for plane_layer to reuse later
    blocked_plane: Optional[Set[Tuple[int, int]]] = None
    net_plane_segment_cells: Optional[Set[Tuple[int, int]]] = None
    inside_plane: Optional[Set[Tuple[int, int]]] = None

    bounds_grid = (min_gx, max_gx, min_gy, max_gy)
    for layer in routing_layers:
        # Get layer-specific clearance (fall back to default zone_clearance)
        layer_clearance = zone_clearance
        if zone_clearances and layer in zone_clearances:
            layer_clearance = zone_clearances[layer]

        # Build blocked set and net segment cells using helper function
        blocked, net_segment_cells = _build_layer_blocked_set(
            layer, net_id, pcb_data, coord, layer_clearance
        )
        # Zone copper only exists inside this net's own outlines (#217).
        inside_zone = (_zone_interior_cells(net_id, layer, pcb_data, coord,
                                            bounds_grid)
                       if layer in zone_layers else None)
        _thick_layer = _make_thick(blocked, inside_zone)

        # Cache plane_layer data for reuse in anchor flood fill
        if layer == plane_layer:
            blocked_plane = blocked
            net_plane_segment_cells = net_segment_cells
            inside_plane = inside_zone

        # Find cross-layer points on this layer
        layer_cls: List[int] = []
        for i, (x, y, layers) in enumerate(cross_layer_points):
            if layer in layers:
                layer_cls.append(i)

        if not layer_cls:
            continue

        # Map grid position to cross-layer indices on this layer
        layer_grid_to_cl: Dict[Tuple[int, int], List[int]] = {}
        for i in layer_cls:
            x, y, _ = cross_layer_points[i]
            gp = coord.to_grid(x, y)
            if gp not in layer_grid_to_cl:
                layer_grid_to_cl[gp] = []
            layer_grid_to_cl[gp].append(i)

        # Flood fill from each cross-layer point to find which ones connect on this layer
        layer_visited: Set[Tuple[int, int]] = set()
        # Track parent pointers for path reconstruction (only if debug)
        layer_parent: Dict[Tuple[int, int], Tuple[int, int]] = {} if debug else {}

        for start_cl_idx in layer_cls:
            x, y, _ = cross_layer_points[start_cl_idx]
            start_gx, start_gy = coord.to_grid(x, y)
            _start_comp = (_comp_at(layer, x, y, _size=0.7)
                           if layer in zone_layers else None)

            if (start_gx, start_gy) in layer_visited:
                # Already visited by a previous flood fill - that flood fill
                # already unioned this point with any reachable cross-layer points.
                continue

            # Flood fill
            queue = deque([(start_gx, start_gy)])
            layer_visited.add((start_gx, start_gy))
            if debug:
                layer_parent[(start_gx, start_gy)] = (start_gx, start_gy)  # Self-parent for start

            while queue:
                gx, gy = queue.popleft()

                # Check if we reached other cross-layer points
                if (gx, gy) in layer_grid_to_cl:
                    for cl_idx in layer_grid_to_cl[(gx, gy)]:
                        # Before union, check if this connects previously disconnected components
                        if debug and cl_uf.find(start_cl_idx) != cl_uf.find(cl_idx):
                            # Reconstruct path from start to this point
                            path_points = []
                            curr = (gx, gy)
                            while curr != layer_parent.get(curr, curr) or curr == (start_gx, start_gy):
                                path_points.append(coord.to_float(curr[0], curr[1]))
                                parent = layer_parent.get(curr)
                                if parent is None or parent == curr:
                                    break
                                curr = parent
                            path_points.reverse()
                            if len(path_points) > 1:
                                debug_paths.append((path_points, layer))
                        cl_uf.union(start_cl_idx, cl_idx)

                # Expand to neighbors: 4-connected through zone copper, plus
                # diagonal steps ALONG the net's own segment cells -- segment
                # rasterization is a Bresenham line, so a 45-degree repair
                # route is a diagonal cell chain a 4-connected flood cannot
                # walk. The previous repair invocation's region-connection
                # routes were therefore invisible to the next invocation's
                # model, which re-routed the SAME connections onto identical
                # coordinates (castor_pollux: 293 stacked duplicate GND
                # segments). A diagonal into own-copper cells is physically
                # real copper continuity, never a corner-cut through a gap.
                for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0),
                               (1, 1), (1, -1), (-1, 1), (-1, -1)]:
                    nx, ny = gx + dx, gy + dy
                    if dx != 0 and dy != 0 and (nx, ny) not in net_segment_cells:
                        continue
                    if (nx, ny) in layer_visited:
                        continue
                    if nx < min_gx or nx > max_gx or ny < min_gy or ny > max_gy:
                        continue
                    if layer in zone_layers:
                        # Layer has a zone: flood through unblocked cells INSIDE
                        # this net's own zone outlines (zone copper), or through
                        # same-net segments anywhere. Unrestricted bounds-wide
                        # flooding unioned separate outline islands through
                        # copper-free space (#217 castor_pollux +3.3V).
                        if ((nx, ny) in blocked
                                or (inside_zone is not None
                                    and (nx, ny) not in inside_zone)):
                            if (nx, ny) not in net_segment_cells:
                                continue
                        elif ((nx, ny) not in net_segment_cells
                              and not _thick_layer((nx, ny))):
                            # Conservative thickness (#479): single-cell necks
                            # do not conduct -- see _make_thick.
                            continue
                        elif (_start_comp is not None
                              and (nx, ny) not in net_segment_cells):
                            # Component gate: fill continuity only within the
                            # start's fill component (the pinch the coarse
                            # grid can't see).
                            _fx, _fy = coord.to_float(nx, ny)
                            if _comp_at(layer, _fx, _fy) != _start_comp:
                                continue
                    else:
                        # Layer has no zone: only traverse along same-net segments
                        if (nx, ny) not in net_segment_cells:
                            continue
                    layer_visited.add((nx, ny))
                    if debug:
                        layer_parent[(nx, ny)] = (gx, gy)
                    queue.append((nx, ny))

    # Now map anchor connectivity based on cross-layer point connectivity
    # Build map from anchor grid position to anchor indices
    grid_to_anchors: Dict[Tuple[int, int], List[int]] = {}
    for i, gp in enumerate(anchor_grid_points):
        if gp not in grid_to_anchors:
            grid_to_anchors[gp] = []
        grid_to_anchors[gp].append(i)

    # For each anchor, find which cross-layer point(s) it corresponds to
    anchor_to_cl: Dict[int, int] = {}
    for i, gp in enumerate(anchor_grid_points):
        if gp in grid_to_crosslayer:
            # Anchor is at a cross-layer point position
            anchor_to_cl[i] = grid_to_crosslayer[gp][0]

    # Union anchors that share the same cross-layer component
    for i in range(len(anchor_points)):
        for j in range(i + 1, len(anchor_points)):
            cl_i = anchor_to_cl.get(i)
            cl_j = anchor_to_cl.get(j)
            if cl_i is not None and cl_j is not None:
                if cl_uf.find(cl_i) == cl_uf.find(cl_j):
                    anchor_uf.union(i, j)

    # Flood fill on plane layer to connect anchors not at cross-layer points
    # (in case there are SMD pads or other anchors that aren't vias)
    # Use cached blocked_plane and net_plane_segment_cells from the layer loop above
    assert blocked_plane is not None, "plane_layer should have been processed in the loop"
    _thick_plane = _make_thick(blocked_plane, inside_plane)
    assert net_plane_segment_cells is not None, "plane_layer should have been processed in the loop"
    plane_visited: Set[Tuple[int, int]] = set()
    # Per-flood fill cells, keyed by the starting anchor index: these ARE the
    # region's modeled fill on the plane layer, and the join uses them as
    # pseudo-anchor material (castor +3.3VA: the region's only real anchor
    # sat 20mm from where its island nearly touches the neighbour).
    flood_cells_by_start: Dict[int, Set[Tuple[int, int]]] = {}
    for start_anchor_idx in range(len(anchor_points)):
        start_gx, start_gy = anchor_grid_points[start_anchor_idx]
        _ax, _ay = anchor_points[start_anchor_idx]
        _a_start_comp = (_comp_at(plane_layer, _ax, _ay, _size=0.7)
                         if plane_layer in zone_layers else None)

        if (start_gx, start_gy) in plane_visited:
            # Already visited by a previous flood fill - skip this anchor.
            # The flood fill that visited this cell already handled union
            # with any reachable anchors.
            continue

        queue = deque([(start_gx, start_gy)])
        plane_visited.add((start_gx, start_gy))
        this_flood: Set[Tuple[int, int]] = {(start_gx, start_gy)}
        flood_cells_by_start[start_anchor_idx] = this_flood

        while queue:
            gx, gy = queue.popleft()
            this_flood.add((gx, gy))

            if (gx, gy) in grid_to_anchors:
                for anchor_idx in grid_to_anchors[(gx, gy)]:
                    anchor_uf.union(start_anchor_idx, anchor_idx)

            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0),
                           (1, 1), (1, -1), (-1, 1), (-1, -1)]:
                nx, ny = gx + dx, gy + dy
                # Diagonals only along own segment copper (Bresenham chains),
                # same as the cross-layer flood above.
                if dx != 0 and dy != 0 and (nx, ny) not in net_plane_segment_cells:
                    continue
                if (nx, ny) in plane_visited:
                    continue
                if nx < min_gx or nx > max_gx or ny < min_gy or ny > max_gy:
                    continue
                # Same inside-own-outline gate as the cross-layer flood (#217).
                if ((nx, ny) in blocked_plane
                        or (inside_plane is not None
                            and (nx, ny) not in inside_plane)):
                    if (nx, ny) not in net_plane_segment_cells:
                        continue
                elif ((nx, ny) not in net_plane_segment_cells
                      and not _thick_plane((nx, ny))):
                    # Conservative thickness (#479): see _make_thick.
                    continue
                elif (_a_start_comp is not None
                      and (nx, ny) not in net_plane_segment_cells):
                    _fx, _fy = coord.to_float(nx, ny)
                    if _comp_at(plane_layer, _fx, _fy) != _a_start_comp:
                        continue
                plane_visited.add((nx, ny))
                queue.append((nx, ny))

    # Anchor-less fill islands (#217 castor +3.3VA): a bare patch of modeled
    # fill with no via/pad/track anywhere on it never seeds a flood, so it
    # stayed invisible to region detection -- yet KiCad fills it and its DRC
    # connectivity flags it against the rest of the net. Sweep the leftover
    # inside-outline unblocked cells into anchor-less regions (cells only,
    # walked with the same gates as the anchor flood); the join's validated
    # fill-cell pseudo-anchors give them connectable points. Tiny slivers
    # (<1mm^2 at the analysis grid) are model noise, not real islands.
    orphan_patches: List[Set[Tuple[int, int]]] = []
    _cell_mm2 = analysis_grid_step * analysis_grid_step
    # High bar: >=25mm^2. The raster's fill is approximate (thermal spokes,
    # coarse carves) and a low bar manufactured DOZENS of phantom 0-anchor
    # regions on zone-heavy boards -- 75 join edges of copper spam on the
    # kit board. Small REAL islands are the kicad-oracle recheck's job (it
    # sees the authoritative fill).
    min_patch_cells = max(100, int(25.0 / _cell_mm2))
    _drop612_n, _drop612_mm2 = 0, 0.0
    if inside_plane is not None:
        for start in inside_plane:
            if start in plane_visited or start in blocked_plane:
                continue
            patch: Set[Tuple[int, int]] = {start}
            plane_visited.add(start)
            queue = deque([start])
            while queue:
                gx, gy = queue.popleft()
                for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                    nx, ny = gx + dx, gy + dy
                    if (nx, ny) in plane_visited:
                        continue
                    if nx < min_gx or nx > max_gx or ny < min_gy or ny > max_gy:
                        continue
                    if (nx, ny) in blocked_plane or (nx, ny) not in inside_plane:
                        continue
                    plane_visited.add((nx, ny))
                    patch.add((nx, ny))
                    queue.append((nx, ny))
            if len(patch) < min_patch_cells:
                continue
            if _island_kept_by_filler(pcb_data, net_id, plane_layer, patch,
                                      coord, analysis_grid_step):
                orphan_patches.append(patch)
            else:
                # #612: filler-erased islands were silently skipped on this
                # path (the fill-model path counts them since #609), so the
                # caller printed "fully connected" over an erased-copper
                # split whenever the raster fallback ran.
                _drop612_n += 1
                _drop612_mm2 += len(patch) * _cell_mm2

    # #612: the sweep above covers plane_layer only -- the raster fallback
    # had the whole #611 blind spot. Re-derive blocked/inside per OTHER
    # poured layer (no fill models on this path), mark copper reachable
    # from the net's vias/THT barrels/on-layer pads, and sweep the leftovers
    # into orphan patches: KEPT ones land in the #611 kept tally (so
    # repair_planes runs its per-layer follow-up joins here too), bare ones
    # in the dropped tally. Anchored-but-split islands on non-primary
    # layers remain coarser on this path than on the fill-model path.
    _kept612_n, _kept612_mm2 = 0, 0.0
    _kept612_layers: Set[str] = set()
    _kept612_details: List[Tuple[str, float, float, float]] = []
    for _olayer in sorted(set(zone_layers) - {plane_layer}):
        _oclr = (zone_clearances or {}).get(_olayer, zone_clearance)
        _oblocked, _oseg = _build_layer_blocked_set(
            _olayer, net_id, pcb_data, coord, _oclr)
        _oinside = _zone_interior_cells(net_id, _olayer, pcb_data, coord,
                                        bounds_grid)
        if not _oinside:
            continue
        _ovis: Set[Tuple[int, int]] = set()
        _oseeds: List[Tuple[int, int]] = []
        for (_vx, _vy, _vlayers) in cross_layer_points:
            if _olayer in _vlayers:
                _oseeds.append(coord.to_grid(_vx, _vy))
        for _p in pcb_data.pads_by_net.get(net_id, []):
            if _olayer in (_p.layers or []) or '*.Cu' in (_p.layers or []):
                _oseeds.append(coord.to_grid(_p.global_x, _p.global_y))
        for _s0 in _oseeds:
            if _s0 in _ovis:
                continue
            _ovis.add(_s0)
            _q = deque([_s0])
            while _q:
                _gx, _gy = _q.popleft()
                for _dx, _dy in ((0, 1), (0, -1), (1, 0), (-1, 0),
                                 (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    _n = (_gx + _dx, _gy + _dy)
                    if _n in _ovis:
                        continue
                    if not (min_gx <= _n[0] <= max_gx
                            and min_gy <= _n[1] <= max_gy):
                        continue
                    if _dx != 0 and _dy != 0 and _n not in _oseg:
                        continue
                    if (_n in _oblocked or _n not in _oinside) \
                            and _n not in _oseg:
                        continue
                    _ovis.add(_n)
                    _q.append(_n)
        for _start in _oinside:
            if _start in _ovis or _start in _oblocked:
                continue
            _patch = {_start}
            _ovis.add(_start)
            _q = deque([_start])
            while _q:
                _gx, _gy = _q.popleft()
                for _dx, _dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    _n = (_gx + _dx, _gy + _dy)
                    if _n in _ovis or _n in _oblocked or _n not in _oinside:
                        continue
                    if not (min_gx <= _n[0] <= max_gx
                            and min_gy <= _n[1] <= max_gy):
                        continue
                    _ovis.add(_n)
                    _patch.add(_n)
                    _q.append(_n)
            if len(_patch) < min_patch_cells:
                continue   # raster noise floor stays high, unlike the
                           # fill-model path's 1mm^2 kept floor
            if _island_kept_by_filler(pcb_data, net_id, _olayer, _patch,
                                      coord, analysis_grid_step):
                _kept612_n += 1
                _amm2 = len(_patch) * _cell_mm2
                _kept612_mm2 += _amm2
                _kept612_layers.add(_olayer)
                _kept612_details.append((
                    _olayer, _amm2,
                    round(sum(c[0] for c in _patch) / len(_patch)
                          * analysis_grid_step, 1),
                    round(sum(c[1] for c in _patch) / len(_patch)
                          * analysis_grid_step, 1)))
            else:
                _drop612_n += 1
                _drop612_mm2 += len(_patch) * _cell_mm2
    find_disconnected_zone_regions._last_dropped = (_drop612_n, _drop612_mm2)
    if _kept612_n:
        find_disconnected_zone_regions._last_kept_unjoined = (
            _kept612_n, _kept612_mm2, tuple(sorted(_kept612_layers)),
            tuple(_kept612_details[:8]))

    # Group anchors by their root
    groups: Dict[int, List[int]] = {}
    for i in range(len(anchor_points)):
        root = anchor_uf.find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(i)

    # Build result lists
    region_anchors: List[List[Tuple[float, float]]] = []
    region_cells: List[Set[Tuple[int, int]]] = []

    for root, indices in groups.items():
        anchors = [anchor_points[i] for i in indices]
        # The region's modeled FILL cells: union of its member anchors' plane
        # floods (previously just the anchor grid points, which starved the
        # join of pseudo-anchor material).
        cells = set(anchor_grid_points[i] for i in indices)
        for i in indices:
            cells |= flood_cells_by_start.get(i, set())
        region_anchors.append(anchors)
        region_cells.append(cells)

    # Anchor-less islands become regions with cells only; the join seeds
    # them purely from validated fill-cell pseudo-anchors.
    # Largest few only: each extra region is an MST edge someone must route.
    orphan_patches.sort(key=len, reverse=True)
    for patch in orphan_patches[:4]:
        region_anchors.append([])
        region_cells.append(patch)

    # Raster path: no model island keys (endpoint verification falls back
    # to cells/anchors).
    return region_anchors, region_cells, debug_paths, None


def _add_segment_cells(
    cells: Set[Tuple[int, int]],
    seg: Segment,
    coord: GridCoord
):
    """Add grid cells along a segment (no expansion, just the segment path)."""
    gx1, gy1 = coord.to_grid(seg.start_x, seg.start_y)
    gx2, gy2 = coord.to_grid(seg.end_x, seg.end_y)

    for gx, gy in walk_line(gx1, gy1, gx2, gy2):
        cells.add((gx, gy))


def _block_segment_cells(
    blocked: Set[Tuple[int, int]],
    seg: Segment,
    coord: GridCoord,
    block_radius: int
):
    """Block grid cells along a segment with given radius."""
    gx1, gy1 = coord.to_grid(seg.start_x, seg.start_y)
    gx2, gy2 = coord.to_grid(seg.end_x, seg.end_y)
    radius_sq = block_radius * block_radius

    for gx, gy in walk_line(gx1, gy1, gx2, gy2):
        for ex in range(-block_radius, block_radius + 1):
            for ey in range(-block_radius, block_radius + 1):
                if ex * ex + ey * ey <= radius_sq:
                    blocked.add((gx + ex, gy + ey))


def _block_pad_cells(
    blocked: Set[Tuple[int, int]],
    pad: Pad,
    coord: GridCoord,
    clearance: float
):
    """Block grid cells for a pad with clearance (honors pad rotation)."""
    half_w, half_h = pad_rect_halfspan(pad, clearance)

    min_gx, _ = coord.to_grid(pad.global_x - half_w, 0)
    max_gx, _ = coord.to_grid(pad.global_x + half_w, 0)
    _, min_gy = coord.to_grid(0, pad.global_y - half_h)
    _, max_gy = coord.to_grid(0, pad.global_y + half_h)

    rotated = bool(getattr(pad, 'rect_rotation', 0.0))
    for gx in range(min_gx, max_gx + 1):
        for gy in range(min_gy, max_gy + 1):
            if rotated:
                bx, by = coord.to_float(gx, gy)
                if not point_in_pad_rect(bx, by, pad, clearance):
                    continue
            blocked.add((gx, gy))


def _interior_cells(cells):
    """Cells eroded by one analysis cell: the flood model approximates the
    fill at coarse resolution, so interior cells are far likelier to carry
    real copper -- a pseudo-anchor on a boundary cell can land where the
    actual fill was carved away, emitting a join that connects to nothing.
    Erosion ladder: 8-neighbor interior, else 4-neighbor (thin strip
    islands at a coarse grid have no 8-interior at all), else nothing (the
    join falls back to plain anchors)."""
    full = []
    ortho = []
    for (gx, gy) in cells:
        ok4 = all((gx + dx, gy + dy) in cells
                  for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        if not ok4:
            continue
        ortho.append((gx, gy))
        if all((gx + dx, gy + dy) in cells
               for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            full.append((gx, gy))
    return full or ortho


def _interior_points(cells, coord, cache=None):
    """INTERIOR region fill cells as float points (before subsampling).

    Pure function of `cells`. `_interior_cells` erosion + `to_float` is the
    expensive part (~90 ms on a 40k-cell GND pour) and it is recomputed for the
    SAME region on every region-join edge that touches it (#351). `cache` (a dict
    the caller scopes to one route_disconnected_regions call, so its keys stay
    live and it is GC'd afterwards) memoizes the result per cells-set identity.
    The value keeps a reference to `cells`, so its id() cannot be recycled while
    cached -- guarding the id()-key reuse footgun."""
    if cache is not None:
        hit = cache.get(id(cells))
        if hit is not None and hit[0] is cells:
            return hit[1]
    pts = [coord.to_float(gx, gy) for gx, gy in _interior_cells(cells)]
    if cache is not None:
        cache[id(cells)] = (cells, pts)
    return pts


def _subsample_cell_points(cells, coord, max_pts: int = 400, interior_cache=None):
    """INTERIOR region fill cells as float points, subsampled. Always returns a
    FRESH list (never the cached interior) so callers may sort/extend it freely."""
    pts = _interior_points(cells, coord, interior_cache)
    if len(pts) > max_pts:
        stride = len(pts) // max_pts + 1
        return pts[::stride]
    return list(pts)


def _npth_holes(pcb_data):
    """(x, y, drill) of every no-copper hole on the board, cached on pcb_data.
    Net-tied NPTH mounting holes (#328) are included: no copper ring means the
    NPTH-to-track floor applies whatever net the hole claims."""
    holes = getattr(pcb_data, '_npth_holes_cache_390', None)
    if holes is None:
        from obstacle_map import _pad_has_copper
        from kicad_parser import pad_drill_circles
        holes = []
        for pads in pcb_data.pads_by_net.values():
            for p in pads:
                if p.drill > 0 and not _pad_has_copper(p):
                    holes.extend(pad_drill_circles(p))
        pcb_data._npth_holes_cache_390 = holes
    return holes


def npth_floor_ok(x, y, pcb_data, track_half: float, config=None) -> bool:
    """False when track copper of half-width `track_half` centered at (x, y)
    would violate the NPTH-to-track fab floor of a no-copper drill (#390).

    Route seed/anchor points are stamped source/target cells, which OVERRIDE
    the obstacle map's (correct) NPTH drill keep-out -- so every fill-derived
    seed must respect the floor itself. The fill-validity margin ladder must
    never relax below this: zone fill lawfully sits closer to an NPTH than
    track copper may (crkbd GNDR strap seeded 0.15 from the rEXSW1 hole edge).

    #617: the floor is raised to the BOARD's own `min_hole_clearance` when it
    declares one above the 0.20 fab value (`resolve_hole_clearance`, raise-only
    and cached per board path). `config` is optional -- the read is driven by
    ``pcb_data.source_path``, so seed callers with no config in hand still get
    the board's value; passing one only adds the explicit override."""
    floor = max(defaults.NPTH_TO_TRACK_CLEARANCE,
                resolve_hole_clearance(pcb_data, config)) + track_half
    for hx, hy, hdia in _npth_holes(pcb_data):
        if math.hypot(x - hx, y - hy) < hdia / 2.0 + floor:
            return False
    return True


def _get_prc_pad_grid(pcb_data):
    """Wave 41A: Cached 4mm spatial grid over all pads in `pcb_data.pads_by_net`.

    Each pad is stamped across every grid cell covering its exact conservative
    geometry bbox (rotated copper extent, drill capsule / offset hole, and any
    custom/trapezoid copper polygons), so callers query by clearance margin alone
    with zero max-pad-size bloat. Validated structurally via Rust
    `fast_pads_by_net_geom_digest`, and reused O(1) inside `_pin_pfm_copper_grid`.
    Returns `(pad_grid, max_plocal, all_pad_nids)`.
    """
    from plane_fill_model import _PFM_GRID_CELL
    pbn = getattr(pcb_data, 'pads_by_net', None) or {}
    if not pbn:
        return {}, 0.0, frozenset()
    _pd = getattr(pcb_data, '__dict__', None)
    _pin = _pd.get('_pfm_digest_pin') if _pd is not None else None
    _pbn_sig = (
        id(pbn), len(pbn),
        getattr(pcb_data, '_copper_epoch', 0),
        _pd.get('_copper_trust_gen') if _pd is not None else None,
    )
    if _pin is not None and len(_pin) >= 3 and _pin[2] is not None and _pin[2][0] == _pbn_sig:
        return _pin[2][1]
    try:
        import grid_router as _gr_mod
        _fpd = (
            getattr(_gr_mod, 'fast_pads_by_net_geom_digest', None)
            if getattr(_gr_mod, 'PADS_DIGEST_V2', False)
            else None
        )
    except Exception:
        _fpd = None
    _dig = _fpd(pbn) if _fpd is not None else None
    if _dig is not None and _pd is not None:
        _cached = _pd.get('_prc_pad_grid_cache')
        if _cached is not None and _cached[0] == _dig:
            if _pin is not None and len(_pin) >= 3:
                _pin[2] = (_pbn_sig, _cached[1])
            return _cached[1]
    from kicad_parser import pad_copper_polygons as _pcp, pad_drill_capsule as _pdc
    inv = 1.0 / _PFM_GRID_CELL
    _floor = math.floor
    pad_grid = {}
    max_plocal = 0.0
    all_pad_nids = set(pbn.keys())
    idx = 0
    for pnid, pads in pbn.items():
        for p in pads:
            _p_nid = getattr(p, 'net_id', pnid)
            all_pad_nids.add(_p_nid)
            px = p.global_x
            py = p.global_y
            cext = math.hypot(p.size_x, p.size_y) * 0.5
            bx0 = px - cext
            bx1 = px + cext
            by0 = py - cext
            by1 = py + cext
            if p.drill and p.drill > 0:
                dp1, dp2, dr = _pdc(p)
                if dr > 0:
                    dx0 = min(dp1[0], dp2[0]) - dr
                    dx1 = max(dp1[0], dp2[0]) + dr
                    dy0 = min(dp1[1], dp2[1]) - dr
                    dy1 = max(dp1[1], dp2[1]) + dr
                    if dx0 < bx0:
                        bx0 = dx0
                    if dx1 > bx1:
                        bx1 = dx1
                    if dy0 < by0:
                        by0 = dy0
                    if dy1 > by1:
                        by1 = dy1
            polys = _pcp(p)
            if polys:
                for poly in polys:
                    for vx, vy in poly:
                        if vx < bx0:
                            bx0 = vx
                        if vx > bx1:
                            bx1 = vx
                        if vy < by0:
                            by0 = vy
                        if vy > by1:
                            by1 = vy
            ploc = getattr(p, 'local_clearance', 0.0) or 0.0
            if ploc > max_plocal:
                max_plocal = ploc
            rec = (idx, p, pnid, p.net_id)
            idx += 1
            for cx in range(_floor(bx0 * inv), _floor(bx1 * inv) + 1):
                for cy in range(_floor(by0 * inv), _floor(by1 * inv) + 1):
                    pad_grid.setdefault((cx, cy), []).append(rec)
    res = (pad_grid, max_plocal, frozenset(all_pad_nids))
    if _dig is not None and _pd is not None:
        try:
            _pd['_prc_pad_grid_cache'] = (_dig, res)
        except Exception:
            pass
        if _pin is not None and len(_pin) >= 3:
            _pin[2] = (_pbn_sig, res)
    return res


def _real_fill_point(pt, net_id, pcb_data, zone_polys, plane_layer,
                     margin: float, npth_track_half: float = 0.0) -> bool:
    """True when a disc of radius `margin` around pt provably sits in REAL
    zone fill: fully inside one outline and at least `margin` clear of every
    foreign copper item on the plane layer (the coarse flood model blurs the
    fill's clearance carving; joins attached to modeled-but-absent fill ship
    floating vias -- kicad-cli 'Via | Zone unconnected').

    `npth_track_half` is the half-width of the track that will terminate at
    an accepted point: the NPTH-to-track fab floor is enforced at that width
    and is NOT subject to the caller's margin relaxation (#390)."""
    if not npth_floor_ok(pt[0], pt[1], pcb_data, npth_track_half):
        return False
    from check_connected import point_in_polygon
    # A point inside a FOREIGN zone outline on this layer may be copper owned
    # by that pour. Priority-exact (#350): KiCad gives overlap to the HIGHER
    # priority zone, so reject only when the foreign zone outranks (or ties)
    # every own-net zone containing the point -- an own island zone poured at
    # higher priority than a board-wide foreign pour legitimately owns its
    # copper and must not be starved of pseudo-anchors. Equal priority stays
    # conservative: KiCad calls equal-priority different-net overlap
    # undefined/DRC-flagged, so we keep the old rejection there.
    _own_priority = None  # lazy: only computed when a foreign outline hits
    for z in (getattr(pcb_data, 'zones', []) or []):
        if z.net_id != net_id and z.layer == plane_layer \
                and getattr(z, 'polygon', None) \
                and point_in_polygon(pt[0], pt[1], z.polygon):
            if _own_priority is None:
                _own_priority = max(
                    (getattr(oz, 'priority', 0)
                     for oz in (getattr(pcb_data, 'zones', []) or [])
                     if oz.net_id == net_id and oz.layer == plane_layer
                     and getattr(oz, 'polygon', None)
                     and point_in_polygon(pt[0], pt[1], oz.polygon)),
                    default=0)
            if getattr(z, 'priority', 0) >= _own_priority:
                return False
    x, y = pt
    probes = ((x, y), (x + margin, y), (x - margin, y),
              (x, y + margin), (x, y - margin))
    if not any(all(point_in_polygon(px, py, poly) for px, py in probes)
               for poly in zone_polys):
        return False
    m2 = margin
    from check_drc import point_to_pad_distance
    # Wave 41A: Use O(1)-validated 4mm spatial grids whenever pinned or trusted;
    # for standalone unpinned single-point calls, use bbox-rejected direct loops
    # to avoid paying full-board digest validation (~0.9ms) for one point check.
    _pd = getattr(pcb_data, '__dict__', None)
    _use_grids = (
        _pd is not None and (
            _pd.get('_pfm_digest_pin') is not None
            or (bool(_pd.get('_foreign_seg_arr_trust', False))
                and _pd.get('_copper_trust_gen') is not None)
        )
    )
    if _use_grids:
        from plane_fill_model import _get_pfm_copper_grid, _PFM_GRID_CELL
        try:
            seg_grid, via_grid, max_sr, max_vr = _get_pfm_copper_grid(pcb_data)
            pad_grid, _, _ = _get_prc_pad_grid(pcb_data)
            _inv = 1.0 / _PFM_GRID_CELL
            _floor = math.floor
            _vr = m2 + max_vr
            _vx0 = _floor((x - _vr) * _inv)
            _vx1 = _floor((x + _vr) * _inv)
            _vy0 = _floor((y - _vr) * _inv)
            _vy1 = _floor((y + _vr) * _inv)
            _sr = m2 + max_sr
            _sx0 = _floor((x - _sr) * _inv)
            _sx1 = _floor((x + _sr) * _inv)
            _sy0 = _floor((y - _sr) * _inv)
            _sy1 = _floor((y + _sr) * _inv)
            _px0 = _floor((x - m2) * _inv)
            _px1 = _floor((x + m2) * _inv)
            _py0 = _floor((y - m2) * _inv)
            _py1 = _floor((y + m2) * _inv)
        except (ValueError, OverflowError):
            _use_grids = False
    if _use_grids:

        if via_grid:
            _seen_v = set() if (_vx1 > _vx0 or _vy1 > _vy0) else None
            for _cx in range(_vx0, _vx1 + 1):
                for _cy in range(_vy0, _vy1 + 1):
                    _vb = via_grid.get((_cx, _cy))
                    if not _vb:
                        continue
                    for _idx, v, _vnid, _vx, _vy, _vr0 in _vb:
                        if _vnid == net_id:
                            continue
                        if _seen_v is not None:
                            if _idx in _seen_v:
                                continue
                            _seen_v.add(_idx)
                        if math.hypot(x - _vx, y - _vy) < v.size / 2 + m2:
                            return False

        if seg_grid:
            _seen_s = set() if (_sx1 > _sx0 or _sy1 > _sy0) else None
            for _cx in range(_sx0, _sx1 + 1):
                for _cy in range(_sy0, _sy1 + 1):
                    _sb = seg_grid.get((plane_layer, _cx, _cy))
                    if not _sb:
                        continue
                    for _idx, s, _snid, _bx0, _bx1, _by0, _by1, _sr0 in _sb:
                        if _snid == net_id:
                            continue
                        if _seen_s is not None:
                            if _idx in _seen_s:
                                continue
                            _seen_s.add(_idx)
                        _rm = s.width / 2 + m2
                        _beps = max(1e-9, abs(_rm) * 1e-12)
                        if x < _bx0 - _rm - _beps or x > _bx1 + _rm + _beps or y < _by0 - _rm - _beps or y > _by1 + _rm + _beps:
                            continue
                        dx, dy = s.end_x - s.start_x, s.end_y - s.start_y
                        L2 = dx * dx + dy * dy
                        t = max(0.0, min(1.0, ((x - s.start_x) * dx + (y - s.start_y) * dy) / L2)) if L2 else 0.0
                        if math.hypot(x - (s.start_x + t * dx), y - (s.start_y + t * dy)) < _rm:
                            return False

        if pad_grid:
            _seen_p = set() if (_px1 > _px0 or _py1 > _py0) else None
            for _cx in range(_px0, _px1 + 1):
                for _cy in range(_py0, _py1 + 1):
                    _pb = pad_grid.get((_cx, _cy))
                    if not _pb:
                        continue
                    for _idx, p, _pnid, _p_net_id in _pb:
                        if _p_net_id == net_id:
                            continue
                        if _seen_p is not None:
                            if _idx in _seen_p:
                                continue
                            _seen_p.add(_idx)
                        if p.drill <= 0 and plane_layer not in p.layers and '*.Cu' not in p.layers:
                            continue
                        if point_to_pad_distance(x, y, p) < m2:
                            return False
        return True

    for v in pcb_data.vias:
        if v.net_id != net_id:
            _vr = v.size / 2 + m2
            if abs(x - v.x) < _vr and abs(y - v.y) < _vr and math.hypot(x - v.x, y - v.y) < _vr:
                return False
    for s in pcb_data.segments:
        if s.net_id == net_id or s.layer != plane_layer:
            continue
        _rm = s.width / 2 + m2
        _beps = max(1e-9, abs(_rm) * 1e-12)
        sx1, sy1, sx2, sy2 = s.start_x, s.start_y, s.end_x, s.end_y
        if sx1 <= sx2:
            if x < sx1 - _rm - _beps or x > sx2 + _rm + _beps:
                continue
        else:
            if x < sx2 - _rm - _beps or x > sx1 + _rm + _beps:
                continue
        if sy1 <= sy2:
            if y < sy1 - _rm - _beps or y > sy2 + _rm + _beps:
                continue
        else:
            if y < sy2 - _rm - _beps or y > sy1 + _rm + _beps:
                continue
        dx, dy = sx2 - sx1, sy2 - sy1
        L2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((x - sx1) * dx + (y - sy1) * dy) / L2)) if L2 else 0.0
        if math.hypot(x - (sx1 + t * dx), y - (sy1 + t * dy)) < _rm:
            return False
    for pads in pcb_data.pads_by_net.values():
        for p in pads:
            if p.net_id == net_id:
                continue
            if p.drill <= 0 and plane_layer not in p.layers and '*.Cu' not in p.layers:
                continue
            if not (getattr(p, 'polygons', None) or getattr(p, 'trapezoid_layer_specs', None)
                    or getattr(p, 'trapezoid_polygons', None)):
                _pr = (p.size_x + p.size_y) * 0.5 + m2
                if abs(x - p.global_x) >= _pr or abs(y - p.global_y) >= _pr:
                    continue
            if point_to_pad_distance(x, y, p) < m2:
                return False
    return True


def _nearest_cell_points(cells, coord, near_pt, k: int = 8,
                         validity=None, interior_cache=None):
    """The k INTERIOR region fill cells closest to near_pt, as float points.
    A deep fill cell is electrically the region (new copper starting there
    lands in the zone fill), so these serve as pseudo-anchors. `validity`
    (optional callable) filters candidates to provably-real fill points."""
    pts = _subsample_cell_points(cells, coord, max_pts=2000,
                                 interior_cache=interior_cache)
    pts = sorted(pts, key=lambda p: (p[0] - near_pt[0]) ** 2 + (p[1] - near_pt[1]) ** 2)
    if validity is None:
        return pts[:k]
    out = []
    for p in pts:
        if validity(p):
            out.append(p)
            if len(out) >= k:
                break
    return out


def find_region_connection_points(
    region_anchors: List[List[Tuple[float, float]]],
    region_cells: List[Set[Tuple[int, int]]],
    coord: GridCoord,
    interior_cache=None
) -> List[Tuple[int, int, Tuple[float, float], Tuple[float, float], float]]:
    """
    Find MST edges connecting disconnected regions using closest anchor points.

    Args:
        region_anchors: List of anchor point lists per region
        region_cells: List of grid cell sets per region (unused for now, anchors suffice)
        coord: Grid coordinate converter

    Returns:
        List of (region_i, region_j, point_i, point_j, distance) for MST edges
    """
    n_regions = len(region_anchors)
    if n_regions < 2:
        return []

    # Closest approach between regions is measured over the regions' FILL
    # CELLS (subsampled) plus their anchors -- not anchors alone. A region's
    # only anchor can sit 20mm from where its island nearly touches the
    # other region (castor +3.3VA: RV1's pad at (58.5,66.9) vs the 4mm hop
    # at (55,87) Andy bridged by hand); anchor-only selection then asks the
    # router for the long way through the dense middle and fails.
    region_pts: List[List[Tuple[float, float]]] = []
    for i in range(n_regions):
        pts = list(region_anchors[i])
        pts.extend(_subsample_cell_points(
            region_cells[i] if i < len(region_cells) else (), coord,
            interior_cache=interior_cache))
        region_pts.append(pts)

    # Per-region float coordinate arrays for the vectorized closest-approach
    # query below. Built once (not per region PAIR) so the O(n_regions^2) pass
    # reuses them.
    region_np = [np.asarray(pts, dtype=np.float64).reshape(-1, 2)
                 for pts in region_pts]

    edges: List[Tuple[float, int, int, Tuple[float, float], Tuple[float, float]]] = []

    for i in range(n_regions):
        Pi = region_np[i]
        if Pi.shape[0] == 0:
            continue
        for j in range(i + 1, n_regions):
            Pj = region_np[j]
            if Pj.shape[0] == 0:
                continue
            # Closest approach between the two point sets. The old pure-Python
            # double loop was O(N_i x N_j) per region pair (each region up to
            # ~100 anchors + 400 subsampled fill cells), the dominant cost of the
            # region-join MST on big multi-region plane nets (#351). np.argmin
            # over the row-major dist^2 matrix returns the FIRST global minimum in
            # (i-outer, j-inner) order -- bit-identical to the brute force's
            # strict-`<` first-minimum tie-break -- so the selected points, and
            # thus the routed edges, are unchanged; only the inner scan moves to C.
            dx = Pi[:, 0][:, None] - Pj[:, 0][None, :]
            dy = Pi[:, 1][:, None] - Pj[:, 1][None, :]
            flat = int((dx * dx + dy * dy).argmin())
            ii, jj = divmod(flat, Pj.shape[0])
            # Return the ORIGINAL tuple objects (not numpy scalars) so downstream
            # identity/`in` checks on the points behave exactly as before.
            best_pi = region_pts[i][ii]
            best_pj = region_pts[j][jj]
            best_dist = math.sqrt((best_pi[0] - best_pj[0]) ** 2
                                  + (best_pi[1] - best_pj[1]) ** 2)
            edges.append((best_dist, i, j, best_pi, best_pj))

    # Sort by distance and build MST using Kruskal's algorithm
    edges.sort(key=lambda e: e[0])

    mst_uf = UnionFind()
    mst_edges: List[Tuple[int, int, Tuple[float, float], Tuple[float, float], float]] = []

    for dist, i, j, pi, pj in edges:
        if not mst_uf.connected(i, j):
            mst_uf.union(i, j)
            mst_edges.append((i, j, pi, pj, dist))
            if len(mst_edges) == n_regions - 1:
                break

    return mst_edges


# How many open-space candidates are material-tested before giving up (a model
# query per probe is not free). The probe ORDER is what makes this bound safe:
# candidates are ranked most-open first and then NEAREST THE REGION'S CENTROID.
# Ranking by raw grid order instead is a trap -- the net's own copper is
# excluded from the obstacle map, so clearance saturates across most of the
# +-search_radius box and the tie-break decides everything; grid order then
# probes only the far-left columns (2.5% of the box at a 0.1mm routing grid,
# every one of them ~5mm off the region), so the search reports "no valid open
# point" while hundreds sit next to the region, and the fallback silently stops
# rescuing exactly the hemmed-in shards it exists for.
_OPEN_SPACE_VALIDITY_PROBES = 256


def find_open_space_point(
    anchors: List[Tuple[float, float]],
    base_obstacles: GridObstacleMap,
    plane_layer_idx: int,
    coord: GridCoord,
    search_radius: float = 5.0,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    validity=None
) -> Optional[Tuple[float, float]]:
    """
    Find the most open space near a region's anchors - a point with maximum clearance from obstacles.

    Args:
        anchors: List of anchor points in the region
        base_obstacles: Obstacle map to check clearance against
        plane_layer_idx: Layer index to check for obstacles
        coord: Grid coordinate converter
        search_radius: How far from anchors to search (mm)
        validity: Optional callable(x, y) -> bool the returned point must
            satisfy. WITHOUT it this function answers "where is the emptiest
            cell within search_radius of the region's centroid", which is a
            question about the OBSTACLE MAP and says nothing about the
            region's own copper -- the emptiest cell is typically a bare gap
            metres of grid away from any fill. Fed to the connection A* as an
            extra seed (see _try_route_between_regions) that point is the
            cheapest cell in the neighbourhood, so the search lands on it and
            the strap's end connects nothing (neo6502 GND: 15 joins routed
            open-space-to-open-space, one of them a 0.1mm strap between two
            regions' open points, all correctly rejected by the #479 endpoint
            verification -- which then burned each pair's whole try
            allowance). Callers that use the result as a seed MUST pass the
            same material predicate the join is verified against.

    Returns:
        (x, y) of the most open point, or None if no good point found
    """
    if not anchors:
        return None

    # Find centroid of anchors as search center
    cx = sum(a[0] for a in anchors) / len(anchors)
    cy = sum(a[1] for a in anchors) / len(anchors)

    search_radius_grid = coord.to_grid_dist(search_radius)
    center_gx, center_gy = coord.to_grid(cx, cy)

    best_clearance = 0
    best_point = None
    candidates: List[Tuple[int, int, int, int]] = []

    # Search in a grid around the centroid
    for dx in range(-search_radius_grid, search_radius_grid + 1):
        for dy in range(-search_radius_grid, search_radius_grid + 1):
            gx, gy = center_gx + dx, center_gy + dy

            # Skip cells outside the board (bounds = board area minus edge
            # clearance). Empty space beyond the outline scores maximum clearance,
            # so without this the "most open" point lands off-board, placing the
            # open-space via and its route outside the edge (issue #119).
            if bounds is not None:
                fx, fy = coord.to_float(gx, gy)
                if not (bounds[0] <= fx <= bounds[2] and bounds[1] <= fy <= bounds[3]):
                    continue

            # Skip if this cell is blocked
            if base_obstacles.is_blocked(gx, gy, plane_layer_idx):
                continue

            # Skip if via placement is blocked here
            if base_obstacles.is_via_blocked(gx, gy):
                continue

            # Calculate clearance - distance to nearest blocked cell
            clearance = _calculate_clearance(gx, gy, base_obstacles, plane_layer_idx, max_check=10)

            if validity is None:
                if clearance > best_clearance:
                    best_clearance = clearance
                    best_point = coord.to_float(gx, gy)
            elif clearance >= 2:
                # Deterministic order: most open first, then nearest the
                # region, then grid order (see _OPEN_SPACE_VALIDITY_PROBES).
                candidates.append((-clearance,
                                   (gx - center_gx) ** 2 + (gy - center_gy) ** 2,
                                   gx, gy))

    if validity is None:
        # Only return if we found a point with meaningful clearance (at least 2 grid steps)
        if best_clearance >= 2:
            return best_point
        return None

    candidates.sort()
    for _c, _d2, gx, gy in candidates[:_OPEN_SPACE_VALIDITY_PROBES]:
        fx, fy = coord.to_float(gx, gy)
        if validity(fx, fy):
            return (fx, fy)
    return None


def _calculate_clearance(
    gx: int, gy: int,
    obstacles: GridObstacleMap,
    layer_idx: int,
    max_check: int = 10
) -> int:
    """Calculate clearance from a grid cell to nearest obstacle.

    #546: walk each Chebyshev ring's PERIMETER directly. The old loop scanned
    the full (2r+1)^2 square and filtered with `abs(dx) == r or abs(dy) == r`
    -- ~1500 wasted iterations per call at max_check=10, 795M abs() calls in
    a 6-minute crkbd profile (65s, the hottest Python frame after the edge
    kernels). The result only depends on WHICH ring first contains a blocked
    cell, so perimeter order does not matter."""
    is_blocked = obstacles.is_blocked
    for r in range(1, max_check + 1):
        for dx in range(-r, r + 1):
            if is_blocked(gx + dx, gy - r, layer_idx) or \
                    is_blocked(gx + dx, gy + r, layer_idx):
                return r - 1
        for dy in range(-r + 1, r):
            if is_blocked(gx - r, gy + dy, layer_idx) or \
                    is_blocked(gx + r, gy + dy, layer_idx):
                return r - 1
    return max_check


from terminal_colors import GREEN, RED, YELLOW, RESET


def _try_route_between_regions(
    anchors_i: List[Tuple[float, float]],
    anchors_j: List[Tuple[float, float]],
    base_obstacles: GridObstacleMap,
    plane_layer_idx: int,
    routing_layers: List[str],
    config: GridRouteConfig,
    net_vias: List[Tuple[float, float]],
    max_track_width: float,
    min_track_width: float,
    max_iterations: int,
    coord: GridCoord,
    verbose: bool = False,
    router: Optional[GridRouter] = None,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    pcb_data=None,
    net_id: Optional[int] = None,
    open_ok_i=None,
    open_ok_j=None,
) -> Tuple[Optional[Tuple[List[Tuple[float, float, str]], List[Tuple[float, float]]]], float, Optional[Tuple[float, float]]]:
    """
    Try to route between two regions, attempting multiple track widths.

    Tries track widths from max to min, then falls back to open-space routing.

    Args:
        anchors_i: Anchor points in source region
        anchors_j: Anchor points in target region
        base_obstacles: Obstacle map
        plane_layer_idx: Index of the plane layer
        routing_layers: All routing layer names
        config: Routing configuration
        net_vias: Existing via positions on this net
        max_track_width: Maximum track width to try
        min_track_width: Minimum track width to try
        max_iterations: Max routing iterations
        coord: Grid coordinate converter
        verbose: Print debug info
        open_ok_i / open_ok_j: material predicates callable(x, y) -> bool for
            the two regions. The open-space fallback below seeds the A* with a
            point that is merely EMPTY, not on either region -- these gate it
            so a fallback seed can only be a point the join's endpoint
            verification would accept as that region's material. Omitted
            (None) restores the pre-fix behavior of seeding any open cell.

    Returns:
        Tuple of (route_result, track_width_used, open_space_via_if_used)
    """
    import time as _time
    _attempt_count = 0
    _total_route_time = 0.0
    _attempt_details = []
    _any_exhausted = False

    # #612 gap 6: a bare (x, y) seed that is an SMD pad of this net on some
    # OTHER layer must stamp on the PAD's layer -- _stamp puts 2-tuple
    # non-via seeds on plane_layer_idx, so a strap "joining" a cross-layer
    # region landed on copper that isn't the island's. Convert such seeds to
    # the (x, y, layer) form _stamp already understands. Fill pseudo-anchors
    # (not pads) correctly stay on the plane layer.
    _smd_lname: Dict[Tuple[float, float], str] = {}
    if pcb_data is not None and net_id is not None:
        from kicad_parser import pad_is_plated_through as _pipt612
        _plname = routing_layers[plane_layer_idx] \
            if 0 <= plane_layer_idx < len(routing_layers) else None
        for _p in pcb_data.pads_by_net.get(net_id, []):
            if _pipt612(_p) or (_p.drill or 0) > 0:
                continue
            _pls = [l for l in (_p.layers or []) if l in routing_layers]
            if _pls and _plname not in _pls:
                _smd_lname[(round(_p.global_x, 3),
                            round(_p.global_y, 3))] = _pls[0]

    def _lift(pts):
        if not _smd_lname:
            return pts
        out = []
        for pt in pts:
            if len(pt) == 2:
                _ln = _smd_lname.get((round(pt[0], 3), round(pt[1], 3)))
                if _ln is not None:
                    out.append((pt[0], pt[1], _ln))
                    continue
            out.append(pt)
        return out

    def _try_route(src, tgt, margin, iters, label, cand_width=None):
        """Helper to attempt one route and track stats."""
        nonlocal _attempt_count, _total_route_time
        _t0 = _time.time()
        result, used_iters = route_plane_connection_wide(
            _lift(src), _lift(tgt),
            plane_layer_idx=plane_layer_idx,
            routing_layers=routing_layers,
            base_obstacles=base_obstacles,
            config=config,
            net_vias=net_vias,
            track_margin=margin,
            max_iterations=iters,
            verbose=verbose,
            router=router,
            pcb_data=pcb_data,
            net_id=net_id,
            candidate_track_width=(min_track_width if cand_width is None else cand_width),
        )
        _dt = _time.time() - _t0
        _attempt_count += 1
        _total_route_time += _dt
        nonlocal _any_exhausted
        if not result and used_iters >= iters * 0.95:
            _any_exhausted = True
        _attempt_details.append(f"{label} {'OK' if result else 'fail'} {_dt:.2f}s/{used_iters}it")
        return result, used_iters

    if not anchors_i or not anchors_j:
        return None, min_track_width, None, False

    # Codex P68-H5: honor installed DRU/board track_width min/max constraints
    # AND physical track floor across the region-joining width ladder AND every
    # concrete segment layer of any routed bridge/join!
    _rj_rules = getattr(config, 'rules', None)
    _rj_preserve_mins = bool(getattr(config, '_wave86_preserve_board_mins', False))
    _rj_strict_sz = bool(getattr(config, '_wave86_strict_sizes', False))
    _rj_cu = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or routing_layers or ('F.Cu', 'B.Cu')
    )
    _rj_phys_tw, _, _, _ = _physical_fab_limits(len(_rj_cu))
    _rj_eps = 1e-9

    def _rj_layer_bounds(lyr_name):
        tw_lo = _rj_phys_tw
        tw_hi = None
        if _rj_rules is not None and (getattr(_rj_rules, 'rules', None) or getattr(_rj_rules, 'board_min', None)):
            try:
                _it = _rj_rules.item_for_net(net_id or 0, 'track', lyr_name)
                _res = _rj_rules.resolve('track_width', _it, None, lyr_name)
                _dmin = _declared_rule_min(_res, preserve_board_mins=_rj_preserve_mins)
                if _dmin is not None and _dmin > tw_lo:
                    tw_lo = float(_dmin)
                _dmax = getattr(_res, 'max', None)
                if _dmax is not None and math.isfinite(_dmax):
                    tw_hi = float(_dmax)
            except Exception:
                return None, None
        return tw_lo, tw_hi

    def _rj_route_width_legal(cand, width_mm):
        if cand is None:
            return False
        wq = round(float(width_mm), 6)
        if not (math.isfinite(wq) and wq > 0.0):
            return False
        # Inspect every layer actually used by the routed path (tuple (x, y, layer_idx_or_name))
        _used_lyrs = set()
        _pts = cand[0] if isinstance(cand, (tuple, list)) and cand else ()
        for _pt in _pts:
            if isinstance(_pt, (tuple, list)) and len(_pt) >= 3:
                _lv = _pt[2]
                if isinstance(_lv, int) and 0 <= _lv < len(routing_layers):
                    _used_lyrs.add(routing_layers[_lv])
                elif isinstance(_lv, str) and _lv:
                    _used_lyrs.add(_lv)
        if not _used_lyrs and 0 <= plane_layer_idx < len(routing_layers):
            _used_lyrs.add(routing_layers[plane_layer_idx])
        _rj_has_dis = bool(
            _rj_rules is not None
            and any('disallow' in getattr(r, 'constraints', {}) for r in (getattr(_rj_rules, 'rules', None) or ()))
        )
        for _ul in _used_lyrs:
            _lo, _hi = _rj_layer_bounds(_ul)
            if _lo is None:
                return False
            if wq < _lo - _rj_eps:
                return False
            if _hi is not None and wq > _hi + _rj_eps:
                return False
            if _rj_has_dis:
                try:
                    _it_d = _rj_rules.item_for_net(net_id or 0, 'track', _ul)
                    if 'track' in _rj_rules.resolve('disallow', _it_d, None, _ul).disallow:
                        return False
                except Exception:
                    return False
        if _rj_has_dis and len(_used_lyrs) > 1:
            try:
                _vspan_set = frozenset(_rj_cu)
                _vd_rj = float(getattr(config, 'via_drill', 0.0) or 0.0)
                for _vl_d in _rj_cu:
                    _it_vd = _rj_rules.item_for_net(
                        net_id or 0, 'via', _vl_d,
                        layers=_vspan_set, via_type='through', plated=True,
                        hole_size_x=_vd_rj, hole_size_y=_vd_rj,
                    )
                    if 'via' in _rj_rules.resolve('disallow', _it_vd, None, _vl_d).disallow:
                        return False
            except Exception:
                return False
        return True

    # Codex P69-M1: evaluate track_width bounds across ALL routable layers so an
    # inner-layer-only DRU max (e.g. In2.Cu max 0.15mm) never prematurely narrows
    # a join that actually routes on F.Cu, while still honoring concrete per-layer
    # DRU limits on every segment in _rj_route_width_legal() and staging narrowing
    # events when delivered width < requested min_track_width!
    _req_min_rj = round(float(min_track_width), 6)
    _req_max_rj = round(float(max_track_width), 6)
    _pl_name_rj = routing_layers[plane_layer_idx] if 0 <= plane_layer_idx < len(routing_layers) else None
    _check_lyrs_rj = list(routing_layers) if routing_layers else ([_pl_name_rj] if _pl_name_rj else [])
    _lyr_bounds_rj = {}
    for _cl_rj in _check_lyrs_rj:
        _lo_c, _hi_c = _rj_layer_bounds(_cl_rj)
        if _lo_c is None:
            return None, min_track_width, None, False
        _lyr_bounds_rj[_cl_rj] = (_lo_c, _hi_c)
    _all_have_max = bool(_lyr_bounds_rj) and all(_b[1] is not None for _b in _lyr_bounds_rj.values())
    _max_hi_any = (
        max(round(math.floor((_b[1] + _rj_eps) * 1e6) * 1e-6, 6) for _b in _lyr_bounds_rj.values())
        if _all_have_max else _req_max_rj
    )
    _min_lo_any = min((_b[0] for _b in _lyr_bounds_rj.values()), default=_rj_phys_tw)
    _eff_min_rj = _req_min_rj
    _eff_max_rj = min(_req_max_rj, _max_hi_any) if _all_have_max else _req_max_rj
    if _eff_min_rj < _min_lo_any - _rj_eps:
        if _rj_strict_sz:
            return None, min_track_width, None, False
        _eff_min_rj = round(math.ceil((_min_lo_any - _rj_eps) * 1e6) * 1e-6, 6)
    if _all_have_max and _eff_min_rj > _max_hi_any + _rj_eps:
        if _rj_strict_sz or not _may_narrow_now():
            return None, min_track_width, None, False
        _eff_min_rj = _max_hi_any
    elif _pl_name_rj in _lyr_bounds_rj and _lyr_bounds_rj[_pl_name_rj][1] is not None:
        # Plane layer itself has a DRU max below requested min_track_width, while
        # another routable layer allows wider tracks: try narrowed plane width only
        # as an additional legal candidate (keeping _req_min_rj first if non-plane
        # layers allow it!), and cap widening to any global max!
        _pl_hi_q = round(math.floor((_lyr_bounds_rj[_pl_name_rj][1] + _rj_eps) * 1e6) * 1e-6, 6)
        if _pl_hi_q < _eff_min_rj - _rj_eps and not (_rj_strict_sz or not _may_narrow_now()):
            _eff_min_rj = _eff_min_rj  # keep requested width first; fallback handled via _nar_plane_w
    if _eff_max_rj < _eff_min_rj:
        _eff_max_rj = _eff_min_rj
    min_track_width = _eff_min_rj
    max_track_width = _eff_max_rj

    # Generate width steps: min, min*2, min*4, ..., up to max
    track_widths_narrow_first = [min_track_width]
    w = min_track_width * 2
    while w <= max_track_width + _rj_eps:
        track_widths_narrow_first.append(round(w, 6))
        w = w * 2
    if track_widths_narrow_first[-1] < max_track_width - _rj_eps:
        track_widths_narrow_first.append(round(max_track_width, 6))

    result = None
    track_width = min_track_width
    open_space_via = None
    base_iterations = 0  # iterations used by narrowest successful route

    # Route from the region with FEWER anchors as SOURCES. A multi-source A* with
    # many sources and few targets floods a broad, weakly-guided frontier and often
    # exhausts the whole budget WITHOUT finding a path, whereas few-sources ->
    # many-targets beelines: its heuristic (distance to the NEAREST of many targets)
    # is far more informative and the frontier stays focused. On daisho, routing the
    # 299-anchor GND region as ~128 source cells toward a 1-anchor region exhausted
    # 200k iterations and FAILED, while the reverse (few sources -> that big region
    # as target) found the same connection in ~2k -- and edges list the giant region
    # first, so the old fixed A->B order paid the 200k failure on ~every big-region
    # edge before the reverse succeeded. Ordering cheap-direction-first is purely a
    # search-efficiency choice: same obstacle map, same connectivity (#263).
    if len(anchors_i) <= len(anchors_j):
        lo_src, hi_tgt = anchors_i, anchors_j
    else:
        lo_src, hi_tgt = anchors_j, anchors_i

    from contextlib import nullcontext as _nullctx
    from plane_fill_model import _pin_pfm_copper_grid as _pin_pfm_cg

    def _step1_clear(cand):
        if cand is None:
            return False
        if not _rj_route_width_legal(cand, min_track_width):
            return False
        if pcb_data is None or net_id is None:
            return True
        return wide_route_clear(cand[0], min_track_width, pcb_data, net_id, config)

    with (_pin_pfm_cg(pcb_data) if pcb_data is not None else _nullctx()):
        # Step 1: Try minimum width first (both directions) with full budget
        result, base_iterations = _try_route(
            lo_src, hi_tgt, 0, max_iterations, f"w={min_track_width:.2f}mm few->many")
        if result is not None and not _step1_clear(result):
            result = None

        if result is None:
            result, base_iterations = _try_route(
                hi_tgt, lo_src, 0, max_iterations, f"w={min_track_width:.2f}mm many->few")
            if result is not None and not _step1_clear(result):
                result = None

        if result is None:
            # Can't route even at min width - try open-space fallback
            _t0 = _time.time()
            open_i = find_open_space_point(anchors_i, base_obstacles, plane_layer_idx, coord,
                                           bounds=bounds, validity=open_ok_i)
            open_j = find_open_space_point(anchors_j, base_obstacles, plane_layer_idx, coord,
                                           bounds=bounds, validity=open_ok_j)
            _dt_open = _time.time() - _t0
            _attempt_details.append(f"open-search {_dt_open:.2f}s")
            _total_route_time += _dt_open

            open_attempts = []
            if open_i:
                open_attempts.append((anchors_i + [open_i], anchors_j, open_i))
            if open_j:
                open_attempts.append((anchors_i, anchors_j + [open_j], open_j))
            if open_i and open_j:
                open_attempts.append((anchors_i + [open_i], anchors_j + [open_j], open_i))

            for src, tgt, via_candidate in open_attempts:
                result, base_iterations = _try_route(src, tgt, 0, max_iterations, "open")
                if result is not None and not _step1_clear(result):
                    result = None
                if result:
                    route_pts = result[0]
                    for pt in route_pts:
                        if abs(pt[0] - via_candidate[0]) < 0.01 and abs(pt[1] - via_candidate[1]) < 0.01:
                            open_space_via = via_candidate
                            break
                    break

        # Step 2: If we found a route at min width, try wider widths with bounded budget
        if result is not None and len(track_widths_narrow_first) > 1:
            narrow_result = result
            # Wider width is an OPTIONAL upgrade over the already-successful narrow
            # route, so cap its budget at the standard max_iterations: a widening that
            # can't fit the corridor then fails fast instead of exhausting up to 3x a
            # large base. On daisho base_iterations reached ~200k, so the old 3x gave
            # ~600k-iteration FAILING searches per edge (2-8s each, x every edge that
            # routed narrow) -- a dominant slice of the multi-minute region-connect
            # phase (#263). Never below base_iterations, so a legitimate widening
            # through the same corridor (needs ~base) still succeeds; only the trace
            # WIDTH is affected on a miss, never whether the regions connect.
            iter_budget = min(max(base_iterations * 3, 1000), max_iterations)

            # Try wider widths (skip min_track_width which we already did)
            for try_width in track_widths_narrow_first[1:]:
                # +1.0 cell quantization guard (issue #268): the obstacle stamp
                # blocks cell CENTERS strictly inside the keep-out radius, so the
                # outermost blocked cell sits up to ~one cell inside it; a bare
                # margin measured from that shell lets a widened trunk land tens of
                # um inside the NPTH/copper floor. #156 made the base margin the
                # exact FRACTIONAL extra half-width (no ceil); one full extra cell
                # on top is provably sufficient for any obstacle phase, and a
                # widened plane join is upgrade-only copper in open space, so the
                # cushion costs nothing that matters here. Replacing this with the
                # #505 lattice snap was tried and REVERTED: wide_route_clear below
                # is the real gate, so the bigger margin only refused good
                # corridors (sechzig: identical DRC, 2.0mm trunks 9 -> 4).
                track_margin = 1.0 + _track_margin_for_width(
                    try_width, min_track_width, config.grid_step)

                wider, _ = _try_route(
                    lo_src, hi_tgt, track_margin, iter_budget,
                    f"w={try_width:.2f}mm few->many", cand_width=try_width)

                if wider is None:
                    wider, _ = _try_route(
                        hi_tgt, lo_src, track_margin, iter_budget,
                        f"w={try_width:.2f}mm many->few", cand_width=try_width)

                if wider is not None:
                    # Seed cells are exemption-cleared (clone_fresh), so the
                    # width margin cannot protect upgraded copper anchored on
                    # them -- verify the wide route's real geometry (foreign
                    # copper, board edge, NPTH) and stop upgrading on conflict
                    # (crkbd: 22 repair straps 0.05mm inside the edge band).
                    if not _rj_route_width_legal(wider, try_width):
                        break
                    if pcb_data is not None and net_id is not None and \
                            not wide_route_clear(wider[0], try_width, pcb_data,
                                                 net_id, config):
                        break
                    result = wider
                    track_width = try_width
                else:
                    break  # If this width fails, wider ones will too

    # Codex P69-M1: if step 1 failed at _req_min_rj because plane layer has a
    # tighter DRU max while other layers had no feasible path, try the narrowed
    # plane-layer width (when narrowing is permitted)!
    if (result is None and _pl_name_rj in _lyr_bounds_rj
            and _lyr_bounds_rj[_pl_name_rj][1] is not None
            and not (_rj_strict_sz or not _may_narrow_now())):
        _pl_lo_fb, _pl_hi_fb = _lyr_bounds_rj[_pl_name_rj]
        _fb_w = round(math.floor((_pl_hi_fb + _rj_eps) * 1e6) * 1e-6, 6)
        if _fb_w < min_track_width - _rj_eps and _fb_w >= _pl_lo_fb - _rj_eps:
            for _s_fb, _t_fb, _lbl_fb in ((lo_src, hi_tgt, 'few->many'), (hi_tgt, lo_src, 'many->few')):
                _cand_fb, _ = _try_route(_s_fb, _t_fb, 0, max_iterations, f"w={_fb_w:.2f}mm {_lbl_fb} dru-max", cand_width=_fb_w)
                if _cand_fb is not None and _rj_route_width_legal(_cand_fb, _fb_w):
                    if pcb_data is None or net_id is None or wide_route_clear(_cand_fb[0], _fb_w, pcb_data, net_id, config):
                        result = _cand_fb
                        track_width = _fb_w
                        break

    config._wave86_last_join_narrowing = None
    if result is not None and round(float(track_width), 6) < _req_min_rj - _rj_eps:
        _net_nm_rj = None
        if pcb_data is not None and net_id is not None:
            _nobj_rj = getattr(pcb_data, 'nets', {}).get(net_id)
            _net_nm_rj = getattr(_nobj_rj, 'name', None) if _nobj_rj is not None else None
        config._wave86_last_join_narrowing = {
            'net_id': net_id or 0,
            'kind': 'track_width',
            'requested': _req_min_rj,
            'delivered': round(float(track_width), 6),
            'site': 'plane region join',
            'net_name': _net_nm_rj,
        }

    if verbose:
        print(f"({_attempt_count} attempts, {_total_route_time:.1f}s: {'; '.join(_attempt_details)}) ", end="", flush=True)

    return result, track_width, open_space_via, _any_exhausted


# Cap on how many anchors of a region are fed into the connection A* as
# source/target seeds. A giant plane region (e.g. daisho's GND Region 0 has
# 320 anchors) otherwise pushes thousands of source/target cells into EVERY A*
# attempt, across N track widths x N region pairs -- the dominant cost of
# repair_planes on dense boards. Regions are internally connected,
# so routing between the anchors nearest each region's connection point is
# optimal; the full anchor set is retried as a fallback if the reduced route
# fails, so no connection is lost.
ANCHOR_SEED_CAP = 16


def _nearest_anchors(anchors, point, k=ANCHOR_SEED_CAP):
    """The <=k anchors nearest `point`. Returns `anchors` unchanged when there
    are <= k of them (no behavior change for small regions) or `point` is None."""
    if point is None or len(anchors) <= k:
        return anchors
    px, py = point
    return sorted(anchors, key=lambda a: (a[0] - px) ** 2 + (a[1] - py) ** 2)[:k]


def route_disconnected_regions(
    net_id: int,
    net_name: str,
    plane_layer: str,
    zone_bounds: Tuple[float, float, float, float],
    pcb_data: PCBData,
    config: GridRouteConfig,
    base_obstacles: GridObstacleMap,
    layer_map: Dict[str, int],
    zone_clearance: float = 0.2,
    max_track_width: float = 2.0,
    min_track_width: float = 0.2,
    track_via_clearance: float = defaults.PLANE_TRACK_VIA_CLEARANCE,
    hole_to_hole_clearance: float = 0.3,
    analysis_grid_step: float = 0.5,
    max_iterations: int = 200000,
    verbose: bool = False,
    zone_layers: Optional[Set[str]] = None,
    debug_connectivity: bool = False,
    zone_clearances: Optional[Dict[str, float]] = None,
    progress_callback=None,
    cancel_check=None,
    split_report: bool = True
) -> Tuple[List[Dict], List[Dict], int, List[List[Tuple[float, float]]], List[Tuple[List[Tuple[float, float]], str]]]:
    """
    Detect and route between disconnected zone regions.

    Args:
        net_id: Net ID of the plane
        net_name: Net name for logging
        plane_layer: Layer of the plane
        zone_bounds: (min_x, min_y, max_x, max_y) of the zone area
        pcb_data: PCB data
        config: Routing configuration
        base_obstacles: Pre-built obstacle map (will be modified with new routes)
        layer_map: Dict mapping layer names to indices
        zone_clearance: Clearance for zone fill
        max_track_width: Maximum track width for connections (mm)
        min_track_width: Minimum track width for connections (mm)
        track_via_clearance: Clearance from track to other nets' vias
        max_iterations: Maximum A* iterations per route attempt
        verbose: Print debug info
        zone_layers: Layers that have zones for this net (for cross-layer connectivity)
        debug_connectivity: If True, return connectivity paths from flood fill analysis
        zone_clearances: Per-layer zone clearances (layer -> clearance)
        progress_callback: Optional callable(current, total, label) invoked at
            region discovery and per connection attempt (issue #364)
        cancel_check: Optional callable returning True to abort; checked
            before each region connection (issue #364)
        split_report: False suppresses the red Zone SPLIT banners (#609
            dropped-island, #611 kept-island). Used by the per-layer
            follow-up joins so the banners the primary call already printed
            are not repeated; the tallies are still recorded.

    Returns:
        Tuple of (list of segment dicts, list of via dicts, number of routes added,
                  list of route paths for debug, list of connectivity paths (path, layer))
    """
    coord = GridCoord(config.grid_step)
    # region_cells below are ANALYSIS-grid lattice points (find_disconnected_
    # zone_regions floods at analysis_grid_step, not the routing step) -- every
    # cell->float conversion must use this coord, or the points shrink by
    # analysis/routing (5x) toward the origin and the closest-pair scan feeds
    # the join router off-board targets.
    cell_coord = GridCoord(analysis_grid_step)

    # Find disconnected regions (checking connectivity across all layers)
    if progress_callback:
        progress_callback(0, 0, f"{net_name}: finding disconnected regions...")
    routing_layers = list(layer_map.keys())
    region_anchors, region_cells, connectivity_paths, region_islands = \
        find_disconnected_zone_regions(
            net_id, plane_layer, zone_bounds, pcb_data, config, zone_clearance,
            analysis_grid_step, routing_layers, zone_layers, debug_connectivity,
            zone_clearances=zone_clearances
        )

    n_regions = len(region_anchors)
    # #611: islands KiCad KEEPS on refill (they carry same-net copper) that
    # this pass cannot join -- below the join area bar, or cut off on a
    # poured layer other than the primary analysis layer (a 5-layer GND is
    # analysed in ONE call with plane_layer = the first poured layer, and
    # these used to be structurally invisible: no region, no tally, "Zone is
    # fully connected" over a plane KiCad grades as missing a connection).
    # Report-only -- copper is unchanged; the post-write kicad-cli oracle
    # recheck is what attempts these.
    _kept_n, _kept_mm2, _kept_layers, _kept_details = getattr(
        find_disconnected_zone_regions, '_last_kept_unjoined',
        (0, 0.0, (), ()))
    if _kept_n and split_report:
        print(f"  {RED}Zone SPLIT: {_kept_n} island(s) ({_kept_mm2:.1f} mm^2) "
              f"on {', '.join(_kept_layers)} carry same-net copper, so KiCad "
              f"KEEPS them on refill and flags the missing connection "
              f"(#611){RESET}")
        for (_kl, _kmm2, _kx, _ky) in _kept_details:
            print(f"    - {_kl} near ({_kx}, {_ky}): {_kmm2:.1f} mm^2")
        print(f"    Joins from this call seed from the primary analysis "
              f"layer ({plane_layer}); a follow-up join runs with each "
              f"flagged layer primary (#611).")
    if n_regions < 2:
        n_anchors = len(region_anchors[0]) if region_anchors else 0
        # #609: do NOT claim "fully connected" when the discovery just found
        # pour islands and discarded them. They are skipped because KiCad's
        # filler will DELETE them (island_removal_mode 0 + a truly bare
        # island), which is a different statement from "the zone is whole" --
        # the pour IS split, the copper is about to disappear, and the
        # reference plane under whatever crosses it has a hole. Saying
        # "fully connected" here is what let a split plane ship: the summary
        # was clean, the zone check was clean, and the break only appeared
        # once the zones were refilled.
        _drop_n, _drop_mm2 = getattr(
            find_disconnected_zone_regions, '_last_dropped', (0, 0.0))
        if _drop_n and split_report:
            print(f"  {RED}Zone SPLIT: 1 anchored region plus {_drop_n} "
                  f"stranded island(s) ({_drop_mm2:.1f} mm^2) with no pad, "
                  f"via or track on them{RESET}")
            print(f"    Not joined: the zone's island_removal_mode deletes "
                  f"isolated islands, so KiCad ERASES this copper on refill "
                  f"-- strapping it would ship copper that is never poured.")
            print(f"    But the pour IS cut here. Grade with "
                  f"'kicad-cli pcb drc --refill-zones' (without the refill "
                  f"the check reads a stale fill and reports 0), and treat a "
                  f"split reference plane as a return-path/impedance defect, "
                  f"not just a connectivity one (#609).")
        elif not _kept_n and not _drop_n:
            # Only claim it when BOTH tallies are empty -- a kept-unjoined
            # island (#611) is a split even though the region list has one
            # entry. (split_report=False keeps a follow-up call from
            # re-printing banners the primary call already showed.)
            print(f"  Zone is fully connected ({n_anchors} anchors in 1 region)")
        return [], [], 0, [], connectivity_paths

    # #513 item 8 (idempotency): the region model can read a plane as split
    # when existing copper it cannot chain (T-junction straps, prior-run
    # repairs) in fact bridges it -- and each rerun then re-laid the same
    # joins (peaksat, rc2014, nesora; din41612 even re-introduced a fixed
    # pinch via the recomputed multi-net Voronoi). When EVERY detected region
    # carries anchors (no pad-less orphan islands, which the net-level check
    # cannot speak for) and the authoritative fill-aware grader says the net
    # is fully connected, the split is a model artifact: skip the joins.
    if all(region_anchors):
        try:
            from check_connected import check_net_connectivity as _cnc8
            _segs8 = [s for s in pcb_data.segments if s.net_id == net_id]
            _vias8 = [v for v in pcb_data.vias if v.net_id == net_id]
            _pads8 = pcb_data.pads_by_net.get(net_id, [])
            _zones8 = [z for z in (getattr(pcb_data, 'zones', None) or [])
                       if z.net_id == net_id]
            _res8 = _cnc8(net_id, _segs8, _vias8, _pads8, _zones8,
                          tolerance=0.02, pcb_data=pcb_data)
            if _res8.get('connected'):
                print(f"  {len(region_anchors)} model region(s) already "
                      f"bridged by existing copper per the fill-aware grader "
                      f"-- skipping joins (idempotent rerun, #513 item 8)")
                return [], [], 0, [], connectivity_paths
        except Exception:
            pass

    # Count total anchors per region for display
    total_anchors = sum(len(anchors) for anchors in region_anchors)
    print(f"  Found {n_regions} disconnected regions ({total_anchors} total anchors)")
    if verbose:
        for i, anchors in enumerate(region_anchors):
            print(f"    Region {i}: {len(anchors)} anchor(s)")

    # Per-region interior-fill-point memo, scoped to this join: the closest-
    # pair scan and every join's pseudo-anchor lookup erode + float-convert
    # the SAME region's cells repeatedly (~90 ms per 40k-cell pour), so
    # memoize per region (#351).
    interior_cache: Dict[int, tuple] = {}

    # Prim-style incremental joining (#479 duodyne, 40-shard GND pour): the
    # old up-front Kruskal MST froze every (region pair, landing point) before
    # any routing happened, so a region that merged early still funneled every
    # later join through its own few anchors (duodyne's region 14, 2 anchors,
    # served as forced hub for 4 joins), and join copper was never reusable.
    # Instead: repeatedly pick the geometrically-closest pair of CURRENT
    # components, route it, merge, and append the routed strap's vertices to
    # the merged component's point set -- every later join may land on any
    # member region OR any earlier strap, so the blob grows like Prim's tree
    # and straps are reused instead of paralleled. A pair that fails to route
    # is excluded and the next-closest pair is tried (the old MST lost that
    # tree edge outright).
    planned = n_regions - 1
    comp_roots: Set[int] = set(range(n_regions))
    comp_members: Dict[int, List[int]] = {i: [i] for i in range(n_regions)}
    comp_pts: Dict[int, List[Tuple[float, float]]] = {}
    for i in range(n_regions):
        pts = list(region_anchors[i])
        pts.extend(_subsample_cell_points(
            region_cells[i] if i < len(region_cells) else (), cell_coord,
            interior_cache=interior_cache))
        comp_pts[i] = pts
    # Full (unsubsampled) cell sets per component, for endpoint verification.
    comp_cells: Dict[int, Set[Tuple[int, int]]] = {
        i: set(region_cells[i]) if i < len(region_cells) else set()
        for i in range(n_regions)}
    comp_strikes: Dict[int, int] = {}   # failed ladders per component
    comp_success: Dict[int, int] = {}   # successful joins per component
    # Fill-island keys per component (fill-path discovery only): the
    # endpoint verification tests strap landings against the MODEL, which
    # sees thin real fill the coarse cell gather misses.
    comp_islands: Dict[int, Set[tuple]] = {
        i: set(region_islands[i]) if region_islands and i < len(region_islands)
        else set()
        for i in range(n_regions)}
    try:
        from plane_fill_model import get_fill_models as _gfm_join
        _join_models = _gfm_join(pcb_data, net_id)
    except Exception:
        _join_models = {}
    comp_np: Dict[int, np.ndarray] = {}
    _PAIR_PTS_CAP = 2000   # bound the closest-pair matrices on merged blobs

    def _comp_sampled_pts(root):
        pts = comp_pts[root]
        if len(pts) > _PAIR_PTS_CAP:
            step = (len(pts) + _PAIR_PTS_CAP - 1) // _PAIR_PTS_CAP
            pts = pts[::step]
        return pts

    def _comp_arr(root):
        arr = comp_np.get(root)
        if arr is None:
            arr = np.asarray(_comp_sampled_pts(root),
                             dtype=np.float64).reshape(-1, 2)
            comp_np[root] = arr
        return arr

    # ENDPOINT / SEED MATERIAL TEST (#479 duodyne): a point counts as a
    # component's own copper when it sits on one of the component's fill
    # ISLANDS per the model, within one analysis cell of its fill cells, or
    # within 0.75mm of an anchor / earlier strap vertex. Used for BOTH the
    # post-route endpoint verification below AND (since neo6502 GND) the
    # open-space fallback seed, so the search can no longer be handed a seed
    # the gate will reject.
    #
    # `strict` drops the 0.75mm branch. That branch is a post-hoc ACCEPTANCE
    # tolerance -- fine for judging a strap the router already committed to,
    # wrong as the objective a seed SEARCH optimizes against, because the
    # search would then hunt for a point that barely passes it and hand back a
    # strap ending up to 0.75mm of bare board short of the pour (#479's own
    # failure mode at a smaller radius). It also admits earlier straps'
    # vertices, which comp_pts stores LAYER-STRIPPED, so a B.Cu vertex would
    # vouch for an F.Cu point. Seed gating and the coincident-merge guard use
    # strict; the endpoint verification keeps the tolerance it shipped with.
    def _on_material(_root, _pt, strict=False):
        # Exact test first: does the landing point sit on one of the
        # component's fill ISLANDS per the model? (The coarse cell sets
        # below starve thin real islands -- quickfeather U6.29's joins
        # died UNVERIFIED on legitimate landings.)
        _keys = comp_islands.get(_root)
        if _keys:
            for _ms in _join_models.values():
                for _m in _ms:
                    _c = _m.query_component(_pt[0], _pt[1],
                                            size=min_track_width)
                    if _c is not None and _c > 0 \
                            and (id(_m), _c) in _keys:
                        return True
        _gx, _gy = cell_coord.to_grid(_pt[0], _pt[1])
        _cs = comp_cells.get(_root, ())
        for _dx in (-1, 0, 1):
            for _dy in (-1, 0, 1):
                if (_gx + _dx, _gy + _dy) in _cs:
                    return True
        if strict:
            return False
        _arr = _comp_arr(_root)
        if _arr.size:
            _d2 = ((_arr[:, 0] - _pt[0]) ** 2
                   + (_arr[:, 1] - _pt[1]) ** 2)
            if float(_d2.min()) <= 0.75 * 0.75:
                return True
        return False

    pair_cache: Dict[frozenset, Optional[tuple]] = {}
    # A failed pair is retried ONLY when a later merge meaningfully shrinks
    # its gap (< 0.75x the distance it failed at), and at most 3 times total:
    # without the gate, every unrelated merge revived the same impossible
    # pair and re-burned the full escalation ladder (duodyne comp 25: 14
    # budget-x5 attempts at the same walled 0-distance neck).
    failed_at: Dict[frozenset, Tuple[float, int]] = {}   # key -> (dist, tries)
    _RETRY_SHRINK = 0.75
    _MAX_PAIR_TRIES = 3
    # Every iteration either merges (components shrink) or burns fail budget /
    # marks a pair failed, so the loop terminates; the budget bounds the
    # pathological all-walls case well above any real board's needs.
    fail_budget = max(8, 3 * n_regions)

    def _invalidate_pairs(*gone):
        _g = set(gone)
        for k in [k for k in pair_cache if k & _g]:
            pair_cache.pop(k, None)
        # Failed marks survive under a REKEYED identity: the merged blob keeps
        # root min(i,j), so a failed pair {blob, X} keeps its key and its
        # distance gate; only distances are recomputed.

    def _merge_components(root_i, root_j, route_points):
        """Merge two components. The union's points PLUS the strap's vertices
        become landing space for every later join (trace reuse): a later join
        Ts into the strap instead of paralleling it. `route_points` may be
        empty (a coincident pair merged without emitting copper)."""
        _keep = min(root_i, root_j)
        _gone = root_j if _keep == root_i else root_i
        comp_members[_keep] = comp_members[root_i] + comp_members[root_j]
        comp_pts[_keep] = (comp_pts[root_i] + comp_pts[root_j]
                           + [(p[0], p[1]) for p in route_points])
        comp_cells[_keep] = (comp_cells.get(root_i, set())
                             | comp_cells.get(root_j, set())
                             | {cell_coord.to_grid(p[0], p[1])
                                for p in route_points})
        comp_success[_keep] = (comp_success.get(root_i, 0)
                               + comp_success.get(root_j, 0) + 1)
        comp_strikes[_keep] = (comp_strikes.get(root_i, 0)
                               + comp_strikes.get(root_j, 0))
        comp_islands[_keep] = (comp_islands.get(root_i, set())
                               | comp_islands.get(root_j, set()))
        if _gone != _keep:
            comp_members.pop(_gone, None)
            comp_pts.pop(_gone, None)
            comp_cells.pop(_gone, None)
            comp_strikes.pop(_gone, None)
            comp_success.pop(_gone, None)
            comp_islands.pop(_gone, None)
            comp_roots.discard(_gone)
        comp_np.pop(root_i, None)
        comp_np.pop(root_j, None)
        # Rekey failure gates onto the merged root (tightest distance, most
        # tries survive), then drop stale cached distances to the blob --
        # they get recomputed, and the retry gate decides eligibility.
        for _k in [k for k in failed_at if k & {root_i, root_j}]:
            _other = next(iter(_k - {root_i, root_j}), None)
            _e = failed_at.pop(_k)
            if _other is None or _other == _keep:
                continue
            _nk = frozenset((_keep, _other))
            _p = failed_at.get(_nk)
            failed_at[_nk] = _e if _p is None else (min(_e[0], _p[0]),
                                                   max(_e[1], _p[1]))
        _invalidate_pairs(root_i, root_j)

    def _pair_closest(ra, rb):
        Pa, Pb = _comp_arr(ra), _comp_arr(rb)
        if Pa.shape[0] == 0 or Pb.shape[0] == 0:
            return None
        dx = Pa[:, 0][:, None] - Pb[:, 0][None, :]
        dy = Pa[:, 1][:, None] - Pb[:, 1][None, :]
        d2 = dx * dx + dy * dy
        flat = int(d2.argmin())
        ii, jj = divmod(flat, Pb.shape[0])
        return (math.sqrt(float(d2.reshape(-1)[flat])),
                _comp_sampled_pts(ra)[ii], _comp_sampled_pts(rb)[jj])

    def _closest_component_pair():
        """Closest eligible pair of current components; deterministic
        (sorted roots, strict-< with root-tuple tie-break). A pair that
        failed before is eligible only if its gap shrank meaningfully since
        (merges added points) and its try budget remains. A component with
        >= 3 failed ladders and ZERO successful joins is walled (duodyne's
        7 pad islands each probed partner after partner, ~full escalation
        ladder apiece) -- stop pairing it and leave it to the gate."""
        best = None
        rs = sorted(r for r in comp_roots
                    if comp_success.get(r, 0) > 0
                    or comp_strikes.get(r, 0) < 3)
        for ai in range(len(rs)):
            for bi in range(ai + 1, len(rs)):
                key = frozenset((rs[ai], rs[bi]))
                if key not in pair_cache:
                    pair_cache[key] = _pair_closest(rs[ai], rs[bi])
                ent = pair_cache[key]
                if ent is None:
                    continue
                _f = failed_at.get(key)
                if _f is not None:
                    _fdist, _tries = _f
                    if _tries >= _MAX_PAIR_TRIES:
                        continue
                    if ent[0] >= _fdist * _RETRY_SHRINK:
                        continue
                cand = (ent, (rs[ai], rs[bi]))
                if best is None or ent[0] < best[0][0] \
                        or (ent[0] == best[0][0] and cand[1] < best[1]):
                    best = cand
        return best

    def _cap_near(pts, ref, cap):
        if len(pts) <= cap:
            return pts
        return sorted(pts, key=lambda p: ((p[0] - ref[0]) ** 2
                                          + (p[1] - ref[1]) ** 2, p))[:cap]

    def _cap_cover(pts, ref, cap):
        """Half nearest `ref`, half strided across the WHOLE set: the full-
        fallback must keep launch points far from the closest approach --
        a walled pocket is often reachable only by a long detour that starts
        elsewhere on the blob (duodyne comp 25: the old MST's successful
        126mm join launched ~30mm from the closest-approach point)."""
        if len(pts) <= cap:
            return pts
        near = _cap_near(pts, ref, cap // 2)
        step = (len(pts) + cap // 2 - 1) // (cap // 2)
        cover = pts[::step]
        return near + [p for p in cover if p not in near]

    print(f"  Joining {n_regions} regions incrementally "
          f"(closest components first, {planned} join(s) needed)...")
    if progress_callback:
        progress_callback(0, planned,
                          f"{net_name}: {n_regions} regions, "
                          f"{planned} join(s) needed")

    # Get plane layer index and routing layers from layer_map
    plane_layer_idx = layer_map.get(plane_layer)
    if plane_layer_idx is None:
        print(f"  Error: plane_layer '{plane_layer}' not in layer_map")
        return [], [], 0, []
    routing_layers = [l for l, _ in sorted(layer_map.items(),
                                           key=lambda kv: kv[1])]

    # Build list of existing vias and through-hole pads from this net (can be
    # reused as layer transitions). pad_is_plated_through, not "'*.Cu' in
    # layers": explicit-layer THT pads were missed (their barrels are legal
    # transitions too) and a net-tied NPTH has no copper barrel at all (#328)
    # -- a "transition" there would be an open.
    net_vias: List[Tuple[float, float]] = [(v.x, v.y) for v in pcb_data.vias if v.net_id == net_id]
    # Real drill diameter per reusable barrel, for the drill-aware emission
    # filter below: a THT pad's drill is typically 2-3x via_drill, so the old
    # `via_drill + h2h` shortcut under-checked against barrels by the drill-
    # radius difference (#274 fixed the MAP's version; U12.10 escaped through
    # this filter).
    net_via_drills: Dict[Tuple[float, float], float] = {
        (round(v.x, POSITION_DECIMALS), round(v.y, POSITION_DECIMALS)): v.drill
        for v in pcb_data.vias if v.net_id == net_id}
    if net_id in pcb_data.pads_by_net:
        for pad in pcb_data.pads_by_net[net_id]:
            if pad_is_plated_through(pad):
                net_vias.append((pad.global_x, pad.global_y))
                net_via_drills[(round(pad.global_x, POSITION_DECIMALS),
                                round(pad.global_y, POSITION_DECIMALS))] = pad.drill

    segments: List[Dict] = []
    vias: List[Dict] = []
    # H6: maintain a cumulative working copper view so subsequent joins in the
    # same call see copper emitted by earlier joins (prevents cumulative 4->2->0
    # foreign thermal starvation across joins).
    _work_segs = list(pcb_data.segments) if pcb_data is not None else []
    _work_vias = list(pcb_data.vias) if pcb_data is not None else []
    if pcb_data is not None:
        from plane_fill_model import CopperView as _PRC_CopperView
        _work_pcb = _PRC_CopperView(pcb_data, _work_segs, _work_vias)
    else:
        _work_pcb = None
    _work_seg_sync = 0
    _work_via_sync = 0
    routes_added = 0
    routes_failed = 0
    routes_coincident = 0   # pairs that turned out to be the same copper
    previous_routes: List[List[Tuple[float, float]]] = []

    # Create a single reusable router for all MST edges
    narrow_obstacles = None       # lazily-built map stamped at config.track_width
    routes_added_replay = []      # connections added this loop, replayed onto it
    plane_router = GridRouter(
        via_cost=config.via_cost_units(),
        h_weight=config.heuristic_weight,
        turn_cost=config.turn_cost,
        via_proximity_cost=4,
        # One cost per layer_map index, by NAME (#1185).
        layer_costs=config.layer_costs_for(routing_layers),
        proximity_heuristic_cost=config.get_proximity_heuristic_cost()
    )

    while len(comp_roots) > 1 and fail_budget > 0:
        if cancel_check and cancel_check():
            print("    (cancelled)")
            break
        _pick = _closest_component_pair()
        if _pick is None:
            break   # every remaining component pair already failed to route
        (dist, point_i, point_j), (root_i, root_j) = _pick
        edge_idx = routes_added + routes_failed + routes_coincident
        # The merged component point sets play the per-region anchor role:
        # member anchors + fill subsamples + earlier straps' vertices.
        anchors_i = comp_pts[root_i]
        anchors_j = comp_pts[root_j]

        # Seed the A* only from the anchors nearest each region's connection
        # point (fix: giant regions otherwise feed thousands of seeds per attempt).
        seed_i = _nearest_anchors(anchors_i, point_i)
        seed_j = _nearest_anchors(anchors_j, point_j)
        # Pseudo-anchors on the fill nearest the closest approach: a new via
        # anywhere on a region's fill IS the region (castor +3.3VA -- the
        # human's bridge started at a bare fill spot 20mm from the anchor).
        _plane_layer_name = [l for l, i in layer_map.items()
                             if i == plane_layer_idx][0]
        # #611 audit gap 5: only THIS layer's outlines. The obstacle tests
        # inside _real_fill_point are already plane_layer-scoped; an
        # unfiltered outline list accepted pseudo-anchors that sit only in
        # ANOTHER layer's zone (split power planes with different outlines
        # per layer), validated against the wrong layer's obstacles.
        _zone_polys = [z.polygon for z in (getattr(pcb_data, 'zones', []) or [])
                       if z.net_id == net_id and z.layer == _plane_layer_name
                       and getattr(z, 'polygon', None)]
        _margin = zone_clearance + min_track_width / 2

        def _valid_fill(pt):
            return _real_fill_point(pt, net_id, pcb_data, _zone_polys,
                                    _plane_layer_name, _margin,
                                    npth_track_half=min_track_width / 2)

        def _valid_fill_relaxed(pt):
            # Relaxes the fill margin only -- the NPTH fab floor inside
            # _real_fill_point stays enforced at full track width (#390).
            return _real_fill_point(pt, net_id, pcb_data, _zone_polys,
                                    _plane_layer_name, zone_clearance,
                                    npth_track_half=min_track_width / 2)

        def _cells_for(root, near_pt):
            # Nearest fill cells across ALL member regions of the component.
            pts = []
            for _ridx in comp_members[root]:
                cells = region_cells[_ridx] \
                    if _ridx < len(region_cells) else ()
                got = _nearest_cell_points(cells, cell_coord, near_pt,
                                           validity=_valid_fill,
                                           interior_cache=interior_cache)
                if not got:
                    # The track-width-padded margin starves thin pockets of
                    # seeds entirely ('seed 16x0' -> guaranteed FAILED edge);
                    # fall back to the bare zone clearance -- the A* still
                    # routes against the real obstacle map either way.
                    got = _nearest_cell_points(cells, cell_coord, near_pt,
                                               validity=_valid_fill_relaxed,
                                               interior_cache=interior_cache)
                pts.extend(p for p in got if p not in pts)
            return pts

        from plane_fill_model import _pin_pfm_copper_grid as _pin_pfm_cg2
        with _pin_pfm_cg2(pcb_data):
            cells_i = _cells_for(root_i, point_i)
            cells_j = _cells_for(root_j, point_j)
        seed_i = _cap_near(seed_i + [p for p in cells_i if p not in seed_i],
                           point_i, 48)
        seed_j = _cap_near(seed_j + [p for p in cells_j if p not in seed_j],
                           point_j, 48)
        full_i = _cap_cover(anchors_i + [p for p in cells_i
                                         if p not in anchors_i], point_i, 512)
        full_j = _cap_cover(anchors_j + [p for p in cells_j
                                         if p not in anchors_j], point_j, 512)
        reduced = (len(seed_i) < len(full_i)) or (len(seed_j) < len(full_j))

        # Material predicates for THIS pair's open-space fallback seeds: the
        # fallback point must be copper the endpoint verification will credit
        # to that component, or the strap it produces connects nothing.
        _open_ok_i = (lambda _x, _y, _r=root_i:
                      _on_material(_r, (_x, _y), strict=True))
        _open_ok_j = (lambda _x, _y, _r=root_j:
                      _on_material(_r, (_x, _y), strict=True))

        # Progress indicator: count joins toward `planned` rather than raw
        # attempts so retries never print [N/M] with N > M (GitHub #5).
        _joined_so_far = routes_added + routes_coincident
        _join_num = min(_joined_so_far + 1, planned) if planned > 0 else (_joined_so_far + 1)
        _retry_note = f" (attempt #{edge_idx + 1})" if edge_idx > _joined_so_far else ""
        seed_note = f" (seed {len(seed_i)}x{len(seed_j)})" if reduced else ""
        print(f"    [{_join_num}/{planned}]{_retry_note} Component {root_i} ({len(comp_members[root_i])} region(s), {len(anchors_i)} pts) <-> Component {root_j} ({len(comp_members[root_j])} region(s), {len(anchors_j)} pts){seed_note}...", end=" ", flush=True)
        if progress_callback:
            progress_callback(_join_num, planned,
                              f"{net_name}: connecting plane regions")

        def _connect(a_i, a_j):
            return _try_route_between_regions(
                a_i, a_j,
                base_obstacles=base_obstacles,
                plane_layer_idx=plane_layer_idx,
                routing_layers=routing_layers,
                config=config,
                bounds=zone_bounds,
                net_vias=net_vias,
                max_track_width=max_track_width,
                min_track_width=min_track_width,
                max_iterations=max_iterations,
                coord=coord,
                verbose=verbose,
                router=plane_router,
                pcb_data=_work_pcb,
                net_id=net_id,
                open_ok_i=_open_ok_i,
                open_ok_j=_open_ok_j,
            )

        # Try routing with multiple track widths using helper function
        result, track_width, open_space_via, _exhausted = _connect(seed_i, seed_j)

        # Fallback: if the reduced-anchor route failed, retry with the full
        # region anchor sets (the original, slower behavior) so we never miss a
        # connection that the full set would have found.
        if result is None and reduced:
            print(f"{YELLOW}retry-full{RESET} ", end="", flush=True)
            result, track_width, open_space_via, _ex2 = _connect(full_i, full_j)
            _exhausted = _exhausted or _ex2

        # Budget escalation (#217 castor +3.3VA): every failing attempt above
        # exhausted the default 200k cap without exhausting the SPACE -- at
        # 1M the same edges route. Boost once before giving up; a join is a
        # rare last-resort event, so the extra budget costs nothing on
        # healthy boards.
        # Escalate ONLY when some attempt actually ran out of budget: a
        # fast fail means walls, and 5x the budget just burns ~12M
        # iterations per genuinely-impossible edge (review finding).
        if result is None and max_iterations < 1_000_000 and _exhausted:
            print(f"{YELLOW}budget-x5{RESET} ", end="", flush=True)
            result, track_width, open_space_via, _ = _try_route_between_regions(
                full_i, full_j,
                base_obstacles=base_obstacles,
                plane_layer_idx=plane_layer_idx,
                routing_layers=routing_layers,
                config=config,
                bounds=zone_bounds,
                net_vias=net_vias,
                max_track_width=max_track_width,
                min_track_width=min_track_width,
                max_iterations=min(max_iterations * 5, 1_000_000),
                coord=coord,
                verbose=verbose,
                router=plane_router,
                pcb_data=_work_pcb,
                net_id=net_id,
                open_ok_i=_open_ok_i,
                open_ok_j=_open_ok_j,
            )

        # Last resort (#217 castor +3.3VA): the corridor between two regions
        # can be narrower than REPAIR_MIN_TRACK_WIDTH while still fitting the
        # run's own signal --track-width (Andy hand-bridged the failing edge
        # at exactly 0.127). The base map's keep-outs are stamped at
        # min_track_width, so a narrower attempt needs a map stamped at the
        # narrow width -- built lazily once per net and kept in sync with the
        # connections already added this loop. A narrow bridge beats a split
        # plane.
        if result is None and config.track_width < min_track_width - 1e-9:
            # GitHub #17: on power nets whose class/power width exceeds config.track_width,
            # try the net's power width (and intermediate widths) before ever dropping to
            # a thin signal hairline.
            _pl_layer18 = (routing_layers[plane_layer_idx]
                           if 0 <= plane_layer_idx < len(routing_layers) else '')
            _net_pw17 = (config.get_net_track_width(net_id, _pl_layer18)
                         if hasattr(config, 'get_net_track_width') else config.track_width)
            _narrow_max = max(config.track_width, min(min_track_width, _net_pw17))
            if narrow_obstacles is None:
                print(f"{YELLOW}narrow-map{RESET} ", end="", flush=True)
                narrow_obstacles, _ = build_base_obstacles(
                    exclude_net_ids={net_id},
                    routing_layers=routing_layers,
                    pcb_data=pcb_data,
                    config=config,
                    track_width=config.track_width,
                    track_via_clearance=track_via_clearance,
                    hole_to_hole_clearance=hole_to_hole_clearance)
                for (_rp, _vp, _tw) in routes_added_replay:
                    add_route_to_obstacles(
                        narrow_obstacles, _rp, _vp, layer_map, _tw,
                        config.clearance, track_via_clearance, config,
                        hole_to_hole_clearance)
            print(f"{YELLOW}narrow-width {config.track_width:.3f}..{_narrow_max:.3f}{RESET} ",
                  end="", flush=True)
            result, track_width, open_space_via, _ = _try_route_between_regions(
                full_i, full_j,
                base_obstacles=narrow_obstacles,
                plane_layer_idx=plane_layer_idx,
                routing_layers=routing_layers,
                config=config,
                bounds=zone_bounds,
                net_vias=net_vias,
                max_track_width=_narrow_max,
                min_track_width=config.track_width,
                max_iterations=min(max_iterations * 5, 1_000_000),
                coord=coord,
                verbose=verbose,
                router=plane_router,
                pcb_data=_work_pcb,
                net_id=net_id,
                open_ok_i=_open_ok_i,
                open_ok_j=_open_ok_j,
            )

        if result is None:
            print(f"{RED}FAILED{RESET}")
            routes_failed += 1
            # Gate this pair behind the distance-shrink retry policy and try
            # the next-closest pair -- the two blobs may still connect
            # through different partners (the old frozen MST lost the tree
            # edge outright).
            _key = frozenset((root_i, root_j))
            _prev = failed_at.get(_key)
            failed_at[_key] = (dist if _prev is None else min(dist, _prev[0]),
                              1 if _prev is None else _prev[1] + 1)
            comp_strikes[root_i] = comp_strikes.get(root_i, 0) + 1
            comp_strikes[root_j] = comp_strikes.get(root_j, 0) + 1
            fail_budget -= 1
            if verbose:
                print(f"      Tried {len(seed_i)}x{len(seed_j)} seed + full + open-space combinations, no path found")
            continue

        route_points, via_positions = result
        # Collapse same-layer collinear grid steps into long segments (the
        # oracle's emission got this; joins shipped raw 0.05mm stubs). Via
        # positions stay as vertices.
        from kicad_oracle import _merge_collinear
        route_points = _merge_collinear(
            route_points,
            keep={(round(vx, 3), round(vy, 3)) for vx, vy in via_positions})

        # COINCIDENT PAIR: the A* reached a target cell from a source cell in
        # ZERO steps, so one grid cell on one layer is claimed by BOTH
        # components' seed sets -- typically because the model split ONE piece
        # of copper (overlapping same-net zones on a layer are labelled per
        # zone, so a patch pour inside a board-wide pour becomes a second
        # component over the same fill). Merge and emit NOTHING: a zero-length
        # strap is not copper, and the old path reported it as UNVERIFIED
        # "ends=None/None", which burned the pair's whole try allowance and
        # left the phantom region in the tally forever (neo6502 GND).
        #
        # A shared seed CELL is not by itself proof of shared copper: seed
        # lists also carry earlier straps' vertices (layer-stripped) and a
        # gated open-space point, and two seeds within one grid step quantize
        # together. So demand the meeting point be STRICT material for BOTH
        # components before fusing them -- otherwise fall through to the
        # endpoint verification, which refuses and re-queues the pair. Merging
        # on the weaker evidence would be exactly the silent false "joined"
        # that #479's verification exists to stop.
        if len(route_points) < 2:
            _mp = route_points[0] if route_points else None
            if _mp is not None and _on_material(root_i, _mp, strict=True) \
                    and _on_material(root_j, _mp, strict=True):
                print(f"{GREEN}COINCIDENT{RESET} (same copper at "
                      f"({_mp[0]:.2f},{_mp[1]:.2f}) -- merged, no join needed)")
                routes_coincident += 1
                _merge_components(root_i, root_j, route_points)
                continue

        # ENDPOINT VERIFICATION (#479 duodyne): join success was previously
        # self-reported by the A* against its obstacle map -- the open-space
        # fallback in particular drops a via at "the most open point near the
        # centroid", which is open, not necessarily ON the region's fill, so
        # 5 of duodyne's 23 joins shipped dangling vias/stubs while Prim
        # recorded the pair as merged (7 pad islands reached the gate
        # floating behind an all-OK report). Require each strap end to land
        # on its component's MATERIAL (see _on_material above the loop). An
        # unverified join is a FAILED join: no copper is emitted and the pair
        # re-enters the retry policy.
        _verified = False
        if len(route_points) >= 2:
            _e0, _e1 = route_points[0], route_points[-1]
            _verified = ((_on_material(root_i, _e0)
                          and _on_material(root_j, _e1))
                         or (_on_material(root_i, _e1)
                             and _on_material(root_j, _e0)))
        if not _verified and os.environ.get('KRT_JOIN_VERIFY_DEBUG'):
            def _dbg(_root, _pt):
                if _pt is None:
                    return 'pt=None'
                _keys = comp_islands.get(_root)
                _hits = []
                for _lay, _ms in _join_models.items():
                    for _m in _ms:
                        _c = _m.query_component(_pt[0], _pt[1],
                                                size=min_track_width)
                        if _c is not None and _c > 0:
                            _hits.append((_lay, id(_m), _c,
                                          (id(_m), _c) in (_keys or ())))
                _gx, _gy = cell_coord.to_grid(_pt[0], _pt[1])
                _cs = comp_cells.get(_root, ())
                _cellhit = any((_gx + _dx, _gy + _dy) in _cs
                               for _dx in (-1, 0, 1) for _dy in (-1, 0, 1))
                _arr = _comp_arr(_root)
                _dmin = None
                if _arr.size:
                    _dmin = float(np.sqrt(((_arr[:, 0] - _pt[0]) ** 2
                                           + (_arr[:, 1] - _pt[1]) ** 2).min()))
                return (f'root={_root} nkeys={len(_keys or ())} '
                        f'ncells={len(_cs)} npts={_arr.shape[0]} '
                        f'cellhit={_cellhit} dmin={_dmin} '
                        f'modelhits={_hits[:6]}')
            _d0, _d1 = (route_points[0], route_points[-1]) \
                if len(route_points) >= 2 else (None, None)
            print(f"\n      VERIFY-DEBUG pair=({root_i},{root_j}) dist={dist:.3f}"
                  f" pi={point_i} pj={point_j} npts={len(route_points)}")
            print(f"        e0 {_d0} vs i: {_dbg(root_i, _d0)}")
            print(f"        e0 {_d0} vs j: {_dbg(root_j, _d0)}")
            print(f"        e1 {_d1} vs i: {_dbg(root_i, _d1)}")
            print(f"        e1 {_d1} vs j: {_dbg(root_j, _d1)}")
            if len(route_points) < 6:
                print(f"        route={route_points}")
        if not _verified:
            _e0, _e1 = (route_points[0], route_points[-1]) \
                if len(route_points) >= 2 else (None, None)
            def _efmt(_e):
                return (f"({_e[0]:.2f},{_e[1]:.2f},{_e[2]})"
                        if _e is not None else "None")
            print(f"{RED}UNVERIFIED{RESET} (strap end misses region material"
                  f" -- treated as failed; ends={_efmt(_e0)}/{_efmt(_e1)})")
            routes_failed += 1
            # Terminal for this pair: the A* DID find a path -- its seeds
            # just aren't on real material (relaxed-validity or open-space
            # seeds), and a retry with a bigger budget re-finds the same
            # path. Burn the pair's full try allowance so the shrink-retry
            # gate never revives it; transitive merges can still connect
            # the two blobs through other partners.
            _key = frozenset((root_i, root_j))
            _prev = failed_at.get(_key)
            failed_at[_key] = (dist if _prev is None else min(dist, _prev[0]),
                              _MAX_PAIR_TRIES)
            comp_strikes[root_i] = comp_strikes.get(root_i, 0) + 1
            comp_strikes[root_j] = comp_strikes.get(root_j, 0) + 1
            fail_budget -= 1
            continue

        # Calculate actual route length
        route_length = 0.0
        for k in range(len(route_points) - 1):
            p1, p2 = route_points[k], route_points[k + 1]
            route_length += math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

        # Count layers used
        layers_used = set(p[2] for p in route_points)
        layer_info = f", {len(layers_used)} layer(s)" if len(layers_used) > 1 else ""
        total_vias = len(via_positions) + (1 if open_space_via else 0)
        via_info = f", {total_vias} via(s)" if total_vias > 0 else ""
        open_info = " (via open-space)" if open_space_via else ""

        print(f"{GREEN}OK{RESET} width={track_width:.2f}mm, length={route_length:.1f}mm, {len(route_points)-1} seg(s){layer_info}{via_info}{open_info}")

        _join_seg_start = len(segments)
        _join_via_start = len(vias)
        _join_net_vias_start = len(net_vias)

        # Generate segments from route points (with layer info)
        for k in range(len(route_points) - 1):
            p1, p2 = route_points[k], route_points[k + 1]
            # Only create segment if on same layer
            if p1[2] == p2[2]:
                segments.append({
                    'start': (p1[0], p1[1]),
                    'end': (p2[0], p2[1]),
                    'width': track_width,
                    'layer': p1[2],
                    'net_id': net_id
                })

        # Generate vias and add to net_vias for reuse by subsequent routes
        # Check against existing net_vias for both duplicates AND hole-to-hole clearance
        # Required minimum distance between via centers = via_drill + hole_to_hole_clearance
        min_via_distance = config.via_drill + hole_to_hole_clearance

        def _min_dist_to(ex, ey):
            # Drill-aware: a barrel entry's REAL drill (pad drills run 2-3x
            # via_drill) sets the h2h distance to it, not the via-via shortcut.
            other = net_via_drills.get(
                (round(ex, POSITION_DECIMALS), round(ey, POSITION_DECIMALS)),
                config.via_drill)
            return (config.via_drill + other) / 2 + hole_to_hole_clearance

        # #508 finding 14: a via suppressed below is a layer TRANSITION the
        # route depends on -- both layers' strap segments still ship, so
        # without its transition the strap is severed at that point (the
        # #479 verification checks only strap ENDS on region material, never
        # interior continuity). The nearby surviving via/barrel spans the
        # copper layers, but sits up to drill+h2h away: bridge the orphaned
        # transition point to the survivor on BOTH transition layers so the
        # electrical path survives the suppression.
        def _transition_layers(vx, vy):
            for _k in range(len(route_points) - 1):
                _p1, _p2 = route_points[_k], route_points[_k + 1]
                if (_p1[2] != _p2[2]
                        and abs(_p1[0] - vx) < 1e-6
                        and abs(_p1[1] - vy) < 1e-6):
                    return (_p1[2], _p2[2])
            return None

        def _bridge_to_survivor(vx, vy, sx, sy):
            if math.hypot(sx - vx, sy - vy) < 0.05:
                return  # touching: the barrel already carries the joint
            _tl = _transition_layers(vx, vy)
            if not _tl:
                return
            # This bridge is NOT a route_points leg, so wide_route_clear --
            # which only ever sees same-layer legs of the routed path -- never
            # saw it, and it is drawn on the TRANSITION layers, which are not
            # the layers the strap was routed and gated on. Measured on
            # zynq_ad9364: the strap ran on In1.Cu/In2.Cu (gated clear there),
            # while this bridge put a 0.8mm-wide, 0.057mm-long disc on F.Cu
            # straight through TX_D1_N -- a protected diff-pair member whose
            # copper is in the step's own input. Nine violations, and not
            # grazes: the copper OVERLAPS by up to 160um, a hard short.
            #
            # Two things are wrong and both are fixed here. The WIDTH: this
            # joint ties two barrels a fraction of a via apart, so the strap's
            # full width buys nothing electrically (the barrels dominate) and
            # only widens the keep-out -- cap it at the via diameter. And the
            # CHECK: run the same predicate the widening path uses, per layer,
            # narrowing to min_track_width before giving up.
            #
            # If no width is clear the bridge is SKIPPED on that layer rather
            # than drawn illegally. That can leave the strap's transition
            # unbridged (#508 finding 14) and the plane region split, which the
            # run reports -- strictly better than shipping copper shorted to a
            # signal net, which nothing downstream would have caught.
            # Floored at `min_track_width` (or at the strap's own width, when
            # the #217 last resort drew it narrower): the cap is about not
            # drawing a disc where a joint belongs, not about going under the
            # caller's declared minimum. Without the floor an advanced-tier via
            # (--via-size below min_track_width) would silently emit a bridge
            # thinner than the run asked for -- a narrowing with no disclosure,
            # which is not how this repo reports them (design_rules.narrowed).
            for _l in set(_tl):
                _w_ok = via_bridge_width(
                    [(vx, vy, _l), (sx, sy, _l)], track_width,
                    config.via_size, min_track_width, pcb_data, net_id, config)
                if _w_ok is None:
                    print(f"    via-suppression bridge on {_l} at "
                          f"({vx:.3f}, {vy:.3f}) SKIPPED: no width clears "
                          f"foreign copper (strap stays split here)")
                    continue
                segments.append({
                    'start': (vx, vy), 'end': (sx, sy),
                    'width': _w_ok, 'layer': _l, 'net_id': net_id})

        # First filter via_positions to remove vias too close to each other within this route
        filtered_via_positions = []
        for vx, vy in via_positions:
            _near = next(
                ((fx, fy) for fx, fy in filtered_via_positions
                 if math.sqrt((fx - vx)**2 + (fy - vy)**2) < min_via_distance),
                None)
            if _near is None:
                filtered_via_positions.append((vx, vy))
            else:
                _bridge_to_survivor(vx, vy, _near[0], _near[1])

        for vx, vy in filtered_via_positions:
            _near = next(
                ((ex, ey) for ex, ey in net_vias
                 if math.sqrt((ex - vx)**2 + (ey - vy)**2) < _min_dist_to(ex, ey)),
                None)
            if _near is None:
                vias.append({
                    'x': vx,
                    'y': vy,
                    'size': config.via_size,
                    'drill': config.via_drill,
                    'net_id': net_id
                })
                net_vias.append((vx, vy))  # Available for reuse
            else:
                _bridge_to_survivor(vx, vy, _near[0], _near[1])

        # Add open-space via if one was used and not too close to existing vias
        if open_space_via:
            _near = next(
                ((ex, ey) for ex, ey in net_vias
                 if math.sqrt((ex - open_space_via[0])**2
                              + (ey - open_space_via[1])**2)
                 < _min_dist_to(ex, ey)),
                None)
            if _near is None:
                vias.append({
                    'x': open_space_via[0],
                    'y': open_space_via[1],
                    'size': config.via_size,
                    'drill': config.via_drill,
                    'net_id': net_id
                })
                net_vias.append(open_space_via)
            else:
                # #508 finding 14: same orphaned-transition bridge as above.
                _bridge_to_survivor(open_space_via[0], open_space_via[1],
                                    _near[0], _near[1])

        # Codex P70-H3 & P70-M4: validate every emitted region-join segment, via,
        # open-space via, and via-suppression bridge against full DRU + geometric
        # rules BEFORE accepting the join, mutating obstacles, or staging narrowing counts!
        _join_cand_segs = segments[_join_seg_start:]
        _join_cand_vias = vias[_join_via_start:]
        _join_pre_segs = _work_segs if _work_pcb is not None else getattr(pcb_data, 'segments', None)
        _join_pre_vias = _work_vias if _work_pcb is not None else getattr(pcb_data, 'vias', None)
        _join_ok, _join_bad_why = validate_copper_against_rules(
            _join_cand_segs, _join_cand_vias, config, (_work_pcb or pcb_data),
            strict_sizes=bool(getattr(config, '_wave86_strict_sizes', False)),
            preserve_board_mins=bool(getattr(config, '_wave86_preserve_board_mins', False)),
            pre_segments=_join_pre_segs,
            pre_vias=_join_pre_vias,
            requested_min_width=min_track_width,
        )
        if not _join_ok:
            del segments[_join_seg_start:]
            del vias[_join_via_start:]
            del net_vias[_join_net_vias_start:]
            config._wave86_last_join_narrowing = None
            print(f"{RED}REJECTED{RESET} (DRU/rule check: {_join_bad_why})")
            routes_failed += 1
            _key_rej = frozenset((root_i, root_j))
            _prev_rej = failed_at.get(_key_rej)
            failed_at[_key_rej] = (dist if _prev_rej is None else min(dist, _prev_rej[0]),
                                   _MAX_PAIR_TRIES)
            comp_strikes[root_i] = comp_strikes.get(root_i, 0) + 1
            comp_strikes[root_j] = comp_strikes.get(root_j, 0) + 1
            continue
        # Incrementally add accepted route to base obstacles & debug history
        add_route_to_obstacles(
            base_obstacles, route_points, via_positions, layer_map,
            track_width, config.clearance, track_via_clearance, config,
            hole_to_hole_clearance
        )
        routes_added_replay.append((route_points, via_positions, track_width))
        if narrow_obstacles is not None:
            add_route_to_obstacles(
                narrow_obstacles, route_points, via_positions, layer_map,
                track_width, config.clearance, track_via_clearance, config,
                hole_to_hole_clearance
            )
        previous_routes.append([(p[0], p[1]) for p in route_points])
        _nar_meta_j = getattr(config, '_wave86_last_join_narrowing', None)
        config._wave86_last_join_narrowing = None
        if isinstance(_nar_meta_j, dict) and _join_cand_segs:
            _req_m_j = float(_nar_meta_j.get('requested', 0.0) or 0.0)
            _by_deliv_j = {}
            for _js in _join_cand_segs:
                _jw = round(float(_js.get('width', 0.0) or 0.0), 6)
                if _jw < _req_m_j - 1e-9:
                    _st_p = _js['start']
                    _en_p = _js['end']
                    _p0 = (round(float(_st_p[0]), 6), round(float(_st_p[1]), 6))
                    _p1 = (round(float(_en_p[0]), 6), round(float(_en_p[1]), 6))
                    _sk = (int(_js.get('net_id') or 0), str(_js.get('layer') or ''), min(_p0, _p1), max(_p0, _p1), _jw)
                    _by_deliv_j.setdefault(_jw, []).append(_sk)
            if _by_deliv_j:
                _stg_rj = getattr(config, '_wave86_staged_join_narrowing', None)
                if not isinstance(_stg_rj, list):
                    _stg_rj = []
                    config._wave86_staged_join_narrowing = _stg_rj
                for _dw_j, _sks_j in _by_deliv_j.items():
                    _stg_rj.append({
                        'net_id': _nar_meta_j['net_id'],
                        'kind': 'track_width',
                        'requested': _req_m_j,
                        'delivered': _dw_j,
                        'site': _nar_meta_j['site'],
                        'count': len(_sks_j),
                        'seg_keys': list(_sks_j),
                        'net_name': _nar_meta_j.get('net_name'),
                    })
        if _work_pcb is not None:
            from kicad_parser import Segment as _WSeg, Via as _WVia
            for _sd in segments[_work_seg_sync:]:
                _work_segs.append(_WSeg(
                    start_x=_sd['start'][0], start_y=_sd['start'][1],
                    end_x=_sd['end'][0], end_y=_sd['end'][1],
                    width=_sd['width'], layer=_sd['layer'], net_id=_sd['net_id'],
                ))
            _work_seg_sync = len(segments)
            for _vd in vias[_work_via_sync:]:
                _work_vias.append(_WVia(
                    x=_vd['x'], y=_vd['y'],
                    size=_vd['size'], drill=_vd['drill'],
                    layers=['F.Cu', 'B.Cu'], net_id=_vd['net_id'],
                ))
            _work_via_sync = len(vias)
        routes_added += 1
        _merge_components(root_i, root_j, route_points)

    # Summary for this net
    _coin_note = (f", {routes_coincident} coincident pair(s) merged without copper"
                  if routes_coincident else "")
    if routes_failed > 0:
        print(f"  {YELLOW}Result: {routes_added}/{planned} join(s) succeeded, {routes_failed} attempt(s) failed{_coin_note}{RESET}")
    elif routes_added > 0 or routes_coincident:
        print(f"  {GREEN}Result: All {routes_added} route(s) succeeded{_coin_note}{RESET}")

    return segments, vias, routes_added, previous_routes, connectivity_paths


def via_bridge_width(leg, track_width, via_size, min_track_width,
                     pcb_data, net_id, config):
    """Width for a via-suppression bridge on one layer, or None to skip it.

    When two vias on a region-join strap land closer than
    `via_drill + hole_to_hole`, one is suppressed and a bridge joins the
    orphaned transition to the survivor -- on BOTH transition layers (#508
    finding 14), so the strap is not severed there.

    Two things this decides, both of which the bridge used to get wrong:

    WIDTH. It was drawn at the strap's full `track_width`. The joint ties two
    barrels a fraction of a via apart, so the strap width buys nothing
    electrically (the barrels dominate) and only widens the keep-out. Measured
    on zynq_ad9364: a 0.057mm bridge at 0.8mm put a disc on F.Cu straight
    through TX_D1_N -- a protected diff-pair member whose copper is in the
    step's own INPUT -- overlapping by up to 160um. Nine segment-segment
    violations, and shorts rather than grazes. Capped at the via diameter, and
    FLOORED at `min_track_width` so an advanced-tier via cannot silently emit a
    bridge thinner than the run asked for -- or at the strap's own width when
    that is narrower. The #217 last resort draws a strap at the run's
    --track-width when its corridor refuses `min_track_width`; holding that
    strap's bridge to `min_track_width` asked the same corridor for the width
    it had just refused, so the bridge was skipped and the plane left split
    (#1112). The run's own track width is not thinner than the run asked for.

    CLEARANCE. The bridge is not a `route_points` leg, so `wide_route_clear` --
    which only ever sees same-layer legs of the routed path -- never saw it,
    and it lands on the TRANSITION layers, which are not the layers the strap
    was routed and gated on. It now runs the same predicate, per layer,
    narrowing to `min_track_width` before giving up.

    Returns None when no width clears. The caller skips that layer rather than
    drawing illegal copper: the strap's transition may then be unbridged and
    the region stays split, which the run reports -- strictly better than
    copper shorted to a signal net, which nothing downstream catches.
    """
    floor = (min(min_track_width, track_width) if track_width > 0
             else min_track_width)
    cap = max(floor, min(track_width, via_size))
    for w in (cap, floor):
        if w <= 0:
            continue
        if pcb_data is None or net_id is None or wide_route_clear(
                leg, w, pcb_data, net_id, config):
            return w
    return None


def wide_route_clear(route_points, width, pcb_data, net_id, config,
                     board_edge_clearance=None):
    """True iff every same-layer leg of `route_points`, emitted at `width`,
    keeps the required clearance from foreign copper, the board edge, and
    NPTH drills.

    Why: the width UPGRADE re-routes an already-validated narrow strap at a
    wider width with an obstacle margin -- but source/target seed cells are
    exemption-cleared (clone_fresh), so upgraded copper anchored on a seed
    can bulge into a keep-out the narrow route never touched (orangecrab:
    0.8mm oracle straps overlapping RAM vias by 0.29mm; crkbd: 22 repair
    straps 0.05mm inside the board edge band). The upgrade is OPTIONAL
    copper -- callers reject it on any conflict and keep the narrow route.
    Checks (same geometry as check_drc): foreign vias (all layers), foreign
    same-layer segments, pads (exact rotated-rect distance + local
    override), Edge.Cuts rings incl. cutouts, NPTH drill floors."""
    import math
    from check_drc import (segment_to_rect_distance, _into_pad_frame,
                           board_edge_geometry,
                           _segment_to_rings_distance)
    from kicad_parser import pad_drill_circles
    half = width / 2.0
    EPS = 1e-4

    def _seg_pt(x1, y1, x2, y2, px, py):
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - x1) * dx
                                                   + (py - y1) * dy) / L2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    from geometry_utils import segments_intersect as _segs_intersect

    def _seg_seg(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
        if _segs_intersect(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
            return 0.0
        return min(_seg_pt(ax1, ay1, ax2, ay2, bx1, by1),
                   _seg_pt(ax1, ay1, ax2, ay2, bx2, by2),
                   _seg_pt(bx1, by1, bx2, by2, ax1, ay1),
                   _seg_pt(bx1, by1, bx2, by2, ax2, ay2))

    legs = []
    for k in range(len(route_points) - 1):
        x1, y1, l1 = route_points[k]
        x2, y2, l2 = route_points[k + 1]
        if l1 != l2 or (abs(x1 - x2) < 1e-9 and abs(y1 - y2) < 1e-9):
            continue
        legs.append((x1, y1, x2, y2, l1))
    if not legs:
        return True

    rings, _outer, _cuts = board_edge_geometry(pcb_data.board_info)
    edge_clr = board_edge_clearance
    if edge_clr is None:
        edge_clr = getattr(config, 'board_edge_clearance', 0.0) or 0.0

    # Wave 41A: Reuse digest-validated 4mm copper & pad spatial grids instead of
    # allocating 13 full-board NumPy arrays on every single-leg wide_route_clear call.
    from plane_fill_model import _get_pfm_copper_grid, _PFM_GRID_CELL
    seg_grid, via_grid, max_sr, max_vr = _get_pfm_copper_grid(pcb_data)
    pad_grid, max_plocal, all_pad_nids = _get_prc_pad_grid(pcb_data)
    _inv = 1.0 / _PFM_GRID_CELL
    _floor = math.floor

    from clearance_core import (
        effective_pair_clearance as _cc_pair_clr,
        segment_violates_rule_area_keepouts as _cc_seg_ko_bad,
    )

    _pclr_memo = {}
    def _pair_clr(other_nid, layer, kind='layer'):
        _k = (other_nid, layer, kind)
        _v = _pclr_memo.get(_k)
        if _v is None:
            _v = _cc_pair_clr(config, pcb_data, net_id, other_nid, layer=layer, kind=kind)
            _pclr_memo[_k] = _v
        return _v

    # Collect all net IDs that could carry a non-default clearance rule (O(nets),
    # not O(24k segments/vias/pads)); net 0 covers all default-class nets.
    _cand_clr_nids = {0}
    _nets_d = getattr(pcb_data, 'nets', None)
    if _nets_d:
        _cand_clr_nids.update(_nets_d.keys())
    if all_pad_nids:
        _cand_clr_nids.update(all_pad_nids)
    _nc_d = getattr(config, 'net_clearances', None)
    if _nc_d:
        _cand_clr_nids.update(_nc_d.keys())
    _pw_d = getattr(pcb_data, '_pairwise_clearances', None)
    if _pw_d:
        for _pk in _pw_d:
            if isinstance(_pk, dict):
                _ga = _pk.get('group_a')
                if _ga:
                    _cand_clr_nids.update(_ga)
                _gb = _pk.get('group_b')
                if _gb:
                    _cand_clr_nids.update(_gb)
            elif isinstance(_pk, (tuple, frozenset, set)):
                _cand_clr_nids.update(_pk)
            else:
                _cand_clr_nids.add(_pk)
    for _pair_attr in ('coupled_pair_clearances', 'track_partner_clearances'):
        _pd_map = getattr(config, _pair_attr, None)
        if _pd_map:
            for _pk in _pd_map:
                if isinstance(_pk, (tuple, frozenset, set)):
                    _cand_clr_nids.update(_pk)
                else:
                    _cand_clr_nids.add(_pk)
    _cand_clr_nids.discard(net_id)

    def _max_layer_clearance(layer):
        """Upper bound of pair clearance over every foreign net class/rule."""
        best = _pair_clr(0, layer)
        for nid in _cand_clr_nids:
            c = _pair_clr(nid, layer)
            if c > best:
                best = c
        return best

    _clr_max_by_layer = {}
    _trk = getattr(config, 'track_clearances', None) or {}
    _trk_max = max(_trk.values()) if _trk else 0.0
    _tpc = getattr(config, 'track_partner_clearances', None) or {}
    if _tpc:
        _trk_max = max(_trk_max, max(_tpc.values()))
    _cpc = getattr(config, 'coupled_pair_clearances', None) or {}
    if _cpc:
        for _cpv in _cpc.values():
            if isinstance(_cpv, dict):
                _tmap = _cpv.get('track')
                if isinstance(_tmap, dict) and _tmap:
                    _trk_max = max(_trk_max, max(_tmap.values()))
    _rules = getattr(config, 'rules', None)
    _board_min_clr = (
        (_rules.board_min.get('min_clearance', 0.0) or 0.0)
        if _rules is not None and getattr(_rules, 'board_min', None)
        else 0.0
    )
    _hole_clr = resolve_hole_clearance(pcb_data, config)
    from sense_branch import protected_branches, terminal_sense_dist
    _sense_live = bool(protected_branches(pcb_data, net_id))
    _npth_bound = max(config.clearance, defaults.NPTH_TO_TRACK_CLEARANCE, _hole_clr)

    for (x1, y1, x2, y2, layer) in legs:
        if _cc_seg_ko_bad(pcb_data, config, net_id, x1, y1, x2, y2, layer, width, eps=EPS):
            return False
        bb = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        if _sense_live and terminal_sense_dist(
                pcb_data, net_id, x1, y1, x2, y2, layer, half) < half + \
                _pair_clr(net_id, layer) - EPS:
            return False
        clr_max = _clr_max_by_layer.get(layer)
        if clr_max is None:
            clr_max = _max_layer_clearance(layer)
            _clr_max_by_layer[layer] = clr_max

        if via_grid:
            _vrad = half + max_vr + clr_max
            _vx0 = _floor((bb[0] - _vrad) * _inv)
            _vx1 = _floor((bb[2] + _vrad) * _inv)
            _vy0 = _floor((bb[1] - _vrad) * _inv)
            _vy1 = _floor((bb[3] + _vrad) * _inv)
            _seen_v = set() if (_vx1 > _vx0 or _vy1 > _vy0) else None
            for _cx in range(_vx0, _vx1 + 1):
                for _cy in range(_vy0, _vy1 + 1):
                    _vb = via_grid.get((_cx, _cy))
                    if not _vb:
                        continue
                    for _idx, v, _vnid, _vx, _vy, _vr0 in _vb:
                        if _vnid == net_id:
                            continue
                        if _seen_v is not None:
                            if _idx in _seen_v:
                                continue
                            _seen_v.add(_idx)
                        req = half + v.size / 2.0 + _pair_clr(_vnid, layer)
                        if not (bb[0] - req <= _vx <= bb[2] + req
                                and bb[1] - req <= _vy <= bb[3] + req):
                            continue
                        if _seg_pt(x1, y1, x2, y2, _vx, _vy) < req - EPS:
                            return False

        if seg_grid:
            _srad = half + max_sr + max(clr_max, _trk_max)
            _sx0 = _floor((bb[0] - _srad) * _inv)
            _sx1 = _floor((bb[2] + _srad) * _inv)
            _sy0 = _floor((bb[1] - _srad) * _inv)
            _sy1 = _floor((bb[3] + _srad) * _inv)
            _seen_s = set() if (_sx1 > _sx0 or _sy1 > _sy0) else None
            for _cx in range(_sx0, _sx1 + 1):
                for _cy in range(_sy0, _sy1 + 1):
                    _sb = seg_grid.get((layer, _cx, _cy))
                    if not _sb:
                        continue
                    for _idx, s, _snid, _bx0, _bx1, _by0, _by1, _sr0 in _sb:
                        if _snid == net_id:
                            continue
                        if _seen_s is not None:
                            if _idx in _seen_s:
                                continue
                            _seen_s.add(_idx)
                        req = half + s.width / 2.0 + _pair_clr(_snid, layer, kind='track')
                        if not (bb[0] - req <= _bx1 and _bx0 <= bb[2] + req
                                and bb[1] - req <= _by1 and _by0 <= bb[3] + req):
                            continue
                        if _seg_seg(x1, y1, x2, y2, s.start_x, s.start_y,
                                    s.end_x, s.end_y) < req - EPS:
                            return False

        if pad_grid:
            _prad = half + max(max_plocal, _board_min_clr, clr_max, _npth_bound)
            _px0 = _floor((bb[0] - _prad) * _inv)
            _px1 = _floor((bb[2] + _prad) * _inv)
            _py0 = _floor((bb[1] - _prad) * _inv)
            _py1 = _floor((bb[3] + _prad) * _inv)
            _seen_p = set() if (_px1 > _px0 or _py1 > _py0) else None
            _p_cands = []
            for _cx in range(_px0, _px1 + 1):
                for _cy in range(_py0, _py1 + 1):
                    _pb = pad_grid.get((_cx, _cy))
                    if not _pb:
                        continue
                    for _idx, p, _pnid, _p_net_id in _pb:
                        if _pnid == net_id:
                            continue
                        if _seen_p is not None:
                            if _idx in _seen_p:
                                continue
                            _seen_p.add(_idx)
                        _p_cands.append((p, _p_net_id))
        else:
            _p_cands = ()
        for p, _p_net_id in _p_cands:
            if True:
                on_layer = ('*.Cu' in p.layers or layer in p.layers)
                is_th = bool(p.drill and p.drill > 0)
                if p.pad_type != 'np_thru_hole' and (on_layer or is_th):
                    clr = config.pad_override_clearance(
                        _pair_clr(_p_net_id, layer),
                        p)
                    pext = max(p.size_x, p.size_y) / 2.0
                    req = half + pext + clr
                    if (bb[0] - req <= p.global_x <= bb[2] + req
                            and bb[1] - req <= p.global_y <= bb[3] + req):
                        sx, sy, ex, ey = x1, y1, x2, y2
                        rot = getattr(p, 'rect_rotation', 0.0) or 0.0
                        if rot:
                            rad = math.radians(rot)
                            cr, sr = math.cos(rad), math.sin(rad)
                            sx, sy = _into_pad_frame(sx, sy, p, cr, sr)
                            ex, ey = _into_pad_frame(ex, ey, p, cr, sr)
                        d, _ = segment_to_rect_distance(
                            sx, sy, ex, ey, p.global_x, p.global_y,
                            p.size_x / 2.0, p.size_y / 2.0, 0.0)
                        if d < half + clr - EPS:
                            return False
                if is_th:
                    npth_clr = max(config.clearance,
                                   defaults.NPTH_TO_TRACK_CLEARANCE,
                                   _hole_clr) \
                        if p.pad_type == 'np_thru_hole' else None
                    if npth_clr is not None:
                        for hx, hy, hdia in pad_drill_circles(p):
                            req = half + hdia / 2.0 + npth_clr
                            if _seg_pt(x1, y1, x2, y2, hx, hy) < req - EPS:
                                return False
        if rings and edge_clr > 0:
            if _segment_to_rings_distance(x1, y1, x2, y2, rings) \
                    < half + edge_clr - EPS:
                return False
    return True


def build_base_obstacles(
    exclude_net_ids: Set[int],
    routing_layers: List[str],
    pcb_data: PCBData,
    config: GridRouteConfig,
    track_width: float,
    track_via_clearance: float,
    hole_to_hole_clearance: float = 0.3,
    proximity_radius: float = 3.0,
    proximity_cost: float = 2.0,
    guard_track_width: Optional[float] = None,
) -> Tuple[GridObstacleMap, Dict[str, int]]:
    """
    Build base obstacle map with all static obstacles, excluding specified nets.

    Args:
        exclude_net_ids: Set of net IDs to exclude from obstacles (the plane nets being routed)
        routing_layers: List of layer names available for routing
        pcb_data: PCB data
        config: Routing configuration
        track_width: Track width for clearance calculations
        track_via_clearance: Clearance from tracks to vias
        hole_to_hole_clearance: Minimum clearance between drill holes (mm)
        proximity_radius: Radius for proximity costs
        proximity_cost: Cost multiplier for proximity

    Returns:
        Tuple of (obstacle_map, layer_map)
    """
    coord = GridCoord(config.grid_step)
    # Half-cell discretization cushion (matches build_via_obstacle_map /
    # build_routing_obstacle_map): the keep-out cells are grid-snapped, but the
    # router's own connection/merge geometry can land OFF grid between cells, so
    # without this margin an off-grid connector segment grazes foreign copper
    # sub-cell (issue #173). Far smaller than the old flat 0.8mm over-block.
    cushion = config.grid_step / 2

    num_layers = len(routing_layers)
    layer_map = {layer: idx for idx, layer in enumerate(routing_layers)}
    _has_pw_bbo = bool(getattr(pcb_data, '_pairwise_clearances', None))
    _pw_bbo = None
    if _has_pw_bbo:
        from pairwise_clearances import pair_min_clearance as _pw_bbo

    from clearance_core import effective_pair_clearance as _cc_bbo_pair_clr

    def _bbo_clr(other_nid, layer=None, kind='layer'):
        if not exclude_net_ids:
            return _cc_bbo_pair_clr(config, pcb_data, None, other_nid, layer=layer, kind=kind)
        c = 0.0
        for _eid in exclude_net_ids:
            v = _cc_bbo_pair_clr(config, pcb_data, _eid, other_nid, layer=layer, kind=kind)
            if v > c:
                c = v
        return c

    obstacles = GridObstacleMap(num_layers)

    # Block other nets' vias (issue #173 parity with route.py): a foreign via
    # blocks TRACK routing within foreign_via_radius + our_track_half + clearance
    # on every layer, and new-VIA placement within foreign_via_radius +
    # our_via_radius + clearance -- both scaling with the foreign via's ACTUAL
    # size. The old code used a single flat track_via_clearance constant (0.8mm)
    # for all vias, which over-blocked typical vias, ignored their real size, and
    # added no copper via-via placement clearance. our_track_half uses track_width
    # (== min connection width): the region router routes at the min width against
    # this base map and adds its own extra margin when it widens.
    # #434: price each foreign net at config.obstacle_clearance(net_id) --
    # max(run clearance, that net's netclass clearance) -- so repair copper
    # honors KiCad's pairwise max(classA, classB) like batch_route does
    # (cparti: repair joins landed 0.2mm from SMA-class copper whose class
    # demands 0.35). Group by (size, clearance) so batching stays intact;
    # all-Default boards collapse to the old single-clearance groups.
    foreign_centers_by_size: Dict[Tuple[float, float], List[Tuple[int, int]]] = {}
    for via in pcb_data.vias:
        if via.net_id in exclude_net_ids:
            continue
        # #498: one grouped value stamps ALL layers here, so take the stack max
        # -- conservative on relaxed layers (over-blocks a repair join near a
        # foreign via), never under the rule on tightened ones.
        _clr = _bbo_clr(via.net_id, kind='stack')
        foreign_centers_by_size.setdefault((via.size, _clr), []).append(
            coord.to_grid(via.x, via.y))
    for (vsize, _clr), centers in foreign_centers_by_size.items():
        track_keepout_mm = vsize / 2 + track_width / 2 + _clr + cushion
        track_offs = _precompute_circle_offsets((track_keepout_mm / coord.grid_step) ** 2)
        for layer_idx in range(num_layers):
            _batch_block_circles_cell(obstacles, centers, track_offs, layer_idx)
        via_keepout_mm = vsize / 2 + config.via_size / 2 + _clr + cushion
        via_offs = _precompute_circle_offsets((via_keepout_mm / coord.grid_step) ** 2)
        _batch_block_circles_via(obstacles, centers, via_offs)

    # Add proximity costs around other nets' vias (on all layers)
    proximity_radius_grid = coord.to_grid_dist(proximity_radius)
    proximity_cost_grid = config.cell_cost(proximity_cost)

    all_other_vias = []
    for via in pcb_data.vias:
        if via.net_id not in exclude_net_ids:
            gx, gy = coord.to_grid(via.x, via.y)
            all_other_vias.append((gx, gy))

    if all_other_vias:
        obstacles.add_stub_proximity_costs_batch(
            all_other_vias,
            proximity_radius_grid,
            proximity_cost_grid
        )

    # Block via placement near ALL vias (including same-net) for hole-to-hole
    # clearance, using each EXISTING via's actual drill: required centre distance
    # is existing_drill/2 + new_drill/2 + h2h, not the equal-drill shortcut
    # h2h + config.via_drill, which let a 0.15-drill repair via land 0.354mm from
    # a 0.3-drill stitching via (needs 0.425 -- issue #274).
    # Via reuse is handled separately by snapping routes to existing vias
    via_centers_by_radius: Dict[int, List[Tuple[int, int]]] = {}
    for via in pcb_data.vias:
        vdrill = via.drill if via.drill and via.drill > 0 else config.via_drill
        r = max(1, coord.to_grid_dist_safe(
            hole_to_hole_clearance + vdrill / 2 + config.via_drill / 2))
        via_centers_by_radius.setdefault(r, []).append(coord.to_grid(via.x, via.y))
    for radius, centers in via_centers_by_radius.items():
        hole_circle_offsets = _precompute_circle_offsets(radius * radius)
        _batch_block_circles_via(obstacles, centers, hole_circle_offsets)

    # Block via placement near ALL through-hole pad holes (including same-net)
    # Via reuse at pads is handled separately by snapping routes to pad positions
    # Group pads by clearance radius for batch processing
    pad_centers_by_radius: Dict[int, List[Tuple[int, int]]] = {}
    for pad_net_id, pads in pcb_data.pads_by_net.items():
        for pad in pads:
            # Any drilled pad: PTH barrels AND NPTH mounting holes (which often
            # list only *.Mask) -- the drill goes through every layer (#268).
            # A milled SLOT drill is a capsule, not a round hole: sample it as
            # circles along its axis (pad_drill_circles) so the whole slot is
            # kept clear, not just a circle at its centre. Round drills yield one
            # circle == the old behaviour.
            if pad.drill > 0:
                for hx, hy, hdia in pad_drill_circles(pad):
                    gx, gy = coord.to_grid(hx, hy)
                    r_grid = max(1, coord.to_grid_dist_safe(
                        hole_to_hole_clearance + hdia / 2 + config.via_drill / 2))
                    pad_centers_by_radius.setdefault(r_grid, []).append((gx, gy))

    for radius, centers in pad_centers_by_radius.items():
        pad_circle_offsets = _precompute_circle_offsets(radius * radius)
        _batch_block_circles_via(obstacles, centers, pad_circle_offsets)

    # Block existing segments from other nets on each layer
    # Also block vias along segments (vias span all layers, so can't place via where segment exists)
    for seg in pcb_data.segments:
        if seg.net_id in exclude_net_ids:
            continue
        layer_idx = layer_map.get(seg.layer)
        _seg_clr = _bbo_clr(seg.net_id, layer=seg.layer, kind='layer')
        if layer_idx is None:
            # Copper on a layer OUTSIDE routing_layers (repair joins route on
            # the plane layers only): tracks cannot go there, but a repair
            # via is a THROUGH via whose annulus spans the whole stack, so it
            # must still respect it (audit H8; obstacle_map.py grew the same
            # guard for butterstick DQ11). Stamp the via keep-out only.
            if seg.layer.endswith('.Cu'):
                via_seg_expansion_mm = (config.via_size / 2 + seg.width / 2
                                        + _seg_clr + cushion)
                _block_segment_via_obstacle(obstacles, seg, coord,
                                            via_seg_expansion_mm)
            continue
        # #1135: the track stamp also takes the .kicad_dru track-to-track rule
        # (#735, raise-only; the via stamp below does not -- it binds tracks)
        seg_expansion_mm = (track_width / 2 + seg.width / 2
                            + _bbo_clr(seg.net_id, layer=seg.layer, kind='track')
                            + cushion)
        _block_segment_obstacle(obstacles, seg, coord, layer_idx, seg_expansion_mm)
        # Also block vias along this segment - must include segment width for proper clearance
        via_seg_expansion_mm = config.via_size / 2 + seg.width / 2 + _seg_clr + cushion
        _block_segment_via_obstacle(obstacles, seg, coord, via_seg_expansion_mm)

    # Block pads from non-plane nets on their respective layers
    # (plane net pads are excluded here - they're anchors; other plane nets' pads
    # will be blocked per-net in route_disconnected_regions)
    npth_holes = []  # (x, y, drill) of no-copper holes -> NPTH track keep-out
    for pad_net_id, pads in pcb_data.pads_by_net.items():
        if pad_net_id in exclude_net_ids:
            continue
        for pad in pads:
            # NPTH mounting holes have NO copper (even when the library lists
            # *.Cu): the pad-rect block below would only enforce the routing
            # clearance, but copper must stay the NPTH-to-track fab floor from
            # the DRILL (issue #268) -- handled by the drill keep-out after
            # this loop instead.
            if pad.drill > 0 and not _pad_has_copper(pad):
                npth_holes.append((pad.global_x, pad.global_y, pad.drill))
                continue
            # Determine which layers this pad is on
            pad_layers_on = []
            # #1046: the shared token expansion, so an F&B.Cu pad is seen.
            _exp = _expand_pad_layers(pad.layers, list(layer_map.keys()))
            if len(_exp) == num_layers:
                pad_layers_on = list(range(num_layers))
            else:
                for pl in _exp:
                    if pl in layer_map:
                        pad_layers_on.append(layer_map[pl])

            # A pad with copper only OUTSIDE routing_layers (an F.Cu SMD pad
            # while repair joins route the inner plane layers) can't collide
            # with tracks, but a repair THROUGH via's outer annulus can still
            # land on it (audit H8) -- fall through to the via block below
            # whenever the pad has copper anywhere on the stack.
            if not pad_layers_on and not any(
                    pl.endswith('.Cu') for pl in pad.layers):
                continue

            # Block rectangular area around pad with clearance for track routing.
            # Honor a per-pad local clearance override (fiducial keep-clear etc.)
            # and the pad net's netclass clearance (#434 cross-class).
            # #498: one value stamps every layer the pad is on -> max over the
            # pad's per-layer resolution (conservative on relaxed layers).
            _pls = [l for l in (pad.layers or [])
                    if l.endswith('.Cu') and l != '*.Cu']
            if '*.Cu' in (pad.layers or []) or not _pls:
                _pc = _bbo_clr(pad_net_id, kind='stack')
            else:
                _pc = max(_bbo_clr(pad_net_id, layer=l, kind='layer') for l in _pls)
            pad_clr = config.pad_override_clearance(_pc, pad)
            pad_expansion_mm = track_width / 2 + pad_clr + cushion
            half_w, half_h = pad_rect_halfspan(pad, pad_expansion_mm)
            min_gx, _ = coord.to_grid(pad.global_x - half_w, 0)
            max_gx, _ = coord.to_grid(pad.global_x + half_w, 0)
            _, min_gy = coord.to_grid(0, pad.global_y - half_h)
            _, max_gy = coord.to_grid(0, pad.global_y + half_h)
            gx_range = np.arange(min_gx, max_gx + 1, dtype=np.int32)
            gy_range = np.arange(min_gy, max_gy + 1, dtype=np.int32)
            if gx_range.size > 0 and gy_range.size > 0:
                gx_grid, gy_grid = np.meshgrid(gx_range, gy_range)
                rect_cells = np.column_stack([gx_grid.ravel(), gy_grid.ravel()])
                rect_cells = filter_cells_in_pad_rect(rect_cells, coord.grid_step, pad, pad_expansion_mm)
                for layer_idx in pad_layers_on:
                    layer_col = np.full((rect_cells.shape[0], 1), layer_idx, dtype=np.int32)
                    obstacles.add_blocked_cells_batch(np.hstack([rect_cells, layer_col]))
            # Also block vias around pad - new via radius + clearance from pad edge
            # (issue #173 parity: was config.via_size/2 + the flat 0.8 constant).
            via_expansion_mm = config.via_size / 2 + pad_clr + cushion
            via_half_w, via_half_h = pad_rect_halfspan(pad, via_expansion_mm)
            via_min_gx, _ = coord.to_grid(pad.global_x - via_half_w, 0)
            via_max_gx, _ = coord.to_grid(pad.global_x + via_half_w, 0)
            _, via_min_gy = coord.to_grid(0, pad.global_y - via_half_h)
            _, via_max_gy = coord.to_grid(0, pad.global_y + via_half_h)
            via_gx_range = np.arange(via_min_gx, via_max_gx + 1, dtype=np.int32)
            via_gy_range = np.arange(via_min_gy, via_max_gy + 1, dtype=np.int32)
            if via_gx_range.size > 0 and via_gy_range.size > 0:
                via_gx_grid, via_gy_grid = np.meshgrid(via_gx_range, via_gy_range)
                via_rect_cells = np.column_stack([via_gx_grid.ravel(), via_gy_grid.ravel()])
                via_rect_cells = filter_cells_in_pad_rect(via_rect_cells, coord.grid_step, pad, via_expansion_mm)
                obstacles.add_blocked_vias_batch(via_rect_cells)

    # Track keep-out around NPTH (no-copper) drills on every layer at exactly
    # the NPTH-to-track fab floor (issues #268/#233). No cushion: the floor is
    # the hard fab requirement and cell centers at >= the radius stay free, so
    # this blocks the minimum area that avoids real copper-to-hole violations.
    if npth_holes:
        # #617: raised to the board's own min_hole_clearance when it declares
        # one above the fab floor (raise-only; inert on a silent board).
        npth_clr = max(config.clearance, defaults.NPTH_TO_TRACK_CLEARANCE,
                       resolve_hole_clearance(pcb_data, config))
        block_track_cells_near_drills(obstacles, npth_holes, track_width,
                                      npth_clr, config.grid_step,
                                      list(range(num_layers)))

    # Holes of pads carrying a clearance OVERRIDE (pad.local_clearance): KiCad's
    # hole_clearance rule is net-independent and honors the override, so even
    # the plane net's own repair copper must keep the override off the hole
    # unless it lands on the pad copper itself (#326 residual, ghoul: zero-ring
    # switch NPTHs at 0.3 were stamped only at the 0.20 NPTH floor above).
    block_track_cells_near_override_pad_holes(
        obstacles, pcb_data, track_width, config.clearance,
        config.grid_step, list(range(num_layers)))

    # Block areas outside the board outline (supports non-rectangular boards).
    # #447: size the edge band at the width this map is stamped at (track_width =
    # min_track_width here), not config.track_width, so wide plane connections
    # routed with track_margin=0 do not graze the outline sub-fab.
    add_board_edge_obstacles(obstacles, pcb_data, config, 0.0, layers=routing_layers,
                             track_width=track_width)

    # Keep plane-repair routes out of user-drawn keepouts (#27) and KiCad
    # keep-out rule areas (#25), on the plane routing layers.
    add_user_keepout_obstacles(obstacles, pcb_data, config, coord, num_layers)
    add_rule_area_keepout_obstacles(obstacles, pcb_data, config, layers=routing_layers)
    if len(exclude_net_ids) == 1:
        from net_keepouts import stamp_plane_obstacles as _nk_stamp_plane_rc
        _nk_stamp_plane_rc(obstacles, pcb_data, config, next(iter(exclude_net_ids)),
                           list(routing_layers), tracks=True, vias=True,
                           track_width=track_width)

    # #1279: the excluded nets' own copper is free to this map, so a protected
    # Kelvin sense branch of one of them is stamped back in as foreign copper
    # (tracks and vias, join pad cut out): a region join, an oracle link or
    # the guaranteed join reaches that branch only at its join pad.
    if (getattr(config, 'same_net_pad_clearance', -1.0) or -1.0) > 0:
        from obstacle_map import same_net_pad_via_keepout_cells
        for _nid in sorted(exclude_net_ids):
            _snpc_cells = same_net_pad_via_keepout_cells(pcb_data, _nid, config)
            if len(_snpc_cells):
                obstacles.add_blocked_vias_batch(
                    np.ascontiguousarray(_snpc_cells, dtype=np.int32))

    from sense_branch import stamp_plane_obstacles
    for _nid in sorted(exclude_net_ids):
        stamp_plane_obstacles(obstacles, pcb_data, config, _nid, routing_layers,
                              tracks=True, vias=True, extra_clearance=cushion)

    # GitHub #39: protect foreign inner-layer thermal-relieved PTH pad collars
    # so plane repair bridges do not starve another plane net's thermal spokes.
    try:
        from plane_fragility import stamp_foreign_thermal_spoke_guards
        _gtw = max(
            float(guard_track_width or 0.0),
            float(track_width or 0.0),
            float(getattr(config, 'track_width', 0.0) or 0.0),
        )
        stamp_foreign_thermal_spoke_guards(
            obstacles, pcb_data, config, exclude_net_ids, routing_layers,
            track_width=_gtw, cost_mult=4.0, collar_extra=0.55, default_peak=1.5,
        )
    except Exception:
        pass

    return obstacles, layer_map


def add_route_to_obstacles(
    obstacles: GridObstacleMap,
    route_points: List[Tuple[float, float, str]],
    via_positions: List[Tuple[float, float]],
    layer_map: Dict[str, int],
    track_width: float,
    clearance: float,
    via_clearance: float,
    config: GridRouteConfig,
    hole_to_hole_clearance: float = 0.3
):
    """Add a completed route (segments and vias) to the obstacle map for subsequent routes to avoid."""
    coord = GridCoord(config.grid_step)
    num_layers = len(layer_map)
    cushion = config.grid_step / 2  # half-cell discretization margin (issue #173)

    # Block segments on their layers and also block vias along segments.
    # Exact capsule keep-out from the TRUE float route points (issue #173),
    # shared with route.py's obstacle builder -- no grid snapping of the
    # newly-routed connection geometry, which is exactly the off-grid copper
    # that the old bresenham stamp under-covered sub-cell.
    _layer_clr = (config.layer_clearance if hasattr(config, 'layer_clearance')
                  else (lambda _l, c: c))
    _stack_clr = (config.stack_clearance if hasattr(config, 'stack_clearance')
                  else (lambda c: c))

    for i in range(len(route_points) - 1):
        p1, p2 = route_points[i], route_points[i + 1]
        # Only block if on same layer (segments)
        if p1[2] == p2[2]:
            layer_name = p1[2]
            layer_idx = layer_map.get(layer_name, 0)
            seg_clr = _layer_clr(layer_name, clearance)
            route_expansion_mm = track_width + seg_clr + cushion
            via_seg_expansion_mm = config.via_size / 2 + track_width / 2 + seg_clr + cushion
            cells = segment_blocked_cells_array(p1[0], p1[1], p2[0], p2[1],
                                                route_expansion_mm, coord.grid_step)
            _batch_cells_one_layer(obstacles, cells, layer_idx)
            # Also block vias along this segment
            vias = segment_blocked_cells_array(p1[0], p1[1], p2[0], p2[1],
                                               via_seg_expansion_mm, coord.grid_step)
            _batch_vias(obstacles, vias)

    # Newly-placed connection vias (all config.via_size) block TRACK routing at
    # via_size/2 + our_track_half + layer_clearance(layer, clearance), new-VIA
    # placement at stack copper clearance, and drill placement at hole-to-hole.
    via_copper_keepout_mm = config.via_size + _stack_clr(clearance) + cushion
    hole_clearance_radius = coord.to_grid_dist_safe(hole_to_hole_clearance + config.via_drill)

    if via_positions:
        via_grid_centers = [coord.to_grid(vx, vy) for vx, vy in via_positions]
        # Block track routing around vias per layer at that layer's clearance
        for layer_name, layer_idx in layer_map.items():
            v_clr = _layer_clr(layer_name, clearance)
            track_keepout_mm = config.via_size / 2 + track_width / 2 + v_clr + cushion
            via_cell_offsets = _precompute_circle_offsets((track_keepout_mm / coord.grid_step) ** 2)
            _batch_block_circles_cell(obstacles, via_grid_centers, via_cell_offsets, layer_idx)
        # Block new-via placement: copper clearance AND drill hole-to-hole.
        via_copper_offsets = _precompute_circle_offsets((via_copper_keepout_mm / coord.grid_step) ** 2)
        _batch_block_circles_via(obstacles, via_grid_centers, via_copper_offsets)
        hole_offsets = _precompute_circle_offsets(hole_clearance_radius * hole_clearance_radius)
        _batch_block_circles_via(obstacles, via_grid_centers, hole_offsets)


def route_plane_connection_wide(
    source_points: List[Tuple[float, float]],
    target_points: List[Tuple[float, float]],
    plane_layer_idx: int,
    routing_layers: List[str],
    base_obstacles: GridObstacleMap,
    config: GridRouteConfig,
    net_vias: List[Tuple[float, float]],
    track_margin: float = 0.0,
    max_iterations: int = 200000,
    verbose: bool = False,
    router: Optional[GridRouter] = None,
    pcb_data: Optional[PCBData] = None,
    net_id: Optional[int] = None,
    candidate_track_width: Optional[float] = None,
    _thermal_retry: bool = False,
) -> Optional[Tuple[List[Tuple[float, float, str]], List[Tuple[float, float]]]]:
    """
    Route a wide trace between any source point and any target point.

    The router will find the best path from ANY source to ANY target,
    allowing flexible connection between disconnected regions.

    Args:
        source_points: List of (x, y) anchor points in source region
        target_points: List of (x, y) anchor points in target region
        plane_layer_idx: Index of the plane layer in routing_layers
        routing_layers: List of layer names for routing
        base_obstacles: Pre-built obstacle map (will be cloned)
        config: Routing configuration
        net_vias: List of existing via positions from this net (to avoid duplicates)
        track_margin: Extra margin in grid cells for wide tracks
        max_iterations: Max routing iterations
        verbose: Print debug info

    Returns:
        Tuple of:
        - List of (x, y, layer) tuples for route segments
        - List of (x, y) tuples for NEW via positions (excluding reused ones)
        Or None if routing failed.
    """
    coord = GridCoord(config.grid_step)

    # Reuse base_obstacles in-place when it carries no pre-existing source/target
    # or free-via state (always true for build_base_obstacles), restoring on exit.
    _can_reuse_in_place = False
    try:
        _st_obs = base_obstacles.get_stats()
        if (_st_obs[5] == 0 and _st_obs[6] == 0
                and hasattr(base_obstacles, 'clear_source_target_cells')
                and hasattr(base_obstacles, 'clear_free_vias')):
            _can_reuse_in_place = True
    except Exception:
        _can_reuse_in_place = False
    obstacles = base_obstacles if _can_reuse_in_place else base_obstacles.clone_fresh()
    n_layers = len(routing_layers)

    # Build set of via positions for quick lookup
    via_positions = set((round(vx, POSITION_DECIMALS), round(vy, POSITION_DECIMALS)) for vx, vy in net_vias)

    def is_at_via(x: float, y: float) -> bool:
        """Check if a point is at a via location (connects all layers)."""
        return (round(x, POSITION_DECIMALS), round(y, POSITION_DECIMALS)) in via_positions

    # #479 (a): every existing same-net via and plated THT barrel is a FREE
    # layer transition for the search -- zero via cost, and a transition is
    # allowed there even where a NEW drill would be blocked (h2h). The
    # emitter below already skips adding a via at these positions
    # (is_at_via / via_positions), so search and emission agree: the join
    # rides the barrel lattice instead of paying fresh drills beside it
    # (duodyne: 99 THT GND barrels, yet 106 new join vias).
    layer_name_to_idx = {name: i for i, name in enumerate(routing_layers)}

    def _stamp(points, out):
        for pt in points:
            if len(pt) == 3:
                sx, sy, lname = pt
                li = layer_name_to_idx.get(lname)
                gx, gy = coord.to_grid(sx, sy)
                if li is None:
                    continue
                obstacles.add_source_target_cell(gx, gy, li)
                out.append((gx, gy, li))
                continue
            sx, sy = pt
            gx, gy = coord.to_grid(sx, sy)
            if is_at_via(sx, sy):
                for layer_idx in range(n_layers):
                    obstacles.add_source_target_cell(gx, gy, layer_idx)
                    out.append((gx, gy, layer_idx))
            else:
                obstacles.add_source_target_cell(gx, gy, plane_layer_idx)
                out.append((gx, gy, plane_layer_idx))

    try:
        if net_vias:
            obstacles.add_free_vias_batch(
                [coord.to_grid(vx, vy) for vx, vy in net_vias])

        sources = []
        _stamp(source_points, sources)
        targets = []
        _stamp(target_points, targets)

        if router is None:
            router = GridRouter(
                via_cost=config.via_cost_units(),
                h_weight=config.heuristic_weight,
                turn_cost=config.turn_cost,
                via_proximity_cost=4,
                # One cost per routing_layers index, by NAME (#1185).
                layer_costs=config.layer_costs_for(routing_layers),
                proximity_heuristic_cost=config.get_proximity_heuristic_cost()
            )

        if hasattr(router, 'route_path_only'):
            path, iterations = router.route_path_only(
                obstacles, sources, targets, max_iterations,
                env_knobs.COLLINEAR_VIAS,  # collinear_vias (#487: KICAD_COLLINEAR_VIAS=1)
                0,      # via_exclusion_radius
                None,   # start_direction
                None,   # end_direction
                0,      # direction_steps
                track_margin  # extra margin for wide tracks
            )
        else:
            path, iterations, _ = router.route_with_frontier(
                obstacles, sources, targets, max_iterations,
                env_knobs.COLLINEAR_VIAS,  # collinear_vias (#487: KICAD_COLLINEAR_VIAS=1)
                0,      # via_exclusion_radius
                None,   # start_direction
                None,   # end_direction
                0,      # direction_steps
                track_margin  # extra margin for wide tracks
            )
    finally:
        if _can_reuse_in_place:
            obstacles.clear_source_target_cells()
            obstacles.clear_free_vias()

    if path is None:
        if verbose:
            print(f"    Route failed after {iterations} iterations")
        return None, iterations

    if verbose:
        print(f"    Route found in {iterations} iterations, {len(path)} points")

    # Convert path to float coordinates with layer info
    route_points: List[Tuple[float, float, str]] = []
    for i, (gx, gy, layer_idx) in enumerate(path):
        x, y = coord.to_float(gx, gy)
        layer_name = routing_layers[layer_idx]
        route_points.append((x, y, layer_name))

    # Find layer transitions and add vias where needed
    # Routes can now start/end at existing vias on any layer, so we only need to add
    # new vias where the route transitions between layers at a new location
    new_via_positions: List[Tuple[float, float]] = []
    added_via_keys: Set[Tuple[float, float]] = set()

    for i in range(1, len(route_points)):
        if route_points[i][2] != route_points[i-1][2]:
            # Layer transition - check if we need a new via
            via_x, via_y = route_points[i - 1][0], route_points[i - 1][1]
            via_key = (round(via_x, POSITION_DECIMALS), round(via_y, POSITION_DECIMALS))

            # Only add a new via if there isn't already one at this position
            if via_key not in via_positions and via_key not in added_via_keys:
                new_via_positions.append((via_x, via_y))
                added_via_keys.add(via_key)

    # Remove duplicate consecutive points (same x,y) keeping layer transitions
    cleaned_points: List[Tuple[float, float, str]] = []
    for pt in route_points:
        if cleaned_points:
            last = cleaned_points[-1]
            if pt[0] == last[0] and pt[1] == last[1] and pt[2] == last[2]:
                continue  # Skip duplicate
        cleaned_points.append(pt)

    # GitHub #41 (Codex H3/H4): prevent plane-repair bridges/vias from stripping
    # a foreign inner-layer thermal-relieved PTH pad's spokes. Always validate
    # detour candidates too; if a first detour hurts a second pad, attempt one
    # combined detour blocking both sets and return the strictly least-damaging
    # route (never accepting a worse detour).
    if (not _thermal_retry
            and pcb_data is not None
            and net_id is not None
            and (len(cleaned_points) >= 2 or new_via_positions)):
        try:
            from types import SimpleNamespace as _TS_NS
            from plane_fragility import (
                find_starved_foreign_thermals_by_route as _find_st_by_route,
                hard_block_thermal_pad_collars as _hb_thermal_collars,
                thermal_geom_frozen as _thermal_geom_frozen_rc,
            )
            with _thermal_geom_frozen_rc(pcb_data):
                eff_w = (
                    float(candidate_track_width)
                    if candidate_track_width is not None
                    else float(getattr(config, 'track_width', 0.2) or 0.2)
                )
                _vs = float(getattr(config, 'via_size', 0.45) or 0.45)
                _vd = float(getattr(config, 'via_drill', 0.25) or 0.25)

                def _eval_thermal_endangered(pts, vpos):
                    c_segs = [
                        _TS_NS(
                            start_x=pts[k][0], start_y=pts[k][1],
                            end_x=pts[k + 1][0], end_y=pts[k + 1][1],
                            width=eff_w, layer=pts[k][2], net_id=net_id,
                        )
                        for k in range(len(pts) - 1)
                        if pts[k][2] == pts[k + 1][2]
                    ]
                    c_vias = [
                        _TS_NS(
                            x=vx, y=vy, size=_vs, drill=_vd,
                            layers=['F.Cu', 'B.Cu'], net_id=net_id,
                        )
                        for vx, vy in vpos
                    ]
                    return _find_st_by_route(pcb_data, c_segs, c_vias, {net_id})

                def _damage_rank(elist):
                    return (
                        sum(1 for e in elist if e['after_spokes'] == 0),
                        len(elist),
                        sum(max(0, e['before_spokes'] - e['after_spokes']) for e in elist),
                    )

                endangered = _eval_thermal_endangered(cleaned_points, new_via_positions)
                if endangered:
                    best_res = (cleaned_points, new_via_positions)
                    best_rank = _damage_rank(endangered)
                    total_detour_iters = 0

                    seen_ep = {(e['layer'], e['znet'], id(e['pad'])) for e in endangered}
                    block_list = list(endangered)
                    for _attempt in range(2):
                        d_obs = base_obstacles.clone_fresh()
                        _hb_thermal_collars(
                            d_obs, block_list, layer_name_to_idx, coord, config, eff_w,
                        )
                        d_res, d_iters = route_plane_connection_wide(
                            source_points, target_points,
                            plane_layer_idx=plane_layer_idx,
                            routing_layers=routing_layers,
                            base_obstacles=d_obs,
                            config=config,
                            net_vias=net_vias,
                            track_margin=track_margin,
                            max_iterations=max_iterations,
                            verbose=verbose,
                            router=router,
                            pcb_data=pcb_data,
                            net_id=net_id,
                            candidate_track_width=eff_w,
                            _thermal_retry=True,
                        )
                        total_detour_iters += d_iters
                        if d_res is None:
                            break
                        d_end = _eval_thermal_endangered(d_res[0], d_res[1])
                        d_rank = _damage_rank(d_end)
                        if d_rank < best_rank:
                            best_res, best_rank = d_res, d_rank
                        if not d_end or _attempt >= 1:
                            break
                        added_new = False
                        for e in d_end:
                            ek = (e['layer'], e['znet'], id(e['pad']))
                            if ek not in seen_ep:
                                seen_ep.add(ek)
                                block_list.append(e)
                                added_new = True
                        if not added_new:
                            break
                    return best_res, iterations + total_detour_iters
        except Exception:
            pass

    return (cleaned_points, new_via_positions), iterations


def _block_segment_obstacle(
    obstacles: GridObstacleMap,
    seg: Segment,
    coord: GridCoord,
    layer_idx: int,
    expansion_mm: float
):
    """Block cells along a segment: exact point-to-segment (capsule) keep-out
    from the TRUE float segment, shared with route.py's obstacle builder (issue
    #173). The previous bresenham stamp snapped the endpoints to the grid and
    under-covered off-grid/diagonal copper sub-cell."""
    cells = segment_blocked_cells_array(seg.start_x, seg.start_y,
                                        seg.end_x, seg.end_y, expansion_mm, coord.grid_step)
    _batch_cells_one_layer(obstacles, cells, layer_idx)


def _block_segment_via_obstacle(
    obstacles: GridObstacleMap,
    seg: Segment,
    coord: GridCoord,
    expansion_mm: float
):
    """Block via placement along a segment (vias span all layers): exact capsule
    keep-out from the TRUE float segment (issue #173)."""
    vias = segment_blocked_cells_array(seg.start_x, seg.start_y,
                                       seg.end_x, seg.end_y, expansion_mm, coord.grid_step)
    _batch_vias(obstacles, vias)


# ---------------------------------------------------------------------------
# Wave 86 (GitHub #59): Codex-hardened anchoring for unanchored mode-0 pours
# ---------------------------------------------------------------------------

def _bump_copper_epoch(pcb_data) -> None:
    try:
        pcb_data._copper_epoch = int(getattr(pcb_data, '_copper_epoch', 0) or 0) + 1
    except Exception:
        pass


def _pairwise_max_clearance(pcb_data) -> float:
    """Return max clearance across attached `_pairwise_clearances` (Codex P2-H4)."""
    try:
        from pairwise_clearances import max_clearance as _pw_max_clr
        best = float(_pw_max_clr(pcb_data) or 0.0)
        if not math.isfinite(best):
            best = 0.0
    except Exception:
        best = 0.0
    pw_obj = getattr(pcb_data, '_pairwise_clearances', None)
    if pw_obj and not isinstance(pw_obj, (list, tuple)):
        try:
            v = float(getattr(pw_obj, 'max_clearance', 0.0) or 0.0)
            if math.isfinite(v) and v > best:
                best = v
        except (TypeError, ValueError):
            pass
    return best


def _canonical_nc_map(pcb_data, config=None, net_clearances=None, *, cfg_s2d=None, dst_stem: str = '', dst_has_pro: bool = False, dst_unresolved_names=()) -> Optional[Dict[int, float]]:
    """Build ONE canonical net-clearance map merging already-installed board
    clearances, config.net_clearances (remapped by `cfg_s2d` when inherited from
    a renumbered board), and explicit destination net_clearances (Codex P2-H1, P35-H1).
    Returns None if any value is invalid or has conflicting duplicate keys."""
    from plane_fill_model import _NC_ATTR as _PFM_NC_ATTR
    from kicad_dru import (
        _parse_nc_map_safe as _p_nc_safe,
        remap_net_id_map as _rm_nc_id,
        resolve_caller_net_clearances as _res_caller_nc,
    )
    merged: Dict[int, float] = {}
    _cfg_caller_nc = None
    if config is not None and getattr(config, 'net_clearances', None) is not None:
        _cfg_caller_nc, _cfg_cnc_inv = _res_caller_nc(config, dst_stem=dst_stem, dst_has_pro=dst_has_pro, dst_unresolved_names=dst_unresolved_names)
        if _cfg_cnc_inv:
            return None
    sources = (
        (getattr(pcb_data, _PFM_NC_ATTR, None), False),
        (_cfg_caller_nc, True),
        (net_clearances, False),
    )
    for src_m, is_cfg_src in sources:
        if src_m is None:
            continue
        _clean_m, _inv_m = _p_nc_safe(src_m)
        if _inv_m:
            return None
        if is_cfg_src and cfg_s2d is not None:
            _clean_m = _rm_nc_id(_clean_m, cfg_s2d)
        for ki, fv in _clean_m.items():
            prev = merged.get(ki)
            if prev is None or fv > prev:
                merged[ki] = fv
    return merged


def _resolve_anchor_config(pcb_data, *args, **kwargs):
    """Thin try/finally wrapper pinning ONE immutable destination `.kicad_pro`
    snapshot on `pcb_data` across the entire resolution pass (Codex P40-H1, P40-M2, P41-M4)."""
    _hint = kwargs.get('project_from') or (getattr(pcb_data, 'source_path', '') if pcb_data is not None else '') or ''
    _snap = None
    if _hint and pcb_data is not None:
        try:
            from kicad_dru import load_destination_project_snapshot as _load_snap_w
            _snap, _inv = _load_snap_w(pcb_data, _hint)
        except Exception:
            return None
        if _inv or _snap is None:
            return None
    from kicad_dru import pin_project_snapshot as _pin_snap_w
    with _pin_snap_w(pcb_data, _snap):
        return _resolve_anchor_config_impl(pcb_data, *args, **kwargs)


def _resolve_anchor_config_impl(
    pcb_data,
    *,
    config=None,
    clearance: Optional[float] = None,
    track_width: Optional[float] = None,
    min_track_width: Optional[float] = None,
    via_size: Optional[float] = None,
    via_drill: Optional[float] = None,
    net_clearances: Optional[Dict[int, float]] = None,
    layer_clearances: Optional[Dict[str, float]] = None,
    track_clearances: Optional[Dict[int, float]] = None,
    layer_costs: Optional[List[float]] = None,
    routing_layers: Optional[List[str]] = None,
    power_nets: Optional[List[str]] = None,
    power_nets_widths: Optional[List[float]] = None,
    hole_clearance: Optional[float] = None,
    hole_to_hole_clearance: Optional[float] = None,
    board_edge_clearance: Optional[float] = None,
    same_net_pad_clearance: Optional[float] = None,
    strict_sizes: bool = False,
    project_from: Optional[str] = None,
    keepout_enabled: Optional[bool] = None,
    keepout_layer: Optional[str] = None,
    routed_net_ids=None,
):
    """Build a resolved GridRouteConfig + validated scalar rules for
    `anchor_unanchored_plane_zones`, failing closed (returning None) on any
    non-finite, negative, or inconsistent rule (Codex P2-H1/H3/H5/H6/M5)."""
    from routing_config import GridRouteConfig, layer_costs_count_error
    from net_queries import identify_power_nets
    from obstacle_map import resolve_hole_clearance
    from plane_fill_model import kicad_fill_hole_clearance
    from plane_fragility import _resolve_audit_edge_clearance

    def _fnonneg(val, default: float) -> Optional[float]:
        if val is None:
            return default
        if isinstance(val, bool):
            return None
        try:
            f = float(val)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(f) or f < 0.0:
            return None
        return f

    def _fpos(val) -> Optional[float]:
        if isinstance(val, bool):
            return None
        try:
            f = float(val)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(f) or f <= 0.0:
            return None
        return f

    bi = getattr(pcb_data, 'board_info', None)
    board_cu = list(getattr(bi, 'copper_layers', None) or ('F.Cu', 'B.Cu'))
    # Codex P33-M3, P34-M4: validate routing_layers / config.layers container,
    # require unique valid copper layer names drawn from `board_cu`!
    _board_cu_set = set(board_cu)
    _rl_src = (
        routing_layers if routing_layers is not None
        else (getattr(config, 'layers', None) if config is not None else None)
    )
    if _rl_src is None:
        eff_layers = list(board_cu)
    elif isinstance(_rl_src, (list, tuple)):
        if not _rl_src:
            eff_layers = list(board_cu)
        else:
            if any(not isinstance(_l, str) or _l not in _board_cu_set for _l in _rl_src):
                return None
            if len(set(_rl_src)) != len(_rl_src):
                return None
            eff_layers = list(_rl_src)
    else:
        return None

    # Codex P55-M1: recover caller-owned scalar baselines when reusing a resolved
    # eff_cfg so loosened project/Default scalar floors never persist across calls!
    _prev_c_sc = getattr(config, '_wave86_caller_scalars', None) if config is not None else None
    _prev_r_sc = getattr(config, '_wave86_resolved_scalars', None) if config is not None else None
    def _recover_scalar(_key, _explicit, _default, _allow_none=False):
        if _explicit is not None:
            return _explicit, _explicit
        if config is None:
            return _default, (None if _allow_none else _default)
        _cur = getattr(config, _key, _default)
        if (isinstance(_prev_c_sc, dict) and isinstance(_prev_r_sc, dict)
                and _key in _prev_c_sc and _key in _prev_r_sc):
            _rv = _prev_r_sc[_key]
            _same = False
            if _cur is None and _rv is None:
                _same = True
            elif not isinstance(_cur, bool) and not isinstance(_rv, bool):
                try:
                    _same = abs(float(_cur) - float(_rv)) <= 1e-12
                except (TypeError, ValueError, OverflowError):
                    _same = (_cur == _rv)
            if _same:
                _cv = _prev_c_sc[_key]
                return _cv, _cv
        return _cur, _cur

    _clr_raw, _caller_clr_raw = _recover_scalar('clearance', clearance, 0.15)
    eff_clr = _fnonneg(_clr_raw, 0.15)
    _w_raw, _caller_w_raw = _recover_scalar('track_width', track_width, 0.25)
    eff_w = _fnonneg(_w_raw, 0.25)
    _min_w_raw, _caller_min_w_raw = _recover_scalar('min_track_width', min_track_width, None, _allow_none=True)
    eff_vsize = _fnonneg(
        via_size if via_size is not None else (getattr(config, 'via_size', 0.45) if config is not None else 0.45),
        0.45,
    )
    eff_vdrill = _fnonneg(
        via_drill if via_drill is not None else (getattr(config, 'via_drill', 0.25) if config is not None else 0.25),
        0.25,
    )
    _h2h_raw, _caller_h2h_raw = _recover_scalar('hole_to_hole_clearance', hole_to_hole_clearance, 0.2)
    eff_h2h = _fnonneg(_h2h_raw, 0.2)
    edge_raw, _caller_edge_raw = _recover_scalar('board_edge_clearance', board_edge_clearance, None, _allow_none=True)
    # Codex P65-M2: a fresh GridRouteConfig() defaults board_edge_clearance to 0.0
    # ("unset / use board edge rule"). When caller omitted board_edge_clearance,
    # treat config 0.0 as unset so the fill-model/project edge floor (0.5mm default)
    # is preserved rather than weakened to 0.0!
    if board_edge_clearance is None and edge_raw is not None and not isinstance(edge_raw, bool):
        try:
            if float(edge_raw) == 0.0:
                edge_raw = None
                _caller_edge_raw = None
        except (TypeError, ValueError, OverflowError):
            pass
    if edge_raw is None:
        edge_raw = _resolve_audit_edge_clearance(pcb_data)
    eff_edge = _fnonneg(edge_raw, 0.0)
    # Codex P63-H2: on live boards with a live_rules_provider, honor a stronger
    # live min_copper_edge_clearance floor even when a lower scalar was passed!
    _lrp_ec = getattr(pcb_data, 'live_rules_provider', None)
    if eff_edge is not None and callable(_lrp_ec):
        try:
            _lv_e = (_lrp_ec() or {}).get('min_copper_edge_clearance')
            if isinstance(_lv_e, (int, float)) and not isinstance(_lv_e, bool):
                _lv_ef = float(_lv_e)
                if math.isfinite(_lv_ef) and _lv_ef > eff_edge:
                    eff_edge = _lv_ef
        except Exception:
            pass
    _hc_cfg_raw, _caller_hc_raw = _recover_scalar('hole_clearance', hole_clearance, None, _allow_none=True)
    # Codex P56-M2 & P57-M2: validate AND normalize config-sourced hole_clearance
    # (including numeric strings like "0.25") identically to explicit arg!
    _hc_cfg_norm = None
    if _hc_cfg_raw is not None:
        _hc_cfg_norm = _fnonneg(_hc_cfg_raw, 0.0)
        if _hc_cfg_norm is None:
            return None
        _caller_hc_raw = _hc_cfg_norm
    _w86_caller_scalars = {
        'clearance': _caller_clr_raw,
        'track_width': _caller_w_raw,
        'min_track_width': _caller_min_w_raw,
        'hole_to_hole_clearance': _caller_h2h_raw,
        'board_edge_clearance': _caller_edge_raw,
        'hole_clearance': _caller_hc_raw,
    }

    # Codex P2-H5 & P3-M1: resolve project hole clearance identically to obstacle_map
    # using authoritative `project_from` when provided (staged output has no sibling .kicad_pro!).
    _auth_src = project_from or getattr(pcb_data, 'source_path', None) or ''
    if config is not None:
        class _HCProxy:
            pass
        _hc_proxy = _HCProxy()
        _hc_proxy.hole_clearance = _hc_cfg_norm if _hc_cfg_norm is not None else 0.0
        _hc_cfg_for_res = _hc_proxy
    else:
        _hc_cfg_for_res = None
    proj_hc = _fnonneg(resolve_hole_clearance(pcb_data, _hc_cfg_for_res, pcb_file=_auth_src or None), 0.0)
    fill_hc = _fnonneg(kicad_fill_hole_clearance(pcb_data), 0.0)
    if _auth_src and _auth_src != (getattr(pcb_data, 'source_path', None) or ''):
        try:
            from obstacle_map import _file_hole_floor as _fhf_auth
            _af_rule, _ = _fhf_auth(_auth_src)
            if _af_rule is not None:
                _af_val = _fnonneg(_af_rule, 0.0)
                if _af_val is None:
                    return None
                fill_hc = max(fill_hc if fill_hc is not None else 0.0, _af_val)
        except Exception:
            pass
    exp_hc = _fnonneg(hole_clearance, 0.0) if hole_clearance is not None else 0.0
    if proj_hc is None or fill_hc is None or exp_hc is None:
        return None
    eff_hc = max(proj_hc, fill_hc, exp_hc)

    if (eff_clr is None or eff_w is None or eff_w <= 0.0
            or eff_vsize is None or eff_vsize <= 0.0
            or eff_vdrill is None or eff_vdrill <= 0.0
            or eff_vdrill >= eff_vsize
            or eff_h2h is None or eff_edge is None):
        return None

    if _min_w_raw is not None:
        eff_min_w = _fnonneg(_min_w_raw, eff_w)
        if eff_min_w is None or eff_min_w <= 0.0:
            return None
    else:
        eff_min_w = eff_w if strict_sizes else min(eff_w, 0.15)
    tracks_allowed_by_size = not (strict_sizes and eff_min_w > eff_w + 1e-9)

    # Codex P63-H3: recover caller-owned same_net_pad_clearance across config
    # reuse so project-derived persisted values never stay stale when the
    # project's persisted value changes or is removed!
    _snpc_rec_raw, _caller_snpc_raw = _recover_scalar(
        'same_net_pad_clearance', same_net_pad_clearance, None, _allow_none=True,
    )
    snpc_raw = -1.0 if _snpc_rec_raw is None else _snpc_rec_raw
    if isinstance(snpc_raw, bool):
        return None
    try:
        eff_snpc = float(snpc_raw)
        if not math.isfinite(eff_snpc):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    # Codex P62-L2: match repair_planes.py validation — only exact unset sentinel
    # (-1.0) or finite >= 0.0 are legal; other negative values fail closed!
    if eff_snpc < 0.0 and abs(eff_snpc + 1.0) > 1e-9:
        return None
    # Codex P64-H3: when caller omitted the `same_net_pad_clearance` kwarg and
    # `config` only holds the implicit unset sentinel (-1.0), treat provenance
    # as unset (None) so persisted board/project/live records are NOT suppressed!
    if same_net_pad_clearance is None and eff_snpc < 0.0:
        _caller_snpc_raw = None
    _w86_caller_scalars['same_net_pad_clearance'] = _caller_snpc_raw

    # Codex P34-H1, P35-H1, P35-H2: compute canonical net-ID translation UP FRONT
    # from parent `config.rules` (or `_wave86_caller_rules`) -> `pcb_data` so EVERY
    # inherited ID-keyed map (net_clearances, track_clearances, partner clearances,
    # sizing maps, synthetic DRU maps) is translated consistently, AND validate
    # duplicate named nets on `pcb_data` independently even when no rules exist!
    _dst_seen_nms = set()
    for _dn_k, _dn_o in (getattr(pcb_data, 'nets', None) or {}).items():
        _dnm = getattr(_dn_o, 'name', None)
        if _dnm:
            if _dnm in _dst_seen_nms:
                return None
            _dst_seen_nms.add(_dnm)

    from kicad_dru import (
        _parse_nc_map_safe as _prc_parse_nc_early,
        _project_stem as _prc_proj_stem_early,
        resolve_caller_net_clearances as _prc_res_cnc_e,
        resolve_config_net_id_remap as _prc_res_remap,
        resolve_destination_net_clearances as _prc_res_dnc,
        resolve_layer_clearance_state as _prc_res_lc_early,
        resolve_track_clearance_state as _prc_res_tc_early,
        validate_sizing_maps_safe as _prc_val_sz_early,
    )
    _cfg_s2d = None
    _cfg_trk_s2d = None
    _cfg_rebound_rules = None
    _cfg_rules_src_orig = None
    _dst_pro_hint = project_from or getattr(pcb_data, 'source_path', '') or ''
    _dst_stem_early = _prc_proj_stem_early(_dst_pro_hint)
    from kicad_dru import get_pinned_project_snapshot as _prc_get_pin
    _dst_pro_snap = _prc_get_pin(pcb_data, _dst_pro_hint)
    _dst_has_auth_pro = bool(isinstance(_dst_pro_snap, dict) and _dst_pro_snap.get('has_authoritative_nc'))
    _dst_unres_names = (
        set(_dst_pro_snap.get('unresolved_net_names') or ())
        if isinstance(_dst_pro_snap, dict) else set()
    )
    if config is not None:
        _cfg_rules_src_orig = getattr(config, 'rules', None)
        if _cfg_rules_src_orig is None and hasattr(config, '_wave86_caller_rules'):
            _cfg_rules_src_orig = getattr(config, '_wave86_caller_rules')
        if _cfg_rules_src_orig is not None:
            _fwd_dtxt = getattr(_cfg_rules_src_orig, '_dru_text', None)
            if _fwd_dtxt is not None:
                try:
                    from design_rules import validate_dru_structure as _val_dru_fwd
                    _val_dru_fwd(_fwd_dtxt)
                except Exception:
                    return None
        if _cfg_rules_src_orig is not None and hasattr(_cfg_rules_src_orig, 'rebind_for_board'):
            _rb_u, _ = _cfg_rules_src_orig.rebind_for_board(pcb_data, dst_path=_dst_pro_hint)
            if _rb_u is None:
                return None
            _cfg_rebound_rules = _rb_u
        _lc_st_e = _prc_res_lc_early(config)
        _tc_st_e = _prc_res_tc_early(config)
        if _lc_st_e.get('invalid') or _tc_st_e.get('invalid'):
            return None
        _sz_e, _sz_e_inv = _prc_val_sz_early(config)
        if _sz_e_inv:
            return None
        _cfg_nc_e, _cfg_nc_e_inv = _prc_res_cnc_e(
            config, dst_stem=_dst_stem_early, dst_has_pro=_dst_has_auth_pro,
            dst_unresolved_names=_dst_unres_names,
        )
        if _cfg_nc_e_inv:
            return None
        # General map family (net_clearances, sizing maps, coupled_pair_clearances)
        _gen_inh_ids = set(_cfg_nc_e.keys())
        for _sz_k in ('power_net_widths', 'net_track_widths', 'netclass_width_floors',
                      'net_via_sizes', 'net_layer_widths'):
            _gen_inh_ids |= set((_sz_e.get(_sz_k) or {}).keys())
        _gen_inh_ids |= set(_sz_e.get('coplanar_net_ids') or ())
        _gen_inh_pairs = []
        _cp_raw_e = (
            getattr(config, '_wave86_caller_coupled_pair_clearances')
            if hasattr(config, '_wave86_caller_coupled_pair_clearances')
            else getattr(config, 'coupled_pair_clearances', None)
        )
        if isinstance(_cp_raw_e, dict):
            _gen_inh_pairs.extend(_cp_raw_e.keys())
        _cfg_s2d, _cfg_s2d_inv = _prc_res_remap(
            config, pcb_data, dst_path=_dst_pro_hint,
            inherited_ids=_gen_inh_ids, inherited_pairs=_gen_inh_pairs,
            family='general',
        )
        if _cfg_s2d_inv:
            return None
        # Track map family (explicit_tc, dru_tc, explicit_tp, dru_tp) -- Codex P40-H2!
        _trk_inh_ids = set(_tc_st_e['dru_tc'].keys())
        if track_clearances is None:
            _trk_inh_ids |= set(_tc_st_e['explicit_tc'].keys())
        _trk_inh_pairs = list(_tc_st_e['explicit_tp'].keys()) + list(_tc_st_e['dru_tp'].keys())
        _cfg_trk_s2d, _cfg_trk_s2d_inv = _prc_res_remap(
            config, pcb_data, dst_path=_dst_pro_hint,
            inherited_ids=_trk_inh_ids, inherited_pairs=_trk_inh_pairs,
            family='track',
        )
        if _cfg_trk_s2d_inv:
            return None

    # Codex P48-H3: ALWAYS resolve destination project netclass clearances
    # independently of whether caller passed numeric `net_clearances` (empty,
    # partial, or lower) and merge caller overrides raise-only via per-net max!
    _dst_pro_nc = None
    _already_resolved_by_rp = (
        config is not None
        and net_clearances is not None
        and getattr(config, '_wave86_nc_resolved_for', None) == (id(pcb_data), _dst_stem_early)
    )
    if _dst_pro_hint and not _already_resolved_by_rp:
        _dst_pro_nc, _dst_pro_nc_inv = _prc_res_dnc(
            pcb_data, _dst_pro_hint, rebound_rules=_cfg_rebound_rules,
            snapshot=(_dst_pro_snap if isinstance(_dst_pro_snap, dict) else None),
        )
        if _dst_pro_nc_inv:
            return None
    nc_map = _canonical_nc_map(
        pcb_data, config=config,
        net_clearances=(net_clearances if net_clearances is not None else (_dst_pro_nc or None)),
        cfg_s2d=_cfg_s2d, dst_stem=_dst_stem_early, dst_has_pro=_dst_has_auth_pro,
        dst_unresolved_names=_dst_unres_names,
    )
    if nc_map is not None and _dst_pro_nc and net_clearances is not None:
        _merged_p48 = dict(nc_map)
        for _dnid_p48, _dval_p48 in _dst_pro_nc.items():
            _pv_p48 = _merged_p48.get(_dnid_p48)
            if _pv_p48 is None or _dval_p48 > _pv_p48:
                _merged_p48[_dnid_p48] = _dval_p48
        nc_map = _merged_p48
    if nc_map is None:
        return None

    # Codex P62-H5, P63-H3, P63-L2, P64-H2, P64-H3: when caller omitted
    # same_net_pad_clearance (or passed a fresh default GridRouteConfig with
    # unset -1.0), resolve the authoritative namespace using established
    # precedence: live_records_provider -> tool_records._pick(pinned_pro, board_prop)!
    # Codex P68-M2: ALWAYS validate authoritative routing records (all 6
    # fab_floor_origin keys + same_net_pad_clearance) before candidate
    # generation, even when the caller supplied explicit same_net_pad_clearance!
    import tool_records as _tr_snpc
    _pcb_src_for_tr = getattr(pcb_data, 'source_path', None) or project_from or ''
    _eff_snpc_ns = _tr_snpc.resolve_authoritative_namespace(
        pcb_data=pcb_data, pcb_path=_pcb_src_for_tr, pro_snap=_dst_pro_snap,
    )
    if not _tr_snpc.validate_authoritative_namespace(_eff_snpc_ns):
        return None
    if _caller_snpc_raw is None and eff_snpc < 0.0:
        from protected_nets import _snpc_from as _pn_snpc_from
        _resolved_psnpc = _pn_snpc_from(_eff_snpc_ns)
        if _resolved_psnpc > 0.0:
            eff_snpc = _resolved_psnpc

    _src_lcosts = (
        layer_costs if layer_costs is not None
        else (getattr(config, 'layer_costs', None) if config is not None else None)
    )
    if _src_lcosts is None:
        raw_lcosts = []
    elif isinstance(_src_lcosts, (list, tuple)):
        raw_lcosts = list(_src_lcosts)
    else:
        return None
    if raw_lcosts:
        if layer_costs_count_error(eff_layers, raw_lcosts):
            return None
        eff_lcosts = []
        for lc in raw_lcosts:
            if isinstance(lc, bool):
                return None
            try:
                f = float(lc)
            except (TypeError, ValueError, OverflowError):
                return None
            if not math.isfinite(f):
                return None
            eff_lcosts.append(f)
    else:
        eff_lcosts = [1.0] * len(eff_layers)

    # Codex P13-M2..P17-M1, P27-H2, P27-M4: canonical per-layer, per-net &
    # per-pair ownership resolvers shared with kicad_dru, route.py finalize,
    # and repair_planes.py.
    from kicad_dru import (
        _parse_int_net_id_safe as _prc_parse_nid,
        _parse_lc_map_safe as _prc_parse_lc_safe,
        _parse_tc_map_safe as _prc_parse_tc_safe,
        _project_stem as _prc_proj_stem,
        reconstruct_dru_layer_clearances as _reconstruct_dru_lc,
        reconstruct_dru_track_clearances_textless as _reconstruct_dru_tc_tl,
        remap_net_id_map as _prc_remap_id_map,
        remap_net_id_set as _prc_remap_id_set,
        remap_net_pair_map as _prc_remap_pair_map,
        resolve_layer_clearance_state as _res_lc_state,
        resolve_sibling_project_file as _prc_res_sib,
        resolve_track_clearance_state as _res_tc_state,
        stamp_layer_clearance_ownership as _stamp_lc_own,
        stamp_track_clearance_ownership as _stamp_tc_own,
        validate_sizing_maps_safe as _prc_val_sizing,
    )
    _lc_state = _res_lc_state(config)
    if _lc_state.get('invalid'):
        return None
    l_clrs: Dict[str, float] = {}
    if layer_clearances is not None:
        _lc_arg_norm, _lc_arg_inv = _prc_parse_lc_safe(layer_clearances)
        if _lc_arg_inv:
            return None
        if _lc_state['from_dru'] and _lc_arg_norm == dict(_lc_state['effective_lc']):
            raw_lc = _lc_state['caller_lc']
        else:
            raw_lc = _lc_arg_norm
    else:
        raw_lc = _lc_state['caller_lc']
    if raw_lc:
        _l_clrs_clean, _l_clrs_inv = _prc_parse_lc_safe(raw_lc)
        if _l_clrs_inv:
            return None
        l_clrs = _l_clrs_clean
    _tc_state = _res_tc_state(config)
    if _tc_state.get('invalid'):
        return None
    t_clrs: Dict[int, float] = {}
    _inherited_dru_tc: Dict[int, float] = {}
    _dru_tc_forwarded = False
    _dru_tc_stem = ''
    _caller_explicit_tp: Dict[frozenset, float] = {}
    _caller_forwarded_dru_tp: Dict[frozenset, float] = {}

    if track_clearances is not None:
        _tc_arg_clean, _tc_arg_inv = _prc_parse_tc_safe(track_clearances)
        if _tc_arg_inv:
            return None
        t_clrs = _tc_arg_clean
        if config is not None:
            # Codex P20-H3: retain forwarded DRU track provenance and ALL explicit
            # partner entries (including 0.0mm) so mandatory DRU constraints always
            # floor both generic tracks and partner overrides!
            for tk, tv in _tc_state['dru_tc'].items():
                fv = _fnonneg(tv, 0.0)
                if fv is None:
                    return None
                _inherited_dru_tc[int(tk)] = fv
            _dru_tc_forwarded = bool(_tc_state['dru_forwarded'])
            _dru_tc_stem = _tc_state['dru_stem']
            for _pk_e, _pv_e in _tc_state['explicit_tp'].items():
                fv = _fnonneg(_pv_e, 0.0)
                if fv is None:
                    return None
                _caller_explicit_tp[_pk_e] = fv
            for _pk_f, _pv_f in _tc_state['dru_tp'].items():
                fv = _fnonneg(_pv_f, 0.0)
                if fv is None:
                    return None
                _caller_forwarded_dru_tp[_pk_f] = fv
    elif config is not None:
        for tk, tv in _tc_state['explicit_tc'].items():
            fv = _fnonneg(tv, 0.0)
            if fv is None:
                return None
            t_clrs[int(tk)] = fv
        for tk, tv in _tc_state['dru_tc'].items():
            fv = _fnonneg(tv, 0.0)
            if fv is None:
                return None
            _inherited_dru_tc[int(tk)] = fv
        _dru_tc_forwarded = bool(_tc_state['dru_forwarded'])
        _dru_tc_stem = _tc_state['dru_stem']
        for _pk_e, _pv_e in _tc_state['explicit_tp'].items():
            fv = _fnonneg(_pv_e, 0.0)
            if fv is None:
                return None
            _caller_explicit_tp[_pk_e] = fv
        for _pk_f, _pv_f in _tc_state['dru_tp'].items():
            fv = _fnonneg(_pv_f, 0.0)
            if fv is None:
                return None
            _caller_forwarded_dru_tp[_pk_f] = fv
    # Codex P35-H1: translate ALL inherited track_clearances / partner maps when
    # `config` came from a renumbered source board (keeping explicit destination
    # `track_clearances` kwargs untouched!).
    if _cfg_trk_s2d is not None:
        if track_clearances is None:
            t_clrs = _prc_remap_id_map(t_clrs, _cfg_trk_s2d)
        _inherited_dru_tc = _prc_remap_id_map(_inherited_dru_tc, _cfg_trk_s2d)
        _caller_explicit_tp = _prc_remap_pair_map(_caller_explicit_tp, _cfg_trk_s2d)
        _caller_forwarded_dru_tp = _prc_remap_pair_map(_caller_forwarded_dru_tp, _cfg_trk_s2d)

    # Codex P35-M2: validate ALL inherited sizing maps via shared canonical validator
    _sz_norm, _sz_inv = _prc_val_sizing(config)
    if _sz_inv:
        return None
    p_widths: Dict[int, float] = dict(_sz_norm.get('power_net_widths') or {})
    if _cfg_s2d is not None and p_widths:
        p_widths = _prc_remap_id_map(p_widths, _cfg_s2d)
    if power_nets is not None and not isinstance(power_nets, (list, tuple)):
        return None
    if power_nets_widths is not None and not isinstance(power_nets_widths, (list, tuple)):
        return None
    if power_nets or power_nets_widths:
        if not power_nets or not power_nets_widths or len(power_nets) != len(power_nets_widths):
            return None
        validated_pw = []
        for pw in power_nets_widths:
            fv = _fpos(pw)
            if fv is None:
                return None
            validated_pw.append(fv)
        if any(not isinstance(pn, str) for pn in power_nets):
            return None
        matched_pw = identify_power_nets(pcb_data, list(power_nets), validated_pw)
        for nid, wv in matched_pw.items():
            p_widths[int(nid)] = float(wv)

    eff_ko_en = (
        bool(keepout_enabled) if keepout_enabled is not None
        else (bool(getattr(config, 'keepout_enabled', False)) if config is not None else False)
    )
    eff_ko_lyr = (
        str(keepout_layer) if keepout_layer is not None
        else (str(getattr(config, 'keepout_layer', 'User.2') or 'User.2') if config is not None else 'User.2')
    )

    eff_cfg = GridRouteConfig(
        track_width=max(eff_w, eff_min_w),
        clearance=eff_clr,
        via_size=eff_vsize,
        via_drill=eff_vdrill,
        grid_step=float(getattr(config, 'grid_step', 0.1) or 0.1) if config is not None else 0.1,
        layers=list(eff_layers),
        layer_costs=list(eff_lcosts),
        board_edge_clearance=eff_edge,
        hole_clearance=eff_hc,
        hole_to_hole_clearance=eff_h2h,
        same_net_pad_clearance=eff_snpc,
        net_clearances=dict(nc_map),
        layer_clearances=dict(l_clrs),
        track_clearances=dict(t_clrs),
        power_net_widths=dict(p_widths),
        keepout_enabled=eff_ko_en,
        keepout_layer=eff_ko_lyr,
    )
    # Codex P37-H3: record the current board's complete net identity on EVERY
    # resolved configuration so reusing `eff_cfg` on a renumbered/cross-board
    # target never loses `_source_net_names` or `_source_board_path`!
    from kicad_dru import (
        record_config_source_nets as _prc_rec_src_nets,
        stamp_net_clearance_ownership as _prc_stamp_nc_own,
    )
    _prc_rec_src_nets(eff_cfg, pcb_data, _dst_pro_hint)
    from kicad_dru import resolve_caller_net_clearances_split as _prc_res_split_own
    _caller_nc_for_own = _canonical_nc_map(
        pcb_data, config=config,
        net_clearances=(net_clearances if net_clearances is not None else None),
        cfg_s2d=_cfg_s2d, dst_stem=_dst_stem_early, dst_has_pro=True,
    ) or {}
    _pro_nc_for_own = dict(_dst_pro_nc or {})
    _pro_stems_for_own: Dict[int, str] = {_pk: _dst_stem_early for _pk in _pro_nc_for_own if _dst_stem_early}
    _pro_stem_for_own = _dst_stem_early
    if (not _dst_has_auth_pro or _dst_unres_names) and config is not None and hasattr(config, '_wave86_nc_pro'):
        _sp_c_prc, _sp_p_prc, _sp_stems_prc, _sp_inv_prc = _prc_res_split_own(
            config, dst_stem=_dst_stem_early, dst_has_pro=_dst_has_auth_pro,
            dst_unresolved_names=_dst_unres_names,
        )
        if not _sp_inv_prc and _sp_p_prc:
            _raw_dst_snap_nc = (
                dict(_dst_pro_snap.get('net_clearances') or {})
                if isinstance(_dst_pro_snap, dict) else {}
            )
            for _fk_raw, _fv in _sp_p_prc.items():
                _fk = _cfg_s2d.get(_fk_raw, _fk_raw) if _cfg_s2d is not None else _fk_raw
                _prev_pf = _pro_nc_for_own.get(_fk)
                _raw_dst_v = _raw_dst_snap_nc.get(_fk)
                if _prev_pf is None or _fv > _prev_pf:
                    _pro_nc_for_own[_fk] = _fv
                if _raw_dst_v is None or _fv > float(_raw_dst_v) + 1e-12:
                    _orig_st = _sp_stems_prc.get(_fk_raw) or str(getattr(config, '_wave86_nc_pro_stem', '') or '')
                    if _orig_st:
                        _pro_stems_for_own[_fk] = _orig_st
            if not _dst_has_auth_pro:
                _any_st = next(iter(_pro_stems_for_own.values()), '')
                _pro_stem_for_own = _any_st or str(getattr(config, '_wave86_nc_pro_stem', '') or _dst_stem_early)
    _prc_stamp_nc_own(
        eff_cfg,
        caller_nc=_caller_nc_for_own,
        pro_nc=_pro_nc_for_own,
        pro_stem=_pro_stem_for_own,
        pro_stems=_pro_stems_for_own,
    )
    if config is not None:
        # Codex P2-M5, P2-H6, P35-H1, P35-M2: apply validated sizing maps and
        # translate all net-ID-keyed sizing maps via `_cfg_s2d` when renumbered!
        for attr in ('net_track_widths', 'netclass_width_floors'):
            _sv = dict(_sz_norm.get(attr) or {})
            if _sv:
                setattr(eff_cfg, attr, _prc_remap_id_map(_sv, _cfg_s2d) if _cfg_s2d is not None else _sv)
        for attr in ('layer_widths', 'coplanar_layer_widths'):
            _sv = dict(_sz_norm.get(attr) or {})
            if _sv:
                setattr(eff_cfg, attr, _sv)
        _cop_v = set(_sz_norm.get('coplanar_net_ids') or ())
        if _cop_v:
            eff_cfg.coplanar_net_ids = _prc_remap_id_set(_cop_v, _cfg_s2d) if _cfg_s2d is not None else _cop_v
        _nvs_v = dict(_sz_norm.get('net_via_sizes') or {})
        if _nvs_v:
            eff_cfg.net_via_sizes = _prc_remap_id_map(_nvs_v, _cfg_s2d) if _cfg_s2d is not None else _nvs_v
        _nlw_v = {k: dict(v) for k, v in (_sz_norm.get('net_layer_widths') or {}).items()}
        if _nlw_v:
            eff_cfg.net_layer_widths = _prc_remap_id_map(_nlw_v, _cfg_s2d) if _cfg_s2d is not None else _nlw_v
        _pb_v = list(_sz_norm.get('pour_barriers') or ())
        if _pb_v:
            eff_cfg.pour_barriers = _pb_v

    def _rules_has_authoritative_dru(_ro) -> bool:
        if _ro is None:
            return False
        return bool(
            getattr(_ro, 'dru_path', None)
            or getattr(_ro, '_dru_text', None) is not None
            or getattr(_ro, 'rules', None)
        )

    def _install_lc_for_rules(_ro_lc, _dru_lm, _stem_lc):
        """Centralized layer-clearance installer across all 3 DRU branches (Codex P32-M1):
        when authoritative rules contain any concrete clearance rule, keep
        `eff_cfg.layer_clearances` restricted to caller-owned `l_clrs` so blanket
        DRU layer floors cannot defeat later concrete exceptions."""
        from pairwise_clearances import has_any_concrete_clearance_rule as _has_any_conc_lc
        if (_ro_lc is not None and _rules_has_authoritative_dru(_ro_lc)
                and _has_any_conc_lc(_ro_lc, board_cu)):
            eff_cfg.layer_clearances = dict(l_clrs)
        else:
            _mlc_i = dict(l_clrs)
            for _lk_i, _lv_i in (_dru_lm or {}).items():
                _mlc_i[_lk_i] = (
                    max(float(_mlc_i[_lk_i]), float(_lv_i))
                    if _lk_i in _mlc_i else float(_lv_i)
                )
            eff_cfg.layer_clearances = _mlc_i
        _stamp_lc_own(eff_cfg, caller_lc=l_clrs, dru_lc=(_dru_lm or {}), dru_stem=_stem_lc)

    _caller_cp = {}
    _caller_rules = None
    _forwarded_rules = bool(getattr(config, '_wave86_forwarded_rules', False)) if config is not None else False
    _had_local_dru_prev = bool(getattr(config, '_wave86_had_local_dru', False)) if config is not None else False
    _saved_rules_origin_stem = str(getattr(config, '_wave86_rules_origin_stem', '') or '') if config is not None else ''
    if config is not None:
        if hasattr(config, '_wave86_caller_coupled_pair_clearances'):
            _caller_cp = dict(getattr(config, '_wave86_caller_coupled_pair_clearances') or {})
        else:
            _caller_cp = dict(getattr(config, 'coupled_pair_clearances', None) or {})
        if _cfg_s2d is not None and _caller_cp:
            _caller_cp = _prc_remap_pair_map(_caller_cp, _cfg_s2d)
        # Codex P22-H3: retain authoritative rules across resolution so reusing
        # a resolved config on a different-stem DRU-less board keeps its DRU!
        _live_cfg_rules = getattr(config, 'rules', None)
        if _live_cfg_rules is not None:
            _caller_rules = _live_cfg_rules
        elif hasattr(config, '_wave86_caller_rules'):
            _caller_rules = getattr(config, '_wave86_caller_rules')
        else:
            _caller_rules = None

    def _populate_coupled_maps(rules_obj, base_cp):
        from kicad_dru import coupled_net_pairs as _cnp_helper
        _nets_h = {nid: n.name for nid, n in (getattr(pcb_data, 'nets', None) or {}).items()
                   if getattr(n, 'name', None)}
        _typed_out = {}
        from pairwise_clearances import (
            has_concrete_coupled_clearance_rule as _has_conc_cpl_rule,
        )

        # Codex P27-H1, P28-M1, P29-H1, P30-M2: use the EXACT canonical shared
        # predicate `has_concrete_coupled_clearance_rule(rules_obj, board_cu)` so
        # coupled proxy suppression and concrete evaluation can NEVER disagree!
        # Track-Track RuleItems have identical single-layer fields to item_for_segment,
        # so keep exact Track-Track coupled clearances even when other item types
        # (Via-Pad, Via-Zone, etc.) have concrete coupled rules.
        _has_conc_cpl = _has_conc_cpl_rule(rules_obj, board_cu)
        eff_cfg._wave86_concrete_coupled_rules = _has_conc_cpl
        if _has_conc_cpl:
            _merged_tt_only = {}
            if rules_obj is not None and hasattr(rules_obj, 'has_coupled_rules') and rules_obj.has_coupled_rules():
                for _p_id, _n_id in _cnp_helper(_nets_h):
                    _cp_track_sym = {}
                    for _a_id, _b_id in ((_p_id, _n_id), (_n_id, _p_id)):
                        for _cl in board_cu:
                            _tt = rules_obj.coupled_pair_clearance(_a_id, _b_id, _cl, ('track', 'track'))
                            if _tt is not None:
                                _cp_track_sym[_cl] = max(_cp_track_sym.get(_cl, 0.0), _tt.min)
                    if _cp_track_sym:
                        _merged_tt_only[frozenset((_p_id, _n_id))] = {
                            'track': _cp_track_sym,
                            'layer': {},
                            'stack': None,
                        }
            return _merged_tt_only, {}

        def _safe_coupled(_c):
            return _c

        _merged_out = dict(base_cp or {})
        if rules_obj is not None and hasattr(rules_obj, 'has_coupled_rules') and rules_obj.has_coupled_rules():
            for _p_id, _n_id in _cnp_helper(_nets_h):
                _cp_track_sym = {}
                _cp_layer_sym = {}
                _vv_list = [
                    _safe_coupled(rules_obj.coupled_pair_clearance(_p_id, _n_id, _cl, ('via', 'via')))
                    for _cl in board_cu
                ]
                _vv_present = [c.min for c in _vv_list if c is not None]
                _cp_stack = max(_vv_present) if _vv_present else None
                _pair_has_any = (_cp_stack is not None)
                _pair_entries = {}
                for _a_id, _b_id in ((_p_id, _n_id), (_n_id, _p_id)):
                    _cp_track = {}
                    _cp_vtrk = {}
                    _cp_vpad = {}
                    _cp_tpad = {}
                    _cp_vzone = {}
                    _cp_tzone = {}
                    _cp_pzone = {}
                    _cp_zzone = {}
                    for _cl in board_cu:
                        _tt = _safe_coupled(rules_obj.coupled_pair_clearance(_a_id, _b_id, _cl, ('track', 'track')))
                        if _tt is not None:
                            _cp_track[_cl] = _tt.min
                            _cp_track_sym[_cl] = max(_cp_track_sym.get(_cl, 0.0), _tt.min)
                        _vt = _safe_coupled(rules_obj.coupled_pair_clearance(_a_id, _b_id, _cl, ('via', 'track')))
                        if _vt is not None:
                            _cp_vtrk[_cl] = _vt.min
                            _cp_layer_sym[_cl] = max(_cp_layer_sym.get(_cl, 0.0), _vt.min)
                        _vp = _safe_coupled(rules_obj.coupled_pair_clearance(_a_id, _b_id, _cl, ('via', 'pad')))
                        if _vp is not None:
                            _cp_vpad[_cl] = _vp.min
                        _tp_c = _safe_coupled(rules_obj.coupled_pair_clearance(_a_id, _b_id, _cl, ('track', 'pad')))
                        if _tp_c is not None:
                            _cp_tpad[_cl] = _tp_c.min
                        _vz = _safe_coupled(rules_obj.coupled_pair_clearance(_a_id, _b_id, _cl, ('via', 'zone')))
                        if _vz is not None:
                            _cp_vzone[_cl] = _vz.min
                        _tz = _safe_coupled(rules_obj.coupled_pair_clearance(_a_id, _b_id, _cl, ('track', 'zone')))
                        if _tz is not None:
                            _cp_tzone[_cl] = _tz.min
                        _pz = _safe_coupled(rules_obj.coupled_pair_clearance(_a_id, _b_id, _cl, ('pad', 'zone')))
                        if _pz is not None:
                            _cp_pzone[_cl] = _pz.min
                        _zz = _safe_coupled(rules_obj.coupled_pair_clearance(_a_id, _b_id, _cl, ('zone', 'zone')))
                        if _zz is not None:
                            _cp_zzone[_cl] = _zz.min
                    if (_cp_track or _cp_vtrk or _cp_vpad or _cp_tpad
                            or _cp_vzone or _cp_tzone or _cp_pzone or _cp_zzone):
                        _pair_has_any = True
                    _pair_entries[(_a_id, _b_id)] = {
                        'track': _cp_track,
                        'via_track': _cp_vtrk,
                        'via_pad': _cp_vpad,
                        'track_pad': _cp_tpad,
                        'via_zone': _cp_vzone,
                        'track_zone': _cp_tzone,
                        'pad_zone': _cp_pzone,
                        'zone_zone': _cp_zzone,
                        'stack': _cp_stack,
                    }
                if _pair_has_any:
                    _typed_out.update(_pair_entries)
                _pk_cp = frozenset((_p_id, _n_id))
                if _cp_track_sym or _cp_layer_sym or _cp_stack is not None:
                    _merged_out[_pk_cp] = {
                        'track': _cp_track_sym,
                        'layer': _cp_layer_sym,
                        'stack': _cp_stack,
                    }
        return _merged_out, _typed_out

    def _attach_board_rules(rules_obj):
        from net_keepouts import derive_area_keepouts as _nk_derive, attach as _nk_attach
        from pairwise_clearances import derive_pairwise_clearances as _pw_derive, attach as _pw_attach
        _cur_nk = getattr(pcb_data, '_net_keepouts', None)
        _cur_nk_gen = int(getattr(pcb_data, '_net_keepouts_gen', 0) or 0)
        _nk_still_owned = (
            hasattr(pcb_data, '_wave86_owned_nk_obj')
            and _cur_nk is getattr(pcb_data, '_wave86_owned_nk_obj')
            and _cur_nk_gen == getattr(pcb_data, '_wave86_owned_nk_gen', -1)
        )
        if not _nk_still_owned:
            pcb_data._wave86_caller_net_keepouts = list(_cur_nk or ())
        _cur_pw = getattr(pcb_data, '_pairwise_clearances', None)
        _cur_pw_gen = int(getattr(pcb_data, '_pairwise_clearances_gen', 0) or 0)
        _pw_still_owned = (
            hasattr(pcb_data, '_wave86_owned_pw_obj')
            and _cur_pw is getattr(pcb_data, '_wave86_owned_pw_obj')
            and _cur_pw_gen == getattr(pcb_data, '_wave86_owned_pw_gen', -1)
        )
        if not _pw_still_owned:
            pcb_data._wave86_caller_pairwise_clearances = list(_cur_pw or ())
        _pw_status = {}
        _nk_attach(pcb_data, _nk_derive(rules_obj, pcb_data))
        _pw_attach(pcb_data, _pw_derive(rules_obj, pcb_data, status_out=_pw_status))
        if _pw_status.get('incomplete'):
            raise RuntimeError('incomplete pairwise clearance derivation')
        if _pw_status.get('concrete_item_rules'):
            eff_cfg._wave86_concrete_item_rules = True
            eff_cfg._wave86_max_concrete_clr = max(
                float(getattr(eff_cfg, '_wave86_max_concrete_clr', 0.0) or 0.0),
                float(_pw_status.get('max_concrete_clearance', 0.0) or 0.0),
            )
        pcb_data._wave86_owned_nk_obj = getattr(pcb_data, '_net_keepouts', None)
        pcb_data._wave86_owned_nk_gen = int(getattr(pcb_data, '_net_keepouts_gen', 0) or 0)
        pcb_data._wave86_owned_pw_obj = getattr(pcb_data, '_pairwise_clearances', None)
        pcb_data._wave86_owned_pw_gen = int(getattr(pcb_data, '_pairwise_clearances_gen', 0) or 0)

    def _restore_board_rules():
        if hasattr(pcb_data, '_wave86_owned_nk_obj'):
            if (getattr(pcb_data, '_net_keepouts', None) is getattr(pcb_data, '_wave86_owned_nk_obj')
                    and int(getattr(pcb_data, '_net_keepouts_gen', 0) or 0) == getattr(pcb_data, '_wave86_owned_nk_gen', -1)):
                from net_keepouts import attach as _nk_attach_rm
                _nk_attach_rm(pcb_data, list(getattr(pcb_data, '_wave86_caller_net_keepouts', None) or ()))
            for _ca in ('_wave86_owned_nk_obj', '_wave86_owned_nk_gen', '_wave86_caller_net_keepouts'):
                try:
                    delattr(pcb_data, _ca)
                except Exception:
                    pass
        if hasattr(pcb_data, '_wave86_owned_pw_obj'):
            if (getattr(pcb_data, '_pairwise_clearances', None) is getattr(pcb_data, '_wave86_owned_pw_obj')
                    and int(getattr(pcb_data, '_pairwise_clearances_gen', 0) or 0) == getattr(pcb_data, '_wave86_owned_pw_gen', -1)):
                from pairwise_clearances import attach as _pw_attach_rm
                _pw_attach_rm(pcb_data, list(getattr(pcb_data, '_wave86_caller_pairwise_clearances', None) or ()))
            for _ca in ('_wave86_owned_pw_obj', '_wave86_owned_pw_gen', '_wave86_caller_pairwise_clearances'):
                try:
                    delattr(pcb_data, _ca)
                except Exception:
                    pass

    # Codex P2-H3, P3-H4, P7-H1, P8-H1/H2/H3, P16-H1/H2/H4/M1:
    # Select the ONE authoritative rule source FIRST, then derive ALL clearances,
    # coupled maps, and board attachments from that source so stale local DRU
    # state can never survive edits/removal while genuinely forwarded finalize
    # rules (sizing, pairwise, keepouts, coupled) stay active on DRU-less outputs.
    dru_src = project_from or getattr(pcb_data, 'source_path', None) or ''
    dru_path = ''
    pro_path = ''
    has_dru = False
    has_pro = False
    _dru_txt = None
    if dru_src:
        # Codex P42-H5 & P42-M3: consume pinned invocation snapshot directly so
        # disappearing/modified `.kicad_pro` or `.kicad_dru` after snapshot
        # acquisition cannot drop board minimums or swap DRU rules!
        from kicad_dru import get_pinned_project_snapshot as _prc_get_pin
        _pin_dr_snap = _prc_get_pin(pcb_data, dru_src)
        if isinstance(_pin_dr_snap, dict):
            has_pro = bool(_pin_dr_snap.get('pro_loaded'))
            pro_path = str(_pin_dr_snap.get('pro_path') or '')
            has_dru = bool(_pin_dr_snap.get('has_dru'))
            dru_path = str(_pin_dr_snap.get('dru_path') or '')
            _dru_txt = _pin_dr_snap.get('dru_text') if has_dru else None
        else:
            dru_path, has_dru = _prc_res_sib(dru_src, '.kicad_dru')
            pro_path, has_pro = _prc_res_sib(dru_src, '.kicad_pro')
            if has_dru:
                try:
                    with open(dru_path, 'r', encoding='utf-8') as _dru_chk:
                        _dru_txt = _dru_chk.read()
                    from design_rules import validate_dru_structure as _val_dru_s
                    _val_dru_s(_dru_txt)
                except Exception:
                    return None

    eff_cfg.board_copper_layers = list(board_cu)
    _rules_auth = None
    _local_dru_deleted = False

    try:
        if dru_src and (has_dru or has_pro):
            from design_rules import DesignRules as _DR_Cls
            cur_rules = _DR_Cls.from_project(
                pcb_data, dru_src,
                copper_layers=list(board_cu),
                dru_text=_dru_txt,
            )
            want_srcs = {os.path.realpath(dru_path), os.path.realpath(dru_src)}
            if cur_rules is None or os.path.realpath(getattr(cur_rules, 'source', '') or '') not in want_srcs:
                return None
            if list(getattr(cur_rules, 'copper_layers', None) or ()) != list(board_cu):
                return None
            if getattr(cur_rules, '_pro_invalid', False):
                return None
            if any('could not read' in str(_n) for _n in (getattr(cur_rules, 'notes', None) or ())):
                return None

            if has_dru and _dru_txt is not None:
                _rules_auth = cur_rules
                from kicad_dru import (
                    parse_dru_layer_clearances as _pdlc_snap,
                    parse_dru_track_clearances as _pdtc_snap,
                    effective_track_clearances as _etc_snap,
                    track_pair_clearance as _tpc_snap,
                    coupled_net_pairs as _cnp_snap,
                )
                # 1) Layer clearances (Codex P27-H2, P27-M1, P27-M2, P27-M4):
                # ALWAYS derive mandatory strict_all_copper DRU layer floors and merge
                # with caller `l_clrs` via max() so an explicit empty/lower map can NEVER
                # defeat mandatory DRU rules, and stamp ownership for downstream reuse!
                _dru_lmap = _reconstruct_dru_lc(cur_rules, list(board_cu), strict_all_copper=True)
                _install_lc_for_rules(cur_rules, _dru_lmap, _prc_proj_stem(dru_src))
                # 2) Track clearances & per-pair partner exemptions with implicit Default class
                _nets_map = {
                    nid: n.name for nid, n in (getattr(pcb_data, 'nets', None) or {}).items()
                    if getattr(n, 'name', None)
                }
                _raw_mems = getattr(cur_rules, 'memberships', None) or {}
                _mems = {
                    nid: (frozenset(_raw_mems[nid]) if _raw_mems.get(nid) else frozenset({'Default'}))
                    for nid in _nets_map
                }
                _dru_trules_raw, _tnotes = _pdtc_snap(_dru_txt)
                # Codex P29-M1: exclude layer-scoped TrackRules from layer-blind
                # track_clearances (they are evaluated per-layer via concrete/pairwise)!
                _dru_trules = [r for r in _dru_trules_raw if getattr(r, 'layer_clause', None) is None]
                _dru_tmap = (
                    _etc_snap(_dru_trules, _mems, _nets_map.keys(), routed_net_ids or _nets_map.keys())
                    if _dru_trules else {}
                )
                _merged_tc = dict(t_clrs)
                for _tk, _tv in _dru_tmap.items():
                    _merged_tc[_tk] = (
                        max(float(_merged_tc[_tk]), float(_tv))
                        if _tk in _merged_tc else float(_tv)
                    )
                eff_cfg.track_clearances = _merged_tc
                _fresh_tp = {}
                if _dru_trules and any(r.except_coupled for r in _dru_trules):
                    for _p_id, _n_id in _cnp_snap(_nets_map):
                        if _p_id in _dru_tmap or _n_id in _dru_tmap:
                            _uncoupled_v = _tpc_snap(
                                _dru_trules, _mems.get(_p_id, ()), _mems.get(_n_id, ()), 0.0,
                                coupled=False)[0]
                            _coupled_v = _tpc_snap(
                                _dru_trules, _mems.get(_p_id, ()), _mems.get(_n_id, ()), 0.0,
                                coupled=True)[0]
                            if _uncoupled_v > _coupled_v + 1e-9:
                                _caller_fl = max(float(t_clrs.get(_p_id, 0.0)), float(t_clrs.get(_n_id, 0.0)))
                                _fresh_tp[frozenset((_p_id, _n_id))] = max(float(_coupled_v), _caller_fl)
                # Merge per-pair explicit caller partner floors (Codex P16-H2, P19-H2):
                # ALWAYS floor at the mandatory pair-specific DRU minimum so a caller
                # partner override can NEVER defeat a mandatory non-exempt DRU rule!
                _cpl_local_set = {frozenset((_p_id, _n_id)) for _p_id, _n_id in _cnp_snap(_nets_map)}
                for _pk_e, _pv_e in _caller_explicit_tp.items():
                    _pair_e = tuple(_pk_e)
                    _fl_e = (max(float(t_clrs.get(_pair_e[0], 0.0)), float(t_clrs.get(_pair_e[1], 0.0)))
                             if len(_pair_e) == 2 else 0.0)
                    _mand_e = 0.0
                    if _dru_trules and len(_pair_e) == 2:
                        _mand_e = _tpc_snap(
                            _dru_trules, _mems.get(_pair_e[0], ()), _mems.get(_pair_e[1], ()),
                            0.0, coupled=(_pk_e in _cpl_local_set))[0]
                    _fresh_tp[_pk_e] = max(_fresh_tp.get(_pk_e, 0.0), float(_pv_e), _fl_e, float(_mand_e))
                eff_cfg.track_partner_clearances = _fresh_tp
                eff_cfg._track_clearances_from_dru = bool(not t_clrs and _dru_tmap)
                # 3) Rebuild BOTH symmetric & typed coupled maps strictly from cur_rules (Codex P16-H1)!
                _cp_sym_new, _cp_typed_new = _populate_coupled_maps(cur_rules, {})
                eff_cfg.coupled_pair_clearances = _cp_sym_new
                eff_cfg._wave86_coupled_typed = _cp_typed_new
                # 4) Board attachments from cur_rules
                _attach_board_rules(cur_rules)
            else:
                # has_pro is True, has_dru is False
                _local_rules_stem = (
                    (_prc_proj_stem(getattr(_caller_rules, 'source', '') or '') or _saved_rules_origin_stem)
                    if _caller_rules is not None else _saved_rules_origin_stem
                )
                _cur_stem = _prc_proj_stem(dru_src)
                _same_stem_del = bool(_cur_stem and _local_rules_stem and _local_rules_stem == _cur_stem)
                _anon_local_del = bool(not _cur_stem and not _local_rules_stem and not _forwarded_rules and _had_local_dru_prev)
                _local_dru_deleted = _same_stem_del or _anon_local_del
                _caller_has_auth_dru = _rules_has_authoritative_dru(_caller_rules)
                _use_caller_dru_over_pro = bool(
                    not _local_dru_deleted
                    and _caller_rules is not None
                    and (_forwarded_rules or _caller_has_auth_dru)
                )
                if _use_caller_dru_over_pro:
                    if _caller_rules is _cfg_rules_src_orig and _cfg_rebound_rules is not None:
                        _rules_auth = _cfg_rebound_rules
                    elif hasattr(_caller_rules, 'rebind_for_board'):
                        _rb_p, _ = _caller_rules.rebind_for_board(pcb_data, dst_path=_dst_pro_hint)
                        if _rb_p is None:
                            return None
                        _rules_auth = _rb_p
                    else:
                        _rules_auth = _caller_rules
                else:
                    _rules_auth = cur_rules
                _base_cp_no_dru = {} if _local_dru_deleted else _caller_cp
                _cp_sym_new, _cp_typed_new = _populate_coupled_maps(_rules_auth, _base_cp_no_dru)
                eff_cfg.coupled_pair_clearances = _cp_sym_new
                eff_cfg._wave86_coupled_typed = _cp_typed_new
                if _use_caller_dru_over_pro:
                    _fwd_lm = (
                        _reconstruct_dru_lc(_rules_auth, list(board_cu), strict_all_copper=True)
                        if _rules_has_authoritative_dru(_rules_auth) else {}
                    )
                    _install_lc_for_rules(_rules_auth, _fwd_lm, _local_rules_stem)
                    _attach_board_rules(_rules_auth)
                else:
                    # Codex P28-H2: even when `_caller_rules is None` (e.g. parent came
                    # from `install_layer_clearances(parent, None, src_path)`), preserve
                    # forwarded `dru_lc` overlay across different stems while clearing on
                    # confirmed same-stem deletion!
                    _lc_d_stem = str(_lc_state.get('dru_stem') or '')
                    _lc_same_del = bool(_cur_stem and _lc_d_stem and _lc_d_stem == _cur_stem)
                    _keep_lc_dru = (
                        dict(_lc_state['dru_lc'])
                        if (_lc_state['from_dru'] and not _lc_same_del)
                        else {}
                    )
                    _mlc_p = dict(l_clrs)
                    for _lk_p, _lv_p in _keep_lc_dru.items():
                        _mlc_p[_lk_p] = max(float(_mlc_p[_lk_p]), float(_lv_p)) if _lk_p in _mlc_p else float(_lv_p)
                    eff_cfg.layer_clearances = _mlc_p
                    _stamp_lc_own(
                        eff_cfg, caller_lc=l_clrs, dru_lc=_keep_lc_dru,
                        dru_stem=(_lc_d_stem if _keep_lc_dru else ''),
                    )
                    _restore_board_rules()
        else:
            # No sibling .kicad_dru and no .kicad_pro (or no dru_src)
            _caller_has_auth_dru_np = _rules_has_authoritative_dru(_caller_rules)
            _local_rules_stem = (
                (_prc_proj_stem(getattr(_caller_rules, 'source', '') or '') or _saved_rules_origin_stem)
                if _caller_has_auth_dru_np else _saved_rules_origin_stem
            )
            _cur_stem = _prc_proj_stem(dru_src)
            _same_stem_del = bool(_cur_stem and _local_rules_stem and _local_rules_stem == _cur_stem)
            _anon_local_del = bool(not _cur_stem and not _local_rules_stem and not _forwarded_rules and _had_local_dru_prev)
            _local_dru_deleted = _same_stem_del or _anon_local_del
            if _local_dru_deleted:
                _rules_auth = None
                eff_cfg.coupled_pair_clearances = {}
                eff_cfg._wave86_coupled_typed = {}
                # Check layer-map's OWN provenance stem independently (P28-H2)
                _lc_d_stem_del = str(_lc_state.get('dru_stem') or '')
                _keep_lc_del = (
                    dict(_lc_state['dru_lc'])
                    if (_lc_state['from_dru'] and _lc_d_stem_del and _cur_stem and _lc_d_stem_del != _cur_stem)
                    else {}
                )
                _mlc_del = dict(l_clrs)
                for _lk_d, _lv_d in _keep_lc_del.items():
                    _mlc_del[_lk_d] = max(float(_mlc_del[_lk_d]), float(_lv_d)) if _lk_d in _mlc_del else float(_lv_d)
                eff_cfg.layer_clearances = _mlc_del
                _stamp_lc_own(
                    eff_cfg, caller_lc=l_clrs, dru_lc=_keep_lc_del,
                    dru_stem=(_lc_d_stem_del if _keep_lc_del else ''),
                )
                _restore_board_rules()
            else:
                if _caller_rules is not None and _caller_rules is _cfg_rules_src_orig and _cfg_rebound_rules is not None:
                    _rules_auth = _cfg_rebound_rules
                elif _caller_rules is not None and hasattr(_caller_rules, 'rebind_for_board'):
                    _rb_np, _ = _caller_rules.rebind_for_board(pcb_data, dst_path=_dst_pro_hint)
                    if _rb_np is None:
                        return None
                    _rules_auth = _rb_np
                else:
                    _rules_auth = _caller_rules
                _cp_sym_new, _cp_typed_new = _populate_coupled_maps(_rules_auth, _caller_cp)
                eff_cfg.coupled_pair_clearances = _cp_sym_new
                eff_cfg._wave86_coupled_typed = _cp_typed_new
                if _rules_auth is not None:
                    _has_auth_dru_2 = _rules_has_authoritative_dru(_rules_auth)
                    _fwd_lm2 = (
                        _reconstruct_dru_lc(_rules_auth, list(board_cu), strict_all_copper=True)
                        if _has_auth_dru_2 else {}
                    )
                    _fwd_stem2 = _local_rules_stem
                    # Codex P29-M3: ONLY fall back to saved `_lc_state['dru_lc']` when
                    # authoritative DRU reconstruction is unavailable — preserve an
                    # intentionally empty strict reconstruction!
                    if not _has_auth_dru_2 and _lc_state['from_dru']:
                        _lc_d_stem2 = str(_lc_state.get('dru_stem') or '')
                        if not (_cur_stem and _lc_d_stem2 and _lc_d_stem2 == _cur_stem):
                            _fwd_lm2 = dict(_lc_state['dru_lc'])
                            _fwd_stem2 = _lc_d_stem2
                    _install_lc_for_rules(_rules_auth if _has_auth_dru_2 else None, _fwd_lm2, _fwd_stem2)
                    _attach_board_rules(_rules_auth)
                else:
                    # Codex P28-H2: preserve forwarded DRU layer map when parent.rules is None
                    _lc_d_stem3 = str(_lc_state.get('dru_stem') or '')
                    _lc_same_del3 = bool(_cur_stem and _lc_d_stem3 and _lc_d_stem3 == _cur_stem)
                    _keep_lc_dru3 = (
                        dict(_lc_state['dru_lc'])
                        if (_lc_state['from_dru'] and not _lc_same_del3)
                        else {}
                    )
                    _mlc3 = dict(l_clrs)
                    for _lk3, _lv3 in _keep_lc_dru3.items():
                        _mlc3[_lk3] = max(float(_mlc3[_lk3]), float(_lv3)) if _lk3 in _mlc3 else float(_lv3)
                    eff_cfg.layer_clearances = _mlc3
                    _stamp_lc_own(
                        eff_cfg, caller_lc=l_clrs, dru_lc=_keep_lc_dru3,
                        dru_stem=(_lc_d_stem3 if _keep_lc_dru3 else ''),
                    )
                    _restore_board_rules()
    except Exception:
        return None

    eff_cfg.rules = _rules_auth
    _eff_dru_tc_map: Dict[int, float] = {}
    _eff_dru_tp_map: Dict[frozenset, float] = {}
    _eff_dru_fwd = False
    _eff_dru_stem = ''
    if has_dru:
        _eff_dru_tc_map = dict(_dru_tmap)
        _eff_dru_tp_map = {
            _pk_d: _pv_d for _pk_d, _pv_d in eff_cfg.track_partner_clearances.items()
            if _pk_d not in _caller_explicit_tp
        }
        _eff_dru_fwd = False
        _eff_dru_stem = _prc_proj_stem(dru_src)
    else:
        # Codex P16-M1, P16-H2, P17-H4, P17-H5, P18-H2, P18-H4, P18-M2:
        # 1) Determine track-map retention from track-map's OWN provenance (_dru_tc_stem vs _cur_stem),
        #    so local DesignRules absence/deletion NEVER discards genuinely forwarded track maps!
        # 2) When forwarded DesignRules carry _dru_text and no forwarded track map was supplied,
        #    reconstruct track clearances AND partner exemptions using the EXACT same
        #    parse_dru_track_clearances + _rules_auth.memberships pipeline as local DRUs!
        _cur_stem_tc = _prc_proj_stem(dru_src)
        _tc_same_board_deleted = bool(
            _dru_tc_stem and _cur_stem_tc and _dru_tc_stem == _cur_stem_tc
        )
        _keep_fwd_dru_tc = bool(_dru_tc_forwarded and not _tc_same_board_deleted)
        _eff_dru_tc_map = dict(_inherited_dru_tc) if _keep_fwd_dru_tc else {}
        _reconstructed_from_rules = False
        _fwd_trules_parsed = []
        _fwd_mems_parsed = {}
        _fwd_cpl_pairs = set()
        # Codex P20-H1, P20-H2, P20-H3: ALWAYS evaluate forwarded _rules_auth
        # independently of track_clearances kwarg and merge per-net into _eff_dru_tc_map
        # so partial forwarded maps or explicit low track_clearances NEVER drop mandatory
        # DRU clearances!
        _rec_pair_mand_fb = {}
        # Codex P22-H3 & P22-M2: activate rule reconstruction & stale-exemption
        # purging ONLY when _rules_auth carries an authoritative DRU snapshot
        # (including an intentionally empty DRU), NEVER for a placeholder
        # .kicad_pro-only / empty DesignRules object (which must leave synthetic
        # forwarded exemptions intact across multi-hop DRU-less forwarding)!
        _auth_rules_active = bool(
            not _local_dru_deleted
            and _rules_has_authoritative_dru(_rules_auth)
            and (_caller_rules is not None)
        )
        if _auth_rules_active:
            _fwd_dru_text = getattr(_rules_auth, '_dru_text', None)
            _fwd_nets_map = {
                nid: n.name for nid, n in (getattr(pcb_data, 'nets', None) or {}).items()
                if getattr(n, 'name', None)
            }
            if _fwd_dru_text is not None:
                try:
                    from kicad_dru import (
                        parse_dru_track_clearances as _pdtc_fwd,
                        effective_track_clearances as _etc_fwd,
                        track_pair_clearance as _tpc_fwd,
                        coupled_net_pairs as _cnp_fwd,
                    )
                    _fwd_trules_raw, _ = _pdtc_fwd(_fwd_dru_text) if _fwd_dru_text else ([], [])
                    # Codex P29-M1, P30-M1: exclude layer-scoped TrackRules from
                    # layer-blind track_clearances (evaluated per-layer via concrete/
                    # pairwise) and rebuild derived DRU track_clearances from scratch
                    # whenever authoritative DRU text is present so parent layer-scoped
                    # rules never leak across finalize!
                    _fwd_trules_parsed = [r for r in _fwd_trules_raw if getattr(r, 'layer_clause', None) is None]
                    _fresh_fwd_dru_tc = {}
                    _fresh_fwd_dru_tp = {}
                    if _fwd_trules_parsed:
                        _raw_fm = getattr(_rules_auth, 'memberships', None) or {}
                        _fwd_mems_parsed = {
                            nid: (frozenset(_raw_fm[nid]) if _raw_fm.get(nid) else frozenset({'Default'}))
                            for nid in _fwd_nets_map
                        }
                        _fwd_cpl_pairs = {frozenset((_p, _n)) for _p, _n in _cnp_fwd(_fwd_nets_map)}
                        _fwd_tmap = _etc_fwd(
                            _fwd_trules_parsed, _fwd_mems_parsed,
                            _fwd_nets_map.keys(), routed_net_ids or _fwd_nets_map.keys(),
                        )
                        if _fwd_tmap:
                            _had_existing_tc = bool(_eff_dru_tc_map)
                            for _fk, _fv in _fwd_tmap.items():
                                _fresh_fwd_dru_tc[int(_fk)] = float(_fv)
                            _keep_fwd_dru_tc = True
                            if not _had_existing_tc:
                                _reconstructed_from_rules = True
                        if _fwd_tmap and any(r.except_coupled for r in _fwd_trules_parsed):
                            for _p_id, _n_id in _cnp_fwd(_fwd_nets_map):
                                if _p_id in _fwd_tmap or _n_id in _fwd_tmap:
                                    _unc_v = _tpc_fwd(
                                        _fwd_trules_parsed, _fwd_mems_parsed.get(_p_id, ()),
                                        _fwd_mems_parsed.get(_n_id, ()), 0.0, coupled=False)[0]
                                    _cpl_v = _tpc_fwd(
                                        _fwd_trules_parsed, _fwd_mems_parsed.get(_p_id, ()),
                                        _fwd_mems_parsed.get(_n_id, ()), 0.0, coupled=True)[0]
                                    if _unc_v > _cpl_v + 1e-9:
                                        _fresh_fwd_dru_tp[frozenset((_p_id, _n_id))] = float(_cpl_v)
                                        _keep_fwd_dru_tc = True
                    _eff_dru_tc_map = _fresh_fwd_dru_tc
                    _caller_forwarded_dru_tp = _fresh_fwd_dru_tp
                except Exception:
                    return None
            else:
                # Codex P19-H4, P20-H1, P27-M3, P31-M2: _dru_text missing on
                # authoritative forwarded DesignRules -- rebuild derived layer-independent
                # Track-Track maps from scratch via shared helper so parent F.Cu-only
                # rules never survive in `_eff_dru_tc_map`; fail closed on any error!
                try:
                    _had_existing_tc = bool(_eff_dru_tc_map)
                    _rec_tc, _fresh_rec_dru_tp, _rec_pm_tl = _reconstruct_dru_tc_tl(
                        _rules_auth, pcb_data, list(board_cu),
                        routed_net_ids=routed_net_ids, eff_clr=eff_clr,
                    )
                    _rec_pair_mand_fb.update(_rec_pm_tl)
                    _eff_dru_tc_map = dict(_rec_tc)
                    _caller_forwarded_dru_tp = dict(_fresh_rec_dru_tp)
                    if _rec_tc:
                        _keep_fwd_dru_tc = True
                        if not _had_existing_tc:
                            _reconstructed_from_rules = True
                except Exception:
                    return None
        _merged_no_dru_tc = dict(_eff_dru_tc_map)
        for _tk_e, _tv_e in t_clrs.items():
            _merged_no_dru_tc[_tk_e] = (
                max(float(_merged_no_dru_tc[_tk_e]), float(_tv_e))
                if _tk_e in _merged_no_dru_tc else float(_tv_e)
            )
        eff_cfg.track_clearances = _merged_no_dru_tc
        _merged_no_dru_tp = {}
        if _keep_fwd_dru_tc:
            for _pk_f, _pv_f in _caller_forwarded_dru_tp.items():
                _pair_f = tuple(_pk_f)
                if len(_pair_f) == 2:
                    _fl_f = max(float(t_clrs.get(_pair_f[0], 0.0)), float(t_clrs.get(_pair_f[1], 0.0)))
                    _gen_f = max(float(_merged_no_dru_tc.get(_pair_f[0], 0.0)),
                                 float(_merged_no_dru_tc.get(_pair_f[1], 0.0)))
                    _cl_f = max(float(_pv_f), _fl_f)
                    # Codex P21-M3: always preserve derived partner baseline in
                    # ownership state; filter only _merged_no_dru_tp for pricing!
                    _eff_dru_tp_map[_pk_f] = float(_pv_f)
                    if _gen_f > _cl_f + 1e-9:
                        _merged_no_dru_tp[_pk_f] = _cl_f
                else:
                    _merged_no_dru_tp[_pk_f] = float(_pv_f)
                    _eff_dru_tp_map[_pk_f] = float(_pv_f)
        for _pk_e, _pv_e in _caller_explicit_tp.items():
            _pair_e = tuple(_pk_e)
            _fl_e = (max(float(t_clrs.get(_pair_e[0], 0.0)), float(t_clrs.get(_pair_e[1], 0.0)))
                     if len(_pair_e) == 2 else 0.0)
            # Codex P19-H2: mandatory DRU pair minimum floors caller partner overrides!
            _mand_e = 0.0
            if len(_pair_e) == 2:
                if _fwd_trules_parsed:
                    from kicad_dru import track_pair_clearance as _tpc_m2
                    _mand_e = _tpc_m2(
                        _fwd_trules_parsed, _fwd_mems_parsed.get(_pair_e[0], ()),
                        _fwd_mems_parsed.get(_pair_e[1], ()), 0.0,
                        coupled=(_pk_e in _fwd_cpl_pairs))[0]
                elif _pk_e in _rec_pair_mand_fb:
                    _mand_e = float(_rec_pair_mand_fb[_pk_e])
                elif _pk_e in _eff_dru_tp_map:
                    _mand_e = float(_eff_dru_tp_map[_pk_e])
                elif _eff_dru_tc_map:
                    _mand_e = max(float(_eff_dru_tc_map.get(_pair_e[0], 0.0)),
                                  float(_eff_dru_tc_map.get(_pair_e[1], 0.0)))
            _merged_no_dru_tp[_pk_e] = max(float(_pv_e), _fl_e, float(_mand_e))
        eff_cfg.track_partner_clearances = _merged_no_dru_tp
        _eff_dru_fwd = bool(_keep_fwd_dru_tc and _eff_dru_tc_map)
        # Codex P19-H1: preserve empty synthetic stem when retaining an existing
        # forwarded map; only assign _rules_auth's stem when we reconstructed from it!
        _eff_dru_stem = (
            _prc_proj_stem(getattr(_rules_auth, 'source', '') or '')
            if (_reconstructed_from_rules and _rules_auth is not None)
            else _dru_tc_stem
        )

    # Stamp canonical per-net / per-pair ownership via kicad_dru so BOTH direct
    # anchoring and finalize see identical provenance (Codex P17-H2/H3/H5/M1)!
    _origin_stem_out = (
        _prc_proj_stem(dru_src) if has_dru
        else ('' if _local_dru_deleted else (
            _prc_proj_stem(getattr(_rules_auth, 'source', '') or '') or _saved_rules_origin_stem
            if _rules_auth is not None else ''
        ))
    )
    eff_cfg._wave86_caller_layer_clearances = dict(l_clrs)
    eff_cfg._wave86_caller_coupled_pair_clearances = ({} if (has_dru or _local_dru_deleted) else dict(_caller_cp))
    eff_cfg._wave86_caller_rules = (None if _local_dru_deleted else _rules_auth)
    eff_cfg._wave86_forwarded_rules = bool(not has_dru and not _local_dru_deleted and _rules_has_authoritative_dru(_rules_auth) and _caller_rules is not None)
    eff_cfg._wave86_had_local_dru = bool(has_dru)
    eff_cfg._wave86_rules_origin_stem = _origin_stem_out
    from pairwise_clearances import has_any_concrete_clearance_rule as _has_any_conc_tc
    if (_rules_auth is not None and _rules_has_authoritative_dru(_rules_auth)
            and _has_any_conc_tc(_rules_auth, board_cu)):
        # Codex P32-M2: keep caller-owned floors independent from DRU-derived
        # track maps when concrete precedence applies (DRU Track-Track rules are
        # evaluated per-layer in exact KiCad precedence order by `_concrete_rule_clr`).
        eff_cfg.track_clearances = dict(t_clrs)
        _caller_tp_only = {}
        for _pk_co, _pv_co in _caller_explicit_tp.items():
            _pr_co = tuple(_pk_co)
            _fl_co = (max(float(t_clrs.get(_pr_co[0], 0.0)), float(t_clrs.get(_pr_co[1], 0.0)))
                      if len(_pr_co) == 2 else 0.0)
            _caller_tp_only[_pk_co] = max(float(_pv_co), _fl_co)
        eff_cfg.track_partner_clearances = _caller_tp_only
    _stamp_tc_own(
        eff_cfg,
        explicit_tc=t_clrs,
        dru_tc=_eff_dru_tc_map,
        explicit_tp=_caller_explicit_tp,
        dru_tp=_eff_dru_tp_map,
        dru_forwarded=_eff_dru_fwd,
        dru_stem=_eff_dru_stem,
        bump_gen=False,
    )
    # Codex P52-H1 & P52-H2: enforce destination project board_min floors
    # (min_clearance, min_hole_to_hole, min_copper_edge_clearance, hole_clearance)
    # AND Default netclass clearance consistently on candidate copper!
    _p52_bm_srcs = []
    if isinstance(_dst_pro_snap, dict):
        if isinstance(_dst_pro_snap.get('board_min'), dict):
            _p52_bm_srcs.append(_dst_pro_snap['board_min'])
        _p52_dflt_c = (_dst_pro_snap.get('classes') or {}).get('Default')
        if isinstance(_p52_dflt_c, dict) and _p52_dflt_c.get('clearance') is not None:
            _p52_dv = _fnonneg(_p52_dflt_c.get('clearance'), 0.0)
            if _p52_dv is not None and _p52_dv > eff_clr:
                eff_clr = _p52_dv
    _p52_r_eff = getattr(eff_cfg, 'rules', None)
    if _p52_r_eff is not None:
        if isinstance(getattr(_p52_r_eff, 'board_min', None), dict):
            _p52_bm_srcs.append(_p52_r_eff.board_min)
        _p52_rdflt = (getattr(_p52_r_eff, 'classes', None) or {}).get('Default')
        if isinstance(_p52_rdflt, dict) and _p52_rdflt.get('clearance') is not None:
            _p52_rdv = _fnonneg(_p52_rdflt.get('clearance'), 0.0)
            if _p52_rdv is not None and _p52_rdv > eff_clr:
                eff_clr = _p52_rdv
    for _p52_bm in _p52_bm_srcs:
        for _bk_c in ('min_clearance', 'clearance'):
            if _p52_bm.get(_bk_c) is not None:
                _v_bc = _fnonneg(_p52_bm.get(_bk_c), 0.0)
                if _v_bc is not None and _v_bc > eff_clr:
                    eff_clr = _v_bc
        for _bk_h2h in ('min_hole_to_hole', 'hole_to_hole'):
            if _p52_bm.get(_bk_h2h) is not None:
                _v_bh2h = _fnonneg(_p52_bm.get(_bk_h2h), 0.0)
                if _v_bh2h is not None and _v_bh2h > eff_h2h:
                    eff_h2h = _v_bh2h
        for _bk_edg in ('min_copper_edge_clearance', 'edge_clearance'):
            if _p52_bm.get(_bk_edg) is not None:
                _v_bedge = _fnonneg(_p52_bm.get(_bk_edg), 0.0)
                if _v_bedge is not None and _v_bedge > eff_edge:
                    eff_edge = _v_bedge
        for _bk_hc in ('min_hole_clearance', 'hole_clearance', 'min_through_hole_clearance'):
            if _p52_bm.get(_bk_hc) is not None:
                _v_bhc = _fnonneg(_p52_bm.get(_bk_hc), 0.0)
                if _v_bhc is not None and _v_bhc > eff_hc:
                    eff_hc = _v_bhc
    # Codex P53-H3: propagate destination project board_min['min_clearance'] AND
    # Default.clearance into nc_map & eff_cfg.net_clearances so ZoneFillModel
    # carves the full project clearance floor on every net!
    _p53_proj_clr = 0.0
    if isinstance(_dst_pro_snap, dict):
        _d_c = (_dst_pro_snap.get('classes') or {}).get('Default')
        if isinstance(_d_c, dict) and _d_c.get('clearance') is not None:
            _v_dc = _fnonneg(_d_c.get('clearance'), 0.0)
            if _v_dc is not None and _v_dc > _p53_proj_clr:
                _p53_proj_clr = _v_dc
    if _p52_r_eff is not None:
        _rd_c = (getattr(_p52_r_eff, 'classes', None) or {}).get('Default')
        if isinstance(_rd_c, dict) and _rd_c.get('clearance') is not None:
            _v_rdc = _fnonneg(_rd_c.get('clearance'), 0.0)
            if _v_rdc is not None and _v_rdc > _p53_proj_clr:
                _p53_proj_clr = _v_rdc
    for _p52_bm in _p52_bm_srcs:
        for _bk_c in ('min_clearance', 'clearance'):
            if _p52_bm.get(_bk_c) is not None:
                _v_bc = _fnonneg(_p52_bm.get(_bk_c), 0.0)
                if _v_bc is not None and _v_bc > _p53_proj_clr:
                    _p53_proj_clr = _v_bc
    if _p53_proj_clr > 0.0:
        _nc_raised = dict(nc_map)
        for _nid_p53 in (getattr(pcb_data, 'nets', None) or ()):
            _inid_p53 = int(_nid_p53)
            if _inid_p53 == 0:
                continue
            _prev_p53 = _nc_raised.get(_inid_p53)
            if _prev_p53 is None or _p53_proj_clr > _prev_p53:
                _nc_raised[_inid_p53] = _p53_proj_clr
            # Codex P54-M2: record project/Default floor in _pro_nc_for_own so
            # reusing eff_cfg after the project loosens does NOT treat the old
            # project floor as a stale caller-owned override!
            _prev_po = _pro_nc_for_own.get(_inid_p53)
            if _prev_po is None or _p53_proj_clr > _prev_po:
                _pro_nc_for_own[_inid_p53] = _p53_proj_clr
                if _pro_stem_for_own:
                    _pro_stems_for_own[_inid_p53] = _pro_stem_for_own
        nc_map = _nc_raised
        eff_cfg.net_clearances = dict(nc_map)
        _prc_stamp_nc_own(
            eff_cfg,
            caller_nc=_caller_nc_for_own,
            pro_nc=_pro_nc_for_own,
            pro_stem=_pro_stem_for_own,
            pro_stems=_pro_stems_for_own,
        )
    eff_clr = max(float(getattr(eff_cfg, 'clearance', 0.0) or 0.0), eff_clr)
    eff_h2h = max(float(getattr(eff_cfg, 'hole_to_hole_clearance', 0.0) or 0.0), eff_h2h)
    eff_edge = max(float(getattr(eff_cfg, 'board_edge_clearance', 0.0) or 0.0), eff_edge)
    eff_hc = max(float(getattr(eff_cfg, 'hole_clearance', 0.0) or 0.0), eff_hc)
    eff_cfg.clearance = eff_clr
    eff_cfg.hole_to_hole_clearance = eff_h2h
    eff_cfg.board_edge_clearance = eff_edge
    eff_cfg.hole_clearance = eff_hc
    eff_cfg.min_track_width = eff_min_w
    eff_cfg._wave86_caller_scalars = dict(_w86_caller_scalars)
    eff_cfg._wave86_resolved_scalars = {
        'clearance': eff_clr,
        'track_width': float(getattr(eff_cfg, 'track_width', eff_w)),
        'min_track_width': float(eff_min_w),
        'hole_to_hole_clearance': eff_h2h,
        'board_edge_clearance': eff_edge,
        'hole_clearance': eff_hc,
        'same_net_pad_clearance': eff_snpc,
    }
    return {
        'config': eff_cfg,
        'board_cu': board_cu,
        'eff_clr': eff_clr,
        'eff_w': eff_w,
        'eff_min_w': eff_min_w,
        'tracks_allowed_by_size': tracks_allowed_by_size,
        'eff_vsize': eff_vsize,
        'eff_vdrill': eff_vdrill,
        'eff_h2h': eff_h2h,
        'eff_edge': eff_edge,
        'eff_hc': eff_hc,
        'eff_snpc': eff_snpc,
        'nc_map': nc_map,
        'strict_sizes': strict_sizes,
    }


def _declared_rule_min(res, preserve_board_mins: bool = False) -> Optional[float]:
    """Return the board/DRU-declared minimum from a DesignRules.resolve() result
    (ignoring generic fab-floor fallbacks when the board declared no rule),
    honoring the active fab_tiers escalation policy for board minimums AND
    preserving board minimums whenever output-project writeback is disabled
    (Codex P3-H8, P67-H5)."""
    kmin = getattr(res, 'kicad_min', None)
    if kmin is None:
        return None
    src_lbl = str(getattr(res, 'min_source', '') or getattr(res, 'source', '') or '')
    if not src_lbl or src_lbl in ('none', 'fab floor'):
        return None
    if src_lbl == 'board minimum' and not preserve_board_mins:
        try:
            from fab_tiers import get_escalation_policy
            if get_escalation_policy()[0] == 'fab':
                return None
        except Exception:
            pass
    v = float(kmin)
    return v if math.isfinite(v) and v > 0.0 else None


def _physical_fab_limits(n_cu_layers: int) -> Tuple[float, float, float, float]:
    """Return `(track_width_min, via_diameter_min, via_drill_min, radial_annular_min)`
    from `fab_tiers.physical_fab_floor` (Codex P67-H4)."""
    try:
        from fab_tiers import physical_fab_floor as _pff_prc
        fl = _pff_prc(max(2, int(n_cu_layers or 4)))
        tw_f = float(fl.get('track_width', 0.0762) or 0.0762)
        vd_f = float(fl.get('via_diameter', 0.25) or 0.25)
        dr_f = float(fl.get('via_drill', 0.15) or 0.15)
        aw_f = max(0.05, (vd_f - dr_f) * 0.5)
        return (tw_f, vd_f, dr_f, aw_f)
    except Exception:
        return (0.0762, 0.25, 0.15, 0.05)


def _may_narrow_now() -> bool:
    try:
        from fab_tiers import may_narrow as _mn_prc
        return bool(_mn_prc())
    except Exception:
        return True


def commit_narrowing_events(events) -> None:
    """Commit staged narrowing events to the `fab_tiers` ledger AFTER delivery
    succeeds (Codex P67-M3)."""
    if not events:
        return
    try:
        from fab_tiers import note_narrowing as _ft_note_nar
        for _ev in events:
            _ft_note_nar(
                _ev['net_id'], _ev['kind'], _ev['requested'], _ev['delivered'],
                _ev['site'], count=_ev.get('count', 1), net_name=_ev.get('net_name'),
            )
    except Exception:
        pass


def _resolve_candidate_width(eff_cfg, net_id: int, layer: str, eff_min_w: float,
                             strict_sizes: bool,
                             error_out: Optional[list] = None,
                             preserve_board_mins: bool = False,
                             n_cu_layers: int = 4) -> Optional[float]:
    """Resolve and validate bridge track width for `(net_id, layer)` honoring
    strict_sizes, escalation policy (`--escalation off`), physical fab floor,
    retained board minimums (`--no-fix-drc-settings`), coplanar widths, and
    installed DRU/board bounds (Codex H-L, P2-M5, P3-H8, P56-L1, P67-H4, P67-H5, P67-M2)."""
    try:
        w = float(eff_cfg.get_net_track_width(net_id, layer))
    except Exception as _tw_e1:
        if isinstance(error_out, list):
            error_out.append(f'track_width_lookup_error: {type(_tw_e1).__name__}: {_tw_e1}')
        return None
    if not math.isfinite(w) or w <= 0.0:
        return None
    _sz_eps = 1e-9  # Codex P52-M6: picometre epsilon (never admit a 1 nm DRU violation!)
    # Codex P57-H3 & P68-M3: quantize BOTH candidate width AND requested min floor
    # to 6-decimal KiCad serialized precision BEFORE sizing checks!
    w = round(w, 6)
    eff_min_w = round(float(eff_min_w), 6) if (eff_min_w is not None and math.isfinite(eff_min_w)) else eff_min_w
    _orig_w = w
    if w <= 0.0:
        return None
    _no_narrow = bool(strict_sizes or not _may_narrow_now())
    if w < eff_min_w - _sz_eps:
        if strict_sizes:
            return None
        w = round(math.ceil((eff_min_w - _sz_eps) * 1e6) * 1e-6, 6)
    rules = getattr(eff_cfg, 'rules', None)
    if rules is not None and (getattr(rules, 'rules', None) or getattr(rules, 'board_min', None)):
        try:
            a_item = rules.item_for_net(net_id or 0, 'track', layer)
            r_tw = rules.resolve('track_width', a_item, None, layer)
            tw_min = _declared_rule_min(r_tw, preserve_board_mins=preserve_board_mins)
            tw_max = getattr(r_tw, 'max', None)
            if tw_min is not None and w < tw_min - _sz_eps:
                if strict_sizes:
                    return None
                w = round(math.ceil((tw_min - _sz_eps) * 1e6) * 1e-6, 6)
            if tw_max is not None and math.isfinite(tw_max) and w > float(tw_max) + _sz_eps:
                if _no_narrow:
                    return None
                w = round(math.floor((float(tw_max) + _sz_eps) * 1e6) * 1e-6, 6)
            if (w <= 0.0
                    or w < eff_min_w - _sz_eps
                    or (tw_min is not None and w < tw_min - _sz_eps)
                    or (tw_max is not None and math.isfinite(tw_max) and w > float(tw_max) + _sz_eps)):
                return None
        except Exception as _tw_e2:
            if isinstance(error_out, list):
                error_out.append(f'track_width_rule_error: {type(_tw_e2).__name__}: {_tw_e2}')
            return None
    # Codex P67-H4, P67-M2, P68-H4: enforce physical fab track floor
    # UNCONDITIONALLY (including explicit subfloor requests!) AND enforce
    # --escalation off / strict_sizes whenever narrowed.
    _phys_tw_min, _, _, _ = _physical_fab_limits(n_cu_layers)
    if w < _phys_tw_min - _sz_eps:
        return None
    if w < _orig_w - _sz_eps and _no_narrow:
        return None
    if not (math.isfinite(w) and w > 0.0 and w >= eff_min_w - _sz_eps):
        return None
    return w


def _resolve_candidate_via(eff_cfg, net_id: int, fallback_size: float, fallback_drill: float,
                           *, layer: Optional[str] = None,
                           layers: Optional[List[str]] = None,
                           strict_sizes: bool = False,
                           error_out: Optional[list] = None,
                           preserve_board_mins: bool = False,
                           n_cu_layers: int = 4) -> Optional[Tuple[float, float]]:
    """Resolve per-net `(via_size, via_drill)` via `eff_cfg.net_via(net_id)` and
    enforce installed DRU/board `via_diameter`, `hole_size`, and `annular_width`
    min/max bounds across the full through-via layer span (Codex P2-M5, P3-H8, P4-H5, P55-M5)."""
    if eff_cfg is not None and hasattr(eff_cfg, 'net_via'):
        try:
            vs, vd = eff_cfg.net_via(net_id)
            vs, vd = float(vs), float(vd)
        except Exception as _nv_err:
            if isinstance(error_out, list):
                error_out.append(f'{type(_nv_err).__name__}: {_nv_err}')
            return None
    else:
        vs, vd = float(fallback_size), float(fallback_drill)
    if not (math.isfinite(vs) and math.isfinite(vd)):
        return None
    # Codex P57-H3: quantize to 6-decimal KiCad serialized precision BEFORE rule evaluation
    # and dimensional invariant checks (prevents zero-drill / zero-annular / drill-threshold bypass)!
    _sz_eps = 1e-9  # Codex P52-M6: picometre epsilon
    vs = round(vs, 6)
    vd = round(vd, 6)
    _req_vs_q = vs
    _req_vd_q = vd
    _req_aw_q = max(0.0, (_req_vs_q - _req_vd_q) * 0.5)
    if not (vs > 0.0 and vd > 0.0 and vd < vs):
        return None
    rules = getattr(eff_cfg, 'rules', None)
    if rules is not None and (getattr(rules, 'rules', None) or getattr(rules, 'board_min', None)):
        try:
            span = list(layers) if layers else ([layer] if layer is not None else [None])
            _span_lyrs = frozenset(l for l in span if l is not None)
            # Codex P52-H3: construct complete through-via RuleItem with via_type,
            # plated, layers, and hole_size_x/y; re-evaluate once if drill adjusts!
            _via_converged = False
            for _via_pass in range(8):
                vd_min: Optional[float] = None
                vd_max: Optional[float] = None
                hs_min: Optional[float] = None
                hs_max: Optional[float] = None
                aw_min: Optional[float] = None
                aw_max: Optional[float] = None
                for lyr in span:
                    a_item = rules.item_for_net(
                        net_id or 0, 'via', lyr,
                        layers=(_span_lyrs if _span_lyrs else None),
                        via_type='through', plated=True,
                        hole_size_x=vd, hole_size_y=vd,
                    )
                    r_vd = rules.resolve('via_diameter', a_item, None, lyr)
                    r_hs = rules.resolve('hole_size', a_item, None, lyr)
                    r_aw = rules.resolve('annular_width', a_item, None, lyr)
                    c_vd_min = _declared_rule_min(r_vd, preserve_board_mins=preserve_board_mins)
                    if c_vd_min is not None:
                        vd_min = c_vd_min if vd_min is None else max(vd_min, c_vd_min)
                    c_vd_max = getattr(r_vd, 'max', None)
                    if c_vd_max is not None and math.isfinite(c_vd_max):
                        vd_max = float(c_vd_max) if vd_max is None else min(vd_max, float(c_vd_max))
                    c_hs_min = _declared_rule_min(r_hs, preserve_board_mins=preserve_board_mins)
                    if c_hs_min is not None:
                        hs_min = c_hs_min if hs_min is None else max(hs_min, c_hs_min)
                    c_hs_max = getattr(r_hs, 'max', None)
                    if c_hs_max is not None and math.isfinite(c_hs_max):
                        hs_max = float(c_hs_max) if hs_max is None else min(hs_max, float(c_hs_max))
                    c_aw_min = _declared_rule_min(r_aw, preserve_board_mins=preserve_board_mins)
                    if c_aw_min is not None:
                        aw_min = c_aw_min if aw_min is None else max(aw_min, c_aw_min)
                    c_aw_max = getattr(r_aw, 'max', None)
                    if c_aw_max is not None and math.isfinite(c_aw_max):
                        aw_max = float(c_aw_max) if aw_max is None else min(aw_max, float(c_aw_max))

                _prev_vd, _prev_vs = vd, vs
                if hs_min is not None and vd < hs_min - _sz_eps:
                    if strict_sizes:
                        return None
                    vd = hs_min
                if hs_max is not None and vd > hs_max + _sz_eps:
                    return None
                need_vs = vs
                if vd_min is not None:
                    need_vs = max(need_vs, vd_min)
                if aw_min is not None:
                    need_vs = max(need_vs, vd + 2.0 * aw_min)
                if need_vs > vs + _sz_eps:
                    if strict_sizes:
                        return None
                    vs = need_vs
                if vd_max is not None and vs > vd_max + _sz_eps:
                    return None
                if aw_max is not None and (vs - vd) * 0.5 > aw_max + _sz_eps:
                    if strict_sizes or not _may_narrow_now():
                        return None
                    cand_vd = vs - 2.0 * aw_max
                    if cand_vd > 0.0 and (hs_max is None or cand_vd <= hs_max + _sz_eps) and (hs_min is None or cand_vd >= hs_min - _sz_eps):
                        vd = cand_vd
                    else:
                        cand_vs = vd + 2.0 * aw_max
                        if cand_vs > vd and (vd_min is None or cand_vs >= vd_min - _sz_eps) and (vd_max is None or cand_vs <= vd_max + _sz_eps):
                            vs = cand_vs
                        else:
                            return None
                if aw_min is not None and (vs - vd) * 0.5 < aw_min - _sz_eps:
                    return None
                if aw_max is not None and (vs - vd) * 0.5 > aw_max + _sz_eps:
                    return None
                vs = round(vs, 6)
                vd = round(vd, 6)
                if not (vs > 0.0 and vd > 0.0 and vd < vs):
                    return None
                if abs(vd - _prev_vd) <= _sz_eps and abs(vs - _prev_vs) <= _sz_eps:
                    if ((vd_min is not None and vs < vd_min - _sz_eps)
                            or (vd_max is not None and vs > vd_max + _sz_eps)
                            or (hs_min is not None and vd < hs_min - _sz_eps)
                            or (hs_max is not None and vd > hs_max + _sz_eps)
                            or (aw_min is not None and (vs - vd) * 0.5 < aw_min - _sz_eps)
                            or (aw_max is not None and (vs - vd) * 0.5 > aw_max + _sz_eps)):
                        if strict_sizes:
                            return None
                        if hs_min is not None and vd < hs_min - _sz_eps:
                            vd = round(math.ceil((hs_min - _sz_eps) * 1e6) * 1e-6, 6)
                        if vd_min is not None and vs < vd_min - _sz_eps:
                            vs = round(math.ceil((vd_min - _sz_eps) * 1e6) * 1e-6, 6)
                        if aw_min is not None and (vs - vd) * 0.5 < aw_min - _sz_eps:
                            vs = round(math.ceil((vd + 2.0 * aw_min - _sz_eps) * 1e6) * 1e-6, 6)
                        continue
                    _via_converged = True
                    break
            if not _via_converged:
                return None
            vs = round(vs, 6)
            vd = round(vd, 6)
            if not (vs > vd and vs > 0.0 and vd > 0.0):
                return None
        except Exception as _vr_e:
            if isinstance(error_out, list):
                error_out.append(f'via_size_rule_error: {type(_vr_e).__name__}: {_vr_e}')
            return None
    # Codex P67-H4, P67-M2, P68-H4: validate FINAL quantized via UNCONDITIONALLY
    # (outside the rules-present branch!) directly against physical fabrication
    # limits (diameter, drill, AND radial annulus) AND --escalation off!
    _, _p_vd_min, _p_dr_min, _p_aw_min = _physical_fab_limits(n_cu_layers)
    _fin_aw = (vs - vd) * 0.5
    _no_nar_v = bool(strict_sizes or not _may_narrow_now())
    if _no_nar_v and (vs < _req_vs_q - _sz_eps or vd < _req_vd_q - _sz_eps or _fin_aw < _req_aw_q - _sz_eps):
        return None
    if (vs < _p_vd_min - _sz_eps
            or vd < _p_dr_min - _sz_eps
            or _fin_aw < _p_aw_min - _sz_eps):
        return None
    return vs, vd


def validate_copper_against_rules(
    segments, vias, config, pcb_data,
    *,
    strict_sizes: bool = False,
    preserve_board_mins: bool = False,
    pre_segments=None,
    pre_vias=None,
    requested_min_width: Optional[float] = None,
) -> Tuple[bool, Optional[str]]:
    """Validate every candidate segment and via against physical fabrication
    floors, retained board minimums (`--no-fix-drc-settings`), strict sizing /
    `--escalation off`, concrete declared copper layers & via spans, AND complete
    DRU + board geometric rules: `track_width`, `via_diameter`, `hole_size`,
    `annular_width`, `disallow`, `via_count`, `edge_clearance` (plus unconditional
    board containment), `hole_to_hole`, `hole_clearance`, native/mask/user/net
    keepouts (including no-via rule areas), flashed NPTH pads, pad-local
    clearance overrides, and type-exact/track/coupled/pairwise copper `clearance`
    against existing board copper AND between staged candidates
    (Codex P69-H5, P70-H2..H3, P70-M3, P71-H1..H3, P71-M4..M5, P71-L1)."""
    if not segments and not vias:
        return True, None
    _eps = 1e-9
    _geom_eps = 1e-9
    _bi = getattr(pcb_data, 'board_info', None)
    _cu = list(
        getattr(_bi, 'copper_layers', None)
        or getattr(config, 'layers', None)
        or ('F.Cu', 'B.Cu')
    )
    _cu_idx = {l: idx for idx, l in enumerate(_cu)}
    _p_tw, _p_vd, _p_dr, _p_aw = _physical_fab_limits(len(_cu))
    _rules = getattr(config, 'rules', None)
    _rules_list = list(getattr(_rules, 'rules', None) or ()) if _rules is not None else []
    _has_rules = bool(_rules is not None and (_rules_list or getattr(_rules, 'board_min', None)))
    _has_disallow = bool(_has_rules and any('disallow' in getattr(r, 'constraints', {}) for r in _rules_list))
    _has_via_count = bool(_has_rules and any('via_count' in getattr(r, 'constraints', {}) for r in _rules_list))
    _bm_keys = getattr(_rules, 'board_min', None) or {}
    _has_edge_rules = bool(_has_rules and (
        any('edge_clearance' in getattr(r, 'constraints', {}) for r in _rules_list)
        or 'edge_clearance' in _bm_keys or 'min_copper_edge_clearance' in _bm_keys
    ))
    _has_h2h_rules = bool(_has_rules and (
        any('hole_to_hole' in getattr(r, 'constraints', {}) for r in _rules_list)
        or 'hole_to_hole' in _bm_keys or 'min_hole_to_hole' in _bm_keys
    ))
    _has_hc_rules = bool(_has_rules and (
        any('hole_clearance' in getattr(r, 'constraints', {}) for r in _rules_list)
        or 'hole_clearance' in _bm_keys or 'min_hole_clearance' in _bm_keys
    ))
    _has_clr_rules = bool(_has_rules and (
        any('clearance' in getattr(r, 'constraints', {}) for r in _rules_list)
        or 'clearance' in _bm_keys or 'min_clearance' in _bm_keys
    ))
    _no_nar = bool(strict_sizes or not _may_narrow_now())

    def _rule_min(kind, a, b, lyr):
        if not _has_rules or a is None:
            return 0.0
        _r = _rules.resolve(kind, a, b, lyr)
        _m = _declared_rule_min(_r, preserve_board_mins=preserve_board_mins)
        return float(_m) if (_m is not None and math.isfinite(_m) and _m > 0.0) else 0.0

    def _via_span_strict(vlyrs, explicit: bool, via_type=None):
        # Codex P72-H1 & P73-H1: require exact canonical via_type matching kicad_writer's
        # PARTIAL_VIA_TYPES ('blind', 'buried', 'micro') or 'through'/None/'' so validated
        # partial spans can NEVER silently serialize as through-vias on disk, and enforce
        # physical endpoint constraints per via type!
        if via_type is None or via_type == '':
            _vt = 'through'
        elif isinstance(via_type, str) and via_type in ('through', 'blind', 'buried', 'micro'):
            _vt = via_type
        else:
            return None, f'unsupported or non-canonical via_type {via_type!r}'
        _is_through = (_vt == 'through')
        if not vlyrs:
            if not explicit and _is_through:
                return list(_cu), None
            return None, 'empty via layer span'
        for _l in vlyrs:
            if not isinstance(_l, str) or _l not in _cu_idx:
                return None, f'invalid or undeclared via layer {_l!r}'
        if len(set(vlyrs)) != len(vlyrs):
            return None, f'duplicate layer in via span {vlyrs!r}'
        if len(_cu) >= 2 and len(vlyrs) < 2:
            return None, f'incomplete via layer span {vlyrs!r}'
        _idxs = [_cu_idx[l] for l in vlyrs]
        _lo, _hi = min(_idxs), max(_idxs)
        _contig = _cu[_lo:_hi + 1]
        if len(vlyrs) > 2 and set(vlyrs) != set(_contig):
            return None, f'noncontiguous via layer span {vlyrs!r}'
        if _is_through:
            if len(_cu) >= 2 and (_lo != 0 or _hi != len(_cu) - 1):
                return None, f'through-via span {vlyrs!r} does not span full copper stack ({_cu[0]}..{_cu[-1]})'
            return list(_cu), None
        # Codex P74-H2: KiCad serializes partial vias strictly as a 2-endpoint
        # pair (start, end) and kicad_parser reads only the first 2 layers. Require
        # exact 2-layer top-to-bottom canonical endpoints so serialized output
        # round-trips identically, while expanding to `_contig` for intermediate checks!
        if len(vlyrs) != 2 or _idxs[0] >= _idxs[1]:
            return None, f'{_vt} via span {vlyrs!r} must specify exactly 2 canonical top-to-bottom endpoint layers'
        _n_cu = len(_cu)
        _spans_full = (_lo == 0 and _hi == _n_cu - 1)
        if _vt == 'blind':
            if _n_cu < 3 or _spans_full or not ((_lo == 0) ^ (_hi == _n_cu - 1)):
                return None, f'blind via span {vlyrs!r} must terminate on exactly one outer copper layer and not span full stack'
        elif _vt == 'micro':
            if _n_cu < 3 or _spans_full or (_hi - _lo) != 1 or not ((_lo == 0) ^ (_hi == _n_cu - 1)):
                return None, f'micro via span {vlyrs!r} must connect an outer copper layer to its immediately adjacent inner layer'
        elif _vt == 'buried':
            if _n_cu < 4 or _lo <= 0 or _hi >= _n_cu - 1:
                return None, f'buried via span {vlyrs!r} must lie strictly on interior copper layers'
        return _contig, None

    def _via_span_existing(vlyrs):
        if not vlyrs:
            return list(_cu)
        if len(vlyrs) >= 2 and vlyrs[0] in _cu_idx and vlyrs[-1] in _cu_idx:
            _a, _b = _cu_idx[vlyrs[0]], _cu_idx[vlyrs[-1]]
            if _a > _b:
                _a, _b = _b, _a
            return _cu[_a:_b + 1]
        return [l for l in vlyrs if l in _cu_idx] or list(_cu)

    # Parse & strictly validate candidate segments (P71-M4: require concrete declared copper layer)
    _cand_segs = []
    for _seg in (segments or ()):
        if isinstance(_seg, dict):
            _nid = int(_seg.get('net_id') or 0)
            _lyr = str(_seg.get('layer') or '')
            _w_raw = _seg.get('width', 0.0)
            _st_pt = _seg.get('start') or (0.0, 0.0)
            _en_pt = _seg.get('end') or (0.0, 0.0)
            _x1_raw, _y1_raw = _st_pt[0], _st_pt[1]
            _x2_raw, _y2_raw = _en_pt[0], _en_pt[1]
        else:
            _nid = int(getattr(_seg, 'net_id', 0) or 0)
            _lyr = str(getattr(_seg, 'layer', '') or '')
            _w_raw = getattr(_seg, 'width', 0.0)
            _x1_raw = getattr(_seg, 'start_x', 0.0)
            _y1_raw = getattr(_seg, 'start_y', 0.0)
            _x2_raw = getattr(_seg, 'end_x', 0.0)
            _y2_raw = getattr(_seg, 'end_y', 0.0)
        if not _lyr or _lyr not in _cu_idx:
            return False, f'invalid or undeclared segment layer {_lyr!r}'
        try:
            _w = round(float(_w_raw), 6)
            _x1 = round(float(_x1_raw), 6)
            _y1 = round(float(_y1_raw), 6)
            _x2 = round(float(_x2_raw), 6)
            _y2 = round(float(_y2_raw), 6)
        except (TypeError, ValueError, OverflowError):
            return False, f'invalid segment geometry on {_lyr}'
        if not (math.isfinite(_w) and _w >= _p_tw - _eps):
            return False, f'segment width {_w}mm below physical floor {_p_tw}mm on {_lyr}'
        if not (math.isfinite(_x1) and math.isfinite(_y1) and math.isfinite(_x2) and math.isfinite(_y2)):
            return False, f'non-finite segment endpoints on {_lyr}'
        if _no_nar and config is not None and hasattr(config, 'get_net_track_width'):
            try:
                _req_w = round(float(config.get_net_track_width(_nid, _lyr)), 6)
            except Exception as _rw_e:
                return False, f'requested track width lookup error under strict/no-narrow: {type(_rw_e).__name__}: {_rw_e}'
            if not math.isfinite(_req_w):
                return False, f'non-finite requested track width {_req_w!r} under strict/no-narrow'
            if requested_min_width is not None:
                _rmw = round(float(requested_min_width), 6)
                if math.isfinite(_rmw) and _rmw > 0.0 and _rmw < _req_w:
                    _req_w = _rmw
            if _w < _req_w - _eps:
                return False, f'segment width {_w}mm narrower than requested {_req_w}mm under strict/no-narrow on {_lyr}'
        _it_t = None
        if _has_rules:
            try:
                _it_t = _rules.item_for_net(
                    _nid, 'track', _lyr,
                    xy=((_x1 + _x2) * 0.5, (_y1 + _y2) * 0.5),
                )
                _rtw = _rules.resolve('track_width', _it_t, None, _lyr)
                _tmin = _declared_rule_min(_rtw, preserve_board_mins=preserve_board_mins)
                _tmax = getattr(_rtw, 'max', None)
                if _tmin is not None and _w < _tmin - _eps:
                    return False, f'segment width {_w}mm below rule min {_tmin}mm on {_lyr}'
                if _tmax is not None and math.isfinite(_tmax) and _w > float(_tmax) + _eps:
                    return False, f'segment width {_w}mm exceeds rule max {_tmax}mm on {_lyr}'
                if _has_disallow and 'track' in _rules.resolve('disallow', _it_t, None, _lyr).disallow:
                    return False, f'track disallowed by DRU on {_lyr}'
            except Exception as _ve_t:
                return False, f'segment rule validation error: {_ve_t}'
        _cand_segs.append((_x1, _y1, _x2, _y2, _w, _lyr, _nid, _it_t, _seg))

    _cand_vias = []
    _staged_via_counts = {}
    for _via in (vias or ()):
        if isinstance(_via, dict):
            _vnid = int(_via.get('net_id') or 0)
            _vs_raw = _via.get('size', 0.0)
            _vd_raw = _via.get('drill', 0.0)
            _vlyrs_explicit = ('layers' in _via and _via.get('layers') is not None)
            _vlyrs = list(_via.get('layers') or _cu) if not _vlyrs_explicit else list(_via.get('layers') or ())
            _vx_raw = _via.get('x', 0.0)
            _vy_raw = _via.get('y', 0.0)
            _vtype = _via.get('via_type', 'through')
        else:
            _vnid = int(getattr(_via, 'net_id', 0) or 0)
            _vs_raw = getattr(_via, 'size', 0.0)
            _vd_raw = getattr(_via, 'drill', 0.0)
            _vlyrs_attr = getattr(_via, 'layers', None)
            _vlyrs_explicit = (_vlyrs_attr is not None)
            _vlyrs = list(_vlyrs_attr) if _vlyrs_explicit else list(_cu)
            _vx_raw = getattr(_via, 'x', 0.0)
            _vy_raw = getattr(_via, 'y', 0.0)
            _vtype = getattr(_via, 'via_type', 'through')
        _span, _span_err = _via_span_strict(_vlyrs, _vlyrs_explicit, _vtype)
        if _span_err is not None or not _span:
            return False, _span_err or 'invalid via layer span'
        try:
            _vs = round(float(_vs_raw), 6)
            _vd = round(float(_vd_raw), 6)
            _vx = round(float(_vx_raw), 6)
            _vy = round(float(_vy_raw), 6)
        except (TypeError, ValueError, OverflowError):
            return False, f'invalid via geometry ({_vs_raw!r}, {_vd_raw!r})'
        _aw = (_vs - _vd) * 0.5
        if not (math.isfinite(_vx) and math.isfinite(_vy) and math.isfinite(_vs) and math.isfinite(_vd)
                and _vs > _vd and _vs >= _p_vd - _eps and _vd >= _p_dr - _eps and _aw >= _p_aw - _eps):
            return False, f'via {_vs}/{_vd}mm (annulus {_aw:.4f}mm) violates physical floor ({_p_vd}/{_p_dr}/{_p_aw}mm)'
        if _no_nar and config is not None and hasattr(config, 'net_via'):
            try:
                _rvs, _rvd = config.net_via(_vnid)
                _rvs_q, _rvd_q = round(float(_rvs), 6), round(float(_rvd), 6)
            except Exception as _rv_e:
                return False, f'requested via size lookup error under strict/no-narrow: {type(_rv_e).__name__}: {_rv_e}'
            if not (math.isfinite(_rvs_q) and math.isfinite(_rvd_q)):
                return False, f'non-finite requested via size ({_rvs_q!r}, {_rvd_q!r}) under strict/no-narrow'
            _raw_q = max(0.0, (_rvs_q - _rvd_q) * 0.5)
            if _vs < _rvs_q - _eps or _vd < _rvd_q - _eps or _aw < _raw_q - _eps:
                return False, f'via {_vs}/{_vd}mm narrower than requested {_rvs_q}/{_rvd_q}mm under strict/no-narrow'
        # Codex P74-H1: canonicalize via_type for DRU RuleItem identically to
        # DesignRules.item_for_via() (None/'' -> 'through', 'blind'/'buried' -> 'blind_buried')
        # so A.isBlindBuriedVia() and A.Via_Type == 'through' match identically!
        _canon_vt_dru = 'through' if (_vtype is None or _vtype == '') else str(_vtype)
        if _canon_vt_dru in ('blind', 'buried'):
            _canon_vt_dru = 'blind_buried'
        _span_set = frozenset(_span)
        _it_v_any = None
        if _has_rules:
            try:
                _it_v_any = _rules.item_for_net(
                    _vnid, 'via', layers=_span_set, via_type=_canon_vt_dru, plated=True,
                    hole_size_x=_vd, hole_size_y=_vd, xy=(_vx, _vy),
                )
                for _vl in _span:
                    _it_v = _rules.item_for_net(
                        _vnid, 'via', _vl,
                        layers=_span_set, via_type=_canon_vt_dru, plated=True,
                        hole_size_x=_vd, hole_size_y=_vd, xy=(_vx, _vy),
                    )
                    _rvd = _rules.resolve('via_diameter', _it_v, None, _vl)
                    _rhs = _rules.resolve('hole_size', _it_v, None, _vl)
                    _raw = _rules.resolve('annular_width', _it_v, None, _vl)
                    _vd_min = _declared_rule_min(_rvd, preserve_board_mins=preserve_board_mins)
                    _vd_max = getattr(_rvd, 'max', None)
                    _hs_min = _declared_rule_min(_rhs, preserve_board_mins=preserve_board_mins)
                    _hs_max = getattr(_rhs, 'max', None)
                    _aw_min = _declared_rule_min(_raw, preserve_board_mins=preserve_board_mins)
                    _aw_max = getattr(_raw, 'max', None)
                    if _vd_min is not None and _vs < _vd_min - _eps:
                        return False, f'via diameter {_vs}mm below rule min {_vd_min}mm on {_vl}'
                    if _vd_max is not None and math.isfinite(_vd_max) and _vs > float(_vd_max) + _eps:
                        return False, f'via diameter {_vs}mm exceeds rule max {_vd_max}mm on {_vl}'
                    if _hs_min is not None and _vd < _hs_min - _eps:
                        return False, f'via drill {_vd}mm below rule min {_hs_min}mm on {_vl}'
                    if _hs_max is not None and math.isfinite(_hs_max) and _vd > float(_hs_max) + _eps:
                        return False, f'via drill {_vd}mm exceeds rule max {_hs_max}mm on {_vl}'
                    if _aw_min is not None and _aw < _aw_min - _eps:
                        return False, f'via annular width {_aw:.4f}mm below rule min {_aw_min}mm on {_vl}'
                    if _aw_max is not None and math.isfinite(_aw_max) and _aw > float(_aw_max) + _eps:
                        return False, f'via annular width {_aw:.4f}mm exceeds rule max {_aw_max}mm on {_vl}'
                    if _has_disallow and 'via' in _rules.resolve('disallow', _it_v, None, _vl).disallow:
                        return False, f'via disallowed by DRU on {_vl}'
            except Exception as _ve_v:
                return False, f'via rule validation error: {_ve_v}'
        _staged_via_counts[_vnid] = _staged_via_counts.get(_vnid, 0) + 1
        _cand_vias.append((_vx, _vy, _vs, _vd, _span, _span_set, _vnid, _it_v_any, _via))

    _staged_seg_ids = {id(x[8]) for x in _cand_segs}
    _staged_via_ids = {id(x[8]) for x in _cand_vias}
    if pre_segments is not None:
        _ex_segs = list(pre_segments)
    elif pcb_data is not None:
        _ex_segs = [s for s in (getattr(pcb_data, 'segments', None) or ()) if id(s) not in _staged_seg_ids]
    else:
        _ex_segs = []
    if pre_vias is not None:
        _ex_vias = list(pre_vias)
    elif pcb_data is not None:
        _ex_vias = [v for v in (getattr(pcb_data, 'vias', None) or ()) if id(v) not in _staged_via_ids]
    else:
        _ex_vias = []

    if _has_via_count and _cand_vias:
        _ex_vc_by_net = {}
        for _ev in _ex_vias:
            _enid = int(getattr(_ev, 'net_id', 0) or 0)
            _ex_vc_by_net[_enid] = _ex_vc_by_net.get(_enid, 0) + 1
        try:
            for _vx, _vy, _vs, _vd, _span, _span_set, _vnid, _it_v_any, _ in _cand_vias:
                _tot_vc = _ex_vc_by_net.get(_vnid, 0) + _staged_via_counts.get(_vnid, 0)
                for _vl in _span:
                    _rvc = _rules.resolve('via_count', _it_v_any, None, _vl)
                    if _rvc.max is not None and math.isfinite(_rvc.max) and _tot_vc > float(_rvc.max) + _eps:
                        return False, f'via_count {_tot_vc} exceeds DRU max {_rvc.max} on {_vl}'
        except Exception as _vc_e:
            return False, f'via_count rule validation error: {_vc_e}'

    from geometry_utils import (
        point_to_segment_distance as _pt_seg_d,
        segment_to_segment_distance as _seg_seg_d,
    )
    from check_drc import (
        board_edge_geometry as _be_geom,
        _segment_to_rings_distance as _seg_rings_d,
        segment_pad_gap as _seg_pad_gap,
        npth_slot_capsules as _ex_npth_slots,
        segment_to_npth_slots_distance as _seg_npth_d,
    )
    from clearance_core import (
        effective_pair_clearance as _cc_pair_clr,
        segment_violates_rule_area_keepouts as _cc_seg_ra_bad,
        collect_user_keepout_polygons as _cc_user_kos,
    )
    from obstacle_map import (
        resolve_hole_clearance as _res_hc,
        point_in_polygon as _pip_v,
    )
    from kicad_parser import pad_drill_circles as _pad_drills
    from net_queries import expand_pad_layers as _exp_pad_lyrs
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE as _NPTH_TC
    from net_keepouts import via_violates_net_keepouts as _via_nko_bad
    from mask_artwork import routing_keepouts as _rk_val
    from plane_fill_model import _npth_flashes as _val_npth_flashes

    _base_edge = max(0.0, float(getattr(config, 'board_edge_clearance', 0.0) or 0.0))
    _base_h2h = max(0.0, float(getattr(config, 'hole_to_hole_clearance', 0.0) or 0.0))
    _base_hc = max(0.0, float(getattr(config, 'hole_clearance', 0.0) or 0.0))
    if pcb_data is not None:
        try:
            _hc_file = _res_hc(pcb_data, None)
            if _hc_file is not None and math.isfinite(_hc_file) and float(_hc_file) > _base_hc:
                _base_hc = float(_hc_file)
        except Exception as _hc_e:
            return False, f'hole_clearance resolution error: {_hc_e}'
    _rings, _outer, _cutouts = ([], None, [])
    _milled = []
    _rect_b = None
    _slot_caps = []
    _via_keepouts = []
    _user_ko_polys = []
    if pcb_data is not None and _bi is not None:
        try:
            _rings, _outer, _cutouts = _be_geom(_bi)
        except Exception as _be_e:
            return False, f'board edge geometry error: {_be_e}'
        for _mc in (getattr(_bi, 'milled_contours', None) or ()):
            if _mc and len(_mc) >= 2:
                _milled.append(_mc)
        if not _rings:
            _bb = getattr(_bi, 'board_bounds', None)
            if _bb and len(_bb) == 4 and _bb[2] > _bb[0] and _bb[3] > _bb[1]:
                _rect_b = (float(_bb[0]), float(_bb[1]), float(_bb[2]), float(_bb[3]))
        try:
            _slot_caps = _ex_npth_slots(pcb_data) or []
        except Exception as _sl_e:
            return False, f'NPTH slot geometry error: {_sl_e}'
        try:
            _via_keepouts = list(_rk_val(pcb_data) or ())
        except Exception as _rk_e:
            return False, f'native via keepout resolution error: {_rk_e}'
        _user_ko_polys = list(_cc_user_kos(pcb_data, config))
    elif config is not None:
        _user_ko_polys = list(_cc_user_kos(None, config))

    from check_drc import _point_on_board as _drc_pt_on_board
    def _on_board_pt(px, py):
        if _outer or _cutouts:
            return _drc_pt_on_board(px, py, _outer, _cutouts)
        return True

    def _poly_bdist(px, py, ring):
        _best = float('inf')
        _n = len(ring)
        for _k in range(_n):
            _ax, _ay = ring[_k - 1]
            _bx, _by = ring[_k]
            _d = _pt_seg_d(px, py, _ax, _ay, _bx, _by)
            if _d < _best:
                _best = _d
        return _best

    def _via_hits_native_keepouts(vx, vy, vr, span_set, vnid=0):
        for _ko in _via_keepouts:
            if _ko.get('vias_allowed', True):
                continue
            _raw_kl = tuple(_ko.get('layers') or ())
            if _raw_kl:
                _exp_kl = set(_exp_pad_lyrs(_raw_kl, _cu))
                if not (_exp_kl & span_set):
                    continue
            _ko_pl = _ko.get('polygons')
            if _ko_pl:
                _k_pairs = [(p, [h for h in (hs or ()) if h and len(h) >= 3]) for p, hs in _ko_pl if p and len(p) >= 3]
            else:
                _kp = _ko.get('polygon')
                _k_pairs = [(_kp, [h for h in (_ko.get('holes') or ()) if h and len(h) >= 3])] if (_kp and len(_kp) >= 3) else []
            if not _k_pairs:
                continue
            _ko_m = vr + max(0.0, float(_ko.get('clearance', 0.0) or 0.0))
            if _ko.get('keep_in', False):
                _k_enc = False
                for _kp_i, _kh_i in _k_pairs:
                    _rgs_i = [_kp_i] + _kh_i
                    if (sum(_pip_v(vx, vy, rg) for rg in _rgs_i) % 2) == 1 and not any(_poly_bdist(vx, vy, rg) < _ko_m - _geom_eps for rg in _rgs_i):
                        _k_enc = True
                        break
                if not _k_enc and len(_k_pairs) > 1:
                    try:
                        from shapely.geometry import Point as _ShPtK, Polygon as _ShPolyK
                        from shapely.ops import unary_union as _sh_union_k
                        _sp_k = []
                        for _kp_i, _kh_i in _k_pairs:
                            _p_obj = _ShPolyK(_kp_i, _kh_i)
                            if not _p_obj.is_valid:
                                _p_obj = _p_obj.buffer(0)
                            if not _p_obj.is_empty:
                                _sp_k.append(_p_obj)
                        if _sp_k:
                            _u_k = _sh_union_k(_sp_k)
                            _pt_k = _ShPtK(vx, vy)
                            if _u_k.covers(_pt_k) and float(_u_k.boundary.distance(_pt_k)) >= _ko_m - _geom_eps:
                                _k_enc = True
                    except Exception:
                        _k_enc = False
                if not _k_enc:
                    return True
            else:
                for _kp_i, _kh_i in _k_pairs:
                    _rgs_i = [_kp_i] + _kh_i
                    _in_ko = (sum(_pip_v(vx, vy, rg) for rg in _rgs_i) % 2) == 1
                    if _in_ko or any(_poly_bdist(vx, vy, rg) < _ko_m - _geom_eps for rg in _rgs_i):
                        return True
        _uk_polys_span = _cc_user_kos(pcb_data, config, layers=span_set) if _user_ko_polys else ()
        if _uk_polys_span:
            _uk_clr = 0.0
            if config is not None:
                for _ul in span_set:
                    _uk_clr = max(_uk_clr, float(_cc_pair_clr(config, pcb_data, vnid, vnid, layer=_ul) or 0.0))
            _uk_m = vr + _uk_clr
            for _up in _uk_polys_span:
                if _pip_v(vx, vy, _up) or _poly_bdist(vx, vy, _up) < _uk_m - _geom_eps:
                    return True
        return False

    def _pair_copper_clr(nid_a, nid_b, lyr, item_a=None, item_b=None, *,
                         kind='layer', type_a=None, type_b=None, pad=None):
        _c = 0.0
        if config is not None:
            _c = float(_cc_pair_clr(
                config, pcb_data, nid_a, nid_b, layer=lyr,
                kind=kind, type_a=type_a, type_b=type_b, pad=pad,
            ) or 0.0)
            # Also enforce type-exact coupled_pair_clearances channels (via_via, via_track, via_pad)
            _cp_map = getattr(config, 'coupled_pair_clearances', None)
            if _cp_map and type_a and type_b:
                _cp_ent = _cp_map.get(frozenset((nid_a, nid_b)))
                if isinstance(_cp_ent, dict):
                    _ch_k = (
                        'track_track' if (type_a == 'track' and type_b == 'track') else
                        'via_via' if (type_a == 'via' and type_b == 'via') else
                        'via_track' if ({type_a, type_b} == {'via', 'track'}) else
                        'via_pad' if ({type_a, type_b} == {'via', 'pad'}) else
                        'track_pad' if ({type_a, type_b} == {'track', 'pad'}) else None
                    )
                    if _ch_k and isinstance(_cp_ent.get(_ch_k), dict) and lyr in _cp_ent[_ch_k]:
                        _c = max(_c, float(_cp_ent[_ch_k][lyr]))
                        if pad is not None and hasattr(config, 'pad_override_clearance'):
                            _c = float(config.pad_override_clearance(_c, pad))
        if _has_clr_rules and item_a is not None and item_b is not None:
            _c = max(_c, _rule_min('clearance', item_a, item_b, lyr))
        return _c

    def _pair_hc(item_a, item_b, layers_iter):
        _hc = _base_hc
        if _has_hc_rules and item_a is not None and item_b is not None:
            _hc = max(_hc, _rule_min('hole_clearance', item_a, item_b, None))
            for _lh in layers_iter:
                _hc = max(_hc, _rule_min('hole_clearance', item_a, item_b, _lh))
        return _hc

    def _pair_h2h(item_a, item_b, layers_iter):
        # Codex P81-H5: symmetric evaluation across both item orderings & combined layers
        _hh = _base_h2h
        if _has_h2h_rules and item_a is not None and item_b is not None:
            _hh = max(
                _hh,
                _rule_min('hole_to_hole', item_a, item_b, None),
                _rule_min('hole_to_hole', item_b, item_a, None),
            )
            for _lh in layers_iter:
                _hh = max(
                    _hh,
                    _rule_min('hole_to_hole', item_a, item_b, _lh),
                    _rule_min('hole_to_hole', item_b, item_a, _lh),
                )
        return _hh

    # Edge clearance, unconditional containment (P71-M5), and native/net keepouts (P71-H2) on vias
    for _vx, _vy, _vs, _vd, _span, _span_set, _vnid, _it_v_any, _ in _cand_vias:
        _vr = _vs * 0.5
        _dr = _vd * 0.5
        _eff_ev = _base_edge
        if _has_edge_rules and _it_v_any is not None:
            try:
                for _vl in _span:
                    _eff_ev = max(_eff_ev, _rule_min('edge_clearance', _it_v_any, None, _vl))
            except Exception as _ev_e:
                return False, f'via edge_clearance rule error: {_ev_e}'
        _ereq = _eff_ev + _vr
        if _rings:
            if not _on_board_pt(_vx, _vy):
                return False, f'via at ({_vx:.3f},{_vy:.3f}) outside board outline'
            if _seg_rings_d(_vx, _vy, _vx, _vy, _rings) < _ereq - _geom_eps:
                return False, f'via at ({_vx:.3f},{_vy:.3f}) violates edge_clearance {_eff_ev:.3f}mm'
        elif _rect_b is not None:
            _rx0, _ry0, _rx1, _ry1 = _rect_b
            if (_vx < _rx0 + _ereq - _geom_eps or _vx > _rx1 - _ereq + _geom_eps
                    or _vy < _ry0 + _ereq - _geom_eps or _vy > _ry1 - _ereq + _geom_eps):
                return False, f'via at ({_vx:.3f},{_vy:.3f}) violates board rect containment/edge_clearance {_eff_ev:.3f}mm'
        if _milled and _seg_rings_d(_vx, _vy, _vx, _vy, _milled) < _ereq - _geom_eps:
            return False, f'via at ({_vx:.3f},{_vy:.3f}) violates milled contour edge_clearance {_eff_ev:.3f}mm'
        if _slot_caps:
            _sd_v = _seg_npth_d(_slot_caps, _vx, _vy, _vx, _vy)
            if _sd_v < max(_eff_ev, _base_hc, float(_NPTH_TC)) + _vr - _geom_eps:
                return False, f'via at ({_vx:.3f},{_vy:.3f}) violates NPTH slot clearance'
            if _sd_v < _base_h2h + _dr - _geom_eps:
                return False, f'via at ({_vx:.3f},{_vy:.3f}) violates NPTH slot hole_to_hole'
        if pcb_data is not None:
            try:
                if _via_hits_native_keepouts(_vx, _vy, _vr, _span_set, vnid=_vnid):
                    return False, f'via at ({_vx:.3f},{_vy:.3f}) violates native/user via keepout'
                if _via_nko_bad(pcb_data, _vnid, _vx, _vy, _vs, layers=_span, eps=_geom_eps):
                    return False, f'via at ({_vx:.3f},{_vy:.3f}) violates net keepout'
            except Exception as _nko_e:
                return False, f'via keepout validation error: {_nko_e}'

    # Edge clearance, unconditional containment (P71-M5), and rule-area keepouts on segments
    for _x1, _y1, _x2, _y2, _w, _lyr, _nid, _it_t, _ in _cand_segs:
        _hw = _w * 0.5
        _eff_es = _base_edge
        if _has_edge_rules and _it_t is not None:
            try:
                _eff_es = max(_eff_es, _rule_min('edge_clearance', _it_t, None, _lyr))
            except Exception as _es_e:
                return False, f'segment edge_clearance rule error: {_es_e}'
        _ereq_s = _eff_es + _hw
        if _rings:
            if not _on_board_pt(_x1, _y1) or not _on_board_pt(_x2, _y2):
                return False, f'segment on {_lyr} extends outside board outline'
            if _seg_rings_d(_x1, _y1, _x2, _y2, _rings) < _ereq_s - _geom_eps:
                return False, f'segment on {_lyr} violates edge_clearance {_eff_es:.3f}mm'
        elif _rect_b is not None:
            _rx0, _ry0, _rx1, _ry1 = _rect_b
            if (min(_x1, _x2) < _rx0 + _ereq_s - _geom_eps or max(_x1, _x2) > _rx1 - _ereq_s + _geom_eps
                    or min(_y1, _y2) < _ry0 + _ereq_s - _geom_eps or max(_y1, _y2) > _ry1 - _ereq_s + _geom_eps):
                return False, f'segment on {_lyr} violates board rect containment/edge_clearance {_eff_es:.3f}mm'
        if _milled and _seg_rings_d(_x1, _y1, _x2, _y2, _milled) < _ereq_s - _geom_eps:
            return False, f'segment on {_lyr} violates milled contour edge_clearance {_eff_es:.3f}mm'
        if _slot_caps:
            _sd_s = _seg_npth_d(_slot_caps, _x1, _y1, _x2, _y2)
            if _sd_s < max(_eff_es, _base_hc, float(_NPTH_TC)) + _hw - _geom_eps:
                return False, f'segment on {_lyr} violates NPTH slot clearance'
        if pcb_data is not None:
            try:
                if _cc_seg_ra_bad(pcb_data, config, _nid, _x1, _y1, _x2, _y2, _lyr, _w, eps=_geom_eps):
                    return False, f'segment on {_lyr} violates rule-area keepout'
            except Exception as _ra_e:
                return False, f'segment keepout validation error: {_ra_e}'

    _all_pads = []
    if pcb_data is not None:
        _seen_pids = set()
        for _plist in (getattr(pcb_data, 'pads_by_net', None) or {}).values():
            for _op in _plist:
                if id(_op) not in _seen_pids:
                    _seen_pids.add(id(_op))
                    _all_pads.append(_op)
        for _fp in (getattr(pcb_data, 'footprints', None) or {}).values():
            for _op in (getattr(_fp, 'pads', None) or ()):
                if id(_op) not in _seen_pids:
                    _seen_pids.add(id(_op))
                    _all_pads.append(_op)
        for _op in (getattr(pcb_data, 'npth_pads', None) or ()):
            if id(_op) not in _seen_pids:
                _seen_pids.add(id(_op))
                _all_pads.append(_op)

    def _pad_layers_set(op):
        _pl = getattr(op, 'layers', None) or ()
        if '*.Cu' in _pl:
            return set(_cu)
        return set(_exp_pad_lyrs(tuple(_pl), _cu))

    def _pad_bbox_margin(op):
        _sx = float(getattr(op, 'size_x', 0.0) or 0.0)
        _sy = float(getattr(op, 'size_y', 0.0) or 0.0)
        _drx = float(getattr(op, 'drill', 0.0) or 0.0)
        _dry = float(getattr(op, 'drill_y', 0.0) or 0.0)
        _lcl = float(getattr(op, 'local_clearance', 0.0) or 0.0)
        return max(_sx, _sy, _drx, _dry) * 0.75 + _lcl + 0.5

    def _is_foreign(nid_a, nid_b):
        return (nid_a != nid_b) or (nid_a == 0) or (nid_b == 0)

    try:
        # 3. Staged vias vs existing vias, staged vias, pads (incl. flashed NPTH & pad-local), segments
        for _i, (_vx, _vy, _vs, _vd, _span, _span_set, _vnid, _it_v_any, _) in enumerate(_cand_vias):
            _vr = _vs * 0.5
            _dr = _vd * 0.5
            for _ov in _ex_vias:
                _ox = float(getattr(_ov, 'x', 0.0))
                _oy = float(getattr(_ov, 'y', 0.0))
                _ovs = float(getattr(_ov, 'size', 0.0) or 0.0)
                _ovd = float(getattr(_ov, 'drill', 0.0) or 0.0)
                _ovr = _ovs * 0.5
                _odr = _ovd * 0.5
                _onid = int(getattr(_ov, 'net_id', 0) or 0)
                _ov_span = _via_span_existing(list(getattr(_ov, 'layers', None) or _cu))
                _ov_item = _rules.item_for_via(_ov, _cu) if _has_rules else None
                _dist = math.hypot(_vx - _ox, _vy - _oy)
                if _vd > 0.0 and _ovd > 0.0:
                    _hh_req = _pair_h2h(_it_v_any, _ov_item, sorted(set(_span) | set(_ov_span)))
                    if _dist < _dr + _odr + _hh_req - _geom_eps:
                        return False, f'via at ({_vx:.3f},{_vy:.3f}) violates hole_to_hole ({_dist - _dr - _odr:.3f}mm < {_hh_req:.3f}mm)'
                if _is_foreign(_vnid, _onid):
                    # Codex P80-M8: scope foreign via-vs-via hole_clearance (hole-to-copper)
                    # to physically overlapping copper spans while keeping drill-to-drill
                    # hole_to_hole independent above!
                    _shared_ov = [_sl for _sl in _span if _sl in _ov_span]
                    if _shared_ov:
                        _hc_req = _pair_hc(_it_v_any, _ov_item, _shared_ov)
                        if _ovd > 0.0 and _dist < _vr + _odr + _hc_req - _geom_eps:
                            return False, f'via copper at ({_vx:.3f},{_vy:.3f}) violates foreign via hole_clearance ({_hc_req:.3f}mm)'
                        if _vd > 0.0 and _dist < _dr + _ovr + _hc_req - _geom_eps:
                            return False, f'via drill at ({_vx:.3f},{_vy:.3f}) violates foreign via hole_clearance ({_hc_req:.3f}mm)'
                        for _sl in _shared_ov:
                            _clr_req = _pair_copper_clr(_vnid, _onid, _sl, _it_v_any, _ov_item, kind='layer', type_a='via', type_b='via')
                            if _dist < _vr + _ovr + _clr_req - _geom_eps:
                                return False, f'via at ({_vx:.3f},{_vy:.3f}) violates foreign via clearance {_clr_req:.3f}mm on {_sl}'
            for _j in range(_i + 1, len(_cand_vias)):
                _vx2, _vy2, _vs2, _vd2, _span2, _span_set2, _vnid2, _it_v2, _ = _cand_vias[_j]
                _vr2 = _vs2 * 0.5
                _dr2 = _vd2 * 0.5
                _dist = math.hypot(_vx - _vx2, _vy - _vy2)
                _shared = [l for l in _span if l in _span_set2]
                if _vd > 0.0 and _vd2 > 0.0:
                    _hh_req = _pair_h2h(_it_v_any, _it_v2, sorted(set(_span) | set(_span2)))
                    if _dist < _dr + _dr2 + _hh_req - _geom_eps:
                        return False, f'staged vias violate hole_to_hole ({_dist - _dr - _dr2:.3f}mm < {_hh_req:.3f}mm)'
                if _is_foreign(_vnid, _vnid2) and _shared:
                    _hc_req = _pair_hc(_it_v_any, _it_v2, _shared)
                    if (_vd2 > 0.0 and _dist < _vr + _dr2 + _hc_req - _geom_eps) or (_vd > 0.0 and _dist < _dr + _vr2 + _hc_req - _geom_eps):
                        return False, f'staged vias violate hole_clearance ({_hc_req:.3f}mm)'
                    for _sl in _shared:
                        _clr_req = _pair_copper_clr(_vnid, _vnid2, _sl, _it_v_any, _it_v2, kind='layer', type_a='via', type_b='via')
                        if _dist < _vr + _vr2 + _clr_req - _geom_eps:
                            return False, f'staged vias violate clearance {_clr_req:.3f}mm on {_sl}'
            for _op in _all_pads:
                _px = float(getattr(_op, 'global_x', 0.0))
                _py = float(getattr(_op, 'global_y', 0.0))
                _pnid = int(getattr(_op, 'net_id', 0) or 0)
                _is_npth = (getattr(_op, 'pad_type', '') == 'np_thru_hole')
                _has_cu_pad = (not _is_npth) or bool(_val_npth_flashes(_op))
                _p_for = _is_npth or _is_foreign(_vnid, _pnid)
                _pdrills = _pad_drills(_op)
                _op_item = _rules.item_for_pad(_op, _span[0]) if (_has_rules and _span) else None
                if _pdrills:
                    _hh_req = _pair_h2h(_it_v_any, _op_item, _span)
                    _hc_req = _pair_hc(_it_v_any, _op_item, _span) if _p_for else 0.0
                    for _dcx, _dcy, _dcr in _pdrills:
                        if _dcr <= 0.0:
                            continue
                        _dd = math.hypot(_vx - _dcx, _vy - _dcy)
                        if _vd > 0.0 and _dd < _dr + _dcr + _hh_req - _geom_eps:
                            return False, f'via at ({_vx:.3f},{_vy:.3f}) violates pad hole_to_hole ({_hh_req:.3f}mm)'
                        if _p_for and _dd < _vr + _dcr + _hc_req - _geom_eps:
                            return False, f'via at ({_vx:.3f},{_vy:.3f}) violates foreign/NPTH pad hole_clearance ({_hc_req:.3f}mm)'
                if _p_for and _has_cu_pad:
                    _plset = _pad_layers_set(_op)
                    _shared_pl = [l for l in _span if l in _plset]
                    if _shared_pl:
                        # Codex P91-H1: evaluate via-to-pad gap PER shared copper layer!
                        _pgap_by_l = {
                            _sl: _seg_pad_gap(_vx, _vy, _vx, _vy, _op, layer=_sl)
                            for _sl in _shared_pl
                        }
                        _pgap_min = min(_pgap_by_l.values())
                        _hc_req = _pair_hc(_it_v_any, _op_item, _shared_pl)
                        if _vd > 0.0 and _pgap_min < _dr + _hc_req - _geom_eps:
                            return False, f'via drill at ({_vx:.3f},{_vy:.3f}) violates foreign/flashed-NPTH pad hole_clearance ({_hc_req:.3f}mm)'
                        for _sl in _shared_pl:
                            _op_it_l = _rules.item_for_pad(_op, _sl) if _has_rules else None
                            _clr_req = _pair_copper_clr(
                                _vnid, _pnid, _sl, _it_v_any, _op_it_l,
                                kind='layer', type_a='via', type_b='pad', pad=_op,
                            )
                            if _pgap_by_l[_sl] < _vr + _clr_req - _geom_eps:
                                return False, f'via at ({_vx:.3f},{_vy:.3f}) violates foreign/flashed-NPTH pad clearance {_clr_req:.3f}mm on {_sl}'
            for _os in _ex_segs:
                _olyr = str(getattr(_os, 'layer', '') or '')
                if _olyr not in _span_set:
                    continue
                _onid = int(getattr(_os, 'net_id', 0) or 0)
                if not _is_foreign(_vnid, _onid):
                    continue
                _ox1, _oy1 = float(_os.start_x), float(_os.start_y)
                _ox2, _oy2 = float(_os.end_x), float(_os.end_y)
                _ohw = float(getattr(_os, 'width', 0.0) or 0.0) * 0.5
                _os_item = _rules.item_for_segment(_os) if _has_rules else None
                _d_vs = _pt_seg_d(_vx, _vy, _ox1, _oy1, _ox2, _oy2)
                _clr_req = _pair_copper_clr(_vnid, _onid, _olyr, _it_v_any, _os_item, kind='layer', type_a='via', type_b='track')
                if _d_vs < _vr + _ohw + _clr_req - _geom_eps:
                    return False, f'via at ({_vx:.3f},{_vy:.3f}) violates foreign segment clearance {_clr_req:.3f}mm on {_olyr}'
                if _vd > 0.0:
                    _hc_req = _pair_hc(_it_v_any, _os_item, (_olyr,))
                    if _d_vs < _dr + _ohw + _hc_req - _geom_eps:
                        return False, f'via drill at ({_vx:.3f},{_vy:.3f}) violates foreign segment hole_clearance {_hc_req:.3f}mm on {_olyr}'
            for _sx1, _sy1, _sx2, _sy2, _sw, _slyr, _snid, _sit, _ in _cand_segs:
                if _slyr not in _span_set or not _is_foreign(_vnid, _snid):
                    continue
                _shw = _sw * 0.5
                _d_vs = _pt_seg_d(_vx, _vy, _sx1, _sy1, _sx2, _sy2)
                _clr_req = _pair_copper_clr(_vnid, _snid, _slyr, _it_v_any, _sit, kind='layer', type_a='via', type_b='track')
                if _d_vs < _vr + _shw + _clr_req - _geom_eps:
                    return False, f'staged via violates staged segment clearance {_clr_req:.3f}mm on {_slyr}'
                if _vd > 0.0:
                    _hc_req = _pair_hc(_it_v_any, _sit, (_slyr,))
                    if _d_vs < _dr + _shw + _hc_req - _geom_eps:
                        return False, f'staged via drill violates staged segment hole_clearance {_hc_req:.3f}mm on {_slyr}'

        # 4. Staged segments vs existing segments (kind='track'), staged segments (kind='track'),
        # existing vias, and existing pads (incl. flashed NPTH & pad-local clearance)
        for _i, (_x1, _y1, _x2, _y2, _w, _lyr, _nid, _it_t, _) in enumerate(_cand_segs):
            _hw = _w * 0.5
            _bx0, _bx1 = (_x1, _x2) if _x1 <= _x2 else (_x2, _x1)
            _by0, _by1 = (_y1, _y2) if _y1 <= _y2 else (_y2, _y1)
            for _os in _ex_segs:
                if str(getattr(_os, 'layer', '') or '') != _lyr:
                    continue
                _onid = int(getattr(_os, 'net_id', 0) or 0)
                if not _is_foreign(_nid, _onid):
                    continue
                _ox1, _oy1 = float(_os.start_x), float(_os.start_y)
                _ox2, _oy2 = float(_os.end_x), float(_os.end_y)
                _ohw = float(getattr(_os, 'width', 0.0) or 0.0) * 0.5
                _os_item = _rules.item_for_segment(_os) if _has_rules else None
                _clr_req = _pair_copper_clr(_nid, _onid, _lyr, _it_t, _os_item, kind='track', type_a='track', type_b='track')
                _m = _hw + _ohw + _clr_req
                if (max(_ox1, _ox2) + _m < _bx0 or min(_ox1, _ox2) - _m > _bx1
                        or max(_oy1, _oy2) + _m < _by0 or min(_oy1, _oy2) - _m > _by1):
                    continue
                if _seg_seg_d(_x1, _y1, _x2, _y2, _ox1, _oy1, _ox2, _oy2) < _m - _geom_eps:
                    return False, f'segment on {_lyr} violates foreign segment clearance {_clr_req:.3f}mm'
            for _j in range(_i + 1, len(_cand_segs)):
                _ox1, _oy1, _ox2, _oy2, _ow, _olyr, _onid, _oit, _ = _cand_segs[_j]
                if _olyr != _lyr or not _is_foreign(_nid, _onid):
                    continue
                _ohw = _ow * 0.5
                _clr_req = _pair_copper_clr(_nid, _onid, _lyr, _it_t, _oit, kind='track', type_a='track', type_b='track')
                _m = _hw + _ohw + _clr_req
                if _seg_seg_d(_x1, _y1, _x2, _y2, _ox1, _oy1, _ox2, _oy2) < _m - _geom_eps:
                    return False, f'staged segments on {_lyr} violate clearance {_clr_req:.3f}mm'
            for _ov in _ex_vias:
                _onid = int(getattr(_ov, 'net_id', 0) or 0)
                if not _is_foreign(_nid, _onid):
                    continue
                _ox = float(getattr(_ov, 'x', 0.0))
                _oy = float(getattr(_ov, 'y', 0.0))
                _ovr = float(getattr(_ov, 'size', 0.0) or 0.0) * 0.5
                _odr = float(getattr(_ov, 'drill', 0.0) or 0.0) * 0.5
                _ov_span = _via_span_existing(list(getattr(_ov, 'layers', None) or _cu))
                _ov_item = _rules.item_for_via(_ov, _cu) if _has_rules else None
                _d_sv = _pt_seg_d(_ox, _oy, _x1, _y1, _x2, _y2)
                if _lyr in _ov_span:
                    _clr_req = _pair_copper_clr(_nid, _onid, _lyr, _it_t, _ov_item, kind='layer', type_a='track', type_b='via')
                    if _d_sv < _hw + _ovr + _clr_req - _geom_eps:
                        return False, f'segment on {_lyr} violates foreign via clearance {_clr_req:.3f}mm'
                    if _odr > 0.0:
                        _hc_req = _pair_hc(_it_t, _ov_item, (_lyr,))
                        if _d_sv < _hw + _odr + _hc_req - _geom_eps:
                            return False, f'segment on {_lyr} violates foreign via hole_clearance {_hc_req:.3f}mm'
            for _op in _all_pads:
                _pnid = int(getattr(_op, 'net_id', 0) or 0)
                _is_npth = (getattr(_op, 'pad_type', '') == 'np_thru_hole')
                if not _is_npth and not _is_foreign(_nid, _pnid):
                    continue
                _has_cu_pad = (not _is_npth) or bool(_val_npth_flashes(_op))
                _op_item = _rules.item_for_pad(_op, _lyr) if _has_rules else None
                if _has_cu_pad and _lyr in _pad_layers_set(_op):
                    _clr_req = _pair_copper_clr(
                        _nid, _pnid, _lyr, _it_t, _op_item,
                        kind='layer', type_a='track', type_b='pad', pad=_op,
                    )
                    if _seg_pad_gap(_x1, _y1, _x2, _y2, _op, layer=_lyr) < _hw + _clr_req - _geom_eps:
                        return False, f'segment on {_lyr} violates foreign/flashed-NPTH pad clearance {_clr_req:.3f}mm'
                _pdrills = _pad_drills(_op)
                if _pdrills:
                    _hc_req = _pair_hc(_it_t, _op_item, (_lyr,))
                    for _dcx, _dcy, _dcr in _pdrills:
                        if _dcr > 0.0 and _pt_seg_d(_dcx, _dcy, _x1, _y1, _x2, _y2) < _hw + _dcr + _hc_req - _geom_eps:
                            return False, f'segment on {_lyr} violates foreign/NPTH pad hole_clearance {_hc_req:.3f}mm'
    except Exception as _clr_exc:
        return False, f'clearance/rule validation error: {type(_clr_exc).__name__}: {_clr_exc}'

    return True, None

def _point_in_surviving_zone(x: float, y: float, poly, holes, pour_kos) -> bool:
    """True iff `(x, y)` lies physically inside `poly`, outside `holes`, and
    outside every copper-pour keepout polygon on the zone's layer (Codex P3-H6)."""
    from obstacle_map import point_in_polygon
    if not poly or len(poly) < 3:
        return False
    if not point_in_polygon(x, y, poly):
        return False
    if holes:
        for h in holes:
            if h and len(h) >= 3 and point_in_polygon(x, y, h):
                return False
    if pour_kos:
        for ko_poly, ko_holes in pour_kos:
            if ko_poly and len(ko_poly) >= 3 and point_in_polygon(x, y, ko_poly):
                in_ko_hole = bool(ko_holes and any(
                    kh and len(kh) >= 3 and point_in_polygon(x, y, kh) for kh in ko_holes
                ))
                if not in_ko_hole:
                    return False
    return True


def _extract_pour_kos_polys(pcb_data, layer: str) -> List[Tuple[list, list]]:
    if pcb_data is None:
        return []
    from plane_fragility import _pour_keepouts_for_layer
    bi = getattr(pcb_data, 'board_info', None)
    if bi is None:
        return []
    raw = _pour_keepouts_for_layer(bi, layer) or ()
    out_ko = []
    for item in raw:
        if isinstance(item, dict):
            kp = item.get('polygon')
            kh = item.get('holes') or []
            if kp and len(kp) >= 3:
                out_ko.append((kp, kh))
        elif isinstance(item, (list, tuple)):
            if len(item) == 2 and isinstance(item[0], (list, tuple)) and item[0] and isinstance(item[0][0], (list, tuple)):
                out_ko.append((item[0], item[1] or []))
            elif len(item) >= 3 and isinstance(item[0], (list, tuple)):
                out_ko.append((item, []))
    return out_ko


def _exact_pad_fill_components(p, zone, fm, eff_mode: str, t_gap: float,
                               pcb_data=None, nc_map=None, hole_clearance: float = 0.0) -> Set[int]:
    """Return surviving `fm.labels[ix, iy]` component IDs with TRUE electrical
    contact from pad `p` (Codex P2-H8, P3-H6, P3-M2, P3-M3):
    - `none`: empty set.
    - `solid`: requires a concrete world witness point `(wx, wy)` inside a filled
      cell of component `c` satisfying BOTH `point_to_pad_distance(wx, wy, p) <= 1e-6`
      (exact shape-aware contact including rotated rects/custom pads) AND
      `_point_in_surviving_zone(wx, wy, poly, holes, pour_kos)` (zero air-gap,
      honoring copper-pour keepouts).
    - `thermal`: NO pad-center fallback! Requires an unobstructed continuous
      thermal spoke ray verified via `_count_pad_clear_spokes` with layer-filtered
      foreign pad obstacles (`P3-M2`)."""
    from check_drc import point_to_pad_distance
    from pcb_modification import _pad_copper_bbox
    from plane_fragility import (
        _count_pad_clear_spokes, _pour_keepouts_for_layer,
        _board_outline_and_cutouts, _board_milled_contours,
        _resolve_audit_edge_clearance,
    )
    from geometry_utils import via_on_layer

    if eff_mode == 'none' or fm is None or not getattr(fm, 'ok', False):
        return set()
    poly = zone.polygon
    holes = getattr(zone, 'holes', None) or ()
    zlayer = zone.layer
    cell, x0, y0, nx, ny = fm.cell, fm.x0, fm.y0, fm.nx, fm.ny
    half_c = cell * 0.5

    def _pad_view_on_layer(_pd, _lyr):
        _lsm = getattr(_pd, '_layer_specs', None)
        _lpm = getattr(_pd, '_layer_polygons', None)
        if not ((_lsm and _lyr in _lsm) or (_lpm and _lyr in _lpm)):
            return _pd
        import copy as _cp_pl
        _pv = _cp_pl.copy(_pd)
        if _lsm and _lyr in _lsm:
            _gx, _gy, _sx, _sy, _rot, _sh, _rr = _lsm[_lyr]
            _pv.global_x = _gx
            _pv.global_y = _gy
            _pv.size_x = _sx
            _pv.size_y = _sy
            _pv.rect_rotation = _rot
            _pv.shape = _sh
            _pv.roundrect_rratio = _rr
            _pv._layer_specs = {_lyr: _lsm[_lyr]}
            _pv._layer_sizes = {_lyr: (_sx, _sy, _rot)}
        if _lpm and _lyr in _lpm:
            _pv.polygons = _lpm[_lyr]
            _pv._layer_polygons = {_lyr: _lpm[_lyr]}
            _pv.trapezoid_layer_specs = ()
            _pv.trapezoid_polygons = []
            _pv._trapezoid_unrot_bbox = None
        elif _lsm and _lyr in _lsm and _lsm[_lyr][5] == 'trapezoid':
            # Codex P94-H4: materialize the exact board-coord trapezoid polygon ONCE
            # from the original pad `_pd` so moving `_pv.global_x/y` NEVER double-applies
            # relative `(offset ...)` or retains stale aggregate `_trapezoid_unrot_bbox`!
            from kicad_parser import pad_copper_polygons as _prc_pcp
            _tpolys_l = _prc_pcp(_pd, layer=_lyr)
            _pv.polygons = [list(ring) for ring in (_tpolys_l or ())]
            _pv._layer_polygons = {_lyr: _pv.polygons} if _pv.polygons else None
            _pv.trapezoid_layer_specs = ()
            _pv.trapezoid_polygons = []
            _pv._trapezoid_unrot_bbox = None
        elif _lsm and _lyr in _lsm and _lsm[_lyr][5] != 'custom':
            _pv.polygons = []
            _pv._layer_polygons = None
            _pv.trapezoid_layer_specs = ()
            _pv.trapezoid_polygons = []
            _pv._trapezoid_unrot_bbox = None
        return _pv

    p = _pad_view_on_layer(p, zlayer)

    if eff_mode == 'solid':
        pour_kos_s = _extract_pour_kos_polys(pcb_data, zlayer)
        bx0, by0, bx1, by1 = _pad_copper_bbox(p)
        i0 = max(0, int(math.floor((bx0 - half_c - x0) / cell)))
        i1 = min(nx, int(math.floor((bx1 + half_c - x0) / cell)) + 1)
        j0 = max(0, int(math.floor((by0 - half_c - y0) / cell)))
        j1 = min(ny, int(math.floor((by1 + half_c - y0) / cell)) + 1)
        if i0 >= i1 or j0 >= j1:
            return set()
        sub = fm.labels[i0:i1, j0:j1]
        ii, jj = np.nonzero(sub)
        if ii.size == 0:
            return set()
        out_c: Set[int] = set()
        sub_offs = (0.5, 0.05, 0.95, 0.25, 0.75)
        for k in range(ii.size):
            di = int(ii[k])
            dj = int(jj[k])
            c_val = int(sub[di, dj])
            if c_val in out_c:
                continue
            cell_x0 = x0 + (i0 + di) * cell
            cell_y0 = y0 + (j0 + dj) * cell
            cx = cell_x0 + half_c
            cy = cell_y0 + half_c
            if point_to_pad_distance(cx, cy, p, layer=zlayer) > cell * 0.75 + 1e-4:
                continue
            if point_to_pad_distance(cx, cy, p, layer=zlayer) <= 1e-6 and _point_in_surviving_zone(cx, cy, poly, holes, pour_kos_s):
                out_c.add(c_val)
                continue
            found = False
            for ox in sub_offs:
                wx = cell_x0 + ox * cell
                for oy in sub_offs:
                    wy = cell_y0 + oy * cell
                    if (point_to_pad_distance(wx, wy, p, layer=zlayer) <= 1e-6
                            and _point_in_surviving_zone(wx, wy, poly, holes, pour_kos_s)):
                        out_c.add(c_val)
                        found = True
                        break
                if found:
                    break
        return out_c

    # Codex P2-H8 Witness B & P3-M2: continuous unobstructed spoke verification via
    # `_count_pad_clear_spokes` with layer-filtered foreign pad obstacles!
    znet = int(getattr(zone, 'net_id', 0) or 0)
    z_clr = max(0.0, float(getattr(zone, 'clearance', 0.20) if getattr(zone, 'clearance', None) is not None else 0.20))
    z_min_th = max(0.05, float(getattr(zone, 'min_thickness', 0.20) or 0.20))
    t_bw = float(getattr(p, 'thermal_bridge_width', None) or getattr(zone, 'thermal_bridge_width', 0.30) or 0.30)
    z_ang = getattr(p, 'thermal_bridge_angle', None)
    if z_ang is None:
        z_ang = getattr(zone, 'thermal_bridge_angle', None)

    bi = getattr(pcb_data, 'board_info', None) if pcb_data is not None else None
    pour_kos = _pour_keepouts_for_layer(bi, zlayer) if bi is not None else ()
    b_out, b_cuts = _board_outline_and_cutouts(bi) if bi is not None else (None, ())
    b_milled = _board_milled_contours(bi) if bi is not None else ()
    edge_clr = _resolve_audit_edge_clearance(pcb_data) if pcb_data is not None else 0.0
    cu_th = list(getattr(bi, 'copper_layers', None) or ('F.Cu', 'B.Cu'))

    px, py = float(p.global_x), float(p.global_y)
    pr = max(float(p.size_x or 0.0), float(p.size_y or 0.0)) * 0.5 + max(t_gap, 0.05) + z_min_th + z_clr + 2.0
    near_segs, near_vias, near_pads = [], [], []
    if pcb_data is not None:
        for s in (getattr(pcb_data, 'segments', None) or ()):
            if s.net_id != znet and s.layer == zlayer:
                if (min(s.start_x, s.end_x) <= px + pr and max(s.start_x, s.end_x) >= px - pr
                        and min(s.start_y, s.end_y) <= py + pr and max(s.start_y, s.end_y) >= py - pr):
                    near_segs.append(s)
        for v in (getattr(pcb_data, 'vias', None) or ()):
            if v.net_id != znet and via_on_layer(v, zlayer):
                if abs(v.x - px) <= pr and abs(v.y - py) <= pr:
                    near_vias.append((v, max(float(v.size or 0.0), float(v.drill or 0.0)) * 0.5))
        for onid, plist in (getattr(pcb_data, 'pads_by_net', None) or {}).items():
            for op in plist:
                is_npth = getattr(op, 'pad_type', '') == 'np_thru_hole'
                if onid == znet and not is_npth:
                    continue
                if abs(op.global_x - px) <= pr + max(op.size_x, op.size_y) and abs(op.global_y - py) <= pr + max(op.size_x, op.size_y):
                    op_lyrs = _expand_pad_layers(getattr(op, 'layers', ()) or (), cu_th)
                    if zlayer in op_lyrs or bool(pad_drill_circles(op)):
                        near_pads.append(_pad_view_on_layer(op, zlayer))

    clear_spokes, clear_tips = _count_pad_clear_spokes(
        p, poly, holes, max(t_gap, 0.05), t_bw, z_clr, z_min_th, z_ang,
        near_segs, near_vias, near_pads,
        znet=znet, net_clearances=nc_map, hole_clearance=hole_clearance,
        fill_model=fm, pour_keepouts=pour_kos,
        board_outline=b_out, board_cutouts=b_cuts,
        edge_clearance=edge_clr, board_milled_contours=b_milled,
    )
    if clear_spokes <= 0 or not clear_tips:
        return set()
    out_c = set()
    for tx, ty in clear_tips:
        c = fm.query_component(tx, ty)
        if c and c > 0:
            out_c.add(int(c))
    return out_c


def _repair_valid_polygon(geom):
    """Deterministically repair self-intersecting polygons preserving EVERY lobe
    regardless of vertex orientation (Codex P8-M2)."""
    if geom is None or geom.is_empty:
        return geom
    if not geom.is_valid:
        from shapely.validation import make_valid as _sh_make_valid
        repaired = _polygonal_area_only(_sh_make_valid(geom))
        if repaired is None:
            from shapely.geometry import GeometryCollection as _ShGC
            return _ShGC()
        return repaired
    return geom


def _build_surviving_zone_geom(poly, holes, pour_kos, qx0: float, qy0: float, qx1: float, qy1: float):
    """Build exact clipped Shapely surviving-zone geometry inside query box
    `[qx0, qx1] x [qy0, qy1]` (zone polygon minus holes and pour keepouts;
    Codex P6-M1, P8-M2)."""
    from shapely.geometry import Polygon as _ShPoly, box as _ShBox
    qbox = _ShBox(qx0 - 1e-5, qy0 - 1e-5, qx1 + 1e-5, qy1 + 1e-5)
    if poly is not None and len(poly) >= 3:
        clean_holes = [h for h in (holes or ()) if h and len(h) >= 3]
        g = _repair_valid_polygon(_ShPoly(poly, clean_holes))
        if g.is_empty:
            return g
        g = g.intersection(qbox)
    else:
        g = qbox
    if g.is_empty:
        return g
    for ko_entry in (pour_kos or ()):
        if (isinstance(ko_entry, tuple) and len(ko_entry) == 2
                and isinstance(ko_entry[0], (list, tuple))):
            ko_poly, ko_holes = ko_entry[0], ko_entry[1]
        else:
            ko_poly, ko_holes = ko_entry, ()
        if not ko_poly or len(ko_poly) < 3:
            continue
        kp = _repair_valid_polygon(_ShPoly(ko_poly, [kh for kh in (ko_holes or ()) if kh and len(kh) >= 3]))
        if not kp.is_empty and kp.intersects(qbox):
            g = g.difference(kp)
            if g.is_empty:
                return g
    return g


def _polygonal_area_only(geom):
    """Extract ONLY positive-area polygonal components from a Shapely geometry
    (discarding degenerate 0-area LineStrings/Points inside GeometryCollections;
    Codex P7-M1)."""
    from shapely.geometry import Polygon as _ShPoly, MultiPolygon as _ShMPoly
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, _ShPoly):
        return geom if geom.area > 1e-12 else None
    polys = []
    stack = list(getattr(geom, 'geoms', ()))
    while stack:
        g = stack.pop()
        if g.is_empty:
            continue
        if isinstance(g, _ShPoly):
            if g.area > 1e-12:
                polys.append(g)
        elif hasattr(g, 'geoms'):
            stack.extend(g.geoms)
    if not polys:
        return None
    return polys[0] if len(polys) == 1 else _ShMPoly(polys)


def _surv_geom_hits_circle(surv_geom, cx0: float, cy0: float, cell: float,
                           vx: float, vy: float, vr: float) -> bool:
    from shapely.geometry import Point as _ShPt, box as _ShBox
    if surv_geom is None or surv_geom.is_empty:
        return False
    cs = _polygonal_area_only(surv_geom.intersection(_ShBox(cx0, cy0, cx0 + cell, cy0 + cell)))
    if cs is None:
        return False
    thr = (vr - 1e-7) if vr > 1e-6 else 1e-9
    return cs.distance(_ShPt(vx, vy)) <= thr


def _surv_geom_hits_segment(surv_geom, cx0: float, cy0: float, cell: float,
                            sx0: float, sy0: float, sx1: float, sy1: float,
                            sr: float) -> bool:
    from shapely.geometry import LineString as _ShLine, Point as _ShPt, box as _ShBox
    if surv_geom is None or surv_geom.is_empty:
        return False
    cs = _polygonal_area_only(surv_geom.intersection(_ShBox(cx0, cy0, cx0 + cell, cy0 + cell)))
    if cs is None:
        return False
    seg_g = _ShPt(sx0, sy0) if (sx0 == sx1 and sy0 == sy1) else _ShLine([(sx0, sy0), (sx1, sy1)])
    thr = (sr - 1e-7) if sr > 1e-6 else 1e-9
    return cs.distance(seg_g) <= thr


def _is_complete_kicad_pcb_text(text: str) -> bool:
    """Verify `text` is a structurally complete, balanced `(kicad_pcb ...)`
    root S-expression with an actual direct-child `(layers (<entry> ...))` block
    and no trailing non-whitespace (including quoted strings) after root closure
    (Codex P7-H2, P8-M1)."""
    if not text:
        return False
    s = text.lstrip()
    if not s.startswith('(kicad_pcb'):
        return False
    if len(s) <= 10 or not (s[10].isspace() or s[10] == '('):
        return False
    n = len(s)
    depth = 0
    in_str = False
    esc = False
    closed_at = -1
    layers_spans = []
    layers_start = -1
    i = 0
    while i < n:
        ch = s[i]
        if closed_at != -1:
            if not ch.isspace():
                return False
            i += 1
            continue
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == '(':
            depth += 1
            if depth == 2:
                j = i + 1
                while j < n and s[j].isspace():
                    j += 1
                k = j
                while k < n and not s[k].isspace() and s[k] not in ('(', ')', '"'):
                    k += 1
                if s[j:k] == 'layers':
                    layers_start = i
            i += 1
            continue
        if ch == ')':
            if depth == 2 and layers_start != -1:
                layers_spans.append((layers_start, i + 1))
                layers_start = -1
            depth -= 1
            if depth < 0:
                return False
            if depth == 0:
                closed_at = i
            i += 1
            continue
        i += 1
    if in_str or depth != 0 or closed_at == -1 or not layers_spans:
        return False
    # Codex P9-M2: verify every direct entry inside `(layers ...)` is a valid KiCad
    # layer tuple `(int_id name type [alias])` and at least one copper layer exists.
    _valid_ltypes = {'signal', 'power', 'mixed', 'jumper', 'user'}
    _copper_ltypes = {'signal', 'power', 'mixed', 'jumper'}
    has_copper_layer = False
    seen_layer_ids = set()
    seen_layer_names = set()
    for ls, le in layers_spans:
        blk = s[ls:le]
        # Skip `(layers` header
        p = blk.find('layers') + 6
        bn = len(blk) - 1  # exclude closing ')' of (layers ...)
        n_entries = 0
        while p < bn:
            while p < bn and blk[p].isspace():
                p += 1
            if p >= bn:
                break
            if blk[p] != '(':
                return False
            p += 1
            atoms = []
            while p < bn:
                while p < bn and blk[p].isspace():
                    p += 1
                if p >= bn:
                    return False
                if blk[p] == ')':
                    p += 1
                    break
                if blk[p] == '(':
                    return False
                if blk[p] == '"':
                    p += 1
                    buf = []
                    esc2 = False
                    while p < bn:
                        c2 = blk[p]
                        p += 1
                        if esc2:
                            buf.append(c2)
                            esc2 = False
                        elif c2 == '\\':
                            esc2 = True
                        elif c2 == '"':
                            break
                        else:
                            buf.append(c2)
                    atoms.append(('str', ''.join(buf)))
                else:
                    q = p
                    while q < bn and not blk[q].isspace() and blk[q] not in ('(', ')', '"'):
                        q += 1
                    atoms.append(('sym', blk[p:q]))
                    p = q
            if len(atoms) < 3 or len(atoms) > 4:
                return False
            if atoms[0][0] != 'sym' or not (atoms[0][1].isascii() and atoms[0][1].isdigit()):
                return False
            lid_num = int(atoms[0][1])
            if lid_num < 0 or lid_num > 128 or lid_num in seen_layer_ids:
                return False
            lname = atoms[1][1]
            ltype = atoms[2][1]
            if not lname or lname in seen_layer_names or ltype not in _valid_ltypes:
                return False
            seen_layer_ids.add(lid_num)
            seen_layer_names.add(lname)
            n_entries += 1
            if lname.endswith('.Cu') and ltype in _copper_ltypes:
                has_copper_layer = True
        if n_entries == 0:
            return False
    return has_copper_layer


def _exact_via_fill_components(v, fm, zone=None, pcb_data=None) -> Set[int]:
    """Return surviving `fm.labels[ix, iy]` components physically touched by
    via `v`'s circular barrel inside surviving zone copper (zero air-gap,
    honoring holes & pour keepouts; Codex H1, P2-H8, P4-M2)."""
    if fm is None or not getattr(fm, 'ok', False):
        return set()
    vx, vy = float(v.x), float(v.y)
    vr = float(v.size or 0.0) * 0.5
    poly = getattr(zone, 'polygon', None) if zone is not None else None
    holes = getattr(zone, 'holes', None) or () if zone is not None else ()
    zlyr = getattr(zone, 'layer', None) if zone is not None else None
    pour_kos = _extract_pour_kos_polys(pcb_data, zlyr) if (pcb_data is not None and zlyr) else []
    cell, x0, y0, nx, ny = fm.cell, fm.x0, fm.y0, fm.nx, fm.ny
    half_c = cell * 0.5
    lim = vr + half_c
    i0 = max(0, int(math.floor((vx - lim - x0) / cell)))
    i1 = min(nx, int(math.floor((vx + lim - x0) / cell)) + 1)
    j0 = max(0, int(math.floor((vy - lim - y0) / cell)))
    j1 = min(ny, int(math.floor((vy + lim - y0) / cell)) + 1)
    if i0 >= i1 or j0 >= j1:
        return set()
    sub = fm.labels[i0:i1, j0:j1]
    ii, jj = np.nonzero(sub)
    if ii.size == 0:
        return set()
    out_c: Set[int] = set()
    vr2 = (vr + 1e-6) * (vr + 1e-6)
    diag_lim = vr + cell * 0.75 + 1e-4
    _surv_geom_box = [False]
    for k in range(ii.size):
        di = int(ii[k])
        dj = int(jj[k])
        c = int(sub[di, dj])
        if c in out_c:
            continue
        cx0 = x0 + (i0 + di) * cell
        cy0 = y0 + (j0 + dj) * cell
        cx = cx0 + half_c
        cy = cy0 + half_c
        if math.hypot(cx - vx, cy - vy) > diag_lim:
            continue
        if (cx - vx) * (cx - vx) + (cy - vy) * (cy - vy) <= vr2:
            if poly is None or _point_in_surviving_zone(cx, cy, poly, holes, pour_kos):
                out_c.add(c)
                continue
        # Codex P6-M1: exact surviving-zone geometry intersection with cell box
        # (no sample-grid dependence for shifted or diagonal keepout/zone edges).
        qx = min(max(vx, cx0), cx0 + cell)
        qy = min(max(vy, cy0), cy0 + cell)
        if (qx - vx) * (qx - vx) + (qy - vy) * (qy - vy) > vr2:
            continue
        if _surv_geom_box[0] is False:
            _surv_geom_box[0] = _build_surviving_zone_geom(
                poly, holes, pour_kos,
                x0 + i0 * cell, y0 + j0 * cell, x0 + i1 * cell, y0 + j1 * cell,
            )
        if _surv_geom_hits_circle(_surv_geom_box[0], cx0, cy0, cell, vx, vy, vr):
            out_c.add(c)
    return out_c


def _exact_seg_fill_components(s, fm, zone=None, pcb_data=None) -> Set[int]:
    """Return surviving `fm.labels[ix, iy]` components physically touched by
    segment `s`'s copper capsule inside surviving zone copper (zero air-gap,
    honoring holes & pour keepouts; Codex H1, P2-H8, P4-M2)."""
    from geometry_utils import point_to_segment_distance
    if fm is None or not getattr(fm, 'ok', False):
        return set()
    sx0, sy0, sx1, sy1 = float(s.start_x), float(s.start_y), float(s.end_x), float(s.end_y)
    sr = float(s.width or 0.0) * 0.5
    poly = getattr(zone, 'polygon', None) if zone is not None else None
    holes = getattr(zone, 'holes', None) or () if zone is not None else ()
    zlyr = getattr(zone, 'layer', None) if zone is not None else None
    pour_kos = _extract_pour_kos_polys(pcb_data, zlyr) if (pcb_data is not None and zlyr) else []
    cell, x0, y0, nx, ny = fm.cell, fm.x0, fm.y0, fm.nx, fm.ny
    half_c = cell * 0.5
    lim = sr + half_c
    i0 = max(0, int(math.floor((min(sx0, sx1) - lim - x0) / cell)))
    i1 = min(nx, int(math.floor((max(sx0, sx1) + lim - x0) / cell)) + 1)
    j0 = max(0, int(math.floor((min(sy0, sy1) - lim - y0) / cell)))
    j1 = min(ny, int(math.floor((max(sy0, sy1) + lim - y0) / cell)) + 1)
    if i0 >= i1 or j0 >= j1:
        return set()
    sub = fm.labels[i0:i1, j0:j1]
    ii, jj = np.nonzero(sub)
    if ii.size == 0:
        return set()
    out_c: Set[int] = set()
    diag_lim = sr + cell * 0.75 + 1e-4
    _surv_geom_box = [False]
    for k in range(ii.size):
        di = int(ii[k])
        dj = int(jj[k])
        c = int(sub[di, dj])
        if c in out_c:
            continue
        cx0 = x0 + (i0 + di) * cell
        cy0 = y0 + (j0 + dj) * cell
        cx = cx0 + half_c
        cy = cy0 + half_c
        d_ctr = point_to_segment_distance(cx, cy, sx0, sy0, sx1, sy1)
        if d_ctr > diag_lim:
            continue
        if d_ctr <= sr + 1e-6:
            if poly is None or _point_in_surviving_zone(cx, cy, poly, holes, pour_kos):
                out_c.add(c)
                continue
        # Codex P6-M1: exact surviving-zone geometry intersection with cell box
        # (removes sample-grid dependence for shifted/diagonal keepout & zone edges).
        if _surv_geom_box[0] is False:
            _surv_geom_box[0] = _build_surviving_zone_geom(
                poly, holes, pour_kos,
                x0 + i0 * cell, y0 + j0 * cell, x0 + i1 * cell, y0 + j1 * cell,
            )
        if _surv_geom_hits_segment(_surv_geom_box[0], cx0, cy0, cell, sx0, sy0, sx1, sy1, sr):
            out_c.add(c)
    return out_c


def _exact_fill_overlap_pairs(fm_a, fm_b, zone_a=None, zone_b=None, pcb_data=None) -> Set[Tuple[int, int]]:
    """Return all `(comp_a, comp_b)` pairs where two same-layer `ZoneFillModel`
    surviving fills physically overlap, requiring a concrete shared world point
    inside BOTH surviving zones (outside holes and pour keepouts; Codex P3-H6A)
    and chunking row slices BEFORE `np.nonzero` to bound peak allocations
    (Codex P3-M8)."""
    ax0, ay0, ac, anx, any_ = fm_a.x0, fm_a.y0, fm_a.cell, fm_a.nx, fm_a.ny
    bx0, by0, bc, bnx, bny = fm_b.x0, fm_b.y0, fm_b.cell, fm_b.nx, fm_b.ny
    pa = getattr(zone_a, 'polygon', None) if zone_a is not None else None
    pb = getattr(zone_b, 'polygon', None) if zone_b is not None else None
    ha = getattr(zone_a, 'holes', None) or () if zone_a is not None else ()
    hb = getattr(zone_b, 'holes', None) or () if zone_b is not None else ()
    zlyr = getattr(zone_a, 'layer', None) or getattr(zone_b, 'layer', None)
    pour_kos = _extract_pour_kos_polys(pcb_data, zlyr) if (pcb_data is not None and zlyr) else []

    if pa and len(pa) >= 3:
        pax0, pax1 = min(pt[0] for pt in pa), max(pt[0] for pt in pa)
        pay0, pay1 = min(pt[1] for pt in pa), max(pt[1] for pt in pa)
    else:
        pax0, pay0, pax1, pay1 = ax0, ay0, ax0 + anx * ac, ay0 + any_ * ac
    if pb and len(pb) >= 3:
        pbx0, pbx1 = min(pt[0] for pt in pb), max(pt[0] for pt in pb)
        pby0, pby1 = min(pt[1] for pt in pb), max(pt[1] for pt in pb)
    else:
        pbx0, pby0, pbx1, pby1 = bx0, by0, bx0 + bnx * bc, by0 + bny * bc

    ix_lo = max(ax0, bx0, pax0, pbx0)
    ix_hi = min(ax0 + anx * ac, bx0 + bnx * bc, pax1, pbx1)
    iy_lo = max(ay0, by0, pay0, pby0)
    iy_hi = min(ay0 + any_ * ac, by0 + bny * bc, pay1, pby1)
    if ix_lo > ix_hi + 1e-9 or iy_lo > iy_hi + 1e-9:
        return set()

    ai0 = max(0, int(math.floor((ix_lo - ax0) / ac)) - 1)
    ai1 = min(anx, int(math.ceil((ix_hi - ax0) / ac)) + 1)
    aj0 = max(0, int(math.floor((iy_lo - ay0) / ac)) - 1)
    aj1 = min(any_, int(math.ceil((iy_hi - ay0) / ac)) + 1)
    if ai0 >= ai1 or aj0 >= aj1:
        return set()

    def _both_survive(wx: float, wy: float) -> bool:
        if pa is not None and not _point_in_surviving_zone(wx, wy, pa, ha, pour_kos):
            return False
        if pb is not None and not _point_in_surviving_zone(wx, wy, pb, hb, pour_kos):
            return False
        return True

    pairs: Set[Tuple[int, int]] = set()
    ny_span = max(1, aj1 - aj0)
    row_step = max(1, 65536 // ny_span)
    for r0 in range(ai0, ai1, row_step):
        r1 = min(ai1, r0 + row_step)
        sub_a = fm_a.labels[r0:r1, aj0:aj1]
        ii, jj = np.nonzero(sub_a)
        if ii.size == 0:
            continue
        a_ix = ii + r0
        a_iy = jj + aj0
        wcx = ax0 + (a_ix.astype(np.float64) + 0.5) * ac
        wcy = ay0 + (a_iy.astype(np.float64) + 0.5) * ac
        in_c = (wcx >= ix_lo) & (wcx <= ix_hi) & (wcy >= iy_lo) & (wcy <= iy_hi)
        if in_c.any():
            bi = np.floor((wcx[in_c] - bx0) / bc).astype(np.int64)
            bj = np.floor((wcy[in_c] - by0) / bc).astype(np.int64)
            ok_b = (bi >= 0) & (bi < bnx) & (bj >= 0) & (bj < bny)
            if ok_b.any():
                ca_vals = sub_a[ii[in_c][ok_b], jj[in_c][ok_b]]
                cb_vals = fm_b.labels[bi[ok_b], bj[ok_b]]
                pos = cb_vals > 0
                if pos.any():
                    xs_p = wcx[in_c][ok_b][pos]
                    ys_p = wcy[in_c][ok_b][pos]
                    ca_p = ca_vals[pos]
                    cb_p = cb_vals[pos]
                    for idx_p in range(ca_p.size):
                        pair = (int(ca_p[idx_p]), int(cb_p[idx_p]))
                        if pair in pairs:
                            continue
                        if _both_survive(float(xs_p[idx_p]), float(ys_p[idx_p])):
                            pairs.add(pair)
        c_x0 = ax0 + a_ix.astype(np.float64) * ac
        c_x1 = c_x0 + ac
        c_y0 = ay0 + a_iy.astype(np.float64) * ac
        c_y1 = c_y0 + ac
        rx0 = np.maximum(c_x0, ix_lo)
        rx1 = np.minimum(c_x1, ix_hi)
        ry0 = np.maximum(c_y0, iy_lo)
        ry1 = np.minimum(c_y1, iy_hi)
        hits = (rx0 <= rx1 + 1e-9) & (ry0 <= ry1 + 1e-9)
        if not hits.any():
            continue
        for k_idx in np.nonzero(hits)[0].tolist():
            ca_v = int(sub_a[ii[k_idx], jj[k_idx]])
            x_lo_k, x_hi_k = float(rx0[k_idx]), float(rx1[k_idx])
            y_lo_k, y_hi_k = float(ry0[k_idx]), float(ry1[k_idx])
            mx = 0.5 * (x_lo_k + x_hi_k)
            my = 0.5 * (y_lo_k + y_hi_k)
            for wx, wy in (
                (mx, my),
                (x_lo_k + 1e-5 * (x_hi_k - x_lo_k), my),
                (x_hi_k - 1e-5 * (x_hi_k - x_lo_k), my),
                (mx, y_lo_k + 1e-5 * (y_hi_k - y_lo_k)),
                (mx, y_hi_k - 1e-5 * (y_hi_k - y_lo_k)),
            ):
                bxi = int(math.floor((wx - bx0) / bc))
                byi = int(math.floor((wy - by0) / bc))
                if not (0 <= bxi < bnx and 0 <= byi < bny):
                    continue
                cb_v = int(fm_b.labels[bxi, byi])
                if cb_v <= 0 or (ca_v, cb_v) in pairs:
                    continue
                if _both_survive(wx, wy):
                    pairs.add((ca_v, cb_v))
                    break
    return pairs


def _get_cached_zone_model(pcb_data, z, nc_map, hole_clearance: float, zone_models_cache: Optional[dict]):
    from plane_fill_model import ZoneFillModel
    cur_ep = int(getattr(pcb_data, '_copper_epoch', 0) or 0)
    if zone_models_cache is not None:
        if zone_models_cache.get('_epoch') != cur_ep:
            zone_models_cache.clear()
            zone_models_cache['_epoch'] = cur_ep
        cached = zone_models_cache.get(id(z))
        if cached is not None:
            return cached
    try:
        fm = ZoneFillModel(pcb_data, z, net_clearances=nc_map, hole_clearance=hole_clearance)
    except Exception:
        return None
    if zone_models_cache is not None:
        zone_models_cache[id(z)] = fm
    return fm


def _pad_connected_copper_graph(
    pcb_data,
    net_id: int,
    cu_layers: List[str],
    exclude_zone=None,
    *,
    nc_map: Optional[Dict[int, float]] = None,
    hole_clearance: float = 0.0,
    zone_models_cache: Optional[dict] = None,
    fp_modes=None,
    pad_modes_occ=None,
    pad_modes_uuid=None,
    pad_occ=None,
    exclude_sense_branches: bool = False,
):
    """Build strict pad-connected copper & transitive pour-component graph for
    `net_id` (Codex H-I, H-J, M-B, P2-H8, P2-M4)."""
    from kicad_parser import pad_is_plated_through, pour_zones
    from net_queries import expand_pad_layers
    from geometry_utils import (
        via_copper_layers, point_to_segment_distance, segment_to_segment_distance, via_on_layer,
    )
    from check_connected import track_reaches_pad
    from check_drc import point_to_pad_distance
    from pcb_modification import _pad_copper_bbox
    from plane_fragility import _pad_effective_zone_mode

    cu_set = set(cu_layers)
    sense_seg_ids: Set[int] = set()
    sense_via_ids: Set[int] = set()
    sense_pad_ids: Set[int] = set()
    if exclude_sense_branches:
        from sense_branch import protected_branches as _sb_prot
        for _sb in _sb_prot(pcb_data, net_id):
            for _ss in (_sb.segments or ()):
                sense_seg_ids.add(id(_ss))
            for _sv in (_sb.vias or ()):
                sense_via_ids.add(id(_sv))
            for _sp in (_sb.sense_pads or ()):
                if _sp is not _sb.join:
                    sense_pad_ids.add(id(_sp))
    pads = [
        p for p in (pcb_data.pads_by_net.get(net_id, ()) or ())
        if getattr(p, 'pad_type', '') != 'np_thru_hole' and id(p) not in sense_pad_ids
    ]
    if not pads:
        return [], [], [], []

    segs = [
        s for s in (getattr(pcb_data, 'segments', None) or ())
        if s.net_id == net_id and not getattr(s, 'graphic', False) and s.layer in cu_set and id(s) not in sense_seg_ids
    ]
    vias = [
        v for v in (getattr(pcb_data, 'vias', None) or ())
        if v.net_id == net_id and id(v) not in sense_via_ids
    ]

    np_ = len(pads)
    nv_ = len(vias)
    ns_ = len(segs)
    base_total = np_ + nv_ + ns_
    parent = list(range(base_total))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    def _new_node() -> int:
        nid_u = len(parent)
        parent.append(nid_u)
        return nid_u

    pad_layers_list = [
        cu_set if pad_is_plated_through(p)
        else set(expand_pad_layers(tuple(getattr(p, 'layers', None) or ()), cu_layers))
        for p in pads
    ]
    def _pad_full_bbox(_p):
        _x0, _y0, _x1, _y1 = _pad_copper_bbox(_p)
        for _lgx, _lgy, _lsx, _lsy, _lrot, _lsh, _lrr in (getattr(_p, '_layer_specs', None) or {}).values():
            _lhx, _lhy = _lsx * 0.5, _lsy * 0.5
            if _lrot:
                _lrad = math.radians(_lrot)
                _lc, _ls = abs(math.cos(_lrad)), abs(math.sin(_lrad))
                _lhx, _lhy = _lhx * _lc + _lhy * _ls, _lhx * _ls + _lhy * _lc
            _x0 = min(_x0, _lgx - _lhx); _x1 = max(_x1, _lgx + _lhx)
            _y0 = min(_y0, _lgy - _lhy); _y1 = max(_y1, _lgy + _lhy)
        for _lpolys in (getattr(_p, '_layer_polygons', None) or {}).values():
            for _lpoly in (_lpolys or ()):
                for _lpx, _lpy in _lpoly:
                    _x0 = min(_x0, _lpx); _x1 = max(_x1, _lpx)
                    _y0 = min(_y0, _lpy); _y1 = max(_y1, _lpy)
        return (_x0, _y0, _x1, _y1)
    pad_bboxes = [_pad_full_bbox(p) for p in pads]
    via_layers_list = [set(via_copper_layers(v, cu_layers)) for v in vias]

    cell = 2.0
    inv_c = 1.0 / cell
    seg_grid: Dict[Tuple[str, int, int], List[int]] = {}
    seg_bboxes = []
    for si, s in enumerate(segs):
        sr = float(s.width or 0.0) * 0.5
        bx0 = min(s.start_x, s.end_x) - sr
        bx1 = max(s.start_x, s.end_x) + sr
        by0 = min(s.start_y, s.end_y) - sr
        by1 = max(s.start_y, s.end_y) + sr
        seg_bboxes.append((bx0, by0, bx1, by1, sr))
        gx0, gx1 = int(math.floor((bx0 - 0.01) * inv_c)), int(math.floor((bx1 + 0.01) * inv_c))
        gy0, gy1 = int(math.floor((by0 - 0.01) * inv_c)), int(math.floor((by1 + 0.01) * inv_c))
        lyr = s.layer
        seen_s = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                bucket = seg_grid.get((lyr, gx, gy))
                if bucket:
                    for osi in bucket:
                        if osi in seen_s:
                            continue
                        seen_s.add(osi)
                        obx0, oby0, obx1, oby1, osr = seg_bboxes[osi]
                        if bx1 + 0.002 < obx0 or obx1 + 0.002 < bx0 or by1 + 0.002 < oby0 or oby1 + 0.002 < by0:
                            continue
                        os_ = segs[osi]
                        d_ss = segment_to_segment_distance(
                            s.start_x, s.start_y, s.end_x, s.end_y,
                            os_.start_x, os_.start_y, os_.end_x, os_.end_y,
                        )
                        if d_ss <= sr + osr - 1e-6:
                            _union(np_ + nv_ + si, np_ + nv_ + osi)
                seg_grid.setdefault((lyr, gx, gy), []).append(si)

    pad_grid: Dict[Tuple[int, int], List[int]] = {}
    for pi, (pbx0, pby0, pbx1, pby1) in enumerate(pad_bboxes):
        for gx in range(int(math.floor((pbx0 - 0.05) * inv_c)), int(math.floor((pbx1 + 0.05) * inv_c)) + 1):
            for gy in range(int(math.floor((pby0 - 0.05) * inv_c)), int(math.floor((pby1 + 0.05) * inv_c)) + 1):
                pad_grid.setdefault((gx, gy), []).append(pi)

    for pi, p in enumerate(pads):
        plyrs = pad_layers_list[pi]
        if not plyrs:
            continue
        pbx0, pby0, pbx1, pby1 = pad_bboxes[pi]
        gx0, gx1 = int(math.floor((pbx0 - 0.25) * inv_c)), int(math.floor((pbx1 + 0.25) * inv_c))
        gy0, gy1 = int(math.floor((pby0 - 0.25) * inv_c)), int(math.floor((pby1 + 0.25) * inv_c))
        seen_s = set()
        for lyr in plyrs:
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for si in seg_grid.get((lyr, gx, gy), ()):
                        if si in seen_s:
                            continue
                        seen_s.add(si)
                        if track_reaches_pad(segs[si], p, tolerance=1e-4):
                            _union(pi, np_ + nv_ + si)

    via_grid: Dict[Tuple[int, int], List[int]] = {}
    for vi, v in enumerate(vias):
        vnode = np_ + vi
        vlyrs = via_layers_list[vi]
        if not vlyrs:
            continue
        vx, vy = float(v.x), float(v.y)
        vr = float(v.size or 0.0) * 0.5
        gx0, gx1 = int(math.floor((vx - vr - 0.25) * inv_c)), int(math.floor((vx + vr + 0.25) * inv_c))
        gy0, gy1 = int(math.floor((vy - vr - 0.25) * inv_c)), int(math.floor((vy + vr + 0.25) * inv_c))
        seen_v = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for ovi in via_grid.get((gx, gy), ()):
                    if ovi in seen_v:
                        continue
                    seen_v.add(ovi)
                    if not (vlyrs & via_layers_list[ovi]):
                        continue
                    ov = vias[ovi]
                    if math.hypot(vx - ov.x, vy - ov.y) <= vr + float(ov.size or 0.0) * 0.5 - 1e-6:
                        _union(vnode, np_ + ovi)
                via_grid.setdefault((gx, gy), []).append(vi)
        seen_p = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for pi in pad_grid.get((gx, gy), ()):
                    if pi in seen_p:
                        continue
                    seen_p.add(pi)
                    _sh_vp = vlyrs & pad_layers_list[pi]
                    if not _sh_vp:
                        continue
                    if any(point_to_pad_distance(vx, vy, pads[pi], layer=_vl) <= vr - 1e-6 for _vl in _sh_vp):
                        _union(vnode, pi)
        seen_s = set()
        for lyr in vlyrs:
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for si in seg_grid.get((lyr, gx, gy), ()):
                        if si in seen_s:
                            continue
                        seen_s.add(si)
                        s = segs[si]
                        sr = float(s.width or 0.0) * 0.5
                        if point_to_segment_distance(vx, vy, s.start_x, s.start_y, s.end_x, s.end_y) <= vr + sr - 1e-6:
                            _union(vnode, np_ + nv_ + si)

    other_zones = [
        oz for oz in pour_zones(getattr(pcb_data, 'zones', None))
        if oz is not exclude_zone and oz.net_id == net_id and oz.layer in cu_set
        and getattr(oz, 'polygon', None) and len(oz.polygon) >= 3
    ]
    zcomp_node: Dict[Tuple[int, int], int] = {}

    def _get_zcomp_node(zid: int, cid: int) -> int:
        k = (zid, cid)
        n_id = zcomp_node.get(k)
        if n_id is None:
            n_id = _new_node()
            zcomp_node[k] = n_id
        return n_id

    other_zone_fms = []
    for oz in other_zones:
        ofm = _get_cached_zone_model(pcb_data, oz, nc_map, hole_clearance, zone_models_cache)
        if ofm is None or not getattr(ofm, 'ok', False) or not (ofm.labels > 0).any():
            continue
        other_zone_fms.append((oz, ofm))
        olyr = oz.layer
        oz_cp = getattr(oz, 'connect_pads', 'thermal') or 'thermal'
        oz_tgap = float(getattr(oz, 'thermal_gap', 0.3) or 0.3)
        for pi, p in enumerate(pads):
            if olyr not in pad_layers_list[pi]:
                continue
            eff_m = _pad_effective_zone_mode(
                p, oz_cp, fp_modes or {}, pad_modes_occ or {}, pad_modes_uuid or {}, pad_occ or {}
            ) if fp_modes is not None else oz_cp
            if eff_m == 'none':
                continue
            for c in _exact_pad_fill_components(p, oz, ofm, eff_m, oz_tgap,
                                                pcb_data=pcb_data, nc_map=nc_map,
                                                hole_clearance=hole_clearance):
                _union(_get_zcomp_node(id(oz), c), pi)
        for vi, v in enumerate(vias):
            if not via_on_layer(v, olyr):
                continue
            for c in _exact_via_fill_components(v, ofm, zone=oz, pcb_data=pcb_data):
                _union(_get_zcomp_node(id(oz), c), np_ + vi)
        for si, s in enumerate(segs):
            if s.layer != olyr:
                continue
            for c in _exact_seg_fill_components(s, ofm, zone=oz, pcb_data=pcb_data):
                _union(_get_zcomp_node(id(oz), c), np_ + nv_ + si)

    by_lyr: Dict[str, List[Tuple]] = {}
    for oz, ofm in other_zone_fms:
        by_lyr.setdefault(oz.layer, []).append((oz, ofm))
    for _lyr, zlist in by_lyr.items():
        for idx_a in range(len(zlist)):
            za, fma = zlist[idx_a]
            for idx_b in range(idx_a + 1, len(zlist)):
                zb, fmb = zlist[idx_b]
                for ca, cb in _exact_fill_overlap_pairs(fma, fmb, zone_a=za, zone_b=zb, pcb_data=pcb_data):
                    _union(_get_zcomp_node(id(za), ca), _get_zcomp_node(id(zb), cb))

    pad_roots = {_find(pi) for pi in range(np_)}
    conn_vias = [v for vi, v in enumerate(vias) if _find(np_ + vi) in pad_roots]
    conn_segs = [s for si, s in enumerate(segs) if _find(np_ + nv_ + si) in pad_roots]
    conn_other_zones = []
    for oz, ofm in other_zone_fms:
        c_set = {
            c for (zid, c), zn in zcomp_node.items()
            if zid == id(oz) and _find(zn) in pad_roots
        }
        if c_set:
            conn_other_zones.append((oz, ofm, c_set))
    return pads, conn_vias, conn_segs, conn_other_zones


def _zone_has_pad_connected_anchor(
    pcb_data, zone, fm, conn_pads, conn_vias, conn_segs, conn_other_zones,
    cu_layers: List[str],
    fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ,
    *, nc_map=None, hole_clearance: float = 0.0,
) -> bool:
    """Return True iff ANY pad-connected copper item or overlapping pad-connected
    same-net zone has TRUE electrical contact with surviving fill of `zone`."""
    from kicad_parser import pad_is_plated_through
    from net_queries import expand_pad_layers
    from geometry_utils import via_on_layer
    from plane_fragility import _pad_effective_zone_mode

    if fm is None or not getattr(fm, 'ok', False) or not (fm.labels > 0).any():
        return True
    zlayer = zone.layer
    z_cp = getattr(zone, 'connect_pads', 'thermal') or 'thermal'
    t_gap = float(getattr(zone, 'thermal_gap', 0.3) or 0.3)

    for p in conn_pads:
        on_layer = pad_is_plated_through(p) or (
            zlayer in expand_pad_layers(tuple(getattr(p, 'layers', None) or ()), cu_layers)
        )
        if not on_layer:
            continue
        eff_mode = _pad_effective_zone_mode(
            p, z_cp, fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ
        )
        if eff_mode == 'none':
            continue
        if _exact_pad_fill_components(p, zone, fm, eff_mode, t_gap,
                                      pcb_data=pcb_data, nc_map=nc_map,
                                      hole_clearance=hole_clearance):
            return True

    for v in conn_vias:
        if not via_on_layer(v, zlayer):
            continue
        if _exact_via_fill_components(v, fm, zone=zone, pcb_data=pcb_data):
            return True

    for s in conn_segs:
        if s.layer != zlayer:
            continue
        if _exact_seg_fill_components(s, fm, zone=zone, pcb_data=pcb_data):
            return True

    for oz, ofm, c_set in conn_other_zones:
        if oz.layer != zlayer or not c_set:
            continue
        for c_other, c_cur in _exact_fill_overlap_pairs(ofm, fm, zone_a=oz, zone_b=zone, pcb_data=pcb_data):
            if c_other in c_set and c_cur > 0:
                return True
    return False


def has_unanchored_mode0_zone(
    pcb_data,
    net_names=None,
    *,
    scoped_net_layers: Optional[Dict[str, Set[str]]] = None,
    net_clearances: Optional[Dict[int, float]] = None,
    hole_clearance: Optional[float] = None,
) -> Set[str]:
    """Return the set of net names in scope that have at least one unanchored
    or ungradable `island_removal_mode == 0` poured zone (Codex P2-H1, P2-M1)."""
    from kicad_parser import pour_zones
    from obstacle_map import resolve_hole_clearance
    from plane_fill_model import kicad_fill_hole_clearance
    from plane_fragility import _load_zone_connection_maps

    pours = pour_zones(getattr(pcb_data, 'zones', None))
    if not pours:
        return set()
    bi = getattr(pcb_data, 'board_info', None)
    cu_layers = list(getattr(bi, 'copper_layers', None) or ('F.Cu', 'B.Cu'))
    cu_set = set(cu_layers)
    nets_map = getattr(pcb_data, 'nets', None) or {}
    wanted = set(net_names) if net_names is not None else None
    # Codex P58-H4 & P58-M1: resolve effective DRU/project rules and install
    # scoped fill-model overrides (including zone-specific hole_clearance and
    # edge_clearance) so pre-gate agrees with `anchor_unanchored_plane_zones`!
    from plane_fill_model import (
        _CACHE_ATTR as _HU_CACHE_ATTR,
        _NC_ATTR as _HU_NC_ATTR,
        _PAIR_NC_ATTR as _HU_PNC_ATTR,
        _VIA_NC_ATTR as _HU_VNC_ATTR,
        _TRK_NC_ATTR as _HU_TNC_ATTR,
        _PAD_NC_ATTR as _HU_PADNC_ATTR,
        _ZONE_NC_ATTR as _HU_ZNC_ATTR,
        _PAD_OBJ_NC_ATTR as _HU_PADOBJ_ATTR,
        _VIA_OBJ_NC_ATTR as _HU_VIAOBJ_ATTR,
        _HOLE_OBJ_NC_ATTR as _HU_HOLEOBJ_ATTR,
        _ZONE_EDGE_ATTR as _HU_ZEDGE_ATTR,
        set_board_net_clearances as _hu_set_nc,
    )
    _in_scope_mode0 = []
    for _zm in pours:
        _zn0 = getattr(_zm, 'net_id', None) or 0
        _zl0 = getattr(_zm, 'layer', None)
        if _zn0 <= 0 or _zl0 not in cu_set:
            continue
        if (getattr(_zm, 'island_removal_mode', 0) or 0) != 0:
            continue
        if not getattr(_zm, 'polygon', None) or len(_zm.polygon) < 3:
            continue
        _zname0 = getattr(nets_map.get(_zn0), 'name', None) or getattr(_zm, 'net_name', '')
        if wanted is not None and _zname0 not in wanted:
            continue
        if scoped_net_layers is not None and _zl0 not in scoped_net_layers.get(_zname0, ()):
            continue
        _in_scope_mode0.append((_zm, _zn0, _zl0, _zname0))
    if not _in_scope_mode0:
        return set()

    # Codex P59-M1, P59-M2, P59-M3, P59-L1:
    # 1. Save & restore board-level rule tables / generation counters around the
    #    entire pre-gate so querying never weakens caller-owned tables (P59-M3).
    # 2. Load & pin the destination project snapshot across the entire fill &
    #    connectivity check so aliases preserve physical project rules (P59-M1).
    # 3. Fail closed (return all in-scope mode-0 net names) if snapshot loading
    #    or effective config resolution fails (P59-M2).
    # 4. Always clear stale scoped fill overrides when newly resolved maps are
    #    empty and restore exact pre-existing attributes in finally (P59-L1).
    _all_in_scope_names = {_zname0 for _, _, _, _zname0 in _in_scope_mode0}
    _hu_rule_attrs = (
        '_net_keepouts', '_net_keepouts_gen',
        '_wave86_caller_net_keepouts', '_wave86_owned_nk_obj', '_wave86_owned_nk_gen',
        '_pairwise_clearances', '_pairwise_clearances_gen',
        '_wave86_caller_pairwise_clearances', '_wave86_owned_pw_obj', '_wave86_owned_pw_gen',
    )
    _hu_saved_rule_attrs = [
        (_ra, hasattr(pcb_data, _ra), getattr(pcb_data, _ra, None) if hasattr(pcb_data, _ra) else None)
        for _ra in _hu_rule_attrs
    ]
    _hu_had_nc = hasattr(pcb_data, _HU_NC_ATTR)
    _hu_prev_nc = dict(getattr(pcb_data, _HU_NC_ATTR, None) or {}) if _hu_had_nc else None
    _hu_scoped_attr_names = (
        _HU_PNC_ATTR, _HU_VNC_ATTR, _HU_TNC_ATTR, _HU_PADNC_ATTR, _HU_ZNC_ATTR,
        _HU_PADOBJ_ATTR, _HU_VIAOBJ_ATTR, _HU_HOLEOBJ_ATTR, _HU_ZEDGE_ATTR,
    )
    _hu_saved_attrs = [
        (_an, hasattr(pcb_data, _an), getattr(pcb_data, _an, None) if hasattr(pcb_data, _an) else None)
        for _an in _hu_scoped_attr_names
    ]
    _hu_installed_typed = False
    _hu_did_set_nc = False
    try:
        _hu_snap_hint = getattr(pcb_data, 'source_path', '') or ''
        _hu_snap = None
        if _hu_snap_hint:
            try:
                from kicad_dru import load_destination_project_snapshot as _hu_load_snap
                _hu_snap, _hu_snap_inv = _hu_load_snap(pcb_data, _hu_snap_hint)
            except Exception:
                return set(_all_in_scope_names)
            if _hu_snap_inv or _hu_snap is None:
                return set(_all_in_scope_names)

        from kicad_dru import pin_project_snapshot as _hu_pin_snap
        with _hu_pin_snap(pcb_data, _hu_snap):
            try:
                _hu_eff = _resolve_anchor_config(
                    pcb_data,
                    net_clearances=net_clearances,
                    hole_clearance=hole_clearance,
                )
            except Exception:
                return set(_all_in_scope_names)
            if _hu_eff is None:
                return set(_all_in_scope_names)

            _hu_cfg = _hu_eff['config']
            nc_map = dict(_hu_eff['nc_map'])
            eff_hc = float(_hu_eff['eff_hc'])

            # Codex P62-L1: catch any zone-rule resolution or fill-model exception
            # and return conservative ungradable-net scope rather than propagating!
            try:
                if nc_map:
                    _hu_did_set_nc = True
                    _hu_set_nc(pcb_data, nc_map)
                _hu_rules = getattr(_hu_cfg, 'rules', None) if _hu_cfg is not None else None
                _hu_rlist = list(getattr(_hu_rules, 'rules', None) or ()) if _hu_rules is not None else []
                _hu_has_conc = bool(getattr(_hu_cfg, '_wave86_concrete_item_rules', False) and _hu_rules is not None) if _hu_cfg is not None else False
                _hu_has_hc = any('hole_clearance' in getattr(r, 'constraints', {}) for r in _hu_rlist)
                _hu_has_edge = any('edge_clearance' in getattr(r, 'constraints', {}) for r in _hu_rlist)
                _hu_lclrs = getattr(_hu_cfg, 'layer_clearances', None) or {} if _hu_cfg is not None else {}
                _hu_tcmp = getattr(_hu_cfg, '_wave86_coupled_typed', None) or {} if _hu_cfg is not None else {}

                _hz_pair, _hz_via, _hz_trk, _hz_pad, _hz_zone = {}, {}, {}, {}, {}
                _hz_pad_obj, _hz_via_obj, _hz_hole_obj, _hz_edge = {}, {}, {}, {}
                if (getattr(pcb_data, '_pairwise_clearances', None)
                        or _hu_tcmp or _hu_has_conc or _hu_has_hc or _hu_has_edge or _hu_lclrs):
                    from pairwise_clearances import pair_min_clearance as _hu_pw_min
                    _hu_all_nids = [0] + [nid for nid in nets_map.keys() if nid]
                    _hu_seen_zk = set()
                    def _hu_rule_min(_kind, _ia, _ib, _lyr):
                        _rr = _hu_rules.resolve(_kind, _ia, _ib, _lyr)
                        _mv = _declared_rule_min(_rr)
                        return float(_mv) if _mv is not None and _mv > 0.0 else 0.0
                    def _hu_conc_clr(_ia, _ib, _lyr):
                        _rr = _hu_rules.resolve('clearance', _ia, _ib, _lyr)
                        if _rr is not None and getattr(_rr, 'min_rule', None) is not None and _rr.kicad_min is not None:
                            return float(_rr.kicad_min)
                        return 0.0
                    for _zt in pours:
                        _zn = getattr(_zt, 'net_id', None) or 0
                        _zl = getattr(_zt, 'layer', None)
                        if _zn <= 0 or not _zl:
                            continue
                        _zk = (_zn, _zl)
                        if _zk in _hu_seen_zk:
                            continue
                        _hu_seen_zk.add(_zk)
                        _iz = _hu_rules.item_for_net(_zn, 'zone', _zl) if (_hu_has_conc or _hu_has_hc or _hu_has_edge) else None
                        if _hu_has_edge and _iz is not None:
                            _ze = _hu_rule_min('edge_clearance', _iz, None, _zl)
                            if _ze > 0.0:
                                _hz_edge[_zk] = _ze
                        _lfl = float(_hu_lclrs.get(_zl, 0.0) or 0.0)
                        for _onid in _hu_all_nids:
                            if _onid == _zn:
                                continue
                            _bon = float(nc_map.get(_onid, 0.0))
                            _cv = max(_lfl, _hu_pw_min(pcb_data, _onid, _zn, layer=_zl, type_a='via', type_b='zone'))
                            _ct = max(_lfl, _hu_pw_min(pcb_data, _onid, _zn, layer=_zl, type_a='track', type_b='zone'))
                            _cp = max(_lfl, _hu_pw_min(pcb_data, _onid, _zn, layer=_zl, type_a='pad', type_b='zone'))
                            _cz = max(_lfl, _hu_pw_min(pcb_data, _onid, _zn, layer=_zl, type_a='zone', type_b='zone'))
                            _cpe = _hu_tcmp.get((_onid, _zn)) if _hu_tcmp else None
                            if _cpe:
                                for _ck, _ref in (('via_zone', 0), ('track_zone', 1), ('pad_zone', 2), ('zone_zone', 3)):
                                    _v = (_cpe.get(_ck) or {}).get(_zl)
                                    if _v is not None:
                                        _fv = float(_v)
                                        if _ref == 0 and _fv > _cv: _cv = _fv
                                        elif _ref == 1 and _fv > _ct: _ct = _fv
                                        elif _ref == 2 and _fv > _cp: _cp = _fv
                                        elif _ref == 3 and _fv > _cz: _cz = _fv
                            if _hu_has_conc and _iz is not None:
                                _cz = max(_cz, _hu_conc_clr(_hu_rules.item_for_net(_onid, 'zone', _zl), _iz, _zl))
                                _ct = max(_ct, _hu_conc_clr(_hu_rules.item_for_net(_onid, 'track', _zl), _iz, _zl))
                                for _op_z in (pcb_data.pads_by_net.get(_onid, ()) or ()):
                                    _cpr = _hu_conc_clr(_hu_rules.item_for_pad(_op_z, _zl), _iz, _zl)
                                    if _cpr > max(_bon, _cp) + 1e-9:
                                        _hz_pad_obj.setdefault(_zk, {})[id(_op_z)] = _cpr
                                for _ov_z in (getattr(pcb_data, 'vias', None) or ()):
                                    if (getattr(_ov_z, 'net_id', 0) or 0) == _onid:
                                        _cvr = _hu_conc_clr(_hu_rules.item_for_via(_ov_z, cu_layers), _iz, _zl)
                                        if _cvr > max(_bon, _cv) + 1e-9:
                                            _hz_via_obj.setdefault(_zk, {})[id(_ov_z)] = _cvr
                            if _hu_has_hc and _iz is not None:
                                for _op_z in (pcb_data.pads_by_net.get(_onid, ()) or ()):
                                    if (getattr(_op_z, 'drill', 0.0) or 0.0) > 0.0:
                                        _hpr = _hu_rule_min('hole_clearance', _iz, _hu_rules.item_for_pad(_op_z, _zl), _zl)
                                        if _hpr > eff_hc + 1e-9:
                                            _hz_hole_obj.setdefault(_zk, {})[id(_op_z)] = _hpr
                                for _ov_z in (getattr(pcb_data, 'vias', None) or ()):
                                    if (getattr(_ov_z, 'net_id', 0) or 0) == _onid and (getattr(_ov_z, 'drill', 0.0) or 0.0) > 0.0:
                                        _hvr = _hu_rule_min('hole_clearance', _iz, _hu_rules.item_for_via(_ov_z, cu_layers), _zl)
                                        if _hvr > eff_hc + 1e-9:
                                            _hz_hole_obj.setdefault(_zk, {})[id(_ov_z)] = _hvr
                            _cc = min(_cv, _ct, _cp, _cz)
                            if _cc > _bon + 1e-9:
                                _hz_pair.setdefault(_zk, {})[_onid] = _cc
                            _fl = max(_bon, _cc)
                            if _cv > _fl + 1e-9: _hz_via.setdefault(_zk, {})[_onid] = _cv
                            if _ct > _fl + 1e-9: _hz_trk.setdefault(_zk, {})[_onid] = _ct
                            if _cp > _fl + 1e-9: _hz_pad.setdefault(_zk, {})[_onid] = _cp
                            if _cz > _fl + 1e-9: _hz_zone.setdefault(_zk, {})[_onid] = _cz

                for _an, _av in (
                    (_HU_PNC_ATTR, _hz_pair), (_HU_VNC_ATTR, _hz_via),
                    (_HU_TNC_ATTR, _hz_trk), (_HU_PADNC_ATTR, _hz_pad),
                    (_HU_ZNC_ATTR, _hz_zone), (_HU_PADOBJ_ATTR, _hz_pad_obj),
                    (_HU_VIAOBJ_ATTR, _hz_via_obj), (_HU_HOLEOBJ_ATTR, _hz_hole_obj),
                    (_HU_ZEDGE_ATTR, _hz_edge),
                ):
                    if _av:
                        setattr(pcb_data, _an, _av)
                        _hu_installed_typed = True
                    elif hasattr(pcb_data, _an):
                        delattr(pcb_data, _an)
                        _hu_installed_typed = True
                if _hu_installed_typed and hasattr(pcb_data, _HU_CACHE_ATTR):
                    setattr(pcb_data, _HU_CACHE_ATTR, {})

                fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ = _load_zone_connection_maps(pcb_data)
                zone_models_cache: dict = {}
                unanchored: Set[str] = set()
                for z, znet, zlayer, zname in _in_scope_mode0:
                    if zname in unanchored:
                        continue
                    fm = _get_cached_zone_model(pcb_data, z, nc_map, eff_hc, zone_models_cache)
                    if fm is None or not getattr(fm, 'ok', False):
                        unanchored.add(zname)
                        continue
                    if not (fm.labels > 0).any():
                        continue
                    cp, cv, cs, coz = _pad_connected_copper_graph(
                        pcb_data, znet, cu_layers, exclude_zone=z,
                        nc_map=nc_map, hole_clearance=eff_hc, zone_models_cache=zone_models_cache,
                        fp_modes=fp_modes, pad_modes_occ=pad_modes_occ,
                        pad_modes_uuid=pad_modes_uuid, pad_occ=pad_occ,
                    )
                    if not cp:
                        unanchored.add(zname)
                        continue
                    if not _zone_has_pad_connected_anchor(
                        pcb_data, z, fm, cp, cv, cs, coz, cu_layers,
                        fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ,
                        nc_map=nc_map, hole_clearance=eff_hc,
                    ):
                        unanchored.add(zname)
                return unanchored
            except Exception:
                return set(_all_in_scope_names)
    finally:
        for _ra, _rh, _rv in _hu_saved_rule_attrs:
            try:
                if _rh:
                    setattr(pcb_data, _ra, _rv)
                elif hasattr(pcb_data, _ra):
                    delattr(pcb_data, _ra)
            except Exception:
                pass
        for _an, _ht, _pv in _hu_saved_attrs:
            try:
                if _ht:
                    setattr(pcb_data, _an, _pv)
                elif hasattr(pcb_data, _an):
                    delattr(pcb_data, _an)
            except Exception:
                pass
        if _hu_installed_typed:
            try:
                if hasattr(pcb_data, _HU_CACHE_ATTR):
                    setattr(pcb_data, _HU_CACHE_ATTR, {})
            except Exception:
                pass
        if _hu_did_set_nc:
            try:
                if _hu_had_nc:
                    _hu_set_nc(pcb_data, _hu_prev_nc)
                elif hasattr(pcb_data, _HU_NC_ATTR):
                    delattr(pcb_data, _HU_NC_ATTR)
            except Exception:
                pass

def _partition_regressed(before_res: dict, after_res: dict) -> bool:
    """Return True iff `after_res` splits any pad pair that was connected in
    `before_res` or increases `num_components` (Codex H-B)."""
    b_nc = int(before_res.get('num_components', 0) or 0)
    a_nc = int(after_res.get('num_components', 0) or 0)
    if a_nc > b_nc:
        return True
    b_pc = before_res.get('pad_components') or {}
    a_pc = after_res.get('pad_components') or {}
    if b_pc and a_pc:
        groups: Dict[object, list] = {}
        for pk, comp in b_pc.items():
            groups.setdefault(comp, []).append(pk)
        for pks in groups.values():
            if len(pks) < 2:
                continue
            first_a = a_pc.get(pks[0])
            for pk in pks[1:]:
                if a_pc.get(pk) != first_a:
                    return True
    elif bool(before_res.get('connected')) and not bool(after_res.get('connected')):
        return True
    return False


def anchor_unanchored_plane_zones(
    pcb_data,
    net_names=None,
    *,
    scoped_net_layers: Optional[Dict[str, Set[str]]] = None,
    config=None,
    clearance: Optional[float] = None,
    track_width: Optional[float] = None,
    min_track_width: Optional[float] = None,
    via_size: Optional[float] = None,
    via_drill: Optional[float] = None,
    net_clearances: Optional[Dict[int, float]] = None,
    layer_clearances: Optional[Dict[str, float]] = None,
    track_clearances: Optional[Dict[int, float]] = None,
    layer_costs: Optional[List[float]] = None,
    routing_layers: Optional[List[str]] = None,
    power_nets: Optional[List[str]] = None,
    power_nets_widths: Optional[List[float]] = None,
    hole_clearance: Optional[float] = None,
    hole_to_hole_clearance: Optional[float] = None,
    board_edge_clearance: Optional[float] = None,
    same_net_pad_clearance: Optional[float] = None,
    strict_sizes: bool = False,
    project_from: Optional[str] = None,
    keepout_enabled: Optional[bool] = None,
    keepout_layer: Optional[str] = None,
    preserve_board_mins: bool = False,
    commit_narrowing_ledger: bool = True,
) -> Dict[str, list]:
    """Pin ONE immutable destination `.kicad_pro` snapshot across the entire
    anchoring invocation so config resolution, ZoneFillModel, hole clearance,
    and edge rules all observe the exact same project bytes (Codex P41-H1, P41-M4)."""
    # Codex P52-L1: validate caller net_clearances consistently BEFORE the
    # pour-less fast-return so invalid maps fail closed identically regardless
    # of whether net_clearances_by_name was supplied!
    if net_clearances is not None:
        from kicad_dru import _parse_nc_map_safe as _early_parse_nc_w
        _, _early_nc_bad_w = _early_parse_nc_w(net_clearances)
        if _early_nc_bad_w:
            return {
                'vias': [], 'segments': [],
                'anchored_zones': [], 'unresolved_zones': [],
                'ungradable_zones': [{'reason': 'invalid_config'}],
            }
    # Codex P63-L1 & P64-L2: validate same_net_pad_clearance (explicit arg OR
    # config attribute) BEFORE the pour-less fast return so invalid negative
    # values fail closed identically on all boards!
    _snpc_early_val = (
        same_net_pad_clearance if same_net_pad_clearance is not None
        else (getattr(config, 'same_net_pad_clearance', None) if config is not None else None)
    )
    if _snpc_early_val is not None:
        _snpc_bad_early = isinstance(_snpc_early_val, bool)
        if not _snpc_bad_early:
            try:
                _snpc_ev = float(_snpc_early_val)
                if not math.isfinite(_snpc_ev) or (_snpc_ev < 0.0 and abs(_snpc_ev + 1.0) > 1e-9):
                    _snpc_bad_early = True
            except (TypeError, ValueError, OverflowError):
                _snpc_bad_early = True
        if _snpc_bad_early:
            return {
                'vias': [], 'segments': [],
                'anchored_zones': [], 'unresolved_zones': [],
                'ungradable_zones': [{'reason': 'invalid_config'}],
            }
    from kicad_parser import pour_zones as _pz_anch_w
    if not _pz_anch_w(getattr(pcb_data, 'zones', None)):
        # Codex P69-L1: validate persisted/live authoritative routing records
        # even on pour-less boards so direct/standalone anchoring and file
        # repair fail closed consistently on malformed fab_floor_origin or
        # same_net_pad_clearance!
        try:
            import tool_records as _tr_pl_chk
            _pl_src = project_from or (getattr(pcb_data, 'source_path', '') if pcb_data is not None else '') or ''
            _pl_ns = _tr_pl_chk.resolve_authoritative_namespace(pcb_data=pcb_data, pcb_path=_pl_src)
            if not _tr_pl_chk.validate_authoritative_namespace(_pl_ns):
                return {
                    'vias': [], 'segments': [],
                    'anchored_zones': [], 'unresolved_zones': [],
                    'ungradable_zones': [{'reason': 'invalid_config'}],
                }
        except Exception:
            return {
                'vias': [], 'segments': [],
                'anchored_zones': [], 'unresolved_zones': [],
                'ungradable_zones': [{'reason': 'invalid_config'}],
            }
        return {
            'vias': [], 'segments': [],
            'anchored_zones': [], 'unresolved_zones': [], 'ungradable_zones': [],
        }
    _snap_hint_w = project_from or (getattr(pcb_data, 'source_path', '') if pcb_data is not None else '') or ''
    _snap_w = None
    if _snap_hint_w and pcb_data is not None:
        try:
            from kicad_dru import load_destination_project_snapshot as _load_snap_a
            _snap_w, _snap_inv_w = _load_snap_a(pcb_data, _snap_hint_w)
        except Exception:
            return {
                'vias': [], 'segments': [],
                'anchored_zones': [], 'unresolved_zones': [],
                'ungradable_zones': [{'reason': 'invalid_config'}],
            }
        if _snap_inv_w or _snap_w is None:
            return {
                'vias': [], 'segments': [],
                'anchored_zones': [], 'unresolved_zones': [],
                'ungradable_zones': [{'reason': 'invalid_config'}],
            }
    from kicad_dru import pin_project_snapshot as _pin_snap_a
    with _pin_snap_a(pcb_data, _snap_w):
        return _anchor_unanchored_plane_zones_impl(
            pcb_data,
            net_names=net_names,
            scoped_net_layers=scoped_net_layers,
            config=config,
            clearance=clearance,
            track_width=track_width,
            min_track_width=min_track_width,
            via_size=via_size,
            via_drill=via_drill,
            net_clearances=net_clearances,
            layer_clearances=layer_clearances,
            track_clearances=track_clearances,
            layer_costs=layer_costs,
            routing_layers=routing_layers,
            power_nets=power_nets,
            power_nets_widths=power_nets_widths,
            hole_clearance=hole_clearance,
            hole_to_hole_clearance=hole_to_hole_clearance,
            board_edge_clearance=board_edge_clearance,
            same_net_pad_clearance=same_net_pad_clearance,
            strict_sizes=strict_sizes,
            project_from=project_from,
            keepout_enabled=keepout_enabled,
            keepout_layer=keepout_layer,
            preserve_board_mins=preserve_board_mins,
            commit_narrowing_ledger=commit_narrowing_ledger,
        )


def _anchor_unanchored_plane_zones_impl(
    pcb_data,
    net_names=None,
    *,
    scoped_net_layers: Optional[Dict[str, Set[str]]] = None,
    config=None,
    clearance: Optional[float] = None,
    track_width: Optional[float] = None,
    min_track_width: Optional[float] = None,
    via_size: Optional[float] = None,
    via_drill: Optional[float] = None,
    net_clearances: Optional[Dict[int, float]] = None,
    layer_clearances: Optional[Dict[str, float]] = None,
    track_clearances: Optional[Dict[int, float]] = None,
    layer_costs: Optional[List[float]] = None,
    routing_layers: Optional[List[str]] = None,
    power_nets: Optional[List[str]] = None,
    power_nets_widths: Optional[List[float]] = None,
    hole_clearance: Optional[float] = None,
    hole_to_hole_clearance: Optional[float] = None,
    board_edge_clearance: Optional[float] = None,
    same_net_pad_clearance: Optional[float] = None,
    strict_sizes: bool = False,
    project_from: Optional[str] = None,
    keepout_enabled: Optional[bool] = None,
    keepout_layer: Optional[str] = None,
    preserve_board_mins: bool = False,
    commit_narrowing_ledger: bool = True,
) -> Dict[str, list]:
    """Anchor any `island_removal_mode == 0` poured zone in scope whose
    surviving fill has ZERO pad-connected anchors (GitHub #59; hardened against
    all Codex Pass-1 & Pass-2 audit findings).

    Returns `{
        'vias': [...],
        'segments': [...],
        'anchored_zones': [...],
        'unresolved_zones': [...],
        'ungradable_zones': [...],
    }`."""
    from kicad_parser import Segment, Via, pour_zones, pad_is_plated_through, pad_drill_capsule
    from net_queries import expand_pad_layers
    from geometry_utils import (
        via_on_layer, via_copper_layers, point_to_segment_distance, segment_to_segment_distance,
    )
    from plane_fill_model import (
        set_board_net_clearances, get_zone_model, _npth_flashes,
        _NC_ATTR as _PFM_NC_ATTR, _CACHE_ATTR as _PFM_CACHE_ATTR,
    )
    from pcb_modification import _make_exact_segment_clearance_checker, _pad_copper_bbox
    from clearance_core import effective_pair_clearance
    from mask_artwork import routing_keepouts as _get_routing_keepouts
    from check_drc import (
        point_to_pad_distance, npth_slot_capsules, segment_to_npth_slots_distance,
        board_edge_geometry, _point_on_board,
    )
    from check_connected import check_net_connectivity
    from plane_fragility import (
        find_starved_foreign_thermals_by_route,
        _load_zone_connection_maps,
        _poly_boundary_dist,
    )
    from paste_apertures import via_paste_penetration, build_paste_apertures
    from net_keepouts import via_violates_net_keepouts, binds as _nk_binds
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    from obstacle_map import point_in_polygon

    out = {
        'vias': [], 'segments': [],
        'anchored_zones': [], 'unresolved_zones': [], 'ungradable_zones': [],
    }
    pours = pour_zones(getattr(pcb_data, 'zones', None))
    if not pours:
        return out

    rctx = _resolve_anchor_config(
        pcb_data,
        config=config,
        clearance=clearance,
        track_width=track_width,
        min_track_width=min_track_width,
        via_size=via_size,
        via_drill=via_drill,
        net_clearances=net_clearances,
        layer_clearances=layer_clearances,
        track_clearances=track_clearances,
        layer_costs=layer_costs,
        routing_layers=routing_layers,
        power_nets=power_nets,
        power_nets_widths=power_nets_widths,
        hole_clearance=hole_clearance,
        hole_to_hole_clearance=hole_to_hole_clearance,
        board_edge_clearance=board_edge_clearance,
        same_net_pad_clearance=same_net_pad_clearance,
        strict_sizes=strict_sizes,
        project_from=project_from,
        keepout_enabled=keepout_enabled,
        keepout_layer=keepout_layer,
        routed_net_ids=({p.net_id for p in pours} or None),
    )
    if rctx is None:
        out['ungradable_zones'].append({'reason': 'invalid_config'})
        return out

    eff_cfg = rctx['config']
    cu_layers = rctx['board_cu']
    cu_set = set(cu_layers)
    routable_cu = [l for l in eff_cfg.routable_layers() if l in cu_set]
    routable_set = set(routable_cu)
    via_layers = [cu_layers[0], cu_layers[-1]] if len(cu_layers) >= 2 else list(cu_layers)
    eff_clr = rctx['eff_clr']
    eff_min_w = rctx['eff_min_w']
    eff_vsize = rctx['eff_vsize']
    eff_vdrill = rctx['eff_vdrill']
    eff_h2h = rctx['eff_h2h']
    eff_edge = rctx['eff_edge']
    eff_hc = rctx['eff_hc']
    eff_snpc = rctx['eff_snpc']
    nc_map = rctx['nc_map']
    strict_sz = rctx['strict_sizes']
    tracks_allowed_by_size = rctx['tracks_allowed_by_size']

    wanted = set(net_names) if net_names is not None else None
    nets_map = getattr(pcb_data, 'nets', None) or {}
    name_to_id = {getattr(n, 'name', ''): nid for nid, n in nets_map.items()}

    cand_zones = []
    for z in pours:
        znet = getattr(z, 'net_id', None) or 0
        zlayer = getattr(z, 'layer', None)
        if znet <= 0 or zlayer not in cu_set:
            continue
        if (getattr(z, 'island_removal_mode', 0) or 0) != 0:
            continue
        poly = getattr(z, 'polygon', None)
        if not poly or len(poly) < 3:
            continue
        zname = getattr(nets_map.get(znet), 'name', None) or getattr(z, 'net_name', '')
        if wanted is not None and zname not in wanted:
            continue
        if scoped_net_layers is not None and zlayer not in scoped_net_layers.get(zname, ()):
            continue
        cand_zones.append((znet, zname, z))
    if not cand_zones:
        return out

    # Codex P2-M6, P23-H4/H5, P24-H3/H5/M2: enter restoration-protected `try:`
    # BEFORE the first board mutation, resolve ALL FOUR zone-scoped item-type
    # channels independently (`via`, `track`, `pad`, `zone`, plus per-pad
    # `_PAD_OBJ_NC_ATTR` for concrete item-instance rules), and convert any
    # policy-construction error into structured `ungradable_zones`!
    from plane_fill_model import (
        _PAIR_NC_ATTR as _PFM_PNC_ATTR_TOP,
        _VIA_NC_ATTR as _PFM_VNC_ATTR_TOP,
        _TRK_NC_ATTR as _PFM_TNC_ATTR_TOP,
        _PAD_NC_ATTR as _PFM_PADNC_ATTR_TOP,
        _ZONE_NC_ATTR as _PFM_ZNC_ATTR_TOP,
        _PAD_OBJ_NC_ATTR as _PFM_PADOBJ_ATTR_TOP,
        _VIA_OBJ_NC_ATTR as _PFM_VIAOBJ_ATTR_TOP,
        _HOLE_OBJ_NC_ATTR as _PFM_HOLEOBJ_ATTR_TOP,
        _ZONE_EDGE_ATTR as _PFM_ZEDGE_ATTR_TOP,
    )
    _had_pfm_nc = hasattr(pcb_data, _PFM_NC_ATTR)
    _prev_pfm_nc = dict(getattr(pcb_data, _PFM_NC_ATTR, None) or {}) if _had_pfm_nc else None
    _did_set_pfm_nc = False
    _saved_typed_pfm_attrs = []
    _installed_any_typed_pfm = False
    orig_n_segs = len(pcb_data.segments)
    orig_n_vias = len(pcb_data.vias)
    committed_ok = False

    try:
        _rules_live = getattr(eff_cfg, 'rules', None)
        _has_concrete_rules = bool(getattr(eff_cfg, '_wave86_concrete_item_rules', False) and _rules_live is not None)
        _max_concrete_clr = float(getattr(eff_cfg, '_wave86_max_concrete_clr', 0.0) or 0.0) if _has_concrete_rules else 0.0
        _live_rules_list = list(getattr(_rules_live, 'rules', None) or ()) if _rules_live is not None else []
        _has_disallow_rules = any('disallow' in getattr(r, 'constraints', {}) for r in _live_rules_list)
        _has_via_count_rules = any('via_count' in getattr(r, 'constraints', {}) for r in _live_rules_list)
        _has_hc_rules = any('hole_clearance' in getattr(r, 'constraints', {}) for r in _live_rules_list)
        _has_h2h_rules = any('hole_to_hole' in getattr(r, 'constraints', {}) for r in _live_rules_list)
        _has_edge_rules = any('edge_clearance' in getattr(r, 'constraints', {}) for r in _live_rules_list)
        _max_rule_hc = max(
            [0.0] + [
                float(r.constraints['hole_clearance'].get('min', 0.0) or 0.0)
                for r in _live_rules_list
                if 'hole_clearance' in getattr(r, 'constraints', {})
                and isinstance(r.constraints['hole_clearance'].get('min'), (int, float))
            ]
        )
        _max_rule_h2h = max(
            [0.0] + [
                float(r.constraints['hole_to_hole'].get('min', 0.0) or 0.0)
                for r in _live_rules_list
                if 'hole_to_hole' in getattr(r, 'constraints', {})
                and isinstance(r.constraints['hole_to_hole'].get('min'), (int, float))
            ]
        )
        def _rule_min_of(_kind: str, _ia, _ib, _lyr) -> float:
            if _rules_live is None:
                return 0.0
            # Codex P53-M1: NEVER swallow resolver exceptions as 0.0; let failures
            # propagate so the zone fails closed as ungradable instead of dropping
            # a mandatory DRU constraint!
            _res_k = _rules_live.resolve(_kind, _ia, _ib, _lyr)
            _mv_k = _declared_rule_min(_res_k)
            return float(_mv_k) if _mv_k is not None and _mv_k > 0.0 else 0.0

        def _concrete_rule_clr(_ia, _ib, _lyr):
            if _rules_live is None:
                return 0.0
            _res_c = _rules_live.resolve('clearance', _ia, _ib, _lyr)
            if _res_c is not None and getattr(_res_c, 'min_rule', None) is not None and _res_c.kicad_min is not None:
                return float(_res_c.kicad_min)
            return 0.0

        _seen_zk_top: Set[Tuple[int, str]] = set()
        _board_z_pair: Dict[Tuple[int, str], Dict[int, float]] = {}
        _board_z_via: Dict[Tuple[int, str], Dict[int, float]] = {}
        _board_z_trk: Dict[Tuple[int, str], Dict[int, float]] = {}
        _board_z_pad: Dict[Tuple[int, str], Dict[int, float]] = {}
        _board_z_zone: Dict[Tuple[int, str], Dict[int, float]] = {}
        _board_z_pad_obj: Dict[Tuple[int, str], Dict[int, float]] = {}
        _board_z_via_obj: Dict[Tuple[int, str], Dict[int, float]] = {}
        _board_z_hole_obj: Dict[Tuple[int, str], Dict[int, float]] = {}
        _board_z_edge: Dict[Tuple[int, str], float] = {}
        try:
            # Codex P25-M2: mark restoration responsibility BEFORE calling setter
            # and keep setter inside policy-error handler so failures never escape
            # or leave `_plane_fill_net_clearances` mutated!
            if nc_map:
                _did_set_pfm_nc = True
                set_board_net_clearances(pcb_data, nc_map)

            from pairwise_clearances import pair_min_clearance as _pw_zone_min_top
            _typed_cp_map_top = getattr(eff_cfg, '_wave86_coupled_typed', None) or {}
            _lclrs_top = getattr(eff_cfg, 'layer_clearances', None) or {}
            # Codex P26-H4: include net 0 (unassigned pads/vias/tracks) alongside named nets!
            _all_board_nids_top = [0] + [nid for nid in nets_map.keys() if nid]
            if (getattr(pcb_data, '_pairwise_clearances', None)
                    or _typed_cp_map_top or _has_concrete_rules or _has_hc_rules or _has_edge_rules or _lclrs_top):
                for _zt in pours:
                    _zn = getattr(_zt, 'net_id', None) or 0
                    _zl = getattr(_zt, 'layer', None)
                    if _zn <= 0 or not _zl:
                        continue
                    _zk = (_zn, _zl)
                    if _zk in _seen_zk_top:
                        continue
                    _seen_zk_top.add(_zk)
                    _iz_top = _rules_live.item_for_net(_zn, 'zone', _zl) if (_has_concrete_rules or _has_hc_rules or _has_edge_rules) else None
                    # Codex P58-M1: propagate zone-specific DRU edge_clearance into ZoneFillModel!
                    if _has_edge_rules and _iz_top is not None:
                        _ze_r = _rule_min_of('edge_clearance', _iz_top, None, _zl)
                        if _ze_r > 0.0:
                            _board_z_edge[_zk] = _ze_r
                    # Codex P26-H1: incorporate layer-only clearance floors into ALL pours!
                    _lyr_fl_top = float(_lclrs_top.get(_zl, 0.0) or 0.0)
                    for _onid in _all_board_nids_top:
                        if _onid == _zn:
                            continue
                        _base_on = float(nc_map.get(_onid, 0.0))
                        _cv = max(_lyr_fl_top, _pw_zone_min_top(pcb_data, _onid, _zn, layer=_zl, type_a='via', type_b='zone'))
                        _ct = max(_lyr_fl_top, _pw_zone_min_top(pcb_data, _onid, _zn, layer=_zl, type_a='track', type_b='zone'))
                        _cp = max(_lyr_fl_top, _pw_zone_min_top(pcb_data, _onid, _zn, layer=_zl, type_a='pad', type_b='zone'))
                        _cz = max(_lyr_fl_top, _pw_zone_min_top(pcb_data, _onid, _zn, layer=_zl, type_a='zone', type_b='zone'))
                        _cpe = _typed_cp_map_top.get((_onid, _zn)) if _typed_cp_map_top else None
                        if _cpe:
                            _vz_c = (_cpe.get('via_zone') or {}).get(_zl)
                            if _vz_c is not None and float(_vz_c) > _cv:
                                _cv = float(_vz_c)
                            _tz_c = (_cpe.get('track_zone') or {}).get(_zl)
                            if _tz_c is not None and float(_tz_c) > _ct:
                                _ct = float(_tz_c)
                            _pz_c = (_cpe.get('pad_zone') or {}).get(_zl)
                            if _pz_c is not None and float(_pz_c) > _cp:
                                _cp = float(_pz_c)
                            _zz_c = (_cpe.get('zone_zone') or {}).get(_zl)
                            if _zz_c is not None and float(_zz_c) > _cz:
                                _cz = float(_zz_c)
                        if _has_concrete_rules and _iz_top is not None:
                            _cz_r = _concrete_rule_clr(_rules_live.item_for_net(_onid, 'zone', _zl), _iz_top, _zl)
                            if _cz_r > _cz:
                                _cz = _cz_r
                            _ct_r = _concrete_rule_clr(_rules_live.item_for_net(_onid, 'track', _zl), _iz_top, _zl)
                            if _ct_r > _ct:
                                _ct = _ct_r
                            for _op_z in (pcb_data.pads_by_net.get(_onid, ()) or ()):
                                _cp_r = _concrete_rule_clr(_rules_live.item_for_pad(_op_z, _zl), _iz_top, _zl)
                                if _cp_r > max(_base_on, _cp) + 1e-9:
                                    _board_z_pad_obj.setdefault(_zk, {})[id(_op_z)] = _cp_r
                            # Codex P25-M1: record per-via concrete clearances in
                            # `_board_z_via_obj` instead of promoting one via's
                            # clearance to every via on `_onid`!
                            for _ov_z in (getattr(pcb_data, 'vias', None) or ()):
                                if (getattr(_ov_z, 'net_id', 0) or 0) == _onid:
                                    _cv_r = _concrete_rule_clr(_rules_live.item_for_via(_ov_z, cu_layers), _iz_top, _zl)
                                    if _cv_r > max(_base_on, _cv) + 1e-9:
                                        _board_z_via_obj.setdefault(_zk, {})[id(_ov_z)] = _cv_r
                        # Codex P57-H4: propagate zone-specific DRU hole_clearance for
                        # foreign vias and drilled pads (PTH + NPTH) into ZoneFillModel!
                        if _has_hc_rules and _iz_top is not None:
                            for _op_z in (pcb_data.pads_by_net.get(_onid, ()) or ()):
                                if (getattr(_op_z, 'drill', 0.0) or 0.0) > 0.0:
                                    _hp_r = _rule_min_of('hole_clearance', _iz_top, _rules_live.item_for_pad(_op_z, _zl), _zl)
                                    if _hp_r > eff_hc + 1e-9:
                                        _board_z_hole_obj.setdefault(_zk, {})[id(_op_z)] = _hp_r
                            for _ov_z in (getattr(pcb_data, 'vias', None) or ()):
                                if (getattr(_ov_z, 'net_id', 0) or 0) == _onid and (getattr(_ov_z, 'drill', 0.0) or 0.0) > 0.0:
                                    _hv_r = _rule_min_of('hole_clearance', _iz_top, _rules_live.item_for_via(_ov_z, cu_layers), _zl)
                                    if _hv_r > eff_hc + 1e-9:
                                        _board_z_hole_obj.setdefault(_zk, {})[id(_ov_z)] = _hv_r
                        # Codex P24-H5: ONLY promote into _PAIR_NC_ATTR when ALL FOUR
                        # channels (via, track, pad, zone) require it; never let
                        # A.Type != 'Zone' && B.Type == 'Zone' inflate Zone-Zone!
                        _c_common = min(_cv, _ct, _cp, _cz)
                        if _c_common > _base_on + 1e-9:
                            _board_z_pair.setdefault(_zk, {})[_onid] = _c_common
                        _fl_typed = max(_base_on, _c_common)
                        if _cv > _fl_typed + 1e-9:
                            _board_z_via.setdefault(_zk, {})[_onid] = _cv
                        if _ct > _fl_typed + 1e-9:
                            _board_z_trk.setdefault(_zk, {})[_onid] = _ct
                        if _cp > _fl_typed + 1e-9:
                            _board_z_pad.setdefault(_zk, {})[_onid] = _cp
                        if _cz > _fl_typed + 1e-9:
                            _board_z_zone.setdefault(_zk, {})[_onid] = _cz

            for _t_an, _t_av in (
                (_PFM_PNC_ATTR_TOP, _board_z_pair),
                (_PFM_VNC_ATTR_TOP, _board_z_via),
                (_PFM_TNC_ATTR_TOP, _board_z_trk),
                (_PFM_PADNC_ATTR_TOP, _board_z_pad),
                (_PFM_ZNC_ATTR_TOP, _board_z_zone),
                (_PFM_PADOBJ_ATTR_TOP, _board_z_pad_obj),
                (_PFM_VIAOBJ_ATTR_TOP, _board_z_via_obj),
                (_PFM_HOLEOBJ_ATTR_TOP, _board_z_hole_obj),
                (_PFM_ZEDGE_ATTR_TOP, _board_z_edge),
            ):
                _had_t = hasattr(pcb_data, _t_an)
                _saved_typed_pfm_attrs.append((_t_an, _had_t, getattr(pcb_data, _t_an, None) if _had_t else None))
                if _t_av:
                    setattr(pcb_data, _t_an, _t_av)
                    _installed_any_typed_pfm = True
                elif _had_t:
                    try:
                        delattr(pcb_data, _t_an)
                        _installed_any_typed_pfm = True
                    except Exception:
                        pass
            if _installed_any_typed_pfm:
                try:
                    if hasattr(pcb_data, _PFM_CACHE_ATTR):
                        setattr(pcb_data, _PFM_CACHE_ATTR, {})
                except Exception:
                    pass
        except Exception as _pol_err:
            for _zn_u, _zname_u, _z_u in cand_zones:
                out['ungradable_zones'].append({
                    'net': _zname_u, 'layer': _z_u.layer,
                    'zone_uuid': getattr(_z_u, 'uuid', ''),
                    'reason': f'clearance_policy_error: {type(_pol_err).__name__}: {_pol_err}',
                })
            committed_ok = True
            return out
        bi = getattr(pcb_data, 'board_info', None)
        edge_rings, edge_outer, edge_cutouts = board_edge_geometry(bi) if bi is not None else ([], None, [])
        edge_milled = list(getattr(bi, 'board_edge_contours', None) or ()) if bi is not None else []
        _rect_bounds = getattr(bi, 'board_bounds', None) if bi is not None else None
        if not (isinstance(_rect_bounds, (tuple, list)) and len(_rect_bounds) == 4
                and _rect_bounds[2] > _rect_bounds[0] and _rect_bounds[3] > _rect_bounds[1]):
            _rect_bounds = None
        slot_caps = npth_slot_capsules(pcb_data)
        try:
            keepouts = list(_get_routing_keepouts(pcb_data))
        except Exception as _rk_err:
            out['ungradable_zones'].append({
                'reason': f'routing_keepouts_error: {type(_rk_err).__name__}: {_rk_err}',
            })
            committed_ok = True
            return out
        user_ko_polys: List[List[Tuple[float, float]]] = []
        if eff_cfg.keepout_enabled:
            _want_ko_lyr = str(eff_cfg.keepout_layer or 'User.2')
            _matched_ko_src = []
            for gp in (getattr(pcb_data, 'keepout_zones', None) or ()):
                gp_lyr = getattr(gp, 'layer', None) if not isinstance(gp, (list, tuple)) else None
                if gp_lyr and gp_lyr != _want_ko_lyr:
                    continue
                pts = getattr(gp, 'points', None) if not isinstance(gp, (list, tuple)) else gp
                if pts and len(pts) >= 3:
                    _matched_ko_src.append([(float(pt[0]), float(pt[1])) for pt in pts])
            if not _matched_ko_src:
                # Codex P6-H3: routed board's own source_path takes strict precedence for
                # board geometry; only fall back to project_from when source_path is unset.
                _board_ko_sp = getattr(pcb_data, 'source_path', None) or ''
                _ko_cands = [_board_ko_sp] if _board_ko_sp else ([project_from] if project_from else [])
                _ko_read_ok = False
                _ko_last_err = None
                for _ko_file in _ko_cands:
                    if not os.path.isfile(_ko_file):
                        continue
                    try:
                        from kicad_parser import parse_keepout_zones as _pkz_ondemand
                        with open(_ko_file, 'r', encoding='utf-8') as _kf:
                            _ktext = _kf.read()
                        if not _is_complete_kicad_pcb_text(_ktext):
                            continue
                        for _gp2 in (_pkz_ondemand(_ktext, _want_ko_lyr) or ()):
                            if _gp2.points and len(_gp2.points) >= 3:
                                _matched_ko_src.append([(float(pt[0]), float(pt[1])) for pt in _gp2.points])
                        _ko_read_ok = True
                        break
                    except Exception as _ko_err:
                        _ko_last_err = _ko_err
                if _ko_last_err is not None and not _ko_read_ok:
                    out['ungradable_zones'].append({
                        'reason': f'keepout_parse_error: {type(_ko_last_err).__name__}: {_ko_last_err}',
                    })
                    committed_ok = True
                    return out
                if not _ko_read_ok and _want_ko_lyr != 'User.2':
                    # Non-default keepout_layer was requested but neither parsed keepouts
                    # nor a readable board file exist to confirm keepout absence (Codex P5-M3)!
                    out['ungradable_zones'].append({
                        'reason': f'keepout_source_unavailable: {_want_ko_lyr}',
                    })
                    committed_ok = True
                    return out
            user_ko_polys.extend(_matched_ko_src)
        pour_barriers = list(getattr(eff_cfg, 'pour_barriers', None) or ())

        fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ = _load_zone_connection_maps(pcb_data)

        # Codex P2-H4: exact max over list-of-dict `_pairwise_clearances`
        pw_max = _pairwise_max_clearance(pcb_data)
        max_nc_val = max(nc_map.values(), default=0.0)
        _typed_cp_map = getattr(eff_cfg, '_wave86_coupled_typed', None) or {}
        _max_typed_cp = 0.0
        for _tcp_entry in _typed_cp_map.values():
            for _tk_k, _tk_v in _tcp_entry.items():
                if isinstance(_tk_v, dict):
                    for _tv_num in _tk_v.values():
                        if _tv_num is not None and float(_tv_num) > _max_typed_cp:
                            _max_typed_cp = float(_tv_num)
                elif _tk_v is not None and float(_tk_v) > _max_typed_cp:
                    _max_typed_cp = float(_tk_v)
        max_eff_board_clr = max(
            eff_cfg.max_pair_clearance(eff_clr),
            max_nc_val,
            pw_max,
            _max_typed_cp,
            _max_concrete_clr,
            _max_rule_hc,
            _max_rule_h2h,
            eff_hc,
            eff_h2h,
            float(NPTH_TO_TRACK_CLEARANCE),
            max(eff_snpc, 0.0),
        )

        # Codex P2-H1: expand foreign zone influence bboxes using canonical max_eff_board_clr
        max_cand_via = max(
            [eff_vsize] + [float(p[0]) for p in (getattr(eff_cfg, 'net_via_sizes', None) or {}).values()]
        )
        zones_by_net: Dict[int, list] = {}
        zone_bboxes_by_net: Dict[int, List[Tuple[str, float, float, float, float]]] = {}
        for pz in pours:
            pnid = getattr(pz, 'net_id', None) or 0
            ply = getattr(pz, 'layer', None)
            ppoly = getattr(pz, 'polygon', None)
            if pnid > 0 and ply in cu_set and ppoly and len(ppoly) >= 3:
                zones_by_net.setdefault(pnid, []).append(pz)
                xs_z = [pt[0] for pt in ppoly]
                ys_z = [pt[1] for pt in ppoly]
                zpad = max(
                    float(getattr(pz, 'clearance', 0.2) or 0.2),
                    float(getattr(pz, 'min_thickness', 0.2) or 0.2),
                    nc_map.get(pnid, 0.0),
                    max_eff_board_clr,
                ) + max_cand_via + 0.5
                zone_bboxes_by_net.setdefault(pnid, []).append(
                    (ply, min(xs_z) - zpad, min(ys_z) - zpad, max(xs_z) + zpad, max(ys_z) + zpad)
                )

        # Native/mask track keepout rings per layer (Codex M-E)
        track_ko_rings_by_layer: Dict[str, List[Tuple[List[Tuple[float, float]], float]]] = {}
        for ko in keepouts:
            if ko.get('tracks_allowed', True):
                continue
            kp = ko.get('polygon')
            if not kp or len(kp) < 3:
                continue
            kh = [h for h in (ko.get('holes') or ()) if h and len(h) >= 3]
            raw_kl = tuple(ko.get('layers') or ())
            exp_kl = set(expand_pad_layers(raw_kl, cu_layers)) if raw_kl else cu_set
            ko_clr = max(0.0, float(ko.get('clearance', 0.0) or 0.0))
            for lyr in exp_kl:
                if lyr in cu_set:
                    for rg in ([kp] + kh):
                        track_ko_rings_by_layer.setdefault(lyr, []).append((rg, ko_clr))

        sp_cell = 4.0
        inv_sp = 1.0 / sp_cell
        sp_state = {'built': False}

        def _ensure_spatial():
            if sp_state['built']:
                return
            v_grid: Dict[Tuple[int, int], list] = {}
            for vi, ov in enumerate(getattr(pcb_data, 'vias', None) or ()):
                vr = max(float(ov.size or 0.0), float(ov.drill or 0.0)) * 0.5
                v_layers = set(via_copper_layers(ov, cu_layers))
                entry = (vi, ov, vr, v_layers)
                for gx in range(int(math.floor((ov.x - vr) * inv_sp)), int(math.floor((ov.x + vr) * inv_sp)) + 1):
                    for gy in range(int(math.floor((ov.y - vr) * inv_sp)), int(math.floor((ov.y + vr) * inv_sp)) + 1):
                        v_grid.setdefault((gx, gy), []).append(entry)

            p_grid: Dict[Tuple[int, int], list] = {}
            p_seq = 0
            max_pad_lc = 0.0
            for pnid, plist in (getattr(pcb_data, 'pads_by_net', None) or {}).items():
                for op in plist:
                    bx0, by0, bx1, by1 = _pad_copper_bbox(op)
                    # Codex P91-H1 & P91-H6: include per-layer padstack offset/size & custom polygon bounds!
                    for _lgx, _lgy, _lsx, _lsy, _lrot, _lsh, _lrr in (getattr(op, '_layer_specs', None) or {}).values():
                        _lhx, _lhy = _lsx * 0.5, _lsy * 0.5
                        if _lrot:
                            _lrad = math.radians(_lrot)
                            _lc, _ls = abs(math.cos(_lrad)), abs(math.sin(_lrad))
                            _lhx, _lhy = _lhx * _lc + _lhy * _ls, _lhx * _ls + _lhy * _lc
                        bx0 = min(bx0, _lgx - _lhx)
                        bx1 = max(bx1, _lgx + _lhx)
                        by0 = min(by0, _lgy - _lhy)
                        by1 = max(by1, _lgy + _lhy)
                    for _lpolys in (getattr(op, '_layer_polygons', None) or {}).values():
                        for _lpoly in (_lpolys or ()):
                            for _lpx, _lpy in _lpoly:
                                bx0 = min(bx0, _lpx)
                                bx1 = max(bx1, _lpx)
                                by0 = min(by0, _lpy)
                                by1 = max(by1, _lpy)
                    (dx0, dy0), (dx1, dy1), dr = pad_drill_capsule(op)
                    if dr > 0.0:
                        bx0 = min(bx0, min(dx0, dx1) - dr)
                        bx1 = max(bx1, max(dx0, dx1) + dr)
                        by0 = min(by0, min(dy0, dy1) - dr)
                        by1 = max(by1, max(dy0, dy1) + dr)
                    op_lc = max(0.0, float(getattr(op, 'local_clearance', 0.0) or 0.0))
                    if op_lc > max_pad_lc:
                        max_pad_lc = op_lc
                    plyrs = cu_set if pad_is_plated_through(op) else set(
                        expand_pad_layers(tuple(getattr(op, 'layers', None) or ()), cu_layers)
                    )
                    entry = (p_seq, pnid, op, bx0, by0, bx1, by1, dx0, dy0, dx1, dy1, dr, plyrs, op_lc)
                    p_seq += 1
                    ex_bx0, ex_bx1 = bx0 - op_lc, bx1 + op_lc
                    ex_by0, ex_by1 = by0 - op_lc, by1 + op_lc
                    for gx in range(int(math.floor(ex_bx0 * inv_sp)), int(math.floor(ex_bx1 * inv_sp)) + 1):
                        for gy in range(int(math.floor(ex_by0 * inv_sp)), int(math.floor(ex_by1 * inv_sp)) + 1):
                            p_grid.setdefault((gx, gy), []).append(entry)

            s_grid: Dict[Tuple[int, int], list] = {}
            for si, s in enumerate(getattr(pcb_data, 'segments', None) or ()):
                if s.layer not in cu_set:
                    continue
                sr = float(s.width or 0.0) * 0.5
                sx0 = min(s.start_x, s.end_x) - sr
                sx1 = max(s.start_x, s.end_x) + sr
                sy0 = min(s.start_y, s.end_y) - sr
                sy1 = max(s.start_y, s.end_y) + sr
                entry = (si, s, sr, sx0, sy0, sx1, sy1)
                for gx in range(int(math.floor(sx0 * inv_sp)), int(math.floor(sx1 * inv_sp)) + 1):
                    for gy in range(int(math.floor(sy0 * inv_sp)), int(math.floor(sy1 * inv_sp)) + 1):
                        s_grid.setdefault((gx, gy), []).append(entry)

            # Codex P2-M2: pass complete (footprints, board_info, graphics) to
            # build_paste_apertures when paste_apertures is None or missing while
            # paste-bearing footprints exist!
            ap_grid: Dict[Tuple[int, int], list] = {}
            raw_aps = getattr(pcb_data, 'paste_apertures', None)
            fps = getattr(pcb_data, 'footprints', None) or {}
            _raw_sp = getattr(pcb_data, 'source_path', None) or ''
            # Codex P6-H1: routed board source_path takes precedence for paste geometry;
            # only fall back to project_from when source_path is unset. Both None and
            # empty paste_apertures start UNVERIFIED until valid KiCad PCB text (with
            # '(kicad_pcb') or an explicit live completeness flag establishes authority!
            _paste_cands = [_raw_sp] if _raw_sp else ([project_from] if project_from else [])
            if raw_aps:
                paste_authoritative = True
                need_rebuild_ap = False
            else:
                paste_authoritative = bool(raw_aps is not None and getattr(pcb_data, '_paste_apertures_complete', False))
                need_rebuild_ap = raw_aps is None
                _paste_text = None
                for _pc in _paste_cands:
                    if not os.path.isfile(_pc):
                        continue
                    try:
                        with open(_pc, 'r', encoding='utf-8') as _pf_rd:
                            _cand_txt = _pf_rd.read()
                        if _is_complete_kicad_pcb_text(_cand_txt):
                            _paste_text = _cand_txt
                            break
                    except Exception:
                        continue
                if _paste_text is not None:
                    try:
                        from kicad_parser import extract_paste_graphics as _epg_fb
                        graphics = _epg_fb(_paste_text)
                        if (need_rebuild_ap or graphics or any(
                            any('Paste' in l for l in (getattr(pd, 'layers', None) or ()))
                            for fp in fps.values()
                            for pd in (getattr(fp, 'pads', None) or ())
                        )):
                            raw_aps = build_paste_apertures(fps, bi, graphics)
                        paste_authoritative = True
                    except Exception:
                        paste_authoritative = False
                elif not paste_authoritative:
                    # Without valid readable board text we cannot prove graphic paste openings are absent!
                    if need_rebuild_ap:
                        graphics = getattr(pcb_data, 'graphics', None) or getattr(bi, 'graphics', None) or ()
                        raw_aps = build_paste_apertures(fps, bi, graphics)
            sp_state['paste_authoritative'] = paste_authoritative
            for ap_seq, ap in enumerate(raw_aps or ()):
                ab = getattr(ap, 'bounds', None)
                if not ab or len(ab) < 4:
                    continue
                ax0, ay0, ax1, ay1 = float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3])
                entry = (ap_seq, ap, ax0, ay0, ax1, ay1)
                for gx in range(int(math.floor(ax0 * inv_sp)), int(math.floor(ax1 * inv_sp)) + 1):
                    for gy in range(int(math.floor(ay0 * inv_sp)), int(math.floor(ay1 * inv_sp)) + 1):
                        ap_grid.setdefault((gx, gy), []).append(entry)

            sp_state['v_grid'] = v_grid
            sp_state['p_grid'] = p_grid
            sp_state['s_grid'] = s_grid
            sp_state['ap_grid'] = ap_grid
            sp_state['max_pair_clr'] = max(max_eff_board_clr, max_pad_lc, _max_concrete_clr, eff_hc, eff_h2h, _max_rule_hc, _max_rule_h2h)
            sp_state['built'] = True

        seg_checker_box = [None]

        def _get_seg_checker():
            if seg_checker_box[0] is None:
                seg_checker_box[0] = _make_exact_segment_clearance_checker(
                    pcb_data,
                    clearance=eff_clr,
                    net_clearances=nc_map,
                    board_edge_clearance=eff_edge,
                    config=eff_cfg,
                    npth_clearance_override=max(eff_clr, float(NPTH_TO_TRACK_CLEARANCE), eff_hc),
                    tol_mm=1e-9,
                )
            return seg_checker_box[0]

        def _hits_pour_barrier_pt(
            vx: float, vy: float, vr: float, net_id: int,
            v_drill: float = 0.0, via_type: str = 'through', plated: bool = True,
        ) -> bool:
            # Codex P2-H6 Witness B, P25-H6: enforce config.pour_barriers on candidate vias
            # including concrete Via-Zone rules (Drill, Via_Type, isPlated, coupled)!
            if not pour_barriers:
                return False
            _cv_pb = (
                _rules_live.item_for_net(
                    net_id, 'via', layers=frozenset(cu_layers),
                    via_type=via_type, plated=plated,
                    hole_size_x=v_drill, hole_size_y=v_drill,
                )
                if _has_concrete_rules else None
            )
            for b in pour_barriers:
                if b.get('tracks_only', False):
                    continue
                b_nid = name_to_id.get(b.get('net'))
                if b_nid == net_id:
                    continue
                b_lyr = b.get('layer')
                if b_lyr not in cu_set:
                    continue
                # Codex P30-M3: compute pour-barrier baseline from independent base,
                # netclass, layer, and typed pairwise floors (without generic `kind='layer'`
                # coupled Via-Track lookup), then apply ordered Via-Zone coupled / concrete rules.
                _b_nid_v = 0 if b_nid is None else int(b_nid)
                _pb_obs_v = max(eff_clr, eff_cfg.obstacle_clearance(net_id), eff_cfg.obstacle_clearance(_b_nid_v))
                pair_c = eff_cfg.layer_clearance(b_lyr, _pb_obs_v)
                if getattr(pcb_data, '_pairwise_clearances', None):
                    from pairwise_clearances import pair_min_clearance as _pw_pb_v
                    pair_c = max(pair_c, _pw_pb_v(
                        pcb_data, net_id, _b_nid_v, layer=b_lyr, type_a='via', type_b='zone',
                    ))
                # Codex P29-H2: include ordered coupled via_zone clearances on pour barriers
                if _typed_cp_map and b_nid:
                    _pb_cp_v = _typed_cp_map.get((net_id, b_nid))
                    if _pb_cp_v:
                        _vz_pb_v = (_pb_cp_v.get('via_zone') or {}).get(b_lyr)
                        if _vz_pb_v is not None and float(_vz_pb_v) > pair_c:
                            pair_c = float(_vz_pb_v)
                if _cv_pb is not None:
                    pair_c = max(pair_c, _concrete_rule_clr(
                        _cv_pb, _rules_live.item_for_net(_b_nid_v, 'zone', b_lyr), b_lyr
                    ))
                req = max(pair_c, float(b.get('clearance') or 0.0)) + vr
                for poly in (b.get('polygons') or ()):
                    if not poly or len(poly) < 3:
                        continue
                    if point_in_polygon(vx, vy, poly) or _poly_boundary_dist(vx, vy, poly) < req - 1e-9:
                        return True
            return False

        def _hits_pour_barrier_seg(x1: float, y1: float, x2: float, y2: float, hw: float, layer: str, net_id: int) -> bool:
            if not pour_barriers:
                return False
            _cs_pb = _rules_live.item_for_net(net_id, 'track', layer) if _has_concrete_rules else None
            for b in pour_barriers:
                if b.get('layer') != layer:
                    continue
                b_nid = name_to_id.get(b.get('net'))
                if b_nid == net_id:
                    continue
                # Codex P30-M3: compute pour-barrier baseline from independent base,
                # netclass, layer, and typed pairwise floors (without generic `kind='layer'`
                # coupled Via-Track lookup), then apply ordered Track-Zone coupled / concrete rules.
                _b_nid_s = 0 if b_nid is None else int(b_nid)
                _pb_obs_s = max(eff_clr, eff_cfg.obstacle_clearance(net_id), eff_cfg.obstacle_clearance(_b_nid_s))
                pair_c = eff_cfg.layer_clearance(layer, _pb_obs_s)
                if getattr(pcb_data, '_pairwise_clearances', None):
                    from pairwise_clearances import pair_min_clearance as _pw_pb_s
                    pair_c = max(pair_c, _pw_pb_s(
                        pcb_data, net_id, _b_nid_s, layer=layer, type_a='track', type_b='zone',
                    ))
                # Codex P29-H2: include ordered coupled track_zone clearances on pour barriers
                if _typed_cp_map and b_nid:
                    _pb_cp_s = _typed_cp_map.get((net_id, b_nid))
                    if _pb_cp_s:
                        _tz_pb_s = (_pb_cp_s.get('track_zone') or {}).get(layer)
                        if _tz_pb_s is not None and float(_tz_pb_s) > pair_c:
                            pair_c = float(_tz_pb_s)
                if _cs_pb is not None:
                    pair_c = max(pair_c, _concrete_rule_clr(
                        _cs_pb, _rules_live.item_for_net(_b_nid_s, 'zone', layer), layer
                    ))
                req = max(pair_c, float(b.get('clearance') or 0.0)) + hw
                for poly in (b.get('polygons') or ()):
                    if not poly or len(poly) < 3:
                        continue
                    if point_in_polygon(x1, y1, poly) or point_in_polygon(x2, y2, poly):
                        return True
                    n_p = len(poly)
                    for ri in range(n_p):
                        ax, ay = poly[ri - 1]
                        bx, by = poly[ri]
                        if segment_to_segment_distance(x1, y1, x2, y2, ax, ay, bx, by) < req - 1e-9:
                            return True
            return False

        def _via_hits_native_mask_or_user_keepout(vx: float, vy: float, vr: float, check_layers: Set[str]) -> bool:
            for ko in keepouts:
                if ko.get('vias_allowed', True) and ko.get('copper_pour_allowed', True):
                    continue
                raw_kl = tuple(ko.get('layers') or ())
                if raw_kl:
                    exp_kl = set(expand_pad_layers(raw_kl, cu_layers))
                    if not (exp_kl & check_layers):
                        continue
                kp = ko.get('polygon')
                if not kp or len(kp) < 3:
                    continue
                kh = [h for h in (ko.get('holes') or ()) if h and len(h) >= 3]
                rgs = [kp] + kh
                ko_margin = vr + max(0.0, float(ko.get('clearance', 0.0) or 0.0))
                in_ko = (sum(point_in_polygon(vx, vy, rg) for rg in rgs) % 2) == 1
                if ko.get('keep_in', False):
                    if (not in_ko) or any(_poly_boundary_dist(vx, vy, rg) < ko_margin - 1e-9 for rg in rgs):
                        return True
                else:
                    if in_ko or any(_poly_boundary_dist(vx, vy, rg) < ko_margin - 1e-9 for rg in rgs):
                        return True
            for poly in user_ko_polys:
                if point_in_polygon(vx, vy, poly) or _poly_boundary_dist(vx, vy, poly) < vr - 1e-9:
                    return True
            return False

        def _via_is_strictly_legal(vx: float, vy: float, v_size: float, v_drill: float,
                                   net_id: int, fm, comp_id: int, z) -> bool:
            vx = round(float(vx), 6)
            vy = round(float(vy), 6)
            v_size = round(float(v_size), 6)
            v_drill = round(float(v_drill), 6)
            _ensure_spatial()
            vr = v_size * 0.5
            dr = v_drill * 0.5
            if fm.query_component(vx, vy) != comp_id:
                return False
            if not point_in_polygon(vx, vy, z.polygon):
                return False
            for zh in (getattr(z, 'holes', None) or ()):
                if point_in_polygon(vx, vy, zh):
                    return False
            _cv_live = None
            if _rules_live is not None and (
                _has_concrete_rules or _has_disallow_rules or _has_via_count_rules
                or _has_hc_rules or _has_h2h_rules or _has_edge_rules
            ):
                _cv_live = _rules_live.item_for_net(
                    net_id, 'via', layers=frozenset(cu_layers),
                    via_type='through', plated=True,
                    hole_size_x=v_drill, hole_size_y=v_drill, xy=(vx, vy),
                )
            if _has_disallow_rules and _cv_live is not None:
                for _dl_v in cu_layers:
                    if 'via' in _rules_live.resolve('disallow', _cv_live, None, _dl_v).disallow:
                        return False
            if _has_via_count_rules and _cv_live is not None:
                _cur_vc = sum(1 for _exv in (getattr(pcb_data, 'vias', None) or ()) if getattr(_exv, 'net_id', 0) == net_id)
                _new_vc = _cur_vc + 1
                for _dl_v in cu_layers:
                    _rvc = _rules_live.resolve('via_count', _cv_live, None, _dl_v)
                    if _rvc.max is not None and _new_vc > float(_rvc.max) + 1e-9:
                        return False
            _eff_edge_v = eff_edge
            if _has_edge_rules and _cv_live is not None:
                for _dl_v in cu_layers:
                    _eff_edge_v = max(_eff_edge_v, _rule_min_of('edge_clearance', _cv_live, None, _dl_v))
            edge_req = max(_eff_edge_v, 0.0) + vr
            if edge_rings:
                if not _point_on_board(vx, vy, edge_outer, edge_cutouts):
                    return False
                for rg in edge_rings:
                    if _poly_boundary_dist(vx, vy, rg) < edge_req - 1e-9:
                        return False
            elif _rect_bounds is not None:
                _rbx0, _rby0, _rbx1, _rby1 = _rect_bounds
                if (vx < _rbx0 + edge_req - 1e-9 or vx > _rbx1 - edge_req + 1e-9
                        or vy < _rby0 + edge_req - 1e-9 or vy > _rby1 - edge_req + 1e-9):
                    return False
            for mc in edge_milled:
                if _poly_boundary_dist(vx, vy, mc) < edge_req - 1e-9:
                    return False
            if slot_caps:
                slot_d = segment_to_npth_slots_distance(slot_caps, vx, vy, vx, vy)
                # Codex P61-H1: use candidate-specific `_eff_edge_v` (including custom DRU edge_clearance)!
                if slot_d < max(_eff_edge_v, eff_hc, float(NPTH_TO_TRACK_CLEARANCE)) + vr - 1e-9:
                    return False
                if slot_d < eff_h2h + dr - 1e-9:
                    return False
            if _via_hits_native_mask_or_user_keepout(vx, vy, vr, cu_set):
                return False
            if via_violates_net_keepouts(pcb_data, net_id, vx, vy, v_size, layers=cu_layers):
                return False
            if _hits_pour_barrier_pt(vx, vy, vr, net_id, v_drill=v_drill):
                return False

            q_r = vr + sp_state['max_pair_clr'] + 0.5
            gx0, gx1 = int(math.floor((vx - q_r) * inv_sp)), int(math.floor((vx + q_r) * inv_sp))
            gy0, gy1 = int(math.floor((vy - q_r) * inv_sp)), int(math.floor((vy + q_r) * inv_sp))

            if not sp_state.get('paste_authoritative', True):
                return False
            paste_margin = max(0.0, eff_snpc) if eff_snpc >= 0.0 else 0.0
            ap_grid = sp_state['ap_grid']
            seen_ap = set()
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for aid, ap, ax0, ay0, ax1, ay1 in ap_grid.get((gx, gy), ()):
                        if aid in seen_ap:
                            continue
                        seen_ap.add(aid)
                        if vx < ax0 - vr - paste_margin - 0.05 or vx > ax1 + vr + paste_margin + 0.05:
                            continue
                        if vy < ay0 - vr - paste_margin - 0.05 or vy > ay1 + vr + paste_margin + 0.05:
                            continue
                        if via_paste_penetration(vx, vy, v_size, ap) > -paste_margin + 1e-9:
                            return False

            v_grid = sp_state['v_grid']
            seen_v = set()
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for vi, ov, _ovr_max, ov_lyrs in v_grid.get((gx, gy), ()):
                        if vi in seen_v:
                            continue
                        seen_v.add(vi)
                        d = math.hypot(vx - ov.x, vy - ov.y)
                        ovr = float(ov.size or 0.0) * 0.5
                        odr = float(ov.drill or 0.0) * 0.5
                        _ov_item = (
                            _rules_live.item_for_via(ov, cu_layers)
                            if (_cv_live is not None and (_has_concrete_rules or _has_hc_rules or _has_h2h_rules))
                            else None
                        )
                        _req_h2h_v = eff_h2h
                        if _has_h2h_rules and _cv_live is not None and _ov_item is not None:
                            _req_h2h_v = max(_req_h2h_v, _rule_min_of('hole_to_hole', _cv_live, _ov_item, None))
                            for _l_hh in (ov_lyrs & cu_set):
                                _req_h2h_v = max(_req_h2h_v, _rule_min_of('hole_to_hole', _cv_live, _ov_item, _l_hh))
                        if ov.net_id == net_id:
                            if d < max(dr + odr + _req_h2h_v, 0.05) - 1e-9:
                                return False
                        else:
                            if ov_lyrs & cu_set:
                                req_c = effective_pair_clearance(
                                    eff_cfg, pcb_data, net_id, ov.net_id, kind='stack', base=eff_clr,
                                    type_a='via', type_b='via',
                                )
                                if _has_concrete_rules and _cv_live is not None and _ov_item is not None:
                                    for _l_vv in (ov_lyrs & cu_set):
                                        req_c = max(req_c, _concrete_rule_clr(_cv_live, _ov_item, _l_vv))
                                if d < vr + ovr + req_c - 1e-9:
                                    return False
                            if d < dr + odr + _req_h2h_v - 1e-9:
                                return False
                            _req_hc_v = eff_hc
                            if _has_hc_rules and _cv_live is not None and _ov_item is not None:
                                _req_hc_v = max(_req_hc_v, _rule_min_of('hole_clearance', _cv_live, _ov_item, None))
                                for _l_hc in (ov_lyrs & cu_set):
                                    _req_hc_v = max(_req_hc_v, _rule_min_of('hole_clearance', _cv_live, _ov_item, _l_hc))
                            # Both directions of copper-to-hole (Codex P2-H5 Witness B, P52-H2)
                            if odr > 0.0 and d < vr + odr + _req_hc_v - 1e-9:
                                return False
                            if d < dr + ovr + _req_hc_v - 1e-9:
                                return False

            p_grid = sp_state['p_grid']
            seen_p = set()
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for pid, pnid, op, bx0, by0, bx1, by1, dx0, dy0, dx1, dy1, pdr, plyrs, op_lc in p_grid.get((gx, gy), ()):
                        if pid in seen_p:
                            continue
                        seen_p.add(pid)
                        pad_q = q_r + op_lc
                        if vx < bx0 - pad_q or vx > bx1 + pad_q or vy < by0 - pad_q or vy > by1 + pad_q:
                            continue
                        is_npth = getattr(op, 'pad_type', '') == 'np_thru_hole'
                        if pnid == net_id and not is_npth:
                            if pdr > 0.0:
                                hd = (math.hypot(vx - dx0, vy - dy0)
                                      if abs(dx1 - dx0) <= 1e-9 and abs(dy1 - dy0) <= 1e-9
                                      else point_to_segment_distance(vx, vy, dx0, dy0, dx1, dy1))
                                _req_h2h_ps = eff_h2h
                                if _has_h2h_rules and _cv_live is not None:
                                    _op_is = _rules_live.item_for_pad(op)
                                    _req_h2h_ps = max(_req_h2h_ps, _rule_min_of('hole_to_hole', _cv_live, _op_is, None))
                                    for _l_ps in (plyrs & cu_set):
                                        _req_h2h_ps = max(_req_h2h_ps, _rule_min_of('hole_to_hole', _cv_live, _op_is, _l_ps))
                                if hd < dr + pdr + _req_h2h_ps - 1e-9:
                                    return False
                            _sn_shared = (plyrs & cu_set)
                            if eff_snpc >= 0.0 and _sn_shared:
                                if any(point_to_pad_distance(vx, vy, op, layer=_sl) < vr + eff_snpc - 1e-9 for _sl in _sn_shared):
                                    return False
                            elif not pad_is_plated_through(op) and _sn_shared:
                                if min(float(op.size_x or 0.0), float(op.size_y or 0.0)) < v_size + 0.15:
                                    if any(point_to_pad_distance(vx, vy, op, layer=_sl) < vr + 0.02 for _sl in _sn_shared):
                                        return False
                        else:
                            # Codex P62-H1: check copper-to-via clearance on flashed NPTH pads
                            # (where KiCad flashes copper larger than the drill), while keeping
                            # un-flashed NPTH drills solely in the hole/slot clearance domain!
                            if (not is_npth or _npth_flashes(op)) and (plyrs & cu_set):
                                _vp_entry = _typed_cp_map.get((net_id, pnid)) if _typed_cp_map else None
                                _vp_by_lyr = (_vp_entry.get('via_pad') or {}) if _vp_entry else None
                                _sh_for = (plyrs & cu_set)
                                _cv_item = (
                                    _rules_live.item_for_net(
                                        net_id, 'via', layers=frozenset(cu_layers),
                                        via_type='through', plated=True,
                                        hole_size_x=v_drill, hole_size_y=v_drill,
                                    )
                                    if _has_concrete_rules else None
                                )
                                _op_item_f = _rules_live.item_for_pad(op) if _has_concrete_rules else None
                                _d_pad_min = float('inf')
                                for lyr in _sh_for:
                                    if _vp_entry is not None:
                                        _b_c = max(eff_clr, eff_cfg.obstacle_clearance(net_id), eff_cfg.obstacle_clearance(pnid))
                                        _l_c = eff_cfg.layer_clearance(lyr, _b_c)
                                        if getattr(pcb_data, '_pairwise_clearances', None):
                                            from pairwise_clearances import pair_min_clearance as _pw_vp_min
                                            _l_c = max(_l_c, _pw_vp_min(pcb_data, net_id, pnid, lyr, type_a='via', type_b='pad'))
                                        if _vp_by_lyr and lyr in _vp_by_lyr:
                                            _l_c = max(_l_c, float(_vp_by_lyr[lyr]))
                                        _req_c_l = eff_cfg.pad_override_clearance(_l_c, op)
                                    else:
                                        _req_c_l = effective_pair_clearance(
                                            eff_cfg, pcb_data, net_id, pnid, layer=lyr,
                                            kind='layer', base=eff_clr, pad=op,
                                            type_a='via', type_b='pad',
                                        )
                                    if _has_concrete_rules:
                                        _req_c_l = max(_req_c_l, _concrete_rule_clr(_cv_item, _op_item_f, lyr))
                                    _d_pad_l = point_to_pad_distance(vx, vy, op, layer=lyr)
                                    if _d_pad_l < _d_pad_min:
                                        _d_pad_min = _d_pad_l
                                    if _d_pad_l < vr + _req_c_l - 1e-9:
                                        return False
                                _req_hc_p1 = eff_hc
                                if _has_hc_rules and _cv_live is not None:
                                    _op_i1 = _rules_live.item_for_pad(op)
                                    _req_hc_p1 = max(_req_hc_p1, _rule_min_of('hole_clearance', _cv_live, _op_i1, None))
                                    for _l_p1 in _sh_for:
                                        _req_hc_p1 = max(_req_hc_p1, _rule_min_of('hole_clearance', _cv_live, _op_i1, _l_p1))
                                # Reciprocal candidate-drill to foreign pad copper (Codex P2-H5 Witness B, P52-H2, P91-H1)
                                if _d_pad_min < dr + max(_req_hc_p1, op_lc) - 1e-9:
                                    return False
                            if pdr > 0.0:
                                hd = (math.hypot(vx - dx0, vy - dy0)
                                      if abs(dx1 - dx0) <= 1e-9 and abs(dy1 - dy0) <= 1e-9
                                      else point_to_segment_distance(vx, vy, dx0, dy0, dx1, dy1))
                                _req_h2h_pf = eff_h2h
                                _req_hc_pf = eff_hc
                                if _cv_live is not None and (_has_h2h_rules or _has_hc_rules):
                                    _op_if = _rules_live.item_for_pad(op)
                                    if _has_h2h_rules:
                                        _req_h2h_pf = max(_req_h2h_pf, _rule_min_of('hole_to_hole', _cv_live, _op_if, None))
                                        for _l_pf in (plyrs & cu_set):
                                            _req_h2h_pf = max(_req_h2h_pf, _rule_min_of('hole_to_hole', _cv_live, _op_if, _l_pf))
                                    if _has_hc_rules:
                                        _req_hc_pf = max(_req_hc_pf, _rule_min_of('hole_clearance', _cv_live, _op_if, None))
                                        for _l_pf in (plyrs & cu_set):
                                            _req_hc_pf = max(_req_hc_pf, _rule_min_of('hole_clearance', _cv_live, _op_if, _l_pf))
                                if hd < dr + pdr + _req_h2h_pf - 1e-9:
                                    return False
                                if is_npth:
                                    if hd < vr + pdr + max(_req_hc_pf, op_lc, float(NPTH_TO_TRACK_CLEARANCE)) - 1e-9:
                                        return False
                                else:
                                    if hd < vr + pdr + max(_req_hc_pf, op_lc) - 1e-9:
                                        return False

            s_grid = sp_state['s_grid']
            seen_s = set()
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for si, s, sr, sx0, sy0, sx1, sy1 in s_grid.get((gx, gy), ()):
                        if si in seen_s or s.net_id == net_id:
                            continue
                        seen_s.add(si)
                        _vt_entry = _typed_cp_map.get((net_id, s.net_id)) if _typed_cp_map else None
                        if _vt_entry is not None:
                            # Codex P10-M1: ordered (cand_via_net, foreign_track_net) coupled lookup
                            _vt_by_l = _vt_entry.get('via_track') or {}
                            _b_vt = max(eff_clr, eff_cfg.obstacle_clearance(net_id), eff_cfg.obstacle_clearance(s.net_id))
                            req_c = eff_cfg.layer_clearance(s.layer, _b_vt)
                            if getattr(pcb_data, '_pairwise_clearances', None):
                                from pairwise_clearances import pair_min_clearance as _pw_vt_min
                                req_c = max(req_c, _pw_vt_min(pcb_data, net_id, s.net_id, s.layer, type_a='via', type_b='track'))
                            if s.layer in _vt_by_l:
                                req_c = max(req_c, float(_vt_by_l[s.layer]))
                        else:
                            req_c = effective_pair_clearance(
                                eff_cfg, pcb_data, net_id, s.net_id, layer=s.layer,
                                kind='layer', base=eff_clr,
                                type_a='via', type_b='track',
                            )
                        _req_hc_s = eff_hc
                        if _cv_live is not None and (_has_concrete_rules or _has_hc_rules):
                            _os_item = _rules_live.item_for_segment(s)
                            if _has_concrete_rules:
                                req_c = max(req_c, _concrete_rule_clr(_cv_live, _os_item, s.layer))
                            if _has_hc_rules:
                                _req_hc_s = max(_req_hc_s, _rule_min_of('hole_clearance', _cv_live, _os_item, s.layer))
                        lim = max(vr + sr + req_c, dr + sr + _req_hc_s)
                        if vx < sx0 - lim or vx > sx1 + lim or vy < sy0 - lim or vy > sy1 + lim:
                            continue
                        if point_to_segment_distance(vx, vy, s.start_x, s.start_y, s.end_x, s.end_y) < lim - 1e-9:
                            return False
            return True

        def _seg_is_strictly_legal(x1: float, y1: float, x2: float, y2: float,
                                   sw: float, layer: str, net_id: int) -> bool:
            x1 = round(float(x1), 6)
            y1 = round(float(y1), 6)
            x2 = round(float(x2), 6)
            y2 = round(float(y2), 6)
            sw = round(float(sw), 6)
            if layer not in routable_set:
                return False
            if math.hypot(x2 - x1, y2 - y1) < 1e-5:
                return True
            hw = sw * 0.5
            if _has_disallow_rules and _rules_live is not None:
                for _px_d, _py_d in ((x1, y1), (x2, y2), ((x1 + x2) * 0.5, (y1 + y2) * 0.5)):
                    _cs_d = _rules_live.item_for_net(net_id, 'track', layer, xy=(_px_d, _py_d))
                    if 'track' in _rules_live.resolve('disallow', _cs_d, None, layer).disallow:
                        return False
            _re_s = max(eff_edge, 0.0)
            if _has_edge_rules and _rules_live is not None:
                for _ex_s, _ey_s in ((x1, y1), (x2, y2), ((x1 + x2) * 0.5, (y1 + y2) * 0.5)):
                    _cs_e = _rules_live.item_for_net(net_id, 'track', layer, xy=(_ex_s, _ey_s))
                    _re_s = max(_re_s, _rule_min_of('edge_clearance', _cs_e, None, layer))
            if _re_s > 0.0 or edge_rings or edge_milled or _rect_bounds is not None or slot_caps:
                _er_s = _re_s + hw
                if edge_rings:
                    if not _point_on_board(x1, y1, edge_outer, edge_cutouts) or not _point_on_board(x2, y2, edge_outer, edge_cutouts):
                        return False
                    for _rg_e in edge_rings:
                        for _ri_e in range(len(_rg_e)):
                            _ax_e, _ay_e = _rg_e[_ri_e - 1]
                            _bx_e, _by_e = _rg_e[_ri_e]
                            if segment_to_segment_distance(x1, y1, x2, y2, _ax_e, _ay_e, _bx_e, _by_e) < _er_s - 1e-9:
                                return False
                elif _rect_bounds is not None:
                    _rbx0, _rby0, _rbx1, _rby1 = _rect_bounds
                    if (min(x1, x2) < _rbx0 + _er_s - 1e-9 or max(x1, x2) > _rbx1 - _er_s + 1e-9
                            or min(y1, y2) < _rby0 + _er_s - 1e-9 or max(y1, y2) > _rby1 - _er_s + 1e-9):
                        return False
                for _mc_e in edge_milled:
                    for _ri_e in range(len(_mc_e)):
                        _ax_e, _ay_e = _mc_e[_ri_e - 1]
                        _bx_e, _by_e = _mc_e[_ri_e]
                        if segment_to_segment_distance(x1, y1, x2, y2, _ax_e, _ay_e, _bx_e, _by_e) < _er_s - 1e-9:
                            return False
                if slot_caps:
                    # Codex P61-H1: enforce resolved DRU edge_clearance against NPTH milled slot walls!
                    if segment_to_npth_slots_distance(slot_caps, x1, y1, x2, y2) < max(_re_s, eff_hc, float(NPTH_TO_TRACK_CLEARANCE)) + hw - 1e-9:
                        return False
            for rg, ko_clr in track_ko_rings_by_layer.get(layer, ()):
                lim = hw + ko_clr
                n_rg = len(rg)
                for ri in range(n_rg):
                    ax, ay = rg[ri - 1]
                    bx, by = rg[ri]
                    if segment_to_segment_distance(x1, y1, x2, y2, ax, ay, bx, by) < lim - 1e-9:
                        return False
            # Codex P2-H7: exact segment-to-edge + containment check on net-filtered keepouts
            nk_list = getattr(pcb_data, '_net_keepouts', None) or ()
            if nk_list:
                nname_s = getattr(nets_map.get(net_id), 'name', '') or ''
                if nname_s:
                    for ko in nk_list:
                        if ko.get('tracks_allowed', True) or not _nk_binds(ko, nname_s):
                            continue
                        raw_kl = tuple(ko.get('layers') or ())
                        if raw_kl and layer not in set(expand_pad_layers(raw_kl, cu_layers)):
                            continue
                        poly_list = ko.get('polygons') or [(ko.get('polygon') or [], list(ko.get('holes') or []))]
                        if ko.get('keep_in', False):
                            from net_keepouts import segment_violates_keep_in as _nk_seg_ki
                            if _nk_seg_ki(x1, y1, x2, y2, sw, ko):
                                return False
                        else:
                            for kp, kh in poly_list:
                                if len(kp) < 3:
                                    continue
                                rgs = [kp] + [h for h in kh if len(h) >= 3]
                                in1 = (sum(point_in_polygon(x1, y1, rg) for rg in rgs) % 2) == 1
                                in2 = (sum(point_in_polygon(x2, y2, rg) for rg in rgs) % 2) == 1
                                if in1 or in2:
                                    return False
                                for rg in rgs:
                                    for ri in range(len(rg)):
                                        ax, ay = rg[ri - 1]
                                        bx, by = rg[ri]
                                        if segment_to_segment_distance(x1, y1, x2, y2, ax, ay, bx, by) < hw - 1e-9:
                                            return False
            for poly in user_ko_polys:
                if point_in_polygon(x1, y1, poly) or point_in_polygon(x2, y2, poly):
                    return False
                n_pg = len(poly)
                for ri in range(n_pg):
                    ax, ay = poly[ri - 1]
                    bx, by = poly[ri]
                    if segment_to_segment_distance(x1, y1, x2, y2, ax, ay, bx, by) < hw - 1e-9:
                        return False
            if _hits_pour_barrier_seg(x1, y1, x2, y2, hw, layer, net_id):
                return False
            checker = _get_seg_checker()
            if not checker(x1, y1, x2, y2, layer, net_id, sw):
                return False
            if _rules_live is not None and (_has_concrete_rules or _has_hc_rules):
                _ensure_spatial()
                _cs_item = _rules_live.item_for_net(net_id, 'track', layer)
                _sq_r = hw + max(_max_concrete_clr, _max_rule_hc, eff_hc) + 0.5
                _bx0, _bx1 = (x1, x2) if x1 <= x2 else (x2, x1)
                _by0, _by1 = (y1, y2) if y1 <= y2 else (y2, y1)
                _sgx0 = int(math.floor((_bx0 - _sq_r) * inv_sp))
                _sgx1 = int(math.floor((_bx1 + _sq_r) * inv_sp))
                _sgy0 = int(math.floor((_by0 - _sq_r) * inv_sp))
                _sgy1 = int(math.floor((_by1 + _sq_r) * inv_sp))
                _seen_cp = set()
                for _gx in range(_sgx0, _sgx1 + 1):
                    for _gy in range(_sgy0, _sgy1 + 1):
                        for _pid, _pnid, _op, _pbx0, _pby0, _pbx1, _pby1, _dx0, _dy0, _dx1, _dy1, _pdr, _plyrs, _oplc in sp_state['p_grid'].get((_gx, _gy), ()):
                            if _pid in _seen_cp or _pnid == net_id:
                                continue
                            _seen_cp.add(_pid)
                            _op_it_s = _rules_live.item_for_pad(_op, layer)
                            if _has_concrete_rules and layer in _plyrs:
                                _rc_p = _concrete_rule_clr(_cs_item, _op_it_s, layer)
                                if _rc_p > 0.0:
                                    from check_drc import segment_pad_gap as _spg_c
                                    if _spg_c(x1, y1, x2, y2, _op, layer=layer) < hw + _rc_p - 1e-9:
                                        return False
                            if _has_hc_rules and _pdr > 0.0:
                                _rhc_p = _rule_min_of('hole_clearance', _cs_item, _op_it_s, layer)
                                if _rhc_p > 0.0:
                                    if segment_to_segment_distance(x1, y1, x2, y2, _dx0, _dy0, _dx1, _dy1) < hw + _pdr + _rhc_p - 1e-9:
                                        return False
                _seen_cv = set()
                for _gx in range(_sgx0, _sgx1 + 1):
                    for _gy in range(_sgy0, _sgy1 + 1):
                        for _vi, _ov, _ovrm, _ovl in sp_state['v_grid'].get((_gx, _gy), ()):
                            if _vi in _seen_cv or _ov.net_id == net_id:
                                continue
                            _seen_cv.add(_vi)
                            _ov_it_s = _rules_live.item_for_via(_ov, cu_layers)
                            if _has_concrete_rules and layer in _ovl:
                                _rc_v = _concrete_rule_clr(_cs_item, _ov_it_s, layer)
                                if _rc_v > 0.0:
                                    _ovr = float(_ov.size or 0.0) * 0.5
                                    if point_to_segment_distance(_ov.x, _ov.y, x1, y1, x2, y2) < hw + _ovr + _rc_v - 1e-9:
                                        return False
                            if _has_hc_rules:
                                _odr_s = float(_ov.drill or 0.0) * 0.5
                                if _odr_s > 0.0:
                                    _rhc_v = _rule_min_of('hole_clearance', _cs_item, _ov_it_s, layer)
                                    if _rhc_v > 0.0:
                                        if point_to_segment_distance(_ov.x, _ov.y, x1, y1, x2, y2) < hw + _odr_s + _rhc_v - 1e-9:
                                            return False
                if _has_concrete_rules:
                    _seen_cs = set()
                    for _gx in range(_sgx0, _sgx1 + 1):
                        for _gy in range(_sgy0, _sgy1 + 1):
                            for _si, _os, _osr, _osx0, _osy0, _osx1, _osy1 in sp_state['s_grid'].get((_gx, _gy), ()):
                                if _si in _seen_cs or _os.net_id == net_id or _os.layer != layer:
                                    continue
                                _seen_cs.add(_si)
                                _rc_s = _concrete_rule_clr(_cs_item, _rules_live.item_for_segment(_os), layer)
                                if _rc_s > 0.0:
                                    if segment_to_segment_distance(x1, y1, x2, y2, _os.start_x, _os.start_y, _os.end_x, _os.end_y) < hw + _osr + _rc_s - 1e-9:
                                        return False
            return True

        # Codex P2-M7: separate committed cache from tentative post-validation cache
        committed_models_cache: dict = {}

        def _preverify_foreign_fill_models(fzones, hc_override=None) -> bool:
            # Codex P23-H4 & P23-H5: board-wide typed zone maps (_PAIR/_VIA/_TRK/_PAD)
            # are already installed on pcb_data for all pours & nets.
            for fz in fzones:
                try:
                    fm_f = (get_zone_model(pcb_data, fz, hole_clearance=hc_override)
                            if hc_override is not None else get_zone_model(pcb_data, fz))
                except Exception:
                    return False
                if fm_f is None or not getattr(fm_f, 'ok', False):
                    return False
            return True

        def _check_foreign_net_conn_strict(
            fnid: int, fzones, cand_net_id: int,
            cand_has_vias: bool = True,
            cand_seg_layers: Optional[Set[str]] = None,
        ) -> Optional[dict]:
            fpads = pcb_data.pads_by_net.get(fnid, ()) or ()
            if len(fpads) < 2:
                return None
            fsegs = [s for s in pcb_data.segments if s.net_id == fnid]
            fvias = [v for v in pcb_data.vias if v.net_id == fnid]
            # Codex P23-H4 & P23-H5: pcb_data carries the complete board-wide typed
            # zone-scoped maps (_PAIR/_VIA/_TRK/_PAD) for ALL pours & ALL nets!
            try:
                if not _preverify_foreign_fill_models(fzones, hc_override=eff_hc):
                    return None
                return check_net_connectivity(
                    fnid, fsegs, fvias, fpads, fzones, pcb_data=pcb_data,
                    strict_fill_models=True, hole_clearance=eff_hc,
                )
            except Exception:
                return None

        def _validate_complete_candidate(
            net_id: int, z, cand_segs: List[Segment], cand_vias: List[Via],
        ) -> bool:
            if not cand_segs and not cand_vias:
                return False
            try:
                from sense_branch import (
                    protected_branches as _sb_prot_v,
                    shipped_reason as _sb_shipped_v,
                )
                sb_list = list(_sb_prot_v(pcb_data, net_id) or ())
                sb_before = {id(_sb): _sb_shipped_v(pcb_data, _sb) for _sb in sb_list}
            except Exception:
                return False

            # Codex P2-M6: pass BOTH canonical nc_map and eff_hc explicitly!
            if find_starved_foreign_thermals_by_route(
                pcb_data, cand_segs, cand_vias, {net_id},
                check_isolated_islands=True,
                net_clearances=nc_map,
                hole_clearance=eff_hc,
            ):
                return False

            cand_boxes = []
            for cv in cand_vias:
                vr = float(cv.size or 0.0) * 0.5
                cand_boxes.append((cu_set, cv.x - vr, cv.y - vr, cv.x + vr, cv.y + vr))
            for cs in cand_segs:
                sr = float(cs.width or 0.0) * 0.5
                cand_boxes.append(({cs.layer}, min(cs.start_x, cs.end_x) - sr, min(cs.start_y, cs.end_y) - sr,
                                   max(cs.start_x, cs.end_x) + sr, max(cs.start_y, cs.end_y) + sr))

            affected_fnets: Set[int] = set()
            for fnid, zboxes in zone_bboxes_by_net.items():
                if fnid == net_id:
                    continue
                for zly, zx0, zy0, zx1, zy1 in zboxes:
                    hit = False
                    for c_lyrs, cx0, cy0, cx1, cy1 in cand_boxes:
                        if zly in c_lyrs and not (cx1 < zx0 or cx0 > zx1 or cy1 < zy0 or cy0 > zy1):
                            hit = True
                            break
                    if hit:
                        affected_fnets.add(fnid)
                        break

            _cand_has_v = bool(cand_vias)
            _cand_s_lyrs = {cs.layer for cs in cand_segs}
            fnet_before: Dict[int, dict] = {}
            fmode0_before: List[Tuple[int, object]] = []
            for fnid in affected_fnets:
                fzones = zones_by_net.get(fnid, ())
                if not fzones:
                    continue
                fpads = pcb_data.pads_by_net.get(fnid, ()) or ()
                if len(fpads) >= 2:
                    res_b = _check_foreign_net_conn_strict(
                        fnid, fzones, net_id,
                        cand_has_vias=_cand_has_v, cand_seg_layers=_cand_s_lyrs,
                    )
                    if res_b is None:
                        return False
                    fnet_before[fnid] = res_b
                # Codex P59-H1: also snapshot existing anchor status of EVERY affected
                # foreign mode-0 poured zone (even 1-pad or 2-pad nets whose pads stay
                # connected without the zone!), so a new anchor NEVER severs an existing
                # foreign plane's anchor!
                for _fz in fzones:
                    if (getattr(_fz, 'island_removal_mode', 0) or 0) != 0:
                        continue
                    # Codex P60-H1: check ALL layers of affected foreign nets (not only
                    # `_cand_s_lyrs`), because carving a foreign pour on layer A can sever
                    # the cross-layer via/pour path anchoring a foreign mode-0 zone on layer B!
                    _fm_fzb = _get_cached_zone_model(pcb_data, _fz, nc_map, eff_hc, committed_models_cache)
                    # Codex P61-H3: fail closed if pre-existing foreign fill model cannot be
                    # constructed; only skip when validly built and established to be empty!
                    if _fm_fzb is None or not getattr(_fm_fzb, 'ok', False):
                        return False
                    if not (_fm_fzb.labels > 0).any():
                        continue
                    _fcp_b, _fcv_b, _fcs_b, _fcoz_b = _pad_connected_copper_graph(
                        pcb_data, fnid, cu_layers, exclude_zone=_fz,
                        nc_map=nc_map, hole_clearance=eff_hc,
                        zone_models_cache=committed_models_cache,
                        fp_modes=fp_modes, pad_modes_occ=pad_modes_occ,
                        pad_modes_uuid=pad_modes_uuid, pad_occ=pad_occ,
                    )
                    if _fcp_b and _zone_has_pad_connected_anchor(
                        pcb_data, _fz, _fm_fzb, _fcp_b, _fcv_b, _fcs_b, _fcoz_b, cu_layers,
                        fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ,
                        nc_map=nc_map, hole_clearance=eff_hc,
                    ):
                        fmode0_before.append((fnid, _fz))

            # Codex P25-H2: compute concrete Via-Zone clearances for proposed vias
            # so tentative fill models carve affected foreign zones accurately!
            _tent_via_obj_adds = []
            _tent_hole_obj_adds = []
            if (_has_concrete_rules or _has_hc_rules) and cand_vias and _seen_zk_top:
                for _cv_t in cand_vias:
                    _cv_nid = getattr(_cv_t, 'net_id', 0) or 0
                    _cv_it = _rules_live.item_for_via(_cv_t, cu_layers)
                    for _zk_t in _seen_zk_top:
                        _zn_t, _zl_t = _zk_t
                        if _zn_t == _cv_nid:
                            continue
                        _z_it_t = _rules_live.item_for_net(_zn_t, 'zone', _zl_t)
                        if _has_concrete_rules:
                            _cv_r_t = _concrete_rule_clr(_cv_it, _z_it_t, _zl_t)
                            _fl_cv_t = max(
                                float(nc_map.get(_cv_nid, 0.0)),
                                float(_board_z_pair.get(_zk_t, {}).get(_cv_nid, 0.0)),
                                float(_board_z_via.get(_zk_t, {}).get(_cv_nid, 0.0)),
                            )
                            if _cv_r_t > _fl_cv_t + 1e-9:
                                _tent_via_obj_adds.append((_zk_t, id(_cv_t), _cv_r_t))
                        if _has_hc_rules and (getattr(_cv_t, 'drill', 0.0) or 0.0) > 0.0:
                            _hv_r_t = _rule_min_of('hole_clearance', _z_it_t, _cv_it, _zl_t)
                            if _hv_r_t > eff_hc + 1e-9:
                                _tent_hole_obj_adds.append((_zk_t, id(_cv_t), _hv_r_t))

            n_s0, n_v0 = len(pcb_data.segments), len(pcb_data.vias)
            saved_ep = int(getattr(pcb_data, '_copper_epoch', 0) or 0)
            _had_vo_pre = hasattr(pcb_data, _PFM_VIAOBJ_ATTR_TOP)
            _had_ho_pre = hasattr(pcb_data, _PFM_HOLEOBJ_ATTR_TOP)
            ok = True
            # Codex P54-H1: establish rollback try/finally BEFORE the very first
            # tentative mutation so exceptions in _higher_pours() or cache setup
            # NEVER leave rejected candidate copper installed on live pcb_data!
            try:
                if _tent_via_obj_adds:
                    for _zk_t, _vid_t, _cv_r_t in _tent_via_obj_adds:
                        _board_z_via_obj.setdefault(_zk_t, {})[_vid_t] = _cv_r_t
                    setattr(pcb_data, _PFM_VIAOBJ_ATTR_TOP, _board_z_via_obj)
                    _installed_any_typed_pfm = True
                if _tent_hole_obj_adds:
                    for _zk_t, _vid_t, _hv_r_t in _tent_hole_obj_adds:
                        _board_z_hole_obj.setdefault(_zk_t, {})[_vid_t] = _hv_r_t
                    setattr(pcb_data, _PFM_HOLEOBJ_ATTR_TOP, _board_z_hole_obj)
                    _installed_any_typed_pfm = True
                pcb_data.segments.extend(cand_segs)
                pcb_data.vias.extend(cand_vias)
                _bump_copper_epoch(pcb_data)
                from plane_fill_model import _higher_pours as _pfm_higher_pours
                _tent_ep = int(getattr(pcb_data, '_copper_epoch', 0) or 0)
                tentative_cache: dict = {'_epoch': _tent_ep}
                for _cz in zones_by_net.get(net_id, ()):
                    _cm = committed_models_cache.get(id(_cz))
                    if _cm is not None and not _pfm_higher_pours(pcb_data, _cz, net_clearances=nc_map):
                        tentative_cache[id(_cz)] = _cm
                if sb_list:
                    for _sb in sb_list:
                        if _sb_shipped_v(pcb_data, _sb) != sb_before[id(_sb)]:
                            ok = False
                            break
                if ok:
                    for fnid, res_b in fnet_before.items():
                        fzones = zones_by_net.get(fnid, ())
                        res_a = _check_foreign_net_conn_strict(
                            fnid, fzones, net_id,
                            cand_has_vias=_cand_has_v, cand_seg_layers=_cand_s_lyrs,
                        )
                        if res_a is None or _partition_regressed(res_b, res_a):
                            ok = False
                            break
                if ok and fmode0_before:
                    for _fnid_m0, _fz_m0 in fmode0_before:
                        _fm_fza = _get_cached_zone_model(pcb_data, _fz_m0, nc_map, eff_hc, tentative_cache)
                        if _fm_fza is None or not getattr(_fm_fza, 'ok', False) or not (_fm_fza.labels > 0).any():
                            # Codex P60-H2: complete disappearance of a previously anchored
                            # foreign mode-0 pour MUST reject the candidate!
                            ok = False
                            break
                        _fcp_a, _fcv_a, _fcs_a, _fcoz_a = _pad_connected_copper_graph(
                            pcb_data, _fnid_m0, cu_layers, exclude_zone=_fz_m0,
                            nc_map=nc_map, hole_clearance=eff_hc,
                            zone_models_cache=tentative_cache,
                            fp_modes=fp_modes, pad_modes_occ=pad_modes_occ,
                            pad_modes_uuid=pad_modes_uuid, pad_occ=pad_occ,
                        )
                        if not _fcp_a or not _zone_has_pad_connected_anchor(
                            pcb_data, _fz_m0, _fm_fza, _fcp_a, _fcv_a, _fcs_a, _fcoz_a, cu_layers,
                            fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ,
                            nc_map=nc_map, hole_clearance=eff_hc,
                        ):
                            ok = False
                            break
                if ok:
                    fm_post = _get_cached_zone_model(pcb_data, z, nc_map, eff_hc, tentative_cache)
                    if fm_post is None or not getattr(fm_post, 'ok', False) or not (fm_post.labels > 0).any():
                        ok = False
                    else:
                        cp2, cv2, cs2, coz2 = _pad_connected_copper_graph(
                            pcb_data, net_id, cu_layers, exclude_zone=z,
                            nc_map=nc_map, hole_clearance=eff_hc,
                            zone_models_cache=tentative_cache,
                            fp_modes=fp_modes, pad_modes_occ=pad_modes_occ,
                            pad_modes_uuid=pad_modes_uuid, pad_occ=pad_occ,
                            exclude_sense_branches=True,
                        )
                        if not _zone_has_pad_connected_anchor(
                            pcb_data, z, fm_post, cp2, cv2, cs2, coz2, cu_layers,
                            fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ,
                            nc_map=nc_map, hole_clearance=eff_hc,
                        ):
                            ok = False
            finally:
                if _tent_via_obj_adds:
                    for _zk_t, _vid_t, _ in _tent_via_obj_adds:
                        _zm_t = _board_z_via_obj.get(_zk_t)
                        if _zm_t is not None:
                            _zm_t.pop(_vid_t, None)
                            if not _zm_t:
                                _board_z_via_obj.pop(_zk_t, None)
                    if not _board_z_via_obj and not _had_vo_pre:
                        try:
                            if hasattr(pcb_data, _PFM_VIAOBJ_ATTR_TOP):
                                delattr(pcb_data, _PFM_VIAOBJ_ATTR_TOP)
                        except Exception:
                            pass
                if _tent_hole_obj_adds:
                    for _zk_t, _vid_t, _ in _tent_hole_obj_adds:
                        _zhm_t = _board_z_hole_obj.get(_zk_t)
                        if _zhm_t is not None:
                            _zhm_t.pop(_vid_t, None)
                            if not _zhm_t:
                                _board_z_hole_obj.pop(_zk_t, None)
                    if not _board_z_hole_obj and not _had_ho_pre:
                        try:
                            if hasattr(pcb_data, _PFM_HOLEOBJ_ATTR_TOP):
                                delattr(pcb_data, _PFM_HOLEOBJ_ATTR_TOP)
                        except Exception:
                            pass
                del pcb_data.segments[n_s0:]
                del pcb_data.vias[n_v0:]
                try:
                    pcb_data._copper_epoch = saved_ep
                except Exception:
                    pass
            return ok

        def _try_bridge_segs(ax: float, ay: float, tx: float, ty: float,
                             sw: float, layer: str, net_id: int) -> Optional[List[Segment]]:
            if not tracks_allowed_by_size or layer not in routable_set:
                return None
            if math.hypot(tx - ax, ty - ay) < 1e-5:
                return None
            if _seg_is_strictly_legal(ax, ay, tx, ty, sw, layer, net_id):
                return [Segment(start_x=round(float(ax), 6), start_y=round(float(ay), 6), end_x=round(float(tx), 6), end_y=round(float(ty), 6), width=round(float(sw), 6), layer=layer, net_id=net_id)]
            for mx, my in ((tx, ay), (ax, ty)):
                if (_seg_is_strictly_legal(ax, ay, mx, my, sw, layer, net_id)
                        and _seg_is_strictly_legal(mx, my, tx, ty, sw, layer, net_id)):
                    segs_out = []
                    if math.hypot(mx - ax, my - ay) >= 1e-5:
                        segs_out.append(Segment(start_x=round(float(ax), 6), start_y=round(float(ay), 6), end_x=round(float(mx), 6), end_y=round(float(my), 6), width=round(float(sw), 6), layer=layer, net_id=net_id))
                    if math.hypot(tx - mx, ty - my) >= 1e-5:
                        segs_out.append(Segment(start_x=round(float(mx), 6), start_y=round(float(my), 6), end_x=round(float(tx), 6), end_y=round(float(ty), 6), width=round(float(sw), 6), layer=layer, net_id=net_id))
                    if segs_out:
                        return segs_out
            return None

        staged_vias: List[Via] = []
        staged_segs: List[Segment] = []
        staged_recs: List[Dict] = []
        unresolved_recs: List[Dict] = []
        ungradable_recs: List[Dict] = []

        for znet, zname, z in cand_zones:
            fm = _get_cached_zone_model(pcb_data, z, nc_map, eff_hc, committed_models_cache)
            if fm is None or not getattr(fm, 'ok', False):
                ungradable_recs.append({
                    'net': zname, 'layer': z.layer, 'zone_uuid': getattr(z, 'uuid', ''),
                })
                continue
            if not (fm.labels > 0).any():
                continue

            try:
                conn_pads, conn_vias, conn_segs, conn_other_zones = _pad_connected_copper_graph(
                    pcb_data, znet, cu_layers, exclude_zone=z,
                    nc_map=nc_map, hole_clearance=eff_hc, zone_models_cache=committed_models_cache,
                    fp_modes=fp_modes, pad_modes_occ=pad_modes_occ,
                    pad_modes_uuid=pad_modes_uuid, pad_occ=pad_occ,
                    exclude_sense_branches=True,
                )
            except Exception as _sb_g_err:
                ungradable_recs.append({
                    'net': zname, 'layer': z.layer, 'zone_uuid': getattr(z, 'uuid', ''),
                    'reason': f'sense_graph_error: {type(_sb_g_err).__name__}: {_sb_g_err}',
                })
                continue
            if not conn_pads:
                unresolved_recs.append({
                    'net': zname, 'layer': z.layer, 'zone_uuid': getattr(z, 'uuid', ''),
                    'reason': 'no_pads',
                })
                continue
            if _zone_has_pad_connected_anchor(
                pcb_data, z, fm, conn_pads, conn_vias, conn_segs, conn_other_zones, cu_layers,
                fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ,
                nc_map=nc_map, hole_clearance=eff_hc,
            ):
                continue

            # Codex P2-M5 & P5-M2: resolve per-net via dimensions across full copper span;
            # if via sizing is illegal under strict_sizes, disable via-dependent tiers ONLY
            # so legal same-layer bridges (0 vias) can still succeed!
            _via_lookup_errs: List[str] = []
            _trk_lookup_errs: List[str] = []
            net_via_pair = _resolve_candidate_via(
                eff_cfg, znet, eff_vsize, eff_vdrill,
                layer=z.layer, layers=cu_layers, strict_sizes=strict_sz,
                error_out=_via_lookup_errs,
                preserve_board_mins=preserve_board_mins, n_cu_layers=len(cu_layers),
            )
            can_place_via = net_via_pair is not None
            z_vsize, z_vdrill = net_via_pair if can_place_via else (eff_vsize, eff_vdrill)

            labels = fm.labels
            uniq, counts = np.unique(labels[labels > 0], return_counts=True)
            order = np.argsort(-counts)
            top_comps = [int(uniq[i]) for i in order[:8]]
            zlayer = z.layer
            accepted = None

            try:
                for comp_id in top_comps:
                    xs_c, ys_c = np.where(labels == comp_id)
                    if xs_c.size == 0:
                        continue
                    cx0 = fm.x0 + (float(xs_c.min()) + 0.5) * fm.cell
                    cx1 = fm.x0 + (float(xs_c.max()) + 0.5) * fm.cell
                    cy0 = fm.y0 + (float(ys_c.min()) + 0.5) * fm.cell
                    cy1 = fm.y0 + (float(ys_c.max()) + 0.5) * fm.cell

                    # Tier 1: Zero-track vertical via drop on existing pad-connected trace crossing comp
                    for s in (conn_segs if can_place_via else ()):
                        if s.layer == zlayer:
                            continue
                        if (max(s.start_x, s.end_x) < cx0 - fm.cell or min(s.start_x, s.end_x) > cx1 + fm.cell
                                or max(s.start_y, s.end_y) < cy0 - fm.cell or min(s.start_y, s.end_y) > cy1 + fm.cell):
                            continue
                        slen = math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                        n_samp = max(2, min(64, int(math.ceil(slen / 0.25)) + 1))
                        for k in range(n_samp):
                            t = k / max(1, n_samp - 1)
                            vx = s.start_x + (s.end_x - s.start_x) * t
                            vy = s.start_y + (s.end_y - s.start_y) * t
                            if not (cx0 - fm.cell <= vx <= cx1 + fm.cell and cy0 - fm.cell <= vy <= cy1 + fm.cell):
                                continue
                            if not _via_is_strictly_legal(vx, vy, z_vsize, z_vdrill, znet, fm, comp_id, z):
                                continue
                            cand_v = Via(x=round(float(vx), 6), y=round(float(vy), 6), size=round(float(z_vsize), 6), drill=round(float(z_vdrill), 6), layers=list(via_layers), net_id=znet)
                            if _validate_complete_candidate(znet, z, [], [cand_v]):
                                accepted = (
                                    [], [cand_v],
                                    {
                                        'net': zname, 'layer': zlayer,
                                        'zone_uuid': getattr(z, 'uuid', ''),
                                        'x': round(vx, 4), 'y': round(vy, 4), 'mode': 'via_drop',
                                    },
                                )
                                break
                        if accepted is not None:
                            break
                    if accepted is not None:
                        break

                    if not tracks_allowed_by_size or not routable_cu:
                        continue

                    anchor_pts_by_layer: Dict[str, List[Tuple[float, float]]] = {}
                    for p in conn_pads:
                        px, py = float(p.global_x), float(p.global_y)
                        plyrs = cu_layers if pad_is_plated_through(p) else expand_pad_layers(
                            tuple(getattr(p, 'layers', None) or ()), cu_layers
                        )
                        for pl in plyrs:
                            if pl in routable_set:
                                anchor_pts_by_layer.setdefault(pl, []).append((px, py))
                    for v in conn_vias:
                        for pl in routable_cu:
                            if via_on_layer(v, pl):
                                anchor_pts_by_layer.setdefault(pl, []).append((float(v.x), float(v.y)))
                    for s in conn_segs:
                        if s.layer in routable_set:
                            anchor_pts_by_layer.setdefault(s.layer, []).append((float(s.start_x), float(s.start_y)))
                            anchor_pts_by_layer.setdefault(s.layer, []).append((float(s.end_x), float(s.end_y)))

                    for lyr in list(anchor_pts_by_layer.keys()):
                        seen_a = set()
                        dedup = []
                        for ax, ay in anchor_pts_by_layer[lyr]:
                            ak = (round(ax, 2), round(ay, 2))
                            if ak not in seen_a:
                                seen_a.add(ak)
                                dedup.append((ax, ay))
                        anchor_pts_by_layer[lyr] = dedup

                    all_anchors = [pt for pts in anchor_pts_by_layer.values() for pt in pts]
                    if not all_anchors:
                        continue

                    stride = max(1, xs_c.size // 128)
                    samp_x = fm.x0 + (xs_c[::stride].astype(np.float64) + 0.5) * fm.cell
                    samp_y = fm.y0 + (ys_c[::stride].astype(np.float64) + 0.5) * fm.cell
                    if len(all_anchors) > 256:
                        bcx, bcy = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)
                        rank_anchors = sorted(all_anchors, key=lambda pt: (pt[0] - bcx) ** 2 + (pt[1] - bcy) ** 2)[:256]
                    else:
                        rank_anchors = all_anchors
                    anch_arr = np.array(rank_anchors, dtype=np.float64)
                    dx = samp_x[:, None] - anch_arr[None, :, 0]
                    dy = samp_y[:, None] - anch_arr[None, :, 1]
                    min_d2 = (dx * dx + dy * dy).min(axis=1)
                    t_order = np.argsort(min_d2)[:24]
                    targets = [(float(samp_x[i]), float(samp_y[i])) for i in t_order]

                    same_lyr_anchors = anchor_pts_by_layer.get(zlayer, ()) if zlayer in routable_set else ()
                    if same_lyr_anchors and not _trk_lookup_errs:
                        w_same = _resolve_candidate_width(eff_cfg, znet, zlayer, eff_min_w, strict_sz, error_out=_trk_lookup_errs, preserve_board_mins=preserve_board_mins, n_cu_layers=len(cu_layers))
                        if w_same is not None:
                            for tx, ty in targets:
                                if fm.query_component(tx, ty) != comp_id:
                                    continue
                                near_a = sorted(same_lyr_anchors, key=lambda pt: (pt[0] - tx) ** 2 + (pt[1] - ty) ** 2)[:6]
                                for ax, ay in near_a:
                                    bridge = _try_bridge_segs(ax, ay, tx, ty, w_same, zlayer, znet)
                                    if bridge and _validate_complete_candidate(znet, z, bridge, []):
                                        accepted = (
                                            bridge, [],
                                            {
                                                'net': zname, 'layer': zlayer,
                                                'zone_uuid': getattr(z, 'uuid', ''),
                                                'x': round(tx, 4), 'y': round(ty, 4), 'mode': 'same_layer_bridge',
                                            },
                                        )
                                        break
                                if accepted is not None:
                                    break
                    if accepted is not None:
                        break

                    legal_via_targets = []
                    for tx, ty in (targets if can_place_via else ()):
                        if not _via_is_strictly_legal(tx, ty, z_vsize, z_vdrill, znet, fm, comp_id, z):
                            continue
                        if len(legal_via_targets) < 4:
                            legal_via_targets.append((tx, ty))
                        for lyr in routable_cu:
                            if lyr == zlayer:
                                continue
                            l_anchors = anchor_pts_by_layer.get(lyr, ())
                            if not l_anchors:
                                continue
                            if _trk_lookup_errs:
                                break
                            w_lyr = _resolve_candidate_width(eff_cfg, znet, lyr, eff_min_w, strict_sz, error_out=_trk_lookup_errs, preserve_board_mins=preserve_board_mins, n_cu_layers=len(cu_layers))
                            if w_lyr is None:
                                if _trk_lookup_errs:
                                    break
                                continue
                            near_a = sorted(l_anchors, key=lambda pt: (pt[0] - tx) ** 2 + (pt[1] - ty) ** 2)[:6]
                            for ax, ay in near_a:
                                bridge = _try_bridge_segs(ax, ay, tx, ty, w_lyr, lyr, znet)
                                if bridge:
                                    cand_v = Via(x=round(float(tx), 6), y=round(float(ty), 6), size=round(float(z_vsize), 6), drill=round(float(z_vdrill), 6), layers=list(via_layers), net_id=znet)
                                    if _validate_complete_candidate(znet, z, bridge, [cand_v]):
                                        accepted = (
                                            bridge, [cand_v],
                                            {
                                                'net': zname, 'layer': zlayer,
                                                'zone_uuid': getattr(z, 'uuid', ''),
                                                'x': round(tx, 4), 'y': round(ty, 4), 'mode': 'cross_layer_bridge',
                                            },
                                        )
                                        break
                            if accepted is not None:
                                break
                        if accepted is not None:
                            break
                    if accepted is not None:
                        break

                    # Tier 3: Fair round-robin A* guaranteeing >=1 attempt per viable layer (Codex P2-M3)
                    if legal_via_targets or same_lyr_anchors:
                        from routing_config import GridRouteConfig as _AstarCfg
                        from plane_obstacle_builder import build_routing_obstacle_map
                        from grid_router import GridRouter
                        from kicad_oracle import _merge_collinear

                        step = max(0.1, min(0.25, float(getattr(eff_cfg, 'grid_step', 0.2) or 0.2)))
                        coord_a = GridCoord(step)
                        per_layer_queues: List[List[tuple]] = []
                        if same_lyr_anchors:
                            q_same = []
                            for tx, ty in targets[:4]:
                                near_a = sorted(same_lyr_anchors, key=lambda pt: (pt[0] - tx) ** 2 + (pt[1] - ty) ** 2)[:2]
                                for ax, ay in near_a:
                                    q_same.append((zlayer, ax, ay, tx, ty, False))
                            if q_same:
                                per_layer_queues.append(q_same)
                        for lyr in routable_cu:
                            if lyr == zlayer:
                                continue
                            l_anch = anchor_pts_by_layer.get(lyr, ())
                            if not l_anch or not legal_via_targets:
                                continue
                            q_lyr = []
                            for tx, ty in legal_via_targets[:4]:
                                ax, ay = min(l_anch, key=lambda pt: (pt[0] - tx) ** 2 + (pt[1] - ty) ** 2)
                                q_lyr.append((lyr, ax, ay, tx, ty, True))
                            if q_lyr:
                                per_layer_queues.append(q_lyr)

                        attempt_cap = max(12, len(per_layer_queues) * 2)
                        route_attempts = []
                        max_q = max((len(q) for q in per_layer_queues), default=0)
                        for qi in range(max_q):
                            for q in per_layer_queues:
                                if qi < len(q):
                                    route_attempts.append(q[qi])
                            if len(route_attempts) >= attempt_cap:
                                break

                        obs_by_layer = {}
                        for r_lyr, ax, ay, tx, ty, need_via in route_attempts[:attempt_cap]:
                            if _trk_lookup_errs:
                                break
                            w_r = _resolve_candidate_width(eff_cfg, znet, r_lyr, eff_min_w, strict_sz, error_out=_trk_lookup_errs, preserve_board_mins=preserve_board_mins, n_cu_layers=len(cu_layers))
                            if w_r is None:
                                if _trk_lookup_errs:
                                    break
                                continue
                            obs = obs_by_layer.get(r_lyr)
                            if obs is None:
                                acfg = _AstarCfg(
                                    track_width=w_r,
                                    clearance=effective_pair_clearance(
                                        eff_cfg, pcb_data, znet, 0, layer=r_lyr, kind='layer', base=eff_clr
                                    ),
                                    via_size=z_vsize,
                                    via_drill=z_vdrill,
                                    grid_step=step,
                                    layers=[r_lyr],
                                    layer_costs=[1.0],
                                    board_edge_clearance=eff_edge,
                                    hole_clearance=eff_hc,
                                    hole_to_hole_clearance=eff_h2h,
                                    same_net_pad_clearance=eff_snpc,
                                    net_clearances=dict(nc_map),
                                    layer_clearances=dict(eff_cfg.layer_clearances or {}),
                                    track_clearances=dict(eff_cfg.track_clearances or {}),
                                    keepout_enabled=eff_cfg.keepout_enabled,
                                    keepout_layer=eff_cfg.keepout_layer,
                                    pour_barriers=list(pour_barriers),
                                )
                                if _has_concrete_rules and pour_barriers:
                                    _cs_pb_t3 = _rules_live.item_for_net(znet, 'track', r_lyr)
                                    _t3_pbs = []
                                    for _b_t3 in pour_barriers:
                                        _b_cp = dict(_b_t3)
                                        if _b_cp.get('layer') == r_lyr:
                                            _bn_t3 = name_to_id.get(_b_cp.get('net'))
                                            if _bn_t3 != znet:
                                                _bn_id = 0 if _bn_t3 is None else int(_bn_t3)
                                                _rc_b = _concrete_rule_clr(
                                                    _cs_pb_t3, _rules_live.item_for_net(_bn_id, 'zone', r_lyr), r_lyr
                                                )
                                                _b_cp['clearance'] = max(float(_b_cp.get('clearance') or 0.0), _rc_b)
                                        _t3_pbs.append(_b_cp)
                                    acfg.pour_barriers = _t3_pbs
                                obs = build_routing_obstacle_map(pcb_data, acfg, znet, r_lyr, verbose=False)
                                if pour_barriers:
                                    from obstacle_map import add_pour_barrier_obstacles as _apbo_t3
                                    _apbo_t3(obs, pcb_data, acfg)
                                if _has_concrete_rules:
                                    # Codex P32-M4: stamp candidate-specific concrete clearance
                                    # inflations for foreign segments, vias, and pads on `r_lyr`
                                    # so Tier 3 A* routes cleanly around concrete clearances!
                                    _cs_t3 = _rules_live.item_for_net(znet, 'track', r_lyr)
                                    _hw_t3 = w_r * 0.5
                                    _cush_t3 = step * 0.5
                                    _ac_base = float(acfg.clearance or 0.0)
                                    _conc_cells = []
                                    for _s_t3 in (pcb_data.segments or ()):
                                        if _s_t3.layer != r_lyr or _s_t3.net_id == znet:
                                            continue
                                        _rc_s3 = _concrete_rule_clr(_cs_t3, _rules_live.item_for_segment(_s_t3), r_lyr)
                                        if _rc_s3 <= _ac_base + 1e-9:
                                            continue
                                        _rad_s3 = _hw_t3 + float(_s_t3.width or 0.0) * 0.5 + _rc_s3 + _cush_t3
                                        _gx0, _gy0 = coord_a.to_grid(min(_s_t3.start_x, _s_t3.end_x) - _rad_s3, min(_s_t3.start_y, _s_t3.end_y) - _rad_s3)
                                        _gx1, _gy1 = coord_a.to_grid(max(_s_t3.start_x, _s_t3.end_x) + _rad_s3, max(_s_t3.start_y, _s_t3.end_y) + _rad_s3)
                                        for _gx in range(_gx0, _gx1 + 1):
                                            _cx = _gx * step
                                            for _gy in range(_gy0, _gy1 + 1):
                                                if point_to_segment_distance(_cx, _gy * step, _s_t3.start_x, _s_t3.start_y, _s_t3.end_x, _s_t3.end_y) <= _rad_s3:
                                                    _conc_cells.append((_gx, _gy))
                                    for _v_t3 in (pcb_data.vias or ()):
                                        if _v_t3.net_id == znet:
                                            continue
                                        _vi_t3 = _rules_live.item_for_via(_v_t3, cu_layers)
                                        if r_lyr not in _vi_t3.layers:
                                            continue
                                        _rc_v3 = _concrete_rule_clr(_cs_t3, _vi_t3, r_lyr)
                                        if _rc_v3 <= _ac_base + 1e-9:
                                            continue
                                        _rad_v3 = _hw_t3 + float(_v_t3.size or 0.0) * 0.5 + _rc_v3 + _cush_t3
                                        _r2_v3 = _rad_v3 * _rad_v3
                                        _gx0, _gy0 = coord_a.to_grid(_v_t3.x - _rad_v3, _v_t3.y - _rad_v3)
                                        _gx1, _gy1 = coord_a.to_grid(_v_t3.x + _rad_v3, _v_t3.y + _rad_v3)
                                        for _gx in range(_gx0, _gx1 + 1):
                                            _dx = _gx * step - _v_t3.x
                                            _dx2 = _dx * _dx
                                            for _gy in range(_gy0, _gy1 + 1):
                                                _dy = _gy * step - _v_t3.y
                                                if _dx2 + _dy * _dy <= _r2_v3:
                                                    _conc_cells.append((_gx, _gy))
                                    for _pn_t3, _pl_t3 in (pcb_data.pads_by_net or {}).items():
                                        if _pn_t3 == znet:
                                            continue
                                        for _op_t3 in (_pl_t3 or ()):
                                            _pi_t3 = _rules_live.item_for_pad(_op_t3, r_lyr)
                                            if r_lyr not in _pi_t3.layers:
                                                continue
                                            _rc_p3 = _concrete_rule_clr(_cs_t3, _pi_t3, r_lyr)
                                            if _rc_p3 <= _ac_base + 1e-9:
                                                continue
                                            _rad_p3 = _hw_t3 + _rc_p3 + _cush_t3
                                            _px0, _py0, _px1, _py1 = _pad_copper_bbox(_op_t3)
                                            _gx0, _gy0 = coord_a.to_grid(_px0 - _rad_p3, _py0 - _rad_p3)
                                            _gx1, _gy1 = coord_a.to_grid(_px1 + _rad_p3, _py1 + _rad_p3)
                                            for _gx in range(_gx0, _gx1 + 1):
                                                _cx = _gx * step
                                                for _gy in range(_gy0, _gy1 + 1):
                                                    if point_to_pad_distance(_cx, _gy * step, _op_t3, layer=r_lyr) <= _rad_p3:
                                                        _conc_cells.append((_gx, _gy))
                                    if _conc_cells:
                                        import numpy as _np_t3
                                        obs.add_blocked_cells_layer_batch(
                                            _np_t3.asarray(list(set(_conc_cells)), dtype=_np_t3.int32), 0
                                        )
                                obs_by_layer[r_lyr] = obs
                            if hasattr(obs, 'clear_source_target_cells'):
                                obs.clear_source_target_cells()
                            sgx, sgy = coord_a.to_grid(ax, ay)
                            tgx, tgy = coord_a.to_grid(tx, ty)
                            obs.add_source_target_cell(sgx, sgy, 0)
                            obs.add_source_target_cell(tgx, tgy, 0)
                            gr = GridRouter(via_cost=100000, h_weight=1.5, turn_cost=100)
                            if hasattr(gr, 'route_path_only'):
                                path, _iters = gr.route_path_only(
                                    obs, [(sgx, sgy, 0)], [(tgx, tgy, 0)], 40000,
                                    False, 0, None, None, 0, 0,
                                )
                            else:
                                path, _iters, _ = gr.route_with_frontier(
                                    obs, [(sgx, sgy, 0)], [(tgx, tgy, 0)], 40000,
                                    False, 0, None, None, 0, 0,
                                )
                            if not path or len(path) < 2:
                                continue
                            raw_pts = [(ax, ay, r_lyr)]
                            for gx, gy, _l in path[1:-1]:
                                fx, fy = coord_a.to_float(gx, gy)
                                raw_pts.append((fx, fy, r_lyr))
                            raw_pts.append((tx, ty, r_lyr))
                            merged = _merge_collinear(raw_pts)
                            cand_segs = []
                            segs_ok = True
                            for idx_m in range(len(merged) - 1):
                                x1, y1, _ = merged[idx_m]
                                x2, y2, _ = merged[idx_m + 1]
                                if math.hypot(x2 - x1, y2 - y1) < 1e-5:
                                    continue
                                if not _seg_is_strictly_legal(x1, y1, x2, y2, w_r, r_lyr, znet):
                                    segs_ok = False
                                    break
                                cand_segs.append(Segment(start_x=round(float(x1), 6), start_y=round(float(y1), 6), end_x=round(float(x2), 6), end_y=round(float(y2), 6),
                                                         width=round(float(w_r), 6), layer=r_lyr, net_id=znet))
                            if not segs_ok or not cand_segs:
                                continue
                            cand_vias = (
                                [Via(x=round(float(tx), 6), y=round(float(ty), 6), size=round(float(z_vsize), 6), drill=round(float(z_vdrill), 6), layers=list(via_layers), net_id=znet)]
                                if need_via else []
                            )
                            if _validate_complete_candidate(znet, z, cand_segs, cand_vias):
                                accepted = (
                                    cand_segs, cand_vias,
                                    {
                                        'net': zname, 'layer': zlayer,
                                        'zone_uuid': getattr(z, 'uuid', ''),
                                        'x': round(tx, 4), 'y': round(ty, 4),
                                        'mode': 'astar_via' if need_via else 'astar_same_layer',
                                    },
                                )
                                break
                    if accepted is not None or (_trk_lookup_errs and not can_place_via):
                        break
            except Exception as _z_rule_err:
                # Codex P53-M1: resolver failures fail closed per zone instead of
                # dropping mandatory DRU constraints or crashing silently!
                accepted = None
                ungradable_recs.append({
                    'net': zname, 'layer': zlayer, 'zone_uuid': getattr(z, 'uuid', ''),
                    'reason': f'rule_resolution_error: {type(_z_rule_err).__name__}: {_z_rule_err}',
                })
                continue

            if accepted is not None:
                c_segs, c_vias, rec = accepted
                if (_has_concrete_rules or _has_hc_rules) and c_vias and _seen_zk_top:
                    _added_vo_c = False
                    _added_ho_c = False
                    for _cv_c in c_vias:
                        _cv_nid_c = getattr(_cv_c, 'net_id', 0) or 0
                        _cv_it_c = _rules_live.item_for_via(_cv_c, cu_layers)
                        for _zk_c in _seen_zk_top:
                            _zn_c, _zl_c = _zk_c
                            if _zn_c == _cv_nid_c:
                                continue
                            _z_it_c = _rules_live.item_for_net(_zn_c, 'zone', _zl_c)
                            if _has_concrete_rules:
                                _cv_r_c = _concrete_rule_clr(_cv_it_c, _z_it_c, _zl_c)
                                _fl_cv_c = max(
                                    float(nc_map.get(_cv_nid_c, 0.0)),
                                    float(_board_z_pair.get(_zk_c, {}).get(_cv_nid_c, 0.0)),
                                    float(_board_z_via.get(_zk_c, {}).get(_cv_nid_c, 0.0)),
                                )
                                if _cv_r_c > _fl_cv_c + 1e-9:
                                    _board_z_via_obj.setdefault(_zk_c, {})[id(_cv_c)] = _cv_r_c
                                    _added_vo_c = True
                            if _has_hc_rules and (getattr(_cv_c, 'drill', 0.0) or 0.0) > 0.0:
                                _hv_r_c = _rule_min_of('hole_clearance', _z_it_c, _cv_it_c, _zl_c)
                                if _hv_r_c > eff_hc + 1e-9:
                                    _board_z_hole_obj.setdefault(_zk_c, {})[id(_cv_c)] = _hv_r_c
                                    _added_ho_c = True
                    if _added_vo_c:
                        setattr(pcb_data, _PFM_VIAOBJ_ATTR_TOP, _board_z_via_obj)
                        _installed_any_typed_pfm = True
                    if _added_ho_c:
                        setattr(pcb_data, _PFM_HOLEOBJ_ATTR_TOP, _board_z_hole_obj)
                        _installed_any_typed_pfm = True
                pcb_data.segments.extend(c_segs)
                pcb_data.vias.extend(c_vias)
                _bump_copper_epoch(pcb_data)
                from plane_fill_model import _higher_pours as _pfm_hp_c
                _new_ep = int(getattr(pcb_data, '_copper_epoch', 0) or 0)
                _kept_cm = {'_epoch': _new_ep}
                for _cz_n, _cz_list in zones_by_net.items():
                    if _cz_n == znet:
                        for _cz in _cz_list:
                            _cm = committed_models_cache.get(id(_cz))
                            if _cm is not None and not _pfm_hp_c(pcb_data, _cz, net_clearances=nc_map):
                                _kept_cm[id(_cz)] = _cm
                committed_models_cache.clear()
                committed_models_cache.update(_kept_cm)
                sp_state['built'] = False
                seg_checker_box[0] = None
                staged_segs.extend(c_segs)
                staged_vias.extend(c_vias)
                staged_recs.append(rec)
            else:
                if _via_lookup_errs or _trk_lookup_errs:
                    _sz_err = _via_lookup_errs[0] if _via_lookup_errs else _trk_lookup_errs[0]
                    _sz_tag = 'via_size_lookup_error' if _via_lookup_errs else 'sizing_rule_resolution_error'
                    ungradable_recs.append({
                        'net': zname, 'layer': zlayer, 'zone_uuid': getattr(z, 'uuid', ''),
                        'reason': f'{_sz_tag}: {_sz_err}',
                    })
                else:
                    _urec = {'net': zname, 'layer': zlayer, 'zone_uuid': getattr(z, 'uuid', '')}
                    if not can_place_via:
                        _urec['reason'] = 'invalid_via_size'
                    unresolved_recs.append(_urec)

        # Codex P63-M2: if ANY zone encountered a fatal diagnostic (sizing,
        # rule-resolution, keepout, clearance-policy, or invalid_config), roll
        # back ALL staged anchors atomically so engine/GUI/standalone/CLI never
        # emit partial copper alongside a fatal refusal!
        _FATAL_UG_PREF = (
            'invalid_config', 'anchor_exception', 'clearance_policy_error',
            'routing_keepouts_error', 'keepout_parse_error',
            'via_size_lookup_error', 'sizing_rule_resolution_error',
            'rule_resolution_error', 'sense_graph_error',
        )
        _has_fatal_ug = any(
            isinstance(_ur, dict) and (
                bool(_ur.get('error'))
                or str(_ur.get('reason') or '').startswith(_FATAL_UG_PREF)
            )
            for _ur in ungradable_recs
        )
        if _has_fatal_ug:
            del pcb_data.segments[orig_n_segs:]
            del pcb_data.vias[orig_n_vias:]
            _bump_copper_epoch(pcb_data)
            out['segments'] = []
            out['vias'] = []
            out['anchored_zones'] = []
            out['unresolved_zones'] = []
            out['ungradable_zones'] = ungradable_recs
            committed_ok = True
            return out
        # Codex P66-H2 & P67-M3: stage narrowing events for BOTH delivered bridge
        # tracks AND delivered vias (diameter/drill) so file-publishing callers commit
        # them ONLY after disk publication succeeds (zero phantom rows on refusal!).
        _staged_nar_events = []
        try:
            for _ns_seg in staged_segs:
                _ns_nid = getattr(_ns_seg, 'net_id', 0) or 0
                _ns_lyr = getattr(_ns_seg, 'layer', '') or ''
                _ns_req = round(float(eff_cfg.get_net_track_width(_ns_nid, _ns_lyr)), 6)
                _ns_dlv = round(float(getattr(_ns_seg, 'width', 0.0) or 0.0), 6)
                if _ns_dlv > 0.0 and _ns_dlv < _ns_req - 1e-9:
                    _ns_nobj = nets_map.get(_ns_nid)
                    _ns_nname = getattr(_ns_nobj, 'name', None) if _ns_nobj is not None else None
                    _staged_nar_events.append({
                        'net_id': _ns_nid, 'kind': 'track_width',
                        'requested': _ns_req, 'delivered': _ns_dlv,
                        'site': 'unanchored zone bridge', 'count': 1, 'net_name': _ns_nname,
                    })
            for _nv_v in staged_vias:
                _nv_nid = getattr(_nv_v, 'net_id', 0) or 0
                _nv_req_s, _nv_req_d = eff_vsize, eff_vdrill
                if hasattr(eff_cfg, 'net_via'):
                    try:
                        _nv_req_s, _nv_req_d = eff_cfg.net_via(_nv_nid)
                        _nv_req_s, _nv_req_d = float(_nv_req_s), float(_nv_req_d)
                    except Exception:
                        pass
                _nv_req_s = round(float(_nv_req_s), 6)
                _nv_req_d = round(float(_nv_req_d), 6)
                _nv_dlv_s = round(float(getattr(_nv_v, 'size', 0.0) or 0.0), 6)
                _nv_dlv_d = round(float(getattr(_nv_v, 'drill', 0.0) or 0.0), 6)
                _nv_nobj = nets_map.get(_nv_nid)
                _nv_nname = getattr(_nv_nobj, 'name', None) if _nv_nobj is not None else None
                if _nv_dlv_s > 0.0 and _nv_dlv_s < _nv_req_s - 1e-9:
                    _staged_nar_events.append({
                        'net_id': _nv_nid, 'kind': 'via_diameter',
                        'requested': _nv_req_s, 'delivered': _nv_dlv_s,
                        'site': 'unanchored zone anchor via', 'count': 1, 'net_name': _nv_nname,
                    })
                if _nv_dlv_d > 0.0 and _nv_dlv_d < _nv_req_d - 1e-9:
                    _staged_nar_events.append({
                        'net_id': _nv_nid, 'kind': 'hole_size',
                        'requested': _nv_req_d, 'delivered': _nv_dlv_d,
                        'site': 'unanchored zone anchor via', 'count': 1, 'net_name': _nv_nname,
                    })
        except Exception:
            pass
        if _staged_nar_events:
            out['narrowing_events'] = _staged_nar_events
            if commit_narrowing_ledger:
                commit_narrowing_events(_staged_nar_events)
        out['segments'] = staged_segs
        out['vias'] = staged_vias
        out['anchored_zones'] = staged_recs
        out['unresolved_zones'] = unresolved_recs
        out['ungradable_zones'] = ungradable_recs
        committed_ok = True
        return out
    finally:
        if not committed_ok:
            del pcb_data.segments[orig_n_segs:]
            del pcb_data.vias[orig_n_vias:]
            _bump_copper_epoch(pcb_data)
        # Codex P23-H4/H5, P25-M2: restore exact attribute-presence state of typed zone maps
        for _t_an, _had_t, _prev_t in _saved_typed_pfm_attrs:
            if _had_t:
                try:
                    setattr(pcb_data, _t_an, _prev_t)
                except Exception:
                    pass
            else:
                try:
                    if hasattr(pcb_data, _t_an):
                        delattr(pcb_data, _t_an)
                except Exception:
                    pass
        if _installed_any_typed_pfm:
            try:
                if hasattr(pcb_data, _PFM_CACHE_ATTR):
                    setattr(pcb_data, _PFM_CACHE_ATTR, {})
            except Exception:
                pass
        # Codex P2-M6, P24-M2, P25-M2: restore EXACT attribute-presence state of
        # `_plane_fill_net_clearances` with guarded fallback so setter errors never escape!
        if _did_set_pfm_nc:
            if _had_pfm_nc:
                try:
                    set_board_net_clearances(pcb_data, _prev_pfm_nc)
                except Exception:
                    try:
                        setattr(pcb_data, _PFM_NC_ATTR, dict(_prev_pfm_nc))
                    except Exception:
                        pass
                    try:
                        if hasattr(pcb_data, _PFM_CACHE_ATTR):
                            setattr(pcb_data, _PFM_CACHE_ATTR, {})
                    except Exception:
                        pass
            else:
                try:
                    if hasattr(pcb_data, _PFM_NC_ATTR):
                        delattr(pcb_data, _PFM_NC_ATTR)
                except Exception:
                    pass
                try:
                    if hasattr(pcb_data, _PFM_CACHE_ATTR):
                        setattr(pcb_data, _PFM_CACHE_ATTR, {})
                except Exception:
                    pass


def anchor_unanchored_plane_zones_file(
    output_file: str,
    net_names=None,
    *,
    scoped_net_layers: Optional[Dict[str, Set[str]]] = None,
    clearance: float = 0.15,
    track_width: float = 0.25,
    min_track_width: Optional[float] = None,
    via_size: float = 0.45,
    via_drill: float = 0.25,
    net_clearances: Optional[Dict[int, float]] = None,
    net_clearances_by_name: Optional[Dict[str, float]] = None,
    layer_clearances: Optional[Dict[str, float]] = None,
    track_clearances: Optional[Dict[int, float]] = None,
    layer_costs: Optional[List[float]] = None,
    routing_layers: Optional[List[str]] = None,
    power_nets: Optional[List[str]] = None,
    power_nets_widths: Optional[List[float]] = None,
    hole_clearance: Optional[float] = None,
    hole_to_hole_clearance: float = 0.2,
    board_edge_clearance: Optional[float] = None,
    same_net_pad_clearance: Optional[float] = None,
    strict_sizes: bool = False,
    project_from: Optional[str] = None,
    keepout_enabled: Optional[bool] = None,
    keepout_layer: Optional[str] = None,
    preserve_board_mins: bool = False,
) -> Dict[str, list]:
    """FILE front for `anchor_unanchored_plane_zones` (GitHub #59): atomically
    replaces `output_file` preserving exact original permissions (aborting if
    stat/chmod fails; Codex P2-L2)."""
    import stat as _statmod
    import tempfile as _tmpmod
    from kicad_parser import parse_kicad_pcb, board_uses_name_nets
    from kicad_writer import generate_segment_sexpr, generate_via_sexpr

    import hashlib as _hl_af
    import io as _io_af
    import math as _m_af
    import uuid as _uuid_af
    from kicad_dru import load_destination_project_snapshot as _af_load_snap, pin_project_snapshot as _af_pin_snap

    def _af_invalid_res():
        return {
            'vias': [],
            'segments': [],
            'anchored_zones': [],
            'unresolved_zones': [],
            'ungradable_zones': [{
                'net': ','.join(str(n) for n in (net_names or ())),
                'layer': '',
                'zone_uuid': '',
                'reason': 'invalid_config',
            }],
        }

    # Codex P46-H4 & P47-H4: resolve symlink to physical PCB target while
    # independently checking BOTH alias-local AND canonical AND `project_from`
    # rule authorities so stricter destination rules can NEVER be bypassed!
    _out_abs = os.path.abspath(output_file)
    _out_islink = os.path.islink(output_file)
    _phys_out = os.path.realpath(output_file)
    _out_par_phys = os.path.realpath(os.path.dirname(_out_abs) or '.')
    _out_tpar_phys = os.path.realpath(os.path.dirname(_phys_out) or '.')
    try:
        _out_par_st = os.stat(_out_par_phys)
        _out_par_id = (_out_par_st.st_dev, _out_par_st.st_ino)
        _out_tpar_st = os.stat(_out_tpar_phys)
        _out_tpar_id = (_out_tpar_st.st_dev, _out_tpar_st.st_ino)
        _out_ltarget = os.readlink(output_file) if _out_islink else None
    except OSError:
        return _af_invalid_res()
    _af_alias_check = (
        _out_abs, _out_islink, _phys_out, _out_ltarget,
        _out_par_phys, _out_par_id, _out_tpar_phys, _out_tpar_id,
    )
    _pk_kw = {'keepout_layer': keepout_layer} if keepout_layer else {}
    # Codex P46-H2 & P63-H4: bind grading, serialization, permissions, AND
    # initial inode/ctime identity to ONE PCB snapshot so concurrent chmod or
    # byte-identical inode replacement is ALWAYS rejected before commit!
    from kicad_dru import _stat_sibling_strict as _af_stat_pcb
    try:
        _af_init_raw_st = os.lstat(_phys_out)
        if not _statmod.S_ISREG(_af_init_raw_st.st_mode):
            return _af_invalid_res()
        orig_mode = _statmod.S_IMODE(_af_init_raw_st.st_mode)
        _af_init_dst_st, _af_init_dst_err = _af_stat_pcb(_phys_out)
        if _af_init_dst_err or _af_init_dst_st is None:
            return _af_invalid_res()
        with open(_phys_out, 'rb') as _rf_af:
            _src_raw = _rf_af.read()
        _src_digest = _hl_af.sha256(_src_raw).hexdigest()
        content = _io_af.TextIOWrapper(_io_af.BytesIO(_src_raw), encoding='utf-8', newline=None).read()
        _af_init_dst_st2, _af_init_dst_err2 = _af_stat_pcb(_phys_out)
        if _af_init_dst_err2 or _af_init_dst_st2 != _af_init_dst_st:
            return _af_invalid_res()
    except (OSError, UnicodeError):
        return _af_invalid_res()
    # Codex P52-M1: require structurally complete balanced root `(kicad_pcb ...)`
    # with no trailing top-level garbage before parsing or inserting!
    if not _is_complete_kicad_pcb_text(content):
        return _af_invalid_res()
    pcb = parse_kicad_pcb(output_file, **_pk_kw)
    _parsed_dig = getattr(pcb, '_wave86_raw_digest', None)
    if _parsed_dig != _src_digest:
        return _af_invalid_res()

    # Codex P47-H4: load & reconcile rule snapshots across alias, physical target,
    # and explicit `project_from`. Any conflicting `.kicad_pro`/`.kicad_dru` fails closed!
    _af_snap_alias, _af_inv_alias = _af_load_snap(pcb, _out_abs)
    if _af_inv_alias or _af_snap_alias is None:
        return _af_invalid_res()
    _af_verify_targets = [(_out_abs, _af_snap_alias)]
    if _phys_out != _out_abs:
        _af_snap_phys, _af_inv_phys = _af_load_snap(pcb, _phys_out)
        if _af_inv_phys or _af_snap_phys is None:
            return _af_invalid_res()
        if (_af_snap_phys.get('pro_raw_bytes') != _af_snap_alias.get('pro_raw_bytes')
                or _af_snap_phys.get('dru_raw_bytes') != _af_snap_alias.get('dru_raw_bytes')):
            return _af_invalid_res()
        _af_verify_targets.append((_phys_out, _af_snap_phys))
    _af_proj_src = os.path.abspath(project_from) if project_from else _out_abs
    if _af_proj_src != _out_abs:
        _af_snap_pf, _af_inv_pf = _af_load_snap(pcb, _af_proj_src)
        if _af_inv_pf or _af_snap_pf is None:
            return _af_invalid_res()
        # A staged output with NO sibling of its own intentionally inherits
        # `project_from`; fail closed if the output has an existing sibling
        # (`.kicad_pro` or `.kicad_dru`) OR embedded legacy `(net_class ...)`
        # definitions that contradict `project_from` (Codex P47-H4, P48-H5)!
        _al_pro = _af_snap_alias.get('pro_raw_bytes')
        _al_dru = _af_snap_alias.get('dru_raw_bytes')
        if ((_al_pro is not None and _al_pro != _af_snap_pf.get('pro_raw_bytes'))
                or (_al_dru is not None and _al_dru != _af_snap_pf.get('dru_raw_bytes'))):
            return _af_invalid_res()
        if _af_snap_alias.get('used_legacy_nc'):
            if (dict(_af_snap_alias.get('classes') or {}) != dict(_af_snap_pf.get('classes') or {})
                    or dict(_af_snap_alias.get('assignments') or {}) != dict(_af_snap_pf.get('assignments') or {})
                    or dict(_af_snap_alias.get('memberships') or {}) != dict(_af_snap_pf.get('memberships') or {})
                    or dict(_af_snap_alias.get('net_clearances_by_id') or {}) != dict(_af_snap_pf.get('net_clearances_by_id') or {})):
                return _af_invalid_res()
        _af_verify_targets.append((_af_proj_src, _af_snap_pf))
        _af_snap = _af_snap_pf
    else:
        _af_snap = _af_snap_alias

    # Codex P46-L2, P47-H5, P47-L1: safely validate `net_clearances_by_name`
    # (catching OverflowError on huge ints) and MERGE raise-only with destination
    # project netclass clearances so empty/partial caller maps NEVER suppress
    # unspecified project netclass floors!
    # Codex P50-M3: merge BOTH `net_clearances_by_name` AND numeric `net_clearances`
    # raise-only on top of destination project floors (never drop named clearances
    # when numeric `net_clearances` is also provided!).
    if net_clearances_by_name is not None:
        if not isinstance(net_clearances_by_name, dict):
            return _af_invalid_res()
        nets = getattr(pcb, 'nets', None) or {}
        _norm_by_name = {}
        for _kn, _vn in net_clearances_by_name.items():
            if not isinstance(_kn, str) or isinstance(_vn, bool) or not isinstance(_vn, (int, float)):
                return _af_invalid_res()
            try:
                _fv = float(_vn)
            except (TypeError, ValueError, OverflowError):
                return _af_invalid_res()
            if not _m_af.isfinite(_fv) or _fv < 0.0:
                return _af_invalid_res()
            _norm_by_name[_kn] = _fv
        _proj_nc_af = dict(_af_snap.get('net_clearances_by_id') or {})
        if not _proj_nc_af:
            try:
                from kicad_dru import resolve_destination_net_clearances as _af_res_dnc
                _dnc_af, _dnc_inv_af = _af_res_dnc(pcb, _af_proj_src, snapshot=_af_snap)
                if _dnc_inv_af:
                    return _af_invalid_res()
                _proj_nc_af = dict(_dnc_af or {})
            except Exception:
                return _af_invalid_res()
        _merged_nc_af = dict(_proj_nc_af)
        if net_clearances is not None:
            # Codex P51-M1: use shared kicad_dru._parse_nc_map_safe so numeric
            # map validation is identical whether net_clearances_by_name is set or None!
            from kicad_dru import _parse_nc_map_safe as _af_parse_nc
            _nc_clean_af, _nc_bad_af = _af_parse_nc(net_clearances)
            if _nc_bad_af:
                return _af_invalid_res()
            for _ink, _fnv in _nc_clean_af.items():
                _merged_nc_af[_ink] = max(float(_merged_nc_af.get(_ink, 0.0)), _fnv)
        for nid, n in nets.items():
            _nnm = getattr(n, 'name', None)
            if _nnm in _norm_by_name:
                _merged_nc_af[nid] = max(float(_merged_nc_af.get(nid, 0.0)), _norm_by_name[_nnm])
        net_clearances = _merged_nc_af if _merged_nc_af else None

    with _af_pin_snap(pcb, _af_snap):
        res = anchor_unanchored_plane_zones(
            pcb,
            net_names=net_names,
            scoped_net_layers=scoped_net_layers,
            clearance=clearance,
            track_width=track_width,
            min_track_width=min_track_width,
            via_size=via_size,
            via_drill=via_drill,
            net_clearances=net_clearances,
            layer_clearances=layer_clearances,
            track_clearances=track_clearances,
            layer_costs=layer_costs,
            routing_layers=routing_layers,
            power_nets=power_nets,
            power_nets_widths=power_nets_widths,
            hole_clearance=hole_clearance,
            hole_to_hole_clearance=hole_to_hole_clearance,
            board_edge_clearance=board_edge_clearance,
            same_net_pad_clearance=same_net_pad_clearance,
            strict_sizes=strict_sizes,
            project_from=_af_proj_src,
            keepout_enabled=keepout_enabled,
            keepout_layer=keepout_layer,
            preserve_board_mins=preserve_board_mins,
            commit_narrowing_ledger=False,
        )
    if not res['vias'] and not res['segments']:
        # Codex P62-H2: even on a no-change return, verify the output PCB digest,
        # pinned project/DRU siblings, and output alias stayed unchanged during
        # the standalone pass so external replacement/conflicts fail closed!
        from repair_planes import _verify_commit_stability as _af_ver_commit_nc
        if not _af_ver_commit_nc(
            _phys_out, _src_digest, _af_verify_targets,
            dst_pcb_check=(_phys_out, _af_init_dst_st),
            alias_check=_af_alias_check,
        ):
            return _af_invalid_res()
        return res
    n2n = getattr(pcb, 'net_id_to_name', {}) or {}
    v10 = board_uses_name_nets(content)
    sexprs = []
    for s in res['segments']:
        sexprs.append(generate_segment_sexpr(
            (s.start_x, s.start_y), (s.end_x, s.end_y),
            s.width, s.layer, s.net_id,
            net_name=(n2n.get(s.net_id) if v10 else None),
        ))
    for v in res['vias']:
        sexprs.append(generate_via_sexpr(
            v.x, v.y, v.size, v.drill, v.layers, v.net_id,
            net_name=(n2n.get(v.net_id) if v10 else None),
            via_type=None,
        ))
    lp = content.rfind(')')
    if lp < 0:
        return _af_invalid_res()
    new_content = content[:lp] + '\n'.join(sexprs) + '\n' + content[lp:]
    if not _is_complete_kicad_pcb_text(new_content):
        return _af_invalid_res()
    from fix_kicad_drc_settings import (
        _stat_tuple_from_file as _af_st_file,
        _unlink_if_owned as _af_unlink_owned,
    )
    from repair_planes import (
        _verify_alias_unchanged as _af_ver_alias,
        _verify_commit_stability as _af_ver_commit,
        _verify_published_pcb as _af_ver_pub,
        _verify_post_commit_joint as _af_ver_post_joint,
    )
    _af_new_bytes = new_content.encode('utf-8')
    _af_tmp_dig = _hl_af.sha256(_af_new_bytes).hexdigest()
    tmp_path = f"{_phys_out}.{os.getpid()}.{_uuid_af.uuid4().hex}.tmp"
    _tmp_base = os.path.basename(tmp_path)
    _tmp_created = False
    _tmp_fd_st = None
    _tdir_fd = None
    try:
        # Codex P52-L3: open directory FD on physical target dir so staged-file
        # cleanup STILL removes tmp_path even if the target directory is renamed!
        try:
            _tdir_fd = os.open(_out_tpar_phys, os.O_RDONLY)
        except OSError:
            _tdir_fd = None
        # Codex P55-M4: verify alias & parent dir BEFORE creating staged tmp_path!
        if not _af_ver_alias(_af_alias_check):
            raise RuntimeError('output alias or parent directory changed before staging anchor pcb')
        with open(tmp_path, 'xb') as tf:
            _tmp_created = True
            _tmp_fd_st = _af_st_file(tf, tmp_path)
            if _tmp_fd_st is None:
                _tmp_created = False
                from repair_planes import _record_publish_warning as _af_rec_warn
                _af_rec_warn(
                    f'WARNING: residual unverified staged file {tmp_path} left after descriptor fstat failure'
                )
                raise OSError('unable to capture descriptor ownership for staged anchor pcb')
            # Codex P47-L2 & P52-M3: preserve exact original permissions on the
            # open FD itself via os.fchmod (zero symlink-following chmod race)!
            os.fchmod(tf.fileno(), orig_mode)
            _af_nw = tf.write(_af_new_bytes)
            if _af_nw != len(_af_new_bytes):
                raise OSError('short write on staged anchor pcb')
            tf.flush()
            _af_post_st = _af_st_file(tf, tmp_path)
            if _af_post_st is None or _af_post_st[:2] != _tmp_fd_st[:2] or _af_post_st[2] != len(_af_new_bytes):
                raise OSError('staged anchor pcb descriptor identity/size mismatch')
            _af_fstat_fin = os.fstat(tf.fileno())
            _af_tmp_t5 = (
                _af_fstat_fin.st_dev, _af_fstat_fin.st_ino, _af_fstat_fin.st_size,
                _af_fstat_fin.st_mtime_ns, _af_fstat_fin.st_ctime_ns,
            )
            _af_tmp_mode = _statmod.S_IMODE(_af_fstat_fin.st_mode)
            if _af_tmp_mode != orig_mode:
                raise OSError('staged anchor pcb permissions changed during write')
            _tmp_fd_st = _af_post_st
        # Codex P46-H2..H3, P47-H4/M1, P50-H5/M4, P65-H2: joint pre/post stat stability
        # across physical PCB, staged PCB (with mode), alias/parent dir, AND all rule targets!
        if not _af_ver_commit(
            _phys_out, _src_digest, _af_verify_targets,
            dst_pcb_check=(_phys_out, _af_init_dst_st, orig_mode),
            alias_check=_af_alias_check,
            staged_pcb_check=(tmp_path, _tmp_fd_st, _af_tmp_dig, _af_tmp_mode, _af_tmp_t5),
        ):
            raise RuntimeError('pcb, alias, or project sibling changed before anchor commit')
        # Codex P63-H4..P69-H9/M5: require a digest-verified recovery backup
        # BEFORE irreversible os.replace(), enforce trusted-owner cleanup, verify
        # backup payload digest before restoration, and NEVER delete a good backup
        # if restoration fails!
        from repair_planes import (
            _create_verified_replace_backup as _af_mk_bak,
            _restore_verified_backup as _af_rest_bak,
            _cleanup_backup_strict as _af_cln_bak,
            _record_publish_warning as _af_rec_warn_bak,
            get_last_publish_cleanup_warnings as _af_get_warns,
            _atomic_replace_verified as _af_atom_rep,
        )
        _af_warn_idx = len(_af_get_warns())
        _af_bak = _af_mk_bak(
            _phys_out, _af_init_dst_st, orig_mode, _src_raw, _src_digest, dir_fd=_tdir_fd,
        )
        _af_ret_dict = None
        try:
            _af_exp_ct = _af_bak['t5'][4] if _af_bak.get('is_hardlink') else _af_init_dst_st[4]
            _af_cstate_rep = {}
            _af_atom_rep(
                tmp_path, _phys_out,
                tmp_fd_stat=_tmp_fd_st,
                staged_expected_t5=_af_tmp_t5,
                staged_expected_mode=_af_tmp_mode,
                dst_t5_exp=_af_init_dst_st,
                dst_expected_ctime=_af_exp_ct,
                orig_mode=orig_mode,
                dst_orig_digest=_src_digest,
                bak=_af_bak,
                commit_state=_af_cstate_rep,
                dir_fd=_tdir_fd,
            )
            _tmp_created = False
            _af_vp_obs = {}
            _af_vp_escaped = False
            try:
                try:
                    _af_vp_st, _af_vp_msg = _af_ver_pub(
                        _phys_out, _tmp_fd_st, _af_new_bytes,
                        expected_mode=orig_mode, observed_out=_af_vp_obs,
                    )
                except TypeError:
                    _af_vp_obs = None
                    try:
                        _af_vp_st, _af_vp_msg = _af_ver_pub(_phys_out, _tmp_fd_st, _af_new_bytes, expected_mode=orig_mode)
                    except TypeError:
                        _af_vp_st, _af_vp_msg = _af_ver_pub(_phys_out, _tmp_fd_st, _af_new_bytes)
            except Exception as _vp_exc_af:
                # Codex P74-M2: convert escaping immediate post-exchange verification
                # exceptions into explicit post_commit_unstable recovery state!
                _af_vp_escaped = True
                _af_vp_st = 'unstable'
                _af_vp_msg = f'post-replace verification error ({type(_vp_exc_af).__name__}: {_vp_exc_af})'
            if _af_vp_escaped:
                from repair_planes import _select_verified_backup_path as _af_sel_bak_vp
                _af_bak['preserve'] = True
                _af_bak['authorized_delete'] = False
                _w_af_ve = f'WARNING: post-replace verification failed with exception for {_phys_out}: {_af_vp_msg}; backup preserved'
                _af_rec_warn_bak(_w_af_ve)
                _ires_ve = _af_invalid_res()
                _ires_ve['post_commit_unstable'] = _af_vp_msg
                _ires_ve['resync_required'] = True
                _vbp_ve = _af_sel_bak_vp(_af_bak)
                if _vbp_ve:
                    _ires_ve['preserved_backup'] = _vbp_ve
                _w_ve_all = list(res.get('publish_warnings') or ())
                for _w_x in list(_af_get_warns()[_af_warn_idx:]) + [_w_af_ve]:
                    if _w_x and _w_x not in _w_ve_all:
                        _w_ve_all.append(_w_x)
                _ires_ve['publish_warnings'] = _w_ve_all
                _af_ret_dict = _ires_ve
                return _ires_ve
            if _af_vp_st in ('uncertain', 'unstable'):
                _w_af = f'WARNING: post-replace verification {_af_vp_st} for {_phys_out}: {_af_vp_msg}'
                res.setdefault('publish_warnings', []).append(_w_af)
                _af_rec_warn_bak(_w_af)
            elif _af_vp_st in ('mismatch', 'missing'):
                _af_cstate_bak = {}
                if _af_vp_st == 'mismatch':
                    _af_rest_bak(
                        _af_bak, _phys_out, _tmp_fd_st,
                        commit_state=_af_cstate_bak, dir_fd=_tdir_fd,
                        expected_bad_obs=_af_vp_obs,
                    )
                else:
                    # Codex P70-H7, P72-H8: destination vanished right after replace -> preserve & revalidate backup!
                    from repair_planes import _select_verified_backup_path as _af_sel_bak
                    _af_bak['preserve'] = True
                    _af_bak['authorized_delete'] = False
                    _vbp_m = _af_sel_bak(_af_bak)
                    if _vbp_m:
                        _af_cstate_bak['preserved_backup'] = _vbp_m
                    else:
                        _af_cstate_bak.pop('preserved_backup', None)
                _w_af_m = f'WARNING: post-replace verification {_af_vp_st} for {_phys_out}: {_af_vp_msg}'
                _af_rec_warn_bak(_w_af_m)
                _ires_m = _af_invalid_res()
                _ires_m['post_commit_mismatch'] = _af_vp_msg or f'staged anchor pcb {_af_vp_st} during commit: {_phys_out}'
                _ires_m['resync_required'] = True
                if _af_cstate_bak.get('preserved_backup'):
                    _ires_m['preserved_backup'] = _af_cstate_bak['preserved_backup']
                if _af_cstate_bak.get('displaced_paths'):
                    _ires_m['displaced_paths'] = list(_af_cstate_bak['displaced_paths'])
                if _af_cstate_bak.get('residual_recovery_paths'):
                    _ires_m['residual_recovery_paths'] = list(_af_cstate_bak['residual_recovery_paths'])
                if _af_cstate_bak.get('residual_quarantine_dirs'):
                    _ires_m['residual_quarantine_dirs'] = list(_af_cstate_bak['residual_quarantine_dirs'])
                if _af_cstate_bak.get('restored_original'):
                    _ires_m['restored_original'] = True
                _w_m_all = list(res.get('publish_warnings') or ())
                for _w_x in list(_af_get_warns()[_af_warn_idx:]) + [_w_af_m]:
                    if _w_x and _w_x not in _w_m_all:
                        _w_m_all.append(_w_x)
                _ires_m['publish_warnings'] = _w_m_all
                _af_ret_dict = _ires_m
                return _ires_m
            # Codex P55-H3, P56-H1, P56-H2, P62-M4, P63-M5, P70-H7, P73-M4: jointly re-verify
            # published PCB + output alias + pinned rule siblings BEFORE authorizing backup
            # deletion; convert escaping exceptions into explicit recovery state!
            _af_pj_exc_flag = False
            try:
                _af_pj_st, _af_pj_msg = _af_ver_post_joint(
                    _phys_out, _tmp_fd_st, _af_new_bytes, _af_verify_targets,
                    alias_check=_af_alias_check, expected_mode=orig_mode,
                )
            except Exception as _pj_exc_af:
                _af_pj_exc_flag = True
                _af_pj_st = 'unstable'
                _af_pj_msg = f'post-commit joint verification error ({type(_pj_exc_af).__name__}: {_pj_exc_af})'
            from repair_planes import _select_verified_backup_path as _af_sel_bak_j
            if _af_pj_st == 'uncertain':
                # Codex P71-H8, P72-H8, P73-M2: uncertain joint verification MUST preserve and expose verified backup (or clear stale)!
                _af_bak['preserve'] = True
                _af_bak['authorized_delete'] = False
                _vbp_u = _af_sel_bak_j(_af_bak)
                if _vbp_u:
                    res['preserved_backup'] = _vbp_u
                else:
                    res.pop('preserved_backup', None)
                _w_af_j = f'WARNING: post-commit joint verification uncertain for {_phys_out}: {_af_pj_msg}; backup preserved'
                res.setdefault('publish_warnings', []).append(_w_af_j)
                _af_rec_warn_bak(_w_af_j)
            elif _af_pj_st == 'ok':
                _af_bak['preserve'] = False
                _af_bak['authorized_delete'] = True
                res.pop('preserved_backup', None)
            elif _af_pj_st == 'unstable':
                _af_bak['preserve'] = True
                _af_bak['authorized_delete'] = False
                _w_af_u = f'WARNING: post-commit joint verification unstable for {_phys_out}: {_af_pj_msg}'
                _af_rec_warn_bak(_w_af_u)
                _ires_u = _af_invalid_res()
                _ires_u['post_commit_unstable'] = _af_pj_msg or f'output metadata remained unstable during anchor commit: {_phys_out}'
                _ires_u['resync_required'] = True
                _vbp_st = _af_sel_bak_j(_af_bak)
                if _vbp_st:
                    _ires_u['preserved_backup'] = _vbp_st
                _w_u_all = list(res.get('publish_warnings') or ())
                for _w_x in list(_af_get_warns()[_af_warn_idx:]) + [_w_af_u]:
                    if _w_x and _w_x not in _w_u_all:
                        _w_u_all.append(_w_x)
                _ires_u['publish_warnings'] = _w_u_all
                _af_ret_dict = _ires_u
                return _ires_u
            elif _af_pj_st in ('mismatch', 'missing'):
                _af_bak['preserve'] = True
                _af_bak['authorized_delete'] = False
                _w_af_jm = f'WARNING: post-commit joint verification {_af_pj_st} for {_phys_out}: {_af_pj_msg}'
                _af_rec_warn_bak(_w_af_jm)
                _ires_jm = _af_invalid_res()
                _ires_jm['post_commit_mismatch'] = _af_pj_msg or f'output pcb, alias, or project sibling {_af_pj_st} during anchor commit: {_phys_out}'
                _ires_jm['resync_required'] = True
                _vbp_jm = _af_sel_bak_j(_af_bak)
                if _vbp_jm:
                    _ires_jm['preserved_backup'] = _vbp_jm
                _w_jm_all = list(res.get('publish_warnings') or ())
                for _w_x in list(_af_get_warns()[_af_warn_idx:]) + [_w_af_jm]:
                    if _w_x and _w_x not in _w_jm_all:
                        _w_jm_all.append(_w_x)
                _ires_jm['publish_warnings'] = _w_jm_all
                _af_ret_dict = _ires_jm
                return _ires_jm
        finally:
            _af_cln_cs = {}
            _cln_w_af = _af_cln_bak(_af_bak, dir_fd=_tdir_fd, commit_state=_af_cln_cs)
            if _cln_w_af:
                res.setdefault('publish_warnings', []).append(_cln_w_af)
                if isinstance(_af_ret_dict, dict):
                    _af_ret_dict.setdefault('publish_warnings', []).append(_cln_w_af)
            if _af_cln_cs.get('displaced_paths'):
                for _dp_cln in _af_cln_cs['displaced_paths']:
                    if _dp_cln not in (res.get('displaced_paths') or ()):
                        res.setdefault('displaced_paths', []).append(_dp_cln)
                    if isinstance(_af_ret_dict, dict) and _dp_cln not in (_af_ret_dict.get('displaced_paths') or ()):
                        _af_ret_dict.setdefault('displaced_paths', []).append(_dp_cln)
            if _af_cln_cs.get('residual_recovery_paths'):
                for _rr_cln in _af_cln_cs['residual_recovery_paths']:
                    if _rr_cln not in (res.get('residual_recovery_paths') or ()):
                        res.setdefault('residual_recovery_paths', []).append(_rr_cln)
                    if isinstance(_af_ret_dict, dict) and _rr_cln not in (_af_ret_dict.get('residual_recovery_paths') or ()):
                        _af_ret_dict.setdefault('residual_recovery_paths', []).append(_rr_cln)
            if _af_cln_cs.get('residual_quarantine_dirs'):
                for _rq_cln in _af_cln_cs['residual_quarantine_dirs']:
                    if _rq_cln not in (res.get('residual_quarantine_dirs') or ()):
                        res.setdefault('residual_quarantine_dirs', []).append(_rq_cln)
                    if isinstance(_af_ret_dict, dict) and _rq_cln not in (_af_ret_dict.get('residual_quarantine_dirs') or ()):
                        _af_ret_dict.setdefault('residual_quarantine_dirs', []).append(_rq_cln)
            # Codex P77-H5: propagate backup/recovery cleanup instability into standalone return dict!
            if _af_cln_cs.get('post_commit_unstable'):
                res['post_commit_unstable'] = _af_cln_cs['post_commit_unstable']
                res['resync_required'] = True
                if isinstance(_af_ret_dict, dict):
                    _af_ret_dict['post_commit_unstable'] = _af_cln_cs['post_commit_unstable']
                    _af_ret_dict['resync_required'] = True
            elif _af_cln_cs.get('resync_required'):
                res['resync_required'] = True
                if isinstance(_af_ret_dict, dict):
                    _af_ret_dict['resync_required'] = True
    except (OSError, RuntimeError):
        _cs_r = locals().get('_af_cstate_rep')
        _disp_set = set(_cs_r.get('displaced_paths') or ()) if isinstance(_cs_r, dict) else set()
        if _tmp_created and tmp_path not in _disp_set:
            _af_uok = True
            if _tdir_fd is not None:
                _af_uok = _af_unlink_owned(_tmp_base, _tmp_fd_st, dir_fd=_tdir_fd)
            # Codex P55-M4: also clean current pathname in case dir was replaced before staging!
            _af_uok2 = _af_unlink_owned(tmp_path, _tmp_fd_st)
            if not (_af_uok and _af_uok2):
                from repair_planes import _record_publish_warning as _af_rec_warn3
                _af_rec_warn3(f'WARNING: failed to remove staged anchor pcb {tmp_path} during abort')
        _ires_exc = _af_invalid_res()
        if isinstance(_cs_r, dict):
            if _cs_r.get('post_commit_mismatch'):
                _ires_exc['post_commit_mismatch'] = _cs_r['post_commit_mismatch']
                _ires_exc['resync_required'] = True
            if _cs_r.get('preserved_backup'):
                _ires_exc['preserved_backup'] = _cs_r['preserved_backup']
            if _cs_r.get('displaced_paths'):
                _ires_exc['displaced_paths'] = list(_cs_r['displaced_paths'])
            if _cs_r.get('residual_recovery_paths'):
                _ires_exc['residual_recovery_paths'] = list(_cs_r['residual_recovery_paths'])
            if _cs_r.get('residual_quarantine_dirs'):
                _ires_exc['residual_quarantine_dirs'] = list(_cs_r['residual_quarantine_dirs'])
        if '_af_get_warns' in locals() and '_af_warn_idx' in locals():
            _exc_w = [w for w in _af_get_warns()[_af_warn_idx:] if w]
            if _exc_w:
                _ires_exc['publish_warnings'] = list(dict.fromkeys(_exc_w))
        return _ires_exc
    except Exception:
        if _tmp_created:
            _af_uok = True
            if _tdir_fd is not None:
                _af_uok = _af_unlink_owned(_tmp_base, _tmp_fd_st, dir_fd=_tdir_fd)
            _af_uok2 = _af_unlink_owned(tmp_path, _tmp_fd_st)
            if not (_af_uok and _af_uok2):
                from repair_planes import _record_publish_warning as _af_rec_warn4
                _af_rec_warn4(f'WARNING: failed to remove staged anchor pcb {tmp_path} during abort')
        raise
    finally:
        if _tdir_fd is not None:
            try:
                os.close(_tdir_fd)
            except OSError:
                pass
    commit_narrowing_events(res.get('narrowing_events'))
    return res

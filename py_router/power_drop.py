"""#1847: voltage drop at each load, and current in each track and via, of a
routed power net -- with every load drawing at once.

`plane_resistance.analyze_power_trace_net` names a net's narrowest segment
and its IPC rating. It does not know the loads, so it cannot say how many
millivolts a load loses, or that one via carries the current of three loads.
This module builds the net's copper into a resistor network and solves it:

  * a track segment is a resistor, rho * length / (width * thickness), its
    thickness the layer's own copper weight (`stackup_copper_oz`);
  * a via is a barrel resistor between each pair of neighbouring layers it is
    joined on, rho * height / (pi * (drill + plating) * plating) -- the drill
    is the finished hole, the plating the wall around it -- rated on the
    same IPC-2152 basis as a track of that cross-section;
  * a pad is a junction: every track, via and pad whose copper meets its
    copper joins there. Pads of one part that share a number are one pin,
    joined as one terminal: a source or a load named REF.PAD is all of them.

Copper joins where it OVERLAPS, as KiCad connects it: a track meets a pad,
a via, or another track wherever their copper touches -- a track end short
of a pad's edge by less than its half-width, a track passing over a pad, two
fat tracks whose ends overlap without meeting, a tee within half-width. A
contact part-way along a track cuts the track there.

The sources are held at 0 V of drop and each load draws its stated current;
the node voltages are the drops. Report-only: nothing reads the result to
route or to gate.

A copper pour is a sheet: each pour of the net is read from the fill model
(`plane_fill_model.get_fill_models`, the copper the pour really lays around
foreign items), coarsened to a square mesh, and solved as resistors of one
sheet resistance, rho / thickness, between neighbouring cells. A via, a pad
and a track end standing on the pour meet the cells under their copper. Whether
it stands on the pour at all is judged on the fill model's own raster -- its
copper reaches a fill cell -- not on the mesh, so the answer does not move
with the mesh size or with where the mesh grid falls (#2069).

What is NOT in the solve, and is said so in the result: a pour whose fill
model could not be built, thermal-relief spokes (a pad's contact with a pour
is taken as solid, so its drop reads low by the spokes' resistance), and
footprint graphic copper.
"""
import math
from typing import Dict, Iterable, List, Optional, Tuple

from plane_resistance import (COPPER_RESISTIVITY, OZ_TO_METERS, stackup_copper_oz,
                              calculate_max_current_ipc2152)

#: plated barrel wall of a via, mm (IPC-6012 class 2 asks an average of 20 um;
#: fabs quote 18-25). A stated assumption: `via_plating_mm` overrides it.
DEFAULT_VIA_PLATING_MM = 0.025
#: board thickness assumed for a via's height when the board declares neither
#: a stackup nor a thickness (said so in the result)
DEFAULT_BOARD_THICKNESS_MM = 1.6
#: side of a pour's mesh cell, mm: fine enough that a 0.5 mm neck is two cells
DEFAULT_POUR_MESH_MM = 0.25
#: slack on every copper-overlap test, and the length under which a piece of
#: track is a junction rather than a resistor (the connectivity checker's
#: coincidence scale)
JOIN_TOL_MM = 0.002
#: side of the bucket grid that finds the tracks near a pad, via or track
_GRID_MM = 2.0


def pad_ref(pad) -> str:
    return f"{pad.component_ref}.{pad.pad_number}"


def via_barrel_area_mm2(drill_mm: float, plating_mm: float) -> float:
    """Cross-section of a via's plated barrel, mm^2. The drill is the
    finished hole and the plating its wall, so the copper is the ring between
    diameters drill and drill + 2 * plating: pi * (drill + plating) * plating."""
    plating_mm = max(plating_mm, 1e-6)
    return math.pi * (max(drill_mm, 0.0) + plating_mm) * plating_mm


def _unescape_kicad_str(s: str) -> str:
    r"""Decode KiCad s-expr quoted string escapes (`\"` -> `"`, `\\` -> `\`)."""
    import re
    return re.sub(r'\\(.)', r'\1', s)


def _direct_child_sexprs(block: str):
    """Yield `(tag, slice_str)` for each direct child s-expression inside
    outer s-expression `block`. Strips leading whitespace and validates that
    the outer s-expression closes cleanly with NO trailing non-whitespace."""
    block = block.lstrip()
    n = len(block)
    if n < 2 or block[0] != '(':
        return
    in_s = False
    esc = False
    depth = 0
    root_end = -1
    for idx, ch in enumerate(block):
        if in_s:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_s = False
            continue
        if ch == '"':
            in_s = True
        elif ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                root_end = idx + 1
                break
    if root_end < 0:
        return
    if block[root_end:].strip():
        return
    block = block[:root_end]
    n = root_end
    i = 1
    while i < n and block[i].isspace():
        i += 1
    while i < n and not block[i].isspace() and block[i] not in '()':
        i += 1
    in_str = False
    esc = False
    depth = 1
    while i < n and depth > 0:
        ch = block[i]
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
        elif ch == '(':
            if depth == 1:
                start = i
                d = 1
                j = i + 1
                s_in = False
                s_esc = False
                while j < n and d > 0:
                    c2 = block[j]
                    if s_in:
                        if s_esc:
                            s_esc = False
                        elif c2 == '\\':
                            s_esc = True
                        elif c2 == '"':
                            s_in = False
                    elif c2 == '"':
                        s_in = True
                    elif c2 == '(':
                        d += 1
                    elif c2 == ')':
                        d -= 1
                    j += 1
                if d == 0:
                    sub = block[start:j]
                    k = 1
                    while k < len(sub) and sub[k].isspace():
                        k += 1
                    m_start = k
                    while k < len(sub) and not sub[k].isspace() and sub[k] not in '()':
                        k += 1
                    yield sub[m_start:k], sub
                i = j
            else:
                depth += 1
                i += 1
        elif ch == ')':
            depth -= 1
            i += 1
        else:
            i += 1


def _read_source_text(pcb_data) -> Optional[str]:
    """Read and cache `pcb_data.source_path` text once per parsed board object."""
    sentinel = object()
    cached = getattr(pcb_data, '_wt3_source_text_cache', sentinel)
    if cached is not sentinel:
        return cached
    import os
    raw = getattr(pcb_data, 'source_path', None)
    text = None
    if isinstance(raw, (str, bytes, os.PathLike)):
        try:
            path = os.fsdecode(raw)
            if path and os.path.isfile(path):
                with open(path, encoding='utf-8', errors='replace') as fh:
                    text = fh.read()
        except (OSError, UnicodeDecodeError, TypeError, ValueError):
            text = None
    try:
        setattr(pcb_data, '_wt3_source_text_cache', text)
    except AttributeError:
        pass
    return text


def _declared_board_thickness(pcb_data, stackup) -> Optional[float]:
    """Fallback for forks whose BoardInfo lacks `board_thickness` (#502/#1847):
    sum positive stackup thicknesses, else read the direct `(thickness T)` child
    of the top-level `(general ...)` block from the board snapshot, else None."""
    total = sum(float(getattr(l, 'thickness', 0.0) or 0.0) for l in (stackup or ()))
    if total > 0:
        return round(total, 6)
    sentinel = object()
    cached = getattr(pcb_data, '_wt3_declared_thickness_cache', sentinel)
    if cached is not sentinel:
        return cached
    thickness = None
    content = _read_source_text(pcb_data)
    if content:
        for tag, block in _direct_child_sexprs(content):
            if tag == 'general':
                for ctag, cblock in _direct_child_sexprs(block):
                    if ctag == 'thickness':
                        parts = cblock.strip('()').split()
                        if len(parts) >= 2:
                            try:
                                val = float(parts[1])
                                if math.isfinite(val) and val > 0:
                                    thickness = val
                            except ValueError:
                                pass
                        break
                break
    try:
        setattr(pcb_data, '_wt3_declared_thickness_cache', thickness)
    except AttributeError:
        pass
    return thickness


_ZONE_CONN_ENUM = {0: 'none', 1: 'thermal', 2: 'solid', 3: 'thru_hole_only'}


def _poly_sig(pts) -> Tuple[Tuple[float, float], ...]:
    out = [(round(float(x), 4), round(float(y), 4)) for x, y in (pts or ())]
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return tuple(out)


def _zone_connection_metadata(pcb_data):
    """Parse `(connect_pads ...)` per zone (supporting numeric & KiCad 10 named
    nets with escaped quotes, single `(layer ...)` and multi `(layers ...)`,
    bound by polygon signature + fallback order), and per-physical-pad /
    footprint `(zone_connect N)` keyed via `kicad_parser.iter_footprint_blocks`."""
    sentinel = object()
    cached = getattr(pcb_data, '_wt3_zone_conn_meta', sentinel)
    if cached is not sentinel:
        return cached
    import re
    copper = list(getattr(pcb_data.board_info, 'copper_layers', None) or [])
    net_by_name = {n.name: nid for nid, n in (getattr(pcb_data, 'nets', None) or {}).items()
                   if nid and getattr(n, 'name', None)}
    zone_entries: List[Tuple[int, str, Tuple[Tuple[float, float], ...], int, str, str]] = []
    fp_modes: Dict[str, str] = {}
    pad_modes_occ: Dict[Tuple[str, str, int], str] = {}
    pad_modes_uuid: Dict[str, str] = {}
    content = _read_source_text(pcb_data)
    if content:
        root_children = list(_direct_child_sexprs(content))
        for tag, block in root_children:
            if tag != 'zone':
                continue
            z_net = 0
            z_layers: List[str] = []
            z_mode = 'thermal'
            z_poly: List[Tuple[float, float]] = []
            z_holes = 0
            z_uuid = ''
            is_keepout = False
            is_teardrop = False
            for ctag, cblock in _direct_child_sexprs(block):
                if ctag == 'net':
                    m_q = re.match(r'\(net\s+"((?:[^"\\]|\\.)*)"', cblock)
                    if m_q:
                        z_net = net_by_name.get(_unescape_kicad_str(m_q.group(1)), 0)
                    else:
                        parts = cblock.strip('()').split()
                        if len(parts) >= 2:
                            try:
                                z_net = int(parts[1])
                            except ValueError:
                                z_net = net_by_name.get(parts[1], 0)
                elif ctag == 'net_name':
                    m_q = re.match(r'\(net_name\s+"((?:[^"\\]|\\.)*)"', cblock)
                    if m_q and not z_net:
                        z_net = net_by_name.get(_unescape_kicad_str(m_q.group(1)), 0)
                elif ctag == 'layer':
                    m = re.match(r'\(layer\s+"((?:[^"\\]|\\.)*)"', cblock)
                    if m:
                        z_layers.append(_unescape_kicad_str(m.group(1)))
                    else:
                        parts = cblock.strip('()').split()
                        if len(parts) >= 2:
                            z_layers.append(parts[1])
                elif ctag == 'layers':
                    inner = cblock[len('(layers'):-1].strip()
                    for m_t in re.finditer(r'"((?:[^"\\]|\\.)*)"|([^\s()]+)', inner):
                        tok = _unescape_kicad_str(m_t.group(1)) if m_t.group(1) is not None else m_t.group(2)
                        if tok == '*.Cu':
                            z_layers.extend(copper)
                        elif tok == 'F&B.Cu':
                            z_layers.extend([l for l in ('F.Cu', 'B.Cu') if l in copper])
                        elif tok:
                            z_layers.append(tok)
                elif ctag == 'connect_pads':
                    m = re.match(r'\(connect_pads(?:\s+([a-z_]+))?', cblock)
                    word = (m.group(1) if m else None) or ''
                    z_mode = {'': 'thermal', 'yes': 'solid', 'no': 'none',
                              'thru_hole_only': 'thru_hole_only'}.get(word, word)
                elif ctag == 'polygon':
                    if not z_poly:
                        for mx, my in re.findall(r'\(xy\s+([-+\d.eE]+)\s+([-+\d.eE]+)\)', cblock):
                            try:
                                z_poly.append((float(mx), float(my)))
                            except ValueError:
                                pass
                    else:
                        z_holes += 1
                elif ctag in ('uuid', 'tstamp'):
                    from kicad_parser import uuid_or_tstamp
                    u = uuid_or_tstamp(cblock)
                    if not u:
                        m_zu = re.match(r'\((?:uuid|tstamp)\s+"?([^"\s)]+)"?\)', cblock)
                        if m_zu:
                            u = m_zu.group(1)
                    if u and (ctag == 'uuid' or not z_uuid):
                        z_uuid = u
                elif ctag == 'keepout':
                    is_keepout = True
                elif ctag == 'attr':
                    if 'teardrop' in cblock:
                        is_teardrop = True
            if not is_keepout and not is_teardrop:
                psig = _poly_sig(z_poly)
                for zl in z_layers:
                    zone_entries.append((z_net, zl, psig, z_holes, z_uuid, z_mode))

        if root_children:
            from kicad_parser import iter_footprint_blocks
            for _s, _e, block, _raw_ref, fp_key in iter_footprint_blocks(content):
                if not fp_key:
                    continue
                fp_zc = None
                pad_entries = []
                for ctag, cblock in _direct_child_sexprs(block):
                    if ctag == 'zone_connect':
                        m = re.search(r'\(zone_connect\s+(-?\d+)\)', cblock)
                        if m:
                            fp_zc = _ZONE_CONN_ENUM.get(int(m.group(1)))
                    elif ctag == 'pad':
                        m_num = re.match(r'\(pad\s+(?:"((?:[^"\\]|\\.)*)"|(\S+))', cblock)
                        pnum = (_unescape_kicad_str(m_num.group(1))
                                if m_num and m_num.group(1) is not None
                                else (m_num.group(2) if m_num else ''))
                        p_zc = None
                        p_uuid = ''
                        for ptag, pblk in _direct_child_sexprs(cblock):
                            if ptag == 'zone_connect':
                                m_zc = re.match(r'\(zone_connect\s+(-?\d+)\)', pblk)
                                if m_zc:
                                    p_zc = _ZONE_CONN_ENUM.get(int(m_zc.group(1)))
                            elif ptag in ('uuid', 'tstamp'):
                                from kicad_parser import uuid_or_tstamp
                                u = uuid_or_tstamp(pblk)
                                if not u:
                                    m_u = re.match(r'\((?:uuid|tstamp)\s+"?([^"\s)]+)"?\)', pblk)
                                    if m_u:
                                        u = m_u.group(1)
                                if u and (ptag == 'uuid' or not p_uuid):
                                    p_uuid = u
                        pad_entries.append((pnum, p_zc, p_uuid))
                if fp_zc:
                    fp_modes[fp_key] = fp_zc
                occ: Dict[str, int] = {}
                for pnum, p_zc, p_uuid in pad_entries:
                    idx = occ.get(pnum, 0)
                    occ[pnum] = idx + 1
                    if p_zc:
                        pad_modes_occ[(fp_key, pnum, idx)] = p_zc
                        if p_uuid:
                            pad_modes_uuid[p_uuid] = p_zc
    meta = (zone_entries, fp_modes, pad_modes_occ, pad_modes_uuid)
    try:
        setattr(pcb_data, '_wt3_zone_conn_meta', meta)
    except AttributeError:
        pass
    return meta


def _build_zone_mode_map(pcb_data) -> Dict[int, str]:
    """Bind each parsed board `Zone` id to its `(connect_pads ...)` mode,
    matching by `(net_id, layer, polygon_sig)` first (consuming each source
    entry at most once), then falling back to remaining unconsumed entries of
    the same `(net_id, layer)` in file order."""
    zone_entries, _fp, _po, _pu = _zone_connection_metadata(pcb_data)
    all_board_zones = [z for z in (getattr(pcb_data, 'zones', None) or [])
                       if not getattr(z, 'teardrop', False)
                       and not getattr(z, 'in_footprint', False)]
    by_uuid: Dict[Tuple[str, str], List[int]] = {}
    by_exact: Dict[Tuple[int, str, Tuple[Tuple[float, float], ...], int], List[int]] = {}
    by_outer: Dict[Tuple[int, str, Tuple[Tuple[float, float], ...]], List[int]] = {}
    by_nl: Dict[Tuple[int, str], List[int]] = {}
    for idx_e, (zn, zl, psig, zholes, zuuid, _zm) in enumerate(zone_entries):
        if zuuid:
            by_uuid.setdefault((zuuid, zl), []).append(idx_e)
        by_exact.setdefault((zn, zl, psig, zholes), []).append(idx_e)
        by_outer.setdefault((zn, zl, psig), []).append(idx_e)
        by_nl.setdefault((zn, zl), []).append(idx_e)
    consumed = set()
    zone_index_map: Dict[int, str] = {}
    unmatched = []
    for z in all_board_zones:
        zu = getattr(z, 'uuid', '') or ''
        hit = None
        if zu:
            hit = next((i for i in by_uuid.get((zu, z.layer), ()) if i not in consumed), None)
        if hit is None:
            ekey = (z.net_id, z.layer, _poly_sig(getattr(z, 'polygon', None)),
                    len(getattr(z, 'holes', None) or ()))
            hit = next((i for i in by_exact.get(ekey, ()) if i not in consumed), None)
        if hit is None:
            okey = (z.net_id, z.layer, _poly_sig(getattr(z, 'polygon', None)))
            hit = next((i for i in by_outer.get(okey, ()) if i not in consumed), None)
        if hit is not None:
            consumed.add(hit)
            zone_index_map[id(z)] = zone_entries[hit][5]
        else:
            unmatched.append(z)
    for z in unmatched:
        nl = (z.net_id, z.layer)
        hit = next((i for i in by_nl.get(nl, ()) if i not in consumed), None)
        if hit is not None:
            consumed.add(hit)
            zone_index_map[id(z)] = zone_entries[hit][5]
    return zone_index_map


def _pad_occ_map(pcb_data) -> Dict[int, Tuple[str, str, int]]:
    """Map `id(pad)` -> `(fp_key, pad_number, occurrence_idx_within_fp)`."""
    out: Dict[int, Tuple[str, str, int]] = {}
    for fp_key, fp in (getattr(pcb_data, 'footprints', None) or {}).items():
        occ: Dict[str, int] = {}
        for p in (getattr(fp, 'pads', None) or ()):
            pnum = getattr(p, 'pad_number', '')
            idx = occ.get(pnum, 0)
            occ[pnum] = idx + 1
            out[id(p)] = (fp_key, pnum, idx)
    return out


def _pad_joins_zone(pcb_data, pad, orig_pad_id: int, zone,
                    zone_index_map: Dict[int, str],
                    pad_occ: Dict[int, Tuple[str, str, int]]) -> bool:
    """Honor upstream pad -> footprint -> zone `(connect_pads)` precedence per
    physical pad: False when KiCad keeps `zone`'s fill off this pad ('none')."""
    _zone_entries, fp_modes, pad_modes_occ, pad_modes_uuid = _zone_connection_metadata(pcb_data)
    p_uuid = getattr(pad, 'uuid', '') or ''
    occ_key = pad_occ.get(orig_pad_id)
    fp_key = occ_key[0] if occ_key else getattr(pad, 'component_ref', '')
    pad_zc = (getattr(pad, 'zone_connection', None)
              or (pad_modes_uuid.get(p_uuid) if p_uuid else None)
              or (pad_modes_occ.get(occ_key) if occ_key else None)
              or fp_modes.get(fp_key))
    zone_pc = (getattr(zone, 'pad_connection', None)
               or zone_index_map.get(id(zone))
               or 'thermal')
    mode = pad_zc or zone_pc
    if mode == 'thru_hole_only':
        mode = 'thermal' if getattr(pad, 'pad_type', '') == 'thru_hole' else 'solid'
    return mode != 'none'


def _dilated_foreign_on_target(kept_f, fm, f_clr: float, tx0: float, ty0: float,
                               tcell: float, tnx: int, tny: int):
    """Dilate `kept_f` by circular radius `f_clr` on `fm`'s padded grid (so
    foreign copper up to `f_clr` OUTSIDE the target zone's bbox still carves!),
    then sample onto the target grid `(tx0, ty0, tcell, tnx, tny)`."""
    import numpy as np
    from scipy import ndimage as _ndimage
    if not kept_f.any():
        return np.zeros((tnx, tny), dtype=bool)
    if f_clr > 0:
        dil_f = max(1, int(math.ceil(f_clr / fm.cell)))
        padded = np.pad(kept_f, ((dil_f, dil_f), (dil_f, dil_f)), mode='constant', constant_values=False)
        yy, xx = np.ogrid[-dil_f:dil_f + 1, -dil_f:dil_f + 1]
        r_cells_sq = ((f_clr + 1e-9) / fm.cell) ** 2
        struct = (xx * xx + yy * yy) <= r_cells_sq
        dil_mask = _ndimage.binary_dilation(padded, structure=struct)
        dx0 = fm.x0 - dil_f * fm.cell
        dy0 = fm.y0 - dil_f * fm.cell
    else:
        dil_mask = kept_f
        dx0 = fm.x0
        dy0 = fm.y0
    tx = tx0 + (np.arange(tnx) + 0.5) * tcell
    ty = ty0 + (np.arange(tny) + 0.5) * tcell
    fi = np.floor((tx - dx0) / fm.cell).astype(np.int64)
    fj = np.floor((ty - dy0) / fm.cell).astype(np.int64)
    vi = np.nonzero((fi >= 0) & (fi < dil_mask.shape[0]))[0]
    vj = np.nonzero((fj >= 0) & (fj < dil_mask.shape[1]))[0]
    out = np.zeros((tnx, tny), dtype=bool)
    if len(vi) and len(vj):
        out[np.ix_(vi, vj)] = dil_mask[np.ix_(fi[vi], fj[vj])]
    return out


def _kept_foreign_fill_mask(fill_view, raw_pcb, fz, fm, copper,
                            point_to_pad_distance, pad_copper_layers,
                            via_copper_layers, labels_override=None,
                            extra_anchor_masks=()):
    """Return boolean mask of KEPT fill islands of zone `fz`:
    - island_removal_mode == 1 ('do not remove'): keep all islands
    - island_removal_mode == 2 ('below area limit'): keep anchored islands AND
      islands with area >= island_area_min (mm^2)
    - island_removal_mode == 0 ('always remove'): keep anchored islands only.
    Anchors: own-net pads that connect to `fz` (NOT `zone_connect 0`), own-net
    vias on `layer`, and ANY point along own-net non-graphic tracks on `layer`."""
    import numpy as np
    labels = fm.labels if labels_override is None else labels_override
    mode = int(getattr(fz, 'island_removal_mode', 0) or 0)
    if mode == 1:
        return labels > 0
    kept = set()
    layer = fz.layer
    fnet = fz.net_id
    zmap = _build_zone_mode_map(raw_pcb)
    pocc = _pad_occ_map(raw_pcb)
    orig_map = getattr(fill_view, '_wt3_orig_pad_ids', None) or {}

    def _mark_pt(px, py, r, pad=None):
        half = fm.cell / 2.0
        rr = r + half + JOIN_TOL_MM
        i0 = max(0, int(math.floor((px - rr - fm.x0) / fm.cell)))
        i1 = min(labels.shape[0] - 1, int(math.ceil((px + rr - fm.x0) / fm.cell)))
        j0 = max(0, int(math.floor((py - rr - fm.y0) / fm.cell)))
        j1 = min(labels.shape[1] - 1, int(math.ceil((py + rr - fm.y0) / fm.cell)))
        if i0 > i1 or j0 > j1:
            return
        sub = labels[i0:i1 + 1, j0:j1 + 1]
        if not (sub > 0).any():
            return
        ai, aj = np.nonzero(sub > 0)
        for di, dj in zip(ai.tolist(), aj.tolist()):
            c = int(sub[di, dj])
            if c in kept:
                continue
            fx = fm.x0 + (i0 + di + 0.5) * fm.cell
            fy = fm.y0 + (j0 + dj + 0.5) * fm.cell
            if pad is not None:
                if point_to_pad_distance(fx, fy, pad) <= half + JOIN_TOL_MM:
                    kept.add(c)
            elif math.hypot(fx - px, fy - py) <= rr:
                kept.add(c)

    for p in (fill_view.pads_by_net.get(fnet) or ()):
        if getattr(p, 'pad_type', '') == 'np_thru_hole':
            continue
        if layer not in pad_copper_layers(p, copper):
            continue
        oid = orig_map.get(id(p), id(p))
        if not _pad_joins_zone(raw_pcb, p, oid, fz, zmap, pocc):
            continue
        _mark_pt(p.global_x, p.global_y, math.hypot(p.size_x, p.size_y) / 2.0, pad=p)
    for v in (fill_view.vias or ()):
        if v.net_id == fnet and layer in via_copper_layers(v, copper):
            _mark_pt(v.x, v.y, v.size / 2.0)
    for s in (fill_view.segments or ()):
        if s.net_id == fnet and s.layer == layer and not getattr(s, 'graphic', False):
            slen = math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
            nsteps = max(1, int(math.ceil(slen / max(fm.cell, 0.05))))
            for si in range(nsteps + 1):
                frac = si / nsteps
                _mark_pt(s.start_x + frac * (s.end_x - s.start_x),
                         s.start_y + frac * (s.end_y - s.start_y),
                         s.width / 2.0)

    for am_x0, am_y0, am_cell, am_mask in (extra_anchor_masks or ()):
        if not am_mask.any():
            continue
        ax = fm.x0 + (np.arange(labels.shape[0]) + 0.5) * fm.cell
        ay = fm.y0 + (np.arange(labels.shape[1]) + 0.5) * fm.cell
        ai = np.floor((ax - am_x0) / am_cell).astype(np.int64)
        aj = np.floor((ay - am_y0) / am_cell).astype(np.int64)
        vi = np.nonzero((ai >= 0) & (ai < am_mask.shape[0]))[0]
        vj = np.nonzero((aj >= 0) & (aj < am_mask.shape[1]))[0]
        if len(vi) and len(vj):
            sub_l = labels[np.ix_(vi, vj)]
            sub_a = am_mask[np.ix_(ai[vi], aj[vj])]
            hit_c = sub_l[(sub_l > 0) & sub_a]
            if len(hit_c):
                for c in np.unique(hit_c).tolist():
                    kept.add(int(c))

    if mode == 2:
        min_area = float(getattr(fz, 'island_area_min', None) or 0.0)
        cell_area = fm.cell * fm.cell
        uniq, counts = np.unique(labels, return_counts=True)
        for c, cnt in zip(uniq.tolist(), counts.tolist()):
            if c > 0 and cnt * cell_area >= min_area:
                kept.add(int(c))

    if not kept:
        return np.zeros(labels.shape, dtype=bool)
    return np.isin(labels, list(kept))


def _finite_nonneg_float(val, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite non-negative number")
    try:
        fv = float(val)
    except OverflowError as e:
        raise ValueError(f"{label} overflows float") from e
    if not math.isfinite(fv) or fv < 0:
        raise ValueError(f"{label} must be a finite non-negative number")
    return fv


def _finite_pos_float(val, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite positive number")
    try:
        fv = float(val)
    except OverflowError as e:
        raise ValueError(f"{label} overflows float") from e
    if not math.isfinite(fv) or fv <= 0:
        raise ValueError(f"{label} must be a finite positive number")
    return fv


def layer_heights(pcb_data) -> Tuple[Dict[str, float], str]:
    """({copper layer: depth of its centre below the top copper's, mm}, where
    the depths come from). A via's barrel between two layers is the span
    between their depths. From the stackup's own copper and dielectrics when
    it lists every copper layer ('stackup'); else the board's declared
    thickness (`board_info.board_thickness`), the copper layers spread evenly
    through it ('board thickness'); else DEFAULT_BOARD_THICKNESS_MM
    ('assumed')."""
    info = pcb_data.board_info
    copper = list(getattr(info, 'copper_layers', None) or [])
    stackup = getattr(info, 'stackup', None) or []
    depth, out, top = 0.0, {}, None
    for entry in stackup:
        t = float(getattr(entry, 'thickness', 0.0) or 0.0)
        if entry.layer_type == 'copper':
            if top is None:
                top = t / 2.0
            out[entry.name] = depth + t / 2.0 - top
        if top is not None:
            depth += t
    if copper and all(layer in out for layer in copper):
        return {layer: out[layer] for layer in copper}, 'stackup'
    thickness = getattr(info, 'board_thickness', None)
    if not thickness or thickness <= 0:
        thickness = _declared_board_thickness(pcb_data, stackup)
    source = 'board thickness'
    if not thickness or thickness <= 0:
        thickness, source = DEFAULT_BOARD_THICKNESS_MM, 'assumed'
    n = max(len(copper) - 1, 1)
    return {layer: i * thickness / n for i, layer in enumerate(copper)}, source


class _SegGrid:
    """Bucket grid of track segments per layer, each under its copper's box."""

    def __init__(self, segs):
        self.cells: Dict[Tuple[str, int, int], List[int]] = {}
        for j, s in enumerate(segs):
            r = s.width / 2.0
            for key in self._keys(s.layer, min(s.start_x, s.end_x) - r,
                                  min(s.start_y, s.end_y) - r,
                                  max(s.start_x, s.end_x) + r,
                                  max(s.start_y, s.end_y) + r):
                self.cells.setdefault(key, []).append(j)

    @staticmethod
    def _keys(layer, x0, y0, x1, y1):
        for i in range(int(math.floor(x0 / _GRID_MM)), int(math.floor(x1 / _GRID_MM)) + 1):
            for j in range(int(math.floor(y0 / _GRID_MM)), int(math.floor(y1 / _GRID_MM)) + 1):
                yield layer, i, j

    def near(self, layer, x0, y0, x1, y1) -> List[int]:
        """Segments of ``layer`` whose box meets the box (x0, y0)-(x1, y1)."""
        found = set()
        for key in self._keys(layer, x0, y0, x1, y1):
            found.update(self.cells.get(key, ()))
        return sorted(found)


def _crossing(s, t) -> Optional[Tuple[float, float]]:
    """Where the centrelines of segments ``s`` and ``t`` properly cross."""
    from geometry_utils import segments_intersect
    if not segments_intersect(s.start_x, s.start_y, s.end_x, s.end_y,
                              t.start_x, t.start_y, t.end_x, t.end_y):
        return None
    ax, ay = s.end_x - s.start_x, s.end_y - s.start_y
    bx, by = t.end_x - t.start_x, t.end_y - t.start_y
    den = ax * by - ay * bx
    if abs(den) < 1e-12:
        return None
    u = ((t.start_x - s.start_x) * by - (t.start_y - s.start_y) * bx) / den
    return s.start_x + u * ax, s.start_y + u * ay


class _Network:
    """Nodes and resistors of one net."""

    def __init__(self):
        self.parent: List[int] = []
        self.edges: List[dict] = []

    def node(self) -> int:
        self.parent.append(len(self.parent))
        return len(self.parent) - 1

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def join(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def resistor(self, a: int, b: int, ohms: float, **what) -> None:
        self.edges.append(dict(what, a=a, b=b, ohms=ohms))


def _coalesce_collinear_segments(segs: list):
    """Merge end-to-end collinear segments of the same layer and exact width
    into single straight segments so subdividing a straight trace never creates
    spurious end-cap overlap shortcuts. Returns `(merged_segs, members)` where
    `members[m]` is `[(orig_idx, t0, t1), ...]` mapping parameter intervals on
    `merged_segs[m]` back to the original `segs` indices for current reporting."""
    from types import SimpleNamespace
    if len(segs) <= 1:
        return list(segs), [[(i, 0.0, 1.0)] for i in range(len(segs))]

    pt_inc: Dict[Tuple[str, float, int, int], List[Tuple[int, int]]] = {}
    unit_dir: List[Optional[Tuple[float, float]]] = []
    for i, s in enumerate(segs):
        seg_l = math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
        if seg_l <= JOIN_TOL_MM:
            unit_dir.append(None)
            continue
        unit_dir.append(((s.end_x - s.start_x) / seg_l, (s.end_y - s.start_y) / seg_l))
        # Exact width key (never merge unequal widths like 0.0996 and 0.1004 mm)
        k0 = (s.layer, float(s.width), int(round(s.start_x * 1000.0)), int(round(s.start_y * 1000.0)))
        k1 = (s.layer, float(s.width), int(round(s.end_x * 1000.0)), int(round(s.end_y * 1000.0)))
        pt_inc.setdefault(k0, []).append((i, 0))
        pt_inc.setdefault(k1, []).append((i, 1))

    link: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for _key, inc in pt_inc.items():
        if len(inc) < 2:
            continue
        out_vecs = []
        for idx_s, eb in inc:
            ux, uy = unit_dir[idx_s]
            out_vecs.append((ux, uy) if eb == 0 else (-ux, -uy))
        # Group incident ends by collinear direction (exact cross <= 1e-9)
        by_axis: Dict[Tuple[int, int], List[int]] = {}
        for k_pos, (vx, vy) in enumerate(out_vecs):
            ax, ay = (vx, vy) if (vx > 1e-9 or (abs(vx) <= 1e-9 and vy > 0)) else (-vx, -vy)
            akey = (int(round(ax * 10000.0)), int(round(ay * 10000.0)))
            by_axis.setdefault(akey, []).append(k_pos)
        for positions in by_axis.values():
            if len(positions) != 2:
                continue
            p0, p1 = positions
            i0, eb0 = inc[p0]
            i1, eb1 = inc[p1]
            if i0 == i1:
                continue
            s0, s1 = segs[i0], segs[i1]
            if abs(float(s0.width) - float(s1.width)) > 1e-12:
                continue
            v0, v1 = out_vecs[p0], out_vecs[p1]
            cross = abs(v0[0] * v1[1] - v0[1] * v1[0])
            dot = v0[0] * v1[0] + v0[1] * v1[1]
            if cross <= 1e-9 and dot < 0.0:
                x0, y0 = (s0.start_x, s0.start_y) if eb0 == 0 else (s0.end_x, s0.end_y)
                x1, y1 = (s1.start_x, s1.start_y) if eb1 == 0 else (s1.end_x, s1.end_y)
                if math.hypot(x0 - x1, y0 - y1) <= JOIN_TOL_MM:
                    link[(i0, eb0)] = (i1, eb1)
                    link[(i1, eb1)] = (i0, eb0)

    if not link:
        return list(segs), [[(i, 0.0, 1.0)] for i in range(len(segs))]

    visited = [False] * len(segs)
    merged_segs = []
    members: List[List[Tuple[int, float, float]]] = []

    for i in range(len(segs)):
        if visited[i]:
            continue
        if (i, 0) not in link and (i, 1) not in link:
            visited[i] = True
            merged_segs.append(segs[i])
            members.append([(i, 0.0, 1.0)])
            continue
        cur, enter_eb = i, 0
        seen_walk = {cur}
        while (cur, enter_eb) in link:
            nxt, nxt_eb = link[(cur, enter_eb)]
            if nxt in seen_walk:
                break
            seen_walk.add(nxt)
            cur = nxt
            enter_eb = 1 - nxt_eb
        chain: List[Tuple[int, int]] = []
        c_idx, start_eb = cur, enter_eb
        while not visited[c_idx]:
            visited[c_idx] = True
            chain.append((c_idx, start_eb))
            exit_eb = 1 - start_eb
            if (c_idx, exit_eb) not in link:
                break
            nxt, nxt_eb = link[(c_idx, exit_eb)]
            if visited[nxt]:
                break
            c_idx, start_eb = nxt, nxt_eb

        s_first, eb_first = segs[chain[0][0]], chain[0][1]
        s_last, eb_last = segs[chain[-1][0]], 1 - chain[-1][1]
        sx, sy = (s_first.start_x, s_first.start_y) if eb_first == 0 else (s_first.end_x, s_first.end_y)
        ex, ey = (s_last.start_x, s_last.start_y) if eb_last == 0 else (s_last.end_x, s_last.end_y)
        total_len = math.hypot(ex - sx, ey - sy)
        # Verify BOTH endpoints of EVERY segment in the chain lie within 1e-6 mm
        # of the merged chord (symmetric under reversal; prevents any shallow bend
        # or tolerance-stepped joint from shifting off a pad or behaving asymmetrically).
        chord_ok = total_len > JOIN_TOL_MM
        if chord_ok and len(chain) > 1:
            ux_c, uy_c = (ex - sx) / total_len, (ey - sy) / total_len
            for c_i, _c_eb in chain:
                sc = segs[c_i]
                for vx, vy in ((sc.start_x, sc.start_y), (sc.end_x, sc.end_y)):
                    perp = abs((vx - sx) * uy_c - (vy - sy) * ux_c)
                    if perp > 1e-6:
                        chord_ok = False
                        break
                if not chord_ok:
                    break
        if not chord_ok:
            for c_i, _eb in chain:
                merged_segs.append(segs[c_i])
                members.append([(c_i, 0.0, 1.0)])
            continue
        dx, dy = ex - sx, ey - sy
        inv_l2 = 1.0 / (total_len * total_len)
        m_list: List[Tuple[int, float, float]] = []
        for c_i, c_eb in chain:
            sc = segs[c_i]
            ax, ay = (sc.start_x, sc.start_y) if c_eb == 0 else (sc.end_x, sc.end_y)
            bx, by = (sc.end_x, sc.end_y) if c_eb == 0 else (sc.start_x, sc.start_y)
            t0 = min(1.0, max(0.0, ((ax - sx) * dx + (ay - sy) * dy) * inv_l2))
            t1 = min(1.0, max(0.0, ((bx - sx) * dx + (by - sy) * dy) * inv_l2))
            if t0 > t1:
                t0, t1 = t1, t0
            m_list.append((c_i, t0, t1))
        merged_segs.append(SimpleNamespace(
            start_x=sx, start_y=sy, end_x=ex, end_y=ey,
            width=s_first.width, layer=s_first.layer, net_id=s_first.net_id,
        ))
        members.append(m_list)
    return merged_segs, members


def solve_net(pcb_data, net_id: int, sources: Iterable[str], loads: Dict[str, float],
              via_plating_mm: float = DEFAULT_VIA_PLATING_MM,
              temp_rise_c: float = 10.0,
              pour_mesh_mm: float = DEFAULT_POUR_MESH_MM) -> dict:
    """Solve one net. ``sources`` are pad references ("J1.1") held at 0 V of
    drop; ``loads`` maps a pad reference to the current it draws, in A. A
    reference names every pad of that part with that number, as one terminal.

    Returns a dict: `loads` (each with `drop_mv`, or `unreached` when no
    copper path joins it to a source), `vias` and `segments` (each
    with `current_a`, `rating_a`, `over`), `total_current_a`,
    `stated_current_a`, `max_drop_mv`, `pours` (each pour solved: layer,
    cells, mesh), `not_modelled` (what was left out of the solve), `errors`
    (references that are not pads of the net), and `complete` with
    `incomplete` (why not). A solve is INCOMPLETE when a stated load is left
    out -- no copper path to a source, or not a pad of the net -- or the net
    has no source: the other loads are then solved as if it drew nothing, so
    `max_drop_mv` and every current read low."""
    via_plating_mm = _finite_pos_float(via_plating_mm, 'via_plating_mm')
    temp_rise_c = _finite_pos_float(temp_rise_c, 'temp_rise_c')
    pour_mesh_mm = _finite_pos_float(pour_mesh_mm, 'pour_mesh_mm')
    loads = {k: _finite_nonneg_float(v, f"load {k}") for k, v in loads.items()}
    from check_drc import (point_to_pad_distance, pad_copper_layers, pad_copper_gap,
                           segment_pad_gap)
    from geometry_utils import via_copper_layers, point_to_segment_distance
    from mounting_holes import _normalized_pcb_for_transforms
    import numpy as np

    raw_pcb = pcb_data
    norm_pcb = _normalized_pcb_for_transforms(pcb_data)
    orig_id_map = getattr(norm_pcb, '_wt3_orig_pad_ids', None) or {}
    pad_occ = _pad_occ_map(raw_pcb)

    copper = list(getattr(norm_pcb.board_info, 'copper_layers', None) or [])
    heights, heights_from = layer_heights(raw_pcb)
    net = norm_pcb.nets.get(net_id)
    net_name = net.name if net else f"net_{net_id}"
    pads = [p for p in (getattr(norm_pcb, 'pads_by_net', None) or {}).get(net_id, [])
            if getattr(p, 'pad_type', '') != 'np_thru_hole']
    orig_pad_ids = [orig_id_map.get(id(p), id(p)) for p in pads]
    # pads of one part that share a number are one pin: a source or a load
    # names every one of them, joined as one terminal
    by_ref: Dict[str, List[int]] = {}
    for k, p in enumerate(pads):
        by_ref.setdefault(pad_ref(p), []).append(k)
    orig_segs = [s for s in pcb_data.segments if s.net_id == net_id
                 and not getattr(s, 'graphic', False) and s.width and s.width > 0
                 and s.layer in copper]
    segs, seg_members = _coalesce_collinear_segments(orig_segs)
    vias = [v for v in pcb_data.vias if v.net_id == net_id]
    result = {'net': net_name, 'loads': [], 'vias': [], 'segments': [], 'pours': [],
              'errors': [], 'not_modelled': [], 'via_plating_mm': via_plating_mm,
              'temp_rise_c': temp_rise_c, 'resistivity_ohm_m': COPPER_RESISTIVITY,
              'stated_current_a': round(sum(float(a) for a in loads.values()), 6),
              'via_height_from': heights_from}
    if vias and heights_from == 'assumed':
        result['not_modelled'].append(
            f"via height: the board declares neither a stackup nor a thickness, so "
            f"each barrel spans {DEFAULT_BOARD_THICKNESS_MM:g} mm of assumed board")
    sources = list(sources)
    for ref in sources + list(loads):
        if ref not in by_ref:
            result['errors'].append(f"{ref} is not a pad of {net_name}")
    sources = [r for r in sources if r in by_ref]
    loads = {r: float(a) for r, a in loads.items() if r in by_ref}
    if not sources:
        result['errors'].append(f"{net_name}: no source pad")
    from kicad_parser import pour_zones
    zones = [z for z in pour_zones(getattr(pcb_data, 'zones', None)) if z.net_id == net_id]

    nw = _Network()
    # pads and vias: one node per copper layer each stands on, joined solid
    # for a pad (its copper is one piece) and through the barrel for a via
    pad_nodes: List[Dict[str, int]] = []
    for p in pads:
        nodes = {layer: nw.node() for layer in copper if layer in pad_copper_layers(p, copper)}
        ids = list(nodes.values())
        for other in ids[1:]:
            nw.join(ids[0], other)
        pad_nodes.append(nodes)
    for members in by_ref.values():
        firsts = [next(iter(pad_nodes[k].values())) for k in members if pad_nodes[k]]
        for other in firsts[1:]:
            nw.join(firsts[0], other)
    via_nodes: List[Dict[str, int]] = []
    for v in vias:
        via_nodes.append({layer: nw.node() for layer in via_copper_layers(v, copper)})

    # every point a track is cut at: its own ends, and each contact with other
    # copper part-way along it
    cuts: List[List[Tuple[float, int]]] = []
    ends: List[Tuple[int, int]] = []
    lengths: List[float] = []
    for s in segs:
        a, b = nw.node(), nw.node()
        ends.append((a, b))
        cuts.append([(0.0, a), (1.0, b)])
        lengths.append(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y))
    grid = _SegGrid(segs)
    widest = max((s.width for s in segs), default=0.0)

    def seg_ends(j):
        s = segs[j]
        return (((s.start_x, s.start_y), ends[j][0]), ((s.end_x, s.end_y), ends[j][1]))

    def node_at(j, px, py) -> int:
        """The node of track ``j`` at the point of its centreline nearest
        (px, py): one of its ends within JOIN_TOL_MM, else a new cut."""
        s = segs[j]
        if lengths[j] <= JOIN_TOL_MM:
            return ends[j][0]
        dx, dy = s.end_x - s.start_x, s.end_y - s.start_y
        t = ((px - s.start_x) * dx + (py - s.start_y) * dy) / (lengths[j] ** 2)
        t = min(1.0, max(0.0, t))
        if t * lengths[j] <= JOIN_TOL_MM:
            return ends[j][0]
        if (1.0 - t) * lengths[j] <= JOIN_TOL_MM:
            return ends[j][1]
        node = nw.node()
        cuts[j].append((t, node))
        return node

    def near_box(layer, x0, y0, x1, y1, reach):
        return grid.near(layer, x0 - reach, y0 - reach, x1 + reach, y1 + reach)

    # track to track (Pass 1): exact endpoint-on-segment contacts (<= JOIN_TOL_MM)
    # and centerline crossings; ALL nearby pairs with interior copper overlap
    # (even pairs that also cross elsewhere) are recorded for Pass 2 continuous
    # overlap-strip conductance.
    overlap_pairs: List[Tuple[int, int, float]] = []
    for i, s in enumerate(segs):
        hw = s.width / 2.0
        for j in near_box(s.layer, min(s.start_x, s.end_x), min(s.start_y, s.end_y),
                          max(s.start_x, s.end_x), max(s.start_y, s.end_y),
                          hw + widest / 2.0 + JOIN_TOL_MM):
            if j <= i:
                continue
            t = segs[j]
            cap_overlap_limit = hw + t.width / 2.0 - JOIN_TOL_MM
            for mine, other in ((i, j), (j, i)):
                o = segs[other]
                for (ex, ey), end in seg_ends(mine):
                    if point_to_segment_distance(ex, ey, o.start_x, o.start_y,
                                                 o.end_x, o.end_y) <= JOIN_TOL_MM:
                        nw.join(end, node_at(other, ex, ey))
            at = _crossing(s, t)
            if at is not None:
                nw.join(node_at(i, *at), node_at(j, *at))
            if cap_overlap_limit > JOIN_TOL_MM:
                overlap_pairs.append((i, j, cap_overlap_limit))

    # via to track: the via's copper disc on a layer meets the track's copper
    for v, nodes in zip(vias, via_nodes):
        r = v.size / 2.0
        for layer, node in nodes.items():
            for j in near_box(layer, v.x, v.y, v.x, v.y, r + widest / 2.0 + JOIN_TOL_MM):
                t = segs[j]
                if point_to_segment_distance(v.x, v.y, t.start_x, t.start_y, t.end_x,
                                             t.end_y) <= r + t.width / 2.0 + JOIN_TOL_MM:
                    nw.join(node, node_at(j, v.x, v.y))

    # pad to track, via and pad: wherever their copper meets the pad's. A
    # track end within its half-width of the pad joins there; a track that
    # only passes over the pad is cut at the point nearest the pad's centre
    for k, (p, nodes) in enumerate(zip(pads, pad_nodes)):
        reach_p = math.hypot(p.size_x, p.size_y) / 2.0
        for layer, node in nodes.items():
            for j in near_box(layer, p.global_x, p.global_y, p.global_x, p.global_y,
                              reach_p + widest / 2.0 + JOIN_TOL_MM):
                t = segs[j]
                hw = t.width / 2.0 + JOIN_TOL_MM
                if segment_pad_gap(t.start_x, t.start_y, t.end_x, t.end_y, p) > hw:
                    continue
                landed = False
                for (ex, ey), end in seg_ends(j):
                    if point_to_pad_distance(ex, ey, p) <= hw:
                        nw.join(node, end)
                        landed = True
                if not landed:
                    nw.join(node, node_at(j, p.global_x, p.global_y))
            for v, vn in zip(vias, via_nodes):
                if layer in vn and point_to_pad_distance(v.x, v.y, p) <= \
                        v.size / 2.0 + JOIN_TOL_MM:
                    nw.join(node, vn[layer])
            for q, qn in zip(pads[k + 1:], pad_nodes[k + 1:]):
                if layer not in qn or math.hypot(q.global_x - p.global_x,
                                                 q.global_y - p.global_y) > \
                        reach_p + math.hypot(q.size_x, q.size_y) / 2.0 + JOIN_TOL_MM:
                    continue
                if pad_copper_gap(p, q) <= JOIN_TOL_MM:
                    nw.join(node, qn[layer])

    # track to track (Pass 2): continuous overlap-strip conductance for pairs
    # whose copper overlaps (dist < hw1 + hw2 - JOIN_TOL_MM). Because the overlap
    # interval [u_lo, u_hi] and its distributed transverse strips depend ONLY on
    # the geometric copper of the coalesced segments (never on endpoint order,
    # original subdivisions, or crossing flags), the result is invariant to
    # subdivision and endpoint reversal and preserves Rayleigh monotonicity.
    if overlap_pairs:
        def _overlap_interval(src_idx: int, dst_idx: int, limit: float):
            """Exact interval (u_lo, u_hi, u_min, d_min) on segs[src_idx] where
            dist(s(u), segs[dst_idx]) < limit, or None if disjoint."""
            sa, sb = segs[src_idx], segs[dst_idx]
            la = lengths[src_idx]
            if la <= JOIN_TOL_MM:
                d0 = point_to_segment_distance(sa.start_x, sa.start_y,
                                               sb.start_x, sb.start_y, sb.end_x, sb.end_y)
                return (0.0, 0.0, 0.0, d0) if d0 < limit else None
            dx, dy = sa.end_x - sa.start_x, sa.end_y - sa.start_y
            inv_l2 = 1.0 / (la * la)

            def _dist_u(u: float) -> float:
                return point_to_segment_distance(
                    sa.start_x + u * dx, sa.start_y + u * dy,
                    sb.start_x, sb.start_y, sb.end_x, sb.end_y,
                )

            # Candidate minimizers of convex f(u): endpoints, projections of sb's endpoints, crossing
            cands = [0.0, 1.0]
            for px, py in ((sb.start_x, sb.start_y), (sb.end_x, sb.end_y)):
                cands.append(min(1.0, max(0.0, ((px - sa.start_x) * dx + (py - sa.start_y) * dy) * inv_l2)))
            cr = _crossing(sa, sb)
            if cr is not None:
                cands.append(min(1.0, max(0.0, ((cr[0] - sa.start_x) * dx + (cr[1] - sa.start_y) * dy) * inv_l2)))
            u_min, d_min = min(((u, _dist_u(u)) for u in cands), key=lambda kv: kv[1])
            if d_min >= limit:
                return None
            # Binary search for exact interval bounds [u_lo, u_hi]
            if _dist_u(0.0) < limit:
                u_lo = 0.0
            else:
                lo, hi = 0.0, u_min
                for _ in range(24):
                    mid = 0.5 * (lo + hi)
                    if _dist_u(mid) < limit:
                        hi = mid
                    else:
                        lo = mid
                u_lo = hi
            if _dist_u(1.0) < limit:
                u_hi = 1.0
            else:
                lo, hi = u_min, 1.0
                for _ in range(24):
                    mid = 0.5 * (lo + hi)
                    if _dist_u(mid) < limit:
                        lo = mid
                    else:
                        hi = mid
                u_hi = lo
            return (u_lo, u_hi, u_min, d_min)

        for i, j, cap_overlap_limit in overlap_pairs:
            ov_i = _overlap_interval(i, j, cap_overlap_limit)
            ov_j = _overlap_interval(j, i, cap_overlap_limit)
            if ov_i is None and ov_j is None:
                continue
            len_i = (ov_i[1] - ov_i[0]) * lengths[i] if ov_i is not None else -1.0
            len_j = (ov_j[1] - ov_j[0]) * lengths[j] if ov_j is not None else -1.0
            # Choose the segment with the longer overlap interval (tie-break deterministically
            # by canonical geometry so result is invariant to segment ordering)
            if len_i > len_j + 1e-9:
                mine, other, (u_lo, u_hi, u_min, d_min), l_ov = i, j, ov_i, len_i
            elif len_j > len_i + 1e-9:
                mine, other, (u_lo, u_hi, u_min, d_min), l_ov = j, i, ov_j, len_j
            else:
                si_k = min((round(segs[i].start_x, 4), round(segs[i].start_y, 4)),
                           (round(segs[i].end_x, 4), round(segs[i].end_y, 4)))
                sj_k = min((round(segs[j].start_x, 4), round(segs[j].start_y, 4)),
                           (round(segs[j].end_x, 4), round(segs[j].end_y, 4)))
                if ov_i is not None and (ov_j is None or si_k <= sj_k):
                    mine, other, (u_lo, u_hi, u_min, d_min), l_ov = i, j, ov_i, len_i
                else:
                    mine, other, (u_lo, u_hi, u_min, d_min), l_ov = j, i, ov_j, len_j

            sm, so = segs[mine], segs[other]
            oz_m = stackup_copper_oz(raw_pcb, sm.layer)
            sheet_m = COPPER_RESISTIVITY / (oz_m * OZ_TO_METERS)
            w_eff = max(min(sm.width, so.width), 1e-3)

            # Check if the overlap projects onto a non-trivial strip on `other`
            p_lo = (sm.start_x + u_lo * (sm.end_x - sm.start_x),
                    sm.start_y + u_lo * (sm.end_y - sm.start_y))
            p_hi = (sm.start_x + u_hi * (sm.end_x - sm.start_x),
                    sm.start_y + u_hi * (sm.end_y - sm.start_y))
            ol2 = lengths[other] ** 2
            if ol2 > JOIN_TOL_MM ** 2:
                odx, ody = so.end_x - so.start_x, so.end_y - so.start_y
                t_p0 = min(1.0, max(0.0, ((p_lo[0] - so.start_x) * odx + (p_lo[1] - so.start_y) * ody) / ol2))
                t_p1 = min(1.0, max(0.0, ((p_hi[0] - so.start_x) * odx + (p_hi[1] - so.start_y) * ody) / ol2))
                proj_other = abs(t_p1 - t_p0) * lengths[other]
            else:
                proj_other = 0.0

            if proj_other <= JOIN_TOL_MM or l_ov <= JOIN_TOL_MM:
                # Pure end-cap contact (or perpendicular crossing already joined in Pass 1)
                if d_min > JOIN_TOL_MM:
                    ex = sm.start_x + u_min * (sm.end_x - sm.start_x)
                    ey = sm.start_y + u_min * (sm.end_y - sm.start_y)
                    r_cap = sheet_m * (d_min / w_eff)
                    nw.resistor(node_at(mine, ex, ey), node_at(other, ex, ey),
                                r_cap, kind='cap', index=mine)
            else:
                # Continuous side-by-side / oblique overlap strip: orient canonical
                # walk from min(p_lo, p_hi) to max(p_lo, p_hi) for exact reversal symmetry
                if (round(p_lo[0], 6), round(p_lo[1], 6)) > (round(p_hi[0], 6), round(p_hi[1], 6)):
                    u_lo, u_hi = u_hi, u_lo
                step = max(0.25, w_eff * 0.5)
                n_strips = max(1, int(round(l_ov / step)))
                ds = l_ov / n_strips
                for s_k in range(n_strips):
                    uk = u_lo + ((s_k + 0.5) / n_strips) * (u_hi - u_lo)
                    ex = sm.start_x + uk * (sm.end_x - sm.start_x)
                    ey = sm.start_y + uk * (sm.end_y - sm.start_y)
                    dk = point_to_segment_distance(ex, ey, so.start_x, so.start_y,
                                                   so.end_x, so.end_y)
                    if dk <= JOIN_TOL_MM or dk >= cap_overlap_limit:
                        continue
                    r_strip = sheet_m * (dk / ds)
                    nw.resistor(node_at(mine, ex, ey), node_at(other, ex, ey),
                                r_strip, kind='cap', index=mine)

    # pours: reuse FillReader's exact kept-zone masks (shared with
    # reference_plane.py: excluded own-net pads, overlap-anchored foreign pours,
    # circular clearance carving, cross-priority same-net anchoring), then
    # coarsen with local fine-cell sub-component preservation (never shorting
    # across a slot) and exact anisotropic edge resistance (longitudinal
    # distance / transverse conducting width).
    meshed = 0
    if zones:
        from reference_plane import FillReader
        from scipy import ndimage as _ndimage

        zone_index_map = _build_zone_mode_map(raw_pcb)
        zone_layers = sorted({z.layer for z in zones if z.layer in copper})
        models_by_layer: Dict[str, List[Tuple[object, object, object]]] = {}
        modeled_net_zones = 0
        try:
            reader = FillReader(raw_pcb)
            for layer in zone_layers:
                kept_entries = reader._layer_kept_zones(layer)
                own_entries = [(z_obj, m, kept_mask) for z_obj, m, kept_mask in kept_entries
                               if z_obj.net_id == net_id]
                modeled_net_zones += len(own_entries)
                non_empty = [(z_obj, m, kept_mask) for z_obj, m, kept_mask in own_entries
                             if kept_mask.any()]
                if non_empty:
                    models_by_layer[layer] = non_empty
        except Exception as e:                                 # noqa: BLE001
            models_by_layer = {}
            modeled_net_zones = 0
            result['not_modelled'].append(f"copper pours of {net_name}: the fill "
                                          f"model could not be built ({e})")

        for layer, carved_zones in sorted(models_by_layer.items()):
            oz = stackup_copper_oz(raw_pcb, layer)
            sheet_ohms = COPPER_RESISTIVITY / (oz * OZ_TO_METERS)

            if len(carved_zones) == 1:
                _z0, m0, union_mask = carved_zones[0]
                u_x0, u_y0, u_cell = m0.x0, m0.y0, m0.cell
            else:
                u_cell = min(m.cell for _z, m, _mk in carved_zones)
                u_x0 = min(m.x0 for _z, m, _mk in carved_zones)
                u_y0 = min(m.y0 for _z, m, _mk in carved_zones)
                u_x1 = max(m.x0 + m.nx * m.cell for _z, m, _mk in carved_zones)
                u_y1 = max(m.y0 + m.ny * m.cell for _z, m, _mk in carved_zones)
                u_nx = max(1, int(math.ceil((u_x1 - u_x0) / u_cell)))
                u_ny = max(1, int(math.ceil((u_y1 - u_y0) / u_cell)))
                union_mask = np.zeros((u_nx, u_ny), dtype=bool)
                ux = u_x0 + (np.arange(u_nx) + 0.5) * u_cell
                uy = u_y0 + (np.arange(u_ny) + 0.5) * u_cell
                for _z, m, zmask in carved_zones:
                    zi = np.floor((ux - m.x0) / m.cell).astype(np.int64)
                    zj = np.floor((uy - m.y0) / m.cell).astype(np.int64)
                    vi = np.nonzero((zi >= 0) & (zi < m.nx))[0]
                    vj = np.nonzero((zj >= 0) & (zj < m.ny))[0]
                    if len(vi) and len(vj):
                        union_mask[np.ix_(vi, vj)] |= zmask[np.ix_(zi[vi], zj[vj])]

            labels, _ncomp = _ndimage.label(union_mask)
            comp_ids = [int(c) for c in np.unique(labels) if c > 0]
            if not comp_ids:
                continue

            pad_join_ok: Dict[int, bool] = {}
            for p, oid, nodes in zip(pads, orig_pad_ids, pad_nodes):
                if layer not in nodes:
                    continue
                ok = False
                for z_obj, m, zmask in carved_zones:
                    if not _pad_joins_zone(raw_pcb, p, oid, z_obj, zone_index_map, pad_occ):
                        continue
                    reach_p = math.hypot(p.size_x, p.size_y) / 2.0 + m.cell / 2.0 + JOIN_TOL_MM
                    i0 = max(0, int(math.floor((p.global_x - reach_p - m.x0) / m.cell)))
                    i1 = min(zmask.shape[0] - 1, int(math.ceil((p.global_x + reach_p - m.x0) / m.cell)))
                    j0 = max(0, int(math.floor((p.global_y - reach_p - m.y0) / m.cell)))
                    j1 = min(zmask.shape[1] - 1, int(math.ceil((p.global_y + reach_p - m.y0) / m.cell)))
                    if i0 <= i1 and j0 <= j1 and zmask[i0:i1 + 1, j0:j1 + 1].any():
                        ok = True
                        break
                pad_join_ok[oid] = ok

            nx_u, ny_u = labels.shape
            max_span = max(nx_u, ny_u)
            if pour_mesh_mm >= max_span * u_cell:
                k = max_span
            else:
                k = max(1, min(max_span, int(round(pour_mesh_mm / u_cell))))
            idx_x = np.arange(0, nx_u, k, dtype=np.int64)
            idx_y = np.arange(0, ny_u, k, dtype=np.int64)
            cx, cy = len(idx_x), len(idx_y)
            side = u_cell * min(k, max(nx_u, ny_u))
            wx = np.minimum(k, nx_u - idx_x).astype(np.int64)
            wy = np.minimum(k, ny_u - idx_y).astype(np.int64)
            xs = u_x0 + (idx_x + 0.5 * wx) * u_cell
            ys = u_y0 + (idx_y + 0.5 * wy) * u_cell
            cell_denom = np.outer(wx, wy)
            u_cell2 = u_cell * u_cell

            layer_cells_total = 0
            for cid in comp_ids:
                fill = (labels == cid)
                counts_x = np.add.reduceat(fill.astype(np.int32), idx_x, axis=0)
                counts_xy = np.add.reduceat(counts_x, idx_y, axis=1)
                full_blk = (counts_xy == cell_denom)
                part_blk = (counts_xy > 0) & (~full_blk)
                if not (full_blk.any() or part_blk.any()):
                    continue

                first = len(nw.parent)
                full_ids = np.full((cx, cy), -1, dtype=np.int64)
                n_full = int(full_blk.sum())
                node_cx: List[float] = []
                node_cy: List[float] = []
                node_area: List[float] = []
                node_sx: List[float] = []
                node_sy: List[float] = []
                if n_full > 0:
                    nw.parent.extend(range(first, first + n_full))
                    full_ids[full_blk] = np.arange(first, first + n_full, dtype=np.int64)
                    fi_b, fj_b = np.nonzero(full_blk)
                    node_cx.extend(xs[fi_b].tolist())
                    node_cy.extend(ys[fj_b].tolist())
                    sx_f = wx[fi_b] * u_cell
                    sy_f = wy[fj_b] * u_cell
                    node_sx.extend(sx_f.tolist())
                    node_sy.extend(sy_f.tolist())
                    node_area.extend((sx_f * sy_f).tolist())

                if k == 1:
                    fine_node_id = full_ids
                else:
                    # Bound allocation strictly to (nx_u, ny_u), never (cx*k, cy*k)
                    fine_node_id = np.repeat(np.repeat(full_ids, wx, axis=0), wy, axis=1)
                    if part_blk.any():
                        sub_k = max(1, min(k, int(round(0.25 / u_cell))))
                        pi_arr, pj_arr = np.nonzero(part_blk)
                        for ci, cj in zip(pi_arr.tolist(), pj_arr.tolist()):
                            x0_f = int(idx_x[ci])
                            x1_f = x0_f + int(wx[ci])
                            y0_f = int(idx_y[cj])
                            y1_f = y0_f + int(wy[cj])
                            sub = fill[x0_f:x1_f, y0_f:y1_f]
                            loc, n_loc = _ndimage.label(sub)
                            for m_loc in range(1, n_loc + 1):
                                mask_m = (loc == m_loc)
                                fi_m, fj_m = np.nonzero(mask_m)
                                r0, r1 = int(fi_m.min()), int(fi_m.max())
                                c0, c1 = int(fj_m.min()), int(fj_m.max())
                                crop = mask_m[r0:r1 + 1, c0:c1 + 1]
                                fill_ratio = len(fi_m) / float(crop.shape[0] * crop.shape[1])
                                row_starts = (
                                    np.diff(np.pad(crop.astype(np.int8), ((0, 0), (1, 0))), axis=1) == 1
                                ).sum(axis=1)
                                col_starts = (
                                    np.diff(np.pad(crop.astype(np.int8), ((1, 0), (0, 0))), axis=0) == 1
                                ).sum(axis=0)
                                ortho_convex = (int(row_starts.max()) <= 1) and (int(col_starts.max()) <= 1)
                                need_refine = (
                                    (sub_k < k)
                                    and ((not ortho_convex) or (fill_ratio < 0.98))
                                    and (max(crop.shape[0], crop.shape[1]) > sub_k)
                                )
                                if not need_refine:
                                    nid = nw.node()
                                    fine_node_id[x0_f + fi_m, y0_f + fj_m] = nid
                                    node_cx.append(u_x0 + (x0_f + float(fi_m.mean()) + 0.5) * u_cell)
                                    node_cy.append(u_y0 + (y0_f + float(fj_m.mean()) + 0.5) * u_cell)
                                    node_area.append(len(fi_m) * u_cell2)
                                    node_sx.append((r1 - r0 + 1) * u_cell)
                                    node_sy.append((c1 - c0 + 1) * u_cell)
                                else:
                                    for sr in range(0, crop.shape[0], sub_k):
                                        sr1 = min(crop.shape[0], sr + sub_k)
                                        for sc_i in range(0, crop.shape[1], sub_k):
                                            sc1 = min(crop.shape[1], sc_i + sub_k)
                                            ssub = crop[sr:sr1, sc_i:sc1]
                                            if not ssub.any():
                                                continue
                                            sloc, sn_loc = _ndimage.label(ssub)
                                            for sm in range(1, sn_loc + 1):
                                                nid = nw.node()
                                                sfi, sfj = np.nonzero(sloc == sm)
                                                gfi = x0_f + r0 + sr + sfi
                                                gfj = y0_f + c0 + sc_i + sfj
                                                fine_node_id[gfi, gfj] = nid
                                                node_cx.append(u_x0 + (float(gfi.mean()) + 0.5) * u_cell)
                                                node_cy.append(u_y0 + (float(gfj.mean()) + 0.5) * u_cell)
                                                node_area.append(len(sfi) * u_cell2)
                                                node_sx.append((int(sfi.max()) - int(sfi.min()) + 1) * u_cell)
                                                node_sy.append((int(sfj.max()) - int(sfj.min()) + 1) * u_cell)

                layer_cells_total += len(nw.parent) - first

                # X-edges across all touching fine cells with differing node IDs
                if nx_u > 1:
                    la = fine_node_id[:-1, :]
                    rb = fine_node_id[1:, :]
                    v_mask = (la >= 0) & (rb >= 0) & (la != rb)
                    if v_mask.any():
                        xi_arr, _xj_arr = np.nonzero(v_mask)
                        a_arr = la[v_mask]
                        b_arr = rb[v_mask]
                        keys = (a_arr.astype(np.uint64) << np.uint64(32)) | b_arr.astype(np.uint64)
                        u_keys, u_first, u_cnt = np.unique(
                            keys, return_index=True, return_counts=True
                        )
                        for key, fidx, n_touch in zip(
                                u_keys.tolist(), u_first.tolist(), u_cnt.tolist()):
                            a = int(key >> 32)
                            b = int(key & 0xFFFFFFFF)
                            ia, ib = a - first, b - first
                            x_iface = u_x0 + (int(xi_arr[fidx]) + 1) * u_cell
                            w_iface = n_touch * u_cell
                            w_ya = node_area[ia] / max(node_sx[ia], u_cell)
                            w_yb = node_area[ib] / max(node_sx[ib], u_cell)
                            la_mm = max(x_iface - node_cx[ia], 0.5 * u_cell)
                            lb_mm = max(node_cx[ib] - x_iface, 0.5 * u_cell)
                            r_edge = sheet_ohms * (
                                la_mm / max(min(w_ya, w_iface), u_cell)
                                + lb_mm / max(min(w_yb, w_iface), u_cell)
                            )
                            nw.resistor(a, b, r_edge, kind='pour', index=meshed)

                # Y-edges across all touching fine cells with differing node IDs
                if ny_u > 1:
                    ba = fine_node_id[:, :-1]
                    tb = fine_node_id[:, 1:]
                    v_mask = (ba >= 0) & (tb >= 0) & (ba != tb)
                    if v_mask.any():
                        _yi_arr, yj_arr = np.nonzero(v_mask)
                        a_arr = ba[v_mask]
                        b_arr = tb[v_mask]
                        keys = (a_arr.astype(np.uint64) << np.uint64(32)) | b_arr.astype(np.uint64)
                        u_keys, u_first, u_cnt = np.unique(
                            keys, return_index=True, return_counts=True
                        )
                        for key, fidx, n_touch in zip(
                                u_keys.tolist(), u_first.tolist(), u_cnt.tolist()):
                            a = int(key >> 32)
                            b = int(key & 0xFFFFFFFF)
                            ia, ib = a - first, b - first
                            y_iface = u_y0 + (int(yj_arr[fidx]) + 1) * u_cell
                            w_iface = n_touch * u_cell
                            w_xa = node_area[ia] / max(node_sy[ia], u_cell)
                            w_xb = node_area[ib] / max(node_sy[ib], u_cell)
                            la_mm = max(y_iface - node_cy[ia], 0.5 * u_cell)
                            lb_mm = max(node_cy[ib] - y_iface, 0.5 * u_cell)
                            r_edge = sheet_ohms * (
                                la_mm / max(min(w_xa, w_iface), u_cell)
                                + lb_mm / max(min(w_xb, w_iface), u_cell)
                            )
                            nw.resistor(a, b, r_edge, kind='pour', index=meshed)

                def fill_contact(px, py, reach, pad=None, first_only=True,
                                 fill=fill, u_x0=u_x0, u_y0=u_y0, u_cell=u_cell):
                    half = u_cell / 2.0
                    r = reach + half
                    i0 = max(0, int(math.floor((px - r - u_x0) / u_cell)))
                    i1 = min(fill.shape[0] - 1, int(math.ceil((px + r - u_x0) / u_cell)))
                    j0 = max(0, int(math.floor((py - r - u_y0) / u_cell)))
                    j1 = min(fill.shape[1] - 1, int(math.ceil((py + r - u_y0) / u_cell)))
                    if i0 > i1 or j0 > j1 or not fill[i0:i1 + 1, j0:j1 + 1].any():
                        return []
                    hits = []
                    ai, aj = np.nonzero(fill[i0:i1 + 1, j0:j1 + 1])
                    for di, dj in zip(ai.tolist(), aj.tolist()):
                        a, b = i0 + di, j0 + dj
                        fx = u_x0 + (a + 0.5) * u_cell
                        fy = u_y0 + (b + 0.5) * u_cell
                        if pad is not None:
                            if point_to_pad_distance(fx, fy, pad) > half + JOIN_TOL_MM:
                                continue
                        elif math.hypot(fx - px, fy - py) > reach + half + JOIN_TOL_MM:
                            continue
                        hits.append((a, b))
                        if first_only:
                            return hits
                    return hits

                def contact_cells(touch, fine_node_id=fine_node_id):
                    out = set()
                    for a, b in touch:
                        nid = int(fine_node_id[a, b])
                        if nid >= 0:
                            out.add(nid)
                    return sorted(out)

                for v, nodes in zip(vias, via_nodes):
                    if layer in nodes:
                        touch = fill_contact(v.x, v.y, v.size / 2.0, first_only=False)
                        if not touch:
                            continue
                        for c in contact_cells(touch):
                            nw.join(nodes[layer], c)
                for p, oid, nodes in zip(pads, orig_pad_ids, pad_nodes):
                    if layer not in nodes or not pad_join_ok.get(oid, False):
                        continue
                    reach = math.hypot(p.size_x, p.size_y) / 2.0
                    touch = fill_contact(p.global_x, p.global_y, reach, pad=p, first_only=False)
                    if not touch:
                        continue
                    for c in contact_cells(touch):
                        nw.join(nodes[layer], c)
                cell_first_tap: Dict[int, Tuple[float, float]] = {}
                for j, t in enumerate(segs):
                    if t.layer != layer:
                        continue
                    seg_len = lengths[j]
                    nsteps = max(1, int(math.ceil(seg_len / u_cell))) if seg_len > JOIN_TOL_MM else 1
                    seg_tapped = set()
                    for si in range(nsteps + 1):
                        frac = si / nsteps
                        px = t.start_x + frac * (t.end_x - t.start_x)
                        py = t.start_y + frac * (t.end_y - t.start_y)
                        touch = fill_contact(px, py, t.width / 2.0, first_only=True)
                        if not touch:
                            continue
                        a0, b0 = touch[0]
                        c_id = int(fine_node_id[a0, b0])
                        if c_id >= 0:
                            if c_id in seg_tapped:
                                continue
                            seg_tapped.add(c_id)
                            tap = node_at(j, px, py)
                            prev_pt = cell_first_tap.get(c_id)
                            if prev_pt is None:
                                cell_first_tap[c_id] = (px, py)
                                nw.join(tap, c_id)
                            else:
                                d_tap = math.hypot(px - prev_pt[0], py - prev_pt[1])
                                if d_tap <= JOIN_TOL_MM:
                                    nw.join(tap, c_id)
                                else:
                                    ic = c_id - first
                                    w_c = max(min(node_sx[ic], node_sy[ic]), u_cell)
                                    r_spread = sheet_ohms * max(d_tap / w_c, 0.05)
                                    nw.resistor(tap, c_id, r_spread, kind='pour', index=meshed)

            if layer_cells_total > 0:
                result['pours'].append({'layer': layer, 'cells': layer_cells_total,
                                        'mesh_mm': round(side, 4),
                                        'sheet_mohm_per_sq': round(sheet_ohms * 1e3, 4)})
                meshed += 1
        unmeshed = len(zones) - modeled_net_zones
        if unmeshed > 0 and not any('fill model' in n for n in result['not_modelled']):
            result['not_modelled'].append(
                f"{unmeshed} copper pour(s) of {net_name} have no fill model and are "
                f"not solved, so a drop reported here is an upper bound")
        if meshed:
            result['not_modelled'].append(
                "thermal-relief spokes: a pad's contact with a pour is taken as solid")

    # resistors (emitted after pour cuts so mid-segment pour crossings split resistance)
    for i, s in enumerate(segs):
        length = lengths[i]
        oz = stackup_copper_oz(raw_pcb, s.layer)
        ohm_per_mm = COPPER_RESISTIVITY / (s.width * 1e-3 * oz * OZ_TO_METERS) * 1e-3
        pts = sorted(cuts[i], key=lambda c: c[0])
        for (t0, n0), (t1, n1) in zip(pts, pts[1:]):
            if (t1 - t0) * length <= JOIN_TOL_MM:
                nw.join(n0, n1)
                continue
            nw.resistor(n0, n1, ohm_per_mm * length * (t1 - t0), kind='segment',
                        index=i, part_mm=length * (t1 - t0), t0=t0, t1=t1)
    for k, (v, nodes) in enumerate(zip(vias, via_nodes)):
        on = [layer for layer in copper if layer in nodes]
        area_mm2 = via_barrel_area_mm2(v.drill, via_plating_mm)
        for la, lb in zip(on, on[1:]):
            h = abs(heights.get(lb, 0.0) - heights.get(la, 0.0))
            ohms = COPPER_RESISTIVITY * (h * 1e-3) / (area_mm2 * 1e-6) if h > 0 else 0.0
            if ohms <= 0:
                nw.join(nodes[la], nodes[lb])
            else:
                nw.resistor(nodes[la], nodes[lb], ohms, kind='via', index=k,
                            layers=(la, lb), area_mm2=area_mm2)

    # reduce to joined nodes and solve G v = i with the sources at 0
    roots = sorted({nw.find(n) for n in range(len(nw.parent))})
    idx = {r: i for i, r in enumerate(roots)}
    n = len(roots)

    def nid(node):
        return idx[nw.find(node)]

    def pad_node(ref):
        """The terminal of ``ref``: every pad of that part and number."""
        for k in by_ref[ref]:
            if pad_nodes[k]:
                return nid(next(iter(pad_nodes[k].values())))
        return None

    src = {pad_node(r) for r in sources} - {None}
    adj: Dict[int, set] = {i: set() for i in range(n)}
    live = []
    for e in nw.edges:
        a, b = nid(e['a']), nid(e['b'])
        if a == b:
            continue
        live.append((a, b, e))
        adj[a].add(b)
        adj[b].add(a)
    reached, stack = set(src), list(src)
    while stack:
        for m in adj[stack.pop()]:
            if m not in reached:
                reached.add(m)
                stack.append(m)
    volts = np.zeros(n)
    unknown = sorted(reached - src)
    if unknown:
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve
        pos = {m: i for i, m in enumerate(unknown)}
        rows, cols, vals = [], [], []
        rhs = np.zeros(len(unknown))
        for a, b, e in live:
            if a not in reached:
                continue
            c = 1.0 / e['ohms']
            for x, y in ((a, b), (b, a)):
                if x in pos:
                    rows.append(pos[x])
                    cols.append(pos[x])
                    vals.append(c)
                    if y in pos:
                        rows.append(pos[x])
                        cols.append(pos[y])
                        vals.append(-c)
        for ref, amps in loads.items():
            m = pad_node(ref)
            if m in pos:
                rhs[pos[m]] -= amps
        g = coo_matrix((vals, (rows, cols)), shape=(len(unknown), len(unknown))).tocsc()
        sol = np.atleast_1d(spsolve(g, rhs))
        for m, i in pos.items():
            volts[m] = sol[i]

    total = 0.0
    for ref, amps in sorted(loads.items()):
        m = pad_node(ref)
        row = {'pad': ref, 'current_a': amps}
        if m is None or m not in reached:
            row['unreached'] = True
        else:
            row['drop_mv'] = round(float(-volts[m]) * 1e3, 4)
            total += amps
        result['loads'].append(row)
    if any(r.get('unreached') for r in result['loads']):
        result['not_modelled'].append(
            "load(s) with no copper path to a source are not solved")

    seg_amps: Dict[int, float] = {}
    via_amps: Dict[int, float] = {}
    for a, b, e in live:
        if a not in reached:
            continue
        amps = abs(volts[a] - volts[b]) / e['ohms']
        if e['kind'] in ('pour', 'cap'):
            continue
        if e['kind'] == 'segment':
            et0, et1 = e['t0'], e['t1']
            for orig_i, u0, u1 in seg_members[e['index']]:
                if min(u1, et1) > max(u0, et0) + 1e-9:
                    seg_amps[orig_i] = max(seg_amps.get(orig_i, 0.0), amps)
        else:
            via_amps[e['index']] = max(via_amps.get(e['index'], 0.0), amps)
    for i, amps in sorted(seg_amps.items()):
        s = orig_segs[i]
        oz = stackup_copper_oz(pcb_data, s.layer)
        rating = calculate_max_current_ipc2152(s.width, oz, temp_rise_c,
                                               s.layer.startswith('In'))
        result['segments'].append({
            'layer': s.layer, 'width_mm': s.width,
            'start': (s.start_x, s.start_y), 'end': (s.end_x, s.end_y),
            'length_mm': round(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y), 4),
            'current_a': round(float(amps), 6), 'rating_a': round(rating, 4),
            'over': bool(amps > rating + 1e-9)})
    for k, amps in sorted(via_amps.items()):
        v = vias[k]
        area_mm2 = via_barrel_area_mm2(v.drill, via_plating_mm)
        # the barrel as a conductor of that cross-section, rated on the same
        # IPC-2152 basis as a track: the width of 1 oz copper of that area
        rating = calculate_max_current_ipc2152(area_mm2 / (OZ_TO_METERS * 1e3), 1.0,
                                               temp_rise_c, True)
        result['vias'].append({
            'at': (v.x, v.y), 'size_mm': v.size, 'drill_mm': v.drill,
            'type': getattr(v, 'via_type', 'through') or 'through',
            'layers': list(via_nodes[k]), 'current_a': round(float(amps), 6),
            'rating_a': round(rating, 4), 'over': bool(amps > rating + 1e-9)})
    drops = [r['drop_mv'] for r in result['loads'] if 'drop_mv' in r]
    result['total_current_a'] = round(total, 6)
    result['max_drop_mv'] = max(drops) if drops else None
    result['over'] = (sum(1 for r in result['segments'] if r['over'])
                      + sum(1 for r in result['vias'] if r['over']))
    unreached = [r['pad'] for r in result['loads'] if r.get('unreached')]
    result['incomplete'] = (
        [f"{len(unreached)} load(s) with no copper path to a source: "
         + ', '.join(unreached)] if unreached else []) + list(result['errors'])
    result['complete'] = not result['incomplete']
    return result


def read_loads(path: str) -> Dict[str, dict]:
    """The loads file: {"nets": {"<net name>": {"sources": ["J1.1", ...],
    "loads": {"U1.1": 0.5, ...}}}} (currents in A). Returns the `nets` map;
    raises ValueError naming what is wrong with it."""
    import json
    with open(path, encoding='utf-8') as fh:
        doc = json.load(fh)
    nets = doc.get('nets') if isinstance(doc, dict) else None
    if not isinstance(nets, dict) or not nets:
        raise ValueError('expected {"nets": {"<net>": {"sources": [...], "loads": {...}}}}')
    for name, spec in nets.items():
        if not isinstance(spec, dict):
            raise ValueError(f"{name}: expected an object with sources and loads")
        if not isinstance(spec.get('sources'), list) or not all(
                isinstance(s, str) for s in spec['sources']):
            raise ValueError(f'{name}: "sources" must be a list of pad references')
        loads = spec.get('loads')
        if not isinstance(loads, dict):
            raise ValueError(f'{name}: "loads" must map a pad reference to finite amps >= 0')
        for _lpad, _lv in loads.items():
            _finite_nonneg_float(_lv, f'{name}.loads.{_lpad}')
    return nets

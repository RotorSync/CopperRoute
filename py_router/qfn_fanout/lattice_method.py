"""Standalone QFN / fine-pitch radial lattice fanout wrapper (Python 3.9+).

Exposes a clean, thread-safe callable API around the upstream radial QFN lattice
solver (awx/qfn_lattice.py + grid_router.LatticeState) without mutating existing
py_router/qfn_fanout/__init__.py or awx modules.
"""
import argparse
from dataclasses import dataclass, field
import fnmatch
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

HERE = os.path.dirname(os.path.abspath(__file__))
PY_ROUTER = os.path.dirname(HERE)
ROOT = os.path.dirname(PY_ROUTER)
AWX_DIR = os.path.join(ROOT, "awx")
RUST_DIR = os.path.join(ROOT, "rust_router")

for _p in (PY_ROUTER, AWX_DIR, RUST_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

#: Default QFN fanout method selector (auto uses lattice on >=3-layer boards).
DEFAULT_METHOD = "auto"

_LATTICE_LOCK = threading.Lock()


@dataclass
class FanoutSizes:
    """Track, clearance, and via sizes (mm) for QFN radial lattice fanout."""
    track_width: float = 0.15
    clearance: float = 0.15
    via_size: float = 0.45
    via_drill: float = 0.25

    def as_dict(self) -> Dict[str, float]:
        return {
            "track_width": float(self.track_width),
            "clearance": float(self.clearance),
            "via_diameter": float(self.via_size),
            "via_drill": float(self.via_drill),
        }


@dataclass
class QfnLatticeResult:
    """In-memory result of a radial QFN lattice fanout solve."""
    reference: str
    tracks: List[Dict[str, Any]]
    vias: List[Dict[str, Any]]
    report: Dict[str, Any]
    sizes: FanoutSizes
    grid_mm: float
    net_names: Dict[int, str] = field(default_factory=dict)
    pairs_left_to_route: List[Any] = field(default_factory=list)
    source_fingerprint: str = ""

    @property
    def lanes_total(self) -> int:
        return int(self.report.get("lanes", 0))

    @property
    def no_way(self) -> List[Any]:
        return list(self.report.get("no_way") or ())

    @property
    def lanes_routed(self) -> int:
        return max(0, self.lanes_total - len(self.no_way))

    @property
    def audit_issues(self) -> int:
        return int(self.report.get("audit", 0))

    @property
    def clean(self) -> bool:
        return self.audit_issues == 0


def _import_qfn_lattice():
    import qfn_lattice as ql
    return ql


def _board_source_path(pcb) -> Optional[str]:
    for attr in ("source_path", "filename", "path"):
        val = getattr(pcb, attr, None)
        if val:
            return os.fspath(val)
    return None


def _read_project(pcb_path: Optional[str]) -> Dict[str, Any]:
    if not pcb_path or not pcb_path.endswith(".kicad_pcb"):
        return {}
    ql = _import_qfn_lattice()
    return ql._project(pcb_path)


def _board_state_fingerprint(pcb, reference: str, pcb_path: Optional[str] = None) -> str:
    """Hash in-memory PCBData geometry + sibling rules consistently across both
    file-path and parsed-PCBData entry points so ANY pad/track/via/rule change
    invalidates a previously audited QfnLatticeResult."""
    h = hashlib.sha256()
    payload = {
        "ref": reference,
        "nets": sorted((int(nid), str(n.name)) for nid, n in pcb.nets.items()),
        "fps": sorted(
            (
                str(r),
                round(float(getattr(f, "x", 0.0)), 4),
                round(float(getattr(f, "y", 0.0)), 4),
                round(float(getattr(f, "rotation", 0.0)), 3),
                sorted(
                    (
                        str(p.pad_number),
                        round(float(p.global_x), 4),
                        round(float(p.global_y), 4),
                        round(float(p.size_x), 4),
                        round(float(p.size_y), 4),
                        int(p.net_id),
                    )
                    for p in f.pads
                ),
            )
            for r, f in pcb.footprints.items()
        ),
        "segs": sorted(
            (
                round(float(sg.start_x), 4),
                round(float(sg.start_y), 4),
                round(float(sg.end_x), 4),
                round(float(sg.end_y), 4),
                round(float(sg.width or 0.0), 4),
                str(sg.layer),
                int(sg.net_id),
            )
            for sg in pcb.segments
        ),
        "vias": sorted(
            (
                round(float(v.x), 4),
                round(float(v.y), 4),
                round(float(v.size), 4),
                round(float(v.drill), 4),
                int(v.net_id),
            )
            for v in pcb.vias
        ),
        "zones": len(pcb.zones or ()),
    }
    h.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    if pcb_path and os.path.isfile(pcb_path):
        from copy_board import SIBLING_EXTS
        base = os.path.splitext(pcb_path)[0]
        for ext in SIBLING_EXTS:
            sp = base + ext
            h.update(f"\n--sib:{ext}--\n".encode("utf-8"))
            if os.path.isfile(sp):
                with open(sp, "rb") as fh:
                    h.update(fh.read())
    return h.hexdigest()


def _resolve_net_class_clearances(pcb, pro: Dict[str, Any]) -> Dict[int, float]:
    """Resolve {net_id: clearance_mm} from .kicad_pro netclass_assignments AND patterns."""
    ns = pro.get("net_settings") or {}
    classes = ns.get("classes") or []
    cls_clr = {}
    for c in classes:
        cname = c.get("name")
        clr = c.get("clearance")
        if cname and isinstance(clr, (int, float)) and clr > 0:
            cls_clr[str(cname)] = float(clr)
    patterns = ns.get("netclass_patterns") or []
    assignments = ns.get("netclass_assignments") or {}
    if not cls_clr or (not patterns and not assignments):
        return {}
    out = {}
    for nid, net in pcb.nets.items():
        if not nid or not net.name:
            continue
        best = None
        assigned = assignments.get(net.name)
        if assigned:
            assigned_list = assigned if isinstance(assigned, list) else [assigned]
            for cname in assigned_list:
                if cname in cls_clr:
                    val = cls_clr[cname]
                    if best is None or val > best:
                        best = val
        for pat in patterns:
            p_str = pat.get("pattern")
            p_cls = pat.get("netclass")
            if p_str and p_cls in cls_clr and fnmatch.fnmatchcase(net.name, p_str):
                val = cls_clr[p_cls]
                if best is None or val > best:
                    best = val
        if best is not None:
            out[nid] = best
    return out


def _resolve_sizes(
    pcb_path: Optional[str],
    sizes: Optional[Union[FanoutSizes, Dict[str, float]]],
) -> Tuple[FanoutSizes, Dict[str, Any]]:
    pro = _read_project(pcb_path)
    board_rules = (
        ((pro.get("board") or {}).get("design_settings") or {}).get("rules") or {}
    )
    min_clr = float(board_rules.get("min_clearance") or 0.0)
    min_trk = float(board_rules.get("min_track_width") or 0.0)
    min_via = float(board_rules.get("min_via_diameter") or 0.0)
    min_drl = float(board_rules.get("min_through_hole_diameter") or 0.0)
    min_ann = float(board_rules.get("min_via_annular_width") or 0.0)

    if isinstance(sizes, FanoutSizes):
        trk = max(float(sizes.track_width), min_trk)
        clr = max(float(sizes.clearance), min_clr)
        vdr = max(float(sizes.via_drill), min_drl)
        vsz = max(float(sizes.via_size), min_via, vdr + 2.0 * min_ann)
        return FanoutSizes(track_width=trk, clearance=clr, via_size=vsz, via_drill=vdr), pro

    ql = _import_qfn_lattice()
    defaults = ql.default_sizes(pro)
    if isinstance(sizes, dict):
        trk = max(float(sizes.get("track_width", defaults["track_width"])), min_trk)
        clr = max(float(sizes.get("clearance", defaults["clearance"])), min_clr)
        vdr = max(float(sizes.get("via_drill", defaults["via_drill"])), min_drl)
        vsz = max(
            float(sizes.get("via_diameter", sizes.get("via_size", defaults["via_diameter"]))),
            min_via,
            vdr + 2.0 * min_ann,
        )
    else:
        trk = max(float(defaults["track_width"]), min_trk)
        clr = max(float(defaults["clearance"]), min_clr)
        vdr = max(float(defaults["via_drill"]), min_drl)
        vsz = max(float(defaults["via_diameter"]), min_via, vdr + 2.0 * min_ann)

    return FanoutSizes(track_width=trk, clearance=clr, via_size=vsz, via_drill=vdr), pro


def _sync_siblings_clean(src_board: str, dst_board: str) -> None:
    """Copy source siblings beside dst_board and remove stale destination-only siblings."""
    from copy_board import SIBLING_EXTS

    s_base = os.path.splitext(src_board)[0]
    d_base = os.path.splitext(dst_board)[0]
    for ext in SIBLING_EXTS:
        s_path = s_base + ext
        d_path = d_base + ext
        if os.path.isfile(s_path):
            if os.path.abspath(s_path) != os.path.abspath(d_path):
                shutil.copyfile(s_path, d_path)
        elif os.path.isfile(d_path):
            try:
                os.remove(d_path)
            except FileNotFoundError:
                pass


def plan_qfn_lattice(
    board: Union[str, os.PathLike, Any],
    reference: str,
    *,
    sizes: Optional[Union[FanoutSizes, Dict[str, float]]] = None,
    grid_mm: Optional[float] = None,
    plan_targets: bool = True,
    cap_room: bool = False,
    partners: Optional[Sequence[str]] = None,
    ends: Optional[Dict[Any, Any]] = None,
    log: Optional[Callable[..., Any]] = None,
    progress: Optional[Callable[[float, str, str], None]] = None,
) -> QfnLatticeResult:
    """Solve radial QFN lattice fanout for one part and return copper + report.

    Accepts a .kicad_pcb path (str or PathLike) or an already-parsed PCBData.
    Applies leave_pairs_to_route() before returning final copper so pairs not
    kept as lattice vias ship clean flush stubs for the downstream router.
    """
    ql = _import_qfn_lattice()
    from lattice_array import qfn_geometry
    from kicad_parser import parse_kicad_pcb

    with _LATTICE_LOCK:
        pcb_path: Optional[str] = None
        if isinstance(board, (str, os.PathLike)):
            pcb_path = os.fspath(board)
            pcb = parse_kicad_pcb(pcb_path)
        else:
            pcb = board
            pcb_path = _board_source_path(pcb)

        if reference not in pcb.footprints:
            raise ValueError(f"Footprint {reference!r} not found in board")

        fp = pcb.footprints[reference]
        geom = qfn_geometry(fp)
        if geom is None:
            raise ValueError(f"Footprint {reference!r} is not a perimeter QFN/QFP array")

        resolved_sizes, pro = _resolve_sizes(pcb_path, sizes)
        sz_dict = resolved_sizes.as_dict()
        resolved_grid = (
            float(grid_mm) if grid_mm is not None else float(ql.grid_for(pcb, reference))
        )
        board_rules = (
            ((pro.get("board") or {}).get("design_settings") or {}).get("rules") or {}
        )
        rules = ql.lattice_rules(sz_dict, resolved_grid, board_rules)
        net_cls = _resolve_net_class_clearances(pcb, pro)
        if net_cls:
            rules["net_class"] = net_cls
        log_fn = log if log is not None else (lambda *_a, **_k: None)

        rep, cop = ql.lay_part(
            pcb,
            reference,
            rules,
            partners=partners,
            ends=ends,
            plan=plan_targets,
            cap_room=cap_room,
            log=log_fn,
            progress=progress,
        )
        final_cop, left_pairs = ql.leave_pairs_to_route(rep, cop)
        net_names = {nid: net.name for nid, net in pcb.nets.items()}
        fp_digest = _board_state_fingerprint(pcb, reference, pcb_path)

    return QfnLatticeResult(
        reference=reference,
        tracks=list(final_cop.get("tracks") or ()),
        vias=list(final_cop.get("vias") or ()),
        report=rep,
        sizes=resolved_sizes,
        grid_mm=resolved_grid,
        net_names=net_names,
        pairs_left_to_route=list(left_pairs or ()),
        source_fingerprint=fp_digest,
    )


def write_qfn_lattice(
    source: Union[str, os.PathLike],
    destination: Union[str, os.PathLike],
    result: QfnLatticeResult,
    *,
    allow_audit_errors: bool = False,
) -> Dict[str, Any]:
    """Write a QfnLatticeResult onto a copy of source PCB and sync sibling files."""
    if result.audit_issues > 0 and not allow_audit_errors:
        raise RuntimeError(
            f"QFN lattice audit reported {result.audit_issues} issue(s) for "
            f"{result.reference}; pass allow_audit_errors=True to write anyway"
        )

    ql = _import_qfn_lattice()
    from fab_notes import apply_stamps_in_memory, via_protection_stamps
    from kicad_parser import parse_kicad_pcb

    src_path = os.fspath(source)
    dst_path = os.fspath(destination)

    with _LATTICE_LOCK:
        pcb0 = parse_kicad_pcb(src_path)
        if result.source_fingerprint:
            actual_fp = _board_state_fingerprint(pcb0, result.reference, src_path)
            if actual_fp != result.source_fingerprint:
                raise ValueError(
                    f"Source board footprint/net mapping for {result.reference!r} "
                    f"does not match the board used to plan this QfnLatticeResult"
                )
        names = {nid: net.name for nid, net in pcb0.nets.items()}
        vias_copy = [dict(v) for v in result.vias]
        stamps, record = via_protection_stamps(vias_copy, [], pcb0)
        apply_stamps_in_memory(stamps)

        dst_dir = os.path.dirname(os.path.abspath(dst_path))
        if dst_dir:
            os.makedirs(dst_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qfn_lattice_out_", dir=dst_dir or None) as td:
            tmp_out = os.path.join(td, "out.kicad_pcb")
            ql.compose(src_path, tmp_out, [{"tracks": result.tracks, "vias": vias_copy}], names)
            os.replace(tmp_out, dst_path)
        _sync_siblings_clean(src_path, dst_path)
    return record


def fanout_qfn_lattice(
    source: Union[str, os.PathLike],
    reference: str,
    destination: Optional[Union[str, os.PathLike]] = None,
    *,
    sizes: Optional[Union[FanoutSizes, Dict[str, float]]] = None,
    grid_mm: Optional[float] = None,
    plan_targets: bool = True,
    cap_room: bool = False,
    allow_audit_errors: bool = False,
    log: Optional[Callable[..., Any]] = None,
) -> QfnLatticeResult:
    """Solve QFN radial lattice fanout and optionally write the updated PCB."""
    res = plan_qfn_lattice(
        source,
        reference,
        sizes=sizes,
        grid_mm=grid_mm,
        plan_targets=plan_targets,
        cap_room=cap_room,
        log=log,
    )
    if destination is not None:
        write_qfn_lattice(source, destination, res, allow_audit_errors=allow_audit_errors)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Radial QFN lattice fanout")
    ap.add_argument("board", help="Input .kicad_pcb file")
    ap.add_argument("reference", help="Footprint reference (e.g. U1)")
    ap.add_argument("-o", "--output", help="Output .kicad_pcb file")
    ap.add_argument("--track-width", type=float, default=None)
    ap.add_argument("--clearance", type=float, default=None)
    ap.add_argument("--via-size", type=float, default=None)
    ap.add_argument("--via-drill", type=float, default=None)
    ap.add_argument("--grid", type=float, default=None)
    ap.add_argument("--no-plan-targets", action="store_true")
    ap.add_argument("--cap-room", action="store_true")
    ap.add_argument("--allow-audit-errors", action="store_true")
    args = ap.parse_args(argv)

    sizes = None
    if any(
        v is not None
        for v in (args.track_width, args.clearance, args.via_size, args.via_drill)
    ):
        base, _ = _resolve_sizes(args.board, None)
        sizes = FanoutSizes(
            track_width=args.track_width if args.track_width is not None else base.track_width,
            clearance=args.clearance if args.clearance is not None else base.clearance,
            via_size=args.via_size if args.via_size is not None else base.via_size,
            via_drill=args.via_drill if args.via_drill is not None else base.via_drill,
        )

    res = fanout_qfn_lattice(
        args.board,
        args.reference,
        destination=args.output,
        sizes=sizes,
        grid_mm=args.grid,
        plan_targets=not args.no_plan_targets,
        cap_room=args.cap_room,
        allow_audit_errors=args.allow_audit_errors,
    )
    print(
        f"QFN_LATTICE {res.reference}: lanes={res.lanes_routed}/{res.lanes_total} "
        f"no_way={len(res.no_way)} tracks={len(res.tracks)} vias={len(res.vias)} "
        f"audit={res.audit_issues}"
    )
    return 0 if res.clean or args.allow_audit_errors else 1


if __name__ == "__main__":
    sys.exit(main())

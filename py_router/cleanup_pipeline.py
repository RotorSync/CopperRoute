"""Shared post-route cleanup pipeline (issue #319 restructure).

One ordered pipeline used by BOTH routing fronts (route.py single-ended,
route_diff.py diff-pair), so the pass list, the ordering constraints, and the
strip-list plumbing exist exactly once instead of being hand-mirrored.

The contract -- uniform, with NO exceptions:

  * every pass MUTATES ``pcb_data`` in place, so at any point in (and after)
    the pipeline ``pcb_data`` IS the board that will be written, modulo the
    swap vias / stub layer modifications the writer applies to the file text
    separately;
  * removed copper that this run routed (present in a ``results`` entry) is
    dropped from ``results`` -- the write-list -- in place;
  * removed copper that came from the INPUT FILE is collected in
    ``CleanupOutcome.input_strip_segments`` for the writer to delete from its
    verbatim copy of the input;
  * subtractive passes must not manufacture soft joints (they run with the
    ``_restore_soft_joint_bridges`` guard), and ``close_soft_joints`` is the
    last pass that ADDS copper. The one subtractive pass after it, the final
    strict collapse (#1063), never removes the soft-joint bridges and web
    connectors close lays and refuses any removal that would make a soft
    joint, so no joint close firmed is ever reopened.

``KICAD_BOARD_LEDGER=1`` audits the contract at the end of a run (see
``verify_board_file_parity``): per in-scope net, the copper in ``pcb_data``
and the copper the writer will produce (original input copper - strips +
emitted results) must be identical.
"""
from __future__ import annotations

import math
import os
import env_knobs
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from pcb_modification import (
    snap_stub_gaps,
    drop_phantom_copper,
    prune_grazing_segments,
    weld_redundant_grazing_detours,
    nudge_grazing_octolinear,
    nudge_grazing_microshift,
    nudge_grazing_vias,
    prune_redundant_cycles,
    collapse_strict_redundant,
    remove_orphan_islands,
    sweep_dead_ends,
    trim_dangles_past_body_anchor,
    neck_wide_segments_grazing_pads,
    eliminate_redundant_layer_hops,
    restore_wide_net_widths,
    simplify_micro_arcs,
    smooth_octolinear_chains,
    close_soft_joints,
    merge_collinear_segments,
    CLOSE_SOFT_JOINT_KINDS,
)

from terminal_colors import RED, RESET


def _net_copper_signature(pcb_data, scope_net_ids):
    """{net_id: frozenset of segment object ids} over the scope -- identity,
    not geometry: every pass that changes a net's copper replaces, adds or
    drops Segment objects."""
    sig = {}
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            sig.setdefault(s.net_id, set()).add(id(s))
    return {k: frozenset(v) for k, v in sig.items()}


def _changed_nets(before, after):
    """Net ids whose segment set differs between two signatures."""
    return {n for n in set(before) | set(after)
            if before.get(n) != after.get(n)}


# route.py runs the strict collapse ONCE, on the board it ships, after the
# plane finalize and the reconciliation (route._late_strict_collapse1063). Its
# in-run cleanup passes strict_collapse=False, and while the finalize runs it
# holds this counter so the plane-repair cleanups it calls in-process skip the
# collapse too. The counter lives HERE because route.py is `__main__` on the
# CLI while repair_planes imports it as `route` -- a flag in route.py would be
# two flags (#1069's two summary sinks).
_STRICT_COLLAPSE_DEFERRED = [0]


def defer_strict_collapse(delta: int) -> None:
    """+1 on entering a region whose copper a later strict collapse will
    grade, -1 on leaving it (pair them in try/finally)."""
    _STRICT_COLLAPSE_DEFERRED[0] = max(0, _STRICT_COLLAPSE_DEFERRED[0] + delta)


def strict_collapse_deferred() -> bool:
    return _STRICT_COLLAPSE_DEFERRED[0] > 0


def _smooth_skip_net_ids(pcb_data):
    """Nets the #536 octolinear smoothing pass must never touch: protected
    nets (length/time-matched groups, coupled diff pairs, KiCad-locked
    copper -- prior steps via the .kicad_pro plus THIS step's not-yet-
    consumed registrations) and impedance-declared nets. Their geometry is
    the spec: meanders exist on purpose, and smoothing one pair leg destroys
    the coupling. Peeks at protected_nets._notes WITHOUT consuming -- the
    writeback site owns the consume."""
    import protected_nets as _pn
    names = set(_pn.protection_map(pcb_data))
    names |= set(_pn._notes.get(_pn.PRO_KEY, {}) or {})
    names |= set(_pn.read_impedance_for_pcb_data(pcb_data))
    names |= set(_pn._notes.get(_pn.IMPEDANCE_KEY, {}) or {})
    return {nid for nid, net in pcb_data.nets.items()
            if getattr(net, 'name', None) in names}


@dataclass
class CleanupOutcome:
    """What the pipeline did, for the caller's writer/summary plumbing."""
    # Original INPUT-FILE segments removed by any pass: the writer must strip
    # these blocks from its verbatim copy of the input file.
    input_strip_segments: List = field(default_factory=list)
    # Original INPUT-FILE vias removed (orphan islands take their barrels).
    input_strip_vias: List = field(default_factory=list)
    counts: dict = field(default_factory=dict)


def run_post_route_cleanup(results, pcb_data, scope_net_ids, config, *,
                           protect_net_ids=None,
                           label: str = '',
                           snap: bool = True,
                           phantom: bool = True,
                           graze: bool = True,
                           octolinear: bool = True,
                           via_nudge: bool = True,
                           cycles: bool = True,
                           neck: bool = True,
                           microshift_max_shift: Optional[float] = None,
                           freeze_hook: Optional[Callable[[], None]] = None,
                           original_segment_ids=None,
                           original_via_ids=None,
                           keep_input_copper: bool = False,
                           progress_callback=None,
                           smooth: bool = False,
                           merge_collinear: bool = True,
                           strict_collapse: bool = True,
                           stitch_return: bool = True,
                           beautify: bool = True,
                           ) -> CleanupOutcome:
    """Run the post-route cleanup passes in their one canonical order.

    Order and rationale (each pass's own docstring has the full story):
      1. snap_stub_gaps        -- additive; extend a stub that stopped a
                                  fraction short of same-net copper (#84).
      2. drop_phantom_copper   -- reconcile the write-list against the board so
                                  ripped-but-unrestored copper never ships (#133).
         -> ``freeze_hook`` fires HERE: the board is now exactly what routing
            committed, before any cleanup pass trims it. route.py freezes its
            stale-input-strip reference snapshot at this point (#220/#284),
            which is what makes the strip immune to the passes below.
      3. prune_grazing_segments -- drop a redundant foreign-grazing segment
                                  (#224); before the cycle/dead-end passes so
                                  the stub it leaves gets collapsed.
      4. nudge_grazing_octolinear / 5. nudge_grazing_microshift /
      6. nudge_grazing_vias    -- re-bend / micro-shift load-bearing grazes the
                                  prune must keep (#224/#276/#280).
      7. prune_redundant_cycles -- per-net tree invariant (RAM_A9 loops),
         then collapse_strict_redundant (#217/#1063: strictly redundant
         copper, incl. in-pad / in-via wiggles, and the vias it frees) and
         remove_orphan_islands. The collapse (and 10b) runs only with
         ``strict_collapse`` and outside a defer_strict_collapse region:
         route.py collapses once at the END of its run instead, so the
         copper its plane finalize and reconciliation route around is the
         copper the router laid (cparti_fpga: collapsing mid-run steered
         the finalize's rip/reroute, 6 open nets -> 15).
      8. sweep_dead_ends       -- trim dead-end spurs and unsupported vias.
      9. neck_wide_segments_grazing_pads -- width-only fix for wide power
                                  trunks overlapping a fine-pitch foreign pad.
      9b. smooth_octolinear_chains -- #536: collapse staircase micro-jogs
                                  into diagonal+axis shortcuts. Front default
                                  via the ``smooth`` kwarg (route step ON,
                                  diff pairs / plane round-trip OFF);
                                  KICAD_SMOOTH_ROUTE=1/0 overrides. Last
                                  shape pass, still before close (it removes
                                  copper); skips protected / impedance nets
                                  (_smooth_skip_net_ids).
     10. close_soft_joints     -- LAST ADDITIVE copper step (#319 ordering):
                                  bridge any remaining same-net soft joint.
                                  The subtractive passes above run with the
                                  _restore_soft_joint_bridges guard, so every
                                  joint close sees is router-born, never one a
                                  cleanup pass manufactured.
     10b. collapse_strict_redundant again (#1063) -- only on nets changed
                                  since step 7's collapse: smoothing and
                                  close's via->pad bridge add copper that the
                                  strict model (and check_weird) call
                                  redundant. It never removes close's
                                  soft-joint bridges or web connectors and
                                  refuses any removal that makes a soft
                                  joint, so every joint close firmed stands.
     11. merge_collinear_segments -- #811: join collinear same-net/layer/width
                                  pieces into one track. Runs AFTER close on
                                  purpose, and is the only pass allowed to:
                                  it MOVES NO COPPER (a vertex merges only
                                  when it lies within 1nm of the line joining
                                  its neighbours), so it cannot reopen a joint
                                  close just bridged -- it absorbs the bridge
                                  into the track instead. It must run last to
                                  catch the joints close, smooth and the cycle
                                  prune each leave behind.

    ``label`` prefixes the progress prints (e.g. "Diff-pair "). The pass
    switches exist for front parity, not taste:
      * route_diff.py historically runs without snap/phantom/neck; flipping
        them on there is a deliberate behavior change, not a side effect of
        this refactor (octolinear WAS flipped on for #318: the re-bend keeps
        anchors coincident and clears() includes the partner net);
      * the plane fronts' file-round-trip (clean_plane_copper) must keep
        ``via_nudge`` OFF -- it re-parses the written board, so every via is
        an "input" via whose in-place geometry move the segment-level
        write-back cannot express (#280/#281: input-via moves silently revert
        in writers, stranding the dragged segment endpoints);
      * ``microshift_max_shift`` defaults to grid_step/2 (sub-grid
        quantization); the plane repair path passes a full grid_step (#308 --
        its tracks are on-grid against off-grid holes).

    ``progress_callback(0, 0, "<label>Cleanup: <pass>...")`` fires before
    each pass (#527: the whole pipeline used to run behind whatever message
    the previous phase left on screen -- minutes of apparent hang on dense
    boards). No cancel hook by design: the passes maintain board/write-list
    invariants pairwise, and aborting between them ships a half-reconciled
    ledger.

    Returns a CleanupOutcome; input-file removals from every pass are merged
    into ``input_strip_segments`` in pass order.

    ``keep_input_copper`` makes INPUT-FILE copper read-only for every
    subtractive/rewriting pass: it still anchors connectivity, degree and
    grazing models, but is never removed, split, or re-bent — for chained
    flows whose earlier stages author copper (escape stubs, hand-authored
    routes) that a later stage must still see verbatim. This-run copper is
    cleaned normally, and the strip lists then stay empty by construction.
    Do NOT set it on the plane fronts' file-round-trip (results=[] makes
    every segment read as input and would freeze all plane copper).
    """
    prev_pad_trust = getattr(pcb_data, '_foreign_pad_arr_trust', False)
    pad_trusted_here = False
    if not prev_pad_trust and getattr(pcb_data, 'pads_by_net', None) is not None:
        try:
            from single_ended_routing import _ensure_pad_bounds_meta
            _ensure_pad_bounds_meta(pcb_data)
            _meta = getattr(pcb_data, '_board_pad_bounds_meta', None)
            _pcache = getattr(pcb_data, '_foreign_pad_arr_cache', None)
            if isinstance(_meta, tuple):
                if _pcache is None or not isinstance(_pcache, tuple) or _pcache[0] != _meta[0]:
                    pcb_data._foreign_pad_arr_cache = (_meta[0], {})
                pcb_data._foreign_pad_arr_trust = True
                pad_trusted_here = True
        except Exception:
            pass
    try:
        return _run_post_route_cleanup_impl(
            results, pcb_data, scope_net_ids, config,
            protect_net_ids=protect_net_ids, label=label, snap=snap,
            phantom=phantom, graze=graze, octolinear=octolinear,
            via_nudge=via_nudge, cycles=cycles, neck=neck,
            microshift_max_shift=microshift_max_shift,
            freeze_hook=freeze_hook,
            original_segment_ids=original_segment_ids,
            original_via_ids=original_via_ids,
            keep_input_copper=keep_input_copper,
            progress_callback=progress_callback,
            smooth=smooth, merge_collinear=merge_collinear,
            strict_collapse=strict_collapse,
            stitch_return=stitch_return, beautify=beautify,
        )
    finally:
        if pad_trusted_here:
            pcb_data._foreign_pad_arr_trust = prev_pad_trust


def _run_post_route_cleanup_impl(results, pcb_data, scope_net_ids, config, *,
                           protect_net_ids=None,
                           label: str = '',
                           snap: bool = True,
                           phantom: bool = True,
                           graze: bool = True,
                           octolinear: bool = True,
                           via_nudge: bool = True,
                           cycles: bool = True,
                           neck: bool = True,
                           microshift_max_shift: Optional[float] = None,
                           freeze_hook: Optional[Callable[[], None]] = None,
                           original_segment_ids=None,
                           original_via_ids=None,
                           keep_input_copper: bool = False,
                           progress_callback=None,
                           smooth: bool = False,
                           merge_collinear: bool = True,
                           strict_collapse: bool = True,
                           stitch_return: bool = True,
                           beautify: bool = True,
                           ) -> CleanupOutcome:
    out = CleanupOutcome()
    counts = out.counts
    strip = out.input_strip_segments

    # KICAD_LEDGER_TRACE="x,y;x,y;..." -- ledger-leak forensics: after every
    # pass, print how many pcb_data / write-list segments have an endpoint
    # within 0.05mm of each watched point. Pinpoints WHICH pass moved one
    # representation without the other (pair with KICAD_BOARD_LEDGER).
    _trace_pts = []
    _t = env_knobs.LEDGER_TRACE
    if _t:
        for tok in _t.split(';'):
            try:
                x, y = tok.split(',')
                _trace_pts.append((float(x), float(y)))
            except ValueError:
                pass

    def _trace(stage):
        if not _trace_pts:
            return
        for (tx, ty) in _trace_pts:
            def near(s):
                return ((abs(s.start_x - tx) < 0.05 and abs(s.start_y - ty) < 0.05)
                        or (abs(s.end_x - tx) < 0.05 and abs(s.end_y - ty) < 0.05))
            nb = sum(1 for s in pcb_data.segments if near(s))
            nr = sum(1 for r in results for s in (r.get('new_segments') or []) if near(s))
            ns = sum(1 for s in strip if near(s))
            print(f"[LEDGER_TRACE]{label} after {stage}: ({tx},{ty}) "
                  f"board={nb} writelist={nr} strip={ns}")

    def _prog(stage):
        if progress_callback:
            progress_callback(0, 0, f"{label}Cleanup: {stage}...")

    if scope_net_ids is None:
        scope_net_ids = (
            {nid for nid in (getattr(pcb_data, 'nets', None) or ()) if nid}
            | {s.net_id for s in (getattr(pcb_data, 'segments', None) or ()) if s.net_id}
            | {v.net_id for v in (getattr(pcb_data, 'vias', None) or ()) if v.net_id}
        )
    _trace('start')
    if snap:
        _prog("stub-gap snap")
        _snapped = snap_stub_gaps(results, pcb_data, scope_net_ids, config)
        counts['stub_gaps_snapped'] = _snapped
        _trace('snap')
        if _snapped:
            print(f"{label}Closed {_snapped} stub gap(s) to same-net copper")

    if phantom:
        _prog("phantom reconcile")
        # Two-way reconciliation: write-list phantoms dropped from results, and
        # -- when the caller identifies its input copper -- orphan routed
        # copper (rip/reroute slivers no result references) dropped from
        # pcb_data, so board == write model from here on.
        _ph_segs, _ph_vias = drop_phantom_copper(
            results, pcb_data,
            original_segment_ids=original_segment_ids,
            original_via_ids=original_via_ids)
        counts['phantom_segments'] = _ph_segs
        counts['phantom_vias'] = _ph_vias
        _trace('phantom')
        if _ph_segs or _ph_vias:
            print(f"{label}Dropped {_ph_segs} phantom segment(s) and {_ph_vias} "
                  f"phantom via(s) not on the board from the write-list")

    # The board now holds exactly what routing committed (rips applied, write
    # list reconciled). A caller that needs a stable "what routing produced"
    # reference -- route.py's #220/#284 stale-input strip -- snapshots it here,
    # BEFORE the subtractive passes below trim it.
    if freeze_hook is not None:
        freeze_hook()

    # #436/#438: cross-class + board-edge floors, threaded into every copper-
    # MOVING cleanup pass so a re-bend / micro-shift / via-nudge / connector-snap
    # honors each foreign net's class clearance and the board edge rule (not the
    # flat routing clearance the base A* map already respected). Inert on an
    # all-Default board (net_clearances empty) with no strict edge rule.
    _nc = getattr(config, 'net_clearances', None) or None
    _bec = getattr(config, 'board_edge_clearance', 0.0) or 0.0

    # C3 (#bulk-profile): per-pass wall timing for the graze window, gated by
    # KICAD_CLEANUP_TIMING=1 (measurement only -- never changes behavior).
    import time as _ct_time
    _ct_on = (os.environ.get('KICAD_CLEANUP_TIMING', '0').strip().lower()
              not in ('0', 'false', 'off', 'no'))
    def _ct(name):
        if not _ct_on:
            return None
        return (_ct_time.monotonic(), name)
    def _ct_end(t):
        if t is not None:
            print(f"[CLEANUP_TIMING]{label}{t[1]}: {_ct_time.monotonic()-t[0]:.2f}s")

    if graze:
        _prog("graze prune")
        _t = _ct("graze_prune")
        _gz_segs, _gz_nets, _gz_strip = prune_grazing_segments(
            results, pcb_data, scope_net_ids, clearance=config.clearance,
            check_foreign_segments=True, keep_input_copper=keep_input_copper,
            net_clearances=_nc)
        _ct_end(_t)
        counts['graze_pruned'] = _gz_segs
        _trace('graze')
        strip.extend(_gz_strip)
        if _gz_segs:
            print(f"{label}Graze prune: removed {_gz_segs} grazing segment(s) "
                  f"across {_gz_nets} net(s)")
        # #441: drop a redundant out-and-back detour whose nub grazes a foreign net
        # and that prune_grazing_segments' strict gate refused (the surviving A~C
        # overlap is non-coincident), by welding the solidly-overlapping neighbours
        # coincident (picodvi DVI_CK terminal-leg jog).
        _t = _ct("weld_detour")
        _wd_segs, _wd_nets, _wd_strip = weld_redundant_grazing_detours(
            results, pcb_data, scope_net_ids, clearance=config.clearance,
            keep_input_copper=keep_input_copper, net_clearances=_nc)
        _ct_end(_t)
        counts['detours_welded'] = _wd_segs
        _trace('weld_detour')
        strip.extend(_wd_strip)
        if _wd_segs:
            print(f"{label}Detour weld: removed {_wd_segs} redundant grazing "
                  f"detour seg(s) across {_wd_nets} net(s)")

    if octolinear:
        _prog("octolinear graze re-bend")
        _t = _ct("octolinear")
        _nz_segs, _nz_nets, _nz_strip, _ = nudge_grazing_octolinear(
            results, pcb_data, scope_net_ids, clearance=config.clearance,
            keep_input_copper=keep_input_copper,
            net_clearances=_nc, board_edge_clearance=_bec)
        _ct_end(_t)
        counts['octolinear_nudged'] = _nz_segs
        _trace('octolinear')
        strip.extend(_nz_strip)
        if _nz_segs:
            print(f"{label}Graze nudge: re-bent grazing octolinear jog(s) "
                  f"on {_nz_nets} net(s)")

    _prog("graze micro-shift")
    _t = _ct("microshift")
    _ms_segs, _ms_nets, _ms_strip, _ = nudge_grazing_microshift(
        results, pcb_data, scope_net_ids, clearance=config.clearance,
        max_shift=(microshift_max_shift if microshift_max_shift is not None
                   else config.grid_step / 2),
        keep_input_copper=keep_input_copper,
        # #436: cross-class-aware graze fix — measure shortfall against each
        # net's own netclass floor and each foreign net's class, not the global
        # clearance (daisho's 456 same-class grid grazes, cparti's SW1-vs-SMA).
        net_clearances=_nc, board_edge_clearance=_bec,
        # #617: this front HAS a config, so the explicit
        # `config.hole_clearance` override reaches resolve_hole_clearance
        # rather than being silently dropped. Both fronts call this pipeline.
        config=config)
    _ct_end(_t)
    counts['microshifted'] = _ms_segs
    _trace('microshift')
    strip.extend(_ms_strip)
    if _ms_segs:
        print(f"{label}Graze micro-shift: moved copper by its clearance "
              f"shortfall on {_ms_nets} net(s)")

    if via_nudge:
        _prog("via nudge")
        _t = _ct("via_nudge")
        _vn_moved, _vn_nets, _ = nudge_grazing_vias(
            results, pcb_data, scope_net_ids, clearance=config.clearance,
            hole_to_hole=config.hole_to_hole_clearance,
            # #339 rework: one grid cell (was grid_step/2), capped per-via at
            # via_size/4 inside the fn. grid_step/2 (~0.025 at fine grid) was too
            # short to clear the ~40um grazes the looser UNBLOCK_REFIT_MARGIN_MM now
            # leaves; a full cell reaches them while a via never moves more than
            # one cell. Moves the via (still connected), never shrinks it.
            max_shift=config.grid_step,
            net_clearances=_nc, board_edge_clearance=_bec,
            same_net_pad_clearance=getattr(config, 'same_net_pad_clearance',
                                           -1.0),  # #581
            **({'config': config} if 'config' in __import__('inspect').signature(nudge_grazing_vias).parameters else {}))
        _ct_end(_t)
        counts['vias_nudged'] = _vn_moved
        _trace('via_nudge')
        if _vn_moved:
            print(f"{label}Via nudge: moved {_vn_moved} grazing via(s) on "
                  f"{_vn_nets} net(s) by their sub-grid clearance shortfall (#280)")

    # #473 (extended): protected nets keep ALL their copper through EVERY
    # subtractive pass, not just the dead-end sweep. Cycle prune / strict
    # collapse / orphan islands / dangle trim on an unfinished net is the
    # same landing-site erosion the sweep guard exists for (a fragment
    # graded "redundant"/"orphan" today is the copper the next chain step
    # welds to). Restrict their scope instead of threading a new parameter
    # through each pass.
    _sub_scope = scope_net_ids
    if protect_net_ids:
        if scope_net_ids is None:
            _sub_scope = ({s.net_id for s in pcb_data.segments}
                          | {v.net_id for v in pcb_data.vias}) - set(protect_net_ids)
        else:
            _sub_scope = set(scope_net_ids) - set(protect_net_ids)
    # Exact-clearance-gated micro-arc chord simplification (R2-5): collapses
    # 18-80 um staircase chains emitted by nudge_grazing_microshift / fine-grid
    # rescue before cycle prune & smoothing. Controlled by KICAD_SIMPLIFY_MICRO_ARCS=0.
    if env_knobs.SIMPLIFY_MICRO_ARCS:
        _prog("micro-arc simplification")
        _ma_rem, _ma_nets, _ma_strip, _ = simplify_micro_arcs(
            results, pcb_data, _sub_scope, clearance=config.clearance,
            keep_input_copper=keep_input_copper,
            net_clearances=_nc, board_edge_clearance=_bec,
            config=config, skip_net_ids=_smooth_skip_net_ids(pcb_data))
        counts['micro_arcs_removed'] = _ma_rem
        _trace('micro_arcs')
        strip.extend(_ma_strip)
        if _ma_rem:
            print(f"{label}Micro-arc simplify: removed {_ma_rem} redundant "
                  f"micro-segment(s) across {_ma_nets} net(s) (R2-5)")
    if cycles:
        _prog("cycle prune")
        _cy_segs, _cy_nets, _cy_strip = prune_redundant_cycles(
            results, pcb_data, _sub_scope, clearance=config.clearance,
            keep_input_copper=keep_input_copper, net_clearances=_nc, board_edge_clearance=_bec, config=config)
        counts['cycles_pruned'] = _cy_segs
        _trace('cycles')
        strip.extend(_cy_strip)
        if _cy_segs:
            print(f"{label}Cycle prune: removed {_cy_segs} redundant loop "
                  f"segment(s) across {_cy_nets} net(s)")

    # Strict-redundant collapse (#217 classes 1-2, #1063): superseded
    # parallel chains, pad/via-buried tails and in-pad/in-via wiggles that
    # are redundant under the strict removability model (the one check_weird
    # grades with). Before the sweep so its freed this-run vias drop too.
    _collapse_on = strict_collapse and not strict_collapse_deferred()
    _sc_n, _sc_strip, _sc_stats = 0, [], {}
    if _collapse_on:
        _prog("strict-redundant collapse")
        _sc_n, _sc_strip = collapse_strict_redundant(
            results, pcb_data, _sub_scope, keep_input_copper=keep_input_copper,
            stats=_sc_stats)
    counts['strict_collapsed'] = _sc_n
    counts['strict_collapse_vias'] = _sc_stats.get('vias', 0)
    _trace('strict_collapse')
    strip.extend(_sc_strip)
    if _sc_n:
        print(f"{label}Strict collapse: removed {_sc_n} redundant segment(s)"
              + (f" and {_sc_stats['vias']} via(s) they freed"
                 if _sc_stats.get('vias') else "")
              + " (superseded parallel/buried/in-pad copper)")
    # What each net looked like when the collapse finished: the final
    # collapse below revisits only the nets a later pass changed. The object
    # list is held so no id in the signature can be recycled meanwhile.
    _after_collapse = _net_copper_signature(pcb_data, _sub_scope)
    _after_collapse_refs = list(pcb_data.segments)  # noqa: F841 (keeps ids live)

    # Orphan islands (#217): track-copper components reaching NO pad of
    # their net -- rip/reroute leftovers connected to nothing. Runs before
    # the dead-end sweep so the sweep's unsupported-via pass drops the
    # islands' freed this-run vias.
    _prog("orphan islands")
    _oi_n, _oi_segs, _oi_strip, _oi_via_strip, _oi_nv = remove_orphan_islands(
        results, pcb_data, _sub_scope, keep_input_copper=keep_input_copper)
    out.input_strip_vias.extend(_oi_via_strip)
    counts['orphan_islands'] = _oi_n
    _trace('orphan_islands')
    strip.extend(_oi_strip)
    if _oi_n:
        # Vias are named separately: since #659 an island can be a BARE VIA
        # with no track at all, where "(0 segment(s))" alone would read as a
        # no-op report.
        print(f"{label}Orphan islands: removed {_oi_n} pad-less copper "
              f"island(s) ({_oi_segs} segment(s)"
              + (f", {_oi_nv} via(s)" if _oi_nv else "") + ")")

    _prog("dead-end sweep")
    _de_segs, _de_vias, _de_strip = sweep_dead_ends(
        results, pcb_data, scope_net_ids,
        protect_net_ids=protect_net_ids,
        keep_input_copper=keep_input_copper,
        # #672: protected (unfinished) nets still shed sub-CELL dead-end
        # slivers -- rip/restore/prune debris no landing needs. One routing
        # cell is the epsilon: no A* span is shorter. Plane-flow namespace
        # configs carry no grid_step, which disables the pass there.
        # #672: OPT-IN (env_knobs.SLIVER_TRIM). One routing cell is the
        # epsilon -- no A* span is shorter -- but trimming sub-cell debris
        # off a net the ladder is still retrying measured as a LOST NET on
        # orangecrab, so it is off by default. See the knob's note.
        sliver_eps=(float(getattr(config, 'grid_step', 0.0) or 0.0)
                    if env_knobs.SLIVER_TRIM else 0.0))
    counts['dead_ends_swept'] = _de_segs
    counts['dead_end_vias'] = _de_vias
    _trace('sweep')
    strip.extend(_de_strip)
    if _de_segs or _de_vias:
        print(f"{label}Dead-end sweep: trimmed {_de_segs} dead-end segment(s) "
              f"and {_de_vias} unsupported via(s)")

    # Half-segment dangles the sweep cannot touch (#347 core1106 CLK1P tail):
    # a dead-end segment T-anchored mid-BODY (a via ON the trace, or a tee) is
    # load-bearing through the anchor, so the whole-segment prune keeps it and
    # the copper past the anchor ships as an antenna. Split-trim to the anchor.
    _prog("dangle trim")
    _dt_n, _dt_strip = trim_dangles_past_body_anchor(results, pcb_data, _sub_scope,
                                                     keep_input_copper=keep_input_copper)
    counts['dangles_trimmed'] = _dt_n
    _trace('dangle_trim')
    strip.extend(_dt_strip)
    if _dt_n:
        print(f"{label}Dangle trim: cut {_dt_n} dead-end tail(s) back to their "
              f"mid-body anchor")

    if neck:
        _prog("width neck")
        _necked = neck_wide_segments_grazing_pads(results, pcb_data, config)
        counts['width_necked'] = _necked
        _trace('neck')
        if _necked:
            print(f"{label}Width neck: narrowed {_necked} wide segment(s) "
                  f"grazing a foreign pad")

    # Post-route via & layer-hop elimination (9a): collapse redundant 2-via
    # hops and 1-via plated TH-pad hops onto a single layer before octolinear
    # smoothing so the merged single-layer chain can also be straightened.
    # Follows the same front default as smoothing (ON for signal routing, OFF
    # for diff pairs / guide corridors / plane round-trips); KICAD_HOP_ELIM
    # overrides ('1' on / '0' off, '' = front default).
    _hop_env = (env_knobs.HOP_ELIM or '').strip().lower()
    if _hop_env == '':
        _hop_on = smooth and not getattr(config, 'guide_corridor_enabled', False)
    else:
        _hop_on = _hop_env in ('1', 'true', 'on')
    if _hop_on:
        _prog("layer-hop elimination")
        _hl_hops, _hl_vias, _hl_s_strip, _hl_v_strip, _hl_added, _hl_stats = (
            eliminate_redundant_layer_hops(
                results, pcb_data, _sub_scope, clearance=config.clearance,
                keep_input_copper=keep_input_copper,
                net_clearances=_nc, board_edge_clearance=_bec,
                config=config,
                skip_net_ids=_smooth_skip_net_ids(pcb_data)))
        counts['hops_eliminated'] = _hl_hops
        counts['hop_vias_removed'] = _hl_vias
        _trace('hop_elim')
        strip.extend(_hl_s_strip)
        out.input_strip_vias.extend(_hl_v_strip)
        if _hl_hops:
            print(f"{label}Layer-hop elimination: collapsed {_hl_hops} hop(s), "
                  f"removed {_hl_vias} via(s) across {_hl_stats.get('nets', 0)} net(s)"
                  + (f", -{_hl_stats.get('saved_bcu_mm', 0.0):.1f} mm B.Cu"
                     if _hl_stats.get('saved_bcu_mm', 0.0) > 0.05 else ""))

    # Octolinear smoothing (#536): collapse grid-A* staircase micro-jogs
    # into a single diagonal+axis run. Last copper-SHAPE pass by design --
    # it must see the junk-free copper the subtractive passes leave (a
    # smoothed staircase can't be cycle-pruned apart, and neck's width
    # changes are deliberate chain boundaries) and must still run BEFORE
    # close_soft_joints (#319 ordering). Front default via the ``smooth``
    # kwarg: ON for the single-ended route step, OFF for diff pairs (pair
    # geometry is the spec; their nets are skip-listed anyway) and the
    # plane fronts' file-round-trip. KICAD_SMOOTH_ROUTE overrides both
    # ways ('1' on / '0' off, '' = front default). Pour cuts the shortcut
    # may inflict are repaired downstream by the plane finalize /
    # kicad-oracle recheck, exactly as for routing-inflicted cuts.
    # Guide-corridor steps (#7) keep the front default OFF: the route hugs a
    # USER-DRAWN polyline on purpose, and smoothing would flatten the arch
    # (run_all guide gate caught this on default-on). Same doctrine as
    # meanders -- drawn geometry is the spec. An explicit =1 still forces.
    _sm_env = (env_knobs.SMOOTH_ROUTE or '').strip().lower()
    if _sm_env == '':
        _sm_on = smooth and not getattr(config, 'guide_corridor_enabled', False)
    else:
        _sm_on = _sm_env in ('1', 'true', 'on')
    _sm_removed_all = []
    if _sm_on:
        _prog("octolinear smoothing")
        _sm_before_segs = list(pcb_data.segments)
        _sm_n, _sm_nets, _sm_strip, _sm_added, _sm_stats = smooth_octolinear_chains(
            results, pcb_data, _sub_scope, clearance=config.clearance,
            keep_input_copper=keep_input_copper,
            net_clearances=_nc, board_edge_clearance=_bec,
            config=config,
            skip_net_ids=_smooth_skip_net_ids(pcb_data))
        _sm_after_ids = {id(_s) for _s in pcb_data.segments}
        _sm_removed_all = [_s for _s in _sm_before_segs if id(_s) not in _sm_after_ids]
        counts['smoothed_spans'] = _sm_stats.get('spans', 0)
        counts['smoothed_saved_mm'] = _sm_stats.get('saved_mm', 0.0)
        _trace('smooth')
        strip.extend(_sm_strip)
        if _sm_n:
            print(f"{label}Octolinear smoothing: collapsed "
                  f"{_sm_stats.get('spans', 0)} staircase span(s) on "
                  f"{_sm_nets} net(s), -{_sm_stats.get('saved_mm', 0.0):.2f} mm "
                  f"of copper (#536)")

    # Second quick layer-hop pass AFTER smoothing: smoothing collapses
    # staircases and opens fresh F.Cu corridors, letting B.Cu hops collapse up
    # onto F.Cu cleanly. Skip completely when smoothing changed zero segments,
    # and otherwise scope to nets smoothed or spatially near smoothed copper
    # (+2.0mm) so untouched regions of large boards are not rescanned.
    _sm_changed_n = counts.get('smoothed_spans', 0) if _sm_on else 0
    if _hop_on and _sm_on and _sm_changed_n > 0:
        _hl2_scope = _sub_scope
        _sm_dirty_segs = list(_sm_added or ()) + list(_sm_strip or ()) + list(_sm_removed_all)
        if _sub_scope is not None and len(_sub_scope) > 12 and _sm_dirty_segs:
            _pad_m = 2.0
            _cell_sz = 4.0
            _dirty_cells = set()
            _hl2_dirty = set()
            for _s_ch in _sm_dirty_segs:
                _hl2_dirty.add(_s_ch.net_id)
                _gx0 = int(math.floor((min(_s_ch.start_x, _s_ch.end_x) - _pad_m) / _cell_sz))
                _gx1 = int(math.floor((max(_s_ch.start_x, _s_ch.end_x) + _pad_m) / _cell_sz))
                _gy0 = int(math.floor((min(_s_ch.start_y, _s_ch.end_y) - _pad_m) / _cell_sz))
                _gy1 = int(math.floor((max(_s_ch.start_y, _s_ch.end_y) + _pad_m) / _cell_sz))
                for _gx in range(_gx0, _gx1 + 1):
                    for _gy in range(_gy0, _gy1 + 1):
                        _dirty_cells.add((_gx, _gy))
            for _v_ch in pcb_data.vias:
                if _v_ch.net_id in _sub_scope and _v_ch.net_id not in _hl2_dirty:
                    if (int(math.floor(_v_ch.x / _cell_sz)), int(math.floor(_v_ch.y / _cell_sz))) in _dirty_cells:
                        _hl2_dirty.add(_v_ch.net_id)
            _hl2_scope = _sub_scope & _hl2_dirty
        _hl2_hops = _hl2_vias = 0
        _hl2_s_strip, _hl2_v_strip, _hl2_added, _hl2_stats = [], [], [], {}
        if _hl2_scope is None or _hl2_scope:
            _hl2_hops, _hl2_vias, _hl2_s_strip, _hl2_v_strip, _hl2_added, _hl2_stats = (
                eliminate_redundant_layer_hops(
                    results, pcb_data, _hl2_scope, clearance=config.clearance,
                    keep_input_copper=keep_input_copper,
                    net_clearances=_nc, board_edge_clearance=_bec,
                    config=config,
                    skip_net_ids=_smooth_skip_net_ids(pcb_data)))
        if _hl2_hops:
            counts['hops_eliminated'] = counts.get('hops_eliminated', 0) + _hl2_hops
            counts['hop_vias_removed'] = counts.get('hop_vias_removed', 0) + _hl2_vias
            strip.extend(_hl2_s_strip)
            out.input_strip_vias.extend(_hl2_v_strip)
            print(f"{label}Layer-hop elimination (post-smooth): collapsed "
                  f"{_hl2_hops} hop(s), removed {_hl2_vias} via(s)"
                  + (f", -{_hl2_stats.get('saved_bcu_mm', 0.0):.1f} mm B.Cu"
                     if _hl2_stats.get('saved_bcu_mm', 0.0) > 0.05 else ""))
            _hl2_nets = {s.net_id for s in _hl2_added}
            if _hl2_nets:
                _sm2_n, _, _sm2_strip, _, _ = smooth_octolinear_chains(
                    results, pcb_data, _hl2_nets, clearance=config.clearance,
                    keep_input_copper=keep_input_copper,
                    net_clearances=_nc, board_edge_clearance=_bec,
                    config=config,
                    skip_net_ids=_smooth_skip_net_ids(pcb_data))
                strip.extend(_sm2_strip)

    # Beautification pass 1 (9c): professional hand-routing look. PASS A trims
    # genuinely-dangling copper back to the last real junction; PASS B re-bends
    # acute/odd-angle pad entries to enter near-perpendicular to the pad edge.
    # Both are conservative -- connectivity-preserving (PASS A gated per-net on
    # check_net_connectivity, PASS B preserves endpoints by construction) and
    # exact-clearance-gated -- so they never add DRC violations or break a net.
    # They run AFTER smoothing (so they see the final copper shape) but BEFORE
    # close_soft_joints (PASS A removes copper; close must stay the last copper
    # step per #319 ordering). Default-ON; KICAD_BEAUTIFY=0 disables for A/B.
    _b_t0 = 0.0
    _b_lim_s = 0.0
    _beautify_env = (env_knobs.BEAUTIFY or '').strip().lower()
    _beautify_on = bool(beautify) and (_beautify_env in ('', '1', 'true', 'on'))
    if _beautify_on:
        _b_t0 = _ct_time.monotonic()
        _b_env_lim = os.environ.get('KICAD_BEAUTIFY_TOTAL_BUDGET_S')
        _b_lim_s = float(_b_env_lim) if _b_env_lim is not None else 35.0
        _prog("beautify")
        from collections import Counter as _BCounter
        from beautify import (beautify_stub_cleanup, beautify_pad_entry,
                              beautify_channel_center, _sense_net_ids)
        from beautify_jog import (beautify_jog_consolidation,
                                  beautify_pad_entry_redo)
        from beautify_stub_repair import beautify_stub_repair, beautify_t_junction_split
        from clearance_batch import SpatialClearanceAdapter as _BeautifySpatialAdapter
        from pcb_modification import bump_copper_epoch as _bump_ep_b

        _beautify_spatial = _BeautifySpatialAdapter(
            pcb_data,
            net_clearances=_nc,
            track_clearances=getattr(config, 'track_clearances', None) if config else None,
            base_clearance=getattr(config, 'clearance', 0.1) if config else 0.1,
            board_edge_clearance=_bec,
            config=config,
        )

        # Apply each beautify sub-pass SEQUENTIALLY and ATOMICALLY to
        # pcb_data.segments + results[].new_segments so every pass validates
        # against the live post-previous-pass copper (never a stale board),
        # and protected input-copper removals never leave orphan additions.
        _skip = _smooth_skip_net_ids(pcb_data) | _sense_net_ids(pcb_data)
        _beautify_bucket = [None]

        def _writable_results():
            return [r for r in results
                    if not r.get('is_existing_route') and r.get('new_segments') is not None]

        def _ensure_target():
            wr = _writable_results()
            if wr:
                return wr[0]
            if _beautify_bucket[0] is None:
                _beautify_bucket[0] = {'cleanup': 'beautify', 'new_segments': [], 'new_vias': []}
                results.append(_beautify_bucket[0])
            return _beautify_bucket[0]

        def _sig_exact(s):
            # Writer-precision (6dp) tuple-sorted signature: distinguishes opposite
            # diagonals AND avoids 1um bucket aliasing (Codex #3).
            a = (round(s.start_x, 6), round(s.start_y, 6))
            b = (round(s.end_x, 6), round(s.end_y, 6))
            return (min(a, b), max(a, b), s.layer, round(s.width, 6), s.net_id)

        def _writable_seg_ids():
            wr_segs = [s for r in _writable_results() for s in (r.get('new_segments') or ())]
            w_ids = {id(s) for s in wr_segs}
            ex_segs = [s for r in (results or ())
                       if r.get('is_existing_route')
                       for s in (r.get('new_segments') or ())]
            existing_ids = {id(s) for s in ex_segs}
            existing_uuids = {getattr(s, 'uuid', None) for s in ex_segs if getattr(s, 'uuid', None)}
            orig_ids = set(original_segment_ids) if original_segment_ids is not None else set()
            if orig_ids:
                return ({id(s) for s in pcb_data.segments
                         if id(s) not in orig_ids and id(s) not in existing_ids
                         and not (getattr(s, 'uuid', None) and getattr(s, 'uuid', None) in existing_uuids)}
                        | (w_ids - orig_ids - existing_ids))
            out_ids = set(w_ids - existing_ids)
            # Track which writable entries are still unclaimed after identity & UUID matching (Codex A).
            claimed_wl_ids = set()
            board_by_id = {id(s): s for s in pcb_data.segments}
            for ws in wr_segs:
                if id(ws) in board_by_id and id(ws) not in existing_ids:
                    claimed_wl_ids.add(id(ws))
            # Pass 2: exact non-empty UUID provenance match
            wl_by_uuid = {}
            for ws in wr_segs:
                if id(ws) in claimed_wl_ids:
                    continue
                wu = getattr(ws, 'uuid', None)
                if wu:
                    wl_by_uuid.setdefault(wu, []).append(ws)
            for s in pcb_data.segments:
                if id(s) in out_ids or id(s) in existing_ids:
                    continue
                su = getattr(s, 'uuid', None)
                if su:
                    if su in existing_uuids:
                        continue
                    cands_u = wl_by_uuid.get(su)
                    if cands_u:
                        claimed_wl_ids.add(id(cands_u.pop()))
                        out_ids.add(id(s))
            # Pass 3: geometric signature fallback ONLY for UUID-less board & writable entries
            # (never let a segment with a contradictory non-empty UUID match by geometry -- Codex A),
            # and leave ambiguous signature groups read-only under keep_input_copper (Codex #8).
            w_sigs = _BCounter(
                _sig_exact(ws) for ws in wr_segs
                if id(ws) not in claimed_wl_ids and not getattr(ws, 'uuid', None)
            )
            unmatched_nouuid = [
                s for s in pcb_data.segments
                if id(s) not in out_ids and id(s) not in existing_ids
                and not getattr(s, 'uuid', None)
            ]
            rem_board_sigs = _BCounter(_sig_exact(s) for s in unmatched_nouuid)
            for s in unmatched_nouuid:
                sg = _sig_exact(s)
                if w_sigs[sg] > 0 and rem_board_sigs[sg] <= w_sigs[sg]:
                    out_ids.add(id(s))
            return out_ids

        def _current_readonly_ids():
            if not keep_input_copper:
                return None
            w_ids = _writable_seg_ids()
            return {id(s) for s in pcb_data.segments if id(s) not in w_ids}

        _total_b_removed = 0
        _total_b_added = 0

        def _apply_beautify_step(step_rem, step_add):
            nonlocal _total_b_removed, _total_b_added
            step_rem = list(step_rem or ())
            step_add = list(step_add or ())
            if not step_rem and not step_add:
                return
            # Cancel any transient segment that appears in BOTH rem and add (Codex #2)
            rem_set_raw = {id(s) for s in step_rem}
            add_set_raw = {id(s) for s in step_add}
            both = rem_set_raw & add_set_raw
            if both:
                step_rem = [s for s in step_rem if id(s) not in both]
                step_add = [s for s in step_add if id(s) not in both]
            seen_ri = set()
            dedup_rem = []
            for s in step_rem:
                if id(s) not in seen_ri:
                    seen_ri.add(id(s))
                    dedup_rem.append(s)
            step_rem = dedup_rem
            if not step_rem and not step_add:
                return
            if keep_input_copper and step_rem:
                # Atomic per-net guard: if any net attempted to remove
                # non-writable input copper, drop that net's entire delta so
                # protected removals NEVER leave orphan additions.
                w_ids = _writable_seg_ids()
                bad_nets = {s.net_id for s in step_rem if id(s) not in w_ids}
                if bad_nets:
                    step_rem = [s for s in step_rem if s.net_id not in bad_nets]
                    step_add = [s for s in step_add if s.net_id not in bad_nets]
                if not step_rem and not step_add:
                    return
            # Atomic per-net cycle-rank non-increase guard (all nets incl. GND/pour):
            # no beautify sub-pass may ever raise check_cycles.net_cyclomatic().
            from beautify_stub_repair import _fast_net_cyclomatic as _b_cyc_chk
            _touched_cyc = {s.net_id for s in step_rem} | {s.net_id for s in step_add}
            _cyc_bad = set()
            for _cnid in _touched_cyc:
                _b_segs = [s for s in pcb_data.segments if s.net_id == _cnid]
                _c_rem_ids = {id(s) for s in step_rem if s.net_id == _cnid}
                _c_add = [s for s in step_add if s.net_id == _cnid]
                _a_segs = [s for s in _b_segs if id(s) not in _c_rem_ids] + _c_add
                _c_vias = [v for v in pcb_data.vias if v.net_id == _cnid]
                _c_pads = pcb_data.pads_by_net.get(_cnid, [])
                if _b_cyc_chk(_a_segs, _c_vias, _c_pads) > _b_cyc_chk(_b_segs, _c_vias, _c_pads):
                    _cyc_bad.add(_cnid)
            if _cyc_bad:
                step_rem = [s for s in step_rem if s.net_id not in _cyc_bad]
                step_add = [s for s in step_add if s.net_id not in _cyc_bad]
                if not step_rem and not step_add:
                    return
            # Reconcile write-list removals ONE-TO-ONE (identity first, then at most
            # one 6dp signature match per unmatched removal; unmatched go to strip) (Codex #3).
            rem_ids = {id(s) for s in step_rem}
            matched_rem_ids = set()
            wr_list = _writable_results()
            for r in wr_list:
                segs = r.get('new_segments')
                if not segs:
                    continue
                kept_r = []
                for s in segs:
                    if id(s) in rem_ids and id(s) not in matched_rem_ids:
                        matched_rem_ids.add(id(s))
                    else:
                        kept_r.append(s)
                r['new_segments'] = kept_r
            # Pass 2: match remaining removals by exact non-empty UUID
            unmatched_by_uuid = _BCounter(
                getattr(s, 'uuid', None) for s in step_rem
                if id(s) not in matched_rem_ids and getattr(s, 'uuid', None)
            )
            uuid_matched_rem = set()
            if unmatched_by_uuid:
                for r in wr_list:
                    segs = r.get('new_segments')
                    if not segs:
                        continue
                    kept_r = []
                    for s in segs:
                        su = getattr(s, 'uuid', None)
                        if su and unmatched_by_uuid[su] > 0:
                            unmatched_by_uuid[su] -= 1
                            uuid_matched_rem.add(su)
                        else:
                            kept_r.append(s)
                    r['new_segments'] = kept_r
            # Pass 3: geometric signature match ONLY for UUID-less removals and UUID-less write entries
            unmatched_nouuid_rem = [
                s for s in step_rem
                if id(s) not in matched_rem_ids and not getattr(s, 'uuid', None)
            ]
            unmatched_by_sig = _BCounter(_sig_exact(s) for s in unmatched_nouuid_rem)
            if unmatched_by_sig:
                for r in wr_list:
                    segs = r.get('new_segments')
                    if not segs:
                        continue
                    kept_r = []
                    for s in segs:
                        if getattr(s, 'uuid', None):
                            kept_r.append(s)
                            continue
                        sg = _sig_exact(s)
                        if unmatched_by_sig[sg] > 0:
                            unmatched_by_sig[sg] -= 1
                        else:
                            kept_r.append(s)
                    r['new_segments'] = kept_r
            # Any removal NOT consumed from writable results is original input copper -> strip
            rem_uuid_left = _BCounter(
                getattr(s, 'uuid', None) for s in step_rem
                if id(s) not in matched_rem_ids and getattr(s, 'uuid', None)
            )
            for u_k, cnt_u in list(unmatched_by_uuid.items()):
                rem_uuid_left[u_k] = cnt_u
            for s in step_rem:
                if id(s) in matched_rem_ids:
                    continue
                su = getattr(s, 'uuid', None)
                if su:
                    if rem_uuid_left[su] > 0:
                        rem_uuid_left[su] -= 1
                        strip.append(s)
                    continue
                sg = _sig_exact(s)
                if unmatched_by_sig[sg] > 0:
                    unmatched_by_sig[sg] -= 1
                    strip.append(s)
            pcb_data.segments = [s for s in pcb_data.segments if id(s) not in rem_ids]
            pcb_data.segments.extend(step_add)
            if step_add:
                _ensure_target().setdefault('new_segments', []).extend(step_add)
            if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                pcb_data._foreign_seg_arr_cache = None
            _bump_ep_b(pcb_data)
            if _beautify_spatial is not None and _beautify_spatial.available:
                _beautify_spatial.apply_splice(step_rem, step_add)
            _total_b_removed += len(step_rem)
            _total_b_added += len(step_add)

        # Clean sequential order:
        # 1. jog consolidation -> 2. pad-entry redo -> 3. pad-entry rebend
        # -> 4. stub cleanup -> 5. stub repair -> 6. channel center
        # Defer aggressive layout-shifting jog consolidation (90-deg micro-leg
        # corners, bundle-guard bypass, >0.45mm elongated-pad swings) while
        # unfinished/unrouted nets still need escape channels and plane finalize.
        _bj_cons = bool(protect_net_ids) or strict_collapse_deferred()
        _r1, _a1 = beautify_jog_consolidation(
            pcb_data, config=config, scope_net_ids=_sub_scope,
            skip_net_ids=_skip, readonly_seg_ids=_current_readonly_ids(),
            spatial_adapter=_beautify_spatial, conservative=_bj_cons)
        _apply_beautify_step(_r1, _a1)

        _r2, _a2 = beautify_pad_entry_redo(
            pcb_data, config=config, scope_net_ids=_sub_scope,
            skip_net_ids=_skip, readonly_seg_ids=_current_readonly_ids(),
            spatial_adapter=_beautify_spatial)
        _apply_beautify_step(_r2, _a2)

        _r3, _a3 = beautify_pad_entry(
            pcb_data, config=config, scope_net_ids=_sub_scope,
            skip_net_ids=_skip, readonly_seg_ids=_current_readonly_ids(),
            spatial_adapter=_beautify_spatial, conservative=_bj_cons)
        _apply_beautify_step(_r3, _a3)

        _r4, _ = beautify_stub_cleanup(
            pcb_data, scope_net_ids=_sub_scope, skip_net_ids=_skip,
            readonly_seg_ids=_current_readonly_ids())
        _apply_beautify_step(_r4, [])

        if _b_lim_s <= 0 or (_ct_time.monotonic() - _b_t0) < _b_lim_s:
            _r5, _a5 = beautify_stub_repair(
                pcb_data, config=config, scope_net_ids=_sub_scope,
                skip_net_ids=_skip, readonly_seg_ids=_current_readonly_ids(),
                spatial_adapter=_beautify_spatial, conservative=_bj_cons)
            _apply_beautify_step(_r5, _a5)

        if _b_lim_s <= 0 or (_ct_time.monotonic() - _b_t0) < _b_lim_s:
            _r5b, _a5b = beautify_t_junction_split(
                pcb_data, config=config, scope_net_ids=_sub_scope,
                skip_net_ids=_skip, readonly_seg_ids=_current_readonly_ids(),
                spatial_adapter=_beautify_spatial, conservative=_bj_cons)
            _apply_beautify_step(_r5b, _a5b)

        # Second-pass jog polish & channel centering (skip if earlier beautify
        # passes already consumed the total beautify budget on a giant board).
        if _b_lim_s <= 0 or (_ct_time.monotonic() - _b_t0) < _b_lim_s:
            _r5c, _a5c = beautify_jog_consolidation(
                pcb_data, config=config, scope_net_ids=_sub_scope,
                skip_net_ids=_skip, readonly_seg_ids=_current_readonly_ids(),
                spatial_adapter=_beautify_spatial, conservative=_bj_cons)
            _apply_beautify_step(_r5c, _a5c)

        if _b_lim_s <= 0 or (_ct_time.monotonic() - _b_t0) < _b_lim_s:
            for _cc_pass in range(2):
                if _cc_pass > 0 and (_b_lim_s > 0 and (_ct_time.monotonic() - _b_t0) >= _b_lim_s):
                    break
                _r6, _a6 = beautify_channel_center(
                    pcb_data, config=config, scope_net_ids=_sub_scope,
                    skip_net_ids=_skip, readonly_seg_ids=_current_readonly_ids(),
                    spatial_adapter=_beautify_spatial, conservative=_bj_cons)
                _apply_beautify_step(_r6, _a6)
                if not _r6:
                    break

        if _total_b_removed or _total_b_added:
            counts['beautify_removed'] = _total_b_removed
            counts['beautify_added'] = _total_b_added
            _trace('beautify')
            print(f"{label}Beautify: replaced {_total_b_removed} segment(s), "
                  f"added {_total_b_added} segment(s)")

    # Piecewise wide-net trunk width restoration (9d, #193 #2): restores full or
    # stepped target class/power width on every clear 0.5mm piece of escalated
    # or necked-down wide nets using exact clearance kernels. Runs after smooth
    # + beautify and before close_soft_joints / merge_collinear_segments.
    _rw_env = (env_knobs.RESTORE_WIDE_WIDTHS or '').strip().lower()
    if _rw_env == '':
        _rw_on = smooth and not getattr(config, 'guide_corridor_enabled', False)
    else:
        _rw_on = _rw_env in ('1', 'true', 'on')
    if _rw_on:
        _prog("wide-net width restoration")
        _rw_segs, _rw_nets, _rw_strip, _rw_added, _rw_stats = restore_wide_net_widths(
            results, pcb_data, _sub_scope, clearance=config.clearance,
            keep_input_copper=keep_input_copper,
            net_clearances=_nc, board_edge_clearance=_bec,
            config=config,
            skip_net_ids=_smooth_skip_net_ids(pcb_data))
        counts['wide_restored_segs'] = _rw_segs
        counts['wide_restored_mm'] = _rw_stats.get('widened_mm', 0.0)
        _trace('restore_wide')
        strip.extend(_rw_strip)
        if _rw_segs:
            print(f"{label}Wide-net restore: widened {_rw_segs} segment(s) "
                  f"({_rw_stats.get('widened_mm', 0.0):.1f} mm, "
                  f"{_rw_stats.get('full_mm', 0.0):.1f} mm at full width) "
                  f"across {_rw_nets} net(s)")
        # Post-wide-restore shape polish: collapse any multi-bump jogs & center
        # channels on the final widened track widths before via-nudge / soft-joint close.
        if _beautify_on and _rw_segs:
            if _beautify_spatial is not None and _beautify_spatial.available:
                _beautify_spatial.sync_from_pcb(pcb_data, force=True)
            _prev_rw_rem, _prev_rw_add = _total_b_removed, _total_b_added
            _r_rwj, _a_rwj = beautify_jog_consolidation(
                pcb_data, config=config, scope_net_ids=_sub_scope,
                skip_net_ids=_skip, readonly_seg_ids=_current_readonly_ids(),
                spatial_adapter=_beautify_spatial, conservative=_bj_cons)
            _apply_beautify_step(_r_rwj, _a_rwj)
            _r_rwc, _a_rwc = beautify_channel_center(
                pcb_data, config=config, scope_net_ids=_sub_scope,
                skip_net_ids=_skip, readonly_seg_ids=_current_readonly_ids(),
                spatial_adapter=_beautify_spatial, conservative=_bj_cons)
            _apply_beautify_step(_r_rwc, _a_rwc)
            if _total_b_removed != _prev_rw_rem or _total_b_added != _prev_rw_add:
                counts['beautify_removed'] = _total_b_removed
                counts['beautify_added'] = _total_b_added
                _trace('beautify_post_wide_restore')

    # Post-beautify / post-smooth via nudge (R2-2): smoothing, beautify, or
    # wide-net restoration can bring copper slightly inside a neighbouring
    # via's cross-class clearance envelope. A fast final via-nudge (~0.05s)
    # shifts any grazing via by its sub-grid shortfall before soft-joint close.
    if via_nudge and (counts.get('smoothed_segs', 0)
                      or counts.get('beautify_added', 0)
                      or counts.get('wide_restored_segs', 0)):
        _prog("post-beautify via nudge")
        _vn2_moved, _vn2_nets, _ = nudge_grazing_vias(
            results, pcb_data, scope_net_ids, clearance=config.clearance,
            hole_to_hole=config.hole_to_hole_clearance,
            max_shift=config.grid_step,
            net_clearances=_nc, board_edge_clearance=_bec,
            same_net_pad_clearance=getattr(config, 'same_net_pad_clearance',
                                           -1.0),
            **({'config': config} if 'config' in __import__('inspect').signature(nudge_grazing_vias).parameters else {}))
        if _vn2_moved:
            counts['vias_nudged'] = counts.get('vias_nudged', 0) + _vn2_moved
            _trace('via_nudge_post')
            print(f"{label}Post-beautify via nudge: moved {_vn2_moved} grazing "
                  f"via(s) on {_vn2_nets} net(s)")

    # FINAL copper step (#319 ordering): nothing below may remove copper.
    # KICAD_NO_SOFT_JOINT_BRIDGE=1 is an A/B ablation knob (like
    # PRUNE_CONN_VERIFY / KICAD_BOARD_LEDGER): it isolates close's contribution
    # when validating pipeline changes across a replay corpus -- the shipped
    # joints then surface as check_drc segment-endpoint-gap warnings instead.
    if env_knobs.NO_SOFT_JOINT_BRIDGE:
        print(f"{label}soft-joint bridging DISABLED (KICAD_NO_SOFT_JOINT_BRIDGE)")
        counts['soft_joints_bridged'] = 0
        counts['tangent_pads_bridged'] = 0
    else:
        _prog("soft-joint bridging")
        _bridged = close_soft_joints(results, pcb_data, scope_net_ids, config)
        counts['soft_joints_bridged'] = _bridged
        if _bridged:
            print(f"{label}Bridged {_bridged} same-net soft joint(s) with a tiny "
                  f"connector")
        _tp_bridged = _bridge_tangent_pad_pairs(
            results, pcb_data, scope_net_ids, config)
        counts['tangent_pads_bridged'] = _tp_bridged
        if _tp_bridged:
            print(f"{label}Bridged {_tp_bridged} tangent same-net pad pair(s) "
                  f"for strict KiCad copper overlap")

    # Final strict collapse (#1063). Two passes above ADD the copper
    # check_weird counts as removable, after the collapse has run: octolinear
    # smoothing ends a shortcut inside the pad it lands on (an in-pad wiggle),
    # and close_soft_joints' via->pad bridge (#470) closes a loop through the
    # via it firms (esp_prog /D_N: a direct F.Cu path beside a B.Cu detour
    # through two vias). Re-collapse only the nets that changed since
    # the collapse, never touching the soft-joint bridges and web connectors
    # close laid (CLOSE_SOFT_JOINT_KINDS): that, plus the model's
    # no-new-soft-joint guard, keeps the #319 contract that no later pass
    # reopens a joint close firmed. The model leaves no dangle, island or
    # dangling via behind, so no sweep has to follow it.
    _changed = _changed_nets(_after_collapse,
                             _net_copper_signature(pcb_data, _sub_scope))
    if _changed and _collapse_on:
        _prog("final strict collapse")
        _close_ids = {id(s) for r in results
                      if r.get('cleanup') in CLOSE_SOFT_JOINT_KINDS
                      for s in (r.get('new_segments') or [])}
        _fc_stats = {}
        _fc_n, _fc_strip = collapse_strict_redundant(
            results, pcb_data, _changed, keep_input_copper=keep_input_copper,
            protect_segment_ids=_close_ids, stats=_fc_stats)
        counts['strict_collapsed_final'] = _fc_n
        counts['strict_collapse_vias'] = (counts.get('strict_collapse_vias', 0)
                                          + _fc_stats.get('vias', 0))
        _trace('final_strict_collapse')
        strip.extend(_fc_strip)
        if _fc_n:
            print(f"{label}Final strict collapse: removed {_fc_n} redundant "
                  f"segment(s)"
                  + (f" and {_fc_stats['vias']} via(s) they freed"
                     if _fc_stats.get('vias') else "")
                  + " left by smoothing / joint bridging")

    # Post-collapse pad/via center micro-pass: centers off-center pad/via
    # landings exposed by nudge_grazing_vias or final strict collapse, placing
    # every elbow strictly outside all same-layer pads/vias and gating every
    # delta against StrictRemovalModel, _soft_joint_pairs, and via_support_parts
    # (Codex #6, #20).
    if _beautify_on and (_b_lim_s <= 0 or (_ct_time.monotonic() - _b_t0) < _b_lim_s):
        from beautify_stub_repair import beautify_stub_repair as _bsr_post
        _close_ids_post = {id(s) for r in results
                           if r.get('cleanup') in CLOSE_SOFT_JOINT_KINDS
                           for s in (r.get('new_segments') or [])}
        _ro_post = _current_readonly_ids()
        if _ro_post is not None:
            _ro_post = _ro_post | _close_ids_post
        else:
            _ro_post = _close_ids_post or None
        if _beautify_spatial is not None and _beautify_spatial.available:
            _beautify_spatial.sync_from_pcb(pcb_data, force=True)
        _prev_b_rem, _prev_b_add = _total_b_removed, _total_b_added
        _seg_cnt_bsr = {}
        for _sc_s in pcb_data.segments:
            _seg_cnt_bsr[_sc_s.net_id] = _seg_cnt_bsr.get(_sc_s.net_id, 0) + 1
        _cand_bsr = (_sub_scope if _sub_scope is not None else set(_seg_cnt_bsr.keys()))
        _post_bsr_scope = {
            _nid_b for _nid_b in _cand_bsr
            if _seg_cnt_bsr.get(_nid_b, 0) <= 400
            and len(pcb_data.pads_by_net.get(_nid_b, ())) <= 200
        }
        _rp, _ap = _bsr_post(
            pcb_data, config=config, scope_net_ids=_post_bsr_scope,
            skip_net_ids=_skip, readonly_seg_ids=_ro_post,
            phase1_only=True, strict_check=True,
            spatial_adapter=_beautify_spatial, conservative=_bj_cons) if _post_bsr_scope else ([], [])
        _apply_beautify_step(_rp, _ap)
        if _total_b_removed != _prev_b_rem or _total_b_added != _prev_b_add:
            counts['beautify_removed'] = _total_b_removed
            counts['beautify_added'] = _total_b_added
            _trace('beautify_post_collapse')

    # #811 FINAL pass. Geometry-preserving by construction (see the pass
    # docstring), which is what lets it run after close_soft_joints and what
    # makes it safe on every front without a per-front switch. KICAD_MERGE_
    # COLLINEAR=0 ablates it for A/B isolation.
    if merge_collinear and env_knobs.MERGE_COLLINEAR:
        _prog("collinear merge")
        _mc_n, _mc_nets, _mc_strip, _mc_added, _mc_stats = merge_collinear_segments(
            results, pcb_data, scope_net_ids,
            keep_input_copper=keep_input_copper)
        counts['collinear_merged'] = _mc_n
        counts['collinear_joints'] = _mc_stats.get('joints', 0)
        _trace('merge_collinear')
        strip.extend(_mc_strip)
        if _mc_n:
            print(f"{label}Merged {_mc_stats.get('joints', 0)} collinear joint(s) "
                  f"on {_mc_nets} net(s): -{_mc_n} redundant segment(s) (#811)")

    # Final T-junction host split micro-pass: ensures any T-junctions exposed by
    # final strict collapse or collinear merge become proper 3-way nodes for KiCad
    # and quality/score.py while respecting keep_input_copper and soft-joint bridges.
    if _beautify_on and (_b_lim_s <= 0 or (_ct_time.monotonic() - _b_t0) < _b_lim_s):
        from beautify_stub_repair import beautify_t_junction_split as _btj_post
        _close_ids_tj = {id(s) for r in results
                         if r.get('cleanup') in CLOSE_SOFT_JOINT_KINDS
                         for s in (r.get('new_segments') or [])}
        _ro_tj = _current_readonly_ids()
        if _ro_tj is not None:
            _ro_tj = _ro_tj | _close_ids_tj
        else:
            _ro_tj = _close_ids_tj or None
        if _beautify_spatial is not None and _beautify_spatial.available:
            _beautify_spatial.sync_from_pcb(pcb_data, force=True)
        _prev_tj_rem, _prev_tj_add = _total_b_removed, _total_b_added
        _seg_cnt_tj = {}
        for _sc_s in pcb_data.segments:
            _seg_cnt_tj[_sc_s.net_id] = _seg_cnt_tj.get(_sc_s.net_id, 0) + 1
        _cand_tj = (_sub_scope if _sub_scope is not None else set(_seg_cnt_tj.keys()))
        _post_tj_scope = {
            _nid_t for _nid_t in _cand_tj
            if _seg_cnt_tj.get(_nid_t, 0) <= 400
            and len(pcb_data.pads_by_net.get(_nid_t, ())) <= 200
        }
        _rtj, _atj = _btj_post(
            pcb_data, config=config, scope_net_ids=_post_tj_scope,
            skip_net_ids=_skip, readonly_seg_ids=_ro_tj,
            strict_check=True,
            spatial_adapter=_beautify_spatial, conservative=_bj_cons) if _post_tj_scope else ([], [])
        _apply_beautify_step(_rtj, _atj)
        if _total_b_removed != _prev_tj_rem or _total_b_added != _prev_tj_add:
            counts['beautify_removed'] = _total_b_removed
            counts['beautify_added'] = _total_b_added
            _trace('beautify_t_junction_post')

    # Optional Track 4B return-via stitcher hook: runs AFTER final strict collapse
    # and collinear merge (so final signal via positions are settled and strict
    # collapse can never strip a freshly stitched via/tie), and ONLY for full routing
    # flows with a dataclass config and an added-via write channel (via_nudge=True
    # and smooth=True, avoiding plane cleanup's SimpleNamespace -- Codex R1 P1 #12/#13, P2 #4).
    import dataclasses as _dc_rv
    _rv_env = os.environ.get('KICAD_AUTO_RETURN_VIAS', '1').strip().lower()
    if (_rv_env not in ('0', 'false', 'off', 'no')
            and stitch_return
            and via_nudge and smooth
            and results is not None
            and _dc_rv.is_dataclass(config)):
        try:
            from return_via_stitcher import stitch_return_vias as _stitch_return_vias
        except ImportError:
            _stitch_return_vias = None
        if _stitch_return_vias is not None:
            _prog("return-via stitching")
            _rv_res = _stitch_return_vias(
                pcb_data, config, results=results,
                respect_keep_input_copper=keep_input_copper)
            _rv_placed = int((_rv_res or {}).get('placed', 0) or 0)
            counts['return_vias_placed'] = _rv_placed
            if _rv_placed > 0:
                if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                    pcb_data._foreign_seg_arr_cache = None
                try:
                    delattr(pcb_data, '_plane_fill_models')
                except AttributeError:
                    pass
                try:
                    import plane_fill_model as _pfm_rv
                    _by_zid = getattr(_pfm_rv, '_MODELS_BY_ZONE_ID', None)
                    if isinstance(_by_zid, dict):
                        for _z in getattr(pcb_data, 'zones', None) or ():
                            _by_zid.pop(id(_z), None)
                except Exception:
                    pass
                _trace('return_via_stitch')
                print(f"{label}Return-via stitch: placed {_rv_placed} return via(s) "
                      f"(uncovered {(_rv_res or {}).get('uncovered_before', '?')} -> "
                      f"{(_rv_res or {}).get('uncovered_after', '?')})")

    # The passes above edit pcb_data's copper in place; anything cached
    # against the old copper must not answer for the new.
    from pcb_modification import bump_copper_epoch
    bump_copper_epoch(pcb_data)
    return out


def _q(x):
    """Ledger coordinate quantizer: FIRST round at the writer's emission
    precision (kicad_writer emits coordinates with :.6f), THEN bucket at 1um.
    Without the pre-round, an in-memory float a half-ULP below a 0.5um
    boundary (50.12249999...) and its 6dp file text (50.122500) land in
    different 1um buckets and the post-write audit reports a phantom
    board/file pair (castor_pollux VUSB etc. -- same copper, sub-0.5um)."""
    return round(round(x, 6), 3)


def _seg_ledger_sig(s):
    a = (_q(s.start_x), _q(s.start_y))
    b = (_q(s.end_x), _q(s.end_y))
    return (min(a, b), max(a, b), s.layer, _q(s.width))


def _via_ledger_sig(v):
    return (_q(v.x), _q(v.y),
            _q(getattr(v, 'size', 0) or 0),
            _q(getattr(v, 'drill', 0) or 0))


def file_only_copper(output_file, pcb_data, scope_net_ids):
    """The SHARED board-vs-target core: copper present on the shipped target
    that `pcb_data` does not have, as the target's own objects.

    Both front-ends assemble their output the same way -- start from something
    that ALREADY holds the board's original copper, then apply the run's
    additions and a list of removals (the CLI copies the input file verbatim
    and strips `segments_to_remove`, #220; the GUI applies the same list to the
    live pcbnew board, #84). So copper only leaves if some pass REMEMBERED to
    put it in that list, which is a coverage argument, and coverage arguments
    fail silently. Two structural reasons they do, both measured on
    cparti_fpga's retry step:

      * IDENTITY -- input copper is matched by id(); a rip -> restore ->
        cleanup cycle can leave a DIFFERENT object in pcb_data, so the pass no
        longer recognises it as input-file copper;
      * NESTING -- each batch_route owns its own strip list, and route.py's
        plane finalize runs a NESTED batch_route (repair_planes' #517
        reconnect) whose removals need not reach the outer writer.

    Comparing the ARTIFACT against pcb_data is representation-independent: it
    does not care which channel missed the removal, whether identity survived,
    or how deep the nesting was. pcb_data is the engine's own final answer --
    every pass maintains it, and the DRC and connectivity route.py reports are
    computed from it -- so copper on the target that pcb_data lacks was never
    part of that answer.

    MEASURED (2026-09-16, cparti_fpga step 10): the dead-end sweep removed
    SRAM_D0's B.Cu diagonal from pcb_data, octolinear smoothing then routed
    SRAM_A4 through the vacated corridor -- correctly, its clearance check saw
    an empty corridor (0 violations across 602 emitted segments) -- and the
    diagonal SHIPPED anyway, crossing it. 8 of 333 nets diverged; SRAM_D0 by 19
    segments. Every net in that board's remaining DRC (SRAM_D0, SRAM_A7,
    SRAM_WE) is in the diverged set.

    Returns (segments, vias) from the WRITTEN file, or ([], []) if it cannot be
    re-parsed -- an audit must never break a run.
    """
    from collections import Counter
    from kicad_parser import parse_kicad_pcb_readonly
    try:
        written = parse_kicad_pcb_readonly(output_file)
    except Exception:                                  # noqa: BLE001
        return [], []
    scope = {pcb_data.nets[nid].name for nid in (scope_net_ids or [])
             if nid in getattr(pcb_data, 'nets', {})}

    def _by_name(pcb, attr, graphic_ok=False):
        out = {}
        for o in getattr(pcb, attr, []) or []:
            if not graphic_ok and getattr(o, 'graphic', False):
                continue
            n = pcb.nets[o.net_id].name if o.net_id in pcb.nets else o.net_id
            out.setdefault(n, []).append(o)
        return out

    b_s, f_s = _by_name(pcb_data, 'segments'), _by_name(written, 'segments')
    b_v, f_v = _by_name(pcb_data, 'vias'), _by_name(written, 'vias')
    segs, vias = [], []
    for name in scope:
        # MULTISET, not set: a net legitimately carrying two identical stacked
        # segments must not have one read as a leak because the other matched.
        want = Counter(_seg_ledger_sig(x) for x in b_s.get(name, []))
        for x in f_s.get(name, []):
            k = _seg_ledger_sig(x)
            if want.get(k, 0) > 0:
                want[k] -= 1
            else:
                segs.append(x)
        wantv = Counter(_via_ledger_sig(x) for x in b_v.get(name, []))
        for x in f_v.get(name, []):
            k = _via_ledger_sig(x)
            if wantv.get(k, 0) > 0:
                wantv[k] -= 1
            else:
                vias.append(x)
    return segs, vias


def unreported_input_strips(orig_seg_by_net, orig_via_by_net, scope_net_ids,
                            known_seg_ids, known_via_ids, board_segments,
                            board_vias, extra_segments=(), extra_vias=()):
    """Input copper that is gone from the engine's model but that no pass put on
    a strip list -- derived by GEOMETRY, returned as (segments, vias).

    Every pass reports the input copper it removed by object id(). That is a
    coverage argument, and a rip -> restore -> cleanup cycle breaks identity, so
    a removal can go unrecorded and the input file's copy ships. Deriving the
    remainder closes that loop whoever missed it and however deeply nested.

    NEITHER GRAPHIC NOR LOCKED COPPER IS EVER A CANDIDATE. Graphic is the
    asymmetry that motivated this function (below). LOCKED copper is the same
    class for the same reason: KiCad's `(locked yes)` is user-pinned, every
    prune, trim, re-bend and shift site refuses it (`pcb_modification._locked`,
    #1261) and
    #521 makes its net never-rippable with no override -- so a locked original
    missing from the model is not something this pass may finish by deleting
    the user's copper from the output.

    GRAPHIC COPPER IS NEVER A CANDIDATE, and that asymmetry is the whole reason
    this is a named function instead of a comprehension. The "still present" set
    is built from non-graphic copper (graphics are not tracks; the writer has no
    `(segment)` block to strip and no pass may prune them -- #337/#908), so a
    graphic original is absent from it BY CONSTRUCTION. Filtering the reference
    but not the candidates therefore strips every graphic in scope. Measured on
    zynq_ad9364: 10 net-tagged graphics on VCC_1V8/VCC_3V3 stripped, the first
    behavioural divergence in a 64k-line log, cascading to rip candidates
    196 -> 195, six nets left unrouted, and ETH_RXD0 routed across VCC_3V3's
    art (an `ETH_RXD0 <-> VCC_3V3 [Graphic]` short).

    `extra_segments`/`extra_vias` are the write-list's new copper: the #284
    re-emit clause lets a result reproduce an original's span, so that span is
    still on the board even when the original object is not in `board_*`.
    """
    from kicad_parser import is_immutable_copper  # #1279
    present_s = {_seg_ledger_sig(x) for x in board_segments
                 if not getattr(x, 'graphic', False)}
    present_v = {_via_ledger_sig(x) for x in board_vias}
    for x in extra_segments:
        present_s.add(_seg_ledger_sig(x))
    for x in extra_vias:
        present_v.add(_via_ledger_sig(x))
    segs = [x for nid in (scope_net_ids or ())
            for x in orig_seg_by_net.get(nid, ())
            if id(x) not in known_seg_ids
            and not getattr(x, 'graphic', False)
            and not is_immutable_copper(x)
            and _seg_ledger_sig(x) not in present_s]
    vias = [x for nid in (scope_net_ids or ())
            for x in orig_via_by_net.get(nid, ())
            if id(x) not in known_via_ids
            and not is_immutable_copper(x)
            and _via_ledger_sig(x) not in present_v]
    return segs, vias


def verify_written_file_parity(output_file, pcb_data, scope_net_ids,
                               label: str = '') -> bool:
    """KICAD_BOARD_LEDGER=1 post-write audit: re-parse the WRITTEN file and
    compare each in-scope net's copper (segments AND vias) against pcb_data.

    This is the deep end of the ledger: the in-memory check
    (verify_board_file_parity) audits the pipeline's own bookkeeping, but the
    writer applies a further set of TEXT transformations to the input copy --
    layer modifications from stub swaps, polarity/target-swap net relabels,
    strip-list block removal -- each matching file text by pattern (the #264
    bug class: a layer-swap mod relabelled the WRONG net's identical-geometry
    segment). Those mechanisms all mutate pcb_data at decision time, so after
    a correct write the file must equal the board for every in-scope net; any
    divergence is a writer-application bug. Nets are matched by NAME (KiCad 10
    files reference nets by name; ids can renumber across a parse).

    No-op unless KICAD_BOARD_LEDGER is set. Returns True when clean.
    """
    if not env_knobs.BOARD_LEDGER:
        return True
    from collections import Counter
    from kicad_parser import parse_kicad_pcb

    try:
        written = parse_kicad_pcb(output_file)
    except Exception as e:  # audit must never break the run
        print(f"{RED}[FILE_LEDGER]{label} could not re-parse {output_file}: {e}{RESET}")
        return False

    def by_name(pcb):
        segs, vias = {}, {}
        for s in pcb.segments:
            n = pcb.nets[s.net_id].name if s.net_id in pcb.nets else s.net_id
            segs.setdefault(n, []).append(s)
        for v in pcb.vias:
            n = pcb.nets[v.net_id].name if v.net_id in pcb.nets else v.net_id
            vias.setdefault(n, []).append(v)
        return segs, vias

    board_segs, board_vias = by_name(pcb_data)
    file_segs, file_vias = by_name(written)
    scope_names = sorted(pcb_data.nets[nid].name for nid in (scope_net_ids or [])
                         if nid in getattr(pcb_data, 'nets', {}))
    bad = 0
    for name in scope_names:
        bs = Counter(_seg_ledger_sig(s) for s in board_segs.get(name, []))
        fs = Counter(_seg_ledger_sig(s) for s in file_segs.get(name, []))
        bv = Counter(_via_ledger_sig(v) for v in board_vias.get(name, []))
        fv = Counter(_via_ledger_sig(v) for v in file_vias.get(name, []))
        if bs != fs or bv != fv:
            bad += 1
            print(f"{RED}[FILE_LEDGER]{label} {name} diverged: "
                  f"segs board-only={sum((bs - fs).values())} "
                  f"file-only={sum((fs - bs).values())}, "
                  f"vias board-only={sum((bv - fv).values())} "
                  f"file-only={sum((fv - bv).values())}{RESET}")
            for sig, n in list((bs - fs).items())[:3]:
                print(f"    seg board-only x{n}: {sig}")
            for sig, n in list((fs - bs).items())[:3]:
                print(f"    seg file-only  x{n}: {sig}")
    if bad:
        print(f"{RED}[FILE_LEDGER]{label} FAILED: {bad}/{len(scope_names)} "
              f"net(s) differ between pcb_data and the written file{RESET}")
    else:
        print(f"[FILE_LEDGER]{label} OK: written file matches pcb_data for all "
              f"{len(scope_names)} in-scope net(s)")
    return bad == 0


def verify_board_file_parity(pcb_data, scope_net_ids, orig_seg_by_net, results,
                             strip_segments, label: str = '') -> bool:
    """KICAD_BOARD_LEDGER=1 audit of the pipeline contract: for every in-scope
    net, the board (``pcb_data.segments``) must equal the WRITE MODEL -- the
    original input copper minus every stripped segment, plus every segment the
    write-list will emit. A divergence means some pass changed one
    representation without the other (the exact class of bug behind the #319
    B1 regression) and would ship a file that does not match what the cleanup
    passes and connectivity gates reasoned about.

    Segments are compared as multisets of (endpoints, layer, width) signatures
    (object identity intentionally ignored: in-place edits shared between
    board and write-list are fine -- geometry divergence is what matters).
    Prints a per-net report and returns True when clean. No-op unless
    KICAD_BOARD_LEDGER is set.
    """
    if not env_knobs.BOARD_LEDGER:
        return True
    from collections import Counter

    strip_ids = {id(s) for s in (strip_segments or [])}
    emitted_by_net = {}
    for r in results:
        for s in (r.get('new_segments') or []):
            emitted_by_net.setdefault(s.net_id, []).append(s)
    board_by_net = {}
    _seen_board_ids = set()
    for s in pcb_data.segments:
        # A duplicate OBJECT entry in pcb_data.segments is always a bug (#195:
        # duplicate graph nodes defeat every connectivity gate; here it also
        # desyncs the board from the write model, which holds the object once).
        if id(s) in _seen_board_ids:
            print(f"{RED}[BOARD_LEDGER]{label} DUPLICATE board entry: net "
                  f"{s.net_id} ({s.start_x},{s.start_y})-({s.end_x},{s.end_y}) "
                  f"{s.layer} appears more than once in pcb_data.segments{RESET}")
        _seen_board_ids.add(id(s))
        board_by_net.setdefault(s.net_id, []).append(s)
    _seen_via_ids = set()
    for v in pcb_data.vias:
        # Via twin of the duplicate check (the swap-via double-append shipped
        # every pad swap via onto the board twice).
        if id(v) in _seen_via_ids:
            print(f"{RED}[BOARD_LEDGER]{label} DUPLICATE board via: net "
                  f"{v.net_id} at ({v.x},{v.y}) appears more than once in "
                  f"pcb_data.vias{RESET}")
        _seen_via_ids.add(id(v))

    scope = sorted(scope_net_ids or [])
    bad = 0
    for nid in scope:
        model = [s for s in orig_seg_by_net.get(nid, []) if id(s) not in strip_ids]
        model += emitted_by_net.get(nid, [])
        model_sig = Counter(_seg_ledger_sig(s) for s in model)
        board_sig = Counter(_seg_ledger_sig(s) for s in board_by_net.get(nid, []))
        if model_sig != board_sig:
            bad += 1
            board_only = board_sig - model_sig
            file_only = model_sig - board_sig
            name = (pcb_data.nets[nid].name
                    if nid in getattr(pcb_data, 'nets', {}) else f"net {nid}")
            print(f"{RED}[BOARD_LEDGER]{label} {name} (id={nid}) diverged: "
                  f"{sum(board_only.values())} board-only, "
                  f"{sum(file_only.values())} file-only segment(s){RESET}")
            for sig, n in list(board_only.items())[:5]:
                print(f"    board-only x{n}: {sig}")
            for sig, n in list(file_only.items())[:5]:
                print(f"    file-only  x{n}: {sig}")
    if bad:
        print(f"{RED}[BOARD_LEDGER]{label} FAILED: {bad}/{len(scope)} net(s) "
              f"diverged between pcb_data and the write model{RESET}")
    else:
        print(f"[BOARD_LEDGER]{label} OK: pcb_data == write model for all "
              f"{len(scope)} in-scope net(s)")
    return bad == 0


def _pad_copper_layers_set(pad, copper_layers):
    """Expand a pad's layer list into concrete copper layer names via expand_pad_layers."""
    from net_queries import expand_pad_layers
    raw_layers = list(getattr(pad, 'layers', None) or ())
    if not raw_layers:
        return set()
    return set(expand_pad_layers(raw_layers, list(copper_layers)))


def _pads_strictly_overlap(p1, p2, inset: float = 0.015) -> bool:
    """Return True iff p1 and p2 have strict positive interior copper overlap
    (at least ``inset`` mm deep, not a zero-area tangent edge kiss).

    KiCad 10 DRC rejects zero-area tangent touches (gap == 0.000mm) as
    unconnected items even though check_connected._pads_join credits gap <= 1e-6.
    """
    import math
    from check_drc import point_to_pad_distance, _pad_perimeter_points

    if (point_to_pad_distance(p1.global_x, p1.global_y, p2) <= 1e-6
            or point_to_pad_distance(p2.global_x, p2.global_y, p1) <= 1e-6):
        return True
    for a, b in ((p1, p2), (p2, p1)):
        for x, y in _pad_perimeter_points(a):
            dx = a.global_x - x
            dy = a.global_y - y
            dist = math.hypot(dx, dy)
            if dist <= 1e-6:
                continue
            step = min(inset, dist * 0.5)
            ix = x + dx * (step / dist)
            iy = y + dy * (step / dist)
            if point_to_pad_distance(ix, iy, b) <= 1e-6:
                return True
    return False


def _permitted_routing_layers(copper_layers, config):
    """Return ordered physical copper layers permitted by config.layers and layer_costs."""
    cfg_layers = list(getattr(config, 'layers', None) or ())
    if not cfg_layers:
        return list(copper_layers)
    layer_costs = getattr(config, 'layer_costs', None)
    permitted = []
    copper_set = set(copper_layers)
    for idx, lyr in enumerate(cfg_layers):
        if lyr not in copper_set:
            continue
        if layer_costs and idx < len(layer_costs) and layer_costs[idx] < 0:
            continue
        if lyr not in permitted:
            permitted.append(lyr)
    return permitted


def _bridge_tangent_pad_pairs(results, pcb_data, scope_net_ids, config) -> int:
    """Bridge zero-overlap tangent same-net pad pairs with a DRC-clean segment.

    check_connected._pads_join treats exact-tangent pads (pad_copper_gap == 0)
    as a single terminal, so routing never lays a track between them, whereas
    KiCad 10 DRC requires positive area overlap or a bridging copper segment
    (e.g. opendous_Upconverter SMD GND pads kissing stitching PTH pads).

    Safety guarantees:
      1. Spatial grid bucketing avoids O(N^2) scans on large power/GND nets.
      2. Respects permitted routing layers (config.layers & non-negative
         layer_costs), per-layer track widths & binding rule/fab floors, and
         board-declared hole clearances (via _make_exact_segment_clearance_checker
         without weakening npth_clearance_override).
      3. Skips protected/sense nets and pads.
      4. Commits each accepted bridge to pcb_data.segments + bumps copper epoch
         immediately so subsequent bridges (including across different nets)
         are clearance-checked against already-committed bridges.
      5. Uses exact segment_pad_gap and via_on_layer when building the
         non-tangent connectivity graph.
    """
    import math
    from collections import defaultdict
    from kicad_parser import Segment
    from check_drc import pad_copper_gap, point_to_pad_distance, segment_pad_gap
    from geometry_utils import point_to_segment_distance, via_on_layer
    from pcb_modification import (
        _make_exact_segment_clearance_checker,
        _resolve_descended_clearance,
        _sense_copper,
        bump_copper_epoch,
    )

    copper_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or getattr(config, 'layers', None)
        or ['F.Cu', 'B.Cu']
    )
    if not copper_layers:
        return 0
    allowed_layers = _permitted_routing_layers(copper_layers, config)
    if not allowed_layers:
        return 0

    nom_clr = float(getattr(config, 'clearance', 0.15) or 0.15)
    clr = _resolve_descended_clearance(nom_clr, config)
    _nc = getattr(config, 'net_clearances', None) if config is not None else None
    _bec = float(getattr(config, 'board_edge_clearance', 0.0) or 0.0) if config is not None else 0.0
    default_tw = float(getattr(config, 'track_width', 0.2) or 0.2)
    board_min_tw = float(
        getattr(getattr(pcb_data, 'board_info', None), 'min_track_width', 0.0)
        or 0.0
    )

    try:
        from fab_tiers import may_narrow
        from plane_pad_tap import fab_floor_clearance_track
        _can_narrow = may_narrow()
        _, _fab_track = fab_floor_clearance_track(pcb_data)
    except Exception:
        _can_narrow = False
        _fab_track = default_tw

    protected_nets = set()
    for _p_attr in (
        getattr(config, 'protected_net_ids', None),
        getattr(pcb_data, '_protected_net_ids', None),
    ):
        if _p_attr:
            protected_nets.update(_p_attr)
    try:
        from protected_nets import cached_protection_map as _get_prot_map
        _pmap = _get_prot_map(pcb_data)
        if _pmap:
            _pnames = set(_pmap.keys())
            for _pnid, _pnet in (getattr(pcb_data, 'nets', None) or {}).items():
                if _pnet.name in _pnames:
                    protected_nets.add(_pnid)
    except Exception:
        pass

    exact_clears = None
    segs_by_net = None
    vias_by_net = None
    zones_by_net = None
    bridges = []

    target_nids = (
        sorted(scope_net_ids) if scope_net_ids is not None
        else sorted(pcb_data.pads_by_net.keys())
    )

    cell_size = 2.0

    for net_id in target_nids:
        if net_id == 0 or net_id in protected_nets:
            continue
        raw_pads = pcb_data.pads_by_net.get(net_id) or []
        if len(raw_pads) < 2:
            continue
        pads = [
            p for p in raw_pads
            if getattr(p, 'size_x', 0) and getattr(p, 'size_y', 0)
            and not _sense_copper(p)
        ]
        if len(pads) < 2:
            continue

        # Spatial grid bucketing over pad bounding boxes for O(N) pair lookup.
        pad_layers = [_pad_copper_layers_set(p, copper_layers) for p in pads]
        pad_rad = [0.5 * math.hypot(p.size_x, p.size_y) for p in pads]
        grid_cells = defaultdict(list)
        n_pads = len(pads)
        for i in range(n_pads):
            if not pad_layers[i]:
                continue
            p = pads[i]
            r = pad_rad[i] + 0.05
            cx0 = int(math.floor((p.global_x - r) / cell_size))
            cx1 = int(math.floor((p.global_x + r) / cell_size))
            cy0 = int(math.floor((p.global_y - r) / cell_size))
            cy1 = int(math.floor((p.global_y + r) / cell_size))
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    grid_cells[(cx, cy)].append(i)

        seen_pairs = set()
        tangent_pairs = []
        strict_pairs = []
        for bucket in grid_cells.values():
            blen = len(bucket)
            if blen < 2:
                continue
            for bi in range(blen):
                i = bucket[bi]
                li = pad_layers[i]
                pi = pads[i]
                ri = pad_rad[i]
                for bj in range(bi + 1, blen):
                    j = bucket[bj]
                    pair_key = (i, j) if i < j else (j, i)
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    shared = li & pad_layers[j]
                    if not shared:
                        continue
                    pj = pads[j]
                    rmax = ri + pad_rad[j] + 0.05
                    if (abs(pi.global_x - pj.global_x) > rmax
                            or abs(pi.global_y - pj.global_y) > rmax):
                        continue
                    if pad_copper_gap(pi, pj) > 0.01:
                        continue
                    if _pads_strictly_overlap(pi, pj):
                        strict_pairs.append(pair_key)
                    else:
                        tangent_pairs.append((pair_key[0], pair_key[1], shared))

        if not tangent_pairs:
            continue
        tangent_pairs.sort(key=lambda item: (item[0], item[1]))

        # Lazy-build per-net copper tables and exact DRC checker only when a
        # net actually has a tangent-only pad pair. Omit npth_clearance_override
        # so resolve_hole_clearance(pcb_data, config) is strictly enforced.
        if segs_by_net is None:
            segs_by_net = {}
            for s in pcb_data.segments:
                if not getattr(s, 'graphic', False):
                    segs_by_net.setdefault(s.net_id, []).append(s)
            vias_by_net = {}
            for v in pcb_data.vias:
                vias_by_net.setdefault(v.net_id, []).append(v)
            zones_by_net = {}
            for z in (getattr(pcb_data, 'zones', None) or ()):
                zones_by_net.setdefault(z.net_id, []).append(z)
            exact_clears = _make_exact_segment_clearance_checker(
                pcb_data, clearance=clr, net_clearances=_nc,
                board_edge_clearance=_bec, config=config)

        # Build pad connectivity WITHOUT tangent-only pad edges using exact
        # segment_pad_gap and layer-aware via_on_layer checks.
        net_segs = segs_by_net.get(net_id, [])
        net_vias = vias_by_net.get(net_id, [])
        n_segs = len(net_segs)
        n_vias = len(net_vias)
        parent = list(range(n_pads + n_segs + n_vias))

        def _find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a, b):
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[ra] = rb

        for i, j in strict_pairs:
            _union(i, j)

        # Segment-to-segment (same layer, quantized endpoint join)
        ep_map = {}
        for si, s in enumerate(net_segs):
            node_s = n_pads + si
            for ex, ey in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
                key = (s.layer, round(ex, 2), round(ey, 2))
                prev_s = ep_map.get(key)
                if prev_s is not None:
                    _union(node_s, prev_s)
                else:
                    ep_map[key] = node_s

        # Segment-to-segment exact touching via per-layer spatial grid
        _seg_grid = {}
        _sg_cell = 1.0
        for si, s1 in enumerate(net_segs):
            _m1 = 0.5 * s1.width + 0.1
            _gx0 = int(math.floor((min(s1.start_x, s1.end_x) - _m1) / _sg_cell))
            _gx1 = int(math.floor((max(s1.start_x, s1.end_x) + _m1) / _sg_cell))
            _gy0 = int(math.floor((min(s1.start_y, s1.end_y) - _m1) / _sg_cell))
            _gy1 = int(math.floor((max(s1.start_y, s1.end_y) + _m1) / _sg_cell))
            for _gx in range(_gx0, _gx1 + 1):
                for _gy in range(_gy0, _gy1 + 1):
                    _seg_grid.setdefault((s1.layer, _gx, _gy), []).append(si)
        _seen_ss = set()
        for _bucket in _seg_grid.values():
            _bl = len(_bucket)
            if _bl < 2:
                continue
            for _a in range(_bl):
                si = _bucket[_a]
                s1 = net_segs[si]
                for _b in range(_a + 1, _bl):
                    sj = _bucket[_b]
                    _pk = (si, sj) if si < sj else (sj, si)
                    if _pk in _seen_ss:
                        continue
                    _seen_ss.add(_pk)
                    if _find(n_pads + si) == _find(n_pads + sj):
                        continue
                    s2 = net_segs[sj]
                    tol_ss = 0.5 * (s1.width + s2.width) + 1e-4
                    if (max(s1.start_x, s1.end_x) + tol_ss < min(s2.start_x, s2.end_x)
                            or max(s2.start_x, s2.end_x) + tol_ss < min(s1.start_x, s1.end_x)
                            or max(s1.start_y, s1.end_y) + tol_ss < min(s2.start_y, s2.end_y)
                            or max(s2.start_y, s2.end_y) + tol_ss < min(s1.start_y, s1.end_y)):
                        continue
                    if (point_to_segment_distance(s1.start_x, s1.start_y, s2.start_x, s2.start_y, s2.end_x, s2.end_y) <= tol_ss
                            or point_to_segment_distance(s1.end_x, s1.end_y, s2.start_x, s2.start_y, s2.end_x, s2.end_y) <= tol_ss
                            or point_to_segment_distance(s2.start_x, s2.start_y, s1.start_x, s1.start_y, s1.end_x, s1.end_y) <= tol_ss
                            or point_to_segment_distance(s2.end_x, s2.end_y, s1.start_x, s1.start_y, s1.end_x, s1.end_y) <= tol_ss):
                        _union(n_pads + si, n_pads + sj)

        # Segment-to-pad via exact segment_pad_gap (physical copper contact)
        for si, s in enumerate(net_segs):
            node_s = n_pads + si
            sr = 0.5 * s.width + 1e-4
            sx0 = min(s.start_x, s.end_x) - sr
            sx1 = max(s.start_x, s.end_x) + sr
            sy0 = min(s.start_y, s.end_y) - sr
            sy1 = max(s.start_y, s.end_y) + sr
            for pi_idx, p in enumerate(pads):
                if s.layer not in pad_layers[pi_idx]:
                    continue
                pr = pad_rad[pi_idx]
                if (p.global_x + pr < sx0 or p.global_x - pr > sx1
                        or p.global_y + pr < sy0 or p.global_y - pr > sy1):
                    continue
                if segment_pad_gap(s.start_x, s.start_y, s.end_x, s.end_y, p) <= sr:
                    _union(node_s, pi_idx)

        # Via-to-pad and via-to-segment (strictly layer-aware via via_on_layer)
        for vi, v in enumerate(net_vias):
            node_v = n_pads + n_segs + vi
            vr = 0.5 * (getattr(v, 'size', 0.4) or 0.4) + 1e-4
            for pi_idx, p in enumerate(pads):
                if (abs(v.x - p.global_x) <= pad_rad[pi_idx] + vr
                        and abs(v.y - p.global_y) <= pad_rad[pi_idx] + vr):
                    if any(via_on_layer(v, lyr) for lyr in pad_layers[pi_idx]):
                        if point_to_pad_distance(v.x, v.y, p) <= vr:
                            _union(node_v, pi_idx)
            _vgx0 = int(math.floor((v.x - vr - 0.1) / _sg_cell))
            _vgx1 = int(math.floor((v.x + vr + 0.1) / _sg_cell))
            _vgy0 = int(math.floor((v.y - vr - 0.1) / _sg_cell))
            _vgy1 = int(math.floor((v.y + vr + 0.1) / _sg_cell))
            _v_seen = set()
            for _lyr in copper_layers:
                if not via_on_layer(v, _lyr):
                    continue
                for _gx in range(_vgx0, _vgx1 + 1):
                    for _gy in range(_vgy0, _vgy1 + 1):
                        for si in _seg_grid.get((_lyr, _gx, _gy), ()):
                            if si in _v_seen:
                                continue
                            _v_seen.add(si)
                            s = net_segs[si]
                            if point_to_segment_distance(v.x, v.y, s.start_x, s.start_y,
                                                         s.end_x, s.end_y) <= vr + 0.5 * s.width:
                                _union(node_v, n_pads + si)

        # Skip bridging tangent pairs on a layer already poured by a same-net zone.
        zone_layers_for_net = {
            getattr(z, 'layer', None) for z in zones_by_net.get(net_id, [])
        }

        for i, j, shared in tangent_pairs:
            if _find(i) == _find(j):
                continue
            cand_layers = [
                l for l in allowed_layers
                if l in shared and l not in zone_layers_for_net
            ]
            if not cand_layers:
                continue
            p1, p2 = pads[i], pads[j]
            if math.hypot(p1.global_x - p2.global_x, p1.global_y - p2.global_y) < 1e-4:
                continue
            pad_cap_w = min(p1.size_x, p1.size_y, p2.size_x, p2.size_y)

            placed = False
            for lyr in cand_layers:
                # Resolve nominal width and binding floor FOR THIS LAYER.
                nom_w = default_tw
                if hasattr(config, 'get_net_track_width'):
                    try:
                        nom_w = float(config.get_net_track_width(net_id, lyr) or default_tw)
                    except Exception:
                        nom_w = default_tw
                rule_w_floor = 0.0
                _cfg_rules = getattr(config, 'rules', None)
                if _cfg_rules is not None:
                    try:
                        _direct_tw = _cfg_rules.floor('track_width', net_id, lyr)
                        if _direct_tw:
                            rule_w_floor = max(rule_w_floor, float(_direct_tw))
                    except Exception:
                        continue  # fail closed if DesignRules.floor raises
                if hasattr(config, 'rule_floors'):
                    try:
                        _rf_tw = float(
                            (config.rule_floors(net_id, lyr) or {}).get('track_width', 0.0)
                            or 0.0
                        )
                        rule_w_floor = max(rule_w_floor, _rf_tw)
                    except Exception:
                        continue  # fail closed if rule floor cannot be resolved

                binding_floor = max(rule_w_floor, board_min_tw, _fab_track)
                if not _can_narrow:
                    binding_floor = max(binding_floor, nom_w)

                w_candidates = []
                w_primary = min(nom_w, pad_cap_w)
                if w_primary >= binding_floor - 1e-6:
                    w_candidates.append(w_primary)
                elif nom_w >= binding_floor - 1e-6:
                    w_candidates.append(binding_floor)
                if _can_narrow:
                    w_floor = max(min(_fab_track, pad_cap_w), binding_floor)
                    if (w_floor >= binding_floor - 1e-6
                            and all(abs(w_floor - wc) > 1e-6 for wc in w_candidates)):
                        w_candidates.append(w_floor)
                w_candidates = [w for w in w_candidates if w > 1e-4 and w >= binding_floor - 1e-6]

                for w in w_candidates:
                    if exact_clears(p1.global_x, p1.global_y,
                                    p2.global_x, p2.global_y,
                                    lyr, net_id, w):
                        seg = Segment(
                            start_x=p1.global_x, start_y=p1.global_y,
                            end_x=p2.global_x, end_y=p2.global_y,
                            width=w, layer=lyr, net_id=net_id,
                        )
                        # Commit immediately & bump epoch so subsequent bridges
                        # (incl. other nets) clearance-check against this bridge!
                        pcb_data.segments.append(seg)
                        segs_by_net.setdefault(net_id, []).append(seg)
                        bump_copper_epoch(pcb_data)
                        bridges.append(seg)
                        _union(i, j)
                        placed = True
                        break
                if placed:
                    break

    if bridges:
        results.append({
            'new_segments': bridges,
            'new_vias': [],
            'cleanup': 'soft_joint_bridge',
        })
    return len(bridges)

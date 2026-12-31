#!/usr/bin/env python3
"""
Repair Planes - Connects disconnected regions within power plane zones.

(Renamed from route_disconnected_planes.py, 2026-08-04.) After power planes
are created, regions may be effectively split due to vias and traces from
other nets cutting through the plane. The repair engine detects disconnected
regions and routes wide, short tracks between them to ensure electrical
continuity.

NOT A CHAIN STEP since #562: route.py's in-run plane finalize calls the
`repair_planes` engine function below on every route step, so the default
chain never invokes this file. The CLI remains as a STANDALONE utility for
boards routed outside the chain (e.g. a hand-routed board whose pours need
welding). Recorded manifests that reference route_disconnected_planes.py
are historical records, not runnable chains.

Usage:
    # Auto-detect all zones in PCB:
    python py_router/repair_planes.py input.kicad_pcb output.kicad_pcb

    # Specific nets and layers:
    python py_router/repair_planes.py input.kicad_pcb output.kicad_pcb \\
        --nets GND --plane-layers B.Cu
"""
from __future__ import annotations

#: #937 registry: which door(s) show this tool, and whether it changes
#: the board. Read by krt_registry.py -- by AST, never imported.
KRT_TOOL = {'scope': ['routing', 'combined'], 'kind': 'actor'}

import env_knobs
import sys
import os
import math
import argparse
import json
from dataclasses import replace
from typing import List, Tuple, Dict, Optional, Set

# Run startup checks first
from startup_checks import exit_on_error_if_main
# Stays at module scope, ABOVE the heavy imports, so a missing dep is
# reported before numpy/grid_router blow up with something cryptic. But it
# raises instead of exiting when this module is IMPORTED rather than run,
# so pytest can still collect a suite on a checkout with no built router
# (#457 item 3).
exit_on_error_if_main(__name__)

from kicad_parser import parse_kicad_pcb, PCBData, Segment, Via, pcb_uses_name_nets, pad_is_plated_through
from kicad_writer import (generate_segment_sexpr, generate_gr_line_sexpr,
                          generate_via_sexpr, via_net_name)
from geometry_utils import PARTIAL_VIA_TYPES
from routing_config import GridRouteConfig
from plane_io import extract_zones
from plane_region_connector import (route_disconnected_regions,
                                    find_disconnected_zone_regions,
                                    build_base_obstacles)
import plane_pad_tap
from plane_pad_tap import (find_unconnected_plane_pads, tap_pad_with_escalation,
                           SharedViaMaps)
from plane_component_oracle import PlaneComponentOracle
from plane_blocker_detection import find_route_blocker_from_frontier, find_via_position_blocker
from terminal_colors import GREEN, RED, YELLOW, RESET
import routing_defaults as defaults
from pcb_modification import bump_copper_epoch
import re

# Outcome of the end-of-run self-reconnect of rip-blocker-nets casualties
# (#347); read by main() for the JSON_SUMMARY. None = no reconnect ran.
LAST_RIPPED_RECONNECT: Optional[Dict] = None
LAST_FORCED_VIA_REMOVED: List[Dict] = []

# Casualty nets that ship STILL OPEN -- ripped to clear a corridor, not
# reconnected, and not restorable. Run-7 finding A10: this state reached a red
# log line and nothing else. The JSON_SUMMARY carried counts without names, and
# main() returned None so the process exited 0 -- a chain step that silently
# consumed two nets was caught only because a later board_score happened to be
# read by a human. Names here, and an exit code from main().
LAST_RIPPED_STILL_OPEN: List[str] = []
LAST_RIPPED_CUSTODY: Optional[Dict] = None

# The class map the last repair_planes() run resolved (after its
# --clearance-ceiling clamp), keyed by net NAME (#1137), for main()'s oracle
# leg: the oracle re-parses its board, so an id-keyed map could land on other
# nets. {} = no class map (the flat clearance).
LAST_NET_CLEARANCES_BY_NAME: Dict[str, float] = {}
LAST_UNANCHORED_ZONE_ANCHOR: Optional[Dict] = None
LAST_PUBLISH_CLEANUP_WARNINGS: List[str] = []
import threading as _rp_anch_thr
_LAST_ANCH_TLS = _rp_anch_thr.local()
_LAST_NC_TLS = _rp_anch_thr.local()
_LAST_WARN_TLS = _rp_anch_thr.local()
_ORIG_OS_REPLACE = os.replace
_COMMIT_LOCKS_GUARD = _rp_anch_thr.Lock()
_COMMIT_PATH_LOCKS: Dict[str, _rp_anch_thr.RLock] = {}


def _set_last_unanchored_zone_anchor(val: Optional[Dict]) -> Optional[Dict]:
    """Store invocation-local anchoring/publication diagnostics in thread-local
    storage AND mirror to legacy global ``LAST_UNANCHORED_ZONE_ANCHOR``
    (Codex P68-H1). Control flow (GUI rollback, CLI exit/cleanup, route
    finalization) reads ``get_last_unanchored_zone_anchor()`` so concurrent
    repairs in other threads NEVER overwrite this thread's diagnostics."""
    global LAST_UNANCHORED_ZONE_ANCHOR
    _LAST_ANCH_TLS.value = val
    LAST_UNANCHORED_ZONE_ANCHOR = val
    return val


def get_last_unanchored_zone_anchor() -> Optional[Dict]:
    """Return this thread's most recent ``repair_planes()`` diagnostic dict
    (strictly thread-local; never leaks another thread's global diagnostic)
    (Codex P68-H1, P69-H1)."""
    return getattr(_LAST_ANCH_TLS, 'value', None)


def _set_last_net_clearances_by_name(val: Optional[Dict[str, float]]) -> Dict[str, float]:
    """Store invocation-local net clearance map in thread-local storage AND
    mirror to legacy global ``LAST_NET_CLEARANCES_BY_NAME`` (Codex P70-M1)."""
    global LAST_NET_CLEARANCES_BY_NAME
    _snap = dict(val) if isinstance(val, dict) else {}
    _LAST_NC_TLS.value = _snap
    LAST_NET_CLEARANCES_BY_NAME = dict(_snap)
    return _snap


def get_last_net_clearances_by_name() -> Dict[str, float]:
    """Return this thread's most recent resolved net-clearance map by name
    (strictly thread-local; never leaks another thread's clearances) (Codex P70-M1)."""
    _v = getattr(_LAST_NC_TLS, 'value', None)
    return dict(_v) if isinstance(_v, dict) else {}


def _reset_last_publish_cleanup_warnings() -> None:
    """Reset this thread's publish/cleanup warning list (Codex P70-M1)."""
    global LAST_PUBLISH_CLEANUP_WARNINGS
    _LAST_WARN_TLS.value = []
    LAST_PUBLISH_CLEANUP_WARNINGS = []


def get_last_publish_cleanup_warnings() -> List[str]:
    """Return this thread's publish/cleanup warnings (strictly thread-local)
    (Codex P70-M1)."""
    _v = getattr(_LAST_WARN_TLS, 'value', None)
    return list(_v) if isinstance(_v, list) else []


def plane_tap_launch_layers(pad, zone_layers, routing_layers) -> List[str]:
    """Copper layers a last-resort plane tap may launch from, in
    deterministic routing-layer order (#494).

    - NPTH hole: no copper exists at all (#328) -- never a tap source.
    - PLATED barrel / '*.Cu': copper on EVERY layer, so the tap may launch
      from any of them. Prefer this net's ZONE layers, where the pour it
      has to reach lives; fall back to all routing layers when the net's
      zones are not on a routing layer.
    - Otherwise (SMD): its own concrete copper layers.

    The old form resolved ONE layer with a concrete-layer filter
    (``endswith('.Cu') and not startswith('*')``), so a '*.Cu' through-hole
    pad resolved to None and was skipped -- an independent block that
    survives removing the plated guard on its own (#492 measured both).
    """
    if getattr(pad, 'pad_type', '') == 'np_thru_hole':
        return []
    layers = getattr(pad, 'layers', None) or []
    if '*.Cu' in layers or pad_is_plated_through(pad):
        return [l for l in routing_layers if l in (zone_layers or ())] \
            or list(routing_layers)
    return [l for l in routing_layers if l in layers]


def pad_floating_entries(disconnected_pads, pad) -> int:
    """How many still-disconnected entries the authoritative check reports
    for `pad`, across all layers."""
    px, py = round(pad.global_x, 3), round(pad.global_y, 3)
    return sum(1 for (x, y, _l, ref) in (disconnected_pads or [])
               if ref == pad.component_ref
               and round(x, 3) == px and round(y, 3) == py)


def pad_repair_rejected(before_dp, after_dp, pad, legacy=False) -> bool:
    """True if a just-added repair must be UNDONE.

    `legacy=True` is the pre-#494 rule (any remaining entry for the pad
    vetoes), kept so KICAD_NO_SWEEP_PLATED=1 reproduces main exactly and
    the A/B differs by one switch. Otherwise: keep only on progress.
    """
    if legacy:
        return pad_floating_entries(after_dp, pad) > 0
    return not pad_repair_made_progress(
        pad_floating_entries(before_dp, pad),
        pad_floating_entries(after_dp, pad), pad)


def pad_repair_made_progress(before, after, pad) -> bool:
    """True if a just-added repair STRICTLY improved the authoritative
    verdict for `pad` -- the custody test that decides whether to keep it.

    Progress, not absence (#494). Two weaker rules both fail:

    - Keying on the pad alone ("is it listed at all?") vetoes a genuine
      repair on a PLATED pad: check_net_connectivity can list such a pad
      once per copper layer, so a pad truly joined on B.Cu stays listed on
      F.Cu and its good copper is thrown away.
    - Keying on (pad, repaired layer) passes VACUOUSLY whenever the pad's
      entry sits on a different layer than the one the tap launched from.
      Measured on nrfmicro U1.24: its only entry is F.Cu, the sweep
      repaired from B.Cu, so "no B.Cu entry" was trivially true and a via
      that changed nothing (net stayed at 2 components / 1 floating pad)
      was kept as dead copper.

    Counting entries before vs after is immune to both: clearing one of a
    plated pad's several entries counts as progress, while a repair that
    leaves the verdict untouched does not.
    """
    return after < before



def _rip_net_from_pcb(pcb_data: PCBData, rip_net_id: int):
    """Remove a net's segments and vias from pcb_data so a blocked repair can
    re-attempt through the freed space. Returns (segments, vias) removed."""
    # graphic=True copper is immutable input art (#337): never ripped.
    rsegs = [s for s in pcb_data.segments
             if s.net_id == rip_net_id and not getattr(s, 'graphic', False)]
    rvias = [v for v in pcb_data.vias if v.net_id == rip_net_id]
    if rsegs:
        pcb_data.segments = [s for s in pcb_data.segments
                             if s.net_id != rip_net_id or getattr(s, 'graphic', False)]
    if rvias:
        pcb_data.vias = [v for v in pcb_data.vias if v.net_id != rip_net_id]
    return rsegs, rvias


def _via_site_consensus_blocker(pad, pcb_data, blocker_config, net_id,
                                protected_net_ids, exclude_net_ids,
                                max_search_radius):
    """The net most often blocking CANDIDATE VIA SITES around the pad (#329).

    The frontier blocker only names whoever stopped the failed ROUTE attempt;
    on ottercast the C69.2 tap ripped three frontier nets while the net whose
    trace actually denied every good via site (Net-(C63-Pad1), 0.325mm from
    the best spot) was never identified. Vote find_via_position_blocker over a
    coarse ring of sites within the search radius and return the most common
    non-protected, not-yet-ripped net."""
    from collections import Counter
    votes = Counter()
    step = max(blocker_config.grid_step * 4, 0.2)
    # Vote only the NEAR band: distant sites belong to other neighborhoods and
    # dilute the vote toward whatever net dominates the region at large
    # (ottercast: a full-radius vote elected C64 while C63 held every site the
    # pad could actually use). Closer sites also count for more.
    r = min(1.2, max_search_radius) if max_search_radius > 0 else 1.2
    n = max(3, int(r / step))
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            d = math.hypot(i, j) * step
            if d < 0.2 or d > r:
                continue
            b = find_via_position_blocker(
                pad.global_x + i * step, pad.global_y + j * step,
                pcb_data, blocker_config, net_id, protected_net_ids, quiet=True)
            if b is not None and b not in protected_net_ids and b not in exclude_net_ids:
                votes[b] += 1.0 / (0.3 + d)
    return votes.most_common(1)[0][0] if votes else None


# Restore policy for a rip-up blocker whose copper partly conflicts with the new
# tap (#509). Default FULL RIP: drop the whole net and let the mandated reconnect
# re-route it fresh, which is route.py's contract. Piece-level partial restore --
# keep the non-colliding fragments and have the reconnect close the gap -- is the
# old behaviour, kept behind this knob for A/B.
#
# Measured on spartan6_6layer's plane-repair step (all arms DRC-clean at 0.1):
#   piece-level                          connectivity issues 14
#   full rip                             connectivity issues  8
# The reconnect withdrew ~6.8 pieces per net across 36 nets there and re-threaded
# them anyway, so the fragments were mostly wasted work. ONE BOARD, ONE STEP --
# set KICAD_PLANE_PARTIAL_RESTORE=1 to A/B the old policy on a corpus replay.
_PLANE_PARTIAL_RESTORE = env_knobs.PLANE_PARTIAL_RESTORE

# #517 arm 3 (#480): most-constrained-first repair ordering + immediate
# reconnect of ripped nets (ordering and window-shrinking are one knob).
# Experiment knob, default off; every branch below is gated on it.
# 'order-only' keeps the net ordering + two-phase pad schedule but SKIPS the
# per-pad immediate reconnect: repeated in-process batch_route calls route
# against a stale world (arm-D spartan6 hit 885 DRC from grazes all over the
# board; the write-list purge fixed the re-rip double-emission but not this).
# The window-shrink half needs its own debugging session; the ordering half
# is measurable without it.
# #517: repair ordering + reconnect timing. DEFAULT is 'adaptive' -- the
# arm-I winner from the 2026-07-30 A/B ladder: most-constrained-first net
# order, two-phase pads (free-space taps first, rip-requiring pads last),
# and immediate reconnects only when the phase-2 rip queue is SHORT at
# phase start. The G/H split was cleanly predicted by rip pressure: boards
# whose phases held <=12 rip pads won with immediate reconnects (astro +5,
# zynq2 +4, apple2e full), boards with >=19 lost hard (spartan6 -15,
# allwinner -12: each early reconnect locks routes into a still-evolving
# world). Corpus gate (sets 1-5, 75 boards): completion flat, drc -7,
# rips -58%, refusals -49%, ~15% faster.
# KICAD_PLANE_REPAIR_ORDERING: 'adaptive' (default) | 'order-only' (no
# immediate reconnects) | '1'/'full' (always-immediate) | '0'/'off'/'none'
# (pre-#517 behavior, for A/B).
_ORDERING_MODE = os.environ.get('KICAD_PLANE_REPAIR_ORDERING', 'adaptive') \
    .strip().lower() or 'adaptive'
_PLANE_REPAIR_ORDERING = _ORDERING_MODE in ('1', 'full', 'order-only',
                                            'orderonly', 'adaptive')
_PLANE_IMMEDIATE_RECONNECT = _ORDERING_MODE in ('1', 'full')
_PLANE_ADAPTIVE_RECONNECT = _ORDERING_MODE == 'adaptive'
try:
    _PLANE_IMMEDIATE_MAX_PENDING = int(os.environ.get(
        'KICAD_PLANE_IMMEDIATE_MAX_PENDING', '14') or 14)
except ValueError:
    _PLANE_IMMEDIATE_MAX_PENDING = 14

# #540: the rip-pressure count above cannot see CORRIDOR COUPLING. A short
# phase whose rips are bus siblings (allwinner_h3_ddr3: a 9-pad DDR phase, all
# victims /DDR3 16x1/SDQ*, SA*, ...) passes the <=14 gate, and each immediate
# reconnect then locks the shared corridor against the siblings ripped by the
# NEXT pad (44 complete vs 53 under order-only). zynq2's 12-pad phase of
# INDEPENDENT signals (+1V8, PL_CLK, /TX_EN, ...) is a genuine immediate win
# (+4), so the fix is per-net, not a phase flip: a ripped net whose name is
# bus-coupled to any PENDING casualty (an earlier phase's deferred batch) or
# to any net this phase already ripped (even ones whose immediate reconnect
# succeeded -- daisho's one-sibling-per-pad rip sequence) defers to the
# end-of-run batch (where siblings negotiate the corridor together);
# uncoupled nets keep reconnecting immediately. Coupling = shared NON-ROOT sheet prefix (>=2 nets -- '/A5' and
# '/TX1' live in the root sheet and do not couple) or shared digit-stripped
# name stem (>=3 nets, stem >=2 chars, power-rail names excluded so +1V8/+1V0
# never couple). KICAD_PLANE_IMMEDIATE_COUPLING=0 restores the pure count gate.
_PLANE_IMMEDIATE_COUPLING = os.environ.get(
    'KICAD_PLANE_IMMEDIATE_COUPLING', '1').strip().lower() \
    not in ('0', 'off', 'no')
_POWER_RAIL_RE = re.compile(r'^[+-]|^(vcc|vdd|vss|vbus|vbat|gnd)', re.IGNORECASE)
_BUS_STEM_STRIP_RE = re.compile(r'(?:[0-9]+|[PN])+$')


def _bus_group_keys(name: str) -> List[Tuple[str, str]]:
    """Coupling-group keys for one net name: its hierarchical sheet path (if
    not the root sheet) and its trailing-index-stripped stem (SDQ5/SDQ14 ->
    'SDQ', SDQS0P/SDQS0N -> 'SDQS'; names without a trailing index have no
    stem key -- SCAS/SRAS only couple through their sheet)."""
    keys: List[Tuple[str, str]] = []
    base = name
    if '/' in name:
        pfx, base = name.rsplit('/', 1)
        if pfx:
            keys.append(('sheet', pfx))
    if base and not _POWER_RAIL_RE.match(base):
        stem = _BUS_STEM_STRIP_RE.sub('', base)
        if len(stem) >= 2 and stem != base:
            keys.append(('stem', stem))
    return keys


def _corridor_coupled_ids(candidate_ids, pending_rip_ids, pcb_data) -> Set[int]:
    """#540: the subset of candidate_ids that are bus-coupled to another net
    in pending_rip_ids (which includes the candidates themselves). The
    population must be the UNION of two histories:
    - every net currently off the board awaiting reconnect, including earlier
      phases' deferred batches (allwinner's lone VCC-DRAM-phase rip of SDQ1
      had no phase sibling, but dozens of /DDR3 siblings from the GND phase
      sat ripped, and its immediate reconnect claimed their corridors with
      maximum freedom), and
    - every net ripped earlier in THIS phase even if its immediate reconnect
      SUCCEEDED (daisho ripped /ddr2/A1, VREF, DQ11 one pad at a time with a
      successful reconnect between each -- pending-only sees a population of
      one at every decision and never fires, yet each reconnect locks the
      corridor against the sibling the next pad rips)."""
    if not _PLANE_IMMEDIATE_COUPLING:
        return set()

    def _nm(nid):
        return pcb_data.nets[nid].name if nid in pcb_data.nets else ''

    counts: Dict[Tuple[str, str], int] = {}
    for nid in set(pending_rip_ids):
        for k in _bus_group_keys(_nm(nid)):
            counts[k] = counts.get(k, 0) + 1
    coupled = set()
    for nid in set(candidate_ids):
        for k in _bus_group_keys(_nm(nid)):
            if counts.get(k, 0) >= (2 if k[0] == 'sheet' else 3):
                coupled.add(nid)
                break
    return coupled

# #517 arm 4, DEFAULT ON: at the end-of-run reconnect, try a verbatim
# identity-restore of each casualty's ORIGINAL copper before re-routing it
# (only nets whose corridor is still free restore; the rest re-route as
# before). Zero measured regressions; dormant under adaptive ordering but
# covers the flows ordering does not. KICAD_PLANE_RESTORE_FIRST=0 disables.
_PLANE_RESTORE_FIRST = os.environ.get(
    'KICAD_PLANE_RESTORE_FIRST', '1').strip().lower() not in ('0', 'off', 'no')

# Shared with route_planes (#508 finding 1: its GUI reconnect had neither
# reconcile mechanism). Re-exported here so existing call sites and
# tests/test_463_partial_restore_stale_emit.py keep driving the REAL function.
from plane_write_reconcile import (consume_inner_strips,  # noqa: E402,F401
                                   drop_withdrawn_partial_restores)

# #517 arm 2 (#343): reserve vacated ripped-net corridors against OTHER
# claimants. 'soft' = cost stamps in tap/region routing maps + soft via-site
# preference; 'hard' = pre-#342 via-map over-block baseline. None = off
# (default; every hook below no-ops).
from plane_corridor_ghosts import CorridorGhosts, softblock_mode

# #540 item 2: reconnect-side ghost pricing. The #517 soft arm never reached
# the reconnect batch_route calls -- the pass whose corridor claims ROSE in
# the attribution histogram (249 vs 184) -- and its 0.1mm default cell cost
# was likely too weak at repair-pass timescale. When the registry's mode
# enables the pass-through ('soft' or the reconnect-only arm
# KICAD_PLANE_RIP_SOFTBLOCK=reconnect), every reconnect/gate batch_route
# receives the pending casualties' ghosts at this stronger cost.
try:
    _RECONNECT_GHOST_COST = float(os.environ.get(
        'KICAD_PLANE_RECONNECT_GHOST_COST', '0.5') or 0.5)
except ValueError:
    _RECONNECT_GHOST_COST = 0.5
try:
    _RECONNECT_GHOST_RADIUS = float(os.environ.get(
        'KICAD_PLANE_RECONNECT_GHOST_RADIUS', '1.0') or 1.0)
except ValueError:
    _RECONNECT_GHOST_RADIUS = 1.0


def _sub_run_kwargs(route_knobs, no_bga_zone, max_iterations, ghost_kwargs):
    """batch_route kwargs a nested reroute sub-run takes from its parent.

    The route step's own knobs (search, soft costs, keepouts, BGA zones, rip-up
    policy, keep-away), so a casualty the finalize reconnects is routed by the
    rules the step it belongs to routed by -- the sub-runs used to fall back to
    batch_route's defaults, a different via cost, net order and BGA policy.
    Without a parent (the standalone CLI) the engine's own BGA and iteration
    settings stand in. The ghost kwargs win: they carry their own avoidance
    cost for the pending casualties' corridors."""
    kw = dict(route_knobs or {})
    kw.setdefault('disable_bga_zones', [] if no_bga_zone else None)
    kw.setdefault('max_iterations', max_iterations)
    kw.update(ghost_kwargs)
    return kw


def _ghost_kwargs(corridor_ghosts, batch_net_ids):
    """Extra batch_route kwargs pricing pending casualties' corridors
    (#540 item 2), or {} when the arm is off / nothing is pending. The
    avoidance-cost overrides ride along only when ghosts do, so the arm-off
    default batch behavior is untouched."""
    if corridor_ghosts is None or not corridor_ghosts.reconnect_passthrough:
        return {}
    ghosts = corridor_ghosts.external_ghosts(exclude_net_ids=batch_net_ids)
    if not ghosts:
        return {}
    return {'external_ripped_ghosts': ghosts,
            'ripped_route_avoidance_cost': _RECONNECT_GHOST_COST,
            'ripped_route_avoidance_radius': _RECONNECT_GHOST_RADIUS}


def _seg_piece_key(x0, y0, x1, y1, layer):
    a, b = (round(x0, 4), round(y0, 4)), (round(x1, 4), round(y1, 4))
    return (min(a, b), max(a, b), layer)


def _return_purged_copper(write_lists, purged, keep_segs, keep_vias):
    """Put a FULLY restored net's write-list entries back (#1309).

    The rip purges the net's entries from the write lists (board == write
    list), and a net reconnected earlier in this run ships from those lists
    alone: the writer strips its input copper (inplace_reconnected_ids). A
    restore that gave the pieces back to pcb_data only shipped the net with
    no copper (StickHub +3.3V, 17 pads). Each purged entry whose piece is
    back on the board returns, matched by geometry. A partial restore's
    pieces ship through partial_restores instead, so it never comes here."""
    if write_lists is None or not purged:
        return
    from collections import Counter
    ps, pv = purged
    segs = Counter(_seg_piece_key(s.start_x, s.start_y, s.end_x, s.end_y,
                                  s.layer) for s in keep_segs)
    vias = Counter((round(v.x, 4), round(v.y, 4)) for v in keep_vias)
    for d in ps:
        k = _seg_piece_key(*d['start'], *d['end'], d['layer'])
        if segs[k] > 0:
            segs[k] -= 1
            write_lists[0].append(d)
    for d in pv:
        k = (round(d['x'], 4), round(d['y'], 4))
        if vias[k] > 0:
            vias[k] -= 1
            write_lists[1].append(d)


def _tap_pad_with_ripup(pad, pad_layer, net_id, pcb_data, tap_config, blocker_config,
                        max_search_radius, via_size, via_drill, max_rip_nets,
                        protected_net_ids, first_failure, ripped_net_ids, verbose,
                        distant_trace_radius=0.0, shared_via_maps=None,
                        partial_restores=None, plane_oracle=None,
                        corridor_ghosts=None, write_lists=None):
    """A plane-net pad too small to drop a via in needs a trace to the plane (or
    to an adjacent same-net pad); if signal nets block that trace, rip them (up
    to max_rip_nets), retry the tap. Identifies the blocker from the failed
    route's frontier (or, when that repeats/runs dry, the consensus net denying
    the candidate via sites, #329), never ripping a protected (plane) net.

    On SUCCESS the ripped net ids are appended to ripped_net_ids for the later
    route.py reconnect pass. On FAILURE every ripped net's copper is restored
    (#329) -- but PIECE BY PIECE, against the live board, exactly like the
    success path above (#495/#496).

    The old failure path restored unconditionally, on the reasoning that "a
    failed tap adds no copper, so an immediate restore cannot create the #141
    restore-shorts". That is false in general: earlier pads' taps and region
    straps placed during this same repair DO land in the freed corridor, and
    the blanket restore then put a failed net's stale copper back on top of
    them (rp2350 /RP2354A/FPGA.MOSI: both RN2.2/RN2.3 taps failed and its via
    went back over a GND strap, 0.114mm overlap at a 0.09 rule). That is
    precisely the behaviour issue #141 removed and this module's own docstring
    says was removed. Colliding pieces are left ripped for the mandated
    follow-up route.py pass (the shared rip_up_reroute.restore_net contract);
    non-colliding copper is still given back, so #329's zero-copper nets do
    not come back either.
    Returns a successful TapResult, or None."""
    # #658 power discipline: taps for power nets honor the per-net layer
    # economics (KICAD_POWER_LAYER_COSTS); no-op when the knob is off or
    # the net is not a power net.
    from global_plan import power_layer_config
    tap_config = power_layer_config(tap_config, tap_config, net_id)

    failure = first_failure
    ripped_local = []  # (net_id, segments, vias) in rip order
    ripped_ids_local = set()
    purged = {}  # net_id -> (segment dicts, via dicts) the rip took off the write lists
    for attempt in range(max_rip_nets):
        blocker = None
        # The frontier blocker names whoever stopped the failed ROUTE; the net
        # denying the via SITES can be a different one that the frontier never
        # reaches (ottercast C69.2 ripped 3 fresh frontier nets while C63 held
        # every good site). Spend the LAST rip on the site-consensus net.
        if attempt < max_rip_nets - 1:
            if failure.blocked_cells:
                blocker = find_route_blocker_from_frontier(
                    failure.blocked_cells, pcb_data, blocker_config, net_id, protected_net_ids)
            else:
                blocker = find_via_position_blocker(
                    pad.global_x, pad.global_y, pcb_data, blocker_config, net_id, protected_net_ids)
            if blocker in ripped_ids_local:
                blocker = None  # frontier keeps naming an already-ripped net
        if blocker is None or blocker in protected_net_ids:
            blocker = _via_site_consensus_blocker(
                pad, pcb_data, blocker_config, net_id, protected_net_ids,
                ripped_ids_local, max_search_radius)
        if blocker is None or blocker in protected_net_ids:
            break
        bname = pcb_data.nets[blocker].name if blocker in pcb_data.nets else f"net_{blocker}"
        print(f"{RED}blocked by {bname} - ripping{RESET}...", end=" ", flush=True)
        if shared_via_maps is not None and \
                not (corridor_ghosts is not None and corridor_ghosts.mode == 'hard'):
            # Remove the blocker's stamps from the shared via maps BEFORE its
            # copper leaves pcb_data (the stamps are computed from it), then
            # resync the copper counts after the rip (#263). In #517 arm 2
            # HARD mode the stamps deliberately STAY (pre-#342 over-block
            # baseline; note_net_restored below is gated symmetrically so the
            # refcounts never double-add).
            shared_via_maps.note_net_ripped(blocker)
        rsegs, rvias = _rip_net_from_pcb(pcb_data, blocker)
        if write_lists is not None:
            # A net can already have THIS RUN's copper in the write list (arm
            # 3's immediate reconnect routes mid-pad-loop; a later pad may rip
            # that same net again). The rip edits pcb_data only, so without
            # this purge the output ships the superseded copper on top of
            # whatever routes through the corridor afterwards (muzy_zynq2:
            # /G18 reconnected twice -> 99 kicad-DRC). board == write list.
            _wsegs, _wvias = write_lists
            purged[blocker] = ([d for d in _wsegs if d.get('net_id') == blocker],
                               [d for d in _wvias if d.get('net_id') == blocker])
            _wsegs[:] = [d for d in _wsegs if d.get('net_id') != blocker]
            _wvias[:] = [d for d in _wvias if d.get('net_id') != blocker]
        if corridor_ghosts is not None:
            # #517 arm 2: reserve the vacated corridor against other claimants
            # while this net is off the board.
            corridor_ghosts.set_net(blocker, rsegs, rvias)
        ripped_local.append((blocker, rsegs, rvias))
        ripped_ids_local.add(blocker)
        from route_trace import plane_capture as _plane_capture
        _plane_capture(pcb_data, 'plane-rip', blocker, bname)  # individual rip frame
        if shared_via_maps is not None:
            shared_via_maps.resync()
            if plane_pad_tap._TAP_MAP_VERIFY:
                # Rips are the #208-risk removal path: assert the incrementally
                # updated maps match a fresh rebuild of the post-rip board.
                shared_via_maps.verify_maps_full()
        result = tap_pad_with_escalation(
            pad, pad_layer, net_id, pcb_data, tap_config,
            max_search_radius=max_search_radius, via_size=via_size, via_drill=via_drill,
            verbose=verbose, fine_for_all=True, distant_trace_radius=distant_trace_radius,
            shared_via_maps=shared_via_maps, plane_oracle=plane_oracle,
            corridor_ghosts=corridor_ghosts,
            # This tap's own rips freed this corridor FOR the tap: their
            # ghosts must not repel it.
            ghost_exclude_ids=frozenset(ripped_ids_local),
            plane_tap=True)  # #1179
        if result.success:
            # Collision-checked restore on SUCCESS too (#329): give back every
            # ripped net whose copper does not conflict with the NEW tap
            # copper. Only genuinely conflicting nets stay ripped for the
            # route.py reconnect pass -- shipping every rip gambled N routed
            # nets on that pass (which the recorded chains often run with
            # --max-ripup 0): ottercast ended with 5 zero-copper nets when
            # only the true corridor nets actually conflicted.
            from plane_blocker_detection import _restored_piece_collides
            new_segs = list(result.segments or [])
            new_vias = [result.via] if result.via else []
            clr = result.clearance_used or tap_config.clearance
            for blocker, rsegs, rvias in ripped_local:
                keep_segs, keep_vias, dropped = [], [], 0
                for s in rsegs:
                    sd = {'start': (s.start_x, s.start_y),
                          'end': (s.end_x, s.end_y),
                          'width': s.width, 'layer': s.layer}
                    if _restored_piece_collides(sd, None, new_vias, new_segs,
                                                via_size, clr, config=tap_config,
                                                piece_net=blocker,
                                                plane_net=net_id):
                        dropped += 1
                    else:
                        keep_segs.append(s)
                for v in rvias:
                    vd = {'x': v.x, 'y': v.y, 'size': v.size}
                    if _restored_piece_collides(None, vd, new_vias, new_segs,
                                                via_size, clr, config=tap_config,
                                                piece_net=blocker,
                                                plane_net=net_id):
                        dropped += 1
                    else:
                        keep_vias.append(v)
                from pcb_modification import drop_orphan_restore_pieces
                dropped += drop_orphan_restore_pieces(
                    keep_segs, keep_vias, blocker, pcb_data)
                if not keep_segs and not keep_vias:
                    # Nothing restorable: honest full rip for the reconnect pass.
                    if blocker not in ripped_net_ids:
                        ripped_net_ids.append(blocker)
                    continue  # (#517 arm 2: ghost stays FULL, set at the rip)
                pcb_data.segments.extend(keep_segs)
                pcb_data.vias.extend(keep_vias)
                if shared_via_maps is not None and \
                        not (corridor_ghosts is not None
                             and corridor_ghosts.mode == 'hard'):
                    # (hard mode never removed the stamps at the rip)
                    shared_via_maps.note_net_restored(blocker)
                if dropped:
                    # Partial: the writer must strip the net's input copper and
                    # emit the kept pieces (board==file), and the reconnect
                    # pass closes the small gap instead of re-threading the
                    # whole net through congestion.
                    if partial_restores is not None:
                        partial_restores.append((blocker, keep_segs, keep_vias, dropped))
                        bn = pcb_data.nets[blocker].name if blocker in pcb_data.nets else blocker
                        print(f"(partial restore {bn}: -{dropped} piece(s))", end=" ", flush=True)
                        if corridor_ghosts is not None:
                            # Restored copper is its own obstacle; the ghost
                            # shrinks to the genuinely dropped legs (#517).
                            corridor_ghosts.set_net(
                                blocker,
                                [s for s in rsegs if s not in keep_segs],
                                [v for v in rvias if v not in keep_vias])
                    elif blocker not in ripped_net_ids:
                        # No partial channel (defensive): fall back to full rip.
                        pcb_data.segments = [x for x in pcb_data.segments if x not in keep_segs]
                        pcb_data.vias = [x for x in pcb_data.vias if x not in keep_vias]
                        ripped_net_ids.append(blocker)
                        # (#517 arm 2: ghost stays FULL)
                else:
                    _return_purged_copper(write_lists, purged.get(blocker),
                                          keep_segs, keep_vias)
                    if corridor_ghosts is not None:
                        # Fully restored: nothing vacated, nothing to reserve.
                        corridor_ghosts.drop_net(blocker)
            from route_trace import plane_capture as _plane_capture
            _plane_capture(pcb_data, 'plane-restore', net_id)  # restored non-conflicting pieces
            return result
        failure = result
    # FINAL FAILURE: restore every ripped net's copper (#329), but only the
    # pieces that do not collide with whatever is on the board NOW (#495/#496).
    # Reuses the shared rip-up/restore collision test (rip_up_reroute, #134)
    # rather than a private copy: a piece is refused exactly when foreign
    # copper moved into the corridor while this net was ripped.
    if ripped_local:
        from rip_up_reroute import _saved_route_collides
        from pcb_modification import drop_orphan_restore_pieces
        # All nets ripped in THIS transaction are "own": they coexisted on the
        # input board, so a sibling's copper is not a collision to refuse (and
        # siblings restored earlier in this loop must not fail the later ones).
        _own = [b for b, _s, _v in ripped_local]
        clr = tap_config.clearance
        n_restored = 0
        for blocker, rsegs, rvias in reversed(ripped_local):
            keep_segs = [s for s in rsegs
                         if not _saved_route_collides(
                             {'new_segments': [s], 'new_vias': []},
                             pcb_data, _own, clr, config=tap_config)]
            keep_vias = [v for v in rvias
                         if not _saved_route_collides(
                             {'new_segments': [], 'new_vias': [v]},
                             pcb_data, _own, clr, config=tap_config)]
            dropped = (len(rsegs) - len(keep_segs)) + (len(rvias) - len(keep_vias))
            dropped += drop_orphan_restore_pieces(
                keep_segs, keep_vias, blocker, pcb_data)
            if not keep_segs and not keep_vias:
                # Nothing restorable: honest full rip for the reconnect pass.
                if blocker not in ripped_net_ids:
                    ripped_net_ids.append(blocker)
                continue  # (#517 arm 2: ghost stays FULL, set at the rip)
            pcb_data.segments.extend(keep_segs)
            pcb_data.vias.extend(keep_vias)
            if shared_via_maps is not None and \
                    not (corridor_ghosts is not None
                         and corridor_ghosts.mode == 'hard'):
                # (hard mode never removed the stamps at the rip)
                shared_via_maps.note_net_restored(blocker)
            if corridor_ghosts is not None:
                # Ghost shrinks to what stayed off the board (empty = drop).
                corridor_ghosts.set_net(
                    blocker,
                    [s for s in rsegs if s not in keep_segs],
                    [v for v in rvias if v not in keep_vias])
            n_restored += 1
            if dropped:
                # Partial: the writer must strip the net's input copper and
                # emit the kept pieces (board==file); the reconnect pass closes
                # the gap. Mirrors the success path above.
                if partial_restores is not None:
                    partial_restores.append((blocker, keep_segs, keep_vias, dropped))
                    bn = pcb_data.nets[blocker].name if blocker in pcb_data.nets else blocker
                    print(f"(partial restore {bn}: -{dropped} piece(s))", end=" ", flush=True)
                elif blocker not in ripped_net_ids:
                    # No partial channel (defensive): fall back to full rip.
                    pcb_data.segments = [x for x in pcb_data.segments if x not in keep_segs]
                    pcb_data.vias = [x for x in pcb_data.vias if x not in keep_vias]
                    ripped_net_ids.append(blocker)
                    n_restored -= 1
                    if corridor_ghosts is not None:
                        # Back to a full rip: reserve the whole footprint again.
                        corridor_ghosts.set_net(blocker, rsegs, rvias)
            else:
                _return_purged_copper(write_lists, purged.get(blocker),
                                      keep_segs, keep_vias)
        print(f"(restored {n_restored}/{len(ripped_local)} ripped net(s))",
              end=" ", flush=True)
        from route_trace import plane_capture as _plane_capture
        _plane_capture(pcb_data, 'plane-restore')  # tap failed: non-conflicting copper back
    return None


def _report_unrouted_ripped_nets(pcb_data, ripped_net_ids):
    """Report the nets ripped to clear blocked pad repairs and left UNROUTED.

    repair_planes no longer re-routes ripped nets in-step (issue #141
    reverted -- its restore-on-failure put a failed net's original copper back on
    top of whatever had been routed through its freed corridor, shorting them). The
    ripped nets are stripped from the output and reconnected by a route.py pass run
    afterward, which handles rip-up/restore safely against the live obstacle map.
    """
    ripped_names = [pcb_data.nets[r].name for r in ripped_net_ids if r in pcb_data.nets]
    if not ripped_names:
        return
    print(f"\nNote: {len(ripped_names)} net(s) ripped to clear pad repairs were left "
          f"UNROUTED; reconnect them with route.py (matching signal width): "
          f"{', '.join(ripped_names)}")


def _pad_label(pads, ref, x, y):
    """The pad number(s) of `ref` at a graded point, or None.

    Pads whose copper centre IS the point first, every one of them: stacked
    pads (a multi-number thermal pad) share the copper, so the grade cannot
    tell them apart and the label names them all, `33/34`. Failing that, the
    pads whose copper box holds the point, so a point off the exact centre is
    still named rather than left `?`."""
    mine = [p for p in pads if p.component_ref == ref]
    hits = [p for p in mine
            if abs(p.global_x - x) < 1e-3 and abs(p.global_y - y) < 1e-3]
    if not hits:
        hits = [p for p in mine
                if abs(p.global_x - x) <= p.size_x / 2 + 1e-3
                and abs(p.global_y - y) <= p.size_y / 2 + 1e-3]
    nums = list(dict.fromkeys(str(p.pad_number) for p in hits))
    return '/'.join(nums) if nums else None


def grade_plane_completion(board_file: str, net_names) -> Dict:
    """The plane nets this run was asked to connect, graded on the board it
    SHIPS.

    Nothing graded that board before. The engine's "Pads still unconnected"
    line is a fill-MODEL reading taken before main()'s oracle reconnect lays
    more copper, and the JSON_SUMMARY said `status: ok` whatever was left:
    under `--escalation off` on watchy 6 pads stayed open, under
    `--escalation board` on kit-dev-coldfire 5 (U102/U301 GND), both confirmed
    by check_connected. This is the zone/fill-aware grade route.py's final
    re-grade uses (improvement_gate.grade_nets, #1069), reported in the same
    failure vocabulary (route_summary.regrade_record: failed_multipoint and
    the multipoint pad deficit, failed_single / open_single for a 2-pad net),
    with each open pad's number resolved, plus `unconnected_pads` as
    "REF.PAD (NET)". Report-only: it changes no copper.
    """
    from improvement_gate import grade_nets
    from route_summary import regrade_record
    pcb = parse_kicad_pcb(board_file)
    wanted = set(net_names or ())
    grades: Dict[str, Dict] = {}
    for nid, g in grade_nets(pcb, sorted(i for i, n in pcb.nets.items()
                                         if n.name in wanted)).items():
        pads = pcb.pads_by_net.get(nid) or []
        for fp in g['failed_pads']:
            label = _pad_label(pads, fp['component_ref'], fp['x'], fp['y'])
            if label is not None:
                fp['pad_number'] = label
        grades[pcb.nets[nid].name] = g
    rec = regrade_record([], grades, sorted(grades), board='file')
    out = {k: rec[k] for k in (
        'routed_single', 'failed_single', 'open_single', 'failed_multipoint',
        'multipoint_pads_total', 'multipoint_pads_connected', 'successful',
        'failed')}
    out['unconnected_pads'] = [
        f"{fp['component_ref']}.{fp['pad_number']} ({name})"
        for name in sorted(grades) if grades[name]['broken']
        for fp in grades[name]['failed_pads']]
    return out


def sense_branches_shipped(input_file: str, output_file: str) -> List[Dict]:
    """JSON_SUMMARY.sense_branches for a board this step wrote (#1279):
    route.py's entries (sense_branch.summary_entries) for every `sense:` group
    the INPUT declares, each protected one judged against the copper of
    `output_file` -- this step's region joins, pad taps, cleanup and oracle
    links -- so a branch they tapped carries `tapped_by_run` (and a printed
    WARNING). [] without a declaration, and then nothing is parsed."""
    from sense_branch import sense_groups_from_text, summary_entries
    with open(input_file, encoding='utf-8') as f:
        if not sense_groups_from_text(f.read()):
            return []
    shipped = parse_kicad_pcb(output_file)
    # The input's verdict, on the shipped copper (same file, same net table).
    shipped.sense_branches = parse_kicad_pcb(input_file).sense_branches
    return summary_entries(shipped)


def extract_zone_properties(pcb_data) -> Dict[Tuple[str, str], Dict]:
    """Per-zone (clearance, min_thickness) keyed by (net_name, layer).

    Reads ``pcb_data.zones`` -- the parser already parses these fields. This used
    to re-implement zone parsing as a regex over the FILE, which had two
    independent problems (#493 follow-up):

    1. It was DEAD on every modern board. The pattern required
       ``(zone\n (net <int>)`` and then looked up ``(net_name "...")``, but
       KiCad 10 collapsed both into a single quoted ``(net "/GND")``. Every one
       of the 406 corpus boards is the new format, so it returned {} for all 185
       of them that carry zones (2651 zone stanzas, none matched). The caller
       then fell back to the single ``zone_clearance`` for every zone, so the
       fill model -- which decides what the pour already connects, and therefore
       every repair decision -- ran on the wrong inset wherever a zone's real
       clearance differed (measured on real boards: 0.2, 0.25, 0.508mm).
       Self-generated chains mostly got away with it because route_planes.py
       writes zones at the same clearance the repair falls back to; boards with
       PRE-EXISTING pours (the GUI's normal case) did not.
    2. It read ``input_file``. The GUI passes the live board's path, whose
       on-disk content is whatever was last saved -- for a plan run, the
       untouched input board.

    Both go away by reading the already-parsed board. A zone whose clearance is
    0/None is "not specified" in KiCad (use the net class), so it is omitted and
    the caller's fallback applies. Where several zones share a (net, layer), the
    LARGEST clearance wins -- the conservative fill estimate.
    """
    props: Dict[Tuple[str, str], Dict] = {}
    for z in (getattr(pcb_data, 'zones', None) or []):
        if not z.net_name or not z.layer:
            continue
        clr = getattr(z, 'clearance', None)
        if not clr or clr <= 0:
            continue  # unspecified -> caller falls back to zone_clearance
        mt = getattr(z, 'min_thickness', None) or 0.1
        key = (z.net_name, z.layer)
        prev = props.get(key)
        if prev is None or clr > prev['clearance']:
            props[key] = {'clearance': clr, 'min_thickness': mt}
    return props


def auto_detect_zones(
    input_file: str,
    filter_nets: Optional[List[str]] = None,
    filter_layers: Optional[List[str]] = None
) -> List[Tuple[str, str]]:
    """
    Auto-detect zone net/layer pairs from the PCB file.

    Args:
        input_file: Path to KiCad PCB file
        filter_nets: If provided, only include these nets
        filter_layers: If provided, only include these layers

    Returns:
        List of (net_name, layer) tuples for zones to process
    """
    zones = extract_zones(input_file)

    if not zones:
        return []

    # Build list of (net_name, layer) pairs
    zone_pairs: List[Tuple[str, str]] = []
    seen = set()

    for zone in zones:
        # Apply filters
        if filter_nets and zone.net_name not in filter_nets:
            continue
        if filter_layers and zone.layer not in filter_layers:
            continue

        key = (zone.net_name, zone.layer)
        if key not in seen:
            seen.add(key)
            zone_pairs.append(key)

    return zone_pairs




import contextlib as _rp_ctx_m
import functools as _rp_ft_m
import threading as _rp_thr_m

_RP_PIN_SCOPE_TLS = _rp_thr_m.local()


def _rp_enter_invocation_pin(cm):
    _stacks = getattr(_RP_PIN_SCOPE_TLS, 'stacks', None)
    if _stacks:
        return _stacks[-1].enter_context(cm)
    return None


def _with_invocation_pin_scope(fn):
    """Ensure one ExitStack per `repair_planes` invocation so a single outer
    `pin_project_snapshot` captures live_records_provider ONCE across
    compatibility check, config, obstacle map, anchoring, and publication
    (Codex P67-H1)."""
    @_rp_ft_m.wraps(fn)
    def _wrapped(*args, **kwargs):
        _stacks = getattr(_RP_PIN_SCOPE_TLS, 'stacks', None)
        if _stacks is None:
            _stacks = []
            _RP_PIN_SCOPE_TLS.stacks = _stacks
        _LAST_ANCH_TLS.value = None
        _es = _rp_ctx_m.ExitStack()
        _stacks.append(_es)
        try:
            return fn(*args, **kwargs)
        finally:
            try:
                _es.close()
            finally:
                if _stacks and _stacks[-1] is _es:
                    _stacks.pop()
    return _wrapped


@_with_invocation_pin_scope
def repair_planes(
    input_file: str,
    output_file: str,
    net_names: List[str],
    plane_layers: List[str],
    track_width: float = defaults.TRACK_WIDTH,
    clearance: float = defaults.CLEARANCE,
    zone_clearance: float = defaults.PLANE_ZONE_CLEARANCE,
    grid_step: float = defaults.GRID_STEP,
    analysis_grid_step: float = defaults.REPAIR_ANALYSIS_GRID_STEP,
    ripup_blocker_select: str = defaults.RIPUP_BLOCKER_SELECT,
    max_track_width: float = defaults.REPAIR_MAX_TRACK_WIDTH,
    min_track_width: float = defaults.REPAIR_MIN_TRACK_WIDTH,
    track_via_clearance: float = defaults.PLANE_TRACK_VIA_CLEARANCE,
    hole_to_hole_clearance: float = defaults.HOLE_TO_HOLE_CLEARANCE,
    board_edge_clearance: float = defaults.PLANE_EDGE_CLEARANCE,
    via_size: float = defaults.VIA_SIZE,
    via_drill: float = defaults.VIA_DRILL,
    max_iterations: int = defaults.MAX_ITERATIONS,
    verbose: bool = False,
    dry_run: bool = False,
    debug_lines: bool = False,
    routing_layers: Optional[List[str]] = None,
    pcb_data: Optional[PCBData] = None,
    return_results: bool = False,
    repair_pads: bool = True,
    max_search_radius: float = defaults.PLANE_MAX_SEARCH_RADIUS,
    rip_blocker_nets: bool = False,
    max_rip_nets: int = 3,
    reroute_ripped_nets: bool = False,
    power_nets: Optional[List[str]] = None,
    power_nets_widths: Optional[List[float]] = None,
    layer_costs: Optional[List[float]] = None,
    no_bga_zone: bool = False,
    progress_callback=None,
    cancel_check=None,
    net_clearances: Optional[dict] = None,
    layer_clearances: Optional[dict] = None,
    clamp_netclasses: bool = True,
    clearance_ceiling: Optional[float] = None,
    add_teardrops: bool = False,
    # #581: > 0 keeps every repair via off same-net pads at this edge-to-edge
    # clearance. None (default) auto-reads the persisted .kicad_pro record;
    # explicit values win (the #562 finalize forwards its resolved value).
    same_net_pad_clearance: Optional[float] = None,
    # #1135: the .kicad_dru track-to-track rules ({obstacle_net_id: mm}).
    # None (default) auto-reads the board's own; an explicit map wins -- the
    # #562 finalize forwards its run's, as it does layer_clearances, because
    # the output's .kicad_dru sibling does not exist yet mid-run.
    track_clearances: Optional[dict] = None,
    track_clearances_from_dru: Optional[bool] = None,
    track_partner_clearances: Optional[dict] = None,
    # The route step's own search / soft-cost / keepout / keep-away knobs
    # ({batch_route kwarg: value}), forwarded into the nested batch_route
    # sub-runs that reconnect rip casualties and join regions, under each
    # sub-run's own explicit settings. The #562 finalize passes its run's;
    # None (the standalone CLI) = batch_route's defaults.
    route_knobs: Optional[dict] = None,
    sizing_config=None,
    inherited_maps_from_sizing_config: bool = False,
    strict_sizes: bool = False,
    preserve_board_mins: bool = False,
) -> Tuple[int, int]:
    """
    Route between disconnected regions in power plane zones.

    Args:
        input_file: Path to input KiCad PCB file
        output_file: Path to output KiCad PCB file
        net_names: List of net names to process (e.g., ['GND', '+3.3V'])
        plane_layers: List of layers for each net (e.g., ['B.Cu', 'In1.Cu'])
        track_width: Default track width for routing config (mm)
        clearance: Clearance between traces (mm)
        zone_clearance: Zone fill clearance around obstacles (mm)
        grid_step: Routing grid step (mm)
        max_track_width: Maximum track width for region connections (mm)
        min_track_width: Minimum track width for region connections (mm)
        track_via_clearance: Clearance from tracks to other nets' vias (mm)
        hole_to_hole_clearance: Minimum clearance between drill holes (mm)
        board_edge_clearance: Clearance from board edge (mm)
        via_size: Via outer diameter for config (mm)
        via_drill: Via drill diameter for config (mm)
        max_iterations: Maximum A* iterations per route attempt
        verbose: Print detailed debug info
        dry_run: Analyze without writing output
        routing_layers: List of layers that can be used for routing (if None, auto-detect from PCB)
        repair_pads: If True (default), also repair pad-level plane connection
            failures (issue #99): pads of the plane net with no via/segment of
            the net within reach and not directly on a zone layer get a tap
            retry with route_planes' parameter escalation (default params,
            then scoped fine params for fine-pitch pads).
        max_search_radius: Max radius to search for a via position during pad
            repair (mm).
        progress_callback: Optional callable(current, total, label) invoked at
            phase milestones (pad repair k/N, region discovery, per-region
            connects, cleanup, ripped-net reconnect), mirroring batch_route's
            callback (issue #364). (0, 0, label) marks an indeterminate phase.
            Called from whatever thread runs the engine; GUI callers must
            marshal to the UI thread themselves.

    Returns:
        Tuple of (total_routes_added, total_regions_connected)
    """
    # zone_clearance=None means "follow the routed clearance": the GUI planes
    # tab's zone-clearance "auto" checkbox (ON by default) passes None, as does
    # any caller that leaves it unset. create_plane resolves this (via
    # _resolve_zone_clearance); the repair path did NOT, so None threaded down
    # into find_disconnected_zone_regions' layer_clearance and detonated
    # pad_rect_halfspan as `float + None` on the first foreign pad/segment/via
    # (issue #475). Resolve it here in the shared engine so BOTH fronts get it;
    # the CLI passes a real default (never None), so this is a no-op there.
    if zone_clearance is None:
        zone_clearance = clearance if clearance is not None else defaults.PLANE_ZONE_CLEARANCE
    _set_last_net_clearances_by_name({})   # #1137 & P70-M1: invocation-local
    _set_last_unanchored_zone_anchor(None)
    repair_planes._last_write_meta = None
    from route import _dump_engine_config
    _dump_engine_config('repair_planes', dict(locals()))
    import hashlib as _rp_hl
    _live_pcb_passed = (pcb_data is not None)
    _rp_src_pcb_bytes = None
    _rp_src_pcb_digest = None
    _rp_src_pcb_mismatch = False
    _rp_disk_pcb_cmp = None
    _rp_in_phys_cmp = ''
    _rp_local_anch = None
    _rp_staged_narrowing = []
    # Codex P49-H5 & P49-M2: capture initial output alias identity, resolved
    # physical destination, AND destination PCB existence/stat BEFORE parsing
    # `input_file` so mid-parse destination creation or mid-run symlink
    # retargeting is ALWAYS caught and NEVER overwrites a competing PCB!
    _reset_last_publish_cleanup_warnings()
    _rp_will_publish_top = bool(output_file and not dry_run and not return_results)
    _rp_init_out_abs = os.path.abspath(output_file) if output_file else ''
    _rp_init_out_islink = bool(output_file and os.path.islink(output_file))
    # Codex P50-H3 & P51-H5: ALWAYS resolve entire output path including parent
    # directory symlinks AND capture BOTH alias parent AND physical target parent identities!
    _rp_init_out_phys = os.path.realpath(output_file) if output_file else ''
    _rp_init_out_parent_phys = os.path.realpath(os.path.dirname(_rp_init_out_abs) or '.') if _rp_init_out_abs else ''
    _rp_init_out_parent_id = None
    _rp_init_tparent_phys = os.path.realpath(os.path.dirname(_rp_init_out_phys) or '.') if _rp_init_out_phys else ''
    _rp_init_tparent_id = None
    if _rp_will_publish_top and _rp_init_out_parent_phys:
        try:
            _stp = os.stat(_rp_init_out_parent_phys)
            _rp_init_out_parent_id = (_stp.st_dev, _stp.st_ino)
        except OSError:
            _rp_src_pcb_mismatch = True
    if _rp_will_publish_top and _rp_init_tparent_phys:
        try:
            _sttp = os.stat(_rp_init_tparent_phys)
            _rp_init_tparent_id = (_sttp.st_dev, _sttp.st_ino)
        except OSError:
            _rp_src_pcb_mismatch = True
    _rp_init_out_link_target = None
    if _rp_init_out_islink:
        try:
            _rp_init_out_link_target = os.readlink(output_file)
        except OSError:
            if _rp_will_publish_top:
                _rp_src_pcb_mismatch = True
    _rp_init_in_phys = os.path.realpath(input_file) if input_file else ''
    _rp_init_dst_pcb_st = None
    _rp_init_dst_pcb_mode = None
    _rp_init_dst_pcb_bytes = None
    _rp_init_dst_pcb_digest = None
    _rp_init_dst_pcb_tracked = False
    if _rp_will_publish_top and _rp_init_out_phys:
        import hashlib as _rp_hl_idst
        import stat as _rp_st_m
        from kicad_dru import _stat_sibling_strict as _rp_stat_init_dst
        _st_idst, _err_idst = _rp_stat_init_dst(_rp_init_out_phys)
        if _err_idst:
            _rp_src_pcb_mismatch = True
        else:
            _rp_init_dst_pcb_st = _st_idst
            _rp_init_dst_pcb_tracked = True
            if _st_idst is not None:
                _idst_fd = None
                try:
                    _idst_fd = os.open(_rp_init_out_phys, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
                    _idst_fs = os.fstat(_idst_fd)
                    if not _rp_st_m.S_ISREG(_idst_fs.st_mode):
                        _rp_src_pcb_mismatch = True
                    else:
                        _rp_init_dst_pcb_mode = _rp_st_m.S_IMODE(_idst_fs.st_mode)
                        with os.fdopen(_idst_fd, 'rb') as _idst_fh:
                            _idst_fd = None
                            _rp_init_dst_pcb_bytes = _idst_fh.read()
                        _rp_init_dst_pcb_digest = _rp_hl_idst.sha256(_rp_init_dst_pcb_bytes).hexdigest()
                        _st_idst2, _err_idst2 = _rp_stat_init_dst(_rp_init_out_phys)
                        if _err_idst2 or _st_idst2 != _st_idst:
                            _rp_src_pcb_mismatch = True
                except OSError:
                    _rp_src_pcb_mismatch = True
                finally:
                    if _idst_fd is not None:
                        try:
                            os.close(_idst_fd)
                        except OSError:
                            pass
    _rp_alias_check = (
        (_rp_init_out_abs, _rp_init_out_islink, _rp_init_out_phys, _rp_init_out_link_target,
         _rp_init_out_parent_phys, _rp_init_out_parent_id,
         _rp_init_tparent_phys, _rp_init_tparent_id)
        if _rp_will_publish_top and _rp_init_out_abs else None
    )
    if pcb_data is None:
        print(f"Loading PCB from {input_file}...")
        _rk_ko_lyr = (route_knobs.get('keepout_layer')
                      if isinstance(route_knobs, dict) and route_knobs.get('keepout_layer')
                      else None)
        pcb_data = (parse_kicad_pcb(input_file, keepout_layer=_rk_ko_lyr)
                    if _rk_ko_lyr else parse_kicad_pcb(input_file))
        # #1279: the board's `sense:<REF>.<PAD>` groups -- protected, or why
        # not. Only when this engine parsed the board: a caller handing it
        # pcb_data (route.py's in-run finalize) has reported them already.
        from sense_branch import report as _sense_report
        _sense_report(pcb_data)
        _rp_src_pcb_bytes = getattr(pcb_data, '_wave86_raw_bytes', None)
        _rp_src_pcb_digest = getattr(pcb_data, '_wave86_raw_digest', None)
        if _rp_src_pcb_bytes is None and input_file:
            try:
                _in_phys = os.path.realpath(input_file) if os.path.islink(input_file) else input_file
                with open(_in_phys, 'rb') as _rf_in:
                    _rp_src_pcb_bytes = _rf_in.read()
                _rp_src_pcb_digest = _rp_hl.sha256(_rp_src_pcb_bytes).hexdigest()
            except OSError:
                _rp_src_pcb_mismatch = True
    elif input_file:
        _rp_will_publish = bool(output_file and not dry_run and not return_results)
        try:
            _in_phys = os.path.realpath(input_file) if os.path.islink(input_file) else input_file
            with open(_in_phys, 'rb') as _rf_in:
                _rp_src_pcb_bytes = _rf_in.read()
            _rp_src_pcb_digest = _rp_hl.sha256(_rp_src_pcb_bytes).hexdigest()
            _live_dig = getattr(pcb_data, '_wave86_raw_digest', None)
            _live_sp = getattr(pcb_data, 'source_path', '') or ''
            _pub_meta = getattr(pcb_data, '_wave86_published_meta', None)
            _pub_dig = getattr(pcb_data, '_wave86_published_digest', None)
            _pub_sp = getattr(pcb_data, '_wave86_published_path', '') or ''
            _in_abs = os.path.abspath(input_file)
            _out_abs_chk = os.path.abspath(output_file) if output_file else ''
            _in_real = os.path.realpath(_in_phys)
            if isinstance(_pub_meta, dict) and _pub_meta.get('capture_failed'):
                # Codex P85-H4: fail closed whenever upstream publication metadata capture failed!
                _rp_src_pcb_mismatch = True
            elif isinstance(_pub_meta, dict) and _pub_meta.get('alias_abs') in (_in_abs, _out_abs_chk):
                # Codex P84-H1 & P84-M1: enforce COMPLETE output alias/symlink/parent/inode/digest
                # invariance across main-route -> plane-finalize so retargeting a symlink to a
                # byte-identical replacement PCB or tampering post-write ALWAYS fails closed!
                try:
                    _cur_islink = os.path.islink(input_file)
                    _cur_link_t = os.readlink(input_file) if _cur_islink else None
                    _cur_ap_st = os.stat(os.path.realpath(os.path.dirname(_in_abs) or '.'))
                    _cur_tp_st = os.stat(os.path.realpath(os.path.dirname(_in_real) or '.'))
                    _cur_dst_st = os.stat(_in_real)
                    if (_cur_islink != _pub_meta.get('islink')
                            or _cur_link_t != _pub_meta.get('link_target')
                            or _in_real != _pub_meta.get('phys')
                            or (_cur_ap_st.st_dev, _cur_ap_st.st_ino) != _pub_meta.get('alias_parent_id')
                            or (_cur_tp_st.st_dev, _cur_tp_st.st_ino) != _pub_meta.get('target_parent_id')
                            or (_pub_meta.get('dev_ino') is not None
                                and (_cur_dst_st.st_dev, _cur_dst_st.st_ino) != _pub_meta.get('dev_ino'))
                            or _rp_src_pcb_digest != _pub_meta.get('digest')):
                        _rp_src_pcb_mismatch = True
                except OSError:
                    _rp_src_pcb_mismatch = True
            elif isinstance(_pub_meta, dict) and _pub_meta.get('phys') and _in_real == _pub_meta.get('phys'):
                # Codex P86-M1: alternate symlink/alias resolving to the SAME published
                # physical PCB MUST still enforce recorded target_parent_id, dev_ino, and digest!
                try:
                    _cur_tp_st2 = os.stat(os.path.realpath(os.path.dirname(_in_real) or '.'))
                    _cur_dst_st2 = os.stat(_in_real)
                    if ((_pub_meta.get('target_parent_id') is not None
                         and (_cur_tp_st2.st_dev, _cur_tp_st2.st_ino) != _pub_meta.get('target_parent_id'))
                            or (_pub_meta.get('dev_ino') is not None
                                and (_cur_dst_st2.st_dev, _cur_dst_st2.st_ino) != _pub_meta.get('dev_ino'))
                            or _rp_src_pcb_digest != _pub_meta.get('digest')):
                        _rp_src_pcb_mismatch = True
                except OSError:
                    _rp_src_pcb_mismatch = True
            elif _pub_dig is not None and _pub_sp and os.path.realpath(_pub_sp) == _in_real:
                if _pub_dig != _rp_src_pcb_digest:
                    _rp_src_pcb_mismatch = True
            elif (_live_dig is not None and _live_sp
                    and os.path.realpath(_live_sp) == _in_real
                    and _live_dig != _rp_src_pcb_digest):
                _rp_src_pcb_mismatch = True
            # Codex P47-H2, P48-H1..H2, P49-H1..H4: complete recursive dataclass
            # structural equivalence between live `pcb_data` and `_disk_pcb`!
            # Automatically compares EVERY parser field (all Pad fields, separate
            # pads_by_net vs footprints, all keepout permission keys, Zone holes /
            # priority / island_removal_mode / connect_pads, paste_apertures,
            # BoardInfo, nets, groups, etc.) with ZERO hand-maintained field drift.
            if _rp_will_publish and not _rp_src_pcb_mismatch:
                import dataclasses as _rp_dc
                import math as _rp_m
                from collections import Counter as _rp_Counter
                # Codex P50-M2: parse comparison baseline with the EXACT same
                # (guide_layer, keepout_layer) options used to parse `pcb_data`!
                _po_g, _po_k = getattr(pcb_data, '_wave86_parse_opts', (None, None))
                if not _po_k and isinstance(route_knobs, dict) and route_knobs.get('keepout_layer'):
                    _po_k = route_knobs.get('keepout_layer')
                _pk_cmp_kw = {}
                if _po_g:
                    _pk_cmp_kw['guide_layer'] = _po_g
                if _po_k:
                    _pk_cmp_kw['keepout_layer'] = _po_k
                _disk_pcb = parse_kicad_pcb(_in_phys, **_pk_cmp_kw)
                _rp_disk_pcb_cmp = _disk_pcb
                _rp_in_phys_cmp = _in_phys
                # Codex P50-H1: REQUIRE the independently parsed baseline's raw
                # digest to equal the exact initial captured `_rp_src_pcb_digest`!
                _disk_dig = getattr(_disk_pcb, '_wave86_raw_digest', None)
                if _disk_dig is None or _disk_dig != _rp_src_pcb_digest:
                    _rp_src_pcb_mismatch = True
                _SKIP_PCB_TOP = frozenset({
                    'source_path', 'exact_fill_provider',
                    'live_rules_provider', 'live_records_provider',
                })
                _KEEPOUT_CACHE_KEYS = frozenset({'_rust_poly_cache', '_bbox_cache'})
                _STRICT_INT_FIELDS = frozenset({
                    'net_id', 'priority', 'island_removal_mode', 'id', 'index',
                    'layer_id', 'copper_layers',
                })
                _STRICT_INT_KEY_MAPS = frozenset({'nets', 'net_id_to_name', 'pads_by_net', 'layers'})
                def _canon_val(_v, _seen=None, _strict_int=False, _in_keepout=False, _strict_dict_keys=False):
                    if _v is None or isinstance(_v, (str, bytes)):
                        return _v
                    if isinstance(_v, bool):
                        return ('__bool__', _v)
                    if isinstance(_v, int):
                        if _strict_int:
                            return ('__int__', _v)
                        # Codex P51-M2: normalize geometry int and float identically in nm units!
                        return ('__num__', _v * 1_000_000)
                    if isinstance(_v, float):
                        if _strict_int:
                            return ('__bad_float_in_int__', repr(_v))
                        if _rp_m.isnan(_v):
                            return ('__nan__',)
                        if _rp_m.isinf(_v):
                            return ('__inf__', _v > 0)
                        # Codex P50-H2, P51-M2 & P52-L2: KiCad nanometre integer units
                        # using KiROUND half-away-from-zero semantics!
                        _scaled = _v * 1_000_000
                        if not _rp_m.isfinite(_scaled):
                            return ('__bigfloat__', repr(_v))
                        _ki_nm = (
                            int(_rp_m.floor(_scaled + 0.5))
                            if _scaled >= 0.0
                            else -int(_rp_m.floor(-_scaled + 0.5))
                        )
                        return ('__num__', _ki_nm)
                    if isinstance(_v, (list, tuple)):
                        return tuple(_canon_val(_x, _seen, _strict_int=_strict_int, _in_keepout=_in_keepout) for _x in _v)
                    if isinstance(_v, (set, frozenset)):
                        return ('__set__', tuple(sorted(
                            (repr(_c), _c)
                            for _c in (_canon_val(_x, _seen, _strict_int=_strict_int, _in_keepout=_in_keepout) for _x in _v)
                        )))
                    if isinstance(_v, dict):
                        # Codex P51-H1: NEVER drop user-defined underscore-prefixed keys
                        # (e.g., KiCad groups `_HV`, `_isolation`). ONLY drop explicit
                        # runtime cache keys inside keepout dicts!
                        return ('__dict__', tuple(sorted(
                            (repr(_ck), _ck, _canon_val(_cv, _seen, _in_keepout=_in_keepout))
                            for _k, _cv in _v.items()
                            if not (_in_keepout and isinstance(_k, str) and _k in _KEEPOUT_CACHE_KEYS)
                            for _ck in (_canon_val(_k, _seen, _strict_int=_strict_dict_keys),)
                        )))
                    if _rp_dc.is_dataclass(_v) and not isinstance(_v, type):
                        _oid = id(_v)
                        if _seen is None:
                            _seen = set()
                        if _oid in _seen:
                            return ('__cycle__', type(_v).__name__)
                        _seen.add(_oid)
                        try:
                            _tn = type(_v).__name__
                            if _tn == 'Segment':
                                _p1 = (_canon_val(_v.start_x), _canon_val(_v.start_y))
                                _p2 = (_canon_val(_v.end_x), _canon_val(_v.end_y))
                                if _p2 < _p1:
                                    _p1, _p2 = _p2, _p1
                                _items = [('__ep__', (_p1, _p2))]
                                for _f in _rp_dc.fields(_v):
                                    if _f.name in ('start_x', 'start_y', 'end_x', 'end_y', 'start_x_str', 'start_y_str', 'end_x_str', 'end_y_str', 'uuid'):
                                        continue
                                    _items.append((_f.name, _canon_val(getattr(_v, _f.name), _seen, _strict_int=(_f.name in _STRICT_INT_FIELDS))))
                                return ('Segment', tuple(_items))
                            if _tn == 'Via':
                                return ('Via', tuple(
                                    (_f.name, _canon_val(getattr(_v, _f.name), _seen, _strict_int=(_f.name in _STRICT_INT_FIELDS)))
                                    for _f in _rp_dc.fields(_v)
                                    if _f.name not in ('uuid', 'x_str', 'y_str')
                                ))
                            _dc_items = [
                                (_f.name, _canon_val(getattr(_v, _f.name), _seen, _strict_int=(_f.name in _STRICT_INT_FIELDS), _in_keepout=(_in_keepout or (_tn == 'BoardInfo' and _f.name == 'keepouts')), _strict_dict_keys=(_f.name in _STRICT_INT_KEY_MAPS)))
                                for _f in _rp_dc.fields(_v)
                            ]
                            if _tn == 'Pad':
                                _dc_items.append(('_layer_specs', _canon_val(getattr(_v, '_layer_specs', None), _seen)))
                                _dc_items.append(('_layer_sizes', _canon_val(getattr(_v, '_layer_sizes', None), _seen)))
                                _dc_items.append(('_layer_polygons', _canon_val(getattr(_v, '_layer_polygons', None), _seen)))
                            return (_tn, tuple(_dc_items))
                        finally:
                            _seen.discard(_oid)
                    # Codex P50-M1: canonicalize SenseBranch via branch_signature()
                    # instead of repr() (which embeds object memory addresses)!
                    if type(_v).__name__ == 'SenseBranch':
                        from sense_branch import branch_signature as _sb_sig
                        return ('SenseBranch', _canon_val(_sb_sig(_v), _seen))
                    return repr(_v)
                def _pcb_full_sig(_pd):
                    _out_f = {}
                    for _f in _rp_dc.fields(_pd):
                        if _f.name in _SKIP_PCB_TOP:
                            continue
                        _fv = getattr(_pd, _f.name)
                        if _f.name in ('segments', 'vias'):
                            _out_f[_f.name] = _rp_Counter(_canon_val(_x) for _x in (_fv or ()))
                        else:
                            _out_f[_f.name] = _canon_val(
                                _fv,
                                _strict_int=(_f.name in _STRICT_INT_FIELDS),
                                _in_keepout=(_f.name == 'keepout_zones'),
                                _strict_dict_keys=(_f.name in _STRICT_INT_KEY_MAPS),
                            )
                    return _out_f
                if not _rp_src_pcb_mismatch and _pcb_full_sig(_disk_pcb) != _pcb_full_sig(pcb_data):
                    _rp_src_pcb_mismatch = True

        except Exception:
            # Codex P47-H3: never swallow initial PCB read failure on a publishing run!
            if _rp_will_publish:
                _rp_src_pcb_mismatch = True

    # Codex P33-M2, P34-M1..M4, P35-H1, P35-H2, P35-M1..M3: validate ALL kwargs,
    # ALL clearance/sizing maps, inherited `sizing_config` state, duplicate named
    # nets, rule rebinding, AND `layer_costs_count_error` BEFORE keepout attachment,
    # copper canonicalization, mark_input_copper, trace init, or ANY output write!
    def _rp_check_out_siblings(_snap_chk):
        if not (output_file and not dry_run and not return_results
                and isinstance(_snap_chk, dict)):
            return True
        # Codex P49-H5: verify output symlink/path has NOT been retargeted mid-run!
        if not _verify_alias_unchanged(_rp_alias_check):
            return False
        _out_abs_chk = _rp_init_out_abs
        _p_out_chk = _rp_init_out_phys
        _p_in_chk = _rp_init_in_phys
        # Codex P48-H4: check BOTH alias-local AND canonical output stems!
        _stems_to_check = []
        if not _p_in_chk or _p_out_chk != _p_in_chk:
            _stems_to_check.append(os.path.splitext(_p_out_chk)[0])
        if _out_abs_chk != _p_out_chk:
            _al_stem = os.path.splitext(_out_abs_chk)[0]
            if _al_stem not in _stems_to_check:
                _stems_to_check.append(_al_stem)
        if not _stems_to_check:
            return True
        from kicad_dru import _stat_sibling_strict as _rp_stat_out
        for _out_stem_e in _stems_to_check:
            for _out_ext_e, _snap_bk in (('.kicad_pro', 'pro_raw_bytes'), ('.kicad_dru', 'dru_raw_bytes')):
                _out_sib_p = _out_stem_e + _out_ext_e
                _st_o, _err_o = _rp_stat_out(_out_sib_p)
                if _err_o:
                    return False
                if _st_o is not None:
                    try:
                        with open(_out_sib_p, 'rb') as _of_e:
                            _out_sib_b = _of_e.read()
                    except OSError:
                        return False
                    if _out_sib_b != _snap_chk.get(_snap_bk):
                        return False
        return True

    def _rp_validate_early():
        import math as _m_rpv
        from kicad_dru import (
            _parse_lc_map_safe as _rp_parse_lc_safe,
            _parse_nc_map_safe as _rp_parse_nc_safe,
            _parse_tc_map_safe as _rp_parse_tc_safe,
            _parse_tp_map_safe as _rp_parse_tp_safe,
            resolve_layer_clearance_state as _rp_res_lc_e,
            resolve_track_clearance_state as _rp_res_tc_e,
            validate_sizing_maps_safe as _rp_val_sz_e,
        )
        _bcu_early = list(
            getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
            or ('F.Cu', 'B.Cu')
        )
        _bcu_set_early = set(_bcu_early)
        _dn_seen = set()
        for _dn_o in (getattr(pcb_data, 'nets', None) or {}).values():
            _dnm = getattr(_dn_o, 'name', None)
            if _dnm:
                if _dnm in _dn_seen:
                    return True, None, None, None, None, None, None, None, None, None
                _dn_seen.add(_dnm)

        if routing_layers is not None:
            if not isinstance(routing_layers, (list, tuple)):
                return True, None, None, None, None, None, None, None, None, None
            if routing_layers:
                if any(not isinstance(_l, str) or _l not in _bcu_set_early for _l in routing_layers):
                    return True, None, None, None, None, None, None, None, None, None
                if len(set(routing_layers)) != len(routing_layers):
                    return True, None, None, None, None, None, None, None, None, None
        if layer_costs is not None:
            if not isinstance(layer_costs, (list, tuple)):
                return True, None, None, None, None, None, None, None, None, None
            for _lc_v in layer_costs:
                if isinstance(_lc_v, bool):
                    return True, None, None, None, None, None, None, None, None, None
                try:
                    _f_lc = float(_lc_v)
                except (TypeError, ValueError, OverflowError):
                    return True, None, None, None, None, None, None, None, None, None
                if not _m_rpv.isfinite(_f_lc):
                    return True, None, None, None, None, None, None, None, None, None
        # Codex P52-H4: validate scalar clearance/track/via/drill/hole/edge bounds
        # BEFORE any mutation or publication so invalid CLI/engine configs NEVER
        # write output before aborting!
        def _chk_scalar(_sv, _allow_zero: bool, _allow_none: bool = False):
            if _sv is None:
                return None if _allow_none else False
            # Codex P53-M2: strictly require numeric int/float (reject str/bool!)
            if isinstance(_sv, bool) or not isinstance(_sv, (int, float)):
                return False
            try:
                _fv = float(_sv)
            except (TypeError, ValueError, OverflowError):
                return False
            if not _m_rpv.isfinite(_fv):
                return False
            if _allow_zero:
                return _fv if _fv >= 0.0 else False
            return _fv if _fv > 0.0 else False
        _v_clr = _chk_scalar(clearance, True)
        _v_tw = _chk_scalar(track_width, False)
        _v_mtw = _chk_scalar(min_track_width, False, _allow_none=True)
        _v_vs = _chk_scalar(via_size, False)
        _v_vd = _chk_scalar(via_drill, False)
        _v_h2h = _chk_scalar(hole_to_hole_clearance, True)
        _v_bec = _chk_scalar(board_edge_clearance, True, _allow_none=True)
        if (_v_clr is False or _v_tw is False or _v_mtw is False
                or _v_vs is False or _v_vd is False or _v_h2h is False or _v_bec is False):
            return True, None, None, None, None, None, None, None, None, None
        if _v_vd >= _v_vs:
            return True, None, None, None, None, None, None, None, None, None
        # Codex P53-M3: validate same_net_pad_clearance early (None, -1.0 unset, or finite >= 0.0)
        if same_net_pad_clearance is not None:
            if isinstance(same_net_pad_clearance, bool) or not isinstance(same_net_pad_clearance, (int, float)):
                return True, None, None, None, None, None, None, None, None, None
            try:
                _v_snpc = float(same_net_pad_clearance)
            except (TypeError, ValueError, OverflowError):
                return True, None, None, None, None, None, None, None, None, None
            if not _m_rpv.isfinite(_v_snpc):
                return True, None, None, None, None, None, None, None, None, None
            if _v_snpc < 0.0 and abs(_v_snpc + 1.0) > 1e-9:
                return True, None, None, None, None, None, None, None, None, None
        if clearance_ceiling is not None:
            if isinstance(clearance_ceiling, bool):
                return True, None, None, None, None, None, None, None, None, None
            try:
                _f_cc = float(clearance_ceiling)
            except (TypeError, ValueError, OverflowError):
                return True, None, None, None, None, None, None, None, None, None
            if not _m_rpv.isfinite(_f_cc) or _f_cc < 0.0:
                return True, None, None, None, None, None, None, None, None, None
        _norm_nc = None
        if net_clearances is not None:
            _nc_clean, _nc_inv = _rp_parse_nc_safe(net_clearances)
            if _nc_inv:
                return True, None, None, None, None, None, None, None, None, None
            _norm_nc = _nc_clean
        if layer_clearances is not None:
            _, _lc_k_inv = _rp_parse_lc_safe(layer_clearances)
            if _lc_k_inv:
                return True, None, None, None, None, None, None, None, None, None
        if track_clearances is not None:
            _, _tc_k_inv = _rp_parse_tc_safe(track_clearances)
            if _tc_k_inv:
                return True, None, None, None, None, None, None, None, None, None
        if track_partner_clearances is not None:
            _, _tp_k_inv = _rp_parse_tp_safe(track_partner_clearances)
            if _tp_k_inv:
                return True, None, None, None, None, None, None, None, None, None
        if power_nets is not None and not isinstance(power_nets, (list, tuple)):
            return True, None, None, None, None, None, None, None, None, None
        if power_nets_widths is not None and not isinstance(power_nets_widths, (list, tuple)):
            return True, None, None, None, None, None, None, None, None, None
        if power_nets or power_nets_widths:
            if not power_nets or not power_nets_widths or len(power_nets) != len(power_nets_widths):
                return True, None, None, None, None, None, None, None, None, None
            if any(not isinstance(_pn, str) for _pn in power_nets):
                return True, None, None, None, None, None, None, None, None, None
            for _pw_v in power_nets_widths:
                if isinstance(_pw_v, bool):
                    return True, None, None, None, None, None, None, None, None, None
                try:
                    _f_pw = float(_pw_v)
                except (TypeError, ValueError, OverflowError):
                    return True, None, None, None, None, None, None, None, None, None
                if not _m_rpv.isfinite(_f_pw) or _f_pw <= 0.0:
                    return True, None, None, None, None, None, None, None, None, None
        from kicad_dru import (
            _project_stem as _rp_proj_stem_e,
            load_destination_project_snapshot as _rp_load_snap_e,
            pin_project_snapshot as _rp_pin_snap_e,
            resolve_caller_net_clearances_split as _rp_res_cnc_split_e,
            resolve_config_net_id_remap as _rp_res_remap_e,
            resolve_destination_net_clearances as _rp_res_dnc_e,
            resolve_sibling_project_file as _rp_res_sib_e,
        )
        _dst_h_e = input_file or getattr(pcb_data, 'source_path', '') or ''
        _dst_stem_e = _rp_proj_stem_e(_dst_h_e)
        # Codex P40-H1, P40-H3, P40-M2: capture ONE immutable destination project
        # snapshot BEFORE any board mutation; pin it only inside scoped
        # `pin_project_snapshot` blocks so `pcb_data` is never left dirty.
        _dst_snap_e = None
        if _dst_h_e:
            try:
                _dst_snap_e, _snap_inv_e = _rp_load_snap_e(pcb_data, _dst_h_e)
            except Exception:
                return True, None, None, None, None, None, None, None, None, None
            if _snap_inv_e or _dst_snap_e is None:
                return True, None, None, None, None, None, None, None, None, None
        # Codex P41-M3 & P42-M3: destination `.kicad_dru` is already captured and
        # structurally validated inside `_dst_snap_e` (single immutable read!).
        # Codex P43-H5: when publishing to a distinct output_file, verify any
        # pre-existing output `.kicad_pro` / `.kicad_dru` siblings do NOT
        # contradict the validated snapshot used to grade copper!
        if not _rp_check_out_siblings(_dst_snap_e):
            return True, None, None, None, None, None, None, None, None, None
        _dst_has_auth_pro_e = bool(isinstance(_dst_snap_e, dict) and _dst_snap_e.get('has_authoritative_nc'))
        _dst_unres_e = (
            set(_dst_snap_e.get('unresolved_net_names') or ())
            if isinstance(_dst_snap_e, dict) else set()
        )

        _sc_sz_norm = {}
        _sc_nc_clean = {}
        _sc_nc_split = ({}, {}, {})
        _sc_s2d_e = None
        _sc_trk_s2d_e = None
        _sc_rb_e = None
        if sizing_config is not None:
            _sc_lc_e = _rp_res_lc_e(sizing_config)
            if _sc_lc_e.get('invalid'):
                return True, None, None, None, None, None, None, None, None, None
            _sc_tc_e = _rp_res_tc_e(sizing_config)
            if _sc_tc_e.get('invalid'):
                return True, None, None, None, None, None, None, None, None, None
            # Codex P40-H4 & P40-M1: filter BOTH `sizing_config.net_clearances`
            # AND finalize-forwarded `net_clearances` through the same ownership
            # resolver (dropping stale same-stem pro floors while forwarding
            # cross-board pro floors when destination lacks its own project)!
            _sc_nc_c, _sc_nc_p, _sc_nc_pstem, _sc_nc_inv = _rp_res_cnc_split_e(
                sizing_config,
                dst_stem=_dst_stem_e,
                dst_has_pro=_dst_has_auth_pro_e,
                dst_unresolved_names=_dst_unres_e,
                forwarded_nc_arg=(_norm_nc if inherited_maps_from_sizing_config else None),
            )
            if _sc_nc_inv:
                return True, None, None, None, None, None, None, None, None, None
            _sc_nc_split = (_sc_nc_c, _sc_nc_p, _sc_nc_pstem)
            _sc_nc_clean = dict(_sc_nc_c)
            for _pk_e, _pv_e in _sc_nc_p.items():
                if _pk_e not in _sc_nc_clean or _pv_e > _sc_nc_clean[_pk_e]:
                    _sc_nc_clean[_pk_e] = _pv_e
            _sc_sz_norm, _sc_sz_inv = _rp_val_sz_e(sizing_config)
            if _sc_sz_inv:
                return True, None, None, None, None, None, None, None, None, None
            _sc_r_e = getattr(sizing_config, 'rules', None)
            if _sc_r_e is None and hasattr(sizing_config, '_wave86_caller_rules'):
                _sc_r_e = getattr(sizing_config, '_wave86_caller_rules')
            if _sc_r_e is not None:
                _sc_dtxt_e = getattr(_sc_r_e, '_dru_text', None)
                if _sc_dtxt_e is not None:
                    try:
                        from design_rules import validate_dru_structure as _rp_val_dru_fwd
                        _rp_val_dru_fwd(_sc_dtxt_e)
                    except Exception:
                        return True, None, None, None, None, None, None, None, None, None
            if _sc_r_e is not None and hasattr(_sc_r_e, 'rebind_for_board'):
                with _rp_pin_snap_e(pcb_data, _dst_snap_e):
                    _rb_e, _ = _sc_r_e.rebind_for_board(pcb_data, dst_path=input_file)
                if _rb_e is None:
                    return True, None, None, None, None, None, None, None, None, None
                _sc_rb_e = _rb_e
            # General map family (net_clearances, sizing maps, coupled_pair_clearances)
            _rp_gen_ids = set(_sc_nc_clean.keys())
            for _sz_k in ('power_net_widths', 'net_track_widths', 'netclass_width_floors',
                          'net_via_sizes', 'net_layer_widths'):
                _rp_gen_ids |= set((_sc_sz_norm.get(_sz_k) or {}).keys())
            _rp_gen_ids |= set(_sc_sz_norm.get('coplanar_net_ids') or ())
            _rp_gen_pairs = []
            _sc_cp_e = getattr(sizing_config, 'coupled_pair_clearances', None)
            if isinstance(_sc_cp_e, dict):
                _rp_gen_pairs.extend(_sc_cp_e.keys())
            _sc_s2d_e, _sc_s2d_inv = _rp_res_remap_e(
                sizing_config, pcb_data, dst_path=input_file or '',
                inherited_ids=_rp_gen_ids, inherited_pairs=_rp_gen_pairs,
                family='general',
            )
            if _sc_s2d_inv:
                return True, None, None, None, None, None, None, None, None, None
            # Track map family (explicit_tc, dru_tc, explicit_tp, dru_tp) -- Codex P40-H2!
            _rp_trk_ids = set(_sc_tc_e['dru_tc'].keys())
            if track_clearances is None or inherited_maps_from_sizing_config:
                _rp_trk_ids |= set(_sc_tc_e['explicit_tc'].keys())
            _rp_trk_pairs = list(_sc_tc_e['dru_tp'].keys())
            if track_partner_clearances is None or inherited_maps_from_sizing_config:
                _rp_trk_pairs.extend(_sc_tc_e['explicit_tp'].keys())
            _sc_trk_s2d_e, _sc_trk_s2d_inv = _rp_res_remap_e(
                sizing_config, pcb_data, dst_path=input_file or '',
                inherited_ids=_rp_trk_ids, inherited_pairs=_rp_trk_pairs,
                family='track',
            )
            if _sc_trk_s2d_inv:
                return True, None, None, None, None, None, None, None, None, None
        # Codex P48-H3: always resolve destination project floors independently
        # of whether caller passed numeric `net_clearances`!
        _dst_nc_early = None
        if True:
            if _dst_h_e:
                try:
                    _dst_nc_early, _dnc_inv_e = _rp_res_dnc_e(
                        pcb_data, _dst_h_e, rebound_rules=_sc_rb_e,
                        clamp_netclasses=bool(clamp_netclasses),
                        clearance_ceiling=(float(clearance_ceiling) if clearance_ceiling is not None else None),
                        snapshot=_dst_snap_e,
                    )
                except Exception:
                    return True, None, None, None, None, None, None, None, None, None
                if _dnc_inv_e:
                    return True, None, None, None, None, None, None, None, None, None
        return False, _norm_nc, _sc_sz_norm, _sc_s2d_e, _sc_rb_e, _sc_nc_clean, _dst_nc_early, _sc_trk_s2d_e, _dst_snap_e, _sc_nc_split

    from kicad_dru import pin_project_snapshot as _rp_pin_snap
    # Codex P67-H1: capture live_records_provider() and pcb_data._wave86_raw_bytes
    # ONCE before _rp_validate_early() so early validation and the rest of the
    # invocation share the exact same single immutable capture!
    _rp_enter_invocation_pin(_rp_pin_snap(pcb_data, None))
    _rp_early_inv, _rp_norm_nc, _rp_sc_sz_norm, _rp_sc_s2d, _rp_sc_rb, _rp_sc_nc_norm, _rp_dst_nc_early, _rp_sc_trk_s2d, _rp_dst_snap, _rp_sc_nc_split = _rp_validate_early()
    if _rp_early_inv:
        _set_last_unanchored_zone_anchor({
            'vias': [],
            'segments': [],
            'anchored_zones': [],
            'unresolved_zones': [],
            'ungradable_zones': [{
                'net': ','.join(str(n) for n in (net_names or ())),
                'layer': ','.join(str(l) for l in (plane_layers or ())),
                'zone_uuid': '',
                'reason': 'invalid_config',
            }],
        })
        if return_results:
            return (0, 0, [], [], [], [])
        return (0, 0)
    if _rp_norm_nc is not None:
        net_clearances = _rp_norm_nc
    # Codex P53-M2: normalize validated scalars to plain floats once here
    # (defaulting min_track_width=None to track_width) so downstream helpers
    # never see None or incompatible numeric types!
    clearance = float(clearance)
    track_width = float(track_width)
    min_track_width = float(track_width) if min_track_width is None else float(min_track_width)
    via_size = float(via_size)
    via_drill = float(via_drill)
    hole_to_hole_clearance = float(hole_to_hole_clearance)
    if board_edge_clearance is not None:
        board_edge_clearance = float(board_edge_clearance)
    if same_net_pad_clearance is not None:
        same_net_pad_clearance = float(same_net_pad_clearance)
    # Board-setup copper-to-edge rule (#338): resolved AFTER _rp_validate_early()
    # under the pinned immutable project snapshot (Codex P41-H1).
    if input_file:
        try:
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                from fix_kicad_drc_settings import effective_board_edge_clearance
                _eff_edge = effective_board_edge_clearance(input_file, board_edge_clearance)
            if _eff_edge > (board_edge_clearance or 0.0):
                print(f"Board edge clearance {_eff_edge}mm "
                      f"(project min_copper_edge_clearance)")
                board_edge_clearance = _eff_edge
        except Exception:
            pass

    _eff_rl_early = (
        list(routing_layers) if routing_layers is not None
        else (list(pcb_data.board_info.copper_layers) if getattr(pcb_data.board_info, 'copper_layers', None) else ['F.Cu', 'B.Cu'])
    )
    from routing_config import layer_costs_count_error as _lc_cnt_err_early
    _lc_err_e = _lc_cnt_err_early(_eff_rl_early, layer_costs)
    if _lc_err_e:
        from routing_exceptions import LayerCostsCountError
        raise LayerCostsCountError(_lc_err_e)
    # Codex P67-H1: enter ONE invocation-wide pin context right here so
    # live_records_provider() and pcb_data._wave86_raw_bytes are captured ONCE
    # and shared consistently across compatibility check, config, obstacle map,
    # anchoring, and publication!
    _rp_enter_invocation_pin(_rp_pin_snap(pcb_data, _rp_dst_snap))

    # Codex P66-H1, P67-H2, P67-M5: validate authoritative routing records
    # (rejecting malformed boolean/non-finite/overflowing fab_floor_origin values
    # such as 1e500 or true BEFORE obstacle construction!) AND compare live
    # records against the serialized disk board in complete isolation (`ignore_pin=True`).
    if not _rp_src_pcb_mismatch:
        try:
            import tool_records as _tr_cmp
            from protected_nets import _snpc_from as _snpc_cmp
            _cmp_path = _rp_in_phys_cmp or input_file or ''
            _ns_live_c = _tr_cmp.resolve_authoritative_namespace(
                pcb_data=pcb_data, pcb_path=_cmp_path, pro_snap=_rp_dst_snap,
            )
            if not _tr_cmp.validate_authoritative_namespace(_ns_live_c):
                _rp_src_pcb_mismatch = True
            _ffo_live_raw = _ns_live_c.get('fab_floor_origin') if isinstance(_ns_live_c, dict) else None
            if not _rp_src_pcb_mismatch and _rp_disk_pcb_cmp is not None:
                _ns_disk_c = _tr_cmp.resolve_authoritative_namespace(
                    pcb_data=_rp_disk_pcb_cmp, pcb_path=_rp_in_phys_cmp,
                    pro_snap=_rp_dst_snap, ignore_pin=True,
                )
                if not _tr_cmp.validate_authoritative_namespace(_ns_disk_c):
                    _rp_src_pcb_mismatch = True
                _ffo_disk_raw = _ns_disk_c.get('fab_floor_origin') if isinstance(_ns_disk_c, dict) else None
                if not _rp_src_pcb_mismatch:
                    _snpc_live_c = _snpc_cmp(_ns_live_c)
                    _snpc_disk_c = _snpc_cmp(_ns_disk_c)
                    if _snpc_disk_c > 0.0 and (_snpc_live_c < 0.0 or _snpc_live_c + 1e-9 < _snpc_disk_c):
                        _rp_src_pcb_mismatch = True
                    _ffo_live_c = _ffo_live_raw if isinstance(_ffo_live_raw, dict) else {}
                    _ffo_disk_c = _ffo_disk_raw if isinstance(_ffo_disk_raw, dict) else {}
                    for _fk_c, _fv_d in _ffo_disk_c.items():
                        _dv_num = _tr_cmp.parse_positive_finite(_fv_d)
                        if _dv_num is None:
                            continue
                        _lv_num = _tr_cmp.parse_positive_finite(_ffo_live_c.get(_fk_c)) or 0.0
                        if _lv_num + 1e-9 < _dv_num:
                            _rp_src_pcb_mismatch = True
                            break
        except Exception:
            _rp_src_pcb_mismatch = True

    if _rp_src_pcb_mismatch:
        _set_last_unanchored_zone_anchor({
            'vias': [],
            'segments': [],
            'anchored_zones': [],
            'unresolved_zones': [],
            'ungradable_zones': [{
                'net': ','.join(str(n) for n in (net_names or ())),
                'layer': ','.join(str(l) for l in (plane_layers or ())),
                'zone_uuid': '',
                'reason': 'invalid_config',
            }],
        })
        if return_results:
            return (0, 0, [], [], [], [])
        return (0, 0)

    from net_keepouts import ensure_attached as _nk_ensure_rp
    with _rp_pin_snap(pcb_data, _rp_dst_snap):
        _nk_ensure_rp(pcb_data, input_file)

    # #513 item 5: snapshot each net's dominant routed width BEFORE any rip
    # mutates pcb_data, so the end-of-run reconnect of ripped blockers can
    # re-route them at the width they arrived with (a rip-reconcile must not
    # silently drop a power net's width). See the reconnect pass below.
    from routing_common import dominant_net_widths as _dnw513
    _input_net_widths = _dnw513(pcb_data.segments)

    # Canonicalise the starting copper ORDER, before anything reads it.
    # This is the plane-repair twin of the same call in route.batch_route: the
    # GUI adds tracks to a live pcbnew board and the CLI writer emits them from
    # its own lists, so the two fronts hand this engine identical copper in
    # different ORDER, and list position leaks into region/anchor selection.
    # Adding it to batch_route alone took eth_tap steps 1-13 to an exact match
    # and left ONLY repair_planes diverging (7548 vs 7557 segments), because
    # this engine never got the same treatment.
    from kicad_parser import canonicalize_pcb_data_order
    canonicalize_pcb_data_order(pcb_data)

    # #493 item 3: snapshot the board's ORIGINAL copper IN MEMORY, now, before
    # anything mutates pcb_data. The rip-blocker casualty restore below needs
    # "what this net looked like before we touched it", and used to re-read
    # `input_file` for it. That is wrong for the GUI: it passes the live board's
    # path, whose ON-DISK content is whatever was last saved -- for a plan run,
    # the untouched input board. The restore therefore found no original copper,
    # skipped the restore, and KEPT the new repair copper the CLI drops, so the
    # two fronts shipped different boards from byte-identical inputs and kwargs
    # (nano_eeprom_prog: CLI +0 segments, GUI +30, both grading clean).
    _orig_segments = list(pcb_data.segments or [])
    _orig_vias = list(pcb_data.vias or [])
    # #980: the restore test's input copper. Inside route.py's finalize the
    # board is the route step's own and already carries the step's mark.
    if getattr(pcb_data, '_input_copper', None) is None:
        from rip_up_reroute import mark_input_copper
        mark_input_copper(pcb_data)

    # Route trace (#482): plane repair adds join tracks/vias and rips blockers
    # OUTSIDE the copper choke points, so record it by snapshot-diffing pcb_data
    # at each phase. Local (not attached) so the internal reconnect batch_route
    # calls don't collide. baseline captured now; deltas captured below.
    global LAST_FORCED_VIA_REMOVED
    LAST_FORCED_VIA_REMOVED = []
    from route_trace import start_plane_trace as _start_plane_trace
    _ptrace = _start_plane_trace(pcb_data, output_file)

    # Resolve net IDs
    net_ids = []
    for net_name in net_names:
        net_id = None
        for nid, net in pcb_data.nets.items():
            if net.name == net_name:
                net_id = nid
                break
        if net_id is None:
            print(f"Error: Net '{net_name}' not found in PCB")
            return (0, 0)
        net_ids.append(net_id)

    # Get board bounds
    board_bounds = pcb_data.board_info.board_bounds
    if not board_bounds:
        print("Error: Could not determine board bounds")
        return (0, 0)

    min_x, min_y, max_x, max_y = board_bounds
    print(f"Board bounds: ({min_x:.2f}, {min_y:.2f}) to ({max_x:.2f}, {max_y:.2f})")

    # Zone bounds with edge clearance
    zone_bounds = (
        min_x + board_edge_clearance,
        min_y + board_edge_clearance,
        max_x - board_edge_clearance,
        max_y - board_edge_clearance
    )

    # Auto-detect routing layers if not specified. Resolved BEFORE the config,
    # which carries them (#1185): get_layer_costs() iterates config.layers, so
    # the 2-layer default turned a 4-layer chain's --layer-costs into two
    # entries and In2's -1 never reached the region joins.
    if routing_layers is None:
        routing_layers = pcb_data.board_info.copper_layers
        if not routing_layers:
            routing_layers = ['F.Cu', 'B.Cu']  # Fallback
    # One cost per routing layer: the nested batch_route sub-runs below append
    # the unrequested copper layers after these costs, positionally.
    from routing_config import layer_costs_count_error
    _lc_err = layer_costs_count_error(routing_layers, layer_costs)
    if _lc_err:
        from routing_exceptions import LayerCostsCountError
        raise LayerCostsCountError(_lc_err)

    # Build routing config
    config = GridRouteConfig(
        track_width=track_width,
        clearance=clearance,
        via_size=via_size,
        via_drill=via_drill,
        grid_step=grid_step,
        layers=list(routing_layers),
        board_edge_clearance=board_edge_clearance,
        ripup_blocker_select=ripup_blocker_select
    )
    if isinstance(route_knobs, dict):
        if 'keepout_enabled' in route_knobs and route_knobs['keepout_enabled'] is not None:
            config.keepout_enabled = bool(route_knobs['keepout_enabled'])
        if route_knobs.get('keepout_layer'):
            config.keepout_layer = str(route_knobs['keepout_layer'])
        if route_knobs.get('pour_barriers'):
            config.pour_barriers = list(route_knobs['pour_barriers'])
    if sizing_config is not None:
        from kicad_dru import (
            remap_net_id_map as _rp_rm_id,
            remap_net_id_set as _rp_rm_set,
        )
        _sz_pb_rp = list(_rp_sc_sz_norm.get('pour_barriers') or ())
        if _sz_pb_rp and not getattr(config, 'pour_barriers', None):
            config.pour_barriers = _sz_pb_rp
        for _sc_attr in ('net_track_widths', 'netclass_width_floors', 'net_via_sizes', 'net_layer_widths'):
            _sc_val = _rp_sc_sz_norm.get(_sc_attr)
            if _sc_val:
                _cp_v = {k: (dict(v) if isinstance(v, dict) else v) for k, v in _sc_val.items()}
                setattr(config, _sc_attr, _rp_rm_id(_cp_v, _rp_sc_s2d) if _rp_sc_s2d is not None else _cp_v)
        for _sc_attr in ('layer_widths', 'coplanar_layer_widths'):
            _sc_val = _rp_sc_sz_norm.get(_sc_attr)
            if _sc_val:
                setattr(config, _sc_attr, dict(_sc_val))
        _sc_cop = set(_rp_sc_sz_norm.get('coplanar_net_ids') or ())
        if _sc_cop:
            config.coplanar_net_ids = _rp_rm_set(_sc_cop, _rp_sc_s2d) if _rp_sc_s2d is not None else _sc_cop
        _sc_pw = dict(_rp_sc_sz_norm.get('power_net_widths') or {})
        if _sc_pw:
            config.power_net_widths = _rp_rm_id(_sc_pw, _rp_sc_s2d) if _rp_sc_s2d is not None else _sc_pw
    # #658: the finalize/repair legs previously routed with UNIFORM layer
    # costs -- the chain's --layer-costs never reached this engine, so
    # welds/taps freely traveled layers the whole run priced up (measured:
    # 100+mm of rail copper on the GND plane layer at an effective 36x
    # main-pass price). Forward the chain's costs; power nets additionally
    # get the KICAD_POWER_LAYER_COSTS per-net override at the tap sites.
    if layer_costs:
        config.layer_costs = list(layer_costs)
    if power_nets and power_nets_widths:
        _name2id = {n.name: n.net_id for n in pcb_data.nets.values()} \
            if pcb_data is not None else {}
        config.power_net_widths = {
            _name2id[nm]: float(w) for nm, w in zip(power_nets, power_nets_widths)
            if nm in _name2id}
    # #581: keep repair vias (pad taps, region joins, reconnects) off same-net
    # pads when the constraint is active. Explicit kwarg wins (route.py's #562
    # finalize forwards its resolved value -- the output's .kicad_pro sibling
    # does not exist yet mid-run, same reasoning as layer_clearances below);
    # None -> auto-read the persisted project record. > 0 activates.
    if same_net_pad_clearance is not None and same_net_pad_clearance > 0:
        config.same_net_pad_clearance = same_net_pad_clearance
    elif same_net_pad_clearance is None:
        from protected_nets import read_snpc_for_pcb_data as _read_snpc581
        with _rp_pin_snap(pcb_data, _rp_dst_snap):
            _snpc581 = _read_snpc581(pcb_data, input_file)
        if _snpc581 > 0:
            config.same_net_pad_clearance = _snpc581
    if config.same_net_pad_clearance > 0:
        print(f"  Same-net pad via clearance {config.same_net_pad_clearance:g}mm "
              f"(#581): repair vias stay off same-net pads")
    # #498: repair copper (region joins, pad taps, reconnects) must obey the
    # board's per-layer .kicad_dru clearance rules like every routed copper.
    # An explicit `layer_clearances` wins and stops the auto-read: route.py's
    # in-run plane finalize (#562) MUST pass its own resolved map, because it
    # calls this engine on the file it is still writing -- that output's
    # .kicad_dru sibling does not exist until fix_project_for_output copies
    # it after batch_route returns, so an auto-read here would find NOTHING
    # and tap/join copper would route blind to the board's layer rules. Same
    # reasoning as the reconciliation sub-run's forwarded map.
    from kicad_dru import (
        _project_stem as _rp_proj_stem,
        install_layer_clearances,
        install_track_clearances,
        reconstruct_dru_layer_clearances as _reconstruct_dru_lc_rp,
        resolve_layer_clearance_state as _res_lc_state_rp,
        resolve_sibling_project_file as _rp_res_sib,
        resolve_track_clearance_state,
        stamp_layer_clearance_ownership as _stamp_lc_own_rp,
    )
    # Codex P15-H4, P16-H4, P17-H1, P18-H1, P18-H4, P27-H2, P27-M2, P27-M3, P27-M4:
    # Discover local sibling DRU and resolve parent layer-clearance ownership BEFORE
    # installing layer clearances so deleted same-stem local DRU floors are NEVER
    # resurrected via forwarded `layer_clearances=dict(parent.layer_clearances)`!
    from kicad_dru import _parse_lc_map_safe as _parse_lc_safe_rp
    _rp_dru_path, _rp_has_local_dru = _rp_res_sib(input_file, '.kicad_dru')
    _rp_in_stem = _rp_proj_stem(input_file)
    _sc_lc_state = _res_lc_state_rp(sizing_config) if sizing_config is not None else None
    if layer_clearances is not None:
        _lc_arg_norm_rp, _lc_arg_invalid_rp = _parse_lc_safe_rp(layer_clearances)
    else:
        _lc_arg_norm_rp, _lc_arg_invalid_rp = None, False
    _lc_any_invalid_rp = bool(
        _lc_arg_invalid_rp or (_sc_lc_state is not None and _sc_lc_state.get('invalid'))
    )
    _lc_is_forwarded_parent = bool(
        _lc_arg_norm_rp is not None
        and not _lc_arg_invalid_rp
        and _sc_lc_state is not None
        and (
            inherited_maps_from_sizing_config
            or (_sc_lc_state['from_dru'] and _lc_arg_norm_rp == dict(_sc_lc_state['effective_lc']))
        )
    )
    _rp_caller_lc = (
        dict(_sc_lc_state['caller_lc'])
        if (_lc_is_forwarded_parent or _lc_arg_norm_rp is None) and _sc_lc_state is not None
        else (dict(_lc_arg_norm_rp) if _lc_arg_norm_rp is not None else {})
    )
    _lc_pass_to_install = (
        {} if _lc_arg_invalid_rp
        else (dict(_rp_caller_lc) if (_lc_is_forwarded_parent and not _rp_has_local_dru) else layer_clearances)
    )
    with _rp_pin_snap(pcb_data, _rp_dst_snap):
        install_layer_clearances(config, _lc_pass_to_install, input_file, pcb_data,
                                 net_keepouts=True)
    if _lc_any_invalid_rp:
        try:
            config._lc_invalid = True
        except Exception:
            pass
    _rp_cu = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or getattr(config, 'board_copper_layers', None)
        or getattr(config, 'layers', None)
        or ()
    )
    if _rp_has_local_dru:
        # Codex P27-H2: merge mandatory local DRU layer clearances with caller map via max()
        _loc_dru_lc = _reconstruct_dru_lc_rp(getattr(config, 'rules', None), _rp_cu, strict_all_copper=False)
        _merged_loc_lc = dict(_rp_caller_lc)
        for _lk_rp, _lv_rp in _loc_dru_lc.items():
            _merged_loc_lc[_lk_rp] = (
                max(float(_merged_loc_lc[_lk_rp]), float(_lv_rp))
                if _lk_rp in _merged_loc_lc else float(_lv_rp)
            )
        config.layer_clearances = _merged_loc_lc
        _stamp_lc_own_rp(config, caller_lc=_rp_caller_lc, dru_lc=_loc_dru_lc, dru_stem=_rp_in_stem, invalid=_lc_any_invalid_rp)
    elif sizing_config is not None:
        _sc_rules = getattr(sizing_config, 'rules', None)
        _sc_has_auth_dru = bool(
            _sc_rules is not None
            and (
                getattr(_sc_rules, 'dru_path', None)
                or getattr(_sc_rules, '_dru_text', None) is not None
                or getattr(_sc_rules, 'rules', None)
            )
        )
        if _sc_has_auth_dru:
            _sc_rules_stem = (
                _rp_proj_stem(getattr(_sc_rules, 'source', '') or '')
                or str(getattr(sizing_config, '_wave86_rules_origin_stem', '') or '')
            )
            _rules_from_other_board = bool(
                (not _sc_rules_stem) or (not _rp_in_stem) or (_sc_rules_stem != _rp_in_stem)
            )
            if _rules_from_other_board:
                _sc_rules_orig = _sc_rules
                _sc_s2d_rp = None
                if hasattr(_sc_rules_orig, 'rebind_for_board') and pcb_data is not None:
                    with _rp_pin_snap(pcb_data, _rp_dst_snap):
                        _sc_rb, _sc_s2d_rp = _sc_rules_orig.rebind_for_board(pcb_data, dst_path=input_file)
                    if _sc_rb is None:
                        _rp_lc_inv = True
                        _sc_rules = None
                    else:
                        _sc_rules = _sc_rb
                if _sc_rules is not None:
                    config.rules = _sc_rules
                    config._wave86_forwarded_rules = True
                    config._wave86_rules_origin_stem = _sc_rules_stem
                    if pcb_data is not None:
                        try:
                            from net_keepouts import derive_area_keepouts as _nk_d_rp, attach as _nk_a_rp
                            from pairwise_clearances import derive_pairwise_clearances as _pw_d_rp, attach as _pw_a_rp
                            _nk_a_rp(pcb_data, _nk_d_rp(_sc_rules, pcb_data))
                            _pw_a_rp(pcb_data, _pw_d_rp(_sc_rules, pcb_data))
                        except Exception:
                            pass
                _sc_cp = getattr(sizing_config, 'coupled_pair_clearances', None)
                if _sc_cp and not getattr(config, 'coupled_pair_clearances', None):
                    from kicad_dru import remap_net_pair_map as _rp_rm_cp
                    _cp_copy = {
                        _k: (dict(_v) if isinstance(_v, dict) else _v)
                        for _k, _v in _sc_cp.items()
                    }
                    config.coupled_pair_clearances = _rp_rm_cp(_cp_copy, _rp_sc_s2d)
                # Codex P26-H5, P27-H2, P27-M2, P27-M3: reconstruct forwarded DRU layer
                # clearances via shared helper (with fab_floors.get('clearance') & canonical
                # _rule_layers) and merge via max() even if an empty/lower map was passed!
                _sc_cu = _rp_cu or list(getattr(_sc_rules, 'copper_layers', None) or ())
                _fwd_dru_lc = _reconstruct_dru_lc_rp(_sc_rules, _sc_cu, strict_all_copper=False)
                _merged_fwd_lc = dict(_rp_caller_lc)
                for _lk_rp, _lv_rp in _fwd_dru_lc.items():
                    _merged_fwd_lc[_lk_rp] = (
                        max(float(_merged_fwd_lc[_lk_rp]), float(_lv_rp))
                        if _lk_rp in _merged_fwd_lc else float(_lv_rp)
                    )
                config.layer_clearances = _merged_fwd_lc
                _stamp_lc_own_rp(config, caller_lc=_rp_caller_lc, dru_lc=_fwd_dru_lc, dru_stem=_sc_rules_stem, invalid=_lc_any_invalid_rp)
            else:
                config.layer_clearances = dict(_rp_caller_lc)
                _stamp_lc_own_rp(config, caller_lc=_rp_caller_lc, dru_lc={}, dru_stem='', invalid=_lc_any_invalid_rp)
        elif _sc_lc_state is not None and _sc_lc_state['from_dru']:
            # Codex P28-H2: parent came from `install_layer_clearances(parent, None, src)`
            # without an attached DesignRules object. Clear on confirmed same-stem
            # deletion, otherwise preserve the forwarded DRU layer overlay!
            _sc_d_stem = str(_sc_lc_state.get('dru_stem') or '')
            if _sc_d_stem and _rp_in_stem and _sc_d_stem == _rp_in_stem:
                config.layer_clearances = dict(_rp_caller_lc)
                _stamp_lc_own_rp(config, caller_lc=_rp_caller_lc, dru_lc={}, dru_stem='', invalid=_lc_any_invalid_rp)
            else:
                _kept_dru_lc = dict(_sc_lc_state['dru_lc'])
                _merged_kept = dict(_rp_caller_lc)
                for _lk_rp, _lv_rp in _kept_dru_lc.items():
                    _merged_kept[_lk_rp] = (
                        max(float(_merged_kept[_lk_rp]), float(_lv_rp))
                        if _lk_rp in _merged_kept else float(_lv_rp)
                    )
                config.layer_clearances = _merged_kept
                _stamp_lc_own_rp(config, caller_lc=_rp_caller_lc, dru_lc=_kept_dru_lc, dru_stem=_sc_d_stem, invalid=_lc_any_invalid_rp)
        elif _rp_caller_lc:
            # Codex P28-H3: unconditional DRU-less fallback preserving genuine
            # caller-owned layer clearances from sizing_config when layer_clearances omitted!
            config.layer_clearances = dict(_rp_caller_lc)
            _stamp_lc_own_rp(config, caller_lc=_rp_caller_lc, dru_lc={}, dru_stem='', invalid=_lc_any_invalid_rp)
    # #1135 + Codex P14-M1..P18-H4:
    # Preserve exact separated per-net and per-pair explicit vs DRU ownership
    # from sizing_config, reconcile any separately supplied track_partner_clearances
    # override per-pair (P18-H3), and reevaluate dru_stem against _rp_in_stem on
    # every hop (P18-H2, P18-H4)!
    from kicad_dru import (
        _parse_tc_map_safe as _parse_tc_safe_rp,
        _parse_tp_map_safe as _parse_tp_safe_rp,
    )
    if track_clearances is not None:
        _tc_arg_clean_rp, _tc_arg_inv_rp = _parse_tc_safe_rp(track_clearances)
    else:
        _tc_arg_clean_rp, _tc_arg_inv_rp = None, False
    if track_partner_clearances is not None:
        _tp_arg_clean_rp, _tp_arg_inv_rp = _parse_tp_safe_rp(track_partner_clearances)
    else:
        _tp_arg_clean_rp, _tp_arg_inv_rp = None, False
    _tc_any_inv_rp = bool(_tc_arg_inv_rp or _tp_arg_inv_rp)
    _tc_from_dru_eff = track_clearances_from_dru
    _tp_eff = ({} if _tp_arg_inv_rp else _tp_arg_clean_rp)
    _tc_fwd_eff = None
    _tc_src_eff = None
    _tc_state_fwd = None
    _extra_exp_tc = None
    _tc_arg_for_install = ({} if _tc_arg_inv_rp else _tc_arg_clean_rp)
    if sizing_config is not None:
        _sc_st = resolve_track_clearance_state(sizing_config)
        if _sc_st.get('invalid'):
            _tc_any_inv_rp = True
        _sc_live_tc = dict(_sc_st['effective_tc'])
        _sc_dru_stem = _sc_st['dru_stem']
        _same_stem_deleted = bool(
            not _rp_has_local_dru
            and _sc_dru_stem
            and _rp_in_stem
            and _sc_dru_stem == _rp_in_stem
        )
        _is_diff_board = bool(_sc_dru_stem and _rp_in_stem and _sc_dru_stem != _rp_in_stem)

        from kicad_dru import (
            remap_net_id_map as _rp_rm_id_tc,
            remap_net_pair_map as _rp_rm_pair_tp,
        )
        # Codex P21-H3, P36-H1, P37-H2: explicit map provenance via
        # `inherited_maps_from_sizing_config` and separated board identity
        # (`_sc_same_board_stem`) -- NEVER infer cross-board provenance from
        # dictionary equality even when net IDs happen to be identical!
        _sc_all_stems = set()
        for _sp_cand in (
            getattr(sizing_config, '_source_board_path', ''),
            getattr(sizing_config, '_wave86_rules_origin_stem', ''),
            _sc_dru_stem,
            (_sc_lc_state.get('dru_stem', '') if _sc_lc_state else ''),
            getattr(getattr(sizing_config, 'rules', None), 'dru_path', ''),
            getattr(getattr(sizing_config, 'rules', None), 'source', ''),
            getattr(getattr(sizing_config, 'rules', None), '_pro_source_path', ''),
        ):
            _st_c = _rp_proj_stem(str(_sp_cand or ''))
            if _st_c:
                _sc_all_stems.add(_st_c)
        _sc_is_diff_board_stem = bool(_rp_in_stem and any(_st_c != _rp_in_stem for _st_c in _sc_all_stems))
        _sc_is_same_board_strict = (not _sc_is_diff_board_stem) and (_rp_sc_trk_s2d is None)

        if inherited_maps_from_sizing_config:
            _reconciled_exp_tp = _rp_rm_pair_tp(dict(_sc_st['explicit_tp']), _rp_sc_trk_s2d)
        elif _tp_arg_clean_rp is None:
            _reconciled_exp_tp = _rp_rm_pair_tp(dict(_sc_st['explicit_tp']), _rp_sc_trk_s2d)
        elif not _sc_is_same_board_strict:
            _reconciled_exp_tp = dict(_tp_arg_clean_rp) if not _tp_arg_inv_rp else {}
        else:
            _reconciled_exp_tp = dict(_sc_st['explicit_tp'])
            if not _tp_arg_inv_rp:
                _sc_eff_tp = _sc_st['effective_tp']
                _arg_tp = dict(_tp_arg_clean_rp)
                for _pk_rm in list(_reconciled_exp_tp):
                    if _pk_rm not in _arg_tp:
                        del _reconciled_exp_tp[_pk_rm]
                for _pk_a, _pv_a in _arg_tp.items():
                    if _pk_a not in _sc_eff_tp or float(_sc_eff_tp[_pk_a]) != float(_pv_a):
                        _reconciled_exp_tp[_pk_a] = float(_pv_a)

        _tc_is_same_board_fwd = (
            _tc_arg_clean_rp is not None
            and not _tc_arg_inv_rp
            and _tc_arg_clean_rp == _sc_live_tc
            and track_clearances_from_dru is not False
            and (
                (track_clearances_from_dru is True and _rp_sc_trk_s2d is None)
                or (track_clearances_from_dru is None and _sc_is_same_board_strict and bool(_sc_st['dru_tc']))
            )
        )
        if _rp_has_local_dru:
            _tc_arg_for_install = None
            if _tc_arg_clean_rp is None or inherited_maps_from_sizing_config or _tc_is_same_board_fwd:
                if _sc_st['explicit_tc']:
                    _extra_exp_tc = _rp_rm_id_tc(dict(_sc_st['explicit_tc']), _rp_sc_trk_s2d)
            else:
                _extra_exp_tc = dict(_tc_arg_clean_rp)
            _tp_eff = dict(_reconciled_exp_tp)
        else:
            _fwd_dru_tc = ({} if _same_stem_deleted else _rp_rm_id_tc(dict(_sc_st['dru_tc']), _rp_sc_trk_s2d))
            _fwd_dru_tp = ({} if _same_stem_deleted else _rp_rm_pair_tp(dict(_sc_st['dru_tp']), _rp_sc_trk_s2d))
            _sc_rules_fwd_orig = getattr(sizing_config, 'rules', None)
            _sc_rules_fwd = _sc_rules_fwd_orig
            if (not _same_stem_deleted and _sc_rules_fwd_orig is not None
                    and hasattr(_sc_rules_fwd_orig, 'rebind_for_board')):
                with _rp_pin_snap(pcb_data, _rp_dst_snap):
                    _rb_f, _ = _sc_rules_fwd_orig.rebind_for_board(pcb_data, dst_path=input_file)
                if _rb_f is None:
                    _tc_any_inv_rp = True
                    _sc_rules_fwd = None
                else:
                    _sc_rules_fwd = _rb_f
            if not _same_stem_deleted and _sc_rules_fwd is not None:
                _sc_dru_txt = getattr(_sc_rules_fwd, '_dru_text', None)
                if _sc_dru_txt is not None:
                    try:
                        from kicad_dru import (
                            parse_dru_track_clearances as _pdtc_rp,
                            effective_track_clearances as _etc_rp,
                            track_pair_clearance as _tpc_rp,
                            coupled_net_pairs as _cnp_rp,
                        )
                        _rp_trules_raw, _ = _pdtc_rp(_sc_dru_txt) if _sc_dru_txt else ([], [])
                        # Codex P30-M1: filter layer-scoped TrackRules and rebuild
                        # derived DRU track maps from scratch so parent F.Cu-only
                        # rules never leak as layer-independent floors on finalize!
                        _rp_trules = [r for r in _rp_trules_raw if getattr(r, 'layer_clause', None) is None]
                        _fresh_rp_dru_tc = {}
                        _fresh_rp_dru_tp = {}
                        if _rp_trules and pcb_data is not None:
                            _rp_nets = {nid: n.name for nid, n in pcb_data.nets.items() if getattr(n, 'name', None)}
                            _raw_rm = getattr(_sc_rules_fwd, 'memberships', None) or {}
                            _rp_mems = {
                                nid: (frozenset(_raw_rm[nid]) if _raw_rm.get(nid) else frozenset({'Default'}))
                                for nid in _rp_nets
                            }
                            _rp_tmap = _etc_rp(_rp_trules, _rp_mems, _rp_nets.keys(), net_ids or _rp_nets.keys())
                            for _rk_rp, _rv_rp in _rp_tmap.items():
                                _fresh_rp_dru_tc[int(_rk_rp)] = float(_rv_rp)
                            if _rp_tmap and any(r.except_coupled for r in _rp_trules):
                                for _p_rp, _n_rp in _cnp_rp(_rp_nets):
                                    if _p_rp in _rp_tmap or _n_rp in _rp_tmap:
                                        _u_rp = _tpc_rp(_rp_trules, _rp_mems.get(_p_rp, ()), _rp_mems.get(_n_rp, ()), 0.0, coupled=False)[0]
                                        _c_rp = _tpc_rp(_rp_trules, _rp_mems.get(_p_rp, ()), _rp_mems.get(_n_rp, ()), 0.0, coupled=True)[0]
                                        if _u_rp > _c_rp + 1e-9:
                                            _fresh_rp_dru_tp[frozenset((_p_rp, _n_rp))] = float(_c_rp)
                        _fwd_dru_tc = _fresh_rp_dru_tc
                        _fwd_dru_tp = _fresh_rp_dru_tp
                    except Exception:
                        pass
                else:
                    # Codex P31-M2: when authoritative forwarded DesignRules lack
                    # `_dru_text`, rebuild derived layer-independent track maps from
                    # scratch from `DesignRules.rules` so parent F.Cu-only rules never
                    # survive finalize as layer-independent floors!
                    try:
                        from kicad_dru import (
                            rules_has_authoritative_dru as _rp_has_auth_dru,
                            reconstruct_dru_track_clearances_textless as _rp_rec_tc_tl,
                        )
                        if _rp_has_auth_dru(_sc_rules_fwd) and pcb_data is not None:
                            _rp_bcu = list(
                                getattr(_sc_rules_fwd, 'copper_layers', None)
                                or getattr(pcb_data, 'copper_layers', None)
                                or routing_layers
                                or ()
                            )
                            _fresh_tl_tc, _fresh_tl_tp, _ = _rp_rec_tc_tl(
                                _sc_rules_fwd, pcb_data, _rp_bcu,
                                routed_net_ids=net_ids, eff_clr=float(clearance or 0.0),
                            )
                            _fwd_dru_tc = _fresh_tl_tc
                            _fwd_dru_tp = _fresh_tl_tp
                    except Exception:
                        pass
            if _tc_arg_clean_rp is None or inherited_maps_from_sizing_config or _tc_is_same_board_fwd:
                _fwd_exp_tc = _rp_rm_id_tc(dict(_sc_st['explicit_tc']), _rp_sc_trk_s2d)
            else:
                _fwd_exp_tc = dict(_tc_arg_clean_rp)
            if _fwd_exp_tc or _fwd_dru_tc or _reconciled_exp_tp or _fwd_dru_tp:
                _tc_state_fwd = {
                    'explicit_tc': _fwd_exp_tc,
                    'dru_tc': _fwd_dru_tc,
                    'explicit_tp': _reconciled_exp_tp,
                    'dru_tp': _fwd_dru_tp,
                    'dru_forwarded': bool(_fwd_dru_tc and (_sc_st['dru_forwarded'] or _is_diff_board)),
                    'dru_stem': _sc_dru_stem,
                }
            elif track_clearances is not None:
                _tc_state_fwd = {
                    'explicit_tc': {},
                    'dru_tc': {},
                    'explicit_tp': {},
                    'dru_tp': {},
                    'dru_forwarded': False,
                    'dru_stem': _sc_dru_stem,
                }
    with _rp_pin_snap(pcb_data, _rp_dst_snap):
        install_track_clearances(config, _tc_arg_for_install, input_file, pcb_data,
                                 routed_net_ids=net_ids,
                                 from_dru=_tc_from_dru_eff,
                                 track_partner_clearances=_tp_eff,
                                 forwarded=_tc_fwd_eff,
                                 source_path=_tc_src_eff,
                                 track_state=_tc_state_fwd,
                                 extra_explicit_tc=_extra_exp_tc)
    if _tc_any_inv_rp:
        try:
            config._tc_invalid = True
        except Exception:
            pass
    # Cross-class clearance (#434): the repair step's own copper (region joins,
    # pad taps) and its ripped-blocker reconnects were priced at the uniform
    # clearance only, so repair copper landed inside fat-class bands (cparti
    # BTN4 reconnect 0.20-0.31mm from SMA-class copper whose class demands
    # 0.35). Mirror batch_route's contract: auto-read the board's non-Default
    # netclasses from the INPUT's sibling .kicad_pro when no map was passed
    # (id-keyed; all-Default boards -> empty map -> inert), stamp them on the
    # repair config, and forward the map to the reconnect sub-runs below --
    # those route from the OUTPUT file, whose sibling .kicad_pro may not exist
    # yet (same hazard as the #338 edge resolution).
    from kicad_dru import remap_net_id_map as _rp_rm_nc
    # Codex P36-H1, P36-H2 & P37-H1:
    # 1) Never infer net_clearances provenance from dictionary equality and
    #    never translate auto-read destination .kicad_pro maps!
    # 2) Retain & translate inherited `sizing_config.net_clearances` AND
    #    inherited finalize `net_clearances` (`inherited_maps_from_sizing_config=True`).
    # 3) When `net_clearances` is omitted OR inherited from parent finalize, still
    #    auto-read destination `.kicad_pro` netclass clearances (capped by
    #    `clearance_ceiling` when `clamp_netclasses` is set) and combine via
    #    per-net max so finalize NEVER suppresses destination project clearances!
    _inh_nc_map = _rp_rm_nc(_rp_sc_nc_norm, _rp_sc_s2d) if _rp_sc_nc_norm else {}
    if sizing_config is None and net_clearances is not None and inherited_maps_from_sizing_config:
        for _nk_i, _nv_i in _rp_rm_nc(dict(net_clearances), _rp_sc_s2d).items():
            _prev_i = _inh_nc_map.get(_nk_i)
            if _prev_i is None or _nv_i > _prev_i:
                _inh_nc_map[_nk_i] = _nv_i
    # Codex P39-H1 & P48-H3: reuse the immutable destination netclass map
    # already validated in `_rp_validate_early()` and merge ordinary caller
    # numeric `net_clearances` raise-only (per-net max) so empty/partial/lower
    # caller dicts NEVER suppress destination project floors!
    _dst_nc_map = dict(_rp_dst_nc_early) if _rp_dst_nc_early else None
    if net_clearances is not None and not inherited_maps_from_sizing_config:
        _merged_caller_dst = dict(_dst_nc_map or {})
        for _nk_c, _nv_c in dict(net_clearances).items():
            _prev_c = _merged_caller_dst.get(_nk_c)
            if _prev_c is None or _nv_c > _prev_c:
                _merged_caller_dst[_nk_c] = _nv_c
        _dst_nc_map = _merged_caller_dst if _merged_caller_dst else (dict(net_clearances) if _dst_nc_map is None else _dst_nc_map)
    elif _dst_nc_map:
        print(f"Auto-read netclass clearances for "
              f"{len(_dst_nc_map)} net(s) (cross-class max(A,B) "
              f"respected during plane repair).")
    if _inh_nc_map or _dst_nc_map:
        _merged_nc = dict(_inh_nc_map)
        for _nk_d, _nv_d in (_dst_nc_map or {}).items():
            _prev_nc = _merged_nc.get(_nk_d)
            if _prev_nc is None or _nv_d > _prev_nc:
                _merged_nc[_nk_d] = _nv_d
        net_clearances = _merged_nc
    else:
        net_clearances = _dst_nc_map
    # The plane nets this call repairs set the floor every foreign obstacle is
    # priced from, as batch_route's routed nets do: obstacle_clearance() is
    # max(floor, the OBSTACLE's class), so without it a Power_Bulk (0.25) GND
    # tap was priced at the run's 0.15 against Default copper (#1290).
    if net_clearances:
        config.set_net_clearances(net_clearances, net_ids)
    # Codex P68-H5: ensure region joining sees installed DRU/board sizing rules
    # (e.g., track_width max) + strict_sizes + preserve_board_mins even when
    # repair_planes runs standalone without a forwarded sizing_config!
    config._wave86_strict_sizes = bool(strict_sizes or (min_track_width is not None and min_track_width >= track_width - 1e-6))
    config._wave86_preserve_board_mins = bool(preserve_board_mins)
    if getattr(config, 'rules', None) is None and (input_file or getattr(pcb_data, 'source_path', '')):
        try:
            from design_rules import DesignRules as _DR_RP_H5
            _dr_src_h5 = input_file or getattr(pcb_data, 'source_path', '')
            _dr_cu_h5 = list(
                getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
                or routing_layers or ('F.Cu', 'B.Cu')
            )
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _dr_obj_h5 = _DR_RP_H5.from_project(
                    pcb_data, _dr_src_h5,
                    copper_layers=_dr_cu_h5,
                )
            if _dr_obj_h5 is not None and (getattr(_dr_obj_h5, 'rules', None) or getattr(_dr_obj_h5, 'board_min', None)):
                config.rules = _dr_obj_h5
        except Exception as _dr_err_m5:
            # Codex P70-M5: authoritative rule-loading failure MUST fail closed!
            pcb_data.segments[:] = _orig_segments
            pcb_data.vias[:] = _orig_vias
            _set_last_unanchored_zone_anchor({
                'vias': [],
                'segments': [],
                'anchored_zones': [],
                'unresolved_zones': [],
                'ungradable_zones': [{
                    'net': ','.join(str(n) for n in (net_names or ())),
                    'layer': ','.join(str(l) for l in (plane_layers or ())),
                    'reason': f'rule_resolution_error: {type(_dr_err_m5).__name__}: {_dr_err_m5}',
                    'error': f'{type(_dr_err_m5).__name__}: {_dr_err_m5}',
                }],
            })
            if return_results:
                return (0, 0, [], [], [], [])
            return (0, 0)
    from kicad_dru import _project_stem as _rp_pstem_nc
    config._wave86_nc_resolved_for = (id(pcb_data), _rp_pstem_nc(input_file or getattr(pcb_data, 'source_path', '') or ''))
    from kicad_dru import stamp_net_clearance_ownership as _rp_stamp_nc_own
    _sp_c_raw, _sp_p_raw, _sp_p_stems = _rp_sc_nc_split if _rp_sc_nc_split else ({}, {}, {})
    _rp_caller_nc_own = _rp_rm_nc(dict(_sp_c_raw), _rp_sc_s2d) if _sp_c_raw else {}
    if sizing_config is None and _inh_nc_map:
        for _nk_o, _nv_o in _inh_nc_map.items():
            _prev_o = _rp_caller_nc_own.get(_nk_o)
            if _prev_o is None or _nv_o > _prev_o:
                _rp_caller_nc_own[_nk_o] = _nv_o
    if _rp_norm_nc is not None and not inherited_maps_from_sizing_config:
        for _nk_o, _nv_o in _rp_norm_nc.items():
            _prev_o = _rp_caller_nc_own.get(_nk_o)
            if _prev_o is None or _nv_o > _prev_o:
                _rp_caller_nc_own[_nk_o] = _nv_o
    _rp_dst_has_auth_pro_st = bool(isinstance(_rp_dst_snap, dict) and _rp_dst_snap.get('has_authoritative_nc'))
    _rp_pro_nc_own = dict(_rp_dst_nc_early) if _rp_dst_nc_early else {}
    _rp_pro_stems_own = {_pk_d: _rp_in_stem for _pk_d in _rp_pro_nc_own if _rp_in_stem}
    _rp_pro_stem_own = _rp_in_stem
    if _sp_p_raw:
        _sp_stems_d = _sp_p_stems if isinstance(_sp_p_stems, dict) else {}
        _raw_dst_snap_nc_rp = (
            dict(_rp_dst_snap.get('net_clearances') or {})
            if isinstance(_rp_dst_snap, dict) else {}
        )
        for _pk_raw, _pv_o in _sp_p_raw.items():
            _pk_o = _rp_sc_s2d.get(_pk_raw, _pk_raw) if _rp_sc_s2d is not None else _pk_raw
            _prev_po = _rp_pro_nc_own.get(_pk_o)
            _raw_dst_v_rp = _raw_dst_snap_nc_rp.get(_pk_o)
            if _prev_po is None or _pv_o > _prev_po:
                _rp_pro_nc_own[_pk_o] = _pv_o
            if _raw_dst_v_rp is None or _pv_o > float(_raw_dst_v_rp) + 1e-12:
                _orig_st = _sp_stems_d.get(_pk_raw) or str(getattr(sizing_config, '_wave86_nc_pro_stem', '') or '')
                if _orig_st:
                    _rp_pro_stems_own[_pk_o] = _orig_st
        if not _rp_dst_has_auth_pro_st:
            _any_st = next(iter(_rp_pro_stems_own.values()), '')
            if _any_st:
                _rp_pro_stem_own = _any_st
    _rp_stamp_nc_own(
        config,
        caller_nc=_rp_caller_nc_own,
        pro_nc=_rp_pro_nc_own,
        pro_stem=_rp_pro_stem_own,
        pro_stems=_rp_pro_stems_own,
    )
    _set_last_net_clearances_by_name(config.net_clearances_by_name(pcb_data.nets))
    # Publish the SAME map to the fill model (#483 item 5): KiCad refills a
    # zone at max(zone clearance, pairwise netclass), so on honor-classes
    # chains a looser foreign class carves copper the model would otherwise
    # predict as fill -- and every repair decision here (region discovery,
    # zone credit, dead-end anchors, the gate) reads that prediction. Must
    # precede every ZoneFillModel build on this board: models are cached.
    from plane_fill_model import set_board_net_clearances
    set_board_net_clearances(pcb_data, net_clearances)

    # NOTE: unlike batch_route, routing_layers here directly selects layers
    # region joins may PLACE copper on (not cost-driven), so no full-stack
    # append -- the default above is already the whole board, and the
    # off-layer via guard in build_base_obstacle_map/obstacle_cache covers
    # the explicit-subset case for via placement.
    print(f"Routing layers: {', '.join(routing_layers)}")

    # Issue #293 guard: snapshot every multi-pad SIGNAL net's connectivity so a
    # regression this repair pass causes (rip cascades, tap side effects) is
    # caught and reported loudly at the end instead of shipping silently. The
    # per-net union-find over the whole board costs well under a second.
    from check_connected import check_net_connectivity as _cnc293
    _zones_by_net_293: Dict[int, list] = {}
    for _z in (getattr(pcb_data, 'zones', None) or []):
        _zones_by_net_293.setdefault(_z.net_id, []).append(_z)
    _segs_293: Dict[int, list] = {}
    for _s in pcb_data.segments:
        _segs_293.setdefault(_s.net_id, []).append(_s)
    _vias_293: Dict[int, list] = {}
    for _v in pcb_data.vias:
        _vias_293.setdefault(_v.net_id, []).append(_v)
    _plane_net_ids = set(net_ids)
    _pre_connected_293 = set()
    for _nid, _pads in pcb_data.pads_by_net.items():
        if _nid in _plane_net_ids or len(_pads) < 2:
            continue
        if not (_segs_293.get(_nid) or _vias_293.get(_nid) or _zones_by_net_293.get(_nid)):
            continue  # unrouted before us; not ours to regress
        with _rp_pin_snap(pcb_data, _rp_dst_snap):
            _r = _cnc293(_nid, _segs_293.get(_nid, []), _vias_293.get(_nid, []),
                         _pads, _zones_by_net_293.get(_nid, []))
        if _r.get('connected'):
            _pre_connected_293.add(_nid)

    all_new_segments: List[Dict] = []
    all_new_vias: List[Dict] = []

    # #517 arm 2: per-run corridor-ghost registry (None unless the
    # KICAD_PLANE_RIP_SOFTBLOCK env knob is set; every consumer no-ops on
    # None, so the default path is untouched).
    _sb_mode = softblock_mode()
    corridor_ghosts = CorridorGhosts(_sb_mode) if _sb_mode else None
    if corridor_ghosts is not None:
        print(f"  (#517 corridor ghosts armed: {_sb_mode} mode)")

    # #517 instrumentation: which PASS placed each piece of this run's new
    # copper (pad-tap, region-join, partial-restore, reconnect, custody
    # restore), so a custody REFUSED-restore can name the occupier class
    # instead of just "copper routed meanwhile". Geometry-keyed (the same
    # copper exists as pcb_data objects and write-list dicts; rounding
    # matches consume_inner_strips). Anything unmatched is copper that
    # predates this run -- a refusal against THAT means the collision test
    # was conservative, itself a finding.
    _copper_provenance: Dict[tuple, str] = {}

    def _prov_seg(net_id, layer, sx, sy, ex, ey, tag):
        a = (round(sx, 3), round(sy, 3))
        b = (round(ex, 3), round(ey, 3))
        _copper_provenance[(net_id, layer, a, b)] = tag
        _copper_provenance[(net_id, layer, b, a)] = tag

    def _prov_via(net_id, x, y, tag):
        _copper_provenance[(net_id, round(x, 3), round(y, 3))] = tag

    def _prov_lookup(kind, obj):
        if kind == 'segment':
            return _copper_provenance.get(
                (obj.net_id, obj.layer,
                 (round(obj.start_x, 3), round(obj.start_y, 3)),
                 (round(obj.end_x, 3), round(obj.end_y, 3))),
                'pre-existing')
        return _copper_provenance.get(
            (obj.net_id, round(obj.x, 3), round(obj.y, 3)), 'pre-existing')

    file_strip_segments: List = []
    file_strip_vias: List = []

    def _consume_inner_strips(_rd, _label):
        # Shared with route_planes' GUI reconnect (#508 finding 1); see
        # plane_write_reconcile.consume_inner_strips for the full story.
        consume_inner_strips(_rd, all_new_segments, all_new_vias, pcb_data,
                             file_strip_segments, file_strip_vias, _label)

    all_debug_lines: List[str] = []
    total_routes = 0
    total_regions = 0
    total_vias = 0
    total_pads_unconnected = 0
    # Pads the repair taps are fill-unreachable BY DIAGNOSIS -- their tap
    # copper must never be removed by the graze/dead-end cleanup (whose
    # connectivity gate credits the pour OUTLINE and would grade the taps
    # redundant: Andy's bitaxe Q2 shredded-stub opens).
    _tapped_pads = []
    total_pads_repaired = 0
    failed_repair_pads: List[str] = []

    # Extract per-zone clearances and min_thickness from PCB file
    zone_props = extract_zone_properties(pcb_data)
    if verbose:
        print(f"Zone properties:")
        for (net, layer), props in zone_props.items():
            print(f"  {net} on {layer}: clearance={props['clearance']}mm, min_thickness={props['min_thickness']}mm")

    print(f"\n{'='*60}")
    print(f"Routing disconnected plane regions")
    print(f"{'='*60}")

    # Group zones by net - process each net once with all its zone layers
    unique_nets: Dict[int, Tuple[str, Set[str]]] = {}  # net_id -> (net_name, set of layers)
    for net_name, plane_layer, net_id in zip(net_names, plane_layers, net_ids):
        if net_id not in unique_nets:
            unique_nets[net_id] = (net_name, set())
        unique_nets[net_id][1].add(plane_layer)

    # Run-6 A5, warn-only here (MOVED: this ran BEFORE unique_nets existed,
    # so it raised NameError into the bare `except` below on every call and
    # the warning never once fired) (the repair legitimately runs mid-loop on
    # boards with known opens): every tap via this step adds shrinks a bare
    # pad's escape channel further, and tap fields are not rippable copper.
    try:
        from check_connected import bare_pad_nets
        _bare = bare_pad_nets(pcb_data, exclude_net_ids=set(unique_nets))
        if _bare:
            _bn = sorted(pcb_data.nets[i].name for i in _bare
                         if i in pcb_data.nets)
            print(f"  WARNING: {len(_bare)} net(s) still have >=2 pads and "
                  f"ZERO copper ({', '.join(_bn[:6])}"
                  f"{', ...' if len(_bn) > 6 else ''}) -- this step's tap "
                  f"vias will crowd their escape channels; route them first "
                  f"if their pads must connect (the pour is a one-way door "
                  f"for bare pads).")
    except Exception:
        pass


    # --reroute-ripped-nets is deprecated (issue #141 reverted). This step used to
    # rip signal blockers, route plane/pad repairs into the freed space, then
    # re-route the ripped nets -- but a ripped net that FAILED to re-route had its
    # ORIGINAL copper restored on top of whatever had meanwhile been routed through
    # its corridor, creating P-to-N shorts the obstacle map never saw (a restore
    # bypasses it). Rerouting is now left to a route.py pass run AFTER this step,
    # which handles rip-up/restore safely. We still rip blockers for pad repair and
    # leave them UNROUTED (stripped) for that route.py pass to reconnect.
    if reroute_ripped_nets:
        print("Note: --reroute-ripped-nets is deprecated and now a no-op. Ripped "
              "blocker nets are now reconnected in-run (restore-first, an "
              "end-of-run reconnect pass, and custody restore on failure); no "
              "separate route.py pass is needed.")
        reroute_ripped_nets = False

    # Plane nets are never ripped to clear a blocker (--rip-blocker-nets); only
    # signal nets are, and they are left unrouted for a subsequent route.py pass.
    plane_net_ids = set(unique_nets.keys())
    # #521: nets protected in the sibling .kicad_pro (length-matched groups,
    # routed diff pairs) and nets with KiCad-LOCKED copper join the never-rip
    # set -- a blocker rip here strips the net for a later generic route.py
    # reconnect, which cannot reproduce matching/coupling/hand-routing. (The
    # tap simply fails over its other candidates.)
    #
    # Fail SAFE (#1261 follow-up): this lookup used to sit in a bare
    # `except Exception: pass`, so a failure here silently left every net --
    # locked copper included -- a candidate blocker. If protection cannot be
    # read, say so and rip nothing this run (the tap fails over its other
    # candidates, as it does for a protected blocker).
    from protected_nets import protection_map
    _protection_read = True
    try:
        with _rp_pin_snap(pcb_data, _rp_dst_snap):
            _prot_names = protection_map(pcb_data)
    except Exception as e:
        _protection_read = False
        _prot_names = {}
        if rip_blocker_nets:
            print(f"  WARNING: net protection (#521: protected nets and "
                  f"KiCad-locked copper) could not be read "
                  f"({type(e).__name__}: {e}) -- NO blocker will be ripped "
                  f"this run")
    if _prot_names:
        _prot_ids = {nid for nid, n in pcb_data.nets.items()
                     if n.name in _prot_names}
        _prot_ids -= plane_net_ids
        if _prot_ids and rip_blocker_nets:
            _ex = sorted(pcb_data.nets[i].name for i in _prot_ids)[:4]
            print(f"  {len(_prot_ids)} PROTECTED net(s) excluded from blocker "
                  f"rip-up ({', '.join(_ex)}{'...' if len(_prot_ids) > 4 else ''})")
        plane_net_ids |= _prot_ids
    ripped_net_ids: List[int] = []
    # #517 arm 3 (#524 root cause): nets whose immediate reconnect SUCCEEDED
    # leave ripped_net_ids (they are no longer casualties) -- but their
    # ORIGINAL input copper was ripped and replaced by different copper, and
    # ripped_net_ids doubles as the writer's input-copper exclusion list.
    # Without this list the writer RESURRECTED the old copper at its old
    # coordinates alongside the new (file-only ghosts over corridors other
    # passes had since claimed: spartan6 885 DRC / 636 kicad-DRC, all
    # file-vs-board). Members are excluded at write exactly like ripped nets;
    # their live copper ships from the write list.
    inplace_reconnected_ids: List[int] = []
    # (net_id, kept_segs, kept_vias, dropped_count) for nets partially
    # restored by the success-path settle: input copper stripped at write,
    # kept pieces emitted as new copper (board==file), gap left for reconnect.
    partial_restores: List = []
    # Trace-to-existing-plane-copper reaches the full via-search radius
    # (max_search_radius, the --max-search-radius CLI value) so a boxed pad whose
    # nearest existing same-net via sits past a smaller cap is still reachable
    # (issue #180: castor_pollux U5.4's nearest GND via was at 4.62mm).
    # Without --rip-blocker-nets the trace step still runs at STRAP scale
    # (issue #349): an unconnected pad adjacent to an already-repaired same-net
    # pad straps to it instead of drilling another via, so a fine-pitch pad
    # cluster shares one via + short straps.
    distant_radius = (max_search_radius if rip_blocker_nets
                      else min(max_search_radius, defaults.PLANE_PAD_STRAP_RADIUS))

    # Per-net context captured at the round-1 region-join call, so the
    # post-reconnect pass below can re-run the join for a fill the reconnect
    # re-pinched (hex_gateway C201/C205 -- see the reconnect block).
    _round2_ctx: Dict[int, dict] = {}

    if _PLANE_REPAIR_ORDERING and repair_pads and unique_nets:
        # #517 arm 3 (#480): most-constrained-first NET order -- the net with
        # the most disconnected pads repairs first, while contested space is
        # emptiest. Deterministic: count desc, then net name.
        _ord_counts: Dict[int, int] = {}
        for _onid, (_onm, _olyrs) in unique_nets.items():
            try:
                with _rp_pin_snap(pcb_data, _rp_dst_snap):
                    _ord_counts[_onid] = len(find_unconnected_plane_pads(
                        pcb_data, _onid, _olyrs))
            except Exception:
                _ord_counts[_onid] = 0
        unique_nets = dict(sorted(
            unique_nets.items(),
            key=lambda kv: (-_ord_counts.get(kv[0], 0), kv[1][0])))
        print("  (#517 ordering: net repair order = "
              + ", ".join(f"{unique_nets[_n][0]}[{_ord_counts.get(_n, 0)}]"
                          for _n in unique_nets) + ")")

    def _reconnect_edge():
        """The copper-to-edge floor a reconnect sub-run routes at: the one this
        engine's own taps and joins route at (config.board_edge_clearance),
        never below the board's own rule (#338/#441). The sub-runs used to
        re-read the project alone, so an explicit --board-edge-clearance
        above the board's rule held this engine's copper but not the copper
        its reconnects laid (#1290)."""
        try:
            from fix_kicad_drc_settings import effective_board_edge_clearance
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _proj = effective_board_edge_clearance(input_file, 0.0)
        except Exception:
            _proj = 0.0
        return max(_proj, config.board_edge_clearance or 0.0)

    # The reconnect sub-runs keep this engine's resolved same-net pad via
    # clearance (#581); None lets them read the persisted record, as before.
    _reconnect_snpc = (config.same_net_pad_clearance
                       if config.same_net_pad_clearance > 0 else None)

    def _reconnect_ripped_now(_rip_ids):
        """#517 arm 3: reconnect the nets ripped for the tap that JUST
        committed, before any other pad, region join, or reconnect can claim
        their vacated corridors (the window-shrink half of the #480 knob).
        Successes leave ripped_net_ids -- their new copper enters the write
        list here; failures stay queued for the end-of-run reconnect and its
        custody. Mirrors the end-of-run batch: same batch_route call, same
        #513 width preservation, and same #338/#441 edge floor."""
        _names = [pcb_data.nets[_n].name for _n in _rip_ids
                  if _n in pcb_data.nets]
        if not _names:
            return
        print(f"    (#517 ordering: immediate reconnect of {len(_names)} "
              f"ripped net(s): {', '.join(_names)})")
        try:
            from route import batch_route
            _edge = _reconnect_edge()
            _pn = list(power_nets or [])
            _pw = list(power_nets_widths or [])
            if len(_pn) == len(_pw):
                from net_queries import matches_net_filter as _mnf517
                for _cnid in _rip_ids:
                    _cw = _input_net_widths.get(_cnid, 0.0)
                    _cn = (pcb_data.nets[_cnid].name
                           if _cnid in pcb_data.nets else None)
                    if not _cn or _cw <= (track_width or 0.0) + 1e-6:
                        continue
                    if _pn and _mnf517(_cn, _pn):
                        continue
                    _pn.append(_cn)
                    _pw.append(_cw)
            # The repair edited pcb_data's copper in place: invalidate what was
            # cached against it before the sub-run looks anything up (#1146 audit).
            bump_copper_epoch(pcb_data)
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _ok, _fail, _t, _rdata = batch_route(
                    input_file, "", _names,
                    layers=routing_layers,
                    track_width=track_width, clearance=clearance,
                    via_size=via_size, via_drill=via_drill,
                    grid_step=grid_step,
                    power_nets=_pn or None, power_nets_widths=_pw or None,
                    board_edge_clearance=_edge,
                    same_net_pad_clearance=_reconnect_snpc,
                    net_clearances=net_clearances,
                    layer_costs=(list(layer_costs) if layer_costs else None),  # #658 finalize sub-runs honor chain layer economics
                    hole_to_hole_clearance=hole_to_hole_clearance,
                    return_results=True, pcb_data=pcb_data,
                    keep_input_copper=True,
                    # #540 item 2: price the OTHER pending casualties' corridors
                    # (this batch's own nets excluded -- theirs to reclaim).
                    # #562 RE-ENTRY GUARD: batch_route's plane finalize calls THIS
                    # engine, so a sub-run that runs its own finalize recurses:
                    # finalize -> repair -> batch_route -> finalize -> ... (measured
                    # 57 levels on schoko, ~7 GB before the cap killed it). This
                    # sub-run is a repair DETAIL, not a chain step -- never finalize.
                    final_reconcile=False,
                    **_sub_run_kwargs(route_knobs, no_bga_zone, max_iterations,
                                      _ghost_kwargs(corridor_ghosts, _rip_ids)))

            for _r in _rdata.get('results', []):
                for _s in (_r.get('new_segments') or []):
                    all_new_segments.append(
                        {'start': (_s.start_x, _s.start_y),
                         'end': (_s.end_x, _s.end_y),
                         'width': _s.width, 'layer': _s.layer,
                         'net_id': _s.net_id})
                    _prov_seg(_s.net_id, _s.layer, _s.start_x, _s.start_y,
                              _s.end_x, _s.end_y, 'reconnect')
                for _v in (_r.get('new_vias') or []):
                    all_new_vias.append(
                        {'x': _v.x, 'y': _v.y, 'size': _v.size,
                         'drill': _v.drill, 'layers': _v.layers,
                         'net_id': _v.net_id,
                         'via_type': getattr(_v, 'via_type', 'through')})
                    _prov_via(_v.net_id, _v.x, _v.y, 'reconnect')
            for _v in (_rdata.get('all_swap_vias') or []):
                all_new_vias.append(
                    {'x': _v.x, 'y': _v.y, 'size': _v.size,
                     'drill': _v.drill, 'layers': _v.layers,
                     'net_id': _v.net_id,
                     'via_type': getattr(_v, 'via_type', 'through')})
                _prov_via(_v.net_id, _v.x, _v.y, 'reconnect')
            for _s in (_rdata.get('all_swap_segments') or []):
                all_new_segments.append(
                    {'start': (_s.start_x, _s.start_y),
                     'end': (_s.end_x, _s.end_y),
                     'width': _s.width, 'layer': _s.layer,
                     'net_id': _s.net_id})
                _prov_seg(_s.net_id, _s.layer, _s.start_x, _s.start_y,
                          _s.end_x, _s.end_y, 'reconnect')
            _consume_inner_strips(_rdata, "immediate-reconnect")
            # A net is done only if it is CONNECTED now (batch_route's own
            # success flag is not the arbiter -- #479's lesson).
            from check_connected import check_net_connectivity as _cnc517
            for _nid in list(_rip_ids):
                if _nid not in pcb_data.nets:
                    continue
                with _rp_pin_snap(pcb_data, _rp_dst_snap):
                    _r517 = _cnc517(
                        _nid,
                        [s for s in pcb_data.segments if s.net_id == _nid],
                        [v for v in pcb_data.vias if v.net_id == _nid],
                        pcb_data.pads_by_net.get(_nid, []),
                        [z for z in (getattr(pcb_data, 'zones', None) or [])
                         if z.net_id == _nid],
                        pcb_data=pcb_data)
                if _r517.get('connected'):
                    while _nid in ripped_net_ids:
                        ripped_net_ids.remove(_nid)
                    if _nid not in inplace_reconnected_ids:
                        # The writer must still strip this net's INPUT copper
                        # (ripped and replaced); see inplace_reconnected_ids.
                        inplace_reconnected_ids.append(_nid)
                    if corridor_ghosts is not None:
                        corridor_ghosts.drop_net(_nid)
                    print(f"    (#517 ordering: {pcb_data.nets[_nid].name} "
                          f"reconnected in place)")
        except Exception as _e:
            print(f"{RED}    immediate reconnect failed: {_e}{RESET}")
        finally:
            # The reconnect may have allocated rescue/base templates even if it
            # raised partway through (GitHub #45 / Codex M7). _cached_model keys
            # each zone by exact per-layer foreign copper, so untouched-layer
            # fill models stay valid and changed-layer models rebuild on demand.
            from memory_debug import release_ephemeral_caches as _rel_imm
            _rel_imm(pcb_data, clear_templates=True, clear_prox_caches=True,
                     clear_fill_models=False, clear_pcb_caches=False,
                     clear_pcb_heavy_maps_only=True, trim=True)

    for net_id, (net_name, net_zone_layers) in unique_nets.items():
        shared_maps = None
        plane_oracle = None
        base_obstacles = None
        layer_map = None
        _mbl612 = None
        if cancel_check and cancel_check():
            print("\nPlane repair cancelled")
            break
        # Build per-layer zone clearances for all layers with zones for this net
        # These are used in flood fill to determine what the zone fill connects
        zone_clearances: Dict[str, float] = {}
        for layer in net_zone_layers:
            zk = (net_name, layer)
            if zk in zone_props:
                zone_clearances[layer] = zone_props[zk]['clearance']

        # Use maximum clearance as fallback (per-layer clearances used in flood fill)
        max_zone_clearance = max(zone_clearances.values()) if zone_clearances else zone_clearance

        # Pick first zone layer as "primary" (for plane_layer_idx in routing)
        primary_layer = sorted(net_zone_layers)[0]
        # #612 gap 7: fill-model discovery is gated on the PRIMARY layer's
        # model, so an unmodelable first layer dropped the whole net to the
        # raster fallback even when the other poured layers modeled fine.
        # Prefer a layer whose model built (get_fill_models is cached, so
        # this costs no extra model builds).
        try:
            from plane_fill_model import get_fill_models as _gfm612
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _mbl612 = _gfm612(pcb_data, net_id)
            if _mbl612 and not _mbl612.get(primary_layer):
                _modeled = [l for l in sorted(net_zone_layers)
                            if _mbl612.get(l)]
                if _modeled:
                    print(f"  (#612: {primary_layer} has no usable fill "
                          f"model; using {_modeled[0]} as the primary "
                          f"analysis layer)")
                    primary_layer = _modeled[0]
        except Exception:
            pass
        finally:
            _mbl612 = None

        layers_str = ", ".join(sorted(net_zone_layers))
        clearances_str = ", ".join(f"{l}={zone_clearances.get(l, zone_clearance)}mm" for l in sorted(net_zone_layers))
        print(f"\n[{net_name}] on {layers_str} (clearances: {clearances_str}):")

        # Per-pad repair pass (issue #99): reconnect pads route_planes could
        # not via down to the plane. Runs before island repair so the new
        # vias participate in the region connectivity analysis.
        if repair_pads:
            if progress_callback:
                progress_callback(0, 0, f"{net_name}: checking pad-plane connections...")
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                unconnected = find_unconnected_plane_pads(pcb_data, net_id, net_zone_layers)
            total_pads_unconnected += len(unconnected)
            if not unconnected:
                print(f"  Pad repair: all {net_name} pads reach the plane")
            else:
                print(f"  Pad repair: {len(unconnected)} pad(s) with no connection to the {net_name} plane:")
                tap_config = replace(
                    config,
                    layers=routing_layers,
                    hole_to_hole_clearance=hole_to_hole_clearance
                )
                # Cross-pad via-obstacle-map reuse for this net's repair pass (#263).
                shared_maps = SharedViaMaps(pcb_data, net_id)
                # T6 mutual-floating-strap guard: components of this net's
                # copper, built ONCE (same union-find as check_connected) and
                # updated incrementally as taps commit. Tap targets not in the
                # MAIN plane component are rejected, so two pads can no longer
                # strap to each other's floating island and both report success.
                plane_oracle = PlaneComponentOracle(pcb_data, net_id)
                if plane_oracle.n_floating_items:
                    print(f"    (plane oracle: {plane_oracle.n_floating_items} "
                          f"floating same-net item(s) excluded as tap targets)")
                # #517 arm 3: under the ordering knob, pads run in two phases:
                # phase 1 tries every pad WITHOUT rips (free-space claims
                # first, none of them contested); pads that would need a rip
                # are deferred to phase 2, where each rip's nets reconnect
                # IMMEDIATELY after the tap commits, so at most one vacated
                # corridor is ever open. Default: single phase, rips inline
                # (allow_rip from the start), exactly the old loop.
                _pad_queue = [(p, l, not _PLANE_REPAIR_ORDERING)
                              for (p, l) in unconnected]
                _deferred_rip: List = []
                _phase2_immediate = False
                _phase_rip_ids: List[int] = []  # #540: phase rip history,
                #   kept even after a successful immediate reconnect
                _pr_idx = -1
                while _pad_queue or _deferred_rip:
                    if not _pad_queue:
                        _phase2_immediate = _PLANE_IMMEDIATE_RECONNECT or (
                            _PLANE_ADAPTIVE_RECONNECT
                            and len(_deferred_rip)
                            <= _PLANE_IMMEDIATE_MAX_PENDING)
                        _mode_note = ""
                        if _PLANE_ADAPTIVE_RECONNECT:
                            _mode_note = (" [adaptive: immediate]"
                                          if _phase2_immediate else
                                          " [adaptive: deferred to end batch]")
                        print(f"    (#517 ordering: phase 2 -- "
                              f"{len(_deferred_rip)} rip-requiring pad(s)"
                              f"{_mode_note})")
                        _pad_queue = [(p, l, True) for (p, l) in _deferred_rip]
                        _deferred_rip = []
                    pad, pad_layer, _allow_rip = _pad_queue.pop(0)
                    _pr_idx += 1
                    if cancel_check and cancel_check():
                        print("    (cancelled)")
                        break
                    _tapped_pads.append(pad)
                    if progress_callback:
                        progress_callback(_pr_idx + 1, len(unconnected),
                                          f"{net_name}: pad repair "
                                          f"{pad.component_ref}.{pad.pad_number}")
                    print(f"    Pad {pad.component_ref}.{pad.pad_number} ({pad_layer})...", end=" ", flush=True)
                    with _rp_pin_snap(pcb_data, _rp_dst_snap):
                        result = tap_pad_with_escalation(
                            pad, pad_layer, net_id, pcb_data, tap_config,
                            max_search_radius=max_search_radius,
                            via_size=via_size,
                            via_drill=via_drill,
                            verbose=verbose,
                            fine_for_all=True,  # last-resort repair: escalate every failed pad
                            distant_trace_radius=distant_radius,
                            shared_via_maps=shared_maps,
                            plane_oracle=plane_oracle,
                            corridor_ghosts=corridor_ghosts,
                            plane_tap=True)  # #1179
                    _rips_before = len(ripped_net_ids)
                    if (not result.success and rip_blocker_nets
                            and _protection_read):
                        if not _allow_rip:
                            # #517 arm 3 phase 1: this pad needs a rip --
                            # defer it so the free-space pads claim first and
                            # the rips run one-at-a-time with immediate
                            # reconnects in phase 2.
                            _deferred_rip.append((pad, pad_layer))
                            print("(needs rip - deferred to phase 2)")
                            continue
                        # Rip the signal net(s) blocking this pad's trace and retry
                        # (the ripped nets are re-routed after the repair pass).
                        with _rp_pin_snap(pcb_data, _rp_dst_snap):
                            rr = _tap_pad_with_ripup(
                                pad, pad_layer, net_id, pcb_data, tap_config, config,
                                max_search_radius, via_size, via_drill, max_rip_nets,
                                plane_net_ids, result, ripped_net_ids, verbose,
                                distant_trace_radius=distant_radius,
                                shared_via_maps=shared_maps,
                                partial_restores=(partial_restores
                                                  if _PLANE_PARTIAL_RESTORE
                                                  else None),
                                plane_oracle=plane_oracle,
                                corridor_ghosts=corridor_ghosts,
                                write_lists=(all_new_segments, all_new_vias))
                        if rr is not None:
                            result = rr
                    if result.success:
                        total_pads_repaired += 1
                        params_note = " [fine params]" if result.params_label == 'fine' else ""
                        new_via_objs = []
                        new_seg_objs = []
                        if result.via is not None:
                            all_new_vias.append(result.via)
                            total_vias += 1
                            new_via_objs.append(Via(
                                x=result.via['x'], y=result.via['y'],
                                size=result.via['size'], drill=result.via['drill'],
                                layers=['F.Cu', 'B.Cu'], net_id=net_id
                            ))
                            pcb_data.vias.append(new_via_objs[0])
                            where = f"placed via at ({result.via['x']:.2f}, {result.via['y']:.2f})"
                        else:
                            where = (f"reused via at ({result.reused_via_pos[0]:.2f}, "
                                     f"{result.reused_via_pos[1]:.2f})")
                        for s in result.segments:
                            all_new_segments.append(s)
                            seg_obj = Segment(
                                start_x=s['start'][0], start_y=s['start'][1],
                                end_x=s['end'][0], end_y=s['end'][1],
                                width=s['width'], layer=s['layer'], net_id=s['net_id']
                            )
                            new_seg_objs.append(seg_obj)
                            pcb_data.segments.append(seg_obj)
                        shared_maps.note_pass_copper(new_via_objs, new_seg_objs)
                        for _po in new_seg_objs:
                            _prov_seg(_po.net_id, _po.layer, _po.start_x,
                                      _po.start_y, _po.end_x, _po.end_y,
                                      'pad-tap')
                        for _po in new_via_objs:
                            _prov_via(_po.net_id, _po.x, _po.y, 'pad-tap')
                        # T6: this tap was oracle-verified to reach the main
                        # plane; credit its pad + copper so later pads may
                        # strap to them (transitive, no graph rebuild).
                        plane_oracle.note_tap_committed(pad, new_via_objs,
                                                        new_seg_objs)
                        from route_trace import plane_capture as _plane_capture
                        _plane_capture(pcb_data, 'plane-join', net_id, net_name)  # individual pad-tap frame
                        print(f"{GREEN}{where}, {len(result.segments)} trace segment(s){params_note}{RESET}")
                    else:
                        failed_repair_pads.append(f"{pad.component_ref}.{pad.pad_number} ({net_name})")
                        print(f"{RED}FAILED{RESET}")
                    if (_phase2_immediate and _allow_rip
                            and len(ripped_net_ids) > _rips_before
                            and (return_results or not dry_run)):
                        # #517 arm 3: this pad's rips (tap committed OR failed
                        # with unrestorable pieces) reconnect NOW, while their
                        # corridors are still exactly as the rip left them.
                        # #540: EXCEPT nets bus-coupled to a PENDING casualty
                        # (any phase's deferred batch) or to ANY net this
                        # phase already ripped -- an early sibling's
                        # reconnect locks the shared corridor against the
                        # rest, so coupled nets wait and negotiate it
                        # together in the end-of-run batch.
                        _newly = list(ripped_net_ids[_rips_before:])
                        _phase_rip_ids.extend(_newly)
                        _coupled = _corridor_coupled_ids(
                            _newly, set(ripped_net_ids) | set(_phase_rip_ids),
                            pcb_data)
                        if _coupled:
                            _cnames = sorted(
                                pcb_data.nets[_n].name for _n in _coupled
                                if _n in pcb_data.nets)
                            print(f"    (#540 coupling: deferred "
                                  f"{len(_coupled)} bus-coupled net(s) to end "
                                  f"batch: {', '.join(_cnames)})")
                        _uncoupled = [_n for _n in _newly
                                      if _n not in _coupled]
                        if _uncoupled:
                            _reconnect_ripped_now(_uncoupled)

        # Release per-net pad-repair whole-board SharedViaMaps and tap map cache
        # before building the region-join obstacle map (GitHub #45).
        if 'shared_maps' in locals() and shared_maps is not None:
            shared_maps.clear()
            shared_maps = None
        if 'plane_oracle' in locals():
            plane_oracle = None
        if isinstance(getattr(pcb_data, '__dict__', None), dict):
            pcb_data.__dict__.pop('_tap_map_cache', None)
            pcb_data.__dict__.pop('_tap_bi_elem_memo', None)

        # Build obstacle map for this net
        if progress_callback:
            progress_callback(0, 0, f"{net_name}: building obstacle map...")
        print(f"  Building obstacle map...", end=" ", flush=True)
        with _rp_pin_snap(pcb_data, _rp_dst_snap):
            base_obstacles, layer_map = build_base_obstacles(
                exclude_net_ids={net_id},
                routing_layers=routing_layers,
                pcb_data=pcb_data,
                config=config,
                # Base keep-outs use the min connection width; the widen step then
                # passes the extra half-width to the router, which now does an exact
                # swept-capsule clearance check (issues #156/#173), so a wide (e.g.
                # 0.4mm) connection's diagonal no longer grazes foreign copper.
                track_width=min_track_width,
                track_via_clearance=track_via_clearance,
                hole_to_hole_clearance=hole_to_hole_clearance,
                guard_track_width=max_track_width,
            )
        print("done")
        if corridor_ghosts is not None:
            # #517 arm 2: region-join straps were the second-largest occupier
            # of refused-restore corridors (140 items in the arm-1 histogram);
            # steer them away from every corridor vacated so far.
            corridor_ghosts.merge_into_routing_map(base_obstacles, config,
                                                   layer_map)

        _round2_ctx[net_id] = {
            'net_name': net_name, 'primary_layer': primary_layer,
            'zone_bounds': zone_bounds, 'net_zone_layers': net_zone_layers,
            'zone_clearances': zone_clearances,
            'max_zone_clearance': max_zone_clearance,
        }
        with _rp_pin_snap(pcb_data, _rp_dst_snap):
            region_segments, region_vias, routes_added, route_paths, _ = route_disconnected_regions(
                net_id=net_id,
                net_name=net_name,
                plane_layer=primary_layer,
                zone_bounds=zone_bounds,
                pcb_data=pcb_data,
                config=config,
                base_obstacles=base_obstacles,
                layer_map=layer_map,
                zone_clearance=max_zone_clearance,
                max_track_width=max_track_width,
                min_track_width=min_track_width,
                track_via_clearance=track_via_clearance,
                hole_to_hole_clearance=hole_to_hole_clearance,
                analysis_grid_step=analysis_grid_step,
                max_iterations=max_iterations,
                verbose=verbose,
                zone_layers=net_zone_layers,
                zone_clearances=zone_clearances,
                progress_callback=progress_callback,
                cancel_check=cancel_check
            )

        def _absorb_join(region_segments, region_vias, routes_added,
                         route_paths):
            """Book a route_disconnected_regions result: write-lists, totals,
            debug lines, and pcb_data (so subsequent nets/joins see the new
            copper as obstacles). Shared by the primary join call and the
            #611 per-layer follow-ups."""
            nonlocal total_routes, total_regions, total_vias
            if region_segments or region_vias:
                from plane_region_connector import validate_copper_against_rules as _val_aj_cu
                _aj_ok, _aj_why = _val_aj_cu(
                    region_segments, region_vias, config, pcb_data,
                    strict_sizes=bool(getattr(config, '_wave86_strict_sizes', False)),
                    preserve_board_mins=bool(getattr(config, '_wave86_preserve_board_mins', False)),
                    pre_segments=pcb_data.segments,
                    pre_vias=pcb_data.vias,
                    requested_min_width=min_track_width,
                )
                if not _aj_ok:
                    print(f"  [{net_name}] region-join copper rejected by DRU/rule gate ({_aj_why})")
                    return
            all_new_segments.extend(region_segments)
            all_new_vias.extend(region_vias)
            total_routes += routes_added
            total_regions += routes_added + 1  # N routes connect N+1 regions
            total_vias += len(region_vias)

            # Generate debug lines for this net's routes (on User.4)
            if debug_lines and route_paths:
                for route_path in route_paths:
                    for i in range(len(route_path) - 1):
                        p1, p2 = route_path[i], route_path[i + 1]
                        all_debug_lines.append(generate_gr_line_sexpr(p1, p2, 0.1, "User.4"))

            for s in region_segments:
                start = s['start']
                end = s['end']
                pcb_data.segments.append(Segment(
                    start_x=start[0], start_y=start[1],
                    end_x=end[0], end_y=end[1],
                    width=s['width'], layer=s['layer'], net_id=s['net_id']
                ))
                _prov_seg(s['net_id'], s['layer'], start[0], start[1],
                          end[0], end[1], 'region-join')

            for v in region_vias:
                pcb_data.vias.append(Via(
                    x=v['x'], y=v['y'],
                    size=v['size'], drill=v['drill'],
                    layers=['F.Cu', 'B.Cu'],  # Through-hole vias
                    net_id=v['net_id']
                ))
                _prov_via(v['net_id'], v['x'], v['y'], 'region-join')
            from route_trace import plane_capture as _plane_capture
            _plane_capture(pcb_data, 'plane-join', net_id, net_name)  # individual region-join frame

        if routes_added > 0:
            _absorb_join(region_segments, region_vias, routes_added,
                         route_paths)

        # #611: kept islands on NON-primary poured layers cannot be joined
        # from the primary call -- its join seeds and fill-material checks
        # are plane_layer-scoped -- so re-run discovery+join once per
        # flagged layer with THAT layer primary. This is the cheap, exact
        # fix; the post-write kicad-cli oracle stays the last resort. The
        # kept island becomes an ordinary primary-layer orphan region in the
        # follow-up (join-eligible at any size >= the 1 mm^2 kept floor).
        _kept611 = getattr(find_disconnected_zone_regions,
                           '_last_kept_unjoined', (0, 0.0, (), ()))
        for _flayer in [l for l in _kept611[2] if l != primary_layer]:
            if cancel_check and cancel_check():
                break
            print(f"  #611 follow-up join with {_flayer} primary "
                  f"(kept island(s) reported there):")
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _fsegs, _fvias, _fadd, _fpaths, _ = route_disconnected_regions(
                    net_id=net_id,
                    net_name=net_name,
                    plane_layer=_flayer,
                    zone_bounds=zone_bounds,
                    pcb_data=pcb_data,
                    config=config,
                    base_obstacles=base_obstacles,
                    layer_map=layer_map,
                    zone_clearance=max_zone_clearance,
                    max_track_width=max_track_width,
                    min_track_width=min_track_width,
                    track_via_clearance=track_via_clearance,
                    hole_to_hole_clearance=hole_to_hole_clearance,
                    analysis_grid_step=analysis_grid_step,
                    max_iterations=max_iterations,
                    verbose=verbose,
                    zone_layers=net_zone_layers,
                    zone_clearances=zone_clearances,
                    progress_callback=progress_callback,
                    cancel_check=cancel_check,
                    split_report=False)
            if _fadd > 0:
                _absorb_join(_fsegs, _fvias, _fadd, _fpaths)
        # Drop this net's whole-board obstacle map before the next net or
        # post-loop phases allocate their own maps (GitHub #45 / Codex M2).
        base_obstacles = None
        layer_map = None

    # Partial restores: emit kept pieces as new copper and strip the nets'
    # input copper (replacement semantics -- same as route_planes b2557cd).
    # A net can be partially restored more than once (re-ripped by a later
    # pad); only its LATEST kept-set is live in pcb_data -- emitting earlier
    # sets would duplicate copper (the route_planes stale-emission bug).
    _latest: Dict[int, tuple] = {}
    for _entry in partial_restores:
        _latest[_entry[0]] = _entry
    # A net re-ripped later and left FULLY ripped must not emit its stale
    # earlier kept-set: full rip wins (it is in ripped_net_ids, zero copper).
    for _rid in ripped_net_ids:
        _latest.pop(_rid, None)
    partial_ids: List[int] = []
    # Keep a handle on exactly the dicts emitted here: the reconnect below can
    # re-route a partially-restored net and DELETE this copper from pcb_data,
    # after which the write list must not still carry it (see the
    # reconciliation after the reconnect).
    _partial_emitted_segs: List[Dict] = []
    _partial_emitted_vias: List[Dict] = []
    for _pid, _ksegs, _kvias, _dropped in _latest.values():
        if _pid not in partial_ids:
            partial_ids.append(_pid)
        for _ks in _ksegs:
            _d = {'start': (_ks.start_x, _ks.start_y),
                  'end': (_ks.end_x, _ks.end_y),
                  'width': _ks.width, 'layer': _ks.layer,
                  'net_id': _pid}
            all_new_segments.append(_d)
            _partial_emitted_segs.append(_d)
            _prov_seg(_pid, _ks.layer, _ks.start_x, _ks.start_y,
                      _ks.end_x, _ks.end_y, 'partial-restore')
        for _kv in _kvias:
            _d = {'x': _kv.x, 'y': _kv.y, 'size': _kv.size,
                  'drill': _kv.drill, 'layers': _kv.layers,
                  'net_id': _pid,
                  'via_type': getattr(_kv, 'via_type', 'through')}
            all_new_vias.append(_d)
            _partial_emitted_vias.append(_d)
            _prov_via(_pid, _kv.x, _kv.y, 'partial-restore')

    # The ripped signal nets' old copper is excluded from the OUTPUT but still
    # sits in pcb_data here (stripped only at write time). Drop it before the
    # reconnect and the fill-aware sweep so both see the same obstacles as the
    # written board -- else a via site that is clear in the output looks
    # blocked and the pad is wrongly left floating.
    if ripped_net_ids:
        pcb_data.segments = [s for s in pcb_data.segments
                             if s.net_id not in ripped_net_ids]
        pcb_data.vias = [v for v in pcb_data.vias if v.net_id not in ripped_net_ids]

    # Route trace (#482): the island-join tracks/vias added and blocker copper
    # ripped by the per-net repair pass above.
    if _ptrace is not None:
        _ptrace.capture(pcb_data, 'plane-join')

    # #347 (core1106 CLK1P): a net ripped or partially dropped for a pad
    # repair must not depend on a LATER chain step existing to reconnect it --
    # self-run the standard route.py reconnect scoped to this run's own
    # casualties, IN MEMORY, for BOTH fronts. It runs BEFORE the final
    # fill-aware verification below on purpose: the reconnect can re-route a
    # ripped blocker back down the very corridor it was ripped from,
    # re-pinching a plane island the earlier per-pad checks had just passed
    # (hex_gateway C201/C205 shipped stranded behind a "9/10 reconnected"
    # report) -- the sweep below must verify, and repair, the fill AGAINST the
    # reconnected copper.
    global LAST_RIPPED_RECONNECT
    LAST_RIPPED_RECONNECT = None
    _casualties = list(dict.fromkeys(ripped_net_ids + partial_ids))
    # GUI passes dry_run=True meaning 'no file write'; routing already
    # happened, so the in-memory reconnect still runs (return_results). A CLI
    # --dry-run skips it.
    if _casualties and (return_results or not dry_run):
        if _PLANE_RESTORE_FIRST and _casualties:
            # #517 arm 4: BEFORE re-routing, try the cheapest reconnect there
            # is -- put each casualty's ORIGINAL copper back verbatim where its
            # corridor is still free (the rip cleared space for a tap; if the
            # tap's copper does not actually conflict with the original run,
            # nothing ever needed to move). Collision-checked with the shared
            # #134 primitive; conflicting nets fall through to the re-route
            # exactly as before. Runs at reconnect time, not end-of-run like
            # custody, so other casualties' re-routes cannot claim the
            # corridor first.
            _rf = {'restored': 0, 'blocked': 0}
            from rip_up_reroute import _saved_route_collides as _src517
            for _cid in list(_casualties):
                if _cid in partial_ids or _cid not in pcb_data.nets:
                    continue  # partial kept-sets restore via their own channel
                _osegs4 = [s for s in _orig_segments if s.net_id == _cid]
                _ovias4 = [v for v in _orig_vias if v.net_id == _cid]
                if not _osegs4 and not _ovias4:
                    continue
                if _src517({'new_segments': _osegs4, 'new_vias': _ovias4},
                           pcb_data, [_cid], clearance, config=config):
                    _rf['blocked'] += 1
                    continue
                pcb_data.segments.extend(_osegs4)
                pcb_data.vias.extend(_ovias4)
                for _po in _osegs4:
                    _prov_seg(_po.net_id, _po.layer, _po.start_x, _po.start_y,
                              _po.end_x, _po.end_y, 'restore-first')
                for _po in _ovias4:
                    _prov_via(_po.net_id, _po.x, _po.y, 'restore-first')
                while _cid in ripped_net_ids:
                    ripped_net_ids.remove(_cid)
                while _cid in inplace_reconnected_ids:
                    # Original copper is back verbatim; the writer must keep
                    # the input text, not strip it (#524 resurrection guard).
                    inplace_reconnected_ids.remove(_cid)
                _casualties.remove(_cid)
                if corridor_ghosts is not None:
                    corridor_ghosts.drop_net(_cid)
                _rf['restored'] += 1
                print(f"  (#517 restore-first: {pcb_data.nets[_cid].name} "
                      f"identity-restored, corridor still free)")
            if _rf['restored'] or _rf['blocked']:
                print(f"  (#517 restore-first: {_rf['restored']} restored "
                      f"verbatim, {_rf['blocked']} corridor(s) occupied -> "
                      f"re-route)")

        _cnames = [pcb_data.nets[n].name for n in _casualties if n in pcb_data.nets]
        if _cnames:
            print(f"\nReconnecting {len(_cnames)} net(s) this run ripped for pad "
                  f"repairs: {', '.join(_cnames)}")
            if progress_callback:
                progress_callback(0, 0, f"Reconnecting {len(_cnames)} ripped net(s)...")
            try:
                from route import batch_route
                # #338/#441/#1290: the floor this engine's own copper routes
                # at, never below the ORIGINAL input's rule (the output
                # board's sibling .kicad_pro may not exist yet).
                _edge = _reconnect_edge()
                # #513 item 5: re-route each ripped net at the width it ARRIVED
                # with (snapshotted before any rip), not this invocation's
                # default -- a repair retry that omitted --power-nets used to
                # silently drop a 1.5mm power net to the 0.25 default (nascom
                # VCC). A caller-supplied --power-nets entry for the net wins.
                _pn = list(power_nets or [])
                _pw = list(power_nets_widths or [])
                if len(_pn) == len(_pw):  # only merge when the pair is coherent
                    from net_queries import matches_net_filter as _mnf513
                    for _cnid in _casualties:
                        _cw = _input_net_widths.get(_cnid, 0.0)
                        _cn = (pcb_data.nets[_cnid].name
                               if _cnid in pcb_data.nets else None)
                        if not _cn or _cw <= (track_width or 0.0) + 1e-6:
                            continue
                        if _pn and _mnf513(_cn, _pn):
                            continue  # explicit power width wins
                        _pn.append(_cn)
                        _pw.append(_cw)
                        print(f"  Preserving routed width {_cw}mm for ripped "
                              f"net {_cn} across the reconnect (this run's "
                              f"default is {track_width}mm)")
                # The repair edited pcb_data's copper in place: invalidate what was
                # cached against it before the sub-run looks anything up (#1146 audit).
                bump_copper_epoch(pcb_data)
                with _rp_pin_snap(pcb_data, _rp_dst_snap):
                    _ok, _fail, _t, _rdata = batch_route(
                        input_file, "", _cnames,
                        layers=routing_layers,
                        track_width=track_width, clearance=clearance,
                        via_size=via_size, via_drill=via_drill,
                        grid_step=grid_step,
                        power_nets=_pn or None, power_nets_widths=_pw or None,
                        board_edge_clearance=_edge,
                        same_net_pad_clearance=_reconnect_snpc,
                        # #434: forward the map resolved from the ORIGINAL input's
                        # project (batch_route's own auto-read would find no
                        # netclasses next to a not-yet-written output).
                        net_clearances=net_clearances,
                        layer_costs=(list(layer_costs) if layer_costs else None),  # #658 finalize sub-runs honor chain layer economics
                        hole_to_hole_clearance=hole_to_hole_clearance,
                        # #527: forward progress/cancel -- a multi-net reconnect
                        # used to run minutes behind one static message.
                        progress_callback=(
                            (lambda c, t, m: progress_callback(
                                c, t, f"Reconnect: {m}"))
                            if progress_callback else None),
                        cancel_check=cancel_check,
                        return_results=True, pcb_data=pcb_data,
                        keep_input_copper=True,
                        # #540 item 2: the end-of-run batch routes the casualties
                        # themselves, so only ghosts NOT in this batch remain --
                        # normally none, but a cancel/partial path can leave some.
                        # #562 RE-ENTRY GUARD: batch_route's plane finalize calls THIS
                        # engine, so a sub-run that runs its own finalize recurses:
                        # finalize -> repair -> batch_route -> finalize -> ... (measured
                        # 57 levels on schoko, ~7 GB before the cap killed it). This
                        # sub-run is a repair DETAIL, not a chain step -- never finalize.
                        final_reconcile=False,
                        **_sub_run_kwargs(route_knobs, no_bga_zone, max_iterations,
                                          _ghost_kwargs(corridor_ghosts, _casualties)))

                def _sd(_s):
                    return {'start': (_s.start_x, _s.start_y),
                            'end': (_s.end_x, _s.end_y),
                            'width': _s.width, 'layer': _s.layer,
                            'net_id': _s.net_id}

                def _vd(_v):
                    return {'x': _v.x, 'y': _v.y, 'size': _v.size,
                            'drill': _v.drill, 'layers': _v.layers,
                            'net_id': _v.net_id,
                            'via_type': getattr(_v, 'via_type', 'through')}
                for _r in _rdata.get('results', []):
                    for _s in (_r.get('new_segments') or []):
                        all_new_segments.append(_sd(_s))
                        _prov_seg(_s.net_id, _s.layer, _s.start_x, _s.start_y,
                                  _s.end_x, _s.end_y, 'reconnect')
                    for _v in (_r.get('new_vias') or []):
                        all_new_vias.append(_vd(_v))
                        _prov_via(_v.net_id, _v.x, _v.y, 'reconnect')
                for _v in (_rdata.get('all_swap_vias') or []):
                    all_new_vias.append(_vd(_v))
                    _prov_via(_v.net_id, _v.x, _v.y, 'reconnect')
                for _s in (_rdata.get('all_swap_segments') or []):
                    all_new_segments.append(_sd(_s))
                    _prov_seg(_s.net_id, _s.layer, _s.start_x, _s.start_y,
                              _s.end_x, _s.end_y, 'reconnect')
                _consume_inner_strips(_rdata, "reconnect")
                # The reconnect mutated copper, and the plane fill models are
                # cached on pcb_data (they subtract foreign-copper halos, so a
                # reconnected blocker can re-pinch a fill they no longer see).
                # Drop the cache so the fill-aware sweep below re-checks
                # against the REAL post-reconnect fill -- without this the
                # sweep passed C201/C205 on hex_gateway while the written
                # board had them stranded on a re-severed island.
                try:
                    from plane_fill_model import _CACHE_ATTR as _PFM_CACHE
                    if hasattr(pcb_data, _PFM_CACHE):
                        delattr(pcb_data, _PFM_CACHE)
                except Exception:
                    pass
                LAST_RIPPED_RECONNECT = {'nets': _cnames,
                                         'successful': _ok, 'failed': _fail}
                if _fail:
                    print(f"{RED}  {_fail} ripped net(s) could NOT be reconnected"
                          f"{RESET}")
            except Exception as _e:
                print(f"{RED}  ripped-net reconnect pass failed: {_e}{RESET}")
            finally:
                # Always release nested batch_route caches even on exception
                # (GitHub #45 / Codex M7).
                from memory_debug import release_ephemeral_caches as _rel_cas
                _rel_cas(pcb_data, clear_templates=True, clear_prox_caches=True,
                         clear_fill_models=True, clear_fill_static_base=False,
                         clear_pcb_caches=False, clear_pcb_heavy_maps_only=True, trim=True)

            # RESTORE-ON-FAILURE custody (#88 for the repair front): a ripped
            # net whose reconnect failed must get its ORIGINAL copper back --
            # shipping the partial reroute is strictly worse than the input
            # (quickfeather /PDM.DATA: ripped for a pad repair, reconnect
            # failed at R33, shipped broken behind a log line). In-memory and
            # BEFORE the fill-aware sweep/gate, so every later check sees the
            # true board. The restored net's conflicting NEW repair copper is
            # dropped (the rip existed to clear that corridor); its pad may
            # then re-grade disconnected -- the honest pre-existing state.
            _still_open = []
            _custody_check_ids = list(dict.fromkeys(
                list(_casualties) + list(inplace_reconnected_ids)))
            for _cid in _custody_check_ids:
                if _cid in pcb_data.nets:
                    from check_connected import check_net_connectivity as _cnc_r
                    with _rp_pin_snap(pcb_data, _rp_dst_snap):
                        _rr = _cnc_r(_cid,
                                     [s for s in pcb_data.segments
                                      if s.net_id == _cid],
                                     [v for v in pcb_data.vias if v.net_id == _cid],
                                     pcb_data.pads_by_net.get(_cid, []),
                                     [z for z in (getattr(pcb_data, 'zones', None)
                                                  or []) if z.net_id == _cid],
                                     pcb_data=pcb_data)
                    if not _rr.get('connected'):
                        _still_open.append(_cid)
            if _still_open:
                # Per-NET try (#509 part 3): the catch used to wrap the whole
                # pass, so one bad net abandoned custody for every other one --
                # and the run still exited rc=0 with only a red line to show
                # for it. A dict/object mix-up in this block silently disabled
                # custody across two full A/B arms and read as "no conflicts
                # arose" (RESTORED=0 REFUSED=0 is indistinguishable from
                # nothing-to-do). route.py's equivalent restore path has NO
                # blanket catch at all and fails loudly; scope it tightly here
                # and always report a tally so a zero is never ambiguous.
                _cust = {'restored': 0, 'refused': 0, 'errored': 0}
                # In-memory snapshot, NOT parse_kicad_pcb(input_file): the
                # GUI's input_file is stale on disk (#493 item 3).
                for _cid in list(_still_open):
                  try:
                      _osegs = [s for s in _orig_segments
                                if s.net_id == _cid]
                      _ovias = [v for v in _orig_vias if v.net_id == _cid]
                      if not _osegs and not _ovias:
                          continue  # nothing to restore
                      _nm = pcb_data.nets[_cid].name \
                          if _cid in pcb_data.nets else f"net_{_cid}"
                      # REFUSE, do not displace (#509 part 1). route.py
                      # brackets rip and restore inside ONE attempt
                      # (single_ended_loop `rips = []` ... `_restore_rips`),
                      # so nothing can move into the vacated corridor and its
                      # collision test is a documented backstop for a case
                      # that "cannot happen". Here the window spans the whole
                      # reconnect batch, so conflicts are routine -- and the
                      # old code resolved them by DELETING the other net's
                      # copper, destroying a route that SUCCEEDED in order to
                      # reinstate one that FAILED. Refuse instead and leave
                      # the net unrouted, exactly as restore_net does via
                      # refused_sink: unrouted beats shorted. Refusing is
                      # safe even when the test is conservative; deleting is
                      # not.
                      #
                      # Test with the SHARED #134 primitive (#509 part 2),
                      # not a local endpoint-sampling copy: the old _collides
                      # measured only the candidate's ENDPOINTS against the
                      # restored segments, so two tracks crossing at right
                      # angles -- both endpoints far apart, intersecting dead
                      # centre -- passed it (spartan6_6layer GPIO-N22 x
                      # GPIO-P20: endpoints 1.600/0.400 vs a 0.230 rule,
                      # true crossing 0.000). It also tested only a
                      # segment's START point against restored vias.
                      from rip_up_reroute import _saved_route_colliders
                      _culprits = _saved_route_colliders(
                          {'new_segments': _osegs, 'new_vias': _ovias},
                          pcb_data, [_cid], clearance, config=config)
                      if _culprits:
                          print(f"  {YELLOW}REFUSED restore of {_nm}: copper "
                                f"routed meanwhile occupies its corridor; "
                                f"left unrouted rather than displacing it"
                                f"{RESET}")
                          # #517: name the pass that placed the occupying
                          # copper -- residual refusals point at the next
                          # custody lever. 'pre-existing' means the collision
                          # test flagged copper this run never touched (a
                          # conservative-test finding, not an occupier).
                          _attr: Dict[tuple, int] = {}
                          for _kind, _obj in _culprits:
                              _tag = _prov_lookup(_kind, _obj)
                              _onm = (pcb_data.nets[_obj.net_id].name
                                      if _obj.net_id in pcb_data.nets
                                      else f"net_{_obj.net_id}")
                              _k = (_tag, _onm)
                              _attr[_k] = _attr.get(_k, 0) + 1
                          _parts = [
                              f"{_t} {_n} x{_c}" for (_t, _n), _c in
                              sorted(_attr.items(), key=lambda kv: -kv[1])]
                          print(f"  {YELLOW}  occupied by: "
                                f"{'; '.join(_parts)}{RESET}")
                          _cust['refused'] += 1
                          # #1156 (#468, #655): refused WHOLE, but the escape
                          # stub that still clears comes back, so the net does
                          # not ship with less copper than it started with.
                          # glasgow's /IO_Banks/U5 was ripped whole for one
                          # +3V3 tap, its reconnect failed, this refusal fired,
                          # and it shipped with its BGA via-in-pad escape gone.
                          # Each stub item is tested on its own against the
                          # board as it is now; the net stays in the exclude
                          # lists, so the kept stub is written from the write
                          # lists, its via keeping its protection spec.
                          from rip_restore import _stub_subset, _copper_conflicts
                          _ss, _sv = _stub_subset(pcb_data, _cid, _osegs, _ovias)
                          _ss_ids = {id(_x) for _x in _ss}
                          _sv_ids = {id(_x) for _x in _sv}
                          _ordered_segs = list(_ss) + [
                              _x for _x in _osegs if id(_x) not in _ss_ids]
                          _ordered_vias = list(_sv) + [
                              _x for _x in _ovias if id(_x) not in _sv_ids]
                          _have_s = {id(_x) for _x in pcb_data.segments}
                          _have_v = {id(_x) for _x in pcb_data.vias}
                          _seen_seg_geom = {
                              (_s.layer,
                               tuple(sorted((
                                   (round(_s.start_x, 3), round(_s.start_y, 3)),
                                   (round(_s.end_x, 3), round(_s.end_y, 3)),
                               ))),
                               round(_s.width, 4))
                              for _s in pcb_data.segments if _s.net_id == _cid
                          }
                          _seen_via_geom = {
                              (round(_v.x, 3), round(_v.y, 3))
                              for _v in pcb_data.vias if _v.net_id == _cid
                          }
                          _ks = []
                          for _x in _ordered_segs:
                              if id(_x) in _have_s:
                                  continue
                              _sk = (_x.layer,
                                     tuple(sorted((
                                         (round(_x.start_x, 3), round(_x.start_y, 3)),
                                         (round(_x.end_x, 3), round(_x.end_y, 3)),
                                     ))),
                                     round(_x.width, 4))
                              if _sk in _seen_seg_geom:
                                  continue
                              if not _copper_conflicts(
                                      pcb_data, config, {_cid}, [_x], []):
                                  _seen_seg_geom.add(_sk)
                                  _ks.append(_x)
                          _kv = []
                          for _x in _ordered_vias:
                              if id(_x) in _have_v:
                                  continue
                              _vk = (round(_x.x, 3), round(_x.y, 3))
                              if _vk in _seen_via_geom:
                                  continue
                              if not _copper_conflicts(
                                      pcb_data, config, {_cid}, [], [_x]):
                                  _seen_via_geom.add(_vk)
                                  _kv.append(_x)
                          if _ks or _kv:
                              pcb_data.segments.extend(_ks)
                              pcb_data.vias.extend(_kv)
                              for _x in _ks:
                                  all_new_segments.append(
                                      {'start': (_x.start_x, _x.start_y),
                                       'end': (_x.end_x, _x.end_y),
                                       'width': _x.width, 'layer': _x.layer,
                                       'net_id': _x.net_id})
                                  _prov_seg(
                                      _x.net_id, _x.layer, _x.start_x,
                                      _x.start_y, _x.end_x, _x.end_y,
                                      'custody-stub' if id(_x) in _ss_ids
                                      else 'custody-piece')
                              for _x in _kv:
                                  all_new_vias.append(
                                      {'x': _x.x, 'y': _x.y, 'size': _x.size,
                                       'drill': _x.drill, 'layers': _x.layers,
                                       'net_id': _x.net_id,
                                       'via_type': getattr(_x, 'via_type',
                                                           'through'),
                                       'tenting_attrs': dict(
                                           getattr(_x, 'tenting_attrs', None)
                                           or {})})
                                  _prov_via(
                                      _x.net_id, _x.x, _x.y,
                                      'custody-stub' if id(_x) in _sv_ids
                                      else 'custody-piece')
                              _cust['stub'] = _cust.get('stub', 0) + 1
                              with _rp_pin_snap(pcb_data, _rp_dst_snap):
                                  _rr_piece = _cnc_r(
                                      _cid,
                                      [s for s in pcb_data.segments if s.net_id == _cid],
                                      [v for v in pcb_data.vias if v.net_id == _cid],
                                      pcb_data.pads_by_net.get(_cid, []),
                                      [z for z in (getattr(pcb_data, 'zones', None) or [])
                                       if z.net_id == _cid],
                                      pcb_data=pcb_data)
                              if _rr_piece.get('connected'):
                                  if _cid in _still_open:
                                      _still_open.remove(_cid)
                                  while _cid in ripped_net_ids:
                                      ripped_net_ids.remove(_cid)
                                  if _cid not in inplace_reconnected_ids:
                                      inplace_reconnected_ids.append(_cid)
                                  print(f"  {YELLOW}  kept {len(_ks)}/{len(_osegs)} seg(s), "
                                        f"{len(_kv)}/{len(_ovias)} via(s) via piece-level "
                                        f"custody restore (connected){RESET}")
                              else:
                                  print(f"  {YELLOW}  kept {len(_ks)}/{len(_osegs)} seg(s), "
                                        f"{len(_kv)}/{len(_ovias)} via(s) via piece-level "
                                        f"custody restore (#468){RESET}")
                          continue
                      # Corridor still clear: drop the failed reroute and
                      # reinstate the original (in-memory + write-list).
                      pcb_data.segments[:] = [
                          s for s in pcb_data.segments if s.net_id != _cid]
                      pcb_data.vias[:] = [
                          v for v in pcb_data.vias if v.net_id != _cid]
                      all_new_segments[:] = [
                          d for d in all_new_segments
                          if d.get('net_id') != _cid]
                      all_new_vias[:] = [
                          d for d in all_new_vias if d.get('net_id') != _cid]
                      # restore the originals in-memory; the writer keeps
                      # the file copper because the net leaves the exclude
                      # lists below
                      pcb_data.segments.extend(_osegs)
                      pcb_data.vias.extend(_ovias)
                      for _po in _osegs:
                          _prov_seg(_po.net_id, _po.layer, _po.start_x,
                                    _po.start_y, _po.end_x, _po.end_y,
                                    'custody-restore')
                      for _po in _ovias:
                          _prov_via(_po.net_id, _po.x, _po.y,
                                    'custody-restore')
                      for _lst in (ripped_net_ids, partial_ids,
                                   inplace_reconnected_ids):
                          while _cid in _lst:
                              _lst.remove(_cid)
                      _still_open.remove(_cid)
                      _cust['restored'] += 1
                      print(f"  {YELLOW}RESTORED {_nm}: reconnect failed; "
                            f"original copper reinstated{RESET}")
                  except Exception as _e:
                      _cust['errored'] += 1
                      print(f"{RED}  custody FAILED for "
                            f"{pcb_data.nets[_cid].name if _cid in pcb_data.nets else _cid}"
                            f": {_e}{RESET}")
                try:
                    from plane_fill_model import \
                        _CACHE_ATTR as _PFM_CACHE_R
                    if hasattr(pcb_data, _PFM_CACHE_R):
                        delattr(pcb_data, _PFM_CACHE_R)
                except Exception:
                    pass
                # Unconditional tally: without it a silent zero reads exactly
                # like "nothing to do" (#509 part 3).
                print(f"  custody: {_cust['restored']} restored, "
                      f"{_cust['refused']} refused, {_cust['errored']} errored "
                      f"of {len(_casualties)} casualty net(s)"
                      + (f"; {_cust['stub']} refused net(s) kept their escape "
                         f"stub" if _cust.get('stub') else ""))
                global LAST_RIPPED_CUSTODY
                LAST_RIPPED_CUSTODY = dict(_cust,
                                           casualties=len(_casualties))
            if _still_open:
                _report_unrouted_ripped_nets(pcb_data, _still_open)
            # A10: the still-open set is the run's real damage. Publish the
            # NAMES so the summary, the exit code and the ledger can all carry
            # it -- a count in a log line is not a verdict channel.
            global LAST_RIPPED_STILL_OPEN
            LAST_RIPPED_STILL_OPEN = [
                (pcb_data.nets[_cid].name if _cid in pcb_data.nets
                 else f"net_{_cid}") for _cid in _still_open]
            if corridor_ghosts is not None:
                # #517 arm 2: custody-defined lifetime -- a casualty that is
                # connected again (reconnected, or custody-restored) has real
                # copper as its own obstacle; its ghost would only repel the
                # fill-aware sweep below from a corridor that is no longer
                # vacated. Still-open nets keep their reservation through the
                # sweep.
                _open_set = set(_still_open)
                for _cid in _casualties:
                    if _cid not in _open_set:
                        corridor_ghosts.drop_net(_cid)

    # #524 second path: a FAILED immediate reconnect leaves its partial copper
    # in the write list; the end-of-run batch_route then rips that copper
    # INTERNALLY (its own rip/refuse machinery, invisible to the
    # _tap_pad_with_ripup purge), and LATER passes (graze/dead-end cleanup on
    # the failed nets' dangling fragments) withdraw yet more board copper --
    # while the write list still carries it (astro SDA x66 / +3.3V x230
    # file-only ghosts, drc 39/kdrc 27; residual x24/x115 when this ran only
    # once, post-custody). Reconcile the write list against the BOARD for
    # every net any rip/reconnect touched, IMMEDIATELY BEFORE EACH WRITE, so
    # no later withdrawal can slip past it. An emission with no matching
    # board copper is withdrawn copper and must not ship.
    _recon_scope_ids = (set(_casualties) | set(ripped_net_ids)
                        | set(inplace_reconnected_ids))

    def _reconcile_write_list_vs_board(_label):
        # COUNTED multiset, not a set: the immediate reconnect and the
        # end-of-run reconnect can emit the SAME copper twice (batch_route
        # re-reports adopted existing pieces of a re-routed net), and a
        # set-based keep let both copies ship while the board holds one
        # (astro +3.3V x115 / SDA x24 duplicate emissions).
        if not _recon_scope_ids:
            return
        from collections import Counter
        _board_segs = Counter()
        for _s in pcb_data.segments:
            if _s.net_id in _recon_scope_ids:
                _a = (round(_s.start_x, 3), round(_s.start_y, 3))
                _b = (round(_s.end_x, 3), round(_s.end_y, 3))
                _board_segs[(frozenset((_a, _b)), _s.layer, _s.net_id)] += 1
        _board_vias = Counter()
        for _v in pcb_data.vias:
            if _v.net_id in _recon_scope_ids:
                _board_vias[(round(_v.x, 3), round(_v.y, 3), _v.net_id)] += 1
        _gs, _gv = 0, 0
        _kept_s = []
        for _d in all_new_segments:
            if _d.get('net_id') in _recon_scope_ids:
                _a = (round(_d['start'][0], 3), round(_d['start'][1], 3))
                _b = (round(_d['end'][0], 3), round(_d['end'][1], 3))
                _k = (frozenset((_a, _b)), _d['layer'], _d['net_id'])
                if _board_segs.get(_k, 0) <= 0:
                    _gs += 1
                    continue
                _board_segs[_k] -= 1
            _kept_s.append(_d)
        _kept_v = []
        for _d in all_new_vias:
            if _d.get('net_id') in _recon_scope_ids:
                _k = (round(_d['x'], 3), round(_d['y'], 3), _d['net_id'])
                if _board_vias.get(_k, 0) <= 0:
                    _gv += 1
                    continue
                _board_vias[_k] -= 1
            _kept_v.append(_d)
        if _gs or _gv:
            all_new_segments[:] = _kept_s
            all_new_vias[:] = _kept_v
            print(f"  (#524 write-list reconcile [{_label}]: dropped {_gs} "
                  f"segment(s) and {_gv} via(s) withdrawn from the board "
                  f"or duplicated)")

    _reconcile_write_list_vs_board('post-custody')

    # A partial restore's kept-set is emitted into the write list ABOVE, before
    # the reconnect runs, and unconditionally. But the reconnect may RE-ROUTE
    # that same net (it is queued as a casualty) and delete the kept copper
    # from pcb_data -- and the write list still carried it, so the OUTPUT
    # shipped copper the router had legitimately withdrawn. #463
    # spartan6_6layer: /RAM/DDR-LDM was partially restored on In3.Cu, the
    # reconnect moved it to In1.Cu (solo source switch) and handed the corridor
    # to /RAM/DDR-D11, yet the stale In3.Cu run was still written -- a 0.220mm
    # COLLINEAR overlap between two different DDR nets, i.e. a hard short that
    # existed in no in-memory state, only in the file. The existing guards
    # cover a net re-ripped to a full rip, and an earlier kept-set superseded
    # by a later one; neither sees a reconnect reroute.
    #
    # pcb_data is authoritative once the reconnect and its restore-on-failure
    # custody have run: drop any emitted piece no longer live there. Pure
    # write-list filter -- no routing, no obstacle work, no new structures.
    # (Identity, not value: an equal-looking dict may be legitimate copper from
    # another pass. _stale_* holds the references while we filter, so the id()
    # keys cannot be recycled underneath us.)
    _n_s, _n_v, _names = drop_withdrawn_partial_restores(
        _partial_emitted_segs, _partial_emitted_vias,
        all_new_segments, all_new_vias, pcb_data)
    if _n_s or _n_v:
        print(f"  dropped {_n_s} stale partial-restore segment(s) and "
              f"{_n_v} via(s) the reconnect withdrew: {', '.join(_names)}")

    # Post-reconnect join round: the reconnect's copper subtracts from the
    # plane fill, so it can re-sever a region the round-1 joins had connected
    # (hex_gateway C201/C205: the reconnected blocker re-pinched their B.Cu
    # island) -- and a stranded REGION cannot be fixed by the per-pad via
    # sweep below (its forced vias land on the same island). Re-check each
    # plane net fill-aware and re-run the region join for the broken ones
    # against the post-reconnect obstacles. One bounded round: the join adds
    # only plane-net copper and rips nothing, so it cannot undo the reconnect.
    if _casualties and _round2_ctx and (return_results or not dry_run):
        from check_connected import check_net_connectivity as _cnc2
        _zbn: Dict[int, list] = {}
        for _z in (getattr(pcb_data, 'zones', None) or []):
            if getattr(_z, 'net_id', None) is not None:
                _zbn.setdefault(_z.net_id, []).append(_z)
        for _nid, _ctx in _round2_ctx.items():
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _res2 = _cnc2(_nid,
                              [s for s in pcb_data.segments if s.net_id == _nid],
                              [v for v in pcb_data.vias if v.net_id == _nid],
                              pcb_data.pads_by_net.get(_nid, []),
                              _zbn.get(_nid, []), pcb_data=pcb_data)
            if _res2.get('connected'):
                continue
            print(f"\n[{_ctx['net_name']}] fill re-pinched by the ripped-net "
                  f"reconnect -- re-running the region join:")
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _b2, _lm2 = build_base_obstacles(
                    exclude_net_ids={_nid},
                    routing_layers=routing_layers,
                    pcb_data=pcb_data,
                    config=config,
                    track_width=min_track_width,
                    track_via_clearance=track_via_clearance,
                    hole_to_hole_clearance=hole_to_hole_clearance)
            try:
                with _rp_pin_snap(pcb_data, _rp_dst_snap):
                    _rsegs, _rvias, _radd, _rpaths, _ = route_disconnected_regions(
                        net_id=_nid,
                        net_name=_ctx['net_name'],
                        plane_layer=_ctx['primary_layer'],
                        zone_bounds=_ctx['zone_bounds'],
                        pcb_data=pcb_data,
                        config=config,
                        base_obstacles=_b2,
                        layer_map=_lm2,
                        zone_clearance=_ctx['max_zone_clearance'],
                        max_track_width=max_track_width,
                        min_track_width=min_track_width,
                        track_via_clearance=track_via_clearance,
                        hole_to_hole_clearance=hole_to_hole_clearance,
                        analysis_grid_step=analysis_grid_step,
                        max_iterations=max_iterations,
                        verbose=verbose,
                        zone_layers=_ctx['net_zone_layers'],
                        zone_clearances=_ctx['zone_clearances'],
                        progress_callback=progress_callback,
                        cancel_check=cancel_check)
            finally:
                _b2 = None
                _lm2 = None
            if _radd > 0:
                all_new_segments.extend(_rsegs)
                all_new_vias.extend(_rvias)
                total_routes += _radd
                total_regions += _radd + 1
                total_vias += len(_rvias)
                for _s in _rsegs:
                    pcb_data.segments.append(Segment(
                        start_x=_s['start'][0], start_y=_s['start'][1],
                        end_x=_s['end'][0], end_y=_s['end'][1],
                        width=_s['width'], layer=_s['layer'],
                        net_id=_s['net_id']))
                for _v in _rvias:
                    pcb_data.vias.append(Via(
                        x=_v['x'], y=_v['y'], size=_v['size'],
                        drill=_v['drill'], layers=['F.Cu', 'B.Cu'],
                        net_id=_v['net_id']))
                # Round-2 copper is foreign to any OTHER plane net's fill:
                # refresh the models so the final sweep verifies real fills.
                try:
                    from plane_fill_model import _CACHE_ATTR as _PFM2
                    if hasattr(pcb_data, _PFM2):
                        delattr(pcb_data, _PFM2)
                except Exception:
                    pass

    # GUARANTEED JOIN (#479 duodyne): the join plan and the sweep both lean
    # on zone-fill MODELS (the 0.5mm analysis raster; the cached fill
    # validators), which can disagree with the real pour -- duodyne's raster
    # merged islands KiCad separates, so 20 pads shipped floating behind an
    # all-joins-OK report. Final gate, immune to that quantization: drop the
    # fill-model cache, re-run the AUTHORITATIVE pad union-find, and when a
    # plane net is still split, route it like any multipoint net with an
    # in-memory batch_route -- existing copper (fill, straps, barrels) is
    # terminal credit, so only the true gaps get MST edges. Then re-check
    # and report honestly.
    if repair_pads and (return_results or not dry_run):
        try:
            from plane_fill_model import _CACHE_ATTR as _PFM_CACHE3
            if hasattr(pcb_data, _PFM_CACHE3):
                delattr(pcb_data, _PFM_CACHE3)
        except Exception:
            pass
        from check_connected import check_net_connectivity as _cnc3
        _zbn3: Dict[int, list] = {}
        for _z in (getattr(pcb_data, 'zones', None) or []):
            if getattr(_z, 'net_id', None) is not None:
                _zbn3.setdefault(_z.net_id, []).append(_z)

        # Lazy KiCad-oracle verdict for the gate (see the consult below):
        # [None]=not yet queried, [False]=queried and unavailable, else the
        # link list. One query serves every gate net; a gate repair that
        # adds copper resets it.
        # [None] = NOT YET QUERIED. A cancelled query returns None too, which
        # made every later gate net re-query and re-print the SKIPPED line
        # (audit finding). _GATE_CANCELLED is a distinct sentinel so the
        # cancel is remembered once. Cosmetic-only (cancel short-circuits
        # before the expensive call), but the two states are not the same.
        _GATE_CANCELLED = object()
        _gate_oracle_links: list = [None]

        def _gate_oracle_query():
            import tempfile
            # A cancelled run does not get to spend another 300s here. Both
            # branches below shell out -- exact_unconnected via pcbnew's
            # ZONE_FILLER (EXACT_FILL_TIMEOUT 300s) and the kicad-cli fallback
            # via ORACLE_DRC_TIMEOUT (240s) -- and neither honours cancel_check,
            # because neither existed as a cancellation point. Measured: a
            # repair that cancelled cleanly at 45s then sat in a KiCad
            # exact_fill child until the EXTERNAL timeout killed it at 200s,
            # which handed back exactly the race the budget just won. The gate
            # is a verification pass, not a correctness one; skipping it leaves
            # the partial board written and gated by everything upstream.
            if cancel_check is not None and cancel_check():
                print("  guaranteed-join gate: SKIPPED (cancelled; the gate "
                      "oracle shells out and would overrun the budget)")
                return None
            try:
                _tmp = tempfile.NamedTemporaryFile(
                    suffix='.kicad_pcb', delete=False)
                _tmp.close()
                _nm10 = (pcb_data.net_id_to_name
                         if pcb_uses_name_nets(pcb_data)
                         else None)
                _reconcile_write_list_vs_board('pre-oracle')
                with _rp_pin_snap(pcb_data, _rp_dst_snap):
                    _write_output(input_file, _tmp.name, all_new_segments,
                                  all_new_vias, None,
                                  net_id_to_name=_nm10,
                                  exclude_net_ids=(ripped_net_ids + partial_ids
                                                   + inplace_reconnected_ids))
                _links = None
                # DETERMINISTIC gate source (#490): kicad-cli DRC's threaded
                # connectivity gives different link reports run-to-run on
                # marginal boards, and the gate's verdicts steer RIP
                # decisions -- the top chaos lever in the repair. pcbnew's
                # ZONE_FILLER is measured-deterministic; exact_unconnected
                # clusters its fill truth reproducibly.
                # KICAD_LEGACY_GATE_ORACLE=1 restores kicad-cli for A/B.
                if not env_knobs.LEGACY_GATE_ORACLE:
                    try:
                        from kicad_exact_fill import exact_unconnected
                        _gnames = [pcb_data.nets[g].name
                                   for g in unique_nets
                                   if g in pcb_data.nets]
                        _links = exact_unconnected(
                            _tmp.name, _gnames, project_from=input_file)
                    except Exception as _xe:
                        print(f"  (exact gate source failed: {_xe}; "
                              f"falling back to kicad-cli)")
                        _links = None
                if _links is None:
                    from kicad_oracle import (find_kicad_cli,
                                              kicad_unconnected)
                    _cli = find_kicad_cli()
                    if not _cli:
                        return False
                    _links = kicad_unconnected(_tmp.name, _cli)
                try:
                    os.unlink(_tmp.name)
                except OSError:
                    pass
                # The siblings the writer seeded (#513 item 12, #1286).
                from copy_board import SIBLING_EXTS
                for _ext in SIBLING_EXTS:
                    try:
                        os.unlink(os.path.splitext(_tmp.name)[0] + _ext)
                    except OSError:
                        pass
                return False if _links is None else _links
            except Exception as _oe:
                print(f"  (gate oracle unavailable: {_oe})")
                return False

        for _nid, (_nname, _nlayers) in unique_nets.items():
            def _check3(_n=_nid):
                with _rp_pin_snap(pcb_data, _rp_dst_snap):
                    return _cnc3(_n,
                                 [s for s in pcb_data.segments if s.net_id == _n],
                                 [v for v in pcb_data.vias if v.net_id == _n],
                                 pcb_data.pads_by_net.get(_n, []),
                                 _zbn3.get(_n, []), pcb_data=pcb_data)
            _r3 = _check3()
            if _r3.get('connected'):
                continue
            # ORACLE VERIFY (#quickfeather U6.29): our checker's fill model
            # has a ~0.05mm quantization floor -- a legal fill corridor
            # narrower than ~3 raster columns reads as a split that KiCad's
            # exact polygon fill does not have. Acting on such a phantom is
            # how healthy nets got ripped chasing repairs KiCad never asked
            # for. Before routing anything, write the CURRENT state to a
            # temp board and ask kicad-cli: if KiCad reports NO unconnected
            # links for this net, the split is model quantization -- skip.
            # Oracle unavailable (no kicad-cli / DRC failed) => behave as
            # before. One DRC serves all gate nets (cached until a gate
            # repair adds copper). KICAD_NO_GATE_ORACLE=1 disables for A/B.
            if not env_knobs.NO_GATE_ORACLE:
                if _gate_oracle_links[0] is None:
                    _q = _gate_oracle_query()
                    _gate_oracle_links[0] = (_GATE_CANCELLED if _q is None
                                             else _q)
                _gl = (None if _gate_oracle_links[0] is _GATE_CANCELLED
                       else _gate_oracle_links[0])
                if _gl is not False and _gl is not None:
                    _net_links = [lk for lk in _gl if lk[0] == _nname]
                    print(f"  [{_nname}] gate oracle: KiCad reports "
                          f"{len(_net_links)} unconnected link(s) for this "
                          f"net ({len(_gl)} total)")
                    if not _net_links:
                        print(f"  [{_nname}] guaranteed-join gate: checker "
                              f"finds {_r3.get('num_components')} "
                              f"component(s), but KiCad reports the net "
                              f"complete (fill-model quantization) -- "
                              f"skipping repair")
                        continue
            _ncomp = _r3.get('num_components')
            print(f"\n[{_nname}] guaranteed-join gate: authoritative check "
                  f"finds {_ncomp} component(s) after repair -- routing the "
                  f"remaining gaps as a multipoint net:")
            # Which pad groups stayed split tells us WHERE the join plan and
            # the checker disagree (model-vs-checker divergence is the gate's
            # whole reason to exist) -- summarize each residual component.
            _bycomp: Dict[int, list] = {}
            for _loc, _cid in (_r3.get('pad_components') or {}).items():
                _bycomp.setdefault(_cid, []).append(_loc)
            for _cid, _locs in sorted(_bycomp.items(),
                                      key=lambda kv: -len(kv[1]))[:10]:
                _sample = ', '.join(
                    f"{_l[3]}({_l[0]:.1f},{_l[1]:.1f})" for _l in _locs[:3])
                print(f"    group {_cid}: {len(_locs)} pad(s): {_sample}")
            if env_knobs.GATE_DEBUG:
                from plane_fill_model import get_fill_models as _gfm_dbg
                with _rp_pin_snap(pcb_data, _rp_dst_snap):
                    _mods = _gfm_dbg(pcb_data, _nid)
                for _cid, _locs in sorted(_bycomp.items(),
                                          key=lambda kv: -len(kv[1]))[1:8]:
                    _l = _locs[0]
                    _isl = None
                    for _lay, _ms in _mods.items():
                        for _m in _ms:
                            _c = _m.query_component(_l[0], _l[1], size=1.6)
                            if _c:
                                _isl = (_lay, id(_m) % 1000, _c)
                    print(f"      [dbg] {_l[3]}@({_l[0]:.2f},{_l[1]:.2f}) "
                          f"island={_isl}")
                    if _isl is None:
                        continue
                    _hits = 0
                    for _s in pcb_data.segments:
                        if _s.net_id != _nid or _s.layer != _isl[0]:
                            continue
                        for _ex, _ey in ((_s.start_x, _s.start_y),
                                         (_s.end_x, _s.end_y)):
                            for _m in _mods[_isl[0]]:
                                if (id(_m) % 1000 == _isl[1]
                                        and _m.query_component(
                                            _ex, _ey, size=_s.width) == _isl[2]):
                                    _hits += 1
                                    print(f"        seg-endpoint "
                                          f"({_ex:.2f},{_ey:.2f}) w={_s.width} "
                                          f"credits island")
                    if not _hits:
                        print(f"        NO segment endpoint credits island")
            if progress_callback:
                progress_callback(0, 0, f"{_nname}: joining remaining gaps...")
            import copy as _gj_copy
            from collections import Counter as _gj_Counter
            # Codex P72-H3, P72-H4, P72-H5: execute guaranteed-join on an isolated
            # working copy of pcb_data (deep-copying mutable segments, vias, zones,
            # footprints, pads, nets, board_info) so ANY in-place scalar/nested/non-copper
            # mutation or exception NEVER contaminates live pcb_data!
            def _gj_clone_pcb(_src_pcb):
                # Codex P72-H4 & P73-M1: comprehensively deep-clone EVERY mutable attribute
                # on `_src_pcb` (including `groups` and custom/extra attributes) with ZERO
                # shallow-copy fallback so non-deepcopyable state fails closed before routing!
                _EPHEMERAL_KEYS = frozenset((
                    '_pfm_copper_grid', '_pfm_copper_grid_epoch', '_fill_models',
                    '_zone_fill_models', '_copper_epoch', '_pob_cache',
                ))
                _IMMUTABLE_KEYS = frozenset((
                    '_wave86_raw_bytes', '_wave86_raw_digest', '_wave86_parse_opts',
                    '_wave86_pin_owner',
                ))
                _dst_pcb = _gj_copy.copy(_src_pcb)
                for _ca in _EPHEMERAL_KEYS:
                    if hasattr(_dst_pcb, _ca):
                        try:
                            delattr(_dst_pcb, _ca)
                        except Exception:
                            pass
                _memo = {}
                for _fa, _fv in list(getattr(_src_pcb, '__dict__', {}).items()):
                    if _fa in _EPHEMERAL_KEYS:
                        continue
                    if _fa in _IMMUTABLE_KEYS:
                        setattr(_dst_pcb, _fa, _fv)
                        continue
                    setattr(_dst_pcb, _fa, _gj_copy.deepcopy(_fv, _memo))
                from kicad_dru import _pcb_pin_owner_id as _gj_pin_oid
                _dst_pcb._wave86_pin_owner = _gj_pin_oid(_src_pcb)
                return _dst_pcb

            _gj_pre_segs = list(pcb_data.segments or ())
            _gj_pre_vias = list(pcb_data.vias or ())
            _gj_work_pcb = None
            _gj_committed = False
            try:
                _gate_rel_done = False
                _gj_work_pcb = _gj_clone_pcb(pcb_data)
                from route import batch_route
                _edge3 = _reconnect_edge()
                bump_copper_epoch(_gj_work_pcb)
                _gj_strict_sz = bool(strict_sizes or (min_track_width is not None and min_track_width >= track_width - 1e-6))
                with _rp_pin_snap(_gj_work_pcb, _rp_dst_snap):
                    _ok3, _fail3, _t3, _rdata3 = batch_route(
                        input_file, "", [_nname],
                        layers=routing_layers,
                        track_width=track_width, clearance=clearance,
                        via_size=via_size, via_drill=via_drill,
                        grid_step=grid_step,
                        power_nets=power_nets, power_nets_widths=power_nets_widths,
                        board_edge_clearance=_edge3,
                        same_net_pad_clearance=_reconnect_snpc,
                        net_clearances=net_clearances,
                        layer_costs=(list(layer_costs) if layer_costs else None),
                        hole_to_hole_clearance=hole_to_hole_clearance,
                        progress_callback=(
                            (lambda c, t, m: progress_callback(
                                c, t, f"Region join: {m}"))
                            if progress_callback else None),
                        cancel_check=cancel_check,
                        return_results=True, pcb_data=_gj_work_pcb,
                        keep_input_copper=(not rip_blocker_nets),
                        final_reconcile=False,
                        fix_drc_settings=not bool(preserve_board_mins),
                        strict_sizes=_gj_strict_sz,
                        **_sub_run_kwargs(route_knobs, no_bga_zone, max_iterations,
                                          _ghost_kwargs(corridor_ghosts, {_nid})))
                def _gj_seg_dict(_s):
                    return {
                        'start': (_s.start_x, _s.start_y),
                        'end': (_s.end_x, _s.end_y),
                        'width': _s.width, 'layer': _s.layer,
                        'net_id': _s.net_id,
                        'locked': bool(getattr(_s, 'locked', False)),
                        'uuid': ('' if getattr(_s, 'uuid', None) is None else str(getattr(_s, 'uuid', None))),
                    }

                def _gj_via_dict(_v):
                    _vl_raw = getattr(_v, 'layers', None)
                    return {
                        'x': _v.x, 'y': _v.y, 'size': _v.size,
                        'drill': _v.drill,
                        'layers': (list(_vl_raw) if _vl_raw is not None else ['F.Cu', 'B.Cu']),
                        'net_id': _v.net_id,
                        'via_type': getattr(_v, 'via_type', 'through'),
                        'tenting_attrs': getattr(_v, 'tenting_attrs', None),
                        'free': bool(getattr(_v, 'free', False)),
                        'locked': bool(getattr(_v, 'locked', False)),
                        'uuid': ('' if getattr(_v, 'uuid', None) is None else str(getattr(_v, 'uuid', None))),
                    }

                _gj_cand_segs = []
                _gj_cand_vias = []
                for _r in _rdata3.get('results', []):
                    _gj_cand_segs.extend(_gj_seg_dict(_s) for _s in (_r.get('new_segments') or []))
                    _gj_cand_vias.extend(_gj_via_dict(_v) for _v in (_r.get('new_vias') or []))
                _gj_cand_segs.extend(_gj_seg_dict(_s) for _s in (_rdata3.get('all_swap_segments') or []))
                _gj_cand_vias.extend(_gj_via_dict(_v) for _v in (_rdata3.get('all_swap_vias') or []))

                # Codex P72-H3 & P73-H2/H3: complete TWO-SIDED copper multiset equality check
                # including locked/tenting_attrs/free/exact via_type AND explicit submultiset
                # removal verification (rejecting phantom removals)!
                def _gj_norm_tent(_ta):
                    # Codex P75-M2: None, {}, and () all mean inherited/unspecified protection policy.
                    if not _ta:
                        return ()
                    if isinstance(_ta, dict):
                        return tuple(sorted((str(k), ' '.join(str(v).split())) for k, v in _ta.items() if v is not None and str(v).strip()))
                    if isinstance(_ta, (list, tuple)):
                        return tuple(str(x) for x in _ta)
                    return (str(_ta),)

                def _gj_seg_key(_s_k):
                    if isinstance(_s_k, dict):
                        _a0 = (round(float(_s_k['start'][0]), 6), round(float(_s_k['start'][1]), 6))
                        _a1 = (round(float(_s_k['end'][0]), 6), round(float(_s_k['end'][1]), 6))
                        return (int(_s_k.get('net_id') or 0), str(_s_k.get('layer') or ''), min(_a0, _a1), max(_a0, _a1), round(float(_s_k.get('width', 0.0)), 6), bool(_s_k.get('locked', False)))
                    _a0 = (round(float(_s_k.start_x), 6), round(float(_s_k.start_y), 6))
                    _a1 = (round(float(_s_k.end_x), 6), round(float(_s_k.end_y), 6))
                    return (int(getattr(_s_k, 'net_id', 0) or 0), str(getattr(_s_k, 'layer', '') or ''), min(_a0, _a1), max(_a0, _a1), round(float(getattr(_s_k, 'width', 0.0)), 6), bool(getattr(_s_k, 'locked', False)))

                def _gj_via_key(_v_k):
                    if isinstance(_v_k, dict):
                        _vt_r = _v_k.get('via_type')
                        _vt = 'through' if (_vt_r is None or _vt_r == '') else _vt_r
                        return (int(_v_k.get('net_id') or 0), round(float(_v_k['x']), 6), round(float(_v_k['y']), 6), round(float(_v_k['size']), 6), round(float(_v_k['drill']), 6), tuple(_v_k.get('layers') or ('F.Cu', 'B.Cu')), _vt, _gj_norm_tent(_v_k.get('tenting_attrs')), bool(_v_k.get('free', False)), bool(_v_k.get('locked', False)))
                    _vt_r = getattr(_v_k, 'via_type', None)
                    _vt = 'through' if (_vt_r is None or _vt_r == '') else _vt_r
                    return (int(getattr(_v_k, 'net_id', 0) or 0), round(float(_v_k.x), 6), round(float(_v_k.y), 6), round(float(_v_k.size), 6), round(float(_v_k.drill), 6), tuple(getattr(_v_k, 'layers', None) or ('F.Cu', 'B.Cu')), _vt, _gj_norm_tent(getattr(_v_k, 'tenting_attrs', None)), bool(getattr(_v_k, 'free', False)), bool(getattr(_v_k, 'locked', False)))

                _gj_pre_sk = _gj_Counter(_gj_seg_key(_s) for _s in _gj_pre_segs)
                _gj_work_sk = _gj_Counter(_gj_seg_key(_s) for _s in (_gj_work_pcb.segments or ()))
                _gj_rep_add_sk = _gj_Counter(_gj_seg_key(_s) for _s in _gj_cand_segs)
                _gj_rep_rm_sk = _gj_Counter(_gj_seg_key(_s) for _s in (_rdata3.get('segments_to_remove') or ()))
                _gj_pre_vk = _gj_Counter(_gj_via_key(_v) for _v in _gj_pre_vias)
                _gj_work_vk = _gj_Counter(_gj_via_key(_v) for _v in (_gj_work_pcb.vias or ()))
                _gj_rep_add_vk = _gj_Counter(_gj_via_key(_v) for _v in _gj_cand_vias)
                _gj_rep_rm_vk = _gj_Counter(_gj_via_key(_v) for _v in (_rdata3.get('vias_to_remove') or ()))

                _gj_phantom_rm_s = sum((_gj_rep_rm_sk - _gj_pre_sk).values())
                _gj_phantom_rm_v = sum((_gj_rep_rm_vk - _gj_pre_vk).values())
                # Codex P75-H3 & P76-M1: exact (uuid, key) + anonymous key diff between
                # pre-GJ board, working board, and candidate additions so surviving UUIDs
                # cannot mutate, phantom UUIDs are rejected, and anonymous removals bind
                # strictly to the exact originals whose UUIDs actually disappeared!
                _gj_uuid_bad = None
                # Codex P80-M3: canonicalize valid hex UUIDs case-insensitively while
                # preserving opaque non-UUID identifiers verbatim!
                def _gj_canon_uuid(_raw_u):
                    # Codex P83-M6: do NOT strip before validation; leading/trailing
                    # whitespace must be rejected rather than silently stripped!
                    _us = '' if _raw_u is None else str(_raw_u)
                    if len(_us) == 36 and all(
                        (_ch == '-' if _idx in (8, 13, 18, 23) else _ch in '0123456789abcdefABCDEF')
                        for _idx, _ch in enumerate(_us)
                    ):
                        return _us.lower()
                    return _us

                def _gj_obj_uuid(_o):
                    if isinstance(_o, dict):
                        return _gj_canon_uuid(_o.get('uuid'))
                    return _gj_canon_uuid(getattr(_o, 'uuid', None))

                _pre_suk = _gj_Counter(
                    (u, _gj_seg_key(_ps_u))
                    for _ps_u in _gj_pre_segs
                    for u in (_gj_obj_uuid(_ps_u),)
                    if u
                )
                _pre_vuk = _gj_Counter(
                    (u, _gj_via_key(_pv_u))
                    for _pv_u in _gj_pre_vias
                    for u in (_gj_obj_uuid(_pv_u),)
                    if u
                )
                _work_suk = _gj_Counter(
                    (u, _gj_seg_key(_ws_u))
                    for _ws_u in (_gj_work_pcb.segments or ())
                    for u in (_gj_obj_uuid(_ws_u),)
                    if u
                )
                _work_vuk = _gj_Counter(
                    (u, _gj_via_key(_wv_u))
                    for _wv_u in (_gj_work_pcb.vias or ())
                    for u in (_gj_obj_uuid(_wv_u),)
                    if u
                )

                _cand_suk = _gj_Counter(
                    (u, _gj_seg_key(_cs_u))
                    for _cs_u in _gj_cand_segs
                    for u in (_gj_obj_uuid(_cs_u),)
                    if u
                )
                _cand_vuk = _gj_Counter(
                    (u, _gj_via_key(_cv_u))
                    for _cv_u in _gj_cand_vias
                    for u in (_gj_obj_uuid(_cv_u),)
                    if u
                )
                _pre_anon_sk = _gj_Counter(
                    _gj_seg_key(_ps_u) for _ps_u in _gj_pre_segs
                    if not _gj_obj_uuid(_ps_u)
                )
                _pre_anon_vk = _gj_Counter(
                    _gj_via_key(_pv_u) for _pv_u in _gj_pre_vias
                    if not _gj_obj_uuid(_pv_u)
                )
                _work_anon_sk = _gj_Counter(
                    _gj_seg_key(_ws_u) for _ws_u in (_gj_work_pcb.segments or ())
                    if not _gj_obj_uuid(_ws_u)
                )
                _work_anon_vk = _gj_Counter(
                    _gj_via_key(_wv_u) for _wv_u in (_gj_work_pcb.vias or ())
                    if not _gj_obj_uuid(_wv_u)
                )
                _cand_anon_sk = _gj_Counter(
                    _gj_seg_key(_cs_u) for _cs_u in _gj_cand_segs
                    if not _gj_obj_uuid(_cs_u)
                )
                _cand_anon_vk = _gj_Counter(
                    _gj_via_key(_cv_u) for _cv_u in _gj_cand_vias
                    if not _gj_obj_uuid(_cv_u)
                )
                _surv_suk = _work_suk - _cand_suk
                _surv_vuk = _work_vuk - _cand_vuk
                _surv_anon_sk = _work_anon_sk - _cand_anon_sk
                _surv_anon_vk = _work_anon_vk - _cand_anon_vk
                # Codex P78-H5: reject candidate UUID collisions against surviving
                # copper (even across different geometry!) or duplicate candidate UUIDs!
                # Codex P78-H5 & P79-M3: enforce UUID uniqueness across the COMBINED
                # segment + via namespace against all surviving copper and all candidates!
                # Codex P82-H5 & P82-M4: validate candidate UUIDs for S-expression safety
                # AND include surviving zones/footprints/graphics in the UUID uniqueness namespace!
                def _gj_is_safe_uuid(_u):
                    if not _u:
                        return True
                    return not any((_c.isspace() or _c in '"\\()' or ord(_c) < 0x20 or ord(_c) == 0x7f) for _c in _u)

                # Codex P83-M5: include ALL surviving board-item UUIDs (pads, arcs,
                # zones, footprints, graphics, texts, groups, header) from BOTH
                # in-memory structures AND the serialized input PCB bytes!
                def _gj_extract_sexpr_uuids(_raw_text):
                    _out_u = set()
                    if not _raw_text:
                        return _out_u
                    _n = len(_raw_text)
                    _i = 0
                    _in_s = False
                    while _i < _n:
                        _c = _raw_text[_i]
                        if _in_s:
                            if _c == '\\':
                                _i += 2
                                continue
                            if _c == '"':
                                _in_s = False
                            _i += 1
                            continue
                        if _c == '"':
                            _in_s = True
                            _i += 1
                            continue
                        if _c == '(':
                            _j = _i + 1
                            while _j < _n and _raw_text[_j] in ' \t\r\n':
                                _j += 1
                            _k = _j
                            while _k < _n and _raw_text[_k] not in ' \t\r\n()"':
                                _k += 1
                            _tag = _raw_text[_j:_k]
                            if _tag in ('uuid', 'tstamp') and _k < _n and _raw_text[_k] in ' \t\r\n':
                                _p = _k
                                while _p < _n and _raw_text[_p] in ' \t\r\n':
                                    _p += 1
                                if _p < _n and _raw_text[_p] == '"':
                                    _p += 1
                                    _q = _p
                                    while _q < _n and _raw_text[_q] != '"':
                                        if _raw_text[_q] == '\\':
                                            _q += 2
                                            continue
                                        _q += 1
                                    _tok = _raw_text[_p:_q]
                                    _i = _q + 1
                                else:
                                    _q = _p
                                    while _q < _n and _raw_text[_q] not in ' \t\r\n()"':
                                        _q += 1
                                    _tok = _raw_text[_p:_q]
                                    _i = _q
                                _cu = _gj_canon_uuid(_tok)
                                if _cu:
                                    _out_u.add(_cu)
                                # Codex P84-M6: normalize legacy `(tstamp ...)` to its canonical KiCad KIID!
                                if _tag == 'tstamp' and _tok:
                                    from kicad_parser import kiid_from_tstamp as _gj_kft
                                    _ck = _gj_canon_uuid(_gj_kft(_tok))
                                    if _ck:
                                        _out_u.add(_ck)
                                continue
                        _i += 1
                    return _out_u

                _other_board_uuids = set()
                for _src_obj in (_gj_work_pcb, pcb_data):
                    if _src_obj is None:
                        continue
                    for _attr_nm in ('zones', 'arcs', 'keepouts', 'groups', 'board_graphics', 'graphics', 'texts', 'polygons'):
                        for _it_u in (getattr(_src_obj, _attr_nm, None) or ()):
                            _iu = _gj_obj_uuid(_it_u)
                            if _iu:
                                _other_board_uuids.add(_iu)
                    _pbn_u = getattr(_src_obj, 'pads_by_net', None) or {}
                    for _pl_u in _pbn_u.values():
                        for _pd_u in (_pl_u or ()):
                            _pu = _gj_obj_uuid(_pd_u)
                            if _pu:
                                _other_board_uuids.add(_pu)
                    _fps_obj = getattr(_src_obj, 'footprints', None)
                    _fps_iter = _fps_obj.values() if isinstance(_fps_obj, dict) else (_fps_obj or ())
                    for _fp_u in _fps_iter:
                        _fu = _gj_obj_uuid(_fp_u)
                        if _fu:
                            _other_board_uuids.add(_fu)
                        for _fpd_u in (getattr(_fp_u, 'pads', None) or ()):
                            _fpu = _gj_obj_uuid(_fpd_u)
                            if _fpu:
                                _other_board_uuids.add(_fpu)
                if _rp_src_pcb_bytes:
                    try:
                        _src_txt_u = _rp_src_pcb_bytes.decode('utf-8', errors='replace')
                    except Exception:
                        _src_txt_u = ''
                    if _src_txt_u:
                        _pre_copper_uuids = (
                            {u for (u, _k), c in _pre_suk.items() if c > 0}
                            | {u for (u, _k), c in _pre_vuk.items() if c > 0}
                        )
                        _other_board_uuids |= (_gj_extract_sexpr_uuids(_src_txt_u) - _pre_copper_uuids)

                _surv_all_uuids = (
                    {u for (u, _k), c in _surv_suk.items() if c > 0}
                    | {u for (u, _k), c in _surv_vuk.items() if c > 0}
                    | _other_board_uuids
                )
                _cand_all_u_cnt = (
                    _gj_Counter(u for (u, _k), c in _cand_suk.items() for _ in range(c))
                    + _gj_Counter(u for (u, _k), c in _cand_vuk.items() for _ in range(c))
                )
                _bad_cand_u = sorted(u for u in _cand_all_u_cnt if not _gj_is_safe_uuid(u))
                _dup_cand_u = sorted(u for u, c in _cand_all_u_cnt.items() if c > 1)
                _col_all_u = sorted(set(_cand_all_u_cnt) & _surv_all_uuids)
                if _bad_cand_u:
                    _gj_uuid_bad = f'candidate copper carried unsafe/malformed UUID ({_bad_cand_u})'
                elif _dup_cand_u or _col_all_u:
                    _gj_uuid_bad = (
                        f'candidate copper reused surviving or duplicate UUID '
                        f'(col={_col_all_u}, dup={_dup_cand_u})'
                    )
                elif (_surv_suk - _pre_suk) or (_surv_vuk - _pre_vuk) or (_surv_anon_sk - _pre_anon_sk) or (_surv_anon_vk - _pre_anon_vk):
                    _gj_uuid_bad = 'working board mutated or invented surviving copper UUID/identity'
                _gone_suk = _pre_suk - _surv_suk
                _gone_vuk = _pre_vuk - _surv_vuk
                _gone_anon_sk = _pre_anon_sk - _surv_anon_sk
                _gone_anon_vk = _pre_anon_vk - _surv_anon_vk
                if _gj_uuid_bad is None:
                    _chk_gone_suk = _gj_Counter(_gone_suk)
                    for _rms_u in (_rdata3.get('segments_to_remove') or ()):
                        _ru = _gj_obj_uuid(_rms_u)
                        if _ru:
                            _ruk = (_ru, _gj_seg_key(_rms_u))
                            if _chk_gone_suk[_ruk] <= 0:
                                _gj_uuid_bad = f'inconsistent, unknown, or still-present segment removal uuid {_ru!r}'
                                break
                            _chk_gone_suk[_ruk] -= 1
                if _gj_uuid_bad is None:
                    _chk_gone_vuk = _gj_Counter(_gone_vuk)
                    for _rmv_u in (_rdata3.get('vias_to_remove') or ()):
                        _ru = _gj_obj_uuid(_rmv_u)
                        if _ru:
                            _ruk = (_ru, _gj_via_key(_rmv_u))
                            if _chk_gone_vuk[_ruk] <= 0:
                                _gj_uuid_bad = f'inconsistent, unknown, or still-present via removal uuid {_ru!r}'
                                break
                            _chk_gone_vuk[_ruk] -= 1
                _gj_exp_sk = (_gj_pre_sk - _gj_rep_rm_sk) + _gj_rep_add_sk
                _gj_exp_vk = (_gj_pre_vk - _gj_rep_rm_vk) + _gj_rep_add_vk
                _gj_unmirror = [
                    _ch for _ch in ('all_segment_modifications', 'pad_swaps', 'single_ended_target_swap_info')
                    if _rdata3.get(_ch)
                ]
                _gj_ok_rules = True
                _gj_bad_why = None
                if _gj_unmirror:
                    _gj_ok_rules = False
                    _gj_bad_why = f'unmirrorable inner-route channels: {", ".join(_gj_unmirror)}'
                elif _gj_uuid_bad is not None:
                    _gj_ok_rules = False
                    _gj_bad_why = _gj_uuid_bad
                elif _gj_phantom_rm_s > 0 or _gj_phantom_rm_v > 0:
                    _gj_ok_rules = False
                    _gj_bad_why = (
                        f'phantom removal(s) not present in pre-existing copper '
                        f'(phantom_s={_gj_phantom_rm_s}, phantom_v={_gj_phantom_rm_v})'
                    )
                elif _gj_work_sk != _gj_exp_sk or _gj_work_vk != _gj_exp_vk:
                    _gj_ok_rules = False
                    _gj_bad_why = (
                        f'live board copper multiset diverged from reported sub-run delta '
                        f'(extra_s={sum((_gj_work_sk - _gj_exp_sk).values())}, '
                        f'missing_s={sum((_gj_exp_sk - _gj_work_sk).values())}, '
                        f'extra_v={sum((_gj_work_vk - _gj_exp_vk).values())}, '
                        f'missing_v={sum((_gj_exp_vk - _gj_work_vk).values())})'
                    )
                else:
                    # Codex P73-H2: subtract exact removals from pre-existing population
                    # BEFORE validating candidate additions so replacement copper at a
                    # removed segment/via location is not falsely rejected against removed copper!
                    _rm_s_rem = _gj_Counter(_gj_rep_rm_sk)
                    _gj_pre_segs_after_rm = []
                    for _ps in _gj_pre_segs:
                        _pk = _gj_seg_key(_ps)
                        if _rm_s_rem[_pk] > 0:
                            _rm_s_rem[_pk] -= 1
                        else:
                            _gj_pre_segs_after_rm.append(_ps)
                    _rm_v_rem = _gj_Counter(_gj_rep_rm_vk)
                    _gj_pre_vias_after_rm = []
                    for _pv in _gj_pre_vias:
                        _vk = _gj_via_key(_pv)
                        if _rm_v_rem[_vk] > 0:
                            _rm_v_rem[_vk] -= 1
                        else:
                            _gj_pre_vias_after_rm.append(_pv)
                    from plane_region_connector import validate_copper_against_rules as _val_gj_cu
                    _gj_ok_rules, _gj_bad_why = _val_gj_cu(
                        _gj_cand_segs, _gj_cand_vias, config, pcb_data,
                        strict_sizes=_gj_strict_sz,
                        preserve_board_mins=bool(preserve_board_mins),
                        pre_segments=_gj_pre_segs_after_rm,
                        pre_vias=_gj_pre_vias_after_rm,
                    )
                if not _gj_ok_rules:
                    _rdata3 = {'results': []}
                    print(f"  [{_nname}] guaranteed-join gate copper rejected ({_gj_bad_why})")
                else:
                    # Codex P72-H5, P73-H2, P74-H5, P76-H3, P76-M1:
                    # Reconcile disappeared copper using the EXACT disappeared (uuid, key)
                    # and anonymous-key multisets (`_gone_suk`/`_gone_anon_sk` and
                    # `_gone_vuk`/`_gone_anon_vk`):
                    # 1. Disappeared anonymous items subtract from staged `all_new_*` FIRST;
                    #    any residual anonymous disappearances target UUID-less `_orig_*`.
                    # 2. Disappeared UUID-bearing items NEVER subtract from UUID-less `all_new_*`
                    #    and ALWAYS resolve to the exact `_orig_*` carrying that disappeared UUID!
                    # 3. Live `pcb_data.segments`/`vias` commit preserves the ACTUAL original
                    #    Python object references from `_gj_pre_segs`/`_gj_pre_vias` for all
                    #    surviving copper (so `id(s) in existing_ids` holds for dedup — P76-H3)!
                    _rm_ws_anon = _gj_Counter(_gone_anon_sk)
                    _stg_all_segs = []
                    for _ns in all_new_segments:
                        _nk = _gj_seg_key(_ns)
                        _nu = _gj_obj_uuid(_ns)
                        if not _nu and _rm_ws_anon[_nk] > 0:
                            _rm_ws_anon[_nk] -= 1
                        else:
                            _stg_all_segs.append(_ns)
                    _rm_wv_anon = _gj_Counter(_gone_anon_vk)
                    _stg_all_vias = []
                    for _nv in all_new_vias:
                        _nvk = _gj_via_key(_nv)
                        _nu = _gj_obj_uuid(_nv)
                        if not _nu and _rm_wv_anon[_nvk] > 0:
                            _rm_wv_anon[_nvk] -= 1
                        else:
                            _stg_all_vias.append(_nv)
                    # Collect ONLY residual removals targeting original input disk copper,
                    # resolving each to the authentic original input object (exact disappeared UUID)!
                    _already_fs_s = {id(_x) for _x in file_strip_segments}
                    _already_fs_v = {id(_x) for _x in file_strip_vias}
                    _avail_orig_s = [s for s in _orig_segments if id(s) not in _already_fs_s]
                    _avail_orig_v = [v for v in _orig_vias if id(v) not in _already_fs_v]
                    _disk_rm_s = []
                    _rem_ds_u = _gj_Counter(_gone_suk)
                    _rem_ds_a = _gj_Counter(_rm_ws_anon)
                    for (_du, _dk), _dcnt in list(_rem_ds_u.items()):
                        for _ in range(_dcnt):
                            _pick = None
                            for _ai, _ao in enumerate(_avail_orig_s):
                                if _gj_obj_uuid(_ao) == _du and _gj_seg_key(_ao) == _dk:
                                    _pick = _avail_orig_s.pop(_ai)
                                    break
                            if _pick is not None:
                                _disk_rm_s.append(_pick)
                            else:
                                # Fallback only if staged object carried that exact UUID
                                _stg_drop = next(
                                    (_si for _si, _so in enumerate(_stg_all_segs)
                                     if _gj_obj_uuid(_so) == _du and _gj_seg_key(_so) == _dk),
                                    None,
                                )
                                if _stg_drop is not None:
                                    _stg_all_segs.pop(_stg_drop)
                                else:
                                    raise RuntimeError(f'disappeared segment uuid {_du!r} missing from originals')
                    for _dk, _dcnt in list(_rem_ds_a.items()):
                        for _ in range(_dcnt):
                            _pick = None
                            for _ai, _ao in enumerate(_avail_orig_s):
                                if not str(getattr(_ao, 'uuid', None) or '').strip() and _gj_seg_key(_ao) == _dk:
                                    _pick = _avail_orig_s.pop(_ai)
                                    break
                            if _pick is not None:
                                _disk_rm_s.append(_pick)
                            else:
                                raise RuntimeError('disappeared anonymous segment missing from originals')
                    _disk_rm_v = []
                    _rem_dv_u = _gj_Counter(_gone_vuk)
                    _rem_dv_a = _gj_Counter(_rm_wv_anon)
                    for (_du, _dk), _dcnt in list(_rem_dv_u.items()):
                        for _ in range(_dcnt):
                            _pick_v = None
                            for _ai, _ao in enumerate(_avail_orig_v):
                                if _gj_obj_uuid(_ao) == _du and _gj_via_key(_ao) == _dk:
                                    _pick_v = _avail_orig_v.pop(_ai)
                                    break
                            if _pick_v is not None:
                                _disk_rm_v.append(_pick_v)
                            else:
                                _stg_drop_v = next(
                                    (_si for _si, _vo in enumerate(_stg_all_vias)
                                     if _gj_obj_uuid(_vo) == _du and _gj_via_key(_vo) == _dk),
                                    None,
                                )
                                if _stg_drop_v is not None:
                                    _stg_all_vias.pop(_stg_drop_v)
                                else:
                                    raise RuntimeError(f'disappeared via uuid {_du!r} missing from originals')
                    for _dk, _dcnt in list(_rem_dv_a.items()):
                        for _ in range(_dcnt):
                            _pick_v = None
                            for _ai, _ao in enumerate(_avail_orig_v):
                                if not str(getattr(_ao, 'uuid', None) or '').strip() and _gj_via_key(_ao) == _dk:
                                    _pick_v = _avail_orig_v.pop(_ai)
                                    break
                            if _pick_v is not None:
                                _disk_rm_v.append(_pick_v)
                            else:
                                raise RuntimeError('disappeared anonymous via missing from originals')
                    # Build committed live segment/via lists preserving ACTUAL original
                    # object references from `_gj_pre_segs`/`_gj_pre_vias` (Codex P76-H3)!
                    _live_drop_su = _gj_Counter(_gone_suk)
                    _live_drop_sa = _gj_Counter(_gone_anon_sk)
                    _committed_live_segs = []
                    for _ps_l in _gj_pre_segs:
                        _pu_l = _gj_obj_uuid(_ps_l)
                        _pk_l = _gj_seg_key(_ps_l)
                        if _pu_l:
                            if _live_drop_su[(_pu_l, _pk_l)] > 0:
                                _live_drop_su[(_pu_l, _pk_l)] -= 1
                                continue
                        elif _live_drop_sa[_pk_l] > 0:
                            _live_drop_sa[_pk_l] -= 1
                            continue
                        _committed_live_segs.append(_ps_l)
                    # Extract the real Segment/Via objects appended on `_gj_work_pcb`
                    # (never the dict-formatted `_gj_cand_segs`/`_gj_cand_vias`!).
                    _sk_surv_u = _gj_Counter(_surv_suk)
                    _sk_surv_a = _gj_Counter(_surv_anon_sk)
                    _gj_new_live_segs = []
                    for _ws_l in (_gj_work_pcb.segments or ()):
                        _wu_l = _gj_obj_uuid(_ws_l)
                        _wk_l = _gj_seg_key(_ws_l)
                        if _wu_l:
                            if _sk_surv_u[(_wu_l, _wk_l)] > 0:
                                _sk_surv_u[(_wu_l, _wk_l)] -= 1
                                continue
                        elif _sk_surv_a[_wk_l] > 0:
                            _sk_surv_a[_wk_l] -= 1
                            continue
                        _gj_new_live_segs.append(_ws_l)
                    _committed_live_segs.extend(_gj_new_live_segs)
                    _live_drop_vu = _gj_Counter(_gone_vuk)
                    _live_drop_va = _gj_Counter(_gone_anon_vk)
                    _committed_live_vias = []
                    for _pv_l in _gj_pre_vias:
                        _pu_l = _gj_obj_uuid(_pv_l)
                        _pk_l = _gj_via_key(_pv_l)
                        if _pu_l:
                            if _live_drop_vu[(_pu_l, _pk_l)] > 0:
                                _live_drop_vu[(_pu_l, _pk_l)] -= 1
                                continue
                        elif _live_drop_va[_pk_l] > 0:
                            _live_drop_va[_pk_l] -= 1
                            continue
                        _committed_live_vias.append(_pv_l)
                    _vk_surv_u = _gj_Counter(_surv_vuk)
                    _vk_surv_a = _gj_Counter(_surv_anon_vk)
                    _gj_new_live_vias = []
                    for _wv_l in (_gj_work_pcb.vias or ()):
                        _wu_l = _gj_obj_uuid(_wv_l)
                        _wk_l = _gj_via_key(_wv_l)
                        if _wu_l:
                            if _vk_surv_u[(_wu_l, _wk_l)] > 0:
                                _vk_surv_u[(_wu_l, _wk_l)] -= 1
                                continue
                        elif _vk_surv_a[_wk_l] > 0:
                            _vk_surv_a[_wk_l] -= 1
                            continue
                        _gj_new_live_vias.append(_wv_l)
                    _committed_live_vias.extend(_gj_new_live_vias)
                    _stg_fstrip_s = list(file_strip_segments)
                    _stg_fstrip_v = list(file_strip_vias)
                    _dummy_strip_pcb = type('_GJStripDummy', (), {
                        'segments': list(_gj_pre_segs_after_rm),
                        'vias': list(_gj_pre_vias_after_rm),
                    })()
                    _tmp_s_for_hook = list(_stg_all_segs)
                    _tmp_v_for_hook = list(_stg_all_vias)
                    _rdata3_disk = dict(_rdata3)
                    _rdata3_disk['segments_to_remove'] = _disk_rm_s
                    _rdata3_disk['vias_to_remove'] = _disk_rm_v
                    consume_inner_strips(_rdata3_disk, _tmp_s_for_hook, _tmp_v_for_hook, _dummy_strip_pcb,
                                         _stg_fstrip_s, _stg_fstrip_v, "gate")
                    _stg_all_segs.extend(_gj_cand_segs)
                    _stg_all_vias.extend(_gj_cand_vias)
                    # Final invariant check on live committed multiset before atomic commit
                    if (_gj_Counter(_gj_seg_key(_s) for _s in _committed_live_segs) != _gj_exp_sk
                            or _gj_Counter(_gj_via_key(_v) for _v in _committed_live_vias) != _gj_exp_vk):
                        raise RuntimeError('post-reconciliation GJ multiset mismatch')
                    from memory_debug import release_ephemeral_caches as _rel_gate
                    _rel_gate(_gj_work_pcb, clear_templates=True, clear_prox_caches=True,
                              clear_fill_models=False, clear_pcb_caches=False,
                              clear_pcb_heavy_maps_only=True, trim=True)
                    _rel_gate(pcb_data, clear_templates=True, clear_prox_caches=True,
                              clear_fill_models=False, clear_pcb_caches=False,
                              clear_pcb_heavy_maps_only=True, trim=True)
                    _gate_rel_done = True
                    # Atomic commit: live copper (preserving original refs!), output lists, strip lists, and counters together!
                    pcb_data.segments[:] = _committed_live_segs
                    pcb_data.vias[:] = _committed_live_vias
                    all_new_segments[:] = _stg_all_segs
                    all_new_vias[:] = _stg_all_vias
                    file_strip_segments[:] = _stg_fstrip_s
                    file_strip_vias[:] = _stg_fstrip_v
                    if _gj_cand_segs or _gj_cand_vias:
                        total_routes += 1
                        total_vias += len(_gj_cand_vias)
                    bump_copper_epoch(pcb_data)
                    _gj_committed = True
                if not _gate_rel_done:
                    from memory_debug import release_ephemeral_caches as _rel_gate
                    try:
                        _rel_gate(pcb_data, clear_templates=True, clear_prox_caches=True,
                                  clear_fill_models=False, clear_pcb_caches=False,
                                  clear_pcb_heavy_maps_only=True, trim=True)
                    except Exception as _rel_e1:
                        print(f"  [{_nname}] guaranteed-join cache release warning: {_rel_e1}")
                    _gate_rel_done = True
                _gate_oracle_links[0] = None
                _r3b = _check3()
                if _r3b.get('connected'):
                    print(f"  {GREEN}[{_nname}] guaranteed-join gate: net now "
                          f"fully connected{RESET}")
                else:
                    print(f"  {RED}[{_nname}] guaranteed-join gate: "
                          f"{len(_r3b.get('disconnected_pads') or [])} pad(s) "
                          f"still disconnected -- ships incomplete{RESET}")
            except Exception as _e:
                print(f"  {RED}[{_nname}] guaranteed-join gate failed: {_e}{RESET}")
            finally:
                if not _gate_rel_done:
                    from memory_debug import release_ephemeral_caches as _rel_gate
                    try:
                        _rel_gate(pcb_data, clear_templates=True, clear_prox_caches=True,
                                  clear_fill_models=False, clear_pcb_caches=False,
                                  clear_pcb_heavy_maps_only=True, trim=True)
                    except Exception as _rel_e2:
                        print(f"  [{_nname}] guaranteed-join final cache release warning: {_rel_e2}")

    # Final fill-aware verification (glasgow U30 U1.27 +3V3). The per-pad check
    # (find_unconnected_plane_pads / _smd_pad_reaches_layer) is layer-aware: it
    # treats a pad as connected once it reaches the zone LAYER, even via a
    # floating island, so a reuse-tap onto an island reports success while the pad
    # never reaches the connected plane FILL. Re-check each plane net with the same
    # zone/fill-aware union-find check_connected uses (cheap - ~0.5s/board, once at
    # the end), and force a real via (disable_reuse) for any pad still floating, so
    # no plane pad is left SILENTLY disconnected after reporting success. It runs
    # AFTER the rip-casualty reconnect above, so a fill region the reconnect
    # re-pinched is re-verified and re-tapped here instead of shipping stranded.
    if repair_pads:
        from check_connected import check_net_connectivity
        zones_by_net: Dict[int, list] = {}
        for z in (getattr(pcb_data, 'zones', None) or []):
            if getattr(z, 'net_id', None) is not None:
                zones_by_net.setdefault(z.net_id, []).append(z)
        # Forced last-resort via sizes, largest first, as fab-manufacturable
        # (diameter, drill) pairs: the configured via, then the active fab-tier floor
        # ladder (nominal floor, then any escalation rung -- the more-costly advanced
        # 0.25/0.15 via 'standard' escalates to, #237). A fine-pitch pad flanked by
        # other-net copper often cannot take the nominal via but fits a smaller
        # fab-legal one; we never go below the deepest fab floor.
        from list_nets import escalation_rungs, warn_fab_escalation, note_narrowing
        _ncu = len([l for l in (pcb_data.board_info.copper_layers or routing_layers)
                    if l.endswith('.Cu')]) or 2
        # escalation_rungs: empty under --escalation off, raised to the
        # board's own minimums under board (#857).
        _ladder = escalation_rungs(_ncu)
        _cands = [(via_size, via_drill, False)]
        _cands += [(f['via_diameter'], f['via_drill'], _i > 0)
                   for _i, f in enumerate(_ladder)]
        via_pairs, _escalated_pairs = [], set()
        for _vd, _dr, _is_esc in _cands:
            _vd, _dr = round(_vd, 3), round(_dr, 3)
            if _dr < _vd <= via_size + 1e-9 and (_vd, _dr) not in via_pairs:
                via_pairs.append((_vd, _dr))
                if _is_esc:
                    _escalated_pairs.add((_vd, _dr))
        for net_id, (net_name, net_zone_layers) in unique_nets.items():
            net_segs = [s for s in pcb_data.segments if s.net_id == net_id]
            net_vias = [v for v in pcb_data.vias if v.net_id == net_id]
            net_pads = pcb_data.pads_by_net.get(net_id, [])
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                res = check_net_connectivity(net_id, net_segs, net_vias, net_pads,
                                             zones_by_net.get(net_id, []),
                                             pcb_data=pcb_data)
            if res.get('connected'):
                continue
            # Launch layers per pad (#494) -- see plane_tap_launch_layers.
            # KICAD_NO_SWEEP_PLATED=1 restores the old single-concrete-layer
            # resolution + plated skip, for one-env-var A/B on identical code.
            _no_plated = env_knobs.NO_SWEEP_PLATED
            pad_by_key = {}
            for p in net_pads:
                if _no_plated:
                    pl = next((l for l in p.layers
                               if l.endswith('.Cu')
                               and not l.startswith('*')), None)
                    cands = [pl] if (pl and not pad_is_plated_through(p)
                                     and getattr(p, 'pad_type', '')
                                     != 'np_thru_hole') else []
                else:
                    cands = plane_tap_launch_layers(p, net_zone_layers,
                                                    routing_layers)
                pad_by_key[(round(p.global_x, 3), round(p.global_y, 3),
                            p.component_ref)] = (p, cands)
            # Relax the board-edge clearance for this forced last-resort tap: the
            # pad being repaired is already placed at the edge, so a via INSIDE it
            # is no closer to the edge than the pad itself (the fab accepts that),
            # and an edge pad would otherwise be unconnectable -- which is what made
            # the normal tap fall back to a bogus reuse in the first place.
            tap_config = replace(config, layers=routing_layers,
                                 hole_to_hole_clearance=hole_to_hole_clearance,
                                 board_edge_clearance=0.0)
            # Cross-pad via-map reuse for this net's forced-via sweep (#263). A
            # fresh instance (not the repair pass's): region-connect copper was
            # added since, and this pass's edge-relaxed config keys differ anyway.
            shared_maps = None
            sweep_oracle = None
            try:
                shared_maps = SharedViaMaps(pcb_data, net_id)
                # Fresh T6 oracle for the same reason (copper changed since the
                # repair pass): forces the last-resort via into a MAIN zone outline
                # and keeps the #373 track fallback off floating same-net copper.
                sweep_oracle = PlaneComponentOracle(pcb_data, net_id)
                reported = False
                # Custody baseline (#494): the pad's floating-entry count from
                # the most recent authoritative verdict, advanced as repairs
                # are accepted. A repair is kept only if it STRICTLY reduces
                # this pad's count -- see pad_repair_made_progress.
                _cur_dp = res.get('disconnected_pads') or []
                _sweep_pads = res.get('disconnected_pads', [])
                _tried_sweep_pads = set()
                for _sw_idx, (fx, fy, _flayer, fref) in enumerate(_sweep_pads):
                    if cancel_check and cancel_check():
                        print("    (cancelled)")
                        break
                    pp = pad_by_key.get((round(fx, 3), round(fy, 3), fref))
                    if pp is None:
                        continue
                    pad, pad_cands = pp
                    # Issue #24: a multi-layer/TH pad can appear once per disconnected
                    # layer in disconnected_pads, but `for _cand in pad_cands:` already
                    # tries every candidate layer on the first visit -- skip duplicates.
                    if id(pad) in _tried_sweep_pads:
                        continue
                    _tried_sweep_pads.add(id(pad))
                    # #527: the via ladder below (sizes x layers x full-radius
                    # searches) can take many seconds per pad -- report each one.
                    if progress_callback:
                        progress_callback(_sw_idx + 1, len(_sweep_pads),
                                          f"{net_name}: forcing via "
                                          f"{pad.component_ref}.{pad.pad_number}")
                    # #494: the old guard also skipped PLATED barrels, on the
                    # premise "plated barrels are already plane-tied by the
                    # fill". That cannot hold here -- this loop iterates
                    # res['disconnected_pads'], i.e. pads the fill-aware check
                    # JUST reported still floating (see the banner below), so
                    # for exactly these pads the fill did not reach the barrel.
                    # NPTH still skips: it has no copper at all (#328).
                    if not pad_cands:
                        continue
                    pad_layer = pad_cands[0]
                    name = f"{pad.component_ref}.{pad.pad_number} ({net_name})"
                    if not reported:
                        print(f"\n[{net_name}] fill-aware re-check: pad(s) reported tapped but "
                              f"still floating (reached an island, not the plane) -- forcing a via:")
                        reported = True
                    print(f"    Pad {pad.component_ref}.{pad.pad_number} ({pad_layer})...",
                          end=" ", flush=True)
                    # Try each fab-legal via (largest first): a fine-pitch pad flanked
                    # by other-net copper often cannot take the nominal via but fits a
                    # smaller fab-floor one. Search the full max_search_radius so a pad
                    # whose only open via site is farther out is still reached (the
                    # batched grid_router query keeps the wide search cheap). Skip the
                    # distant-trace fallback - we want a real via, nearest-first.
                    # #438: the last-resort tap may place a via inside this edge pad
                    # (fab-acceptable -- no closer to the edge than the pad already
                    # is), but its connecting TRACKS must not run CLOSER to the board
                    # edge than the pad. Cap the tap's edge clearance at the pad's own
                    # edge distance instead of the blanket 0.0 that let a #373 track
                    # fallback graze the outline (ulx3s GND on In2.Cu at 0.0mm).
                    _pad_edge = 0.0
                    _bb = getattr(pcb_data.board_info, 'board_bounds', None)
                    if _bb:
                        _mnx, _mny, _mxx, _mxy = _bb
                        _pad_edge = max(0.0, min(pad.global_x - _mnx, _mxx - pad.global_x,
                                                 pad.global_y - _mny, _mxy - pad.global_y)
                                        - max(pad.size_x, pad.size_y) / 2.0)
                    # A plated barrel can launch from any copper layer, so run
                    # the whole via ladder per candidate layer and take the
                    # first that lands a via (#494). An SMD pad has exactly one
                    # candidate, so this is the old single pass for it.
                    result = None
                    for _cand in pad_cands:
                        for vtry, dtry in via_pairs:
                            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                                result = tap_pad_with_escalation(
                                    pad, _cand, net_id, pcb_data,
                                    replace(tap_config, via_size=vtry, via_drill=dtry,
                                            board_edge_clearance=_pad_edge),
                                    max_search_radius=max_search_radius, via_size=vtry,
                                    via_drill=dtry, verbose=verbose, fine_for_all=True,
                                    distant_trace_radius=0.0, disable_reuse=True,
                                    shared_via_maps=shared_maps,
                                    plane_oracle=sweep_oracle,
                                    corridor_ghosts=corridor_ghosts,
                                    plane_tap=True)  # #1179
                            if result.success and result.via is not None:
                                if (vtry, dtry) in _escalated_pairs:
                                    warn_fab_escalation(
                                        f"last-resort plane via for net "
                                        f"{net_id} ({vtry}/{dtry}mm)")
                                note_narrowing(net_id, 'via_diameter', via_size, vtry,
                                               'last-resort plane via')
                                break
                        if result is not None and result.success \
                                and result.via is not None:
                            pad_layer = _cand
                            break
                    if result.success and result.via is not None:
                        new_via_obj = Via(
                            x=result.via['x'], y=result.via['y'], size=result.via['size'],
                            drill=result.via['drill'], layers=['F.Cu', 'B.Cu'], net_id=net_id)
                        pcb_data.vias.append(new_via_obj)
                        new_seg_objs = []
                        for s in result.segments:
                            seg_obj = Segment(
                                start_x=s['start'][0], start_y=s['start'][1],
                                end_x=s['end'][0], end_y=s['end'][1],
                                width=s['width'], layer=s['layer'], net_id=s['net_id'])
                            new_seg_objs.append(seg_obj)
                            pcb_data.segments.append(seg_obj)
                        # VERIFY the forced via actually joins this pad to the plane
                        # (issue #287, neptune): a "successful" via can land in the
                        # gap between Voronoi cells -- DRC-clean, touching no fill --
                        # so re-run the fill-aware union-find for the pad before
                        # claiming success, and UNDO the via if it is still floating.
                        _v_segs = [s for s in pcb_data.segments if s.net_id == net_id]
                        _v_vias = [v for v in pcb_data.vias if v.net_id == net_id]
                        with _rp_pin_snap(pcb_data, _rp_dst_snap):
                            _v_res = check_net_connectivity(net_id, _v_segs, _v_vias, net_pads,
                                                            zones_by_net.get(net_id, []),
                                                            pcb_data=pcb_data)
                        # Custody by PROGRESS (#494) -- see
                        # pad_repair_made_progress.
                        _dp_after = _v_res.get('disconnected_pads')
                        if pad_repair_rejected(_cur_dp, _dp_after, pad,
                                               legacy=_no_plated):
                            pcb_data.vias.remove(new_via_obj)
                            for seg_obj in new_seg_objs:
                                pcb_data.segments.remove(seg_obj)
                            if name not in failed_repair_pads:
                                failed_repair_pads.append(name)
                                total_pads_repaired = max(0, total_pads_repaired - 1)
                            LAST_FORCED_VIA_REMOVED.append({
                                "net": net_name,
                                "pad": name,
                                "x": round(float(result.via['x']), 4),
                                "y": round(float(result.via['y']), 4),
                            })
                            print(f"{RED}STILL FLOATING (forced via at "
                                  f"({result.via['x']:.2f}, {result.via['y']:.2f}) reaches "
                                  f"no plane copper - removed){RESET}")
                            continue
                        _cur_dp = _dp_after   # accepted: advance the baseline
                        all_new_vias.append(result.via)
                        total_vias += 1
                        for s in result.segments:
                            all_new_segments.append(s)
                        shared_maps.note_pass_copper([new_via_obj], new_seg_objs)
                        sweep_oracle.note_tap_committed(pad, [new_via_obj], new_seg_objs)
                        if name in failed_repair_pads:
                            failed_repair_pads.remove(name)
                            total_pads_repaired += 1
                        print(f"{GREEN}forced via at ({result.via['x']:.2f}, "
                              f"{result.via['y']:.2f}){RESET}")
                    else:
                        # #373 last resort: no via could tie this pad to the plane
                        # (boxed-in pocket, fine-pitch WLCSP, deep-layer pour). Route
                        # a plain track from the pad to the nearest same-net copper /
                        # its own pour on the pad's layer -- the via-or-nothing ladder
                        # otherwise abandons a pad a short trace would connect. The
                        # island-join fill test validates the target; re-run the SAME
                        # fill-aware check and UNDO the track if still floating.
                        # Per candidate launch layer, same as the via ladder
                        # above (#494); one candidate for an SMD pad.
                        connected = False
                        for _cand in pad_cands:
                            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                                track_res = tap_pad_with_escalation(
                                    pad, _cand, net_id, pcb_data,
                                    # #438/#441: the #373 last-resort track must not run CLOSER
                                    # to the board edge than the pad it connects. The blanket
                                    # tap_config board_edge_clearance=0.0 falls back to
                                    # config.clearance in the edge keep-out, letting the fallback
                                    # trace graze the outline sub-fab (ulx3s In2.Cu at 0.0). Cap
                                    # it at the pad's own edge distance, as the via tap above does.
                                    replace(tap_config, via_size=via_size, via_drill=via_drill,
                                            board_edge_clearance=_pad_edge),
                                    max_search_radius=max_search_radius,
                                    via_size=via_size, via_drill=via_drill,
                                    verbose=verbose, fine_for_all=True, pour_trace_only=True,
                                    distant_trace_radius=max_search_radius, disable_reuse=True,
                                    plane_oracle=sweep_oracle,
                                    corridor_ghosts=corridor_ghosts,
                                    plane_tap=True)  # #1179
                            if not (track_res.success and track_res.segments):
                                continue
                            new_seg_objs = []
                            for s in track_res.segments:
                                seg_obj = Segment(
                                    start_x=s['start'][0], start_y=s['start'][1],
                                    end_x=s['end'][0], end_y=s['end'][1],
                                    width=s['width'], layer=s['layer'], net_id=s['net_id'])
                                new_seg_objs.append(seg_obj)
                                pcb_data.segments.append(seg_obj)
                            _t_segs = [s for s in pcb_data.segments if s.net_id == net_id]
                            _t_vias = [v for v in pcb_data.vias if v.net_id == net_id]
                            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                                _t_res = check_net_connectivity(net_id, _t_segs, _t_vias, net_pads,
                                                                zones_by_net.get(net_id, []),
                                                                pcb_data=pcb_data)
                            # Custody by PROGRESS (#494).
                            _dp_after = _t_res.get('disconnected_pads')
                            if pad_repair_rejected(_cur_dp, _dp_after, pad,
                                                   legacy=_no_plated):
                                for seg_obj in new_seg_objs:
                                    pcb_data.segments.remove(seg_obj)
                                continue
                            _cur_dp = _dp_after   # accepted: advance the baseline
                            connected = True
                            for s in track_res.segments:
                                all_new_segments.append(s)
                            shared_maps.note_pass_copper([], new_seg_objs)
                            sweep_oracle.note_tap_committed(pad, [], new_seg_objs)
                            if name in failed_repair_pads:
                                failed_repair_pads.remove(name)
                                total_pads_repaired += 1
                            print(f"{GREEN}connected by track to same-net copper "
                                  f"on {_cand}{RESET}")
                            break
                        if not connected:
                            if name not in failed_repair_pads:
                                failed_repair_pads.append(name)
                                total_pads_repaired = max(0, total_pads_repaired - 1)
                            print(f"{RED}STILL FLOATING{RESET}")
            finally:
                if shared_maps is not None:
                    shared_maps.clear()
                shared_maps = None
                sweep_oracle = None
                if isinstance(getattr(pcb_data, '__dict__', None), dict):
                    pcb_data.__dict__.pop('_tap_map_cache', None)
                    pcb_data.__dict__.pop('_tap_bi_elem_memo', None)
                from memory_debug import trim_process_memory as _trim_sw
                _trim_sw()

    # Drop a redundant plane-repair tap that grazes a foreign pad below clearance,
    # or re-bend a load-bearing one around the pad (#224). A tap that merely bridges
    # two pads already tied into the pour is redundant -- dropping it clears the
    # graze (e.g. ddr5 GND tap grazing the LBDQ connector pad). Connectivity-gated
    # (WITH the pour), so a load-bearing tap is kept and re-bent instead. route.py's
    # reconnect excludes the plane nets, so they are only ever cleaned up here.
    if all_new_segments:
        if progress_callback:
            progress_callback(0, 0, "Cleaning up repair copper (graze prune/nudge)...")
        with _rp_pin_snap(pcb_data, _rp_dst_snap):
            from pcb_modification import cleanup_plane_taps_grazing
            _scope = {s['net_id'] for s in all_new_segments}
            (all_new_segments, _gz_rm, _gz_nudge, _gz_swept,
             _gz_input_strips) = cleanup_plane_taps_grazing(
                pcb_data, all_new_segments, _scope, clearance=clearance,
                max_shift=config.grid_step / 2, all_new_vias=all_new_vias,
                hole_to_hole=config.hole_to_hole_clearance,
                protected_pads=_tapped_pads,
                same_net_pad_clearance=getattr(config, 'same_net_pad_clearance',
                                               -1.0))  # #581
        if _gz_rm:
            print(f"  Graze prune: removed {_gz_rm} grazing repair segment(s)")
        if _gz_nudge:
            print(f"  Graze nudge: re-bent grazing tap jog(s) on {_gz_nudge} net(s)")
        if _gz_swept:
            print(f"  Dead-end sweep: trimmed {_gz_swept} orphaned repair segment(s)")
        # #508 finding 2: INPUT copper the passes deleted from pcb_data must
        # reach the writer/GUI strip channel or the output re-emits it.
        if _gz_input_strips:
            file_strip_segments.extend(_gz_input_strips)
            print(f"  Graze/sweep passes removed {len(_gz_input_strips)} "
                  f"input-board segment(s); forwarded to the strip channel")

    # Issue #293: re-verify the signal nets that were connected when we started.
    # Ripped nets are excluded (they are honestly reported + stripped for a
    # reconnect pass); anything ELSE this pass broke is a repair bug -- surface
    # it loudly so the pipeline reconnects it instead of shipping it silently.
    _regressed_293 = []
    _audit_293_ids = set(_pre_connected_293 or ()) | set(inplace_reconnected_ids or ())
    if _audit_293_ids:
        _segs_now: Dict[int, list] = {}
        for _s in pcb_data.segments:
            _segs_now.setdefault(_s.net_id, []).append(_s)
        _vias_now: Dict[int, list] = {}
        for _v in pcb_data.vias:
            _vias_now.setdefault(_v.net_id, []).append(_v)
        for _nid in sorted(_audit_293_ids):
            if (_nid in (ripped_net_ids or [])
                    or _nid in {pr[0] for pr in partial_restores}) \
                    and _nid not in inplace_reconnected_ids:
                continue  # ripped/partial nets are reported for reconnect separately
            _pads = pcb_data.pads_by_net.get(_nid, [])
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _r = _cnc293(_nid, _segs_now.get(_nid, []), _vias_now.get(_nid, []),
                             _pads, _zones_by_net_293.get(_nid, []))
            if not _r.get('connected'):
                _net = pcb_data.nets.get(_nid)
                _regressed_293.append(
                    (_net.name if _net else f"net_{_nid}",
                     len(_r.get('disconnected_pads') or [])))
        if _regressed_293:
            print(f"\n{RED}WARNING: this repair pass DISCONNECTED "
                  f"{len(_regressed_293)} previously-connected signal net(s) "
                  f"(issue #293) - re-route them before shipping:{RESET}")
            for _nm, _ndisc in _regressed_293:
                print(f"  {RED}{_nm}: {_ndisc} pad(s) now disconnected{RESET}")

    # Wave 86 (GitHub #59, Codex M2/P2-M1/P2-L1): anchor unanchored mode-0 poured
    # zones on the non-GUI engine branch BEFORE printing SUMMARY, merging vias,
    # and board-vs-file ledger reconciliation so counts and written copper match.
    if not return_results and not dry_run:
        try:
            from plane_region_connector import anchor_unanchored_plane_zones as _anch_uz_eng
            _az_scope_eng = {}
            for _az_n, _az_l in zip(net_names, plane_layers):
                _az_scope_eng.setdefault(_az_n, set()).add(_az_l)
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _anch_res_eng = _anch_uz_eng(
                    pcb_data,
                    net_names=net_names,
                    scoped_net_layers=_az_scope_eng,
                    config=config,
                    clearance=clearance,
                    track_width=track_width,
                    min_track_width=min_track_width,
                    via_size=via_size,
                    via_drill=via_drill,
                    net_clearances=dict(getattr(config, 'net_clearances', None) or {}),
                    power_nets=power_nets,
                    power_nets_widths=power_nets_widths,
                    hole_to_hole_clearance=hole_to_hole_clearance,
                    board_edge_clearance=getattr(config, 'board_edge_clearance', 0.0),
                    same_net_pad_clearance=getattr(config, 'same_net_pad_clearance', -1.0),
                    strict_sizes=bool(strict_sizes or (min_track_width is not None and min_track_width >= track_width - 1e-6)),
                    project_from=input_file,
                    keepout_enabled=(bool(route_knobs.get('keepout_enabled')) if isinstance(route_knobs, dict) and 'keepout_enabled' in route_knobs else None),
                    keepout_layer=(route_knobs.get('keepout_layer') if isinstance(route_knobs, dict) and 'keepout_layer' in route_knobs else None),
                    preserve_board_mins=preserve_board_mins,
                    commit_narrowing_ledger=bool(dry_run or return_results),
                )
            if _anch_res_eng.get('narrowing_events'):
                _rp_staged_narrowing.extend(_anch_res_eng['narrowing_events'])
            _rp_local_anch = {
                'anchored_zones': list(_anch_res_eng.get('anchored_zones') or ()),
                'unresolved_zones': list(_anch_res_eng.get('unresolved_zones') or ()),
                'ungradable_zones': list(_anch_res_eng.get('ungradable_zones') or ()),
            }
            _set_last_unanchored_zone_anchor(dict(_rp_local_anch))
            if _anch_res_eng['anchored_zones']:
                for _as in _anch_res_eng['segments']:
                    all_new_segments.append({
                        'start': (_as.start_x, _as.start_y),
                        'end': (_as.end_x, _as.end_y),
                        'width': _as.width,
                        'layer': _as.layer,
                        'net_id': _as.net_id,
                    })
                for _av in _anch_res_eng['vias']:
                    all_new_vias.append({
                        'x': _av.x,
                        'y': _av.y,
                        'size': _av.size,
                        'drill': _av.drill,
                        'layers': list(_av.layers),
                        'net_id': _av.net_id,
                        'via_type': None,
                    })
                total_routes += len(_anch_res_eng['anchored_zones'])
                total_vias += len(_anch_res_eng['vias'])
                _az_lbls = ', '.join(
                    f"{_r['net']}/{_r['layer']}({_r['mode']})"
                    for _r in _anch_res_eng['anchored_zones'][:8]
                )
                print(f"  Anchored {len(_anch_res_eng['anchored_zones'])} unanchored plane zone(s): {_az_lbls}")
            if _anch_res_eng.get('unresolved_zones') or _anch_res_eng.get('ungradable_zones'):
                _az_u = len(_anch_res_eng.get('unresolved_zones') or ())
                _az_g = len(_anch_res_eng.get('ungradable_zones') or ())
                print(f"  WARNING: {_az_u} unanchored zone(s) unresolved, {_az_g} ungradable")
        except Exception as _az_ee:
            _rp_local_anch = {
                'anchored_zones': [],
                'unresolved_zones': [],
                'ungradable_zones': [{
                    'reason': f'anchor_exception: {type(_az_ee).__name__}: {_az_ee}',
                    'error': f'{type(_az_ee).__name__}: {_az_ee}',
                }],
            }
            _set_last_unanchored_zone_anchor(dict(_rp_local_anch))
            print(f"  (unanchored plane zone anchoring skipped: {_az_ee})")

    # Print summary
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"  Zones processed: {len(net_names)}")
    print(f"  Total routes added: {total_routes}")
    if total_vias > 0:
        print(f"  Total vias added: {total_vias}")
    if repair_pads:
        print(f"  Pad repair: {total_pads_repaired}/{total_pads_unconnected} unconnected pad(s) reconnected")
        if failed_repair_pads:
            # Run-6 fix: failed_repair_pads is a historical accumulator graded
            # by the KRT fill model, which under-credits narrow real fill
            # corridors (~0.05mm raster floor) -- it claimed pads unconnected
            # that KiCad's refilled pour connects (C16.2 class). Re-grade the
            # list against the exact/kicad oracle before printing; entries the
            # oracle proves connected are reported separately, not as opens.
            _confirmed, _cleared = list(failed_repair_pads), []
            try:
                if _gate_oracle_links[0] is None:
                    _q = _gate_oracle_query()
                    _gate_oracle_links[0] = (_GATE_CANCELLED if _q is None
                                             else _q)
                _olinks = (None if _gate_oracle_links[0] is _GATE_CANCELLED
                           else _gate_oracle_links[0])
                if _olinks is not False and _olinks is not None:
                    def _pad_open_per_oracle(entry):
                        # entry format: "REF.PAD (NET)"
                        try:
                            _refpad = entry.split(' ')[0]
                            _ref, _pn = _refpad.rsplit('.', 1)
                            _fp = pcb_data.footprints.get(_ref)
                            _pad = next(p for p in (_fp.pads if _fp else [])
                                        if p.pad_number == _pn)
                        except Exception:
                            return True     # unparseable: keep as open
                        for _net, _a, _b in _olinks:
                            for _e in (_a, _b):
                                if (abs(_e[0] - _pad.global_x) < 0.1
                                        and abs(_e[1] - _pad.global_y) < 0.1):
                                    return True
                        return False
                    _confirmed = [e for e in failed_repair_pads
                                  if _pad_open_per_oracle(e)]
                    _cleared = [e for e in failed_repair_pads
                                if e not in _confirmed]
            except Exception:
                pass    # incl. NameError when the gate closure never built
            if _cleared:
                print(f"  {len(_cleared)} reported-unconnected pad(s) are "
                      f"CONNECTED per KiCad's exact fill (model quantization): "
                      f"{', '.join(_cleared)}")
            if _confirmed:
                print(f"  Pads still unconnected: {', '.join(_confirmed)}")
            else:
                print("  Pads still unconnected: none (all model-only; "
                      "confirmed connected by the oracle)")
    if debug_lines and all_debug_lines:
        print(f"  Debug lines on User.4: {len(all_debug_lines)}")

    # Close soft joints in this run's copper (#334) -- see route_planes;
    # repair/reroute copper never passed through the cleanup pipeline.
    try:
        from pcb_modification import close_soft_joints
        _bridge_results: List[Dict] = []
        with _rp_pin_snap(pcb_data, _rp_dst_snap):
            _nb = close_soft_joints(_bridge_results, pcb_data, None, config)
        if _nb:
            for _br in _bridge_results:
                for _bs in _br.get('new_segments', []):
                    all_new_segments.append({
                        'start': (_bs.start_x, _bs.start_y),
                        'end': (_bs.end_x, _bs.end_y),
                        'width': _bs.width, 'layer': _bs.layer,
                        'net_id': _bs.net_id})
            print(f"  Closed {_nb} soft joint(s) in repair copper")
    except Exception as _e:
        print(f"  (soft-joint close skipped: {_e})")

    kv10_names = pcb_data.net_id_to_name if pcb_uses_name_nets(pcb_data) else None

    # GUI (return_results): hand the plane/repair copper + the ripped net ids
    # back; the partial-restore kept pieces were emitted (and the in-memory
    # rip-casualty reconnect ran) before the final fill-aware verification
    # above, for both fronts. No file is written here.

    # Reuse same-net vias that violate hole-to-hole (a region join can place a via a
    # grid cell from an existing same-net one). After ALL vias are collected (incl.
    # partial-restore kept vias above) and before both the GUI-return and file-write
    # paths, so CLI and GUI emit the same merged set.
    from pcb_modification import merge_close_same_net_vias
    with _rp_pin_snap(pcb_data, _rp_dst_snap):
        merge_close_same_net_vias(all_new_vias, all_new_segments, pcb_data,
                                  config.hole_to_hole_clearance)

    # Route trace (#482): the rip-casualty reconnect + round-2 join copper added
    # since the plane-join capture; then write <output>_routetrace.json.
    if _ptrace is not None:
        _ptrace.capture(pcb_data, 'plane-reconnect')
        _ptrace.dump(output_file, pcb_data)

    _reconcile_write_list_vs_board('final')

    _exclude_out_ids = (
        set(ripped_net_ids) | set(partial_ids) | set(inplace_reconnected_ids))
    # Codex P74-H3 & P75-H1: shared helper reconciling stripped segments against
    # `_orig_segments` by object identity, exact UUID+geometry, and counted exact
    # copper identity — used identically by BOTH file/CLI and GUI dedup stages!
    def _filter_kept_input_segments(_orig_list, _excl_net_ids, _strip_list):
        from collections import Counter as _ded_Counter
        def _ded_seg_key(_s_d):
            _p0 = (round(float(_s_d.start_x), 6), round(float(_s_d.start_y), 6))
            _p1 = (round(float(_s_d.end_x), 6), round(float(_s_d.end_y), 6))
            return (int(getattr(_s_d, 'net_id', 0) or 0), str(getattr(_s_d, 'layer', '') or ''), min(_p0, _p1), max(_p0, _p1), round(float(getattr(_s_d, 'width', 0.0)), 6), bool(getattr(_s_d, 'locked', False)))
        _orig_ids = {id(_s) for _s in _orig_list}
        _rm_ids = set()
        _rm_uuids = {}
        _rm_counts = _ded_Counter()
        for _st in _strip_list:
            if not hasattr(_st, 'start_x'):
                continue
            if id(_st) in _orig_ids:
                _rm_ids.add(id(_st))
                continue
            _sk = _ded_seg_key(_st)
            _su = str(getattr(_st, 'uuid', None) or '').strip()
            if _su:
                _rm_uuids[_su] = _sk
            else:
                _rm_counts[_sk] += 1
        _kept = []
        for _s in _orig_list:
            if _s.net_id in _excl_net_ids or id(_s) in _rm_ids:
                continue
            _sk = _ded_seg_key(_s)
            _su = str(getattr(_s, 'uuid', None) or '').strip()
            if _su and _su in _rm_uuids and _rm_uuids[_su] == _sk:
                _rm_uuids.pop(_su, None)
                continue
            if _rm_counts[_sk] > 0:
                _rm_counts[_sk] -= 1
                continue
            _kept.append(_s)
        return _kept

    _kept_input_segs = _filter_kept_input_segments(_orig_segments, _exclude_out_ids, file_strip_segments)
    all_new_segments[:], _dropped_dup_segs = _deduplicate_exact_segments(
        all_new_segments, existing_segments=_kept_input_segs,
        pcb_data=pcb_data, strip_existing_out=file_strip_segments)
    if _dropped_dup_segs:
        print(f"  Deduplicated {_dropped_dup_segs} exact-geometry stacked segment(s)")

    if return_results:
        # GUI/stress parity (gap closure): the CLI main runs post-passes on
        # its written file that the GUI path used to skip -- the shared
        # plane-copper cleanup runs here, in memory (the rip-casualty
        # self-reconnect now runs for BOTH fronts before the final fill-aware
        # verification above; the kicad-oracle recheck runs in the planes tab
        # after apply, where the LIVE board can be temp-saved).
        # Shared plane-copper cleanup, in memory (the CLI runs
        # clean_plane_copper on its written file). Removed emissions drop
        # from all_new_* in place; removed INPUT copper is returned in the
        # new strip channel for the GUI applier.
        # Codex P77-H6: preserve already-established guaranteed-join strips even if
        # post-route cleanup raises!
        _strip_segments = list(file_strip_segments) + list(file_strip_vias)
        try:
            from types import SimpleNamespace
            from cleanup_pipeline import run_post_route_cleanup
            _scope = set()
            for _nname in net_names:
                for _nid, _net in pcb_data.nets.items():
                    if _net.name == _nname:
                        _scope.add(_nid)
            # The emissions here are DICTS for the GUI applier, but this
            # run's copper also lives in pcb_data as real objects (the
            # engine appends as it routes) -- so run the pipeline against
            # pcb_data with an empty write-list: every removal comes back
            # as an input strip, and additions come back as cleanup result
            # entries. Strips matching an emission dict drop that dict
            # (the applier adds AFTER it deletes, so a strip of not-yet-
            # added copper would no-op and the deleted copper would ship);
            # the rest go to the GUI strip channel.
            _res_wrap = []
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _out = run_post_route_cleanup(
                    _res_wrap, pcb_data, _scope,
                    SimpleNamespace(clearance=clearance, grid_step=grid_step, track_width=track_width),
                    label='Plane ', phantom=False, via_nudge=False, neck=False,
                    microshift_max_shift=grid_step,
                    # 13 passes that reported nothing: the status bar sat on the
                    # previous phase's label for the whole cleanup.
                    progress_callback=progress_callback)
            # Codex P79-M5: preserve full segment/via attributes (uuid, locked, free,
            # tenting_attrs, via_type, layers) for cleanup-generated GUI additions!
            for _r in _res_wrap:
                for _s in (_r.get('new_segments') or []):
                    all_new_segments.append(
                        {'start': (_s.start_x, _s.start_y),
                         'end': (_s.end_x, _s.end_y),
                         'width': _s.width, 'layer': _s.layer,
                         'net_id': _s.net_id,
                         'locked': bool(getattr(_s, 'locked', False)),
                         'uuid': str(getattr(_s, 'uuid', None) or '').strip()})
                for _v in (_r.get('new_vias') or []):
                    _vl_c = getattr(_v, 'layers', None)
                    all_new_vias.append(
                        {'x': _v.x, 'y': _v.y, 'size': _v.size,
                         'drill': _v.drill,
                         'layers': (list(_vl_c) if _vl_c is not None else ['F.Cu', 'B.Cu']),
                         'net_id': _v.net_id,
                         'via_type': getattr(_v, 'via_type', 'through'),
                         'tenting_attrs': getattr(_v, 'tenting_attrs', None),
                         'free': bool(getattr(_v, 'free', False)),
                         'locked': bool(getattr(_v, 'locked', False)),
                         'uuid': str(getattr(_v, 'uuid', None) or '').strip()})

            # Codex P77-H6: 6-decimal, layer/width/span/type/protection/UUID-aware
            # multiset reconciliation so stacked microvias and coincident multilayer
            # segments NEVER collapse in the GUI strip channel!
            def _gui_norm_tent(_ta):
                if not _ta:
                    return ()
                if isinstance(_ta, dict):
                    return tuple(sorted((str(k), ' '.join(str(v).split())) for k, v in _ta.items() if v is not None and str(v).strip()))
                if isinstance(_ta, (list, tuple)):
                    return tuple(str(x) for x in _ta)
                return (str(_ta),)

            def _gui_skey(_s):
                if isinstance(_s, dict):
                    a0 = (round(float(_s['start'][0]), 6), round(float(_s['start'][1]), 6))
                    a1 = (round(float(_s['end'][0]), 6), round(float(_s['end'][1]), 6))
                    return (
                        min(a0, a1), max(a0, a1),
                        str(_s.get('layer') or ''), int(_s.get('net_id') or 0),
                        round(float(_s.get('width', 0.0)), 6), bool(_s.get('locked', False)),
                    )
                a0 = (round(float(_s.start_x), 6), round(float(_s.start_y), 6))
                a1 = (round(float(_s.end_x), 6), round(float(_s.end_y), 6))
                return (
                    min(a0, a1), max(a0, a1),
                    str(getattr(_s, 'layer', '') or ''), int(getattr(_s, 'net_id', 0) or 0),
                    round(float(getattr(_s, 'width', 0.0)), 6), bool(getattr(_s, 'locked', False)),
                )

            def _gui_vkey(_v):
                if isinstance(_v, dict):
                    _vt = str(_v.get('via_type') or 'through').strip() or 'through'
                    _vl = tuple(_v.get('layers') or ('F.Cu', 'B.Cu')) if _vt != 'through' else ('F.Cu', 'B.Cu')
                    return (
                        round(float(_v['x']), 6), round(float(_v['y']), 6), int(_v.get('net_id') or 0),
                        round(float(_v.get('size', 0.0)), 6), round(float(_v.get('drill', 0.0)), 6),
                        _vt, _vl, bool(_v.get('locked', False)), bool(_v.get('free', False)),
                        _gui_norm_tent(_v.get('tenting_attrs')),
                    )
                _vt = str(getattr(_v, 'via_type', None) or 'through').strip() or 'through'
                _vl = tuple(getattr(_v, 'layers', None) or ('F.Cu', 'B.Cu')) if _vt != 'through' else ('F.Cu', 'B.Cu')
                return (
                    round(float(_v.x), 6), round(float(_v.y), 6), int(getattr(_v, 'net_id', 0) or 0),
                    round(float(getattr(_v, 'size', 0.0)), 6), round(float(getattr(_v, 'drill', 0.0)), 6),
                    _vt, _vl, bool(getattr(_v, 'locked', False)), bool(getattr(_v, 'free', False)),
                    _gui_norm_tent(getattr(_v, 'tenting_attrs', None)),
                )

            # Codex P78-M3: cancel cleanup removals against staged `all_new_*` emission
            # dicts using exact `(uuid, key)` matching (fresh-UUID GJ additions match by
            # exact `(uuid, key)` while UUID-less additions match UUID-less removals);
            # ONLY unmatched genuine original-board copper enters `_strip_segments`!
            _s_uuid_bkts = {}
            _s_anon_bkts = {}
            for _s in (_out.input_strip_segments or ()):
                _su = str(getattr(_s, 'uuid', None) or '').strip()
                _sk = _gui_skey(_s)
                if _su:
                    _s_uuid_bkts.setdefault((_su, _sk), []).append(_s)
                else:
                    _s_anon_bkts.setdefault(_sk, []).append(_s)
            _kept_dicts = []
            for _d in all_new_segments:
                _du = str(_d.get('uuid') or '').strip() if isinstance(_d, dict) else str(getattr(_d, 'uuid', None) or '').strip()
                _dk = _gui_skey(_d)
                _bkt = _s_uuid_bkts.get((_du, _dk)) if _du else _s_anon_bkts.get(_dk)
                if _bkt:
                    _bkt.pop(0)
                else:
                    _kept_dicts.append(_d)
            all_new_segments[:] = _kept_dicts
            _cln_strips = []
            for _bkt in _s_uuid_bkts.values():
                _cln_strips.extend(_bkt)
            for _bkt in _s_anon_bkts.values():
                _cln_strips.extend(_bkt)

            _v_uuid_bkts = {}
            _v_anon_bkts = {}
            for _v in (getattr(_out, 'input_strip_vias', []) or ()):
                _vu = str(getattr(_v, 'uuid', None) or '').strip()
                _vk = _gui_vkey(_v)
                if _vu:
                    _v_uuid_bkts.setdefault((_vu, _vk), []).append(_v)
                else:
                    _v_anon_bkts.setdefault(_vk, []).append(_v)
            _kept_vdicts = []
            for _d in all_new_vias:
                _du = str(_d.get('uuid') or '').strip() if isinstance(_d, dict) else str(getattr(_d, 'uuid', None) or '').strip()
                _vk = _gui_vkey(_d)
                _bkt = _v_uuid_bkts.get((_du, _vk)) if _du else _v_anon_bkts.get(_vk)
                if _bkt:
                    _bkt.pop(0)
                else:
                    _kept_vdicts.append(_d)
            all_new_vias[:] = _kept_vdicts
            for _bkt in _v_uuid_bkts.values():
                _cln_strips.extend(_bkt)
            for _bkt in _v_anon_bkts.values():
                _cln_strips.extend(_bkt)
            _strip_segments = _cln_strips + list(file_strip_segments) + list(file_strip_vias)
        except Exception as _e:
            print(f"{RED}  in-memory plane cleanup failed: {_e}{RESET}")
        # Wave 86 (GitHub #59): anchor any unanchored mode-0 poured zones in
        # (net, plane_layer) scope before thermal reinforcement so KiCad's
        # island remover prunes unanchored slivers -> 0 isolated_copper.
        try:
            from plane_region_connector import anchor_unanchored_plane_zones as _anch_uz_gui
            _az_scope_gui = {}
            for _az_n, _az_l in zip(net_names, plane_layers):
                _az_scope_gui.setdefault(_az_n, set()).add(_az_l)
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _anch_res_gui = _anch_uz_gui(
                    pcb_data,
                    net_names=net_names,
                    scoped_net_layers=_az_scope_gui,
                    config=config,
                    clearance=clearance,
                    track_width=track_width,
                    min_track_width=min_track_width,
                    via_size=via_size,
                    via_drill=via_drill,
                    net_clearances=dict(getattr(config, 'net_clearances', None) or {}),
                    power_nets=power_nets,
                    power_nets_widths=power_nets_widths,
                    hole_to_hole_clearance=hole_to_hole_clearance,
                    board_edge_clearance=getattr(config, 'board_edge_clearance', 0.0),
                    same_net_pad_clearance=getattr(config, 'same_net_pad_clearance', -1.0),
                    strict_sizes=bool(strict_sizes or (min_track_width is not None and min_track_width >= track_width - 1e-6)),
                    project_from=input_file,
                    keepout_enabled=(bool(route_knobs.get('keepout_enabled')) if isinstance(route_knobs, dict) and 'keepout_enabled' in route_knobs else None),
                    keepout_layer=(route_knobs.get('keepout_layer') if isinstance(route_knobs, dict) and 'keepout_layer' in route_knobs else None),
                    preserve_board_mins=preserve_board_mins,
                    commit_narrowing_ledger=True,
                )
            _rp_local_anch = {
                'anchored_zones': list(_anch_res_gui.get('anchored_zones') or ()),
                'unresolved_zones': list(_anch_res_gui.get('unresolved_zones') or ()),
                'ungradable_zones': list(_anch_res_gui.get('ungradable_zones') or ()),
            }
            _set_last_unanchored_zone_anchor(dict(_rp_local_anch))

            if _anch_res_gui['anchored_zones']:
                total_routes += len(_anch_res_gui['anchored_zones'])
                total_vias += len(_anch_res_gui['vias'])
                for _as in _anch_res_gui['segments']:
                    all_new_segments.append({
                        'start': (_as.start_x, _as.start_y),
                        'end': (_as.end_x, _as.end_y),
                        'width': _as.width,
                        'layer': _as.layer,
                        'net_id': _as.net_id,
                    })
                for _av in _anch_res_gui['vias']:
                    all_new_vias.append({
                        'x': _av.x,
                        'y': _av.y,
                        'size': _av.size,
                        'drill': _av.drill,
                        'layers': list(_av.layers),
                        'net_id': _av.net_id,
                        'via_type': None,
                    })
                _az_lbls = ', '.join(
                    f"{_r['net']}/{_r['layer']}({_r['mode']})"
                    for _r in _anch_res_gui['anchored_zones'][:8]
                )
                print(f"  Anchored {len(_anch_res_gui['anchored_zones'])} unanchored plane zone(s): {_az_lbls}")
                print(f"  Total routes added (after unanchored-zone anchoring): {total_routes}")
            if _anch_res_gui.get('unresolved_zones') or _anch_res_gui.get('ungradable_zones'):
                _az_u = len(_anch_res_gui.get('unresolved_zones') or ())
                _az_g = len(_anch_res_gui.get('ungradable_zones') or ())
                print(f"  WARNING: {_az_u} unanchored zone(s) unresolved, {_az_g} ungradable")
        except Exception as _az_e:
            _rp_local_anch = {
                'anchored_zones': [],
                'unresolved_zones': [],
                'ungradable_zones': [{
                    'reason': f'anchor_exception: {type(_az_e).__name__}: {_az_e}',
                    'error': f'{type(_az_e).__name__}: {_az_e}',
                }],
            }
            _set_last_unanchored_zone_anchor(dict(_rp_local_anch))
            print(f"  (unanchored plane zone anchoring skipped: {_az_e})")
        # Codex P53-M3, P54-M1, P68-H1: GUI return path MUST roll back earlier
        # repair mutations using invocation-local `_rp_local_anch` (NEVER global
        # LAST_UNANCHORED_ZONE_ANCHOR) so concurrent repairs cannot suppress rollback!
        _gui_anch_bad = any(
            isinstance(_z_g, dict) and (
                str(_z_g.get('reason', '')).startswith(('invalid_config', 'anchor_exception', 'clearance_policy_error', 'routing_keepouts_error', 'keepout_parse_error', 'via_size_lookup_error', 'sizing_rule_resolution_error', 'rule_resolution_error', 'sense_graph_error'))
                or 'error' in _z_g
            )
            for _z_g in ((_rp_local_anch or {}).get('ungradable_zones') or ())
        )
        if _gui_anch_bad:
            pcb_data.segments[:] = _orig_segments
            pcb_data.vias[:] = _orig_vias
            return (0, 0, [], [], [], [])
        # GitHub #51: reinforce any 1-spoke inner-layer starved_thermal PTH pads
        # on processed plane nets with a short DRC-verified direct-connect track
        # into the connected pour (runs after cleanup so dead-end/cycle pruning
        # cannot remove it).
        try:
            from plane_fragility import reinforce_starved_thermals as _rf_st_gui
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _rf_added_gui = _rf_st_gui(
                    pcb_data,
                    net_names=net_names,
                    config=config,
                    clearance=clearance,
                    track_width=track_width,
                    min_track_width=min_track_width,
                    net_clearances=getattr(config, 'net_clearances', None),
                    strict_sizes=(min_track_width is not None and min_track_width >= track_width - 1e-6),
                    board_edge_clearance=getattr(config, 'board_edge_clearance', 0.0),
                    project_from=input_file,
                )
            if _rf_added_gui:
                for _rec in _rf_added_gui:
                    _rs = _rec['segment']
                    all_new_segments.append({
                        'start': (_rs.start_x, _rs.start_y),
                        'end': (_rs.end_x, _rs.end_y),
                        'width': _rs.width,
                        'layer': _rs.layer,
                        'net_id': _rs.net_id,
                    })
                _rf_lbls = ', '.join(
                    f"{_r['ref']}.{_r['pad']} ({_r['net']}/{_r['layer']})"
                    for _r in _rf_added_gui[:8]
                )
                print(f"  Reinforced {len(_rf_added_gui)} starved thermal pad(s): {_rf_lbls}")
        except Exception as _rf_e:
            print(f"  (starved-thermal reinforcement skipped: {_rf_e})")
        # The GUI deletes every returned net's old board copper before adding
        # all_new_*; partial nets' kept pieces ride the emissions, so include
        # them in the deletion set (strip-and-replace parity).
        _gui_excl = (
            set(ripped_net_ids) | set(partial_ids)
            | set(inplace_reconnected_ids))
        _gui_kept_input = _filter_kept_input_segments(_orig_segments, _gui_excl, _strip_segments)
        all_new_segments[:], _ = _deduplicate_exact_segments(
            all_new_segments, existing_segments=_gui_kept_input,
            pcb_data=pcb_data, strip_existing_out=_strip_segments)
        _rj_nar_gui = getattr(config, '_wave86_staged_join_narrowing', None)
        if _rj_nar_gui:
            from plane_region_connector import commit_narrowing_events as _rp_commit_nar_g
            _rp_commit_nar_g(_reconcile_join_narrowing_events(_rj_nar_gui, all_new_segments))
        if progress_callback:
            progress_callback(1, 1, "Plane repair complete")
        return (total_routes, total_regions, all_new_vias, all_new_segments,
                ripped_net_ids + partial_ids + inplace_reconnected_ids,
                _strip_segments)


    _rp_anchor_invalid = any(
        isinstance(_z_i, dict) and (
            str(_z_i.get('reason', '')).startswith(('invalid_config', 'anchor_exception', 'clearance_policy_error', 'routing_keepouts_error', 'keepout_parse_error', 'via_size_lookup_error', 'sizing_rule_resolution_error', 'rule_resolution_error', 'sense_graph_error'))
            or 'error' in _z_i
        )
        for _z_i in ((_rp_local_anch or {}).get('ungradable_zones') or ())
    )
    if dry_run:
        print("\nDry run - no output file written")
    elif _rp_anchor_invalid or not _rp_check_out_siblings(_rp_dst_snap):
        # Codex P44-H4, P65-L2, P67-H3: use invocation-local `_rp_local_anch`
        # so concurrent repairs can NEVER erase each other's fatal diagnostics!
        pcb_data.segments[:] = _orig_segments
        pcb_data.vias[:] = _orig_vias
        _preserved_ug = (
            list((_rp_local_anch or {}).get('ungradable_zones') or ())
            if _rp_anchor_invalid else []
        )
        _set_last_unanchored_zone_anchor({
            'vias': [],
            'segments': [],
            'anchored_zones': [],
            'unresolved_zones': [],
            'ungradable_zones': _preserved_ug if _preserved_ug else [{
                'net': ','.join(str(n) for n in (net_names or ())),
                'layer': ','.join(str(l) for l in (plane_layers or ())),
                'reason': 'invalid_config',
            }],
        })
        return (0, 0)
    elif total_routes > 0 or total_pads_repaired > 0 or all_new_segments or all_new_vias \
            or ripped_net_ids or partial_ids or inplace_reconnected_ids:
        print(f"\nWriting output to {output_file}...")
        # Strip the ripped signal nets' copper from the output - they are left
        # unrouted for a subsequent route.py pass to reconnect (#141 reverted).
        # Partially-restored nets are stripped too; their kept pieces are in
        # all_new_segments/all_new_vias (replacement).
        _rp_wo_cstate = {'committed': False}
        try:
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                _written_pcb_b = _write_output(
                    input_file, output_file, all_new_segments, all_new_vias, all_debug_lines,
                    net_id_to_name=kv10_names,
                    exclude_net_ids=(ripped_net_ids + partial_ids
                                     + inplace_reconnected_ids),
                    removed_segments=file_strip_segments,
                    removed_vias=file_strip_vias,
                    add_teardrops=add_teardrops,
                    source_bytes=_rp_src_pcb_bytes,
                    source_digest=_rp_src_pcb_digest,
                    dst_pcb_check=((_rp_init_out_phys, _rp_init_dst_pcb_st) if _rp_init_dst_pcb_tracked else None),
                    alias_check=_rp_alias_check,
                    orig_mode=_rp_init_dst_pcb_mode,
                    commit_state=_rp_wo_cstate,
                    dst_orig_bytes=_rp_init_dst_pcb_bytes,
                    dst_orig_digest=_rp_init_dst_pcb_digest,
                )
            # Codex P71-H8 & P71-M3: surface any preserved backup / displaced paths on success-with-warnings!
            _wo_pw_now = get_last_publish_cleanup_warnings()
            if (_rp_wo_cstate.get('preserved_backup') or _rp_wo_cstate.get('displaced_paths')
                    or _rp_wo_cstate.get('residual_recovery_paths') or _rp_wo_cstate.get('residual_quarantine_dirs')
                    or _rp_wo_cstate.get('post_commit_unstable') or _rp_wo_cstate.get('resync_required') or _wo_pw_now):
                _cur_a_wo = dict(get_last_unanchored_zone_anchor() or {})
                if _rp_wo_cstate.get('preserved_backup'):
                    _cur_a_wo['preserved_backup'] = _rp_wo_cstate['preserved_backup']
                if _rp_wo_cstate.get('displaced_paths'):
                    _cur_a_wo['displaced_paths'] = list(_rp_wo_cstate['displaced_paths'])
                if _rp_wo_cstate.get('residual_recovery_paths'):
                    _cur_a_wo['residual_recovery_paths'] = list(_rp_wo_cstate['residual_recovery_paths'])
                if _rp_wo_cstate.get('residual_quarantine_dirs'):
                    _cur_a_wo['residual_quarantine_dirs'] = list(_rp_wo_cstate['residual_quarantine_dirs'])
                if _rp_wo_cstate.get('post_commit_unstable'):
                    _cur_a_wo['post_commit_unstable'] = _rp_wo_cstate['post_commit_unstable']
                    _cur_a_wo['resync_required'] = True
                elif _rp_wo_cstate.get('resync_required'):
                    _cur_a_wo['resync_required'] = True
                if _wo_pw_now:
                    _cur_a_wo['publish_warnings'] = list(dict.fromkeys(list(_cur_a_wo.get('publish_warnings') or ()) + list(_wo_pw_now)))
                _set_last_unanchored_zone_anchor(_cur_a_wo)
            # Codex P52-H5 & P53-H4: PCB is now durably committed -- post-commit bookkeeping
            # MUST NEVER roll back live copper or siblings!
            _rp_wo_cstate['committed'] = True
            # Codex P90-H5: record verified write identity in BOTH live AND file mode!
            if isinstance(_written_pcb_b, bytes) and output_file:
                _pfs_wo_all = _rp_wo_cstate.get('published_fd_stat')
                if _pfs_wo_all is not None and len(_pfs_wo_all) >= 2:
                    repair_planes._last_write_meta = {
                        'alias_abs': os.path.abspath(output_file),
                        'dev_ino': (_pfs_wo_all[0], _pfs_wo_all[1]),
                        'stat_sig': _rp_wo_cstate.get('published_stat_sig') or (tuple(_pfs_wo_all[:5]) if len(_pfs_wo_all) >= 5 else None),
                        'digest': _rp_hl.sha256(_written_pcb_b).hexdigest(),
                    }
            if _live_pcb_passed and isinstance(_written_pcb_b, bytes) and input_file and output_file:
                try:
                    _is_inplace_post = (
                        (_rp_init_out_phys and _rp_init_in_phys and _rp_init_out_phys == _rp_init_in_phys)
                        or os.path.realpath(output_file) == os.path.realpath(input_file)
                    )
                    if _is_inplace_post:
                        _new_post_dig = _rp_hl.sha256(_written_pcb_b).hexdigest()
                        pcb_data._wave86_raw_bytes = _written_pcb_b
                        pcb_data._wave86_raw_digest = _new_post_dig
                        # Codex P84-M2: keep publication digest/meta synchronized after in-place commit!
                        if getattr(pcb_data, '_wave86_published_digest', None) is not None:
                            pcb_data._wave86_published_digest = _new_post_dig
                            pcb_data._wave86_published_path = _rp_init_out_phys or os.path.realpath(output_file)
                        # Codex P85-M1: use ALREADY VERIFIED published_fd_stat from commit state
                        # (NEVER call post-commit os.stat() which could adopt a competing inode or fail open!)
                        _pm_post = getattr(pcb_data, '_wave86_published_meta', None)
                        if isinstance(_pm_post, dict):
                            _pm_post = dict(_pm_post)
                            _pm_post['digest'] = _new_post_dig
                            _pm_post['phys'] = _rp_init_out_phys or os.path.realpath(output_file)
                            _pfs_wo = _rp_wo_cstate.get('published_fd_stat')
                            if _pfs_wo is not None and len(_pfs_wo) >= 2:
                                _pm_post['dev_ino'] = (_pfs_wo[0], _pfs_wo[1])
                                _pm_post['stat_sig'] = _rp_wo_cstate.get('published_stat_sig') or (tuple(_pfs_wo[:5]) if len(_pfs_wo) >= 5 else None)
                            elif _pm_post.get('dev_ino') is not None:
                                _pm_post['capture_failed'] = True
                            pcb_data._wave86_published_meta = _pm_post
                        _pfs_wo_m = _rp_wo_cstate.get('published_fd_stat')
                        if _pfs_wo_m is not None and len(_pfs_wo_m) >= 2:
                            repair_planes._last_write_meta = {
                                'alias_abs': os.path.abspath(output_file),
                                'dev_ino': (_pfs_wo_m[0], _pfs_wo_m[1]),
                                'stat_sig': _rp_wo_cstate.get('published_stat_sig') or (tuple(_pfs_wo_m[:5]) if len(_pfs_wo_m) >= 5 else None),
                                'digest': _new_post_dig,
                            }
                except OSError:
                    pass
        except Exception as _pub_err:
            if (_rp_wo_cstate.get('committed')
                    and not _rp_wo_cstate.get('post_commit_mismatch')
                    and not _rp_wo_cstate.get('post_commit_unstable')):
                raise
            # Codex P61-M4: on post-commit metadata-only instability (irreversible
            # disk commit whose payload verified, only mtime/ctime churned), keep
            # live copper & raw bytes synchronized with disk while STILL failing
            # closed with `post_commit_unstable` + `resync_required: True`!
            if _rp_wo_cstate.get('committed') and _rp_wo_cstate.get('post_commit_unstable'):
                _cb_u = _rp_wo_cstate.get('committed_bytes')
                if _live_pcb_passed and isinstance(_cb_u, bytes) and input_file and output_file:
                    try:
                        _is_inpl_u = (
                            (_rp_init_out_phys and _rp_init_in_phys and _rp_init_out_phys == _rp_init_in_phys)
                            or os.path.realpath(output_file) == os.path.realpath(input_file)
                        )
                        if _is_inpl_u:
                            pcb_data._wave86_raw_bytes = _cb_u
                            pcb_data._wave86_raw_digest = _rp_hl.sha256(_cb_u).hexdigest()
                    except OSError:
                        pass
            else:
                # Codex P47-M2: UNCONDITIONALLY roll back live copper and invalidate
                # provisional anchor results on ANY pre-commit publication failure!
                pcb_data.segments[:] = _orig_segments
                pcb_data.vias[:] = _orig_vias
            _rp_err_anch = {
                'vias': [],
                'segments': [],
                'anchored_zones': [],
                'unresolved_zones': [],
                'ungradable_zones': [{
                    'net': ','.join(str(n) for n in (net_names or ())),
                    'layer': ','.join(str(l) for l in (plane_layers or ())),
                    'reason': 'invalid_config',
                }],
                'post_commit_mismatch': _rp_wo_cstate.get('post_commit_mismatch'),
            }
            if _rp_wo_cstate.get('post_commit_unstable'):
                _rp_err_anch['post_commit_unstable'] = _rp_wo_cstate.get('post_commit_unstable')
                _rp_err_anch['resync_required'] = True
            if _rp_wo_cstate.get('post_commit_mismatch'):
                _rp_err_anch['resync_required'] = True
            if _rp_wo_cstate.get('preserved_backup'):
                _rp_err_anch['preserved_backup'] = _rp_wo_cstate.get('preserved_backup')
            if _rp_wo_cstate.get('displaced_paths'):
                _rp_err_anch['displaced_paths'] = list(_rp_wo_cstate['displaced_paths'])
            if _rp_wo_cstate.get('residual_recovery_paths'):
                _rp_err_anch['residual_recovery_paths'] = list(_rp_wo_cstate['residual_recovery_paths'])
            if _rp_wo_cstate.get('residual_quarantine_dirs'):
                _rp_err_anch['residual_quarantine_dirs'] = list(_rp_wo_cstate['residual_quarantine_dirs'])
            if _rp_wo_cstate.get('restored_original'):
                _rp_err_anch['restored_original'] = True
            _rp_cw1 = get_last_publish_cleanup_warnings()
            if _rp_cw1:
                _rp_err_anch['cleanup_warnings'] = _rp_cw1
                _rp_err_anch['publish_warnings'] = list(dict.fromkeys(_rp_cw1))
            _set_last_unanchored_zone_anchor(_rp_err_anch)
            if (isinstance(_pub_err, (OSError, ValueError))
                    or (isinstance(_pub_err, RuntimeError) and (
                        'output sibling' in str(_pub_err)
                        or 'input pcb changed' in str(_pub_err)
                        or 'output symlink retargeted' in str(_pub_err)
                        or 'competing output pcb' in str(_pub_err)
                        or 'staged pcb ' in str(_pub_err)
                        or 'destination pcb ' in str(_pub_err)
                        or 'conditional atomic replacement unavailable' in str(_pub_err)
                        or 'staged copy ' in str(_pub_err)
                        or 'post-commit verification remained unstable' in str(_pub_err)
                        or 'failed to strip ' in str(_pub_err)
                    ))):
                return (0, 0)
            raise
        _rj_nar_f = getattr(config, '_wave86_staged_join_narrowing', None) or []
        if _rp_staged_narrowing or _rj_nar_f:
            from plane_region_connector import commit_narrowing_events as _rp_commit_nar
            _rp_commit_nar(list(_rp_staged_narrowing) + _reconcile_join_narrowing_events(_rj_nar_f, all_new_segments))
        print(f"Output written to {output_file}")
        print("Note: Open in KiCad and press 'B' to refill zones")

        # Board-vs-file ledger (KICAD_BOARD_LEDGER=1, #508): the written file
        # must match pcb_data for every net this run touched -- this engine
        # had NO ledger call and both #463 and the #508 findings sat on
        # unledgered paths. No-op unless the env var is set.
        from cleanup_pipeline import verify_written_file_parity
        _ledger_scope = sorted(set(net_ids)
                               | set(ripped_net_ids) | set(partial_ids)
                               | set(inplace_reconnected_ids)
                               | {d['net_id'] for d in all_new_segments}
                               | {d['net_id'] for d in all_new_vias})
        verify_written_file_parity(output_file, pcb_data, _ledger_scope,
                                   label=' planes-repair')
    else:
        # Codex P69-H6: when shipping unchanged input to disk, ensure live
        # pcb_data matches disk copper (never leave staged/discarded copper in memory)!
        pcb_data.segments[:] = _orig_segments
        pcb_data.vias[:] = _orig_vias
        print("\nNo routes added - copying input to output unchanged")
        import io as _cp_io
        import uuid as _cp_uuid
        _cp_phys_out = _rp_init_out_phys or (os.path.realpath(output_file) if os.path.islink(output_file) else output_file)
        _cp_phys_in = _rp_init_in_phys or (os.path.realpath(input_file) if (input_file and os.path.islink(input_file)) else input_file)
        _cp_seeded = []
        _cp_own = {}
        _cp_tmp = None
        _cp_tmp_created = False
        _cp_commit_state = {'committed': False}
        _cp_tdir = os.path.dirname(_cp_phys_out) or '.'
        _cp_tdir_fd = None
        try:
            if not _verify_alias_unchanged(_rp_alias_check):
                raise RuntimeError(f'output symlink retargeted before publication: {output_file}')
            try:
                _cp_tdir_fd = os.open(_cp_tdir, os.O_RDONLY)
            except OSError:
                _cp_tdir_fd = None
            with _rp_pin_snap(pcb_data, _rp_dst_snap):
                if _cp_phys_out and _cp_phys_in and os.path.abspath(_cp_phys_out) != os.path.abspath(_cp_phys_in):
                    from fix_kicad_drc_settings import seed_project_for_output, track_carried_siblings as _cp_track_sib
                    with _cp_track_sib() as _cp_own:
                        _cp_seeded = list(seed_project_for_output(_cp_phys_out, _cp_phys_in) or ())
                # Codex P48-L1: write raw captured bytes directly to preserve exact CRLF/LF bytes!
                if _rp_src_pcb_bytes is not None:
                    _cp_raw = _rp_src_pcb_bytes
                else:
                    with open(_cp_phys_in, 'rb') as f:
                        _cp_raw = f.read()
                from fix_kicad_drc_settings import _stat_tuple_from_file as _cp_st_file
                _cp_tmp_dig = _rp_hl.sha256(_cp_raw).hexdigest()
                _cp_tmp_fd_st = None
                _cp_tmp = f"{_cp_phys_out}.{os.getpid()}.{_cp_uuid.uuid4().hex}.tmp"
                with open(_cp_tmp, 'xb') as f:
                    _cp_tmp_created = True
                    _cp_tmp_fd_st = _cp_st_file(f, _cp_tmp)
                    if _cp_tmp_fd_st is None:
                        _cp_tmp_created = False
                        _record_publish_warning(
                            f'WARNING: residual unverified staged file {_cp_tmp} left after descriptor fstat failure'
                        )
                        raise OSError(f'unable to capture descriptor ownership for {_cp_tmp}')
                    import stat as _cp_st_m2
                    if _rp_init_dst_pcb_mode is not None:
                        os.fchmod(f.fileno(), _rp_init_dst_pcb_mode)
                    _cp_pre_mode = _cp_st_m2.S_IMODE(os.fstat(f.fileno()).st_mode)
                    _cp_nw = f.write(_cp_raw)
                    if _cp_nw != len(_cp_raw):
                        raise OSError(f'short write on staged copy {_cp_tmp}')
                    f.flush()
                    _cp_post_st = _cp_st_file(f, _cp_tmp)
                    if _cp_post_st is None or _cp_post_st[:2] != _cp_tmp_fd_st[:2] or _cp_post_st[2] != len(_cp_raw):
                        raise OSError(f'staged copy descriptor mismatch on {_cp_tmp}')
                    _cp_fs_fin = os.fstat(f.fileno())
                    _cp_tmp_t5 = (
                        _cp_fs_fin.st_dev, _cp_fs_fin.st_ino, _cp_fs_fin.st_size,
                        _cp_fs_fin.st_mtime_ns, _cp_fs_fin.st_ctime_ns,
                    )
                    _cp_tmp_mode = _cp_st_m2.S_IMODE(_cp_fs_fin.st_mode)
                    if _cp_tmp_mode != _cp_pre_mode or (_rp_init_dst_pcb_mode is not None and _cp_tmp_mode != _rp_init_dst_pcb_mode):
                        raise OSError(f'staged copy permissions changed during write on {_cp_tmp}')
                    _cp_tmp_fd_st = _cp_post_st
                _cp_sib_tgts = []
                if isinstance(_rp_dst_snap, dict):
                    _cp_sib_tgts.append((_cp_phys_out, _rp_dst_snap))
                    _cp_out_abs = os.path.abspath(output_file)
                    if _cp_out_abs != os.path.abspath(_cp_phys_out):
                        _cp_sib_tgts.append((_cp_out_abs, _rp_dst_snap))
                _cp_dst_chk = (
                    (_rp_init_out_phys, _rp_init_dst_pcb_st, _rp_init_dst_pcb_mode)
                    if _rp_init_dst_pcb_tracked else None
                )
                _cp_stg_chk = (_cp_tmp, _cp_tmp_fd_st, _cp_tmp_dig, _cp_tmp_mode, _cp_tmp_t5)
                if not _verify_commit_stability(
                    _cp_phys_in, _rp_src_pcb_digest, _cp_sib_tgts,
                    dst_pcb_check=_cp_dst_chk, alias_check=_rp_alias_check,
                    staged_pcb_check=_cp_stg_chk,
                ):
                    raise RuntimeError(f'conflicting output sibling or pcb changed before PCB commit: {output_file}')
                _cp_dst_absent = bool(_cp_dst_chk is not None and _cp_dst_chk[1] is None)
                _commit_pcb_temp(
                    _cp_tmp, _cp_phys_out, dst_was_absent=_cp_dst_absent,
                    tmp_fd_stat=_cp_tmp_fd_st, payload_bytes=_cp_raw,
                    orig_mode=_rp_init_dst_pcb_mode, commit_state=_cp_commit_state,
                    dir_fd=_cp_tdir_fd, dst_pcb_check=_cp_dst_chk,
                    staged_expected_t5=_cp_tmp_t5, staged_expected_mode=_cp_tmp_mode,
                    dst_orig_bytes=_rp_init_dst_pcb_bytes,
                    dst_orig_digest=_rp_init_dst_pcb_digest,
                    defer_backup_cleanup=True,
                )
                _cp_bak_def = _cp_commit_state.get('_backup_info')
                try:
                    _cp_commit_state['committed'] = True
                    _cp_commit_state['committed_bytes'] = _cp_raw
                    _cp_tmp_created = False
                    # Codex P55-H3, P56-H1, P56-H2, P60-M1, P61-M4, P70-H7: jointly re-verify
                    # published PCB + output alias + pinned rule siblings BEFORE authorizing
                    # backup deletion!
                    _cp_pub_st = _cp_commit_state.get('published_fd_stat') or _cp_tmp_fd_st
                    _cp_exp_mode = _cp_commit_state.get('published_mode')
                    if _cp_exp_mode is None:
                        _cp_exp_mode = _rp_init_dst_pcb_mode if _rp_init_dst_pcb_mode is not None else _cp_tmp_mode
                    _cp_sib_modes = dict(getattr(_cp_own, 'written_modes', None) or {}) if _cp_seeded else None
                    _cp_pj_obs = {}
                    try:
                        try:
                            _cp_pc_st, _cp_pc_msg = _verify_post_commit_joint(
                                _cp_phys_out, _cp_pub_st, _cp_raw, _cp_sib_tgts,
                                alias_check=_rp_alias_check, expected_mode=_cp_exp_mode,
                                sibling_expected_modes=_cp_sib_modes,
                                observed_out=_cp_pj_obs,
                            )
                        except TypeError:
                            _cp_pj_obs = {}
                            _cp_pc_st, _cp_pc_msg = _verify_post_commit_joint(
                                _cp_phys_out, _cp_pub_st, _cp_raw, _cp_sib_tgts,
                                alias_check=_rp_alias_check, expected_mode=_cp_exp_mode,
                                sibling_expected_modes=_cp_sib_modes,
                            )
                    except Exception as _pj_exc_cp:
                        _cp_pc_st = 'unstable'
                        _cp_pc_msg = f'post-commit joint verification error ({type(_pj_exc_cp).__name__}: {_pj_exc_cp})'
                    if _cp_pc_st == 'uncertain':
                        # Codex P71-H8 & P73-M2: uncertain joint verification MUST preserve & expose verified backup (or clear stale)!
                        if isinstance(_cp_bak_def, dict):
                            _cp_bak_def['preserve'] = True
                            _cp_bak_def['authorized_delete'] = False
                            _vbp_cp = _select_verified_backup_path(_cp_bak_def)
                            if _vbp_cp:
                                _cp_commit_state['preserved_backup'] = _vbp_cp
                            else:
                                _cp_commit_state.pop('preserved_backup', None)
                        _record_publish_warning(f'WARNING: post-commit joint verification uncertain for {output_file}: {_cp_pc_msg}; backup preserved')
                    elif _cp_pc_st == 'ok':
                        # Codex P71-M3 & P93-M1: confirmed 'ok' joint verification reconciles transient
                        # flags AND refreshes published_stat_sig with the final post-cleanup 5-tuple!
                        if isinstance(_cp_pj_obs.get('t5'), tuple) and len(_cp_pj_obs['t5']) == 5:
                            _cp_commit_state['published_stat_sig'] = _cp_pj_obs['t5']
                        if isinstance(_cp_bak_def, dict):
                            _cp_bak_def['preserve'] = False
                            _cp_bak_def['authorized_delete'] = True
                        _cp_commit_state.pop('preserved_backup', None)
                    elif _cp_pc_st == 'unstable':
                        if isinstance(_cp_bak_def, dict):
                            _cp_bak_def['preserve'] = True
                            _cp_bak_def['authorized_delete'] = False
                            _vbp_cp = _select_verified_backup_path(_cp_bak_def)
                            if _vbp_cp:
                                _cp_commit_state['preserved_backup'] = _vbp_cp
                            else:
                                _cp_commit_state.pop('preserved_backup', None)
                        _record_publish_warning(f'WARNING: post-commit joint verification unstable for {output_file}: {_cp_pc_msg}; backup preserved')
                        _cp_commit_state['post_commit_unstable'] = _cp_pc_msg or f'output metadata remained unstable during PCB commit: {output_file}'
                        raise RuntimeError(
                            f'output post-commit verification remained unstable: {output_file} ({_cp_pc_msg})'
                        )
                    elif _cp_pc_st in ('mismatch', 'missing'):
                        if isinstance(_cp_bak_def, dict):
                            _cp_bak_def['preserve'] = True
                            _cp_bak_def['authorized_delete'] = False
                            _vbp_cp = _select_verified_backup_path(_cp_bak_def)
                            if _vbp_cp:
                                _cp_commit_state['preserved_backup'] = _vbp_cp
                            else:
                                _cp_commit_state.pop('preserved_backup', None)
                        _cp_commit_state['post_commit_mismatch'] = _cp_pc_msg or f'output divergence during PCB commit: {output_file}'
                        raise RuntimeError(
                            f'output symlink retargeted or output sibling changed during PCB commit: {output_file} ({_cp_pc_msg})'
                        )
                finally:
                    _cleanup_backup_strict(_cp_bak_def, dir_fd=_cp_tdir_fd, commit_state=_cp_commit_state)
                _cp_pw_now = get_last_publish_cleanup_warnings()
                if (_cp_commit_state.get('preserved_backup') or _cp_commit_state.get('displaced_paths')
                        or _cp_commit_state.get('residual_recovery_paths') or _cp_commit_state.get('residual_quarantine_dirs')
                        or _cp_commit_state.get('post_commit_unstable') or _cp_commit_state.get('resync_required') or _cp_pw_now):
                    _cur_a_cp = dict(get_last_unanchored_zone_anchor() or {})
                    if _cp_commit_state.get('preserved_backup'):
                        _cur_a_cp['preserved_backup'] = _cp_commit_state['preserved_backup']
                    if _cp_commit_state.get('displaced_paths'):
                        _cur_a_cp['displaced_paths'] = list(_cp_commit_state['displaced_paths'])
                    if _cp_commit_state.get('residual_recovery_paths'):
                        _cur_a_cp['residual_recovery_paths'] = list(_cp_commit_state['residual_recovery_paths'])
                    if _cp_commit_state.get('residual_quarantine_dirs'):
                        _cur_a_cp['residual_quarantine_dirs'] = list(_cp_commit_state['residual_quarantine_dirs'])
                    if _cp_commit_state.get('post_commit_unstable'):
                        _cur_a_cp['post_commit_unstable'] = _cp_commit_state['post_commit_unstable']
                        _cur_a_cp['resync_required'] = True
                    elif _cp_commit_state.get('resync_required'):
                        _cur_a_cp['resync_required'] = True
                    if _cp_pw_now:
                        _cur_a_cp['publish_warnings'] = list(dict.fromkeys(list(_cur_a_cp.get('publish_warnings') or ()) + list(_cp_pw_now)))
                    _set_last_unanchored_zone_anchor(_cur_a_cp)
                # Codex P90-H5: record verified passthrough write identity in BOTH live AND file mode!
                if isinstance(_cp_raw, bytes) and output_file:
                    _pfs_cp_all = _cp_commit_state.get('published_fd_stat') or locals().get('_cp_tmp_fd_st')
                    if _pfs_cp_all is not None and len(_pfs_cp_all) >= 2:
                        repair_planes._last_write_meta = {
                            'alias_abs': os.path.abspath(output_file),
                            'dev_ino': (_pfs_cp_all[0], _pfs_cp_all[1]),
                            'stat_sig': _cp_commit_state.get('published_stat_sig') or (tuple(_pfs_cp_all[:5]) if len(_pfs_cp_all) >= 5 else None),
                            'digest': _rp_hl.sha256(_cp_raw).hexdigest(),
                        }
                if _live_pcb_passed and input_file and output_file:
                    try:
                        _cp_inpl = (
                            (_rp_init_out_phys and _rp_init_in_phys and _rp_init_out_phys == _rp_init_in_phys)
                            or os.path.realpath(output_file) == os.path.realpath(input_file)
                        )
                        if _cp_inpl:
                            _new_cp_dig = _rp_hl.sha256(_cp_raw).hexdigest()
                            pcb_data._wave86_raw_bytes = _cp_raw
                            pcb_data._wave86_raw_digest = _new_cp_dig
                            if getattr(pcb_data, '_wave86_published_digest', None) is not None:
                                pcb_data._wave86_published_digest = _new_cp_dig
                                pcb_data._wave86_published_path = _rp_init_out_phys or os.path.realpath(output_file)
                            _pm_cp = getattr(pcb_data, '_wave86_published_meta', None)
                            if isinstance(_pm_cp, dict):
                                _pm_cp = dict(_pm_cp)
                                _pm_cp['digest'] = _new_cp_dig
                                _pm_cp['phys'] = _rp_init_out_phys or os.path.realpath(output_file)
                                _pfs_cp = _cp_commit_state.get('published_fd_stat') or locals().get('_cp_tmp_fd_st')
                                if _pfs_cp is not None and len(_pfs_cp) >= 2:
                                    _pm_cp['dev_ino'] = (_pfs_cp[0], _pfs_cp[1])
                                    _pm_cp['stat_sig'] = _cp_commit_state.get('published_stat_sig') or (tuple(_pfs_cp[:5]) if len(_pfs_cp) >= 5 else None)
                                elif _pm_cp.get('dev_ino') is not None:
                                    _pm_cp['capture_failed'] = True
                                pcb_data._wave86_published_meta = _pm_cp
                            _pfs_cp_m = _cp_commit_state.get('published_fd_stat') or locals().get('_cp_tmp_fd_st')
                            if _pfs_cp_m is not None and len(_pfs_cp_m) >= 2:
                                repair_planes._last_write_meta = {
                                    'alias_abs': os.path.abspath(output_file),
                                    'dev_ino': (_pfs_cp_m[0], _pfs_cp_m[1]),
                                    'stat_sig': _cp_commit_state.get('published_stat_sig') or (tuple(_pfs_cp_m[:5]) if len(_pfs_cp_m) >= 5 else None),
                                    'digest': _new_cp_dig,
                                }
                    except OSError:
                        pass
        except Exception as _pub_err:
            if (_cp_commit_state.get('committed')
                    and not _cp_commit_state.get('post_commit_mismatch')
                    and not _cp_commit_state.get('post_commit_unstable')):
                raise
            if not _cp_commit_state.get('committed'):
                if _cp_tmp_created and _cp_tmp:
                    from fix_kicad_drc_settings import _unlink_if_owned as _cp_unlink_e
                    _cp_uok = True
                    if _cp_tdir_fd is not None:
                        _cp_uok = _cp_unlink_e(os.path.basename(_cp_tmp), locals().get('_cp_tmp_fd_st'), dir_fd=_cp_tdir_fd)
                    # Codex P54-M3: also check current pathname in case dir was replaced before staging!
                    _cp_uok2 = _cp_unlink_e(_cp_tmp, locals().get('_cp_tmp_fd_st'))
                    if not (_cp_uok and _cp_uok2):
                        _record_publish_warning(f'WARNING: failed to remove staged copy {_cp_tmp} during abort')
            if not _cp_commit_state.get('committed') or _cp_commit_state.get('restored_original'):
                if _cp_tdir_fd is not None:
                    _rollback_seeded_siblings(_cp_seeded, _rp_dst_snap, ownership=_cp_own, dir_fd=_cp_tdir_fd)
                    _cp_dir_changed = False
                    try:
                        _s_fd = os.fstat(_cp_tdir_fd)
                        _s_cur = os.stat(_cp_tdir)
                        _cp_dir_changed = (_s_fd.st_dev, _s_fd.st_ino) != (_s_cur.st_dev, _s_cur.st_ino)
                    except OSError:
                        _cp_dir_changed = True
                    if _cp_dir_changed:
                        _rollback_seeded_siblings(_cp_seeded, _rp_dst_snap, ownership=_cp_own, dir_fd=None)
                else:
                    _rollback_seeded_siblings(_cp_seeded, _rp_dst_snap, ownership=_cp_own, dir_fd=None)
            if _cp_commit_state.get('committed') and _cp_commit_state.get('post_commit_unstable'):
                _cb_cpu = _cp_commit_state.get('committed_bytes')
                if _live_pcb_passed and isinstance(_cb_cpu, bytes) and input_file and output_file:
                    try:
                        _cp_inpl_u = (
                            (_rp_init_out_phys and _rp_init_in_phys and _rp_init_out_phys == _rp_init_in_phys)
                            or os.path.realpath(output_file) == os.path.realpath(input_file)
                        )
                        if _cp_inpl_u:
                            pcb_data._wave86_raw_bytes = _cb_cpu
                            pcb_data._wave86_raw_digest = _rp_hl.sha256(_cb_cpu).hexdigest()
                    except OSError:
                        pass
            else:
                pcb_data.segments[:] = _orig_segments
                pcb_data.vias[:] = _orig_vias
            _cp_err_anch = {
                'vias': [],
                'segments': [],
                'anchored_zones': [],
                'unresolved_zones': [],
                'ungradable_zones': [{
                    'net': ','.join(str(n) for n in (net_names or ())),
                    'layer': ','.join(str(l) for l in (plane_layers or ())),
                    'reason': 'invalid_config',
                }],
                'post_commit_mismatch': _cp_commit_state.get('post_commit_mismatch'),
            }
            if _cp_commit_state.get('post_commit_unstable'):
                _cp_err_anch['post_commit_unstable'] = _cp_commit_state.get('post_commit_unstable')
                _cp_err_anch['resync_required'] = True
            if _cp_commit_state.get('post_commit_mismatch'):
                _cp_err_anch['resync_required'] = True
            if _cp_commit_state.get('preserved_backup'):
                _cp_err_anch['preserved_backup'] = _cp_commit_state.get('preserved_backup')
            if _cp_commit_state.get('displaced_paths'):
                _cp_err_anch['displaced_paths'] = list(_cp_commit_state['displaced_paths'])
            if _cp_commit_state.get('residual_recovery_paths'):
                _cp_err_anch['residual_recovery_paths'] = list(_cp_commit_state['residual_recovery_paths'])
            if _cp_commit_state.get('residual_quarantine_dirs'):
                _cp_err_anch['residual_quarantine_dirs'] = list(_cp_commit_state['residual_quarantine_dirs'])
            if _cp_commit_state.get('restored_original'):
                _cp_err_anch['restored_original'] = True
            _cp_cw2 = get_last_publish_cleanup_warnings()
            if _cp_cw2:
                _cp_err_anch['cleanup_warnings'] = _cp_cw2
                _cp_err_anch['publish_warnings'] = list(dict.fromkeys(_cp_cw2))
            _set_last_unanchored_zone_anchor(_cp_err_anch)
            if (isinstance(_pub_err, (OSError, ValueError))
                    or (isinstance(_pub_err, RuntimeError) and (
                        'output sibling' in str(_pub_err)
                        or 'input pcb changed' in str(_pub_err)
                        or 'output symlink retargeted' in str(_pub_err)
                        or 'competing output pcb' in str(_pub_err)
                        or 'staged pcb ' in str(_pub_err)
                        or 'destination pcb ' in str(_pub_err)
                        or 'conditional atomic replacement unavailable' in str(_pub_err)
                        or 'staged copy ' in str(_pub_err)
                        or 'post-commit verification remained unstable' in str(_pub_err)
                        or 'failed to strip ' in str(_pub_err)
                    ))):
                return (0, 0)
            raise
        finally:
            if _cp_tdir_fd is not None:
                try:
                    os.close(_cp_tdir_fd)
                except OSError:
                    pass

    if progress_callback:
        progress_callback(1, 1, "Plane repair complete")
    # #666: the cap moves this repair's batch_route sub-runs queued, for the
    # caller that owns the artifact. route.py's plane finalize applies them to
    # its output and re-welds; with live reuse they are already on its own
    # board's ledger (it dedupes), without it this board was a parse of its
    # own and they would be lost.
    repair_planes.handed_back_cap_moves = list(
        getattr(pcb_data, '_pending_cap_moves', None) or [])
    return (total_routes, total_regions)


def _exact_segment_key(net_id, layer, x1, y1, x2, y2, width):
    """Canonical rounded exact-geometry key matching check_weird._check_stacked."""
    a = (round(float(x1), 3), round(float(y1), 3))
    b = (round(float(x2), 3), round(float(y2), 3))
    lo, hi = (a, b) if a <= b else (b, a)
    return (int(net_id), str(layer), lo, hi, round(float(width), 4))


def _coincident_segment_key(net_id, layer, x1, y1, x2, y2):
    """Orientation-invariant 6-decimal endpoint key ignoring track width (GitHub #49)."""
    fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
    if not (math.isfinite(fx1) and math.isfinite(fy1)
            and math.isfinite(fx2) and math.isfinite(fy2)):
        return None
    a = (round(fx1, 6), round(fy1, 6))
    b = (round(fx2, 6), round(fy2, 6))
    lo, hi = (a, b) if a <= b else (b, a)
    return (int(net_id), str(layer), lo, hi)


def _deduplicate_exact_segments(segments: List[Dict], existing_segments: List = None,
                                pcb_data=None, strip_existing_out: List = None):
    """Drop coincident same-net/same-layer segment duplicates (both exact-width
    and different-width, keeping the widest segment; GitHub #11, #49).

    Locked/graphic existing segments are never stripped. When a newly emitted
    segment is strictly wider than non-locked kept input segment(s) at the same
    endpoints, the narrower input segment(s) are appended to ``strip_existing_out``
    (if provided) so the writer strips them instead of shipping both widths.
    Also syncs ``pcb_data.segments`` when supplied so the in-memory board model
    and written output stay in 1-to-1 parity without collapsing untouched
    pre-existing input segments.
    """
    from kicad_parser import is_immutable_copper as _is_imm_dedup

    def _is_locked_or_graphic(seg_obj):
        return bool(
            getattr(seg_obj, 'locked', False)
            or getattr(seg_obj, 'graphic', False)
            or _is_imm_dedup(seg_obj)
        )

    existing_ids = set()
    existing_max_w: Dict[tuple, float] = {}
    existing_unlocked_by_key: Dict[tuple, List] = {}
    for s in (existing_segments or ()):
        existing_ids.add(id(s))
        ck = _coincident_segment_key(
            s.net_id, s.layer, s.start_x, s.start_y, s.end_x, s.end_y)
        wf = float(s.width)
        if ck is None or not math.isfinite(wf):
            continue
        w = round(wf, 6)
        if w > existing_max_w.get(ck, -1.0):
            existing_max_w[ck] = w
        if not _is_locked_or_graphic(s):
            existing_unlocked_by_key.setdefault(ck, []).append((s, w))

    # Pre-scan max width across all candidates + existing copper per endpoint key
    target_max_w: Dict[tuple, float] = dict(existing_max_w)
    parsed_cands = []
    for seg in segments:
        sx1, sy1 = seg['start']
        sx2, sy2 = seg['end']
        ck = _coincident_segment_key(seg['net_id'], seg['layer'], sx1, sy1, sx2, sy2)
        wf = float(seg['width'])
        if ck is None or not math.isfinite(wf):
            parsed_cands.append((seg, None, None))
            continue
        w = round(wf, 6)
        parsed_cands.append((seg, ck, w))
        if w > target_max_w.get(ck, -1.0):
            target_max_w[ck] = w

    kept = []
    dropped = 0
    emitted_keys: Dict[tuple, float] = {}
    stripped_ids = {id(x) for x in strip_existing_out} if strip_existing_out is not None else set()
    newly_stripped_ids = set()
    dropped_new_exact = set()

    for seg, ck, w in parsed_cands:
        if ck is None or w is None or w <= 0.0:
            dropped += 1
            continue
        # Drop if equal/narrower than already-emitted new seg or existing copper
        if ck in emitted_keys and w <= emitted_keys[ck] + 1e-9:
            dropped += 1
            dropped_new_exact.add((ck, w))
            continue
        ex_w = existing_max_w.get(ck, -1.0)
        if ex_w >= 0.0 and w <= ex_w + 1e-9:
            dropped += 1
            dropped_new_exact.add((ck, w))
            continue
        # Drop if strictly narrower than another new candidate at the same endpoints
        if w < target_max_w.get(ck, -1.0) - 1e-9:
            dropped += 1
            dropped_new_exact.add((ck, w))
            continue
        # If replacing narrower non-locked input segment(s), queue them for strip
        if strip_existing_out is not None and ck in existing_unlocked_by_key:
            for ex_s, ex_sw in existing_unlocked_by_key[ck]:
                if ex_sw < w - 1e-9 and id(ex_s) not in stripped_ids:
                    strip_existing_out.append(ex_s)
                    stripped_ids.add(id(ex_s))
                    newly_stripped_ids.add(id(ex_s))
        emitted_keys[ck] = w
        kept.append(seg)

    if pcb_data is not None and getattr(pcb_data, 'segments', None):
        # Sync pcb_data.segments ONLY for segments touched by this dedup pass:
        # 1) remove pre-existing input objects explicitly queued for file strip;
        # 2) remove duplicate/superseded newly-emitted objects (not untouched
        #    pre-existing input segments, which remain in the file).
        touched_keys = set(emitted_keys) | {ck for ck, _ in dropped_new_exact}
        if newly_stripped_ids or touched_keys:
            seen_new_key = set()
            board_kept = []
            for s in pcb_data.segments:
                sid = id(s)
                if sid in newly_stripped_ids:
                    continue
                if existing_segments is not None and sid in existing_ids:
                    board_kept.append(s)
                    continue
                bk = _coincident_segment_key(
                    s.net_id, s.layer, s.start_x, s.start_y, s.end_x, s.end_y)
                bwf = float(s.width)
                if bk is None or not math.isfinite(bwf) or bk not in touched_keys:
                    board_kept.append(s)
                    continue
                bw = round(bwf, 6)
                if _is_locked_or_graphic(s):
                    board_kept.append(s)
                    continue
                if bk in emitted_keys:
                    if abs(bw - emitted_keys[bk]) <= 1e-9 and bk not in seen_new_key:
                        seen_new_key.add(bk)
                        board_kept.append(s)
                    continue
                # Key had only dropped new candidates (existing copper already wider/equal)
                if (bk, bw) in dropped_new_exact:
                    continue
                board_kept.append(s)
            if len(board_kept) != len(pcb_data.segments):
                pcb_data.segments[:] = board_kept
                pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1
    return kept, dropped


def _verify_alias_unchanged(alias_check) -> bool:
    """Verify that an output pathname's symlink status, resolved physical
    destination, alias parent directory identity, AND physical target directory
    identity have NOT changed since invocation entry (Codex P49-H5, P50-H3,
    P50-M4, P51-H5)."""
    if alias_check is None:
        return True
    if len(alias_check) >= 8:
        (_out_abs, _init_islink, _init_phys, _init_ltarget,
         _init_par_phys, _init_par_id, _init_tpar_phys, _init_tpar_id) = alias_check[:8]
    elif len(alias_check) >= 6:
        _out_abs, _init_islink, _init_phys, _init_ltarget, _init_par_phys, _init_par_id = alias_check[:6]
        _init_tpar_phys, _init_tpar_id = '', None
    else:
        _out_abs, _init_islink, _init_phys, _init_ltarget = alias_check[:4]
        _init_par_phys, _init_par_id = '', None
        _init_tpar_phys, _init_tpar_id = '', None
    try:
        _cur_islink = os.path.islink(_out_abs)
        if _cur_islink != _init_islink:
            return False
        if _cur_islink and _init_ltarget is not None and os.readlink(_out_abs) != _init_ltarget:
            return False
        _cur_phys = os.path.realpath(_out_abs)
        if _cur_phys != _init_phys:
            return False
        if _init_par_phys:
            _cur_par_phys = os.path.realpath(os.path.dirname(_out_abs) or '.')
            if _cur_par_phys != _init_par_phys:
                return False
            if _init_par_id is not None:
                _stp = os.stat(_cur_par_phys)
                if (_stp.st_dev, _stp.st_ino) != _init_par_id:
                    return False
        if _init_tpar_phys:
            _cur_tpar_phys = os.path.realpath(os.path.dirname(_cur_phys) or '.')
            if _cur_tpar_phys != _init_tpar_phys:
                return False
            if _init_tpar_id is not None:
                _sttp = os.stat(_cur_tpar_phys)
                if (_sttp.st_dev, _sttp.st_ino) != _init_tpar_id:
                    return False
    except OSError:
        return False
    return True


def _cleanup_owned_temp(tmp_pcb: str, tmp_fd_stat, dir_fd: Optional[int] = None) -> Optional[str]:
    """Retry ownership-verified removal of a staged temp file (via both pinned
    directory FD and pathname so a post-publication directory rename cannot
    strand the staged temp file); record and report any persistent failure
    without ever raising (Codex P50-H4, P50-L1, P51-H4, P60-M4)."""
    try:
        from fix_kicad_drc_settings import _unlink_if_owned as _rp_unlink_owned
        _tmp_base = os.path.basename(tmp_pcb) if tmp_pcb else ''
        for _attempt in range(2):
            _ok_d = True
            if dir_fd is not None and _tmp_base:
                _ok_d = _rp_unlink_owned(_tmp_base, tmp_fd_stat, dir_fd=dir_fd)
            _ok_p = _rp_unlink_owned(tmp_pcb, tmp_fd_stat)
            if _ok_d and _ok_p:
                return None
    except Exception:
        pass
    _msg = f'WARNING: failed to remove staged temp file {tmp_pcb} after publication'
    # Codex P51-H4: record warnings FIRST and never let stdout errors (e.g. BrokenPipeError)
    # escape after the PCB has already been committed!
    _tls_w_list = getattr(_LAST_WARN_TLS, 'value', None)
    if not isinstance(_tls_w_list, list):
        _tls_w_list = []
        _LAST_WARN_TLS.value = _tls_w_list
    _tls_w_list.append(_msg)
    LAST_PUBLISH_CLEANUP_WARNINGS.append(_msg)
    _tls_a_cw = getattr(_LAST_ANCH_TLS, 'value', None)
    if isinstance(_tls_a_cw, dict):
        _tls_a_cw.setdefault('cleanup_warnings', []).append(_msg)
    try:
        print(_msg)
    except Exception:
        pass
    return _msg


def _record_publish_warning(msg: str) -> None:
    """Record a non-throwing publish/cleanup warning on LAST_PUBLISH_CLEANUP_WARNINGS
    and LAST_UNANCHORED_ZONE_ANCHOR['cleanup_warnings'] (Codex P53-H4, P53-M4)."""
    _tls_w_list = getattr(_LAST_WARN_TLS, 'value', None)
    if not isinstance(_tls_w_list, list):
        _tls_w_list = []
        _LAST_WARN_TLS.value = _tls_w_list
    _tls_w_list.append(msg)
    LAST_PUBLISH_CLEANUP_WARNINGS.append(msg)
    _tls_a_pw = getattr(_LAST_ANCH_TLS, 'value', None)
    if isinstance(_tls_a_pw, dict):
        _tls_a_pw.setdefault('cleanup_warnings', []).append(msg)
    try:
        print(msg)
    except Exception:
        pass


def _verify_published_pcb(
    phys_out: str, expected_fd_stat, expected_bytes: Optional[bytes],
    expected_mode=None, observed_out: Optional[dict] = None,
) -> Tuple[str, Optional[str]]:
    """Verify that ``phys_out`` is a regular file matching ``expected_fd_stat[:2]``,
    expected permissions, stable metadata across lstat/fstat, AND exact SHA-256
    payload match (Codex P52-H6, P53-H4, P53-H5, P66-H4, P73-H4)."""
    from fix_kicad_drc_settings import _verify_published_file_strict as _vp_strict
    if not isinstance(expected_bytes, bytes):
        return ('mismatch', 'missing expected payload bytes')
    return _vp_strict(
        phys_out, expected_fd_stat, expected_bytes,
        expected_mode=expected_mode, observed_out=observed_out,
    )


def _reconcile_join_narrowing_events(events, surviving_segments) -> list:
    """Reconcile staged region-join narrowing events against the final surviving
    (deduplicated) emitted segment list so ledger counts ALWAYS match delivered
    copper (Codex P70-M4)."""
    if not events:
        return []
    _surv_counts = {}
    for _s in (surviving_segments or ()):
        if isinstance(_s, dict):
            _nid = int(_s.get('net_id') or 0)
            _lyr = str(_s.get('layer') or '')
            _st = _s.get('start') or (0.0, 0.0)
            _en = _s.get('end') or (0.0, 0.0)
            _w = round(float(_s.get('width', 0.0) or 0.0), 6)
        else:
            _nid = int(getattr(_s, 'net_id', 0) or 0)
            _lyr = str(getattr(_s, 'layer', '') or '')
            _st = (getattr(_s, 'start_x', 0.0), getattr(_s, 'start_y', 0.0))
            _en = (getattr(_s, 'end_x', 0.0), getattr(_s, 'end_y', 0.0))
            _w = round(float(getattr(_s, 'width', 0.0) or 0.0), 6)
        _p0 = (round(float(_st[0]), 6), round(float(_st[1]), 6))
        _p1 = (round(float(_en[0]), 6), round(float(_en[1]), 6))
        _k = (_nid, _lyr, min(_p0, _p1), max(_p0, _p1), _w)
        _surv_counts[_k] = _surv_counts.get(_k, 0) + 1
    _out = []
    for _ev in events:
        if not isinstance(_ev, dict):
            continue
        _sks = _ev.get('seg_keys')
        if isinstance(_sks, list):
            _cnt = 0
            for _sk in _sks:
                _rem = _surv_counts.get(_sk, 0)
                if _rem > 0:
                    _surv_counts[_sk] = _rem - 1
                    _cnt += 1
            if _cnt <= 0:
                continue
            _clean = {k: v for k, v in _ev.items() if k != 'seg_keys'}
            _clean['count'] = _cnt
            _out.append(_clean)
        else:
            _out.append(dict(_ev))
    return _out


from contextlib import contextmanager as _rp_ctxmgr


@_rp_ctxmgr
def _acquire_commit_lock(phys_out: str, dir_fd: Optional[int] = None):
    """Acquire process-local per-path RLock + best-effort advisory flock on
    ``dir_fd`` (when on real unpatched POSIX) to serialize CopperRoute commits
    targeting ``phys_out`` without creating extra files (Codex P70-H9)."""
    _key = os.path.abspath(phys_out) if phys_out else ''
    with _COMMIT_LOCKS_GUARD:
        _rl = _COMMIT_PATH_LOCKS.get(_key)
        if _rl is None:
            _rl = _rp_anch_thr.RLock()
            _COMMIT_PATH_LOCKS[_key] = _rl
    _rl.acquire()
    _flocked = False
    try:
        if dir_fd is not None and os.replace is _ORIG_OS_REPLACE:
            try:
                import fcntl as _rp_fcntl
                _rp_fcntl.flock(dir_fd, _rp_fcntl.LOCK_EX)
                _flocked = True
            except (ImportError, OSError, ValueError):
                _flocked = False
        yield
    finally:
        if _flocked and dir_fd is not None:
            try:
                import fcntl as _rp_fcntl
                _rp_fcntl.flock(dir_fd, _rp_fcntl.LOCK_UN)
            except (ImportError, OSError, ValueError):
                pass
        _rl.release()


_EXCHANGE_FN_CACHE = None


def _exchange_paths(path_a: str, path_b: str) -> bool:
    """Atomically exchange two existing same-directory paths using the kernel
    atomic-swap syscall (macOS ``renameatx_np(..., RENAME_SWAP)`` / Linux
    ``renameat2(..., RENAME_EXCHANGE)``) (Codex P70-H5, P70-H9, P71-H7).

    Returns ``True`` if the atomic swap succeeded, ``False`` if kernel exchange
    is unavailable on the platform/filesystem (ENOTSUP/ENOSYS/EINVAL/EXDEV), and
    raises ``OSError`` for concrete failures such as ``ENOENT`` or ``EIO``."""
    global _EXCHANGE_FN_CACHE
    import ctypes as _ct
    import ctypes.util as _ctu
    import errno as _ee
    import platform as _plat
    import sys as _sys_ex
    if _EXCHANGE_FN_CACHE is None:
        _fn = None
        try:
            _libc_name = _ctu.find_library('c')
            if _libc_name:
                _libc = _ct.CDLL(_libc_name, use_errno=True)
                if _sys_ex.platform == 'darwin' and hasattr(_libc, 'renameatx_np'):
                    _rnp = _libc.renameatx_np
                    _rnp.argtypes = [_ct.c_int, _ct.c_char_p, _ct.c_int, _ct.c_char_p, _ct.c_uint]
                    _rnp.restype = _ct.c_int
                    _fn = ('darwin', _rnp)
                elif _sys_ex.platform.startswith('linux') and hasattr(_libc, 'syscall'):
                    _mach = _plat.machine().lower()
                    _sysno = 316 if _mach in ('x86_64', 'amd64') else (276 if _mach in ('aarch64', 'arm64') else None)
                    if _sysno is not None:
                        _sc = _libc.syscall
                        _sc.argtypes = [_ct.c_long, _ct.c_int, _ct.c_char_p, _ct.c_int, _ct.c_char_p, _ct.c_uint]
                        _sc.restype = _ct.c_long
                        _fn = ('linux', _sc, _sysno)
        except Exception:
            _fn = None
        _EXCHANGE_FN_CACHE = _fn if _fn is not None else False
    if not _EXCHANGE_FN_CACHE:
        return False
    _ba = os.fsencode(path_a)
    _bb = os.fsencode(path_b)
    if _EXCHANGE_FN_CACHE[0] == 'darwin':
        _rc = _EXCHANGE_FN_CACHE[1](-2, _ba, -2, _bb, 0x00000002)
    else:
        _rc = _EXCHANGE_FN_CACHE[1](_EXCHANGE_FN_CACHE[2], -100, _ba, -100, _bb, 2)
    if _rc == 0:
        return True
    _err = _ct.get_errno()
    if _err in (
        _ee.ENOTSUP, _ee.ENOSYS, _ee.EINVAL, _ee.EXDEV,
        getattr(_ee, 'EOPNOTSUPP', _ee.ENOTSUP),
    ):
        return False
    raise OSError(_err, os.strerror(_err), path_a, None, path_b)


def _atomic_replace_verified(
    tmp_pcb: str,
    phys_out: str,
    *,
    tmp_fd_stat,
    staged_expected_t5=None,
    staged_expected_mode: Optional[int] = None,
    dst_t5_exp=None,
    dst_expected_ctime: Optional[int] = None,
    orig_mode: Optional[int] = None,
    dst_orig_digest: Optional[str] = None,
    bak: Optional[dict] = None,
    commit_state: Optional[dict] = None,
    dir_fd: Optional[int] = None,
) -> None:
    """Coordinated, conditional atomic replacement of existing ``phys_out`` with
    ``tmp_pcb`` (Codex P65-H2, P67-H6, P70-H7, P70-H9, P71-H5, P71-H7, P71-M2, P71-M3).

    - Serializes cooperating writers via ``_acquire_commit_lock(phys_out)``.
    - Revalidates staged temp PCB and destination PCB immediately before swap.
    - Marks ``bak['authorized_delete'] = False`` BEFORE crossing the exchange
      boundary; preserves ``bak`` on ENOENT or any unverified destination state
      (P71-M2).
    - Requires kernel atomic exchange (``_exchange_paths``) whenever replacing
      an existing destination (P71-H7: fails closed if conditional exchange is
      unavailable; never falls back to blind ``os.replace``).
    - Verifies displaced destination now at ``tmp_pcb`` matches ``(dst_t5_exp,
      orig_mode, dst_orig_digest)``. If displaced verification fails, NEVER
      performs an unproven blind swap-back onto ``phys_out`` (preventing
      installation of a substituted ``FOREIGN`` file or stranding ``NEWER``,
      P71-H5): preserves BOTH ``tmp_pcb`` (reported in ``displaced_paths``) and
      ``bak['path']`` (reported in ``preserved_backup``), marks
      ``post_commit_mismatch``, and fails closed!"""
    import hashlib as _ahl
    import stat as _astat
    from fix_kicad_drc_settings import _unlink_if_owned as _a_unlink_owned

    def _preserve_bak_unless_dst_intact():
        if not isinstance(bak, dict):
            return
        _dst_still_orig = False
        if dst_t5_exp is not None:
            try:
                _chk = os.lstat(phys_out)
                _dst_still_orig = (
                    _astat.S_ISREG(_chk.st_mode)
                    and (_chk.st_dev, _chk.st_ino, _chk.st_size, _chk.st_mtime_ns) == dst_t5_exp[:4]
                    and (orig_mode is None or _astat.S_IMODE(_chk.st_mode) == orig_mode)
                )
            except OSError:
                _dst_still_orig = False
        if _dst_still_orig:
            bak['authorized_delete'] = True
        else:
            bak['preserve'] = True
            bak['authorized_delete'] = False
            if isinstance(commit_state, dict):
                _vbp_p = _select_verified_backup_path(bak)
                if _vbp_p:
                    commit_state['preserved_backup'] = _vbp_p
                else:
                    commit_state.pop('preserved_backup', None)

    with _acquire_commit_lock(phys_out, dir_fd=dir_fd):
        if staged_expected_t5 is not None or staged_expected_mode is not None:
            try:
                _s_st = os.lstat(tmp_pcb)
            except OSError as _se_s:
                raise RuntimeError(f'staged pcb missing before commit: {tmp_pcb}') from _se_s
            _s_t5 = (_s_st.st_dev, _s_st.st_ino, _s_st.st_size, _s_st.st_mtime_ns, _s_st.st_ctime_ns)
            if (not _astat.S_ISREG(_s_st.st_mode)
                    or (staged_expected_t5 is not None and _s_t5 != staged_expected_t5)
                    or (staged_expected_mode is not None and _astat.S_IMODE(_s_st.st_mode) != staged_expected_mode)):
                raise RuntimeError(f'staged pcb mode, content, or stat changed before commit: {tmp_pcb}')
        if dst_t5_exp is not None:
            try:
                _d_st = os.lstat(phys_out)
            except OSError as _se_d:
                _preserve_bak_unless_dst_intact()
                raise RuntimeError(f'destination pcb missing before replace: {phys_out}') from _se_d
            _d_t5 = (_d_st.st_dev, _d_st.st_ino, _d_st.st_size, _d_st.st_mtime_ns, _d_st.st_ctime_ns)
            _exp_ct = dst_expected_ctime if dst_expected_ctime is not None else dst_t5_exp[4]
            if (not _astat.S_ISREG(_d_st.st_mode)
                    or _d_t5[:4] != dst_t5_exp[:4]
                    or _d_t5[4] != _exp_ct
                    or (orig_mode is not None and _astat.S_IMODE(_d_st.st_mode) != orig_mode)):
                raise RuntimeError(f'destination pcb mode, content, or stat changed before commit: {phys_out}')
        if isinstance(bak, dict):
            bak['authorized_delete'] = False
        if dst_t5_exp is None:
            os.replace(tmp_pcb, phys_out)
            return
        try:
            _swapped = _exchange_paths(tmp_pcb, phys_out)
        except OSError as _xe:
            # Codex P71-M2: preserve backup unless phys_out is positively verified intact!
            _preserve_bak_unless_dst_intact()
            raise RuntimeError(f'destination pcb missing or changed during atomic swap: {phys_out} ({_xe})') from _xe
        if not _swapped:
            # Codex P71-H7: NEVER fall back to blind os.replace when conditional exchange is unavailable!
            _preserve_bak_unless_dst_intact()
            raise RuntimeError(f'conditional atomic replacement unavailable on target filesystem: {phys_out}')

        # Verify displaced destination (now sitting safely at tmp_pcb)
        _disp_ok = False
        _dfd = None
        try:
            _dfd = os.open(tmp_pcb, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
            _dfs1 = os.fstat(_dfd)
            _df_owner_ok = (
                _astat.S_ISREG(_dfs1.st_mode)
                and (_dfs1.st_dev, _dfs1.st_ino, _dfs1.st_size, _dfs1.st_mtime_ns) == dst_t5_exp[:4]
                and (orig_mode is None or _astat.S_IMODE(_dfs1.st_mode) == orig_mode)
            )
            if _df_owner_ok:
                with os.fdopen(_dfd, 'rb') as _dfh:
                    _dfd = None
                    _dbytes = _dfh.read()
                    _dfs2 = os.fstat(_dfh.fileno())
                _disp_ok = (
                    (_dfs2.st_dev, _dfs2.st_ino, _dfs2.st_size, _dfs2.st_mtime_ns, _dfs2.st_ctime_ns)
                    == (_dfs1.st_dev, _dfs1.st_ino, _dfs1.st_size, _dfs1.st_mtime_ns, _dfs1.st_ctime_ns)
                    and (not dst_orig_digest or _ahl.sha256(_dbytes).hexdigest() == dst_orig_digest)
                )
            else:
                os.close(_dfd)
                _dfd = None
        except OSError:
            if _dfd is not None:
                try:
                    os.close(_dfd)
                except OSError:
                    pass
            _disp_ok = False
        if not _disp_ok:
            # Codex P71-H5 & P71-M3: NEVER perform an unproven swap-back onto phys_out
            # (which could install a substituted FOREIGN file or displace a NEWER edit!).
            # Preserve BOTH tmp_pcb (holding any displaced competing edit) AND bak['path']
            # (holding the verified original PCB), report both paths, and fail closed!
            if isinstance(bak, dict):
                bak['preserve'] = True
                bak['authorized_delete'] = False
            if isinstance(commit_state, dict):
                commit_state['committed'] = True
                commit_state['post_commit_mismatch'] = f'competing output pcb displaced during commit: {phys_out}'
                if isinstance(bak, dict):
                    _vbp_d2 = _select_verified_backup_path(bak)
                    if _vbp_d2:
                        commit_state['preserved_backup'] = _vbp_d2
                    else:
                        commit_state.pop('preserved_backup', None)
                commit_state.setdefault('displaced_paths', []).append(tmp_pcb)
            _record_publish_warning(
                f'WARNING: competing destination or temp substitution detected during commit for {phys_out}; '
                f'preserved displaced path {tmp_pcb} and recovery backup'
            )
            raise RuntimeError(f'competing output pcb displaced during commit: {phys_out}')
        # Codex P72-H8: RETAIN the verified displaced original link at `tmp_pcb`
        # as a secondary backup until publication or restoration reaches a verified
        # terminal state! If `.bak` is deleted or substituted before restoration,
        # recovery can still restore from this verified displaced original!
        if isinstance(bak, dict):
            bak['secondary_path'] = tmp_pcb
            bak['secondary_owner'] = dst_t5_exp[:4]
            bak['secondary_mode'] = orig_mode if orig_mode is not None else bak.get('mode')
        else:
            _disp_own = dst_t5_exp[:4]
            _u1 = _a_unlink_owned(tmp_pcb, _disp_own)
            _u2 = _a_unlink_owned(os.path.basename(tmp_pcb), _disp_own, dir_fd=dir_fd) if dir_fd is not None else True
            if not (_u1 and _u2):
                _record_publish_warning(f'WARNING: failed to unlink swapped original temp link {tmp_pcb}')

def _create_verified_replace_backup(
    phys_out: str,
    dst_t5_exp,
    orig_mode: Optional[int],
    dst_orig_bytes: Optional[bytes],
    dst_orig_digest: Optional[str],
    dir_fd: Optional[int] = None,
) -> dict:
    """Create and digest-verify a same-directory recovery backup of ``phys_out``
    BEFORE irreversible replacement (Codex P69-H7..H9, P69-M5, P70-H7, P70-H8).
    - Tracks hardlink ownership immediately from already-trusted ``dst_t5_exp``.
    - Verifies full SHA-256 payload digest through an owned O_NOFOLLOW FD.
    - Fallback exclusive copy verifies ``orig_mode`` AND independently reopens
      and SHA-256 reads back the written backup before allowing replace."""
    import errno as _be
    import hashlib as _bhl
    import stat as _bst_m
    import uuid as _buuid
    from fix_kicad_drc_settings import (
        _stat_tuple_from_file as _b_st_file,
        _unlink_if_owned as _b_unlink_owned,
    )
    if not dst_orig_digest and isinstance(dst_orig_bytes, bytes):
        dst_orig_digest = _bhl.sha256(dst_orig_bytes).hexdigest()
    if not dst_orig_digest or dst_t5_exp is None:
        raise RuntimeError(f'destination pcb backup missing verified original digest/stat: {phys_out}')
    _bak_path = f"{phys_out}.{os.getpid()}.{_buuid.uuid4().hex}.bak"
    _trusted_owner = (dst_t5_exp[0], dst_t5_exp[1], dst_t5_exp[2], dst_t5_exp[3])

    def _safe_drop(_p, _own):
        _ok1 = _b_unlink_owned(_p, _own)
        _ok2 = _b_unlink_owned(os.path.basename(_p), _own, dir_fd=dir_fd) if dir_fd is not None else True
        if not (_ok1 and _ok2):
            _record_publish_warning(f'WARNING: residual backup file {_p} could not be removed during backup abort')

    _fallback_needed = False
    try:
        os.link(phys_out, _bak_path)
    except (OSError, AttributeError) as _le:
        _en = getattr(_le, 'errno', None)
        if isinstance(_le, OSError) and _en in (
            _be.EXDEV, _be.EPERM, _be.ENOTSUP, _be.ENOSYS,
            getattr(_be, 'EOPNOTSUPP', _be.ENOTSUP),
        ):
            _fallback_needed = True
        else:
            raise RuntimeError(f'destination pcb backup hardlink failed before commit: {phys_out} ({_le})') from _le

    if not _fallback_needed:
        _bfd = None
        try:
            _bfd = os.open(_bak_path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
            _fs1 = os.fstat(_bfd)
            if (not _bst_m.S_ISREG(_fs1.st_mode)
                    or (_fs1.st_dev, _fs1.st_ino, _fs1.st_size, _fs1.st_mtime_ns) != _trusted_owner
                    or (orig_mode is not None and _bst_m.S_IMODE(_fs1.st_mode) != orig_mode)):
                os.close(_bfd)
                _bfd = None
                _safe_drop(_bak_path, _trusted_owner)
                raise RuntimeError(f'destination pcb backup identity/mode diverged before commit: {phys_out}')
            with os.fdopen(_bfd, 'rb') as _bfh:
                _bfd = None
                _bdata = _bfh.read()
                _fs2 = os.fstat(_bfh.fileno())
            _bt5 = (_fs1.st_dev, _fs1.st_ino, _fs1.st_size, _fs1.st_mtime_ns, _fs1.st_ctime_ns)
            _bt5_2 = (_fs2.st_dev, _fs2.st_ino, _fs2.st_size, _fs2.st_mtime_ns, _fs2.st_ctime_ns)
            if _bt5_2 != _bt5 or _bhl.sha256(_bdata).hexdigest() != dst_orig_digest:
                _safe_drop(_bak_path, _trusted_owner)
                raise RuntimeError(f'destination pcb payload changed before commit: {phys_out}')
            return {
                'path': _bak_path,
                'owner': _trusted_owner,
                't5': _bt5,
                'mode': _bst_m.S_IMODE(_fs1.st_mode),
                'digest': dst_orig_digest,
                'is_hardlink': True,
                'moved': False,
                'preserve': False,
                'authorized_delete': True,
            }
        except RuntimeError:
            raise
        except OSError as _be_err:
            if _bfd is not None:
                try:
                    os.close(_bfd)
                except OSError:
                    pass
            _safe_drop(_bak_path, _trusted_owner)
            raise RuntimeError(f'destination pcb backup verification failed before commit: {phys_out} ({_be_err})') from _be_err

    # Non-hardlink filesystem fallback: exclusive copy + strict mode check +
    # independent O_NOFOLLOW reopen & SHA-256 read-back verification (Codex P70-H8)!
    if not isinstance(dst_orig_bytes, bytes) or _bhl.sha256(dst_orig_bytes).hexdigest() != dst_orig_digest:
        raise RuntimeError(f'destination pcb backup fallback unavailable (missing original bytes): {phys_out}')
    _cp_owner = None
    _vfd = None
    try:
        with open(_bak_path, 'xb') as _cf:
            _cp_owner = _b_st_file(_cf, _bak_path)
            if _cp_owner is None:
                _record_publish_warning(f'WARNING: residual unverified backup file {_bak_path} left after descriptor fstat failure')
                raise RuntimeError(f'destination pcb backup fallback fstat failed: {phys_out}')
            if orig_mode is not None:
                os.fchmod(_cf.fileno(), orig_mode)
            _pre_m = _bst_m.S_IMODE(os.fstat(_cf.fileno()).st_mode)
            if orig_mode is not None and _pre_m != orig_mode:
                raise OSError(_be.EIO, f'backup copy mode {oct(_pre_m)} does not match orig_mode {oct(orig_mode)}')
            _nw = _cf.write(dst_orig_bytes)
            if _nw != len(dst_orig_bytes):
                raise OSError(_be.EIO, 'short write on backup copy')
            _cf.flush()
            _post_s = _b_st_file(_cf, _bak_path)
            _fs_c = os.fstat(_cf.fileno())
            if (_post_s is None or _post_s[:2] != _cp_owner[:2] or _post_s[2] != len(dst_orig_bytes)
                    or _bst_m.S_IMODE(_fs_c.st_mode) != _pre_m
                    or (orig_mode is not None and _bst_m.S_IMODE(_fs_c.st_mode) != orig_mode)):
                raise OSError(_be.EIO, 'backup copy descriptor/mode diverged during write')
            _cp_owner = _post_s
            _ct5 = (_fs_c.st_dev, _fs_c.st_ino, _fs_c.st_size, _fs_c.st_mtime_ns, _fs_c.st_ctime_ns)
            _cmode = _bst_m.S_IMODE(_fs_c.st_mode)
        # Independently reopen via O_NOFOLLOW and verify identity, mode, stability, AND SHA-256!
        _vfd = os.open(_bak_path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        _vfs1 = os.fstat(_vfd)
        if (not _bst_m.S_ISREG(_vfs1.st_mode)
                or (_vfs1.st_dev, _vfs1.st_ino, _vfs1.st_size, _vfs1.st_mtime_ns, _vfs1.st_ctime_ns) != _ct5
                or _bst_m.S_IMODE(_vfs1.st_mode) != _cmode
                or (orig_mode is not None and _bst_m.S_IMODE(_vfs1.st_mode) != orig_mode)):
            os.close(_vfd)
            _vfd = None
            raise RuntimeError(f'destination pcb backup fallback identity/mode diverged after close: {phys_out}')
        with os.fdopen(_vfd, 'rb') as _vfh:
            _vfd = None
            _vdata = _vfh.read()
            _vfs2 = os.fstat(_vfh.fileno())
        if ((_vfs2.st_dev, _vfs2.st_ino, _vfs2.st_size, _vfs2.st_mtime_ns, _vfs2.st_ctime_ns) != _ct5
                or _bhl.sha256(_vdata).hexdigest() != dst_orig_digest):
            raise RuntimeError(f'destination pcb backup fallback payload digest verification failed: {phys_out}')
        return {
            'path': _bak_path,
            'owner': _cp_owner,
            't5': _ct5,
            'mode': _cmode,
            'digest': dst_orig_digest,
            'is_hardlink': False,
            'moved': False,
            'preserve': False,
            'authorized_delete': True,
        }
    except Exception as _ce:
        if _vfd is not None:
            try:
                os.close(_vfd)
            except OSError:
                pass
        if _cp_owner is not None:
            _safe_drop(_bak_path, _cp_owner)
        if isinstance(_ce, RuntimeError):
            raise
        raise RuntimeError(f'destination pcb backup copy failed before commit: {phys_out} ({_ce})') from _ce


def _read_verified_backup_candidate(
    path: str, owner, expected_mode: Optional[int], expected_digest: str,
    *, verify_closing_path: bool = False, stat_out: Optional[list] = None,
) -> Optional[bytes]:
    """Open ``path`` via O_NOFOLLOW, verify regular-file ownership, mode, stability,
    and full SHA-256 digest. When ``verify_closing_path=True`` (used for reporting
    ``preserved_backup`` and authorizing cleanup, Codex P73-M2 & P73-H5), also
    re-verify ``os.lstat(path)`` AFTER descriptor close so substituting the pathname
    during close is rejected. Returns verified bytes or None (Codex P72-H8)."""
    import hashlib as _vhl
    import stat as _vst
    if not path or owner is None or not expected_digest:
        return None
    _fd = None
    try:
        _fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        _fs1 = os.fstat(_fd)
        _t1 = (_fs1.st_dev, _fs1.st_ino, _fs1.st_size, _fs1.st_mtime_ns, _fs1.st_ctime_ns)
        if (not _vst.S_ISREG(_fs1.st_mode)
                or _t1[:4] != owner
                or (expected_mode is not None and _vst.S_IMODE(_fs1.st_mode) != expected_mode)):
            os.close(_fd)
            _fd = None
            return None
        with os.fdopen(_fd, 'rb') as _fh:
            _fd = None
            _data = _fh.read()
            _fs2 = os.fstat(_fh.fileno())
        _t2 = (_fs2.st_dev, _fs2.st_ino, _fs2.st_size, _fs2.st_mtime_ns, _fs2.st_ctime_ns)
        if _t2 != _t1:
            return None
        if _vhl.sha256(_data).hexdigest() != expected_digest:
            return None
        if verify_closing_path:
            _ls_end = os.lstat(path)
            _te = (_ls_end.st_dev, _ls_end.st_ino, _ls_end.st_size, _ls_end.st_mtime_ns, _ls_end.st_ctime_ns)
            if (not _vst.S_ISREG(_ls_end.st_mode)
                    or _te != _t1
                    or (expected_mode is not None and _vst.S_IMODE(_ls_end.st_mode) != expected_mode)):
                return None
        if isinstance(stat_out, list):
            stat_out.append((_t1, _vst.S_IMODE(_fs1.st_mode)))
        return _data
    except OSError:
        if _fd is not None:
            try:
                os.close(_fd)
            except OSError:
                pass
        return None


def _select_verified_backup_path(bak: Optional[dict]) -> Optional[str]:
    """Revalidate primary ``bak['path']`` (or secondary retained displaced original
    ``bak['secondary_path']``) via O_NOFOLLOW + owner/mode + SHA-256 + closing lstat
    before reporting it as ``preserved_backup`` (Codex P72-H8, P73-M2). NEVER returns
    a nonexistent or substituted path!"""
    if not isinstance(bak, dict):
        return None
    _dig = bak.get('digest')
    if not _dig:
        return None
    _cands = []
    if not bak.get('moved') and bak.get('path'):
        _cands.append((bak.get('path'), bak.get('owner'), bak.get('mode')))
    if bak.get('secondary_path'):
        _cands.append((bak.get('secondary_path'), bak.get('secondary_owner'), bak.get('secondary_mode', bak.get('mode'))))
    for _cp, _co, _cm in _cands:
        if _read_verified_backup_candidate(_cp, _co, _cm, _dig, verify_closing_path=True) is not None:
            return _cp
    return None


def _restore_verified_backup(
    bak: Optional[dict], phys_out: str, tmp_fd_stat,
    commit_state: Optional[dict] = None,
    dir_fd: Optional[int] = None,
    expected_bad_obs: Optional[dict] = None,
) -> bool:
    """Restore ``phys_out`` from verified backup (primary `.bak` or retained
    secondary displaced original) WITHOUT ever consuming backup files before
    restoration is proven complete, WITHOUT deleting same-inode competing edits,
    and WITHOUT performing an unproven corrective swap-back
    (Codex P69-H7..H8, P70-H5..H7, P71-H6..H7, P71-M1, P71-M3, P72-H6..H8, P72-L1)."""
    import hashlib as _rhl
    import stat as _rst_m
    import uuid as _ruuid
    from fix_kicad_drc_settings import (
        _stat_tuple_from_file as _r_st_file,
        _unlink_if_owned as _r_unlink_owned,
    )
    if not isinstance(bak, dict) or tmp_fd_stat is None:
        return False
    _bmode = bak.get('mode')
    _bdig = bak.get('digest')
    if not _bdig:
        return False

    def _mark_preserved():
        bak['preserve'] = True
        bak['authorized_delete'] = False
        _vbp = _select_verified_backup_path(bak)
        if isinstance(commit_state, dict):
            if _vbp:
                commit_state['preserved_backup'] = _vbp
            else:
                commit_state.pop('preserved_backup', None)
        return _vbp

    # Step 0 (P72-H6 & P73-H4): Pin the failed destination's COMPLETE identity (5-tuple,
    # mode, AND full SHA-256 payload) via O_NOFOLLOW BEFORE staging or exchange.
    # When the original verification pass passed `expected_bad_obs`, refuse to overwrite
    # unless the destination STILL matches that originally observed failed payload!
    if expected_bad_obs is not None and not (
        isinstance(expected_bad_obs, dict)
        and expected_bad_obs.get('t5')
        and expected_bad_obs.get('digest')
    ):
        _mark_preserved()
        _record_publish_warning(
            f'WARNING: original verification did not pin a stable failed payload for {phys_out}; '
            f'refusing to overwrite potential competing edit; backup preserved'
        )
        return False
    _bad_t5 = None
    _bad_mode = None
    _bad_digest = None
    _bad_fd = None
    try:
        _bad_fd = os.open(phys_out, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        _bfs1 = os.fstat(_bad_fd)
        if not _rst_m.S_ISREG(_bfs1.st_mode) or (_bfs1.st_dev, _bfs1.st_ino) != tmp_fd_stat[:2]:
            os.close(_bad_fd)
            _bad_fd = None
            _mark_preserved()
            _record_publish_warning(f'WARNING: destination {phys_out} changed before restore; refusing to overwrite competing file; backup preserved')
            return False
        with os.fdopen(_bad_fd, 'rb') as _bfh0:
            _bad_fd = None
            _bad_bytes = _bfh0.read()
            _bfs2 = os.fstat(_bfh0.fileno())
        _bad_t5 = (_bfs1.st_dev, _bfs1.st_ino, _bfs1.st_size, _bfs1.st_mtime_ns, _bfs1.st_ctime_ns)
        _bad_t5_2 = (_bfs2.st_dev, _bfs2.st_ino, _bfs2.st_size, _bfs2.st_mtime_ns, _bfs2.st_ctime_ns)
        if _bad_t5_2 != _bad_t5:
            _mark_preserved()
            _record_publish_warning(f'WARNING: destination {phys_out} mutated during pre-restore snapshot; backup preserved')
            return False
        _bad_mode = _rst_m.S_IMODE(_bfs1.st_mode)
        _bad_digest = _rhl.sha256(_bad_bytes).hexdigest()
        if isinstance(expected_bad_obs, dict):
            if (_bad_t5 != expected_bad_obs['t5']
                    or _bad_mode != expected_bad_obs.get('mode')
                    or _bad_digest != expected_bad_obs['digest']):
                _mark_preserved()
                _record_publish_warning(
                    f'WARNING: destination {phys_out} changed between verification failure and restore; '
                    f'refusing to overwrite competing edit; backup preserved'
                )
                return False
    except OSError as _lse:
        if _bad_fd is not None:
            try:
                os.close(_bad_fd)
            except OSError:
                pass
        _mark_preserved()
        _record_publish_warning(f'WARNING: failed to read/stat destination {phys_out} before restore ({_lse}); backup preserved')
        return False

    # Step 1 (P72-H8): obtain verified original bytes from primary `.bak` OR
    # secondary retained displaced original (if `.bak` was removed/substituted)!
    _bdata = None
    _bsrc_path = None
    _cands_r = []
    if not bak.get('moved') and bak.get('path'):
        _cands_r.append((bak.get('path'), bak.get('owner'), _bmode))
    if bak.get('secondary_path'):
        _cands_r.append((bak.get('secondary_path'), bak.get('secondary_owner'), bak.get('secondary_mode', _bmode)))
    for _cp, _co, _cm in _cands_r:
        _got = _read_verified_backup_candidate(_cp, _co, _cm, _bdig)
        if _got is not None:
            _bdata = _got
            _bsrc_path = _cp
            break
    if _bdata is None:
        _mark_preserved()
        _record_publish_warning(f'WARNING: no verified backup payload available for {phys_out}; refusing to restore')
        return False

    # Step 2 (P71-H6, P72-L1): ALWAYS stage an independently owned temp file from
    # verified `_bdata` (leaving primary & secondary backups untouched!) and
    # independently verify `_rst_tmp` via O_NOFOLLOW reopen + SHA-256!
    _rst_tmp = f"{phys_out}.{os.getpid()}.{_ruuid.uuid4().hex}.rsttmp"
    _rst_tmp_own = None
    _rst_tmp_t5 = None
    _rst_created = False
    _vfd = None
    try:
        with open(_rst_tmp, 'xb') as _rf:
            _rst_created = True
            _rst_tmp_own = _r_st_file(_rf, _rst_tmp)
            if _rst_tmp_own is None:
                if isinstance(commit_state, dict):
                    commit_state.setdefault('displaced_paths', []).append(_rst_tmp)
                _record_publish_warning(f'WARNING: residual unverified restore temp file {_rst_tmp} left after descriptor fstat failure')
                raise OSError('failed to capture staged restore fstat')
            if _bmode is not None:
                os.fchmod(_rf.fileno(), _bmode)
                if _rst_m.S_IMODE(os.fstat(_rf.fileno()).st_mode) != _bmode:
                    raise OSError('staged restore mode mismatch')
            _wn = _rf.write(_bdata)
            if _wn != len(_bdata):
                raise OSError('short write on staged restore')
            _rf.flush()
            _rpost = _r_st_file(_rf, _rst_tmp)
            _rfs_w = os.fstat(_rf.fileno())
            if (_rpost is None or _rpost[:2] != _rst_tmp_own[:2] or _rpost[2] != len(_bdata)
                    or (_bmode is not None and _rst_m.S_IMODE(_rfs_w.st_mode) != _bmode)):
                raise OSError('staged restore descriptor diverged')
            _rst_tmp_own = _rpost
            _rst_tmp_t5 = (_rfs_w.st_dev, _rfs_w.st_ino, _rfs_w.st_size, _rfs_w.st_mtime_ns, _rfs_w.st_ctime_ns)
        _vfd = os.open(_rst_tmp, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        _vfs1 = os.fstat(_vfd)
        if (not _rst_m.S_ISREG(_vfs1.st_mode)
                or (_vfs1.st_dev, _vfs1.st_ino, _vfs1.st_size, _vfs1.st_mtime_ns, _vfs1.st_ctime_ns) != _rst_tmp_t5
                or (_bmode is not None and _rst_m.S_IMODE(_vfs1.st_mode) != _bmode)):
            os.close(_vfd)
            _vfd = None
            raise OSError('staged restore reopen identity/mode mismatch')
        with os.fdopen(_vfd, 'rb') as _vfh:
            _vfd = None
            _vbytes = _vfh.read()
            _vfs2 = os.fstat(_vfh.fileno())
        if ((_vfs2.st_dev, _vfs2.st_ino, _vfs2.st_size, _vfs2.st_mtime_ns, _vfs2.st_ctime_ns) != _rst_tmp_t5
                or _rhl.sha256(_vbytes).hexdigest() != _bdig):
            raise OSError('staged restore read-back SHA-256 mismatch')
    except OSError as _ste:
        if _vfd is not None:
            try:
                os.close(_vfd)
            except OSError:
                pass
        if _rst_tmp_own is not None:
            _u1 = _r_unlink_owned(_rst_tmp, _rst_tmp_own)
            _u2 = _r_unlink_owned(os.path.basename(_rst_tmp), _rst_tmp_own, dir_fd=dir_fd) if dir_fd is not None else True
            if not (_u1 and _u2):
                if isinstance(commit_state, dict):
                    commit_state.setdefault('displaced_paths', []).append(_rst_tmp)
                _record_publish_warning(f'WARNING: failed to remove aborted staged restore file {_rst_tmp}')
        elif _rst_created and isinstance(commit_state, dict) and _rst_tmp not in (commit_state.get('displaced_paths') or ()):
            commit_state.setdefault('displaced_paths', []).append(_rst_tmp)
        _mark_preserved()
        _record_publish_warning(f'WARNING: staged restore preparation failed for {phys_out} ({_ste}); backup preserved')
        return False

    def _drop_rst_tmp(_own):
        if _own is None:
            return
        _u1 = _r_unlink_owned(_rst_tmp, _own)
        _u2 = _r_unlink_owned(os.path.basename(_rst_tmp), _own, dir_fd=dir_fd) if dir_fd is not None else True
        if not (_u1 and _u2):
            if isinstance(commit_state, dict):
                commit_state.setdefault('displaced_paths', []).append(_rst_tmp)
            _record_publish_warning(f'WARNING: residual restore temp file {_rst_tmp} could not be removed')

    # Step 3: revalidate BOTH participants inside commit lock and perform conditional atomic exchange
    with _acquire_commit_lock(phys_out, dir_fd=dir_fd):
        try:
            _cur_bad2 = os.lstat(phys_out)
        except OSError as _lse2:
            _drop_rst_tmp(_rst_tmp_own)
            _mark_preserved()
            _record_publish_warning(f'WARNING: destination {phys_out} became unreadable before restore ({_lse2}); backup preserved')
            return False
        _cur_bad2_t5 = (_cur_bad2.st_dev, _cur_bad2.st_ino, _cur_bad2.st_size, _cur_bad2.st_mtime_ns, _cur_bad2.st_ctime_ns)
        if (not _rst_m.S_ISREG(_cur_bad2.st_mode)
                or _cur_bad2_t5 != _bad_t5
                or _rst_m.S_IMODE(_cur_bad2.st_mode) != _bad_mode):
            _drop_rst_tmp(_rst_tmp_own)
            _mark_preserved()
            _record_publish_warning(f'WARNING: destination {phys_out} changed during restore prep; refusing to overwrite; backup preserved')
            return False
        try:
            _rls_pre = os.lstat(_rst_tmp)
            if (not _rst_m.S_ISREG(_rls_pre.st_mode)
                    or (_rls_pre.st_dev, _rls_pre.st_ino, _rls_pre.st_size, _rls_pre.st_mtime_ns, _rls_pre.st_ctime_ns) != _rst_tmp_t5
                    or (_bmode is not None and _rst_m.S_IMODE(_rls_pre.st_mode) != _bmode)):
                _drop_rst_tmp(_rst_tmp_own)
                _mark_preserved()
                _record_publish_warning(f'WARNING: staged restore temp {_rst_tmp} changed immediately before exchange; backup preserved')
                return False
        except OSError as _rpe:
            _drop_rst_tmp(_rst_tmp_own)
            _mark_preserved()
            _record_publish_warning(f'WARNING: staged restore temp {_rst_tmp} unreadable before exchange ({_rpe}); backup preserved')
            return False

        try:
            _rswapped = _exchange_paths(_rst_tmp, phys_out)
        except OSError as _rxe:
            _drop_rst_tmp(_rst_tmp_own)
            _mark_preserved()
            _record_publish_warning(f'WARNING: atomic restore swap failed for {phys_out}: {_rxe}; backup preserved')
            return False
        if not _rswapped:
            _drop_rst_tmp(_rst_tmp_own)
            _mark_preserved()
            _record_publish_warning(f'WARNING: conditional atomic restore unavailable for {phys_out}; backup preserved')
            return False

        # Codex P72-H6 & P72-H7: verify the displaced file now at `_rst_tmp` against
        # the pinned failed destination's FULL metadata (5-tuple + mode) AND SHA-256!
        # NEVER unlink a same-inode competing edit (`EDITED`), and NEVER perform an
        # unproven corrective swap-back (which could install a substituted `FOREIGN`)!
        _disp_matches_bad = False
        _dfd_r = None
        try:
            _dfd_r = os.open(_rst_tmp, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
            _dfs1_r = os.fstat(_dfd_r)
            # Note: POSIX/APFS renameatx_np(RENAME_SWAP) legitimately updates st_ctime_ns on
            # swapped inodes, so compare 4-tuple + mode + full SHA-256 against pinned `_bad_t5`,
            # and require full 5-tuple stability (including st_ctime_ns) across read + closing lstat!
            _df1_t5 = (_dfs1_r.st_dev, _dfs1_r.st_ino, _dfs1_r.st_size, _dfs1_r.st_mtime_ns, _dfs1_r.st_ctime_ns)
            if (_rst_m.S_ISREG(_dfs1_r.st_mode)
                    and _df1_t5[:4] == _bad_t5[:4]
                    and _rst_m.S_IMODE(_dfs1_r.st_mode) == _bad_mode):
                with os.fdopen(_dfd_r, 'rb') as _dfh_r:
                    _dfd_r = None
                    _disp_bytes_r = _dfh_r.read()
                    _dfs2_r = os.fstat(_dfh_r.fileno())
                _df2_t5 = (_dfs2_r.st_dev, _dfs2_r.st_ino, _dfs2_r.st_size, _dfs2_r.st_mtime_ns, _dfs2_r.st_ctime_ns)
                if _df2_t5 == _df1_t5 and _rhl.sha256(_disp_bytes_r).hexdigest() == _bad_digest:
                    # Also confirm pathname still points to exact verified 5-tuple right before unlink!
                    _dls_fin = os.lstat(_rst_tmp)
                    _dls_t5 = (_dls_fin.st_dev, _dls_fin.st_ino, _dls_fin.st_size, _dls_fin.st_mtime_ns, _dls_fin.st_ctime_ns)
                    if _rst_m.S_ISREG(_dls_fin.st_mode) and _dls_t5 == _df1_t5 and _rst_m.S_IMODE(_dls_fin.st_mode) == _bad_mode:
                        _disp_matches_bad = True
            else:
                os.close(_dfd_r)
                _dfd_r = None
        except OSError:
            if _dfd_r is not None:
                try:
                    os.close(_dfd_r)
                except OSError:
                    pass
            _disp_matches_bad = False

        if not _disp_matches_bad:
            _vbp_d = _mark_preserved()
            if isinstance(commit_state, dict):
                commit_state.setdefault('displaced_paths', []).append(_rst_tmp)
            _record_publish_warning(
                f'WARNING: competing same-inode/destination edit or temp substitution detected during restore of {phys_out}; '
                f'displaced file preserved at {_rst_tmp} (no blind swap-back); backup={_vbp_d or _bsrc_path}'
            )
            return False

        # Displaced file is proven identical to the pinned failed staged PCB -> drop it!
        _drop_rst_tmp(_bad_t5[:4])

    # Step 4 (P71-H6): 4-step post-restore verification on `phys_out`:
    # pre-read lstat -> O_NOFOLLOW fstat -> SHA-256 + post-read fstat -> closing lstat!
    _rfd = None
    try:
        _rls0 = os.lstat(phys_out)
        _r0_t5 = (_rls0.st_dev, _rls0.st_ino, _rls0.st_size, _rls0.st_mtime_ns, _rls0.st_ctime_ns)
        if (not _rst_m.S_ISREG(_rls0.st_mode)
                or (_rls0.st_dev, _rls0.st_ino) != _rst_tmp_own[:2]
                or (_bmode is not None and _rst_m.S_IMODE(_rls0.st_mode) != _bmode)):
            _mark_preserved()
            _record_publish_warning(f'WARNING: post-restore pre-read lstat mismatch for {phys_out}; backup preserved')
            return False
        _rfd = os.open(phys_out, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        _rfs1 = os.fstat(_rfd)
        _rf1_t5 = (_rfs1.st_dev, _rfs1.st_ino, _rfs1.st_size, _rfs1.st_mtime_ns, _rfs1.st_ctime_ns)
        if (not _rst_m.S_ISREG(_rfs1.st_mode)
                or _rf1_t5 != _r0_t5
                or (_bmode is not None and _rst_m.S_IMODE(_rfs1.st_mode) != _bmode)):
            os.close(_rfd)
            _rfd = None
            _mark_preserved()
            _record_publish_warning(f'WARNING: post-restore descriptor mismatch for {phys_out}; backup preserved')
            return False
        with os.fdopen(_rfd, 'rb') as _rfh:
            _rfd = None
            _rdata = _rfh.read()
            _rfs2 = os.fstat(_rfh.fileno())
        _rf2_t5 = (_rfs2.st_dev, _rfs2.st_ino, _rfs2.st_size, _rfs2.st_mtime_ns, _rfs2.st_ctime_ns)
        if _rf2_t5 != _rf1_t5 or _rhl.sha256(_rdata).hexdigest() != _bdig:
            _mark_preserved()
            _record_publish_warning(f'WARNING: post-restore payload digest mismatch for {phys_out}; backup preserved')
            return False
        _rls3 = os.lstat(phys_out)
        _r3_t5 = (_rls3.st_dev, _rls3.st_ino, _rls3.st_size, _rls3.st_mtime_ns, _rls3.st_ctime_ns)
        if (not _rst_m.S_ISREG(_rls3.st_mode)
                or _r3_t5 != _rf1_t5
                or (_bmode is not None and _rst_m.S_IMODE(_rls3.st_mode) != _bmode)):
            _mark_preserved()
            _record_publish_warning(f'WARNING: post-restore closing lstat mismatch for {phys_out}; backup preserved')
            return False
        bak['preserve'] = False
        bak['authorized_delete'] = True
        if isinstance(commit_state, dict):
            commit_state.pop('preserved_backup', None)
            commit_state['restored_original'] = True
        return True
    except OSError:
        if _rfd is not None:
            try:
                os.close(_rfd)
            except OSError:
                pass
    _mark_preserved()
    _record_publish_warning(f'WARNING: post-restore verification failed for {phys_out}; backup preserved')
    return False


def _rename_excl(src: str, dst: str, *, src_dir_fd: Optional[int] = None,
                 dst_dir_fd: Optional[int] = None) -> None:
    """Atomically rename ``src`` -> ``dst`` ONLY IF ``dst`` does not exist
    (Codex P77-H3, P81-M1). Supports pinned ``src_dir_fd``/``dst_dir_fd`` directly
    in Darwin ``renameatx_np`` / Linux ``renameat2`` so destination directory
    substitution is impossible at the kernel syscall level!"""
    import ctypes as _ct_re
    import errno as _er_re
    import sys as _sys_re
    src_b = os.fsencode(src)
    dst_b = os.fsencode(dst)
    if _sys_re.platform == 'darwin':
        try:
            _libc = _ct_re.CDLL(None, use_errno=True)
            if hasattr(_libc, 'renameatx_np'):
                _rnp = _libc.renameatx_np
                _rnp.argtypes = [_ct_re.c_int, _ct_re.c_char_p, _ct_re.c_int, _ct_re.c_char_p, _ct_re.c_uint]
                _rnp.restype = _ct_re.c_int
                _AT_FDCWD = -2
                _sfd = _AT_FDCWD if src_dir_fd is None else int(src_dir_fd)
                _dfd = _AT_FDCWD if dst_dir_fd is None else int(dst_dir_fd)
                _RENAME_EXCL = 0x00000004
                _ct_re.set_errno(0)
                if _rnp(_sfd, src_b, _dfd, dst_b, _RENAME_EXCL) == 0:
                    return
                _err = _ct_re.get_errno() or _er_re.EIO
                raise OSError(_err, os.strerror(_err), src, None, dst)
        except OSError:
            raise
        except Exception:
            pass
    elif _sys_re.platform.startswith('linux'):
        try:
            _libc = _ct_re.CDLL(None, use_errno=True)
            if hasattr(_libc, 'renameat2'):
                _rn2 = _libc.renameat2
                _rn2.argtypes = [_ct_re.c_int, _ct_re.c_char_p, _ct_re.c_int, _ct_re.c_char_p, _ct_re.c_uint]
                _rn2.restype = _ct_re.c_int
                _AT_FDCWD = -100
                _sfd = _AT_FDCWD if src_dir_fd is None else int(src_dir_fd)
                _dfd = _AT_FDCWD if dst_dir_fd is None else int(dst_dir_fd)
                _RENAME_NOREPLACE = 1
                _ct_re.set_errno(0)
                if _rn2(_sfd, src_b, _dfd, dst_b, _RENAME_NOREPLACE) == 0:
                    return
                _err = _ct_re.get_errno() or _er_re.EIO
                raise OSError(_err, os.strerror(_err), src, None, dst)
        except OSError:
            raise
        except Exception:
            pass
    # Codex P78-H1: refuse non-atomic link+unlink fallback so a competing occupant
    # substituted at `src` can NEVER be deleted and partial unlink can never happen silently!
    raise OSError(_er_re.ENOSYS, 'native exclusive rename unavailable', src, None, dst)


def _cleanup_backup_strict(
    bak: Optional[dict], dir_fd: Optional[int] = None, commit_state: Optional[dict] = None,
) -> Optional[str]:
    """Remove unused primary backup AND retained secondary displaced-original link
    via owned unlink ONLY when explicitly authorized AND their content, mode, and
    metadata STILL match the verified original digest (Codex P69-H7, P69-M5,
    P70-H7, P70-L2, P72-H8, P72-L1, P73-H5). NEVER unlinks a concurrently edited
    retained original — preserves and reports it in ``displaced_paths`` + warning!"""
    if (not isinstance(bak, dict)
            or bak.get('preserve')
            or not bak.get('authorized_delete', True)):
        return None
    import stat as _cln_st
    from fix_kicad_drc_settings import _unlink_if_owned as _cln_u_own
    _bdig = bak.get('digest')
    _bmode = bak.get('mode')
    _warns = []

    import hashlib as _cln_hl
    import uuid as _cln_uuid

    def _read_all_fd(_fd_r):
        os.lseek(_fd_r, 0, os.SEEK_SET)
        _chunks = []
        while True:
            _ch = os.read(_fd_r, 65536)
            if not _ch:
                break
            _chunks.append(_ch)
        return b''.join(_chunks)

    def _mark_cleanup_unstable(_msg):
        if isinstance(commit_state, dict):
            commit_state.setdefault('post_commit_unstable', _msg)
            commit_state['resync_required'] = True

    def _rec_displaced(_dp):
        if isinstance(commit_state, dict) and _dp not in (commit_state.get('displaced_paths') or ()):
            commit_state.setdefault('displaced_paths', []).append(_dp)

    def _safe_drop_retained(_p, _own, _mode, _label):
        if not _p or _own is None:
            return
        import errno as _cln_errno
        try:
            _ls_c = os.lstat(_p)
        except FileNotFoundError:
            return
        except OSError:
            _w_io = f'WARNING: {_label} {_p} could not be verified before cleanup; preserving file'
            _record_publish_warning(_w_io)
            _warns.append(_w_io)
            _rec_displaced(_p)
            return
        if not _cln_st.S_ISREG(_ls_c.st_mode) or (_ls_c.st_dev, _ls_c.st_ino) != _own[:2]:
            _w_f = f'WARNING: {_label} {_p} was replaced externally before cleanup; leaving foreign entry untouched'
            _record_publish_warning(_w_f)
            _warns.append(_w_f)
            return
        # Phase A: pre-verify `_p` before moving so an already-edited file stays at `_p`.
        _pre_fd = None
        try:
            _pre_fd = os.open(_p, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
            _pfs1 = os.fstat(_pre_fd)
            _pt1 = (_pfs1.st_dev, _pfs1.st_ino, _pfs1.st_size, _pfs1.st_mtime_ns, _pfs1.st_ctime_ns)
            _pm1 = _cln_st.S_IMODE(_pfs1.st_mode)
            if (not _cln_st.S_ISREG(_pfs1.st_mode)
                    or _pt1[:4] != _own
                    or (_mode is not None and _pm1 != _mode)):
                _w_mod = (
                    f'WARNING: {_label} {_p} was modified concurrently before cleanup; '
                    f'preserving edited file instead of unlinking'
                )
                _record_publish_warning(_w_mod)
                _warns.append(_w_mod)
                _rec_displaced(_p)
                return
            _pre_b = _read_all_fd(_pre_fd)
            _pfs2 = os.fstat(_pre_fd)
            _pt2 = (_pfs2.st_dev, _pfs2.st_ino, _pfs2.st_size, _pfs2.st_mtime_ns, _pfs2.st_ctime_ns)
            _pls_pre = os.lstat(_p)
            _pl_t = (_pls_pre.st_dev, _pls_pre.st_ino, _pls_pre.st_size, _pls_pre.st_mtime_ns, _pls_pre.st_ctime_ns)
            if (_pt2 != _pt1
                    or not _cln_st.S_ISREG(_pls_pre.st_mode)
                    or _pl_t != _pt1
                    or _cln_st.S_IMODE(_pls_pre.st_mode) != _pm1
                    or (_bdig and _cln_hl.sha256(_pre_b).hexdigest() != _bdig)):
                _w_mod = (
                    f'WARNING: {_label} {_p} was modified concurrently before cleanup; '
                    f'preserving edited file instead of unlinking'
                )
                _record_publish_warning(_w_mod)
                _warns.append(_w_mod)
                _rec_displaced(_p)
                return
        except FileNotFoundError:
            return
        except OSError as _oe_pre:
            _w_io2 = f'WARNING: {_label} {_p} cleanup pre-verification failed ({_oe_pre}); preserving file'
            _record_publish_warning(_w_io2)
            _warns.append(_w_io2)
            _rec_displaced(_p)
            return
        finally:
            if _pre_fd is not None:
                try:
                    os.close(_pre_fd)
                except OSError:
                    pass

        # Phase B (Codex P76-H5, P76-H6, P77-H3, P78-H1, P78-H2):
        # Exclusive quarantine acquisition into an exclusive owner-only `0o700`
        # retirement directory using `_rename_excl()` (Darwin RENAME_EXCL /
        # Linux RENAME_NOREPLACE — NEVER falls back to non-atomic link+unlink!).
        # Codex P80-M1: pin every retirement directory immediately after creation and
        # verify `(st_dev, st_ino)` ownership before `os.rmdir()` on EVERY exit path!
        def _rec_residual_qdir(_qd_p):
            if isinstance(commit_state, dict) and _qd_p:
                _rq_l = commit_state.setdefault('residual_quarantine_dirs', [])
                if _qd_p not in _rq_l:
                    _rq_l.append(_qd_p)

        def _rmdir_if_owned(_d_path, _exp_dev_ino, _warn_on_err=True):
            if _exp_dev_ino is None:
                return
            _same = False
            try:
                _dls = os.lstat(_d_path)
                _same = (
                    _cln_st.S_ISDIR(_dls.st_mode)
                    and (_dls.st_dev, _dls.st_ino) == _exp_dev_ino
                )
            except FileNotFoundError:
                return
            except OSError:
                _same = False
            if _same:
                try:
                    os.rmdir(_d_path)
                except OSError as _oe_rd:
                    # Codex P82-M6: ALWAYS report surviving quarantine directory in
                    # structured residual_quarantine_dirs (including early rename-error paths)!
                    _w_rd = f'WARNING: quarantine directory {_d_path} could not be removed ({_oe_rd}); preserving directory; resynchronize required'
                    _record_publish_warning(_w_rd)
                    _warns.append(_w_rd)
                    _rec_residual_qdir(_d_path)
                    _mark_cleanup_unstable(_w_rd)
            else:
                _w_qswap = (
                    f'WARNING: quarantine directory {_d_path} was renamed or replaced before cleanup; '
                    f'refusing rmdir on foreign directory; resynchronize required'
                )
                _record_publish_warning(_w_qswap)
                _warns.append(_w_qswap)
                _mark_cleanup_unstable(_w_qswap)

        _qdir = None
        _qdir_pinned_fd = None
        _qdir_pinned_dev_ino = None
        _qname = os.path.basename(_p) or 'payload'
        _quarantine = None
        _ren_err = None
        for _ in range(4):
            _cand_dir = f"{_p}.retire.{os.getpid()}.{_cln_uuid.uuid4().hex}"
            try:
                os.mkdir(_cand_dir, 0o700)
            except FileExistsError as _fe_d:
                _ren_err = _fe_d
                continue
            except OSError as _oe_d:
                _ren_err = _oe_d
                break
            _cdir_fd = None
            _cdir_dev_ino = None
            try:
                _cdir_fd = os.open(_cand_dir, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0))
                _cfs = os.fstat(_cdir_fd)
                if not _cln_st.S_ISDIR(_cfs.st_mode) or _cln_st.S_IMODE(_cfs.st_mode) != 0o700:
                    raise OSError(_cln_errno.EPERM, 'quarantine directory mode/type mismatch after mkdir')
                _cdir_dev_ino = (_cfs.st_dev, _cfs.st_ino)
            except OSError as _oe_pin:
                if _cdir_fd is not None:
                    try:
                        os.close(_cdir_fd)
                    except OSError:
                        pass
                # Codex P81-M2: mkdir succeeded but pinning failed; do NOT delete without
                # established ownership -- report explicitly in residual_quarantine_dirs!
                _w_qpin = (
                    f'WARNING: unverified quarantine directory {_cand_dir} could not be pinned '
                    f'({_oe_pin}); preserving without deletion; resynchronize required'
                )
                _record_publish_warning(_w_qpin)
                _warns.append(_w_qpin)
                if isinstance(commit_state, dict):
                    _rq_l = commit_state.setdefault('residual_quarantine_dirs', [])
                    if _cand_dir not in _rq_l:
                        _rq_l.append(_cand_dir)
                _mark_cleanup_unstable(_w_qpin)
                _ren_err = _oe_pin
                break
            _cand_q = os.path.join(_cand_dir, _qname)
            try:
                # Codex P81-M1: constrain exclusive rename directly to pinned `_cdir_fd`!
                _rename_excl(_p, _qname, dst_dir_fd=_cdir_fd)
                _qdir = _cand_dir
                _qdir_pinned_fd = _cdir_fd
                _qdir_pinned_dev_ino = _cdir_dev_ino
                _quarantine = _cand_q
                break
            except FileNotFoundError as _fe_src:
                try:
                    os.close(_cdir_fd)
                except OSError:
                    pass
                _rmdir_if_owned(_cand_dir, _cdir_dev_ino, _warn_on_err=False)
                # Codex P79-M1: distinguish missing source `_p` from missing `_cand_dir`!
                try:
                    os.lstat(_p)
                except FileNotFoundError:
                    return
                except OSError:
                    pass
                _ren_err = _fe_src
                continue
            except FileExistsError as _fe_q:
                try:
                    os.close(_cdir_fd)
                except OSError:
                    pass
                _rmdir_if_owned(_cand_dir, _cdir_dev_ino, _warn_on_err=False)
                _ren_err = _fe_q
                continue
            except OSError as _oe_ren:
                try:
                    os.close(_cdir_fd)
                except OSError:
                    pass
                _rmdir_if_owned(_cand_dir, _cdir_dev_ino, _warn_on_err=False)
                _ren_err = _oe_ren
                break
        if _quarantine is None:
            _w_ren = f'WARNING: {_label} {_p} could not be exclusively quarantined before cleanup ({_ren_err}); preserving file'
            _record_publish_warning(_w_ren)
            _warns.append(_w_ren)
            _rec_displaced(_p)
            return

        # Phase C: Pin `_qdir` (`O_DIRECTORY | O_NOFOLLOW`) and inspect `_quarantine`
        # via pinned `O_RDONLY | O_NOFOLLOW` FD. On ANY mismatch, foreign inode
        # (`NEWENTRY`), unexpected sibling in `_qdir`, concurrent edit, or read EIO,
        # LEAVE `_quarantine` INTACT on disk and report it in `displaced_paths`!
        _q_fd = None
        _qdir_fd = _qdir_pinned_fd
        def _qdir_still_at_path():
            if not _qdir or _qdir_pinned_dev_ino is None:
                return False
            try:
                _qdl = os.lstat(_qdir)
                return (
                    _cln_st.S_ISDIR(_qdl.st_mode)
                    and (_qdl.st_dev, _qdl.st_ino) == _qdir_pinned_dev_ino
                )
            except OSError:
                return False

        _q_unlinked = False
        try:
            if _qdir_fd is None:
                _qdir_fd = os.open(_qdir, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0))
            _qdfs = os.fstat(_qdir_fd)

            if not _cln_st.S_ISDIR(_qdfs.st_mode) or _cln_st.S_IMODE(_qdfs.st_mode) != 0o700:
                if _qdir_still_at_path():
                    _w_qd = f'WARNING: quarantine directory {_qdir} permissions changed; preserving {_quarantine}'
                    _rec_displaced(_quarantine)
                    _rec_residual_qdir(_qdir)
                else:
                    _w_qd = f'WARNING: quarantine directory {_qdir} permissions changed and path moved/replaced; resynchronize required'
                    _mark_cleanup_unstable(_w_qd)
                _record_publish_warning(_w_qd)
                _warns.append(_w_qd)
                return
            # Codex P79-M1: enumerate quarantine directory via pinned descriptor `_qdir_fd`!
            try:
                _q_entries = os.listdir(_qdir_fd)
            except (TypeError, NotImplementedError):
                _q_entries = os.listdir(_qdir)
            if _q_entries != [_qname]:
                # Codex P82-M6 & P83-L2: distinguish absent (ENOENT) vs unreadable (e.g. EIO),
                # AND verify pathname-to-directory-FD identity before advertising recovery paths!
                _q_payload_state = 'absent'
                _q_payload_err = None
                if _qname in _q_entries:
                    try:
                        os.stat(_qname, dir_fd=_qdir_fd, follow_symlinks=False)
                        _q_payload_state = 'present'
                    except FileNotFoundError:
                        _q_payload_state = 'absent'
                    except OSError as _oe_qst:
                        _q_payload_state = 'unreadable'
                        _q_payload_err = _oe_qst
                _qpath_ok = _qdir_still_at_path()
                if _q_payload_state == 'present':
                    if _qpath_ok:
                        _w_qe = f'WARNING: unexpected entries {_q_entries!r} in quarantine {_qdir}; preserving {_quarantine}; resynchronize required'
                        _rec_displaced(_quarantine)
                    else:
                        _w_qe = f'WARNING: unexpected entries {_q_entries!r} in quarantine {_qdir} (quarantine directory renamed/moved; original recovery path invalid); resynchronize required'
                elif _q_payload_state == 'unreadable':
                    _w_qe = f'WARNING: unexpected entries {_q_entries!r} in quarantine {_qdir} (quarantined payload unreadable: {_q_payload_err}); resynchronize required'
                else:
                    _w_qe = f'WARNING: unexpected entries {_q_entries!r} in quarantine {_qdir} (quarantined payload absent); resynchronize required'
                _record_publish_warning(_w_qe)
                _warns.append(_w_qe)
                if _qpath_ok:
                    _rec_residual_qdir(_qdir)
                _mark_cleanup_unstable(_w_qe)
                return
            _q_fd = os.open(_qname, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0), dir_fd=_qdir_fd)
            _qfs1 = os.fstat(_q_fd)
            _qt1 = (_qfs1.st_dev, _qfs1.st_ino, _qfs1.st_size, _qfs1.st_mtime_ns, _qfs1.st_ctime_ns)
            _qm1 = _cln_st.S_IMODE(_qfs1.st_mode)
            _nlink_pre = _qfs1.st_nlink
            if (not _cln_st.S_ISREG(_qfs1.st_mode)
                    or _qt1[:4] != _own
                    or (_mode is not None and _qm1 != _mode)):
                if _qdir_still_at_path():
                    _w_q = (
                        f'WARNING: {_label} {_p} changed or was substituted before quarantine; '
                        f'preserving file at {_quarantine}'
                    )
                    _rec_displaced(_quarantine)
                    _rec_residual_qdir(_qdir)
                else:
                    _w_q = (
                        f'WARNING: {_label} {_p} changed or was substituted before quarantine '
                        f'and quarantine directory {_qdir} moved/replaced; resynchronize required'
                    )
                    _mark_cleanup_unstable(_w_q)
                _record_publish_warning(_w_q)
                _warns.append(_w_q)
                return
            _q_b = _read_all_fd(_q_fd)
            _qfs2 = os.fstat(_q_fd)
            _qt2 = (_qfs2.st_dev, _qfs2.st_ino, _qfs2.st_size, _qfs2.st_mtime_ns, _qfs2.st_ctime_ns)
            _qls = os.stat(_qname, dir_fd=_qdir_fd, follow_symlinks=False)
            _ql_t = (_qls.st_dev, _qls.st_ino, _qls.st_size, _qls.st_mtime_ns, _qls.st_ctime_ns)
            if (_qt2 != _qt1
                    or not _cln_st.S_ISREG(_qls.st_mode)
                    or _ql_t != _qt1
                    or _cln_st.S_IMODE(_qls.st_mode) != _qm1
                    or (_bdig and _cln_hl.sha256(_q_b).hexdigest() != _bdig)):
                if _qdir_still_at_path():
                    _w_q2 = (
                        f'WARNING: {_label} {_p} was modified concurrently before quarantine; '
                        f'preserving edited file at {_quarantine}'
                    )
                    _rec_displaced(_quarantine)
                    _rec_residual_qdir(_qdir)
                else:
                    _w_q2 = (
                        f'WARNING: {_label} {_p} was modified concurrently before quarantine '
                        f'and quarantine directory {_qdir} moved/replaced; resynchronize required'
                    )
                    _mark_cleanup_unstable(_w_q2)
                _record_publish_warning(_w_q2)
                _warns.append(_w_q2)
                return

            # Phase D: `_quarantine` verified 100% inside exclusive `0o700` dir;
            # unlink ONLY `_qname` via pinned `_qdir_fd` while holding `_q_fd`.
            _ok_u = _cln_u_own(_qname, _own, dir_fd=_qdir_fd, expected_t5=_qt1, expected_mode=_qm1)
            if not _ok_u:
                if _qdir_still_at_path():
                    _w_u = f'WARNING: residual {_label} {_quarantine} (quarantined) could not be removed; preserving file'
                    _rec_displaced(_quarantine)
                    _rec_residual_qdir(_qdir)
                else:
                    _w_u = (
                        f'WARNING: residual {_label} {_quarantine} (quarantined) could not be removed '
                        f'and quarantine directory {_qdir} moved/replaced; resynchronize required'
                    )
                    _mark_cleanup_unstable(_w_u)
                _record_publish_warning(_w_u)
                _warns.append(_w_u)
                return
            _q_unlinked = True
            # Codex P79-M1 & P80-M1: verify `_qdir` pathname STILL refers to pinned `_qdir_fd`
            # (dev, ino) before calling `os.rmdir(_qdir)` so a swapped replacement dir is NEVER removed!
            _rmdir_if_owned(_qdir, (_qdfs.st_dev, _qdfs.st_ino), _warn_on_err=True)
            # Best-effort link-count sanity check on pinned `_q_fd` (catches hardlink-retained swaps):
            try:
                _nlink_post = os.fstat(_q_fd).st_nlink
            except OSError as _oe_nl:
                _w_nl = f'WARNING: post-unlink link-count verification failed for {_quarantine} ({_oe_nl}); resynchronize required'
                _record_publish_warning(_w_nl)
                _warns.append(_w_nl)
                _mark_cleanup_unstable(_w_nl)
                return
            if _nlink_post >= _nlink_pre:
                _w_sub = (
                    f'WARNING: competing entry substituted at quarantine path {_quarantine} '
                    f'before unlink (inode nlink remained {_nlink_post}/{_nlink_pre}); resynchronize required'
                )
                _record_publish_warning(_w_sub)
                _warns.append(_w_sub)
                _mark_cleanup_unstable(_w_sub)
                return

            # Phase E (Codex P76-H6, P76-H7, P77-H4, P78-H3, P78-H4, P78-M4):
            # Stabilized post-unlink double-read on pinned `_q_fd` + lazy spill recovery
            # that NEVER deletes a write+flush-completed recovery file on post-write fstat/reopen
            # EIO, distinguishes confirmed ENOENT from transient EIO, and revalidates `_rec_p`
            # AFTER final `_q_fd` fstat!
            def _capture_stable_fd(_fd_s):
                for _ in range(8):
                    _sb = os.fstat(_fd_s)
                    _buf = _read_all_fd(_fd_s)
                    _sa = os.fstat(_fd_s)
                    _tb = (_sb.st_dev, _sb.st_ino, _sb.st_size, _sb.st_mtime_ns, _sb.st_ctime_ns, _cln_st.S_IMODE(_sb.st_mode))
                    _ta = (_sa.st_dev, _sa.st_ino, _sa.st_size, _sa.st_mtime_ns, _sa.st_ctime_ns, _cln_st.S_IMODE(_sa.st_mode))
                    if _tb == _ta and len(_buf) == _sa.st_size:
                        return _buf, _sa
                return None, None

            try:
                _post_b, _pfs_post = _capture_stable_fd(_q_fd)
            except OSError as _oe_post:
                _w_peio = (
                    f'WARNING: post-unlink verification read failed on unlinked {_label} {_p} ({_oe_post}); '
                    f'resynchronize required'
                )
                _record_publish_warning(_w_peio)
                _warns.append(_w_peio)
                _mark_cleanup_unstable(_w_peio)
                return
            if _post_b is None or _pfs_post is None:
                _w_unst = (
                    f'WARNING: concurrent edits remained unstable on unlinked {_label} {_p}; '
                    f'recovery could not stabilize; resynchronize required'
                )
                _record_publish_warning(_w_unst)
                _warns.append(_w_unst)
                _mark_cleanup_unstable(_w_unst)
                return
            _post_mode = _cln_st.S_IMODE(_pfs_post.st_mode)
            _post_dig = _cln_hl.sha256(_post_b).hexdigest()
            _changed_post = (
                _pfs_post.st_size != len(_q_b)
                or _pfs_post.st_mtime_ns != _qt1[3]
                or _post_mode != _qm1
                or (_bdig and _post_dig != _bdig)
                or _post_b != _q_b
            )
            if _changed_post:
                # Codex P78-H4: try same-directory recovery FIRST; resolve spill tempdir
                # LAZILY only after local ENOSPC/EROFS so gettempdir() failure never blocks local recovery!
                _local_rec_p = f"{_p}.recovered.{os.getpid()}.{_cln_uuid.uuid4().hex}.kicad_pcb"
                _last_rec_err = None
                _rec_done = False

                def _try_materialize_rec(_rec_p):
                    nonlocal _last_rec_err, _rec_done
                    _rec_created = False
                    _rec_init_own = None
                    _rec_t5 = None
                    _rec_written_complete = False
                    try:
                        with open(_rec_p, 'xb') as _rf_rec:
                            _rec_created = True
                            _rfd = _rf_rec.fileno()
                            _rfs0 = os.fstat(_rfd)
                            _rec_init_own = (_rfs0.st_dev, _rfs0.st_ino, _rfs0.st_size, _rfs0.st_mtime_ns)
                            os.fchmod(_rfd, _post_mode)
                            _mv = memoryview(_post_b)
                            _off = 0
                            while _off < len(_post_b):
                                _nw = _rf_rec.write(_mv[_off:])
                                if not _nw or _nw <= 0:
                                    raise OSError(_cln_errno.EIO, 'short write during recovery materialization')
                                _off += _nw
                            _rf_rec.flush()
                            # Codex P78-H3: mark write+flush complete BEFORE post-flush fstat
                            # so a post-flush fstat EIO NEVER deletes the complete recovery file!
                            _rec_written_complete = True
                            _rfs = os.fstat(_rfd)
                            if _rfs.st_size != len(_post_b) or _cln_st.S_IMODE(_rfs.st_mode) != _post_mode:
                                raise OSError(_cln_errno.EIO, 'recovery descriptor size/mode mismatch after flush')
                            _rec_t5 = (_rfs.st_dev, _rfs.st_ino, _rfs.st_size, _rfs.st_mtime_ns, _rfs.st_ctime_ns)
                        # Reopen with O_NOFOLLOW to verify no foreign substitution/truncation!
                        _vfd = None
                        try:
                            _vfd = os.open(_rec_p, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
                            _vfs1 = os.fstat(_vfd)
                            _vt1 = (_vfs1.st_dev, _vfs1.st_ino, _vfs1.st_size, _vfs1.st_mtime_ns, _vfs1.st_ctime_ns)
                            if (not _cln_st.S_ISREG(_vfs1.st_mode)
                                    or _vt1 != _rec_t5
                                    or _cln_st.S_IMODE(_vfs1.st_mode) != _post_mode):
                                raise OSError(_cln_errno.EIO, 'recovery file identity/mode mismatch on reopen')
                            _rb = _read_all_fd(_vfd)
                            _vfs2 = os.fstat(_vfd)
                            _vt2 = (_vfs2.st_dev, _vfs2.st_ino, _vfs2.st_size, _vfs2.st_mtime_ns, _vfs2.st_ctime_ns)
                            if (_vt2 != _rec_t5 or _cln_hl.sha256(_rb).hexdigest() != _post_dig):
                                raise OSError(_cln_errno.EIO, 'recovery file content/metadata verification failed')
                        finally:
                            if _vfd is not None:
                                try:
                                    os.close(_vfd)
                                except OSError:
                                    pass
                        # Closing lstat AFTER os.close(_vfd)!
                        _vls = os.lstat(_rec_p)
                        _vl_t = (_vls.st_dev, _vls.st_ino, _vls.st_size, _vls.st_mtime_ns, _vls.st_ctime_ns)
                        if (not _cln_st.S_ISREG(_vls.st_mode)
                                or _vl_t != _rec_t5
                                or _cln_st.S_IMODE(_vls.st_mode) != _post_mode):
                            raise OSError(_cln_errno.EIO, 'recovery file replaced during verification close')
                        # Verify pinned `_q_fd` did not change AGAIN while writing `_rec_p`!
                        _pfs_fin = os.fstat(_q_fd)
                        # Codex P78-M4: revalidate `_rec_p` AFTER final `_q_fd` fstat so a
                        # substitution during `_q_fd` fstat is never advertised as valid!
                        _vls_fin = os.lstat(_rec_p)
                        _vl_ft = (_vls_fin.st_dev, _vls_fin.st_ino, _vls_fin.st_size, _vls_fin.st_mtime_ns, _vls_fin.st_ctime_ns)
                        if (not _cln_st.S_ISREG(_vls_fin.st_mode)
                                or _vl_ft != _rec_t5
                                or _cln_st.S_IMODE(_vls_fin.st_mode) != _post_mode):
                            raise OSError(_cln_errno.EIO, 'recovery file replaced during final source verification')
                        if (_pfs_fin.st_size != _pfs_post.st_size
                                or _pfs_fin.st_mtime_ns != _pfs_post.st_mtime_ns
                                or _pfs_fin.st_ctime_ns != _pfs_post.st_ctime_ns
                                or _cln_st.S_IMODE(_pfs_fin.st_mode) != _post_mode):
                            _w_late = (
                                f'WARNING: additional concurrent edit occurred on unlinked {_label} {_p} '
                                f'during recovery write; partial snapshot at {_rec_p}; resynchronize required'
                            )
                            _record_publish_warning(_w_late)
                            _warns.append(_w_late)
                            _rec_displaced(_rec_p)
                            _mark_cleanup_unstable(_w_late)
                            _rec_done = True
                            return False
                        _w_rec = (
                            f'WARNING: concurrent edit detected on unlinked {_label} {_p}; '
                            f'recovered edited payload to {_rec_p}'
                        )
                        _record_publish_warning(_w_rec)
                        _warns.append(_w_rec)
                        _rec_displaced(_rec_p)
                        _rec_done = True
                        return False
                    except OSError as _re_rec:
                        _last_rec_err = _re_rec
                        if _rec_written_complete:
                            # Codex P77-H4, P78-H3, P78-M4: NEVER delete a write+flush-completed
                            # recovery file on post-write fstat/reopen EIO! Distinguish confirmed
                            # ENOENT/substitution (omit from displaced_paths) from transient I/O!
                            _keep_pres = False
                            _err_txt = str(_re_rec)
                            _is_absent_or_bad = (
                                isinstance(_re_rec, FileNotFoundError)
                                or getattr(_re_rec, 'errno', None) == _cln_errno.ENOENT
                                or 'mismatch' in _err_txt
                                or 'replaced' in _err_txt
                                or 'content/metadata verification failed' in _err_txt
                            )
                            if not _is_absent_or_bad:
                                try:
                                    _ls_k = os.lstat(_rec_p)
                                    _lk_t5 = (_ls_k.st_dev, _ls_k.st_ino, _ls_k.st_size, _ls_k.st_mtime_ns, _ls_k.st_ctime_ns)
                                    if _rec_t5 is not None:
                                        if (_cln_st.S_ISREG(_ls_k.st_mode)
                                                and _lk_t5 == _rec_t5
                                                and _cln_st.S_IMODE(_ls_k.st_mode) == _post_mode):
                                            _keep_pres = True
                                    elif _rec_init_own is not None:
                                        if (_cln_st.S_ISREG(_ls_k.st_mode)
                                                and (_ls_k.st_dev, _ls_k.st_ino) == _rec_init_own[:2]
                                                and _ls_k.st_size == len(_post_b)
                                                and _cln_st.S_IMODE(_ls_k.st_mode) == _post_mode):
                                            _keep_pres = True
                                except FileNotFoundError:
                                    _keep_pres = False
                                except OSError:
                                    _keep_pres = True
                            _w_unv = (
                                f'WARNING: concurrent edit detected on unlinked {_label} {_p}; '
                                f'recovery file {_rec_p} written completely but verification failed ({_re_rec}); '
                                f'preserving recovery file; resynchronize required'
                                if _keep_pres else
                                f'WARNING: concurrent edit detected on unlinked {_label} {_p} '
                                f'and verified recovery failed ({_re_rec}); resynchronize required'
                            )
                            _record_publish_warning(_w_unv)
                            _warns.append(_w_unv)
                            if _keep_pres:
                                _rec_displaced(_rec_p)
                            _mark_cleanup_unstable(_w_unv)
                            _rec_done = True
                            return False
                        # Pre-completion failure (initial fstat / fchmod / short write / ENOSPC):
                        # attempt owned cleanup AND verify absence; if an incomplete/empty file
                        # remains on disk, report it separately in `residual_recovery_paths` (Codex P79-M2)!
                        if _rec_created:
                            _u_inc_ok = _cln_u_own(_rec_p, _rec_init_own) if _rec_init_own is not None else False
                            _still_there = True
                            if _u_inc_ok:
                                try:
                                    os.lstat(_rec_p)
                                    _still_there = True
                                except FileNotFoundError:
                                    _still_there = False
                                except OSError:
                                    _still_there = True
                            else:
                                try:
                                    os.lstat(_rec_p)
                                    _still_there = True
                                except FileNotFoundError:
                                    _still_there = False
                                except OSError:
                                    _still_there = True
                            if _still_there:
                                _w_res_inc = (
                                    f'WARNING: incomplete residual recovery file {_rec_p} could not be removed '
                                    f'after pre-completion failure ({_re_rec}); resynchronize required'
                                )
                                _record_publish_warning(_w_res_inc)
                                _warns.append(_w_res_inc)
                                if isinstance(commit_state, dict):
                                    _res_l = commit_state.setdefault('residual_recovery_paths', [])
                                    if _rec_p not in _res_l:
                                        _res_l.append(_rec_p)
                                _mark_cleanup_unstable(_w_res_inc)
                        return getattr(_re_rec, 'errno', None) in (_cln_errno.ENOSPC, _cln_errno.EROFS)

                _want_spill = _try_materialize_rec(_local_rec_p)
                if _want_spill and not _rec_done:
                    try:
                        import tempfile as _cln_tf
                        _spill_dir = _cln_tf.gettempdir()
                        _spill_rec_p = os.path.join(
                            _spill_dir,
                            f"{os.path.basename(_p)}.recovered.{os.getpid()}.{_cln_uuid.uuid4().hex}.kicad_pcb",
                        )
                    except OSError as _oe_td:
                        _last_rec_err = _oe_td
                        _spill_rec_p = None
                    if _spill_rec_p:
                        _try_materialize_rec(_spill_rec_p)
                if not _rec_done:
                    _w_recf = (
                        f'WARNING: concurrent edit detected on unlinked {_label} {_p} '
                        f'and verified recovery failed ({_last_rec_err}); resynchronize required'
                    )
                    _record_publish_warning(_w_recf)
                    _warns.append(_w_recf)
                    _mark_cleanup_unstable(_w_recf)
        except OSError as _oe_q:
            if _q_unlinked:
                _w_qio = (
                    f'WARNING: post-unlink recovery/verification failed for {_label} {_p} ({_oe_q}); '
                    f'resynchronize required'
                )
                _record_publish_warning(_w_qio)
                _warns.append(_w_qio)
                _mark_cleanup_unstable(_w_qio)
            else:
                # Quarantine file was NEVER unlinked — preserve it on disk and alert!
                if _qdir_still_at_path():
                    _w_qio = (
                        f'WARNING: quarantined {_label} {_quarantine} could not be read/verified ({_oe_q}); '
                        f'preserving quarantined file; resynchronize required'
                    )
                    _rec_displaced(_quarantine)
                    _rec_residual_qdir(_qdir)
                else:
                    _w_qio = (
                        f'WARNING: quarantined {_label} {_quarantine} could not be read/verified ({_oe_q}) '
                        f'and quarantine directory {_qdir} moved/replaced; resynchronize required'
                    )
                _record_publish_warning(_w_qio)
                _warns.append(_w_qio)
                _mark_cleanup_unstable(_w_qio)
        finally:
            if _q_fd is not None:
                try:
                    os.close(_q_fd)
                except OSError:
                    pass
            if _qdir_fd is not None:
                try:
                    os.close(_qdir_fd)
                except OSError:
                    pass

    if not bak.get('moved'):
        _safe_drop_retained(bak.get('path'), bak.get('owner'), _bmode, 'backup file')
    _safe_drop_retained(
        bak.get('secondary_path'), bak.get('secondary_owner'),
        bak.get('secondary_mode', _bmode), 'displaced original temp file',
    )
    return '; '.join(_warns) if _warns else None

def _commit_pcb_temp(
    tmp_pcb: str, phys_out: str, dst_was_absent: bool,
    tmp_fd_stat=None, payload_bytes: Optional[bytes] = None,
    orig_mode: Optional[int] = None,
    commit_state: Optional[dict] = None,
    dir_fd: Optional[int] = None,
    dst_pcb_check=None,
    staged_expected_t5=None,
    staged_expected_mode: Optional[int] = None,
    dst_orig_bytes: Optional[bytes] = None,
    dst_orig_digest: Optional[str] = None,
    defer_backup_cleanup: bool = False,
) -> None:
    """Commit staged ``tmp_pcb`` to ``phys_out``. Sets ``commit_state['committed'] = True``
    IMMEDIATELY upon any irreversible disk publication transition (Codex P53-H4)
    so uncertain post-commit verification (e.g. transient EIO) NEVER rolls back
    committed live copper or siblings, while confirmed pre-commit/same-inode
    content tampering is detected via 4-tuple lstat/fstat + SHA-256 (Codex P52-H6,
    P53-H5, P53-M4). Uses coordinated atomic replacement + recovery backup
    preserved across unrecovered failures (Codex P65-H1..P70-H9)."""
    import errno as _errno_c
    import stat as _stat_c
    from fix_kicad_drc_settings import (
        _stat_tuple_from_file as _rp_st_file,
        _unlink_if_owned as _rp_unlink_owned,
    )
    def _chk_staged_now():
        if staged_expected_t5 is None and staged_expected_mode is None:
            return
        try:
            _pre_stg = os.lstat(tmp_pcb)
        except OSError as _se_stg:
            raise RuntimeError(f'staged pcb missing before commit: {tmp_pcb}') from _se_stg
        _pre_stg_t5 = (
            _pre_stg.st_dev, _pre_stg.st_ino, _pre_stg.st_size,
            _pre_stg.st_mtime_ns, _pre_stg.st_ctime_ns,
        )
        if (not _stat_c.S_ISREG(_pre_stg.st_mode)
                or (staged_expected_t5 is not None and _pre_stg_t5 != staged_expected_t5)
                or (staged_expected_mode is not None and _stat_c.S_IMODE(_pre_stg.st_mode) != staged_expected_mode)):
            raise RuntimeError(f'staged pcb mode, content, or stat changed before commit: {tmp_pcb}')

    if dst_was_absent:
        # Codex P75-H5 & P76-H4: ONE centralized abort helper for BOTH hardlink and
        # exclusive-create fallback, covering BOTH exceptions AND negative verification
        # outcomes (`mismatch`/`missing`/`unstable`). Confirms actual absence via `lstat`;
        # if `phys_out` is NOT confirmed absent, marks `committed=True`, `post_commit_unstable`,
        # `resync_required=True` so live copper/siblings are NOT rolled back and `"output untouched"`
        # is NEVER claimed while an orphaned output remains on disk!
        def _abort_new_dest_commit(_owned_st, _pub_m, _reason, _cause=None):
            _uok1 = (
                _rp_unlink_owned(os.path.basename(phys_out), _owned_st, dir_fd=dir_fd)
                if (dir_fd is not None and _owned_st is not None) else True
            )
            _uok2 = _rp_unlink_owned(phys_out, _owned_st) if _owned_st is not None else True
            _gone_ok = False
            if _owned_st is None or (_uok1 and _uok2):
                try:
                    os.lstat(phys_out)
                    _gone_ok = False
                except FileNotFoundError:
                    _gone_ok = True
                except OSError:
                    _gone_ok = False
            _cleanup_owned_temp(tmp_pcb, tmp_fd_stat, dir_fd=dir_fd)
            if _gone_ok:
                _record_publish_warning(f'WARNING: aborted newly created output {phys_out} ({_reason})')
                _err = RuntimeError(f'competing output pcb during commit: {phys_out} ({_reason})')
                if _cause is not None:
                    raise _err from _cause
                raise _err
            if commit_state is not None:
                commit_state['committed'] = True
                commit_state['published_fd_stat'] = _owned_st
                commit_state['published_mode'] = _pub_m
                commit_state['post_commit_unstable'] = _reason
                commit_state['resync_required'] = True
            _record_publish_warning(
                f'WARNING: new output commit failed for {phys_out} ({_reason}) '
                f'and owned cleanup did not confirm output removal; resynchronize required'
            )
            _err_u = RuntimeError(f'output post-commit verification remained unstable: {phys_out} ({_reason})')
            if _cause is not None:
                raise _err_u from _cause
            raise _err_u

        _chk_staged_now()
        try:
            os.link(tmp_pcb, phys_out)
        except FileExistsError:
            raise RuntimeError(f'competing output pcb appeared before commit: {phys_out}')
        except (OSError, AttributeError) as _le:
            _en = getattr(_le, 'errno', None)
            if isinstance(_le, OSError) and _en not in (
                _errno_c.EXDEV, _errno_c.EPERM, _errno_c.ENOTSUP, _errno_c.ENOSYS,
                getattr(_errno_c, 'EOPNOTSUPP', _errno_c.ENOTSUP),
            ):
                raise
            if not isinstance(payload_bytes, bytes):
                raise RuntimeError(f'missing verified payload bytes for fallback commit: {phys_out}')
            _dst_fd_st = None
            _fb_pub_mode = orig_mode
            # Codex P77-H2: restrict competing-creation FileExistsError strictly to
            # `open(phys_out, 'xb')`! Once created, EVERY exception (including a later
            # FileExistsError from verification) routes through `_abort_new_dest_commit()`!
            try:
                _df_open = open(phys_out, 'xb')
            except FileExistsError:
                raise RuntimeError(f'competing output pcb appeared before commit: {phys_out}')
            try:
                with _df_open as _df:
                    _dst_fd_st = _rp_st_file(_df, phys_out)
                    if _dst_fd_st is None:
                        raise OSError(_errno_c.EIO, 'unable to capture fallback descriptor ownership')
                    if orig_mode is not None:
                        os.fchmod(_df.fileno(), orig_mode)
                    _fb_pub_mode = _stat_c.S_IMODE(os.fstat(_df.fileno()).st_mode)
                    _written = _df.write(payload_bytes)
                    if _written != len(payload_bytes):
                        raise OSError(_errno_c.EIO, 'short write during fallback commit')
                    _df.flush()
                    _post_st = _rp_st_file(_df, phys_out)
                    if _post_st is None or _post_st[2] != len(payload_bytes) or _post_st[:2] != _dst_fd_st[:2]:
                        raise OSError(_errno_c.EIO, 'fallback commit descriptor identity/size mismatch')
                    if _stat_c.S_IMODE(os.fstat(_df.fileno()).st_mode) != _fb_pub_mode:
                        raise OSError(_errno_c.EIO, 'fallback commit permissions changed during write')
                    _dst_fd_st = _post_st
                _fb_obs = {}
                try:
                    _vf_st, _vf_msg = _verify_published_pcb(phys_out, _dst_fd_st, payload_bytes, expected_mode=_fb_pub_mode, observed_out=_fb_obs)
                except TypeError:
                    _fb_obs = None
                    try:
                        _vf_st, _vf_msg = _verify_published_pcb(phys_out, _dst_fd_st, payload_bytes, expected_mode=_fb_pub_mode)
                    except TypeError:
                        _vf_st, _vf_msg = _verify_published_pcb(phys_out, _dst_fd_st, payload_bytes)
            except Exception as _fb_exc:
                _abort_new_dest_commit(
                    _dst_fd_st, _fb_pub_mode,
                    f'fallback commit error ({type(_fb_exc).__name__}: {_fb_exc})',
                    _cause=_fb_exc,
                )
            if _vf_st in ('mismatch', 'missing', 'unstable'):
                _abort_new_dest_commit(_dst_fd_st, _fb_pub_mode, f'fallback {_vf_st}: {_vf_msg}')
            if commit_state is not None:
                commit_state['committed'] = True
                commit_state['published_fd_stat'] = _dst_fd_st
                commit_state['published_stat_sig'] = _fb_obs.get('t5') if isinstance(_fb_obs, dict) else None
                commit_state['published_mode'] = _fb_pub_mode
            if _vf_st == 'uncertain':
                _record_publish_warning(f'WARNING: post-commit verification uncertain for {phys_out}: {_vf_msg}')
            _cleanup_owned_temp(tmp_pcb, tmp_fd_stat, dir_fd=dir_fd)
            return
        _hl_pub_mode = staged_expected_mode if staged_expected_mode is not None else orig_mode
        _hl_obs = {}
        try:
            try:
                _vl_st, _vl_msg = _verify_published_pcb(phys_out, tmp_fd_stat, payload_bytes, expected_mode=_hl_pub_mode, observed_out=_hl_obs)
            except TypeError:
                _hl_obs = None
                try:
                    _vl_st, _vl_msg = _verify_published_pcb(phys_out, tmp_fd_stat, payload_bytes, expected_mode=_hl_pub_mode)
                except TypeError:
                    _vl_st, _vl_msg = _verify_published_pcb(phys_out, tmp_fd_stat, payload_bytes)
        except Exception as _vle:
            _abort_new_dest_commit(
                tmp_fd_stat, _hl_pub_mode,
                f'post-hardlink verification error ({type(_vle).__name__}: {_vle})',
                _cause=_vle,
            )
        if _vl_st in ('mismatch', 'missing', 'unstable'):
            _hl_lbl = 'mismatched hardlink' if _vl_st == 'mismatch' else f'hardlink {_vl_st}'
            _abort_new_dest_commit(tmp_fd_stat, _hl_pub_mode, f'{_hl_lbl}: {_vl_msg}')
        if commit_state is not None:
            commit_state['committed'] = True
            commit_state['published_fd_stat'] = tmp_fd_stat
            commit_state['published_stat_sig'] = _hl_obs.get('t5') if isinstance(_hl_obs, dict) else None
            commit_state['published_mode'] = _hl_pub_mode
        if _vl_st == 'uncertain':
            _record_publish_warning(f'WARNING: post-commit verification uncertain for {phys_out}: {_vl_msg}')
        _cleanup_owned_temp(tmp_pcb, tmp_fd_stat, dir_fd=dir_fd)
        # Codex P93-M1: unlinking the staging hardlink can advance destination ctime;
        # refresh the verified 5-tuple post-unlink signature so callers never see stale ctime!
        if commit_state is not None and _vl_st == 'ok':
            _hl_post_obs = {}
            try:
                _vl2_st, _ = _verify_published_pcb(
                    phys_out, tmp_fd_stat, payload_bytes,
                    expected_mode=_hl_pub_mode, observed_out=_hl_post_obs,
                )
                if _vl2_st == 'ok' and isinstance(_hl_post_obs.get('t5'), tuple) and len(_hl_post_obs['t5']) == 5:
                    commit_state['published_stat_sig'] = _hl_post_obs['t5']
            except (TypeError, OSError):
                pass
        return

    _bak_info = None
    _pre_dst_t5_exp = None
    _pre_dst_mode_exp = orig_mode
    if dst_pcb_check is not None and len(dst_pcb_check) >= 2 and dst_pcb_check[1] is not None:
        _pre_dst_p = dst_pcb_check[0]
        _pre_dst_t5_exp = dst_pcb_check[1]
        _pre_dst_mode_exp = dst_pcb_check[2] if len(dst_pcb_check) >= 3 else orig_mode
        _bak_info = _create_verified_replace_backup(
            _pre_dst_p, _pre_dst_t5_exp, _pre_dst_mode_exp,
            dst_orig_bytes, dst_orig_digest, dir_fd=dir_fd,
        )
    _handoff_bak = False
    try:
        _exp_ctime_now = (
            _bak_info['t5'][4] if (isinstance(_bak_info, dict) and _bak_info.get('is_hardlink'))
            else (_pre_dst_t5_exp[4] if _pre_dst_t5_exp is not None else None)
        )
        _atomic_replace_verified(
            tmp_pcb, phys_out,
            tmp_fd_stat=tmp_fd_stat,
            staged_expected_t5=staged_expected_t5,
            staged_expected_mode=staged_expected_mode,
            dst_t5_exp=_pre_dst_t5_exp,
            dst_expected_ctime=_exp_ctime_now,
            orig_mode=_pre_dst_mode_exp,
            dst_orig_digest=dst_orig_digest,
            bak=_bak_info,
            commit_state=commit_state,
            dir_fd=dir_fd,
        )
        if commit_state is not None:
            commit_state['committed'] = True
            commit_state['published_fd_stat'] = tmp_fd_stat
            commit_state['published_mode'] = orig_mode if orig_mode is not None else staged_expected_mode
        _vp_obs = {}
        _vp_escaped_exc = None
        try:
            try:
                _vr_st, _vr_msg = _verify_published_pcb(
                    phys_out, tmp_fd_stat, payload_bytes,
                    expected_mode=orig_mode, observed_out=_vp_obs,
                )
            except TypeError:
                _vp_obs = None
                try:
                    _vr_st, _vr_msg = _verify_published_pcb(phys_out, tmp_fd_stat, payload_bytes, expected_mode=orig_mode)
                except TypeError:
                    _vr_st, _vr_msg = _verify_published_pcb(phys_out, tmp_fd_stat, payload_bytes)
        except Exception as _vp_e_c:
            # Codex P74-M2: convert escaping immediate post-exchange verification exceptions
            # into explicit post_commit_unstable recovery state (preserving backup + warnings)!
            _vp_escaped_exc = _vp_e_c
            _vr_st = 'unstable'
            _vr_msg = f'post-replace verification error ({type(_vp_e_c).__name__}: {_vp_e_c})'
        if _vp_escaped_exc is not None:
            if isinstance(_bak_info, dict):
                _bak_info['preserve'] = True
                _bak_info['authorized_delete'] = False
            if commit_state is not None:
                _vbp_ve = _select_verified_backup_path(_bak_info) if isinstance(_bak_info, dict) else None
                if _vbp_ve:
                    commit_state['preserved_backup'] = _vbp_ve
                else:
                    commit_state.pop('preserved_backup', None)
                commit_state['post_commit_unstable'] = _vr_msg
            _record_publish_warning(f'WARNING: post-replace verification failed with exception for {phys_out}: {_vr_msg}; backup preserved')
            raise RuntimeError(f'output post-commit verification remained unstable: {phys_out} ({_vr_msg})') from _vp_escaped_exc
        if commit_state is not None and isinstance(_vp_obs, dict) and _vp_obs.get('t5') is not None:
            commit_state['published_stat_sig'] = _vp_obs['t5']
        if _vr_st in ('uncertain', 'unstable'):
            _record_publish_warning(f'WARNING: post-replace verification {_vr_st} for {phys_out}: {_vr_msg}')
            if _vr_st == 'unstable' and isinstance(_bak_info, dict):
                _bak_info['preserve'] = True
                _bak_info['authorized_delete'] = False
                if commit_state is not None:
                    _vbp_u = _select_verified_backup_path(_bak_info)
                    if _vbp_u:
                        commit_state['preserved_backup'] = _vbp_u
                    else:
                        commit_state.pop('preserved_backup', None)
        elif _vr_st in ('mismatch', 'missing'):
            if _vr_st == 'mismatch' and _bak_info is not None:
                _restore_verified_backup(
                    _bak_info, phys_out, tmp_fd_stat,
                    commit_state=commit_state, dir_fd=dir_fd,
                    expected_bad_obs=_vp_obs,
                )
            elif _vr_st == 'missing' and isinstance(_bak_info, dict):
                # Codex P70-H7, P72-H8, P73-M2: destination vanished right after replace -> preserve & revalidate backup!
                _bak_info['preserve'] = True
                _bak_info['authorized_delete'] = False
                if commit_state is not None:
                    _vbp_m = _select_verified_backup_path(_bak_info)
                    if _vbp_m:
                        commit_state['preserved_backup'] = _vbp_m
                    else:
                        commit_state.pop('preserved_backup', None)
            if commit_state is not None:
                commit_state['post_commit_mismatch'] = _vr_msg
            raise RuntimeError(f'competing output pcb {_vr_st} during commit: {phys_out} ({_vr_msg})')
        if defer_backup_cleanup and commit_state is not None and isinstance(_bak_info, dict):
            commit_state['_backup_info'] = _bak_info
            _handoff_bak = True
        elif isinstance(_bak_info, dict) and _vr_st == 'ok':
            _bak_info['preserve'] = False
            _bak_info['authorized_delete'] = True
        elif isinstance(_bak_info, dict) and _vr_st == 'uncertain':
            _bak_info['preserve'] = True
            _bak_info['authorized_delete'] = False
            if commit_state is not None:
                _vbp_unc = _select_verified_backup_path(_bak_info)
                if _vbp_unc:
                    commit_state['preserved_backup'] = _vbp_unc
                else:
                    commit_state.pop('preserved_backup', None)
    finally:
        if not _handoff_bak:
            _cleanup_backup_strict(_bak_info, dir_fd=dir_fd, commit_state=commit_state)

def _verify_commit_stability(
    phys_in_pcb: str, source_digest: str, sibling_targets: list,
    dst_pcb_check=None, alias_check=None, staged_pcb_check=None,
) -> bool:
    """Jointly verify that the source PCB (by SHA-256), any distinct
    destination PCB's initial existence/identity (`dst_pcb_check`), the staged
    temp PCB (`staged_pcb_check = (tmp_path, fd_stat, expected_sha256)`), the
    output alias/parent directory (`alias_check`), AND every target's
    `.kicad_pro`/`.kicad_dru` siblings match their validated snapshots with
    pre/post stat stability across the ENTIRE file set
    (Codex P46-H2, P46-H3, P47-H4, P47-M1, P48-M2, P49-H5, P50-H3, P50-H5)."""
    import hashlib as _vc_hl
    from kicad_dru import (
        _stat_sibling_strict as _vc_stat,
        resolve_sibling_project_file_strict as _vc_res_s,
    )
    if not _verify_alias_unchanged(alias_check):
        return False
    # 1. Pre-stat source PCB, distinct destination PCB, staged PCB, AND all target siblings
    _st_pcb_pre = None
    if phys_in_pcb and source_digest is not None:
        _st_pcb_pre, _err_pcb_pre = _vc_stat(phys_in_pcb)
        if _err_pcb_pre or _st_pcb_pre is None:
            return False
    _dst_exp_mode = None
    if dst_pcb_check is not None:
        _dst_p, _dst_init_st = dst_pcb_check[0], dst_pcb_check[1]
        _dst_exp_mode = dst_pcb_check[2] if len(dst_pcb_check) >= 3 else None
        _st_dst_pre, _err_dst_pre = _vc_stat(_dst_p)
        if _err_dst_pre or _st_dst_pre != _dst_init_st:
            return False
    _st_stg_pre = None
    _stg_exp_mode = None
    _stg_exp_t5 = None
    if staged_pcb_check is not None:
        import stat as _vc_stat_m
        _stg_p, _stg_fd_st, _stg_dig = staged_pcb_check[0], staged_pcb_check[1], staged_pcb_check[2]
        _stg_exp_mode = staged_pcb_check[3] if len(staged_pcb_check) >= 4 else None
        _stg_exp_t5 = staged_pcb_check[4] if len(staged_pcb_check) >= 5 else None
        if _stg_fd_st is None:
            return False
        try:
            _stl_pre = os.lstat(_stg_p)
            if not _vc_stat_m.S_ISREG(_stl_pre.st_mode):
                return False
            if _stg_exp_mode is not None and _vc_stat_m.S_IMODE(_stl_pre.st_mode) != _stg_exp_mode:
                return False
            _st_stg_pre = (_stl_pre.st_dev, _stl_pre.st_ino, _stl_pre.st_size, _stl_pre.st_mtime_ns, _stl_pre.st_ctime_ns)
        except OSError:
            return False
        if _st_stg_pre[:2] != _stg_fd_st[:2]:
            return False
        if _stg_exp_t5 is not None and _st_stg_pre != _stg_exp_t5:
            return False
    _pre_rows = []
    for _tgt, _snap in (sibling_targets or ()):
        if not isinstance(_snap, dict) or not _tgt:
            continue
        _p_pro, _, _st_pro_pre, _err_pro_pre = _vc_res_s(_tgt, '.kicad_pro')
        _p_dru, _, _st_dru_pre, _err_dru_pre = _vc_res_s(_tgt, '.kicad_dru')
        if _err_pro_pre or _err_dru_pre:
            return False
        _pre_rows.append((_tgt, _snap, _p_pro, _st_pro_pre, _p_dru, _st_dru_pre))
    # 2. Read and verify source PCB digest, staged PCB digest, + all target sibling bytes
    if phys_in_pcb and source_digest is not None:
        try:
            with open(phys_in_pcb, 'rb') as _pf:
                if _vc_hl.sha256(_pf.read()).hexdigest() != source_digest:
                    return False
        except OSError:
            return False
    if staged_pcb_check is not None:
        import stat as _vc_stat_m2
        _stg_p, _stg_fd_st, _stg_dig = staged_pcb_check[0], staged_pcb_check[1], staged_pcb_check[2]
        _stg_rfd = None
        try:
            _stg_rfd = os.open(_stg_p, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
            _stf_r = os.fstat(_stg_rfd)
            if (not _vc_stat_m2.S_ISREG(_stf_r.st_mode)
                    or (_stf_r.st_dev, _stf_r.st_ino) != _stg_fd_st[:2]):
                os.close(_stg_rfd)
                _stg_rfd = None
                return False
            with os.fdopen(_stg_rfd, 'rb') as _sf_t:
                _stg_rfd = None
                if _vc_hl.sha256(_sf_t.read()).hexdigest() != _stg_dig:
                    return False
        except OSError:
            if _stg_rfd is not None:
                try:
                    os.close(_stg_rfd)
                except OSError:
                    pass
            return False
    for _tgt, _snap, _p_pro, _st_pro_pre, _p_dru, _st_dru_pre in _pre_rows:
        for _p_s, _st_s, _bk in ((_p_pro, _st_pro_pre, 'pro_raw_bytes'), (_p_dru, _st_dru_pre, 'dru_raw_bytes')):
            _exp = _snap.get(_bk)
            if _st_s is not None:
                try:
                    with open(_p_s, 'rb') as _sf:
                        if _sf.read() != _exp:
                            return False
                except OSError:
                    return False
            elif _exp is not None:
                return False
    # 3. Post-stat source PCB, destination PCB, staged PCB, AND all target siblings!
    if phys_in_pcb and source_digest is not None:
        _st_pcb_post, _err_pcb_post = _vc_stat(phys_in_pcb)
        if _err_pcb_post or _st_pcb_post != _st_pcb_pre:
            return False
    if dst_pcb_check is not None:
        _dst_p, _dst_init_st = dst_pcb_check[0], dst_pcb_check[1]
        _st_dst_post, _err_dst_post = _vc_stat(_dst_p)
        if _err_dst_post or _st_dst_post != _dst_init_st:
            return False
    if staged_pcb_check is not None:
        import stat as _vc_stat_m3
        _stg_p, _stg_fd_st, _stg_dig = staged_pcb_check[0], staged_pcb_check[1], staged_pcb_check[2]
        try:
            _stl_post = os.lstat(_stg_p)
            if not _vc_stat_m3.S_ISREG(_stl_post.st_mode):
                return False
            if _stg_exp_mode is not None and _vc_stat_m3.S_IMODE(_stl_post.st_mode) != _stg_exp_mode:
                return False
            _st_stg_post = (_stl_post.st_dev, _stl_post.st_ino, _stl_post.st_size, _stl_post.st_mtime_ns, _stl_post.st_ctime_ns)
        except OSError:
            return False
        if _st_stg_post != _st_stg_pre or _st_stg_post[:2] != _stg_fd_st[:2]:
            return False
    for _tgt, _snap, _p_pro, _st_pro_pre, _p_dru, _st_dru_pre in _pre_rows:
        _, _, _st_pro_post, _err_pro_post = _vc_res_s(_tgt, '.kicad_pro')
        _, _, _st_dru_post, _err_dru_post = _vc_res_s(_tgt, '.kicad_dru')
        if _err_pro_post or _err_dru_post:
            return False
        if _st_pro_pre != _st_pro_post or _st_dru_pre != _st_dru_post:
            return False
    if not _verify_alias_unchanged(alias_check):
        return False
    # Codex P64-H1, P65-H1, P65-H2: AFTER closing sibling & alias checks,
    # re-verify source PCB FIRST, then staged PCB (5-tuple + mode), then
    # destination PCB (5-tuple + mode) LAST right before return!
    if phys_in_pcb and source_digest is not None:
        _st_pcb_fin, _err_pcb_fin = _vc_stat(phys_in_pcb)
        if _err_pcb_fin or _st_pcb_fin != _st_pcb_pre:
            return False
    if staged_pcb_check is not None:
        import stat as _vc_stat_m4
        _stg_p2, _stg_fd_st2 = staged_pcb_check[0], staged_pcb_check[1]
        try:
            _stl_fin = os.lstat(_stg_p2)
            if not _vc_stat_m4.S_ISREG(_stl_fin.st_mode):
                return False
            if _stg_exp_mode is not None and _vc_stat_m4.S_IMODE(_stl_fin.st_mode) != _stg_exp_mode:
                return False
            _st_stg_fin = (_stl_fin.st_dev, _stl_fin.st_ino, _stl_fin.st_size, _stl_fin.st_mtime_ns, _stl_fin.st_ctime_ns)
        except OSError:
            return False
        if _st_stg_fin != _st_stg_pre or _st_stg_fin[:2] != _stg_fd_st2[:2]:
            return False
    if dst_pcb_check is not None:
        _dst_p2, _dst_init_st2 = dst_pcb_check[0], dst_pcb_check[1]
        _st_dst_fin, _err_dst_fin = _vc_stat(_dst_p2)
        if _err_dst_fin or _st_dst_fin != _dst_init_st2:
            return False
        if _dst_init_st2 is not None and _dst_exp_mode is not None:
            import stat as _vc_stat_m5
            try:
                _dl_fin = os.lstat(_dst_p2)
                if not _vc_stat_m5.S_ISREG(_dl_fin.st_mode) or _vc_stat_m5.S_IMODE(_dl_fin.st_mode) != _dst_exp_mode:
                    return False
            except OSError:
                return False
    return True


def _verify_output_siblings_match_snapshot(output_file: str, snap: dict) -> bool:
    """Verify BOTH `.kicad_pro` and `.kicad_dru` beside ``output_file`` match
    the pinned validated snapshot byte-for-byte with pre/post stat stability."""
    _target = os.path.realpath(output_file) if os.path.islink(output_file) else output_file
    return _verify_commit_stability('', None, [(_target, snap)])


def _realpath_strict(path: str) -> str:
    """Resolve symlinks along `path` without swallowing transient `OSError`
    (such as `EIO`) inside `os.path.islink` / `os.path.realpath` (Codex P58-H5)."""
    import errno as _rp_en
    import stat as _rp_st
    p = os.path.abspath(path)
    seen_hops = 0
    # Resolve component-by-component so every lstat/readlink error propagates!
    parts = p.split(os.sep)
    cur = os.sep if p.startswith(os.sep) else ''
    idx = 1 if p.startswith(os.sep) else 0
    while idx < len(parts):
        comp = parts[idx]
        idx += 1
        if not comp or comp == '.':
            continue
        if comp == '..':
            cur = os.path.dirname(cur) or os.sep
            continue
        nxt = os.path.join(cur, comp) if cur else comp
        try:
            ls = os.lstat(nxt)
        except FileNotFoundError:
            # Non-existent trailing path component: keep remaining components normalized
            rest = [nxt] + parts[idx:]
            return os.path.normpath(os.sep.join(r for r in rest if r != ''))
        except OSError as _re:
            if getattr(_re, 'errno', None) == _rp_en.ENOENT:
                rest = [nxt] + parts[idx:]
                return os.path.normpath(os.sep.join(r for r in rest if r != ''))
            raise
        if _rp_st.S_ISLNK(ls.st_mode):
            seen_hops += 1
            if seen_hops > 40:
                raise OSError(_rp_en.ELOOP, f'too many symlink levels resolving {path}')
            target = os.readlink(nxt)
            if os.path.isabs(target):
                cur = os.sep
                tparts = [c for c in target.split(os.sep) if c]
            else:
                tparts = [c for c in target.split(os.sep) if c]
            parts = tparts + parts[idx:]
            idx = 0
        else:
            cur = nxt
    return cur or os.sep


def _verify_alias_unchanged_strict(alias_check) -> Tuple[str, Optional[str]]:
    """Tri-state version of `_verify_alias_unchanged`: returns
    ('ok', None), ('missing', reason), ('mismatch', reason), or ('uncertain', err)
    using exception-preserving `_realpath_strict` so transient `EIO` inside symlink
    resolution NEVER causes a false post-commit mismatch (Codex P56-H1, P56-H2,
    P57-H1, P58-H5)."""
    if alias_check is None:
        return ('ok', None)
    import errno as _va_en
    import stat as _va_st
    _MISSING_EN = frozenset((_va_en.ENOENT, _va_en.ENOTDIR, _va_en.ELOOP))
    if len(alias_check) >= 8:
        (_out_abs, _init_islink, _init_phys, _init_ltarget,
         _init_par_phys, _init_par_id, _init_tpar_phys, _init_tpar_id) = alias_check[:8]
    elif len(alias_check) >= 6:
        _out_abs, _init_islink, _init_phys, _init_ltarget, _init_par_phys, _init_par_id = alias_check[:6]
        _init_tpar_phys, _init_tpar_id = '', None
    else:
        _out_abs, _init_islink, _init_phys, _init_ltarget = alias_check[:4]
        _init_par_phys, _init_par_id = '', None
        _init_tpar_phys, _init_tpar_id = '', None
    try:
        _ls_out = os.lstat(_out_abs)
        _cur_islink = _va_st.S_ISLNK(_ls_out.st_mode)
        if _cur_islink != _init_islink:
            return ('mismatch', f'output symlink state changed for {_out_abs}')
        if _cur_islink and _init_ltarget is not None and os.readlink(_out_abs) != _init_ltarget:
            return ('mismatch', f'output symlink target changed for {_out_abs}')
        _cur_phys = _realpath_strict(_out_abs)
        if _cur_phys != _init_phys:
            return ('mismatch', f'output resolved target changed for {_out_abs}')
        if _init_par_phys:
            _cur_par_phys = _realpath_strict(os.path.dirname(_out_abs) or '.')
            if _cur_par_phys != _init_par_phys:
                return ('mismatch', f'output parent path changed for {_out_abs}')
            if _init_par_id is not None:
                _stp = os.stat(_cur_par_phys)
                if (_stp.st_dev, _stp.st_ino) != _init_par_id:
                    return ('mismatch', f'output parent directory replaced for {_out_abs}')
        if _init_tpar_phys:
            _cur_tpar_phys = _realpath_strict(os.path.dirname(_cur_phys) or '.')
            if _cur_tpar_phys != _init_tpar_phys:
                return ('mismatch', f'output target parent path changed for {_out_abs}')
            if _init_tpar_id is not None:
                _sttp = os.stat(_cur_tpar_phys)
                if (_sttp.st_dev, _sttp.st_ino) != _init_tpar_id:
                    return ('mismatch', f'output target parent directory replaced for {_out_abs}')
    except (FileNotFoundError, NotADirectoryError) as _e_m:
        return ('missing', f'output alias/parent missing: {_e_m}')
    except OSError as _e_o:
        if getattr(_e_o, 'errno', None) in _MISSING_EN:
            return ('missing', f'output alias/parent unresolvable: {_e_o}')
        return ('uncertain', f'output alias stat failed: {_e_o}')
    return ('ok', None)


def _verify_post_commit_joint(
    phys_out: str,
    expected_fd_stat,
    expected_bytes: bytes,
    sibling_targets: list,
    alias_check=None,
    expected_mode=None,
    sibling_expected_modes=None,
    observed_out: Optional[dict] = None,
) -> Tuple[str, Optional[str]]:
    """Jointly re-verify the published physical PCB (identity + SHA-256),
    output alias/parent directory, AND all pinned rule siblings within one
    pre/post stat window, preserving tri-state ('ok' / 'uncertain' / 'mismatch' /
    'missing') semantics, supporting alias-to-physical sibling fallback matching
    `resolve_sibling_project_file_strict`, and performing complete final-pass
    stability/payload verification (Codex P56-H1..H3, P57-H1..H2, P57-M1,
    P58-H2, P58-H5, P58-H6)."""
    import errno as _pj_en
    import hashlib as _pj_hl
    import stat as _pj_st
    _MISSING_EN = frozenset((_pj_en.ENOENT, _pj_en.ENOTDIR, _pj_en.ELOOP))
    if not phys_out or expected_fd_stat is None or not isinstance(expected_bytes, bytes):
        return ('mismatch', 'missing published pcb verification metadata')
    _exp_dig = _pj_hl.sha256(expected_bytes).hexdigest()

    def _stat_one_sib(_base: str):
        try:
            _ls = os.lstat(_base)
        except FileNotFoundError:
            return ('absent', _base, None, None)
        except NotADirectoryError as _e_nd:
            return ('unresolvable', _base, None, f'unresolvable sibling parent {_base}: {_e_nd}')
        except OSError as _e_lo:
            if getattr(_e_lo, 'errno', None) == _pj_en.ENOENT:
                return ('absent', _base, None, None)
            if getattr(_e_lo, 'errno', None) in (_pj_en.ENOTDIR, _pj_en.ELOOP):
                return ('unresolvable', _base, None, f'unresolvable sibling {_base}: {_e_lo}')
            return ('uncertain', _base, None, f'sibling lstat failed {_base}: {_e_lo}')
        _exp_sm = None
        if isinstance(sibling_expected_modes, dict) and sibling_expected_modes:
            _exp_sm = sibling_expected_modes.get(os.path.abspath(_base))
            if _exp_sm is None:
                try:
                    _exp_sm = sibling_expected_modes.get(os.path.realpath(_base))
                except OSError:
                    _exp_sm = None
        if _pj_st.S_ISLNK(_ls.st_mode):
            if _exp_sm is not None:
                return ('mismatch', _base, None, f'newly seeded sibling replaced by symlink during joint verify: {_base}')
            try:
                _s = os.stat(_base)
            except (FileNotFoundError, NotADirectoryError) as _e_sm:
                return ('unresolvable', _base, None, f'broken/unresolvable sibling symlink {_base}: {_e_sm}')
            except OSError as _e_so:
                if getattr(_e_so, 'errno', None) in _MISSING_EN:
                    return ('unresolvable', _base, None, f'broken/looping sibling symlink {_base}: {_e_so}')
                return ('uncertain', _base, None, f'sibling stat failed {_base}: {_e_so}')
            if not _pj_st.S_ISREG(_s.st_mode):
                return ('mismatch', _base, None, f'non-regular sibling symlink target {_base}')
            try:
                _rp_s = _realpath_strict(_base)
            except (FileNotFoundError, NotADirectoryError) as _e_rm:
                return ('unresolvable', _base, None, f'sibling symlink target vanished {_base}: {_e_rm}')
            except OSError as _e_ro:
                if getattr(_e_ro, 'errno', None) in _MISSING_EN:
                    return ('unresolvable', _base, None, f'sibling symlink target unresolvable {_base}: {_e_ro}')
                return ('uncertain', _base, None, f'sibling realpath failed {_base}: {_e_ro}')
            return ('ok', _rp_s, (_s.st_dev, _s.st_ino, _s.st_size, _s.st_mtime_ns, _s.st_ctime_ns), None)
        if _pj_st.S_ISREG(_ls.st_mode):
            if _exp_sm is not None and _pj_st.S_IMODE(_ls.st_mode) != _exp_sm:
                return ('mismatch', _base, None, f'seeded sibling mode {oct(_pj_st.S_IMODE(_ls.st_mode))} != expected {oct(_exp_sm)} during joint verify: {_base}')
            return ('ok', _base, (_ls.st_dev, _ls.st_ino, _ls.st_size, _ls.st_mtime_ns, _ls.st_ctime_ns), None)
        return ('mismatch', _base, None, f'non-regular sibling {_base}')

    def _stat_sib_tri(_tgt_p: str, _ext: str):
        # Codex P58-H2: mirror `resolve_sibling_project_file_strict` precedence:
        # check alias-local sibling first; if genuinely absent AND `_tgt_p` resolves
        # to a distinct physical PCB path, fall back to the physical target's sibling!
        _base = os.path.splitext(_tgt_p)[0] + _ext
        _res = _stat_one_sib(_base)
        if _res[0] != 'absent':
            return _res
        try:
            _real_tgt = _realpath_strict(_tgt_p)
        except (FileNotFoundError, NotADirectoryError):
            return _res
        except OSError as _e_rt:
            if getattr(_e_rt, 'errno', None) in _MISSING_EN:
                return _res
            return ('uncertain', _base, None, f'target realpath failed for {_tgt_p}: {_e_rt}')
        _real_base = os.path.splitext(_real_tgt)[0] + _ext
        if _real_base != _base:
            return _stat_one_sib(_real_base)
        return _res

    # Codex P59-H2, P61-H6: unified bounded loop where EVERY payload read (PCB + ALL
    # siblings) is ALWAYS followed by the complete closing-stat phase (PCB lstat,
    # ALL sibling stats, and alias check), AND transient I/O errors (pre-stat, read,
    # closing-stat, alias) get an independent retry budget separate from timestamp churn!
    _max_churn = 6
    _churn_attempts = 0
    _io_retries = 0
    _max_io_retries = 1
    while True:
        _uncertain: List[str] = []
        _mtime_churn = False
        _pcb_mtime_changed = False
        _a_st, _a_msg = _verify_alias_unchanged_strict(alias_check)
        if _a_st in ('mismatch', 'missing'):
            return (_a_st, _a_msg)
        if _a_st == 'uncertain':
            _uncertain.append(_a_msg or 'alias check uncertain')

        # 1. Pre-stat published PCB
        _t1 = None
        try:
            _ls1 = os.lstat(phys_out)
        except (FileNotFoundError, NotADirectoryError) as _e_p1:
            return ('missing', f'published pcb missing during joint verify: {_e_p1}')
        except OSError as _e_p1o:
            if getattr(_e_p1o, 'errno', None) in _MISSING_EN:
                return ('missing', f'published pcb unresolvable during joint verify: {_e_p1o}')
            _uncertain.append(f'published pcb lstat failed during joint verify: {_e_p1o}')
            _ls1 = None
        if _ls1 is not None:
            if not _pj_st.S_ISREG(_ls1.st_mode):
                return ('mismatch', 'published pcb changed to non-regular file during joint verify')
            if expected_mode is not None and _pj_st.S_IMODE(_ls1.st_mode) != expected_mode:
                return ('mismatch', f'published pcb mode {oct(_pj_st.S_IMODE(_ls1.st_mode))} != expected {oct(expected_mode)} during joint verify')
            _t1 = (_ls1.st_dev, _ls1.st_ino, _ls1.st_size, _ls1.st_mtime_ns, _ls1.st_ctime_ns)
            if _t1[:2] != expected_fd_stat[:2] or _ls1.st_size != len(expected_bytes):
                return ('mismatch', 'published pcb inode/size diverged during joint verify')

        # 2. Pre-stat all sibling targets
        _sib_rows = []
        for _tgt, _snap in (sibling_targets or ()):
            if not isinstance(_snap, dict) or not _tgt:
                continue
            for _ext, _bk in (('.kicad_pro', 'pro_raw_bytes'), ('.kicad_dru', 'dru_raw_bytes')):
                _exp = _snap.get(_bk)
                _ss, _sp, _sst, _smsg = _stat_sib_tri(_tgt, _ext)
                if _ss == 'mismatch':
                    return ('mismatch', _smsg)
                if _ss == 'unresolvable':
                    return ('missing' if _exp is not None else 'mismatch', _smsg)
                if _ss == 'uncertain':
                    _uncertain.append(_smsg or f'sibling stat uncertain: {_tgt}{_ext}')
                    _sib_rows.append((_tgt, _ext, _sp, 'UNCERTAIN', _exp))
                    continue
                if _ss == 'absent':
                    if _exp is not None:
                        return ('missing', f'pinned sibling missing: {_tgt}{_ext}')
                    _sib_rows.append((_tgt, _ext, _sp, None, None))
                    continue
                if _exp is None:
                    return ('mismatch', f'unexpected sibling appeared: {_sp}')
                _sib_rows.append((_tgt, _ext, _sp, _sst, _exp))

        # 3. Read & verify published PCB payload
        if _t1 is not None:
            _pfd = None
            _pb = None
            try:
                _pfd = os.open(phys_out, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
                _fs1 = os.fstat(_pfd)
                if (not _pj_st.S_ISREG(_fs1.st_mode)
                        or (_fs1.st_dev, _fs1.st_ino, _fs1.st_size) != _t1[:3]):
                    os.close(_pfd)
                    _pfd = None
                    return ('mismatch', 'published pcb fstat diverged during joint verify')
                if (_fs1.st_mtime_ns, _fs1.st_ctime_ns) != _t1[3:5]:
                    _mtime_churn = True
                    _pcb_mtime_changed = True
                with os.fdopen(_pfd, 'rb') as _pf:
                    _pfd = None
                    _pb = _pf.read()
            except (FileNotFoundError, NotADirectoryError) as _e_pr:
                if _pfd is not None:
                    try:
                        os.close(_pfd)
                    except OSError:
                        pass
                return ('missing', f'published pcb vanished before joint read: {_e_pr}')
            except OSError as _e_pro:
                if _pfd is not None:
                    try:
                        os.close(_pfd)
                    except OSError:
                        pass
                if getattr(_e_pro, 'errno', None) in _MISSING_EN:
                    return ('missing', f'published pcb unresolvable before joint read: {_e_pro}')
                _uncertain.append(f'published pcb read failed during joint verify: {_e_pro}')
            if _pb is not None and _pj_hl.sha256(_pb).hexdigest() != _exp_dig:
                return ('mismatch', 'published pcb payload digest diverged during joint verify')

        # 4. Read & verify every present sibling target
        for _tgt, _ext, _sp, _sst, _exp in _sib_rows:
            if _sst is None or _sst == 'UNCERTAIN':
                continue
            _sb = None
            try:
                with open(_sp, 'rb') as _sf:
                    _sb = _sf.read()
            except (FileNotFoundError, NotADirectoryError) as _e_sr:
                if _sb is not None and _sb != _exp:
                    return ('mismatch', f'pinned sibling content diverged before close error: {_sp}')
                return ('missing', f'pinned sibling vanished during joint read: {_sp}: {_e_sr}')
            except OSError as _e_sro:
                # Codex P66-H3: check already-read sibling bytes BEFORE classifying
                # a close/read OSError as 'uncertain'!
                if _sb is not None and _sb != _exp:
                    return ('mismatch', f'pinned sibling content diverged before close error: {_sp}')
                if getattr(_e_sro, 'errno', None) in _MISSING_EN:
                    return ('missing', f'pinned sibling unresolvable during joint read: {_sp}: {_e_sro}')
                _uncertain.append(f'pinned sibling read failed during joint verify ({_sp}): {_e_sro}')
                continue
            if _sb != _exp:
                return ('mismatch', f'pinned sibling content diverged during joint verify: {_sp}')

        # 5. Closing-stat: Post-stat published PCB
        try:
            _ls2 = os.lstat(phys_out)
        except (FileNotFoundError, NotADirectoryError) as _e_p2:
            return ('missing', f'published pcb vanished during sibling verification: {_e_p2}')
        except OSError as _e_p2o:
            if getattr(_e_p2o, 'errno', None) in _MISSING_EN:
                return ('missing', f'published pcb unresolvable during sibling verification: {_e_p2o}')
            _uncertain.append(f'published pcb post-lstat failed: {_e_p2o}')
            _ls2 = None
        if _ls2 is not None:
            if not _pj_st.S_ISREG(_ls2.st_mode):
                return ('mismatch', 'published pcb became non-regular during sibling verification')
            if expected_mode is not None and _pj_st.S_IMODE(_ls2.st_mode) != expected_mode:
                return ('mismatch', f'published pcb mode {oct(_pj_st.S_IMODE(_ls2.st_mode))} != expected {oct(expected_mode)} during sibling verification')
            _t2 = (_ls2.st_dev, _ls2.st_ino, _ls2.st_size, _ls2.st_mtime_ns, _ls2.st_ctime_ns)
            if _t1 is not None:
                if _t2[:3] != _t1[:3]:
                    return ('mismatch', 'published pcb replaced or resized during sibling verification')
                if _t2[3:5] != _t1[3:5]:
                    _mtime_churn = True
                    _pcb_mtime_changed = True
            elif _t2[:2] != expected_fd_stat[:2] or _ls2.st_size != len(expected_bytes):
                return ('mismatch', 'published pcb inode/size diverged during closing stat')

        # 6. Closing-stat: Post-stat ALL sibling targets
        for _tgt, _ext, _sp, _sst, _exp in _sib_rows:
            _ss2, _sp2, _sst2, _smsg2 = _stat_sib_tri(_tgt, _ext)
            if _ss2 == 'mismatch':
                return ('mismatch', _smsg2)
            if _ss2 == 'unresolvable':
                return ('missing' if _exp is not None else 'mismatch', _smsg2)
            if _ss2 == 'uncertain':
                _uncertain.append(_smsg2 or f'sibling post-stat uncertain: {_tgt}{_ext}')
                continue
            if _ss2 == 'absent':
                if _exp is not None or (_sst is not None and _sst != 'UNCERTAIN'):
                    return ('missing', f'pinned sibling vanished during joint verify: {_sp}')
                continue
            if _sst is None or _exp is None:
                return ('mismatch', f'unexpected sibling appeared during joint verify: {_sp2}')
            if _sst == 'UNCERTAIN':
                continue
            if _sst2[:3] != _sst[:3]:
                return ('mismatch', f'pinned sibling replaced/resized during joint verify: {_sp}')
            if _sst2[3:5] != _sst[3:5]:
                _mtime_churn = True

        # 7. Closing-stat: Post-check output alias unchanged
        _a_st2, _a_msg2 = _verify_alias_unchanged_strict(alias_check)
        if _a_st2 in ('mismatch', 'missing'):
            return (_a_st2, _a_msg2)
        if _a_st2 == 'uncertain':
            _uncertain.append(_a_msg2 or 'post-alias check uncertain')

        # Codex P60-M2 & P61-H6: ANY transient I/O error (pre-stat, read, closing-stat,
        # or alias check, on ANY churn attempt!) gets an independent retry so a one-shot
        # EIO can NEVER mask directly observable corruption or divergence!
        if _uncertain and _io_retries < _max_io_retries:
            _io_retries += 1
            _record_publish_warning(
                f'WARNING: retrying post-commit joint verification after transient I/O error: {"; ".join(_uncertain)}'
            )
            continue
        if not _mtime_churn:
            if _uncertain:
                return ('uncertain', '; '.join(_uncertain))
            if isinstance(observed_out, dict) and _t1 is not None:
                observed_out['t5'] = _t1
            return ('ok', None)
        _churn_attempts += 1
        # If PCB itself changed mtime/ctime on the final attempt (e.g., corrupted during
        # the final sibling read), allow up to 2 extra full joint passes so the
        # updated PCB bytes are ALWAYS read and closed-statted before returning!
        if _churn_attempts >= _max_churn and _pcb_mtime_changed and _max_churn < 8:
            _max_churn += 1
            continue
        if _churn_attempts >= _max_churn:
            # Codex P60-M1: active mtime/ctime churn that never stabilized across
            # all retry passes is NOT an I/O-uncertain pass — return distinct
            # 'unstable' status so callers fail closed instead of reporting success!
            _uncertain.append('mtime/ctime remained unstable across all post-commit joint verification passes')
            return ('unstable', '; '.join(_uncertain))

def _rollback_seeded_siblings(
    seeded_paths, snap, ownership: dict = None,
    *, dir_fd: Optional[int] = None, dir_path: str = '',
) -> None:
    """Remove ONLY invocation-owned newly seeded siblings whose lstat regular-file
    stat identity and exact bytes still match what this invocation wrote. When
    ``dir_fd`` is supplied, uses dir_fd-anchored stat/open/unlink so seeded
    siblings are cleaned up even if the target directory was renamed mid-run
    (Codex P45-M3, P46-M2, P47, P52-M3, P53-M5)."""
    import stat as _st_rbs
    _manifest = ownership if isinstance(ownership, dict) else {}
    _dir_real = os.path.realpath(dir_path) if dir_path else ''
    for _sp in reversed(seeded_paths or ()):
        try:
            _abs_sp = os.path.abspath(_sp)
            _rec = _manifest.get(_abs_sp)
            if _rec is None:
                continue
            _exp_b, _exp_st = _rec
            if _exp_st is None:
                continue
            _use_dfd = (
                dir_fd is not None
                and _dir_real
                and os.path.realpath(os.path.dirname(_sp) or '.') == _dir_real
            ) or (dir_fd is not None and not _dir_real)
            _sp_base = os.path.basename(_sp)
            if _use_dfd:
                try:
                    _cur_s = os.stat(_sp_base, dir_fd=dir_fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if not _st_rbs.S_ISREG(_cur_s.st_mode):
                    continue
                if (_cur_s.st_dev, _cur_s.st_ino, _cur_s.st_size, _cur_s.st_mtime_ns) != _exp_st:
                    if (_cur_s.st_dev, _cur_s.st_ino, _cur_s.st_size) == _exp_st[:3]:
                        _record_publish_warning(
                            f'WARNING: residual seeded sibling {_sp} left during rollback (mtime changed since creation)'
                        )
                    continue
                _pre_ct_d = getattr(_cur_s, 'st_ctime_ns', None)
                if _exp_b is not None:
                    _rfd = os.open(_sp_base, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0), dir_fd=dir_fd)
                    try:
                        with os.fdopen(_rfd, 'rb') as _rf:
                            if _rf.read() != _exp_b:
                                continue
                    except OSError as _rre:
                        _record_publish_warning(f'WARNING: failed to verify seeded sibling {_sp} during rollback: {_rre}')
                        continue
                # Codex P54-H4 & P61-H4: re-verify regular-file stat identity AND ctime_ns AFTER read!
                _cur_s2 = os.stat(_sp_base, dir_fd=dir_fd, follow_symlinks=False)
                _post_ct_d = getattr(_cur_s2, 'st_ctime_ns', None)
                if not _st_rbs.S_ISREG(_cur_s2.st_mode):
                    continue
                if ((_cur_s2.st_dev, _cur_s2.st_ino, _cur_s2.st_size, _cur_s2.st_mtime_ns) != _exp_st
                        or _post_ct_d != _pre_ct_d):
                    if (_cur_s2.st_dev, _cur_s2.st_ino, _cur_s2.st_size) == _exp_st[:3]:
                        _record_publish_warning(
                            f'WARNING: residual seeded sibling {_sp} left during rollback (mtime/ctime changed during verification)'
                        )
                    continue
                os.unlink(_sp_base, dir_fd=dir_fd)
            else:
                try:
                    _cur_s = os.lstat(_sp)
                except FileNotFoundError:
                    continue
                if not _st_rbs.S_ISREG(_cur_s.st_mode):
                    continue
                if (_cur_s.st_dev, _cur_s.st_ino, _cur_s.st_size, _cur_s.st_mtime_ns) != _exp_st:
                    if (_cur_s.st_dev, _cur_s.st_ino, _cur_s.st_size) == _exp_st[:3]:
                        _record_publish_warning(
                            f'WARNING: residual seeded sibling {_sp} left during rollback (mtime changed since creation)'
                        )
                    continue
                _pre_ct_p = getattr(_cur_s, 'st_ctime_ns', None)
                if _exp_b is not None:
                    try:
                        with open(_sp, 'rb') as _rf:
                            if _rf.read() != _exp_b:
                                continue
                    except OSError as _rre2:
                        _record_publish_warning(f'WARNING: failed to verify seeded sibling {_sp} during rollback: {_rre2}')
                        continue
                # Codex P54-H4 & P61-H4: re-verify regular-file stat identity AND ctime_ns AFTER read!
                _cur_s2 = os.lstat(_sp)
                _post_ct_p = getattr(_cur_s2, 'st_ctime_ns', None)
                if not _st_rbs.S_ISREG(_cur_s2.st_mode):
                    continue
                if ((_cur_s2.st_dev, _cur_s2.st_ino, _cur_s2.st_size, _cur_s2.st_mtime_ns) != _exp_st
                        or _post_ct_p != _pre_ct_p):
                    if (_cur_s2.st_dev, _cur_s2.st_ino, _cur_s2.st_size) == _exp_st[:3]:
                        _record_publish_warning(
                            f'WARNING: residual seeded sibling {_sp} left during rollback (mtime/ctime changed during verification)'
                        )
                    continue
                os.unlink(_sp)
        except OSError as _rbe:
            _record_publish_warning(f'WARNING: failed to roll back seeded sibling {_sp}: {_rbe}')


def _write_output(input_file: str, output_file: str, segments: List[Dict], vias: List[Dict] = None,
                  debug_lines: List[str] = None, net_id_to_name: Dict = None,
                  exclude_net_ids: List[int] = None,
                  removed_segments: List = None, removed_vias: List = None,
                  add_teardrops: bool = False,
                  source_bytes: bytes = None, source_digest: bytes = None, dst_pcb_check=None, alias_check=None,
                  orig_mode: Optional[int] = None, commit_state: Optional[dict] = None,
                  dst_orig_bytes: Optional[bytes] = None, dst_orig_digest: Optional[str] = None):
    """Write the output PCB file with new segments, vias, and optional debug lines.

    exclude_net_ids: nets whose existing copper is stripped from the output (used
    for nets ripped to clear a blocked pad repair, which are re-routed separately).
    removed_segments/removed_vias: SPECIFIC input-board copper to delete (#484
    structural root: an in-memory pass can remove a NON-excluded net's input
    copper from pcb_data, and without a per-segment strip channel the writer
    re-emits it from the input text -- board != file).
    """
    # Seed the output's sibling .kicad_pro before the board exists (#513 item
    # 12): peaksat_obc_adcs hit the harness timeout after this board write but
    # before fix_project_for_output, and the next step silently fell back to
    # stock netclass floors. Also gives intermediate tmp boards their floor.
    import hashlib as _wo_hl
    import io as _wo_io
    import uuid as _wo_uuid
    from fix_kicad_drc_settings import seed_project_for_output
    _wo_pin = None
    try:
        from kicad_dru import get_pinned_project_snapshot as _wo_get_pin
        _wo_pin = _wo_get_pin(path=input_file)
    except Exception:
        _wo_pin = None
    # Codex P46-H4 & P49-H5: bind staging/seeding/commit to initial physical
    # target and abort BEFORE seeding if output alias was retargeted mid-run!
    if not _verify_alias_unchanged(alias_check):
        raise RuntimeError(f'output symlink retargeted before publication: {output_file}')
    _wo_phys_out = (alias_check[2] if alias_check is not None else (os.path.realpath(output_file) if os.path.islink(output_file) else output_file))
    _wo_phys_in = os.path.realpath(input_file) if input_file else input_file
    from fix_kicad_drc_settings import track_carried_siblings as _wo_track_sib
    _wo_seeded = []
    _wo_own = {}
    _wo_tmp_pcb = None
    _wo_tmp_created = False
    _wo_cstate = commit_state if isinstance(commit_state, dict) else {'committed': False}
    _wo_tdir = os.path.dirname(_wo_phys_out) or '.'
    _wo_tdir_fd = None
    try:
        try:
            _wo_tdir_fd = os.open(_wo_tdir, os.O_RDONLY)
        except OSError:
            _wo_tdir_fd = None
        if not _verify_alias_unchanged(alias_check):
            raise RuntimeError(f'output symlink retargeted before publication: {output_file}')
        with _wo_track_sib() as _wo_own:
            _wo_seeded = list(seed_project_for_output(_wo_phys_out, _wo_phys_in) or ())
        if source_bytes is not None:
            content = _wo_io.TextIOWrapper(_wo_io.BytesIO(source_bytes), encoding='utf-8', newline=None).read()
        else:
            with open(_wo_phys_in, 'r', encoding='utf-8') as f:
                content = f.read()

        if exclude_net_ids:
            from plane_io import filter_nets_from_content
            names = ([net_id_to_name[n] for n in exclude_net_ids if net_id_to_name and n in net_id_to_name]
                     or None)
            content = filter_nets_from_content(content, exclude_net_ids, names)

        if removed_segments:
            from kicad_writer import remove_segments_from_content
            _unm_s = []
            content, _nrs = remove_segments_from_content(
                content, removed_segments, net_id_to_name=net_id_to_name,
                match_width=True, match_exact=True, unmatched_out=_unm_s)
            if _unm_s:
                raise RuntimeError(
                    f"failed to strip {len(_unm_s)} of {len(removed_segments)} "
                    f"in-memory-removed input segment(s) from output PCB"
                )
            if _nrs:
                print(f"  Stripped {_nrs} in-memory-removed input segment(s) from the output")
        if removed_vias:
            from kicad_writer import remove_vias_from_content
            _unm_v = []
            content, _nrv = remove_vias_from_content(
                content, removed_vias, net_id_to_name=net_id_to_name,
                match_exact=True, unmatched_out=_unm_v)
            if _unm_v:
                raise RuntimeError(
                    f"failed to strip {len(_unm_v)} of {len(removed_vias)} "
                    f"in-memory-removed input via(s) from output PCB"
                )
            if _nrv:
                print(f"  Stripped {_nrv} in-memory-removed input via(s) from the output")

        # Deduplicate segment dicts before writing S-expressions (#11)
        segments, _ = _deduplicate_exact_segments(segments)

        # Generate segment S-expressions
        segment_sexprs = []
        for seg in segments:
            seg_net_name = net_id_to_name.get(seg['net_id']) if net_id_to_name else None
            sexpr = generate_segment_sexpr(
                start=seg['start'],
                end=seg['end'],
                width=seg['width'],
                layer=seg['layer'],
                net_id=seg['net_id'],
                net_name=seg_net_name,
                locked=bool(seg.get('locked', False)),
                item_uuid=(seg.get('uuid') or None)
            )
            segment_sexprs.append(sexpr)

        # Generate via S-expressions
        via_sexprs = []
        if vias:
            # A repair via emits no protection token and inherits the board's
            # `(setup ...)` policy, as a via placed in KiCad does (see
            # add_tracks_and_vias_to_pcb).
            for via in vias:
                sexpr = generate_via_sexpr(
                    x=via['x'],
                    y=via['y'],
                    size=via['size'],
                    drill=via['drill'],
                    # A repair via is a through via; a kept or restored
                    # blind/micro via keeps its own span and type word.
                    layers=(via['layers'] if via.get('via_type') in
                            PARTIAL_VIA_TYPES else ['F.Cu', 'B.Cu']),
                    net_id=via['net_id'],
                    # #749 D: the ONE resolver -- net 0 is absent from every map,
                    # and a numeric ref emitted alongside a spec used to be a via
                    # the parser could not read back at all (#748).
                    net_name=via_net_name(via['net_id'], net_id_to_name),
                    tenting_attrs=via.get('tenting_attrs'),
                    via_type=via.get('via_type'),
                    free=bool(via.get('free', False)),
                    locked=bool(via.get('locked', False)),
                    item_uuid=(via.get('uuid') or None)
                )
                via_sexprs.append(sexpr)

        routing_text = '\n'.join(segment_sexprs + via_sexprs)

        # Add debug lines if provided
        if debug_lines:
            routing_text += '\n' + '\n'.join(debug_lines)

        # Teardrops on pads (#489 §9): this step lays tap traces INTO pads, which is
        # exactly the trace-to-pad junction a teardrop is for, and it had no way to
        # ask for one.
        if add_teardrops:
            from kicad_writer import add_teardrops_to_pads
            print("Adding teardrop settings to pads...")
            content, _td = add_teardrops_to_pads(content)
            print(f"  Added teardrops to {_td} pads" if _td
                  else "  All pads already have teardrop settings")

        # Insert before final closing paren
        last_paren = content.rfind(')')
        new_content = content[:last_paren] + '\n' + routing_text + '\n' + content[last_paren:]

        # Vias LAST, so the repair vias this run just placed get teardrops too (the
        # same ordering rule as output_writer / plane_io).
        if add_teardrops:
            from kicad_writer import add_teardrops_to_vias
            new_content, _vtd = add_teardrops_to_vias(new_content)
            print(f"  Added teardrops to {_vtd} vias" if _vtd
                  else "  No vias needed teardrops (none present, or all already set)")

        # #523 backstop: never write a board whose s-expression structure broke
        # in one of the text transforms above -- a truncated file loads in our
        # text parsers but not in KiCad, so it would ship invisibly.
        from kicad_writer import assert_balanced_sexpr
        assert_balanced_sexpr(new_content, label=output_file)
        from fix_kicad_drc_settings import (
            _stat_tuple_from_file as _wo_st_file,
            _unlink_if_owned as _wo_unlink_owned,
        )
        _wo_new_bytes = new_content.encode('utf-8')
        _wo_tmp_dig = _wo_hl.sha256(_wo_new_bytes).hexdigest()
        _wo_tmp_fd_st = None
        _wo_tmp_pcb = f"{_wo_phys_out}.{os.getpid()}.{_wo_uuid.uuid4().hex}.tmp"
        if orig_mode is None and dst_pcb_check is not None and dst_pcb_check[1] is not None:
            try:
                import stat as _wo_st_m
                orig_mode = _wo_st_m.S_IMODE(os.lstat(_wo_phys_out).st_mode)
            except OSError:
                orig_mode = None
        with open(_wo_tmp_pcb, 'xb') as f:
            _wo_tmp_created = True
            _wo_tmp_fd_st = _wo_st_file(f, _wo_tmp_pcb)
            if _wo_tmp_fd_st is None:
                _wo_tmp_created = False
                _record_publish_warning(
                    f'WARNING: residual unverified staged file {_wo_tmp_pcb} left after descriptor fstat failure'
                )
                raise OSError(f'unable to capture descriptor ownership for {_wo_tmp_pcb}')
            import stat as _wo_st_m2
            if orig_mode is not None:
                os.fchmod(f.fileno(), orig_mode)
            _wo_pre_mode = _wo_st_m2.S_IMODE(os.fstat(f.fileno()).st_mode)
            _wo_nw = f.write(_wo_new_bytes)
            if _wo_nw != len(_wo_new_bytes):
                raise OSError(f'short write on staged PCB {_wo_tmp_pcb}')
            f.flush()
            _wo_post_st = _wo_st_file(f, _wo_tmp_pcb)
            if _wo_post_st is None or _wo_post_st[:2] != _wo_tmp_fd_st[:2] or _wo_post_st[2] != len(_wo_new_bytes):
                raise OSError(f'staged PCB descriptor mismatch on {_wo_tmp_pcb}')
            _wo_fs_fin = os.fstat(f.fileno())
            _wo_tmp_t5 = (
                _wo_fs_fin.st_dev, _wo_fs_fin.st_ino, _wo_fs_fin.st_size,
                _wo_fs_fin.st_mtime_ns, _wo_fs_fin.st_ctime_ns,
            )
            _wo_tmp_mode = _wo_st_m2.S_IMODE(_wo_fs_fin.st_mode)
            if _wo_tmp_mode != _wo_pre_mode or (orig_mode is not None and _wo_tmp_mode != orig_mode):
                raise OSError(f'staged PCB permissions changed during write on {_wo_tmp_pcb}')
            _wo_tmp_fd_st = _wo_post_st
        # Codex P46-H2, P46-H3, P47-M1, P50-H5, P65-H1, P65-H2: joint pre/post stat
        # stability across source PCB, staged PCB (5-tuple + mode), destination PCB
        # (5-tuple + mode), alias/parent dir, AND siblings!
        _wo_sib_tgts = []
        if isinstance(_wo_pin, dict):
            _wo_sib_tgts.append((_wo_phys_out, _wo_pin))
            _wo_out_abs = os.path.abspath(output_file)
            if _wo_out_abs != os.path.abspath(_wo_phys_out):
                _wo_sib_tgts.append((_wo_out_abs, _wo_pin))
        _wo_dst_chk_full = (
            (dst_pcb_check[0], dst_pcb_check[1], orig_mode)
            if (dst_pcb_check is not None and len(dst_pcb_check) == 2) else dst_pcb_check
        )
        _wo_stg_chk = (_wo_tmp_pcb, _wo_tmp_fd_st, _wo_tmp_dig, _wo_tmp_mode, _wo_tmp_t5)
        if not _verify_commit_stability(
            _wo_phys_in, source_digest, _wo_sib_tgts,
            dst_pcb_check=_wo_dst_chk_full, alias_check=alias_check,
            staged_pcb_check=_wo_stg_chk,
        ):
            raise RuntimeError(f'conflicting output sibling or pcb changed before PCB commit: {output_file}')
        _dst_was_absent = bool(_wo_dst_chk_full is not None and _wo_dst_chk_full[1] is None)
        _commit_pcb_temp(
            _wo_tmp_pcb, _wo_phys_out, dst_was_absent=_dst_was_absent,
            tmp_fd_stat=_wo_tmp_fd_st, payload_bytes=_wo_new_bytes,
            orig_mode=orig_mode, commit_state=_wo_cstate,
            dir_fd=_wo_tdir_fd, dst_pcb_check=_wo_dst_chk_full,
            staged_expected_t5=_wo_tmp_t5, staged_expected_mode=_wo_tmp_mode,
            dst_orig_bytes=dst_orig_bytes, dst_orig_digest=dst_orig_digest,
            defer_backup_cleanup=True,
        )
        _wo_bak_def = _wo_cstate.get('_backup_info')
        try:
            _wo_cstate['committed'] = True
            _wo_cstate['committed_bytes'] = _wo_new_bytes
            _wo_tmp_created = False
            # Codex P55-H3, P56-H1, P56-H2, P60-M1, P61-M4, P70-H7: jointly re-verify
            # published PCB + output alias + pinned rule siblings BEFORE authorizing
            # backup deletion!
            _wo_pub_st = _wo_cstate.get('published_fd_stat') or _wo_tmp_fd_st
            _wo_exp_mode = _wo_cstate.get('published_mode')
            if _wo_exp_mode is None:
                _wo_exp_mode = orig_mode if orig_mode is not None else _wo_tmp_mode
            _wo_sib_modes = dict(getattr(_wo_own, 'written_modes', None) or {}) if _wo_seeded else None
            _wo_pj_obs = {}
            try:
                try:
                    _wo_pc_st, _wo_pc_msg = _verify_post_commit_joint(
                        _wo_phys_out, _wo_pub_st, _wo_new_bytes, _wo_sib_tgts,
                        alias_check=alias_check, expected_mode=_wo_exp_mode,
                        sibling_expected_modes=_wo_sib_modes,
                        observed_out=_wo_pj_obs,
                    )
                except TypeError:
                    _wo_pj_obs = {}
                    _wo_pc_st, _wo_pc_msg = _verify_post_commit_joint(
                        _wo_phys_out, _wo_pub_st, _wo_new_bytes, _wo_sib_tgts,
                        alias_check=alias_check, expected_mode=_wo_exp_mode,
                        sibling_expected_modes=_wo_sib_modes,
                    )
            except Exception as _pj_exc_wo:
                _wo_pc_st = 'unstable'
                _wo_pc_msg = f'post-commit joint verification error ({type(_pj_exc_wo).__name__}: {_pj_exc_wo})'
            if _wo_pc_st == 'uncertain':
                # Codex P71-H8 & P73-M2: uncertain joint verification MUST preserve & expose verified backup (or clear stale)!
                if isinstance(_wo_bak_def, dict):
                    _wo_bak_def['preserve'] = True
                    _wo_bak_def['authorized_delete'] = False
                    _vbp_wo = _select_verified_backup_path(_wo_bak_def)
                    if _vbp_wo:
                        _wo_cstate['preserved_backup'] = _vbp_wo
                    else:
                        _wo_cstate.pop('preserved_backup', None)
                _record_publish_warning(f'WARNING: post-commit joint verification uncertain for {output_file}: {_wo_pc_msg}; backup preserved')
            elif _wo_pc_st == 'ok':
                # Codex P71-M3 & P93-M1: confirmed 'ok' joint verification reconciles transient
                # flags AND refreshes published_stat_sig with the final post-cleanup 5-tuple!
                if isinstance(_wo_pj_obs.get('t5'), tuple) and len(_wo_pj_obs['t5']) == 5:
                    _wo_cstate['published_stat_sig'] = _wo_pj_obs['t5']
                if isinstance(_wo_bak_def, dict):
                    _wo_bak_def['preserve'] = False
                    _wo_bak_def['authorized_delete'] = True
                _wo_cstate.pop('preserved_backup', None)
            elif _wo_pc_st == 'unstable':
                if isinstance(_wo_bak_def, dict):
                    _wo_bak_def['preserve'] = True
                    _wo_bak_def['authorized_delete'] = False
                    _vbp_wo = _select_verified_backup_path(_wo_bak_def)
                    if _vbp_wo:
                        _wo_cstate['preserved_backup'] = _vbp_wo
                    else:
                        _wo_cstate.pop('preserved_backup', None)
                _record_publish_warning(f'WARNING: post-commit joint verification unstable for {output_file}: {_wo_pc_msg}; backup preserved')
                _wo_cstate['post_commit_unstable'] = _wo_pc_msg or f'output metadata remained unstable during PCB commit: {output_file}'
                raise RuntimeError(
                    f'output post-commit verification remained unstable: {output_file} ({_wo_pc_msg})'
                )
            elif _wo_pc_st in ('mismatch', 'missing'):
                if isinstance(_wo_bak_def, dict):
                    _wo_bak_def['preserve'] = True
                    _wo_bak_def['authorized_delete'] = False
                    _vbp_wo = _select_verified_backup_path(_wo_bak_def)
                    if _vbp_wo:
                        _wo_cstate['preserved_backup'] = _vbp_wo
                    else:
                        _wo_cstate.pop('preserved_backup', None)
                _wo_cstate['post_commit_mismatch'] = _wo_pc_msg or f'output divergence during PCB commit: {output_file}'
                raise RuntimeError(
                    f'output symlink retargeted or output sibling changed during PCB commit: {output_file} ({_wo_pc_msg})'
                )
        finally:
            _cleanup_backup_strict(_wo_bak_def, dir_fd=_wo_tdir_fd, commit_state=_wo_cstate)
        return _wo_new_bytes
    except Exception:
        if not _wo_cstate.get('committed'):
            if _wo_tmp_created and _wo_tmp_pcb:
                from fix_kicad_drc_settings import _unlink_if_owned as _wo_unlink_e
                _wo_uok = True
                if _wo_tdir_fd is not None:
                    _wo_uok = _wo_unlink_e(os.path.basename(_wo_tmp_pcb), locals().get('_wo_tmp_fd_st'), dir_fd=_wo_tdir_fd)
                # Codex P54-M3: also check current pathname in case dir was replaced before staging!
                _wo_uok2 = _wo_unlink_e(_wo_tmp_pcb, locals().get('_wo_tmp_fd_st'))
                if not (_wo_uok and _wo_uok2):
                    _record_publish_warning(f'WARNING: failed to remove staged PCB {_wo_tmp_pcb} during abort')
        if not _wo_cstate.get('committed') or _wo_cstate.get('restored_original'):
            if _wo_tdir_fd is not None:
                _rollback_seeded_siblings(_wo_seeded, _wo_pin, ownership=_wo_own, dir_fd=_wo_tdir_fd)
                _wo_dir_changed = False
                try:
                    _s_fd = os.fstat(_wo_tdir_fd)
                    _s_cur = os.stat(_wo_tdir)
                    _wo_dir_changed = (_s_fd.st_dev, _s_fd.st_ino) != (_s_cur.st_dev, _s_cur.st_ino)
                except OSError:
                    _wo_dir_changed = True
                if _wo_dir_changed:
                    _rollback_seeded_siblings(_wo_seeded, _wo_pin, ownership=_wo_own, dir_fd=None)
            else:
                _rollback_seeded_siblings(_wo_seeded, _wo_pin, ownership=_wo_own, dir_fd=None)
        raise
    finally:
        if _wo_tdir_fd is not None:
            try:
                os.close(_wo_tdir_fd)
            except OSError:
                pass


def main():
    from startup_checks import prevent_macos_sleep as _prevent_sleep
    _prevent_sleep()
    from redo_record import record_invocation
    record_invocation()  # stress-test redo manifest (#132); no-op unless REDO_MANIFEST set
    parser = argparse.ArgumentParser(
        description="Route between disconnected regions in power plane zones",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Auto-detect all zones in PCB:
    python py_router/repair_planes.py input.kicad_pcb output.kicad_pcb

    # Only process specific layers (all nets on those layers):
    python py_router/repair_planes.py input.kicad_pcb output.kicad_pcb \\
        --plane-layers B.Cu In1.Cu

    # Only process specific nets (on all layers they have zones):
    python py_router/repair_planes.py input.kicad_pcb output.kicad_pcb \\
        --nets GND +3.3V

    # Specific net/layer pairs (counts must match):
    python py_router/repair_planes.py input.kicad_pcb output.kicad_pcb \\
        --nets GND +3.3V --plane-layers B.Cu In1.Cu \\
        --max-track-width 1.0
"""
    )

    parser.add_argument("input_file", help="Input KiCad PCB file")
    parser.add_argument("output_file", nargs="?", help="Output KiCad PCB file (default: input_routed.kicad_pcb)")
    # #381 D9: accept --output FILE like route.py / route_diff.py.
    parser.add_argument("--output", metavar="FILE",
                        help="Output KiCad PCB file (flag alternative to the positional output)")
    parser.add_argument("--overwrite", "-O", action="store_true",
                        help="Overwrite input file instead of creating _routed copy")

    # Net and layer specification (now optional)
    parser.add_argument("--nets", "-n", nargs="+",
                        help="Net name(s) to process. If omitted, all nets with zones are processed.")
    parser.add_argument("--plane-layers", "-p", nargs="+",
                        help="Plane layer(s) to process. If omitted, all layers with zones are processed.")
    parser.add_argument("--layer-costs", nargs="+", type=float, default=[],
                        help="Per-layer cost multipliers, order matching "
                             "--layers (same semantics as route.py's flag; a "
                             "negative value = FORBIDDEN, obstacle-only). The "
                             "ENGINE has honoured layer_costs since #658 and "
                             "route.py forwards the chain's costs, but this "
                             "standalone CLI had no way to express them, so a "
                             "direct repair_planes run -- and its oracle leg "
                             "-- routed at UNIFORM layer economics.")
    parser.add_argument("--layers", "-l", nargs="+",
                        help="Layer(s) available for routing (e.g., F.Cu B.Cu). If omitted, all copper layers are used.")

    # Track width options
    parser.add_argument("--max-track-width", type=float, default=defaults.REPAIR_MAX_TRACK_WIDTH,
                        help="Maximum track width for connections in mm (default: 2.0)")
    parser.add_argument("--min-track-width", type=float, default=defaults.REPAIR_MIN_TRACK_WIDTH,
                        help="Minimum track width for connections in mm (default: 0.2)")
    parser.add_argument("--track-width", type=float, default=None,
                        help="Default track width for routing config in mm (default: the board Default net-class width, else 0.3)")

    # Clearance options
    parser.add_argument("--clearance", type=float, default=None,
                        help="Trace-to-trace clearance of the DEFAULT net class for this run, in mm; other classes are honoured (pairwise max). When OMITTED, the board's Default class, else 0.25. --clearance-ceiling caps every class (the old #439 behaviour) and the writeback clamps.")
    parser.add_argument("--zone-clearance", type=float, default=defaults.PLANE_ZONE_CLEARANCE,
                        help="Zone fill clearance around obstacles in mm (default: 0.2)")
    parser.add_argument("--track-via-clearance",
                        type=float, default=defaults.PLANE_TRACK_VIA_CLEARANCE,
                        help="Clearance from tracks to other nets' vias in mm (default: 0.8)")
    parser.add_argument("--board-edge-clearance", type=float, default=None,
                        help=f"Clearance from board edge in mm (default: the board min_copper_edge_clearance, else {defaults.PLANE_EDGE_CLEARANCE})")
    parser.add_argument("--hole-to-hole-clearance", type=float, default=None,
                        help=f"Minimum clearance between drill holes in mm (default: the board min_hole_to_hole, else {defaults.HOLE_TO_HOLE_CLEARANCE})")
    parser.add_argument("--same-net-pad-clearance", type=float, default=None,
                        help="Edge-to-edge clearance (mm) between repair vias (taps, joins, "
                             "reconnects) and same-net pads (#581). > 0 keeps vias off "
                             "same-net pads and the net's solder-paste openings (#962); -1 explicitly allows via-in-pad. Default: the "
                             "project's recorded value, else -1.")

    # Via options (for config)
    parser.add_argument("--via-size", type=float, default=None,
                        help="Via outer diameter in mm (default: the board Default net-class via, else 0.5)")
    parser.add_argument("--via-drill", type=float, default=None,
                        help="Via drill diameter in mm (default: the board Default net-class via drill, else 0.3)")

    # Grid step
    parser.add_argument("--grid-step", type=float, default=defaults.GRID_STEP,
                        help="Routing grid step in mm (default: 0.1)")
    parser.add_argument("--ripup-blocker-select",
                        choices=list(defaults.RIPUP_BLOCKER_SELECT_CHOICES),
                        default=defaults.RIPUP_BLOCKER_SELECT,
                        help="""Blocker SELECTION algorithm for the rip-up ladder (see route.py --help / docs/rip-up-reroute.md)""")
    parser.add_argument("--analysis-grid-step", type=float, default=defaults.REPAIR_ANALYSIS_GRID_STEP,
                        help="Grid step for connectivity analysis in mm (coarser = faster, default: 0.5)")

    # Routing options
    parser.add_argument("--no-kicad-recheck", action="store_true",
                        help="Skip the kicad-cli-verified reconnect pass on the output "
                             "(runs by default when kicad-cli is installed)")
    parser.add_argument("--max-iterations", type=int, default=defaults.MAX_ITERATIONS,
                        help="Maximum A* iterations per route attempt (default: 200000)")

    # Pad-level repair (issue #99)
    parser.add_argument("--repair-pads", dest="repair_pads", action="store_true", default=True,
                        help="Repair pad-level plane connection failures: retry a stitching "
                             "via + trace for plane-net pads with no connection to the plane, "
                             "escalating to fine parameters for fine-pitch pads (default: on)")
    parser.add_argument("--no-repair-pads", dest="repair_pads", action="store_false",
                        help="Disable the pad-level repair pass (only reconnect zone islands)")
    parser.add_argument("--max-search-radius", type=float, default=defaults.PLANE_MAX_SEARCH_RADIUS,
                        help=f"Max radius to search for a via position during pad repair in mm "
                             f"(default: {defaults.PLANE_MAX_SEARCH_RADIUS})")

    # Rip-blocker repair (mirror of route_planes): connect a plane-net pad that
    # cannot get its own via by tracing to an adjacent same-net pad, ripping the
    # signal net(s) blocking that trace, then re-routing them with the original
    # signal parameters - which must therefore be passed through.
    parser.add_argument("--rip-blocker-nets", action="store_true",
                        help="When a plane-net pad cannot be connected, trace to a nearby same-net "
                             "pad, ripping the signal net(s) blocking it, then re-route the ripped nets.")
    parser.add_argument("--max-rip-nets", type=int, default=defaults.PLANE_MAX_RIP_NETS,
                        help="Maximum number of blocker nets to rip per pad (default: 3)")
    parser.add_argument("--reroute-ripped-nets", action="store_true",
                        help="DEPRECATED / no-op (issue #141 reverted): ripped blocker nets are now "
                             "reconnected in-run (restore-first, an end-of-run reconnect pass, and "
                             "custody restore on failure); no separate route.py pass is needed. "
                             "Accepted for compatibility.")
    parser.add_argument("--power-nets", nargs="+", default=None,
                        help="Power net names that need wider tracks when re-routing ripped nets.")
    parser.add_argument("--power-nets-widths", nargs="+", type=float, default=None,
                        help="Track width (mm) per --power-nets entry, used when re-routing ripped nets.")
    # #381 D9: accept the plural --no-bga-zones spelling too (route.py uses it).
    parser.add_argument("--no-bga-zone", "--no-bga-zones", action="store_true",
                        help="Disable BGA auto-exclusion zones when re-routing ripped nets "
                             "(match the original signal run's --no-bga-zone).")

    # #489 §9: this step lays tap traces INTO pads and places repair vias, so it
    # needs the same teardrop switch route.py / route_diff.py / route_planes.py
    # have. GUI: the existing "Add teardrops" checkbox feeds it.
    parser.add_argument("--add-teardrops", action="store_true",
                        help="Add teardrop settings to all pads and vias in output file")

    # Debug options
    parser.add_argument("--dry-run", action="store_true",
                        help="Analyze without writing output")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print detailed debug messages")
    parser.add_argument("--debug-lines", action="store_true",
                        help="Add debug lines on User.4 layer showing route paths")
    from fix_kicad_drc_settings import add_drc_fix_args
    add_drc_fix_args(parser)

    from fab_tiers import (add_fab_tier_args, fab_tier_from_args, set_default_fab_tier,
                           enforce_fab_floors, count_copper_layers_in_file)
    add_fab_tier_args(parser)
    args = __import__("cli_nets").pin_dash_digit_values(parser).parse_args()
    # #439: identical net-class/clearance model to route.py. --clearance is the
    # clamp switch: GIVEN -> ceiling, every class capped at min(class, ceiling),
    # writeback clamps (_clamp_netclasses True). OMITTED -> each net routes at its
    # own class (base = board Default class), classes preserved. Geometry flags
    # omitted -> default from the board (track/clearance/via from Default net-class,
    # hole/edge from board constraints, else a routing_defaults constant). Planes
    # keep their larger PLANE_EDGE_CLEARANCE fallback when the board declares none.
    # Resolved here, before enforce_fab_floors and every downstream use.
    from list_nets import (board_default_netclass_clearance, board_default_netclass_param,
                           resolve_cli_floor)
    for _pname, _nckey, _fallback in (('track_width', 'track_width', defaults.TRACK_WIDTH),
                                      ('via_size', 'via_diameter', defaults.VIA_SIZE),
                                      ('via_drill', 'via_drill', defaults.VIA_DRILL)):
        if getattr(args, _pname) is None:
            _v = board_default_netclass_param(args.input_file, _nckey)
            setattr(args, _pname, _v if _v is not None else _fallback)
            print(f"--{_pname.replace('_', '-')} not given; using "
                  f"{'the board Default net-class' if _v is not None else 'the fallback'} "
                  f"{getattr(args, _pname)}mm.")
    # #530 (decision 2): --clearance sets the Default class for the run; the
    # cap-every-class behaviour (#439) is the explicit --clearance-ceiling.
    if env_knobs.CLEARANCE_LEGACY_CEILING and getattr(args, 'clearance', None) is not None \
            and getattr(args, 'clearance_ceiling', None) is None:
        args.clearance_ceiling = args.clearance   # replay knob: pre-#530 reading
    _ceiling = getattr(args, 'clearance_ceiling', None)   # None iff omitted
    args._clamp_netclasses = _ceiling is not None
    args._clearance_ceiling = _ceiling
    from fix_kicad_drc_settings import (warn_if_missing_project_floor,
                                        warn_if_class_clearance_relaxed)
    warn_if_missing_project_floor(args.input_file)  # #441: a dropped sibling .kicad_pro strands the DRC floor
    warn_if_class_clearance_relaxed(args.input_file)  # #1160
    _dflt_clr = board_default_netclass_clearance(args.input_file)
    if args.clearance is None:
        args.clearance = _dflt_clr if _dflt_clr is not None else defaults.CLEARANCE
        print(f"--clearance not given; honoring net classes with base = "
              f"{'the board Default net-class' if _dflt_clr is not None else 'the fallback'} "
              f"clearance {args.clearance}mm.")
    else:
        print(f"--clearance {args.clearance}: the Default net class at it this run; other "
              f"classes honoured (pass --clearance-ceiling to cap every class).")
    if _ceiling is not None:
        args.clearance = min(args.clearance, _ceiling)
        if env_knobs.CLEARANCE_LEGACY_CEILING and _dflt_clr is not None:
            args.clearance = min(_dflt_clr, _ceiling)   # pre-#530: run = min(Default, ceiling)
        print(f"--clearance-ceiling {_ceiling}: every net class is capped at it (#439).")
    # Shared resolver (list_nets.resolve_cli_floor); see route_planes.py -- a
    # DECLARED 0.0 is "no edge rule of its own", not a rule of zero, so the
    # plane inset stays PLANE_EDGE_CLEARANCE as the GUI's plane tab already had
    # it.
    args.hole_to_hole_clearance = resolve_cli_floor(
        args.input_file, 'hole_to_hole', args.hole_to_hole_clearance,
        defaults.HOLE_TO_HOLE_CLEARANCE, '--hole-to-hole-clearance')
    # An explicit --board-edge-clearance is a routing floor the post-passes
    # below hold too; omitted, it resolves to the plane-zone inset default,
    # which they must not read as one (#1290).
    _edge_given = args.board_edge_clearance is not None
    args.board_edge_clearance = resolve_cli_floor(
        args.input_file, 'board_edge_clearance', args.board_edge_clearance,
        defaults.PLANE_EDGE_CLEARANCE, '--board-edge-clearance')
    set_default_fab_tier(*fab_tier_from_args(args))
    __import__('fab_tiers').set_policy_from_args(args, args.input_file)  # #857
    _pinned_floors = enforce_fab_floors(
        count_copper_layers_in_file(args.input_file),
        track_width=getattr(args, 'track_width', None),
        # The strap NECK floor must also be manufacturable (#513 item 9).
        min_track_width=getattr(args, 'min_track_width', None),
        clearance=getattr(args, 'clearance', None),
        via_size=getattr(args, 'via_size', None),
        via_drill=getattr(args, 'via_drill', None),
        hole_to_hole_clearance=getattr(args, 'hole_to_hole_clearance', None),
        board_edge_clearance=getattr(args, 'board_edge_clearance', None))
    # Below-floor params are pinned up to the fab floor (warned); apply the clamps.
    for _pname, _pfloor in _pinned_floors.items():
        setattr(args, _pname, _pfloor)

    # #381 D9: --output FILE overrides the positional (matches route.py/route_diff).
    if getattr(args, 'output', None) is not None:
        if args.output_file is not None and args.output_file != args.output:
            parser.error("both a positional output and --output were given and differ")
        args.output_file = args.output
    # Handle output file: use --overwrite, explicit output, or auto-generate with _routed suffix
    if args.output_file is None:
        if args.overwrite:
            args.output_file = args.input_file
        else:
            # Auto-generate output filename: input.kicad_pcb -> input_routed.kicad_pcb
            base, ext = os.path.splitext(args.input_file)
            args.output_file = base + '_routed' + ext
            print(f"Output file: {args.output_file}")

    # Auto-detect zones if nets/layers not fully specified
    if args.nets and args.plane_layers:
        # Both specified - must match in count
        if len(args.nets) != len(args.plane_layers):
            print(f"Error: When both --nets and --plane-layers are specified, counts must match")
            print(f"  Got {len(args.nets)} net(s) and {len(args.plane_layers)} layer(s)")
            sys.exit(1)
        net_names = args.nets
        plane_layers = args.plane_layers
    else:
        # Auto-detect from PCB zones
        print(f"Auto-detecting zones from {args.input_file}...")
        zone_pairs = auto_detect_zones(
            args.input_file,
            filter_nets=args.nets,
            filter_layers=args.plane_layers
        )

        if not zone_pairs:
            if args.nets or args.plane_layers:
                print("No zones found matching the specified filters")
            else:
                print("No zones found in PCB file")
            sys.exit(1)

        net_names = [pair[0] for pair in zone_pairs]
        plane_layers = [pair[1] for pair in zone_pairs]

        print(f"Found {len(zone_pairs)} zone(s) to process:")
        for net, layer in zone_pairs:
            print(f"  {net} on {layer}")

    # GitHub #39 / #45 (Codex H1, M1, M8): capture compact pre-repair snapshots
    # BEFORE repair_planes writes output_file (essential for --overwrite where
    # input_file == output_file), then drop the full pre-repair PCBData +
    # ZoneFillModels before repair_planes() allocates its working board.
    _same_in_out = False
    if args.input_file and args.output_file:
        try:
            _same_in_out = os.path.abspath(args.input_file) == os.path.abspath(args.output_file)
            if (not _same_in_out and os.path.exists(args.input_file)
                    and os.path.exists(args.output_file)):
                _same_in_out = os.path.samefile(args.input_file, args.output_file)
        except Exception:
            _same_in_out = False
    _in_pcb_pre = None
    _in_via_snap962 = None
    _in_via_snap962_failed = False
    _in_st_map = None
    _in_st_nc_by_name = None
    _in_st_hc = None
    _in_st_failed = False
    _in_pw1282 = None
    _in_pw1282_failed = False
    if not args.dry_run and args.input_file and os.path.isfile(args.input_file):
        try:
            _in_pcb_pre = parse_kicad_pcb(args.input_file)
            try:
                from fab_notes import via_snapshot as _vs962_pre
                _in_via_snap962 = _vs962_pre(_in_pcb_pre.vias, _in_pcb_pre)
            except Exception:
                _in_via_snap962 = None
                _in_via_snap962_failed = True
            if args.power_nets and args.power_nets_widths:
                try:
                    from routing_common import segment_identity as _seg_id1282_pre
                    _req_pre = {_nm: max(_w, args.track_width or 0.0)
                                for _nm, _w in zip(args.power_nets,
                                                   args.power_nets_widths)}
                    _inn_pre = {_n: _nn.name for _n, _nn in _in_pcb_pre.nets.items()}
                    _ids_pre = {_nm: _n for _n, _nm in _inn_pre.items()
                                if _nm in _req_pre}
                    _orig_keys_pre = {
                        _seg_id1282_pre(_s, _inn_pre[_s.net_id])
                        for _s in _in_pcb_pre.segments if _s.net_id in _inn_pre
                    }
                    _in_pw1282 = (_req_pre, _ids_pre, _orig_keys_pre)
                except Exception:
                    _in_pw1282 = None
                    _in_pw1282_failed = True
            try:
                from plane_fragility import (
                    audit_starved_thermals as _audit_st_pre,
                    _resolve_audit_clearances as _rac_rp_pre,
                )
                _rp_in_nc_pre, _in_st_hc = _rac_rp_pre(_in_pcb_pre)
                if _rp_in_nc_pre is not None:
                    _in_nets_pre = getattr(_in_pcb_pre, 'nets', None) or {}
                    _in_st_nc_by_name = {
                        getattr(_in_nets_pre[_nid], 'name', None): _clr
                        for _nid, _clr in _rp_in_nc_pre.items()
                        if _nid in _in_nets_pre and getattr(_in_nets_pre[_nid], 'name', None)
                    }
                _in_st_pre = _audit_st_pre(
                    _in_pcb_pre, net_clearances=_rp_in_nc_pre, hole_clearance=_in_st_hc
                )
                _in_st_map = {
                    (d["layer"], d["ref"], d["pad"], d["net"], d["x"], d["y"]): d
                    for d in _in_st_pre
                }
            except Exception as _ste_pre:                       # noqa: BLE001
                _in_st_failed = True
                print(f"  (pre-repair starved-thermal baseline skipped: {type(_ste_pre).__name__}: {_ste_pre})")
        except Exception as _pre_parse_err:                     # noqa: BLE001
            _in_via_snap962_failed = True
            _in_st_failed = True
            _in_pw1282_failed = True
            print(f"  (pre-repair input snapshot skipped: {type(_pre_parse_err).__name__}: {_pre_parse_err})")
        finally:
            # Drop the full pre-repair PCBData + ZoneFillModels before repair_planes()
            # allocates its own board, SharedViaMaps, and sub-run caches (GitHub #45).
            _in_pcb_pre = None
            from memory_debug import release_ephemeral_caches as _rel_pre
            _rel_pre(
                clear_templates=False,
                clear_prox_caches=False,
                clear_fill_models=True,
                clear_fill_static_base=False,
                clear_fmp_cache=True,
                trim=True,
            )

    # The engine's cooperative `cancel_check` / `progress_callback` are the
    # GUI's (the planes tab's Cancel button); the CLI passes neither. There is
    # deliberately no wall-clock budget -- no result this tool produces may
    # depend on timing.
    _rdp_result = repair_planes(
        input_file=args.input_file,
        output_file=args.output_file,
        layer_costs=(list(args.layer_costs) if args.layer_costs else None),

        net_names=net_names,
        plane_layers=plane_layers,
        track_width=args.track_width,
        clearance=args.clearance,
        zone_clearance=args.zone_clearance,
        grid_step=args.grid_step,
        analysis_grid_step=args.analysis_grid_step,
        ripup_blocker_select=args.ripup_blocker_select,
        max_track_width=args.max_track_width,
        min_track_width=args.min_track_width,
        track_via_clearance=args.track_via_clearance,
        hole_to_hole_clearance=args.hole_to_hole_clearance,
        board_edge_clearance=args.board_edge_clearance,
        via_size=args.via_size,
        via_drill=args.via_drill,
        max_iterations=args.max_iterations,
        verbose=args.verbose,
        dry_run=args.dry_run,
        debug_lines=args.debug_lines,
        routing_layers=args.layers,
        repair_pads=args.repair_pads,
        max_search_radius=args.max_search_radius,
        rip_blocker_nets=args.rip_blocker_nets,
        max_rip_nets=args.max_rip_nets,
        reroute_ripped_nets=args.reroute_ripped_nets,
        power_nets=args.power_nets,
        power_nets_widths=args.power_nets_widths,
        no_bga_zone=args.no_bga_zone,
        clamp_netclasses=args._clamp_netclasses,
        clearance_ceiling=args._clearance_ceiling,
        add_teardrops=args.add_teardrops,
        same_net_pad_clearance=args.same_net_pad_clearance,
        strict_sizes=bool(getattr(args, 'strict_sizes', False)),
        preserve_board_mins=bool(getattr(args, 'no_fix_drc_settings', False)),
    )

    from memory_debug import release_ephemeral_caches as _rel_rp_main
    _rel_rp_main(
        clear_templates=True,
        clear_prox_caches=True,
        clear_fill_models=True,
        clear_fill_static_base=True,
        clear_raster_caches=True,
        clear_pob_caches=True,
        clear_fmp_cache=True,
        trim=True,
    )

    # Codex P44-H1: if repair_planes aborted on invalid/conflicting config,
    # stop IMMEDIATELY before any output-dependent cleanup, oracle, anchoring,
    # thermal reinforcement, or project writeback, and return non-zero exit code!
    _rp_anch_post = dict(get_last_unanchored_zone_anchor() or {})
    LAST_NET_CLEARANCES_BY_NAME = get_last_net_clearances_by_name()
    _rp_invalid_cfg = any(
        isinstance(_z, dict) and (
            bool(_z.get('error'))
            or str(_z.get('reason', '')).startswith(('invalid_config', 'anchor_exception', 'clearance_policy_error', 'routing_keepouts_error', 'keepout_parse_error', 'via_size_lookup_error', 'sizing_rule_resolution_error', 'rule_resolution_error', 'sense_graph_error'))
        )
        for _z in (_rp_anch_post.get('ungradable_zones') or ())
    )
    _rp_invalid_cfg = (
        _rp_invalid_cfg
        or bool(_rp_anch_post.get('post_commit_unstable'))
        or bool(_rp_anch_post.get('post_commit_mismatch'))
        or bool(_rp_anch_post.get('resync_required'))
    )
    if _rp_invalid_cfg:
        import json as _json_inv
        _inv_ug = list(_rp_anch_post.get('ungradable_zones') or ())
        _inv_sum = {
            "status": "invalid_config",
            "complete": False,
            "zones_complete": False,
            "successful": 0,
            "failed": len(net_names),
            "ungradable_zones": _inv_ug,
        }
        if _inv_ug:
            _inv_sum["unanchored_zones_ungradable"] = _inv_ug
        _inv_has_pc = False
        if _rp_anch_post.get('post_commit_unstable'):
            _inv_has_pc = True
            _inv_sum["resync_required"] = True
            _inv_sum["post_commit_unstable"] = _rp_anch_post.get('post_commit_unstable')
            print(f"{RED}ERROR: plane repair post-commit verification remained unstable; "
                  f"resynchronize before reusing output.{RESET}")
        elif _rp_anch_post.get('post_commit_mismatch'):
            _inv_has_pc = True
            _inv_sum["resync_required"] = True
            _inv_sum["post_commit_mismatch"] = _rp_anch_post.get('post_commit_mismatch')
            print(f"{RED}ERROR: plane repair detected post-commit output divergence; "
                  f"output may have been modified externally.{RESET}")
        if _rp_anch_post.get('preserved_backup'):
            _inv_sum["preserved_backup"] = _rp_anch_post.get('preserved_backup')
        if _rp_anch_post.get('displaced_paths'):
            _inv_sum["displaced_paths"] = list(_rp_anch_post.get('displaced_paths'))
        if _rp_anch_post.get('residual_recovery_paths'):
            _inv_sum["residual_recovery_paths"] = list(_rp_anch_post.get('residual_recovery_paths'))
        if _rp_anch_post.get('residual_quarantine_dirs'):
            _inv_sum["residual_quarantine_dirs"] = list(_rp_anch_post.get('residual_quarantine_dirs'))
        if _rp_anch_post.get('restored_original'):
            _inv_sum["restored_original"] = True
        _inv_pw = list(dict.fromkeys(
            list(_rp_anch_post.get('publish_warnings') or ())
            + list(_rp_anch_post.get('cleanup_warnings') or ())
            + list(get_last_publish_cleanup_warnings())
        ))
        if _inv_pw:
            _inv_sum["publish_warnings"] = _inv_pw
        if not _inv_has_pc:
            print(f"{RED}ERROR: plane repair aborted due to invalid or conflicting "
                  f"project/DRU configuration; output untouched.{RESET}")
        print("JSON_SUMMARY: " + _json_inv.dumps(_inv_sum, allow_nan=False))
        from fab_tiers import finish_design_rules as _fin_dr_inv
        _fin_dr_inv(args, 2)
        return 2

    # Dead-end sweep + gap-snap on the repaired plane copper (issue #84), gated
    # against connectivity + pours so it never breaks a net.
    if not args.dry_run:
        from pcb_modification import clean_plane_copper
        _snapped, _removed = clean_plane_copper(args.output_file, net_names,
                                                args.clearance, args.grid_step,
                                                track_width=args.track_width)
        if _snapped or _removed:
            print(f"Plane cleanup: closed {_snapped} stub gap(s), trimmed {_removed} dead-end segment(s)")
        # Castellated landings (run-6 fix 1.7): reconnect/tap copper that
        # landed in a castellated pad's edge-clearance zone is pulled back to
        # the pad's inner reach.
        try:
            from fix_kicad_drc_settings import effective_board_edge_clearance
            from pcb_modification import retract_castellated_landings
            _edge = effective_board_edge_clearance(
                args.input_file, args.board_edge_clearance if _edge_given else 0.0)
            if _edge > 0:
                retract_castellated_landings(args.output_file, _edge)
        except Exception as e:
            print(f"  (skipped castellated-landing retract: {e})")

    _rel_rp_main(
        clear_templates=True,
        clear_prox_caches=True,
        clear_fill_models=True,
        clear_fill_static_base=True,
        clear_raster_caches=True,
        clear_pob_caches=True,
        clear_fmp_cache=True,
        trim=True,
    )

    # KiCad-oracle recheck (#217): our fill model over-credits, so gaps
    # KiCad's REAL fill produces can survive every model-based pass (castor
    # +3.3VA bare island, lumenpnp U5 pocket). Ask kicad-cli for the exact
    # missing links on the processed nets and route precisely those.
    _orc = None
    if (not args.dry_run and not args.no_kicad_recheck and args.output_file and not any(isinstance(_z, dict) and _z.get('reason') == 'invalid_config' for _z in ((_rp_anch_post or {}).get('ungradable_zones') or ()))):
        from kicad_oracle import oracle_reconnect
        from routing_config import GridRouteConfig
        # #338: the oracle pass runs on OUTPUT_FILE, whose sibling .kicad_pro
        # is written only below (fix_project_for_output) -- so oracle_reconnect's
        # own project read finds nothing mid-chain. Resolve the board edge rule
        # from the ORIGINAL input's project here -- or the flag, when it was
        # GIVEN (#1290): omitted, args.board_edge_clearance is the plane-zone
        # inset default, not an enforced routing floor.
        try:
            from fix_kicad_drc_settings import effective_board_edge_clearance
            # #441: the oracle must validate at the fab-floor-pinned edge, not the
            # board's raw (possibly sub-fab / 0) rule, so it agrees with the router
            # and grader. cli=0 -> read project rule, floor at fab edge minimum.
            _oracle_edge = effective_board_edge_clearance(
                args.input_file, args.board_edge_clearance if _edge_given else 0.0)
        except Exception:
            _oracle_edge = 0.0
        # #581/#1290: the oracle's welds keep vias off same-net pads like the
        # engine's own copper (the flag, else the persisted record).
        if args.same_net_pad_clearance is not None:
            _oracle_snpc = args.same_net_pad_clearance
        else:
            from protected_nets import read_snpc_for_pcb_data
            _oracle_snpc = read_snpc_for_pcb_data(None, args.input_file)
        # LAYERS matter here even though the oracle routes on the board's own
        # copper_layers (audit finding): install_layer_clearances is called
        # with pcb_data=None just below, so kicad_dru falls back to
        # `list(config.layers)` -- the DEFAULT 2-layer stack. On any 4+ layer
        # board that silently (a) reads the #498 .kicad_dru map for F.Cu/B.Cu
        # ONLY, so an `(layer inner)` clearance rule is never installed and
        # this leg's welds can violate the board's own rules on inner layers,
        # and (b) computes the fab floor as fab_floors(2)=0.127 instead of
        # fab_floors(4)=0.1, refusing welds the fab can actually make.
        # With --layers omitted the engine routed every copper layer, and the
        # --layer-costs are aligned to that list (#1185): the 2-layer default
        # here would pair a 4-layer cost list with F.Cu/B.Cu only.
        _olayers = list(args.layers) if getattr(args, 'layers', None) else None
        if not _olayers:
            try:
                from kicad_parser import extract_layers, read_board_text
                _olayers = list(extract_layers(read_board_text(
                    args.input_file, quiet=True)).copper_layers or [])
            except Exception:                                   # noqa: BLE001
                _olayers = None
        _ocfg = GridRouteConfig(
            clearance=args.clearance, track_width=args.track_width,
            via_size=args.via_size, via_drill=args.via_drill,
            grid_step=args.grid_step,
            layers=_olayers or ['F.Cu', 'B.Cu'],
            # #658: without these the weld router here ran at UNIFORM layer
            # economics while the rest of the run priced them, and the
            # forbidden-layer guards inside oracle_reconnect were inert.
            layer_costs=(list(args.layer_costs)
                         if getattr(args, 'layer_costs', None) else []),
            board_edge_clearance=_oracle_edge,
            same_net_pad_clearance=(_oracle_snpc if _oracle_snpc > 0 else -1.0))
        from kicad_dru import install_layer_clearances
        install_layer_clearances(_ocfg, None, args.input_file, None)  # #498
        # #1137: the class map the engine run resolved, by NAME.
        _orc = oracle_reconnect(args.output_file, net_names, _ocfg,
                                track_via_clearance=args.track_via_clearance,
                                hole_to_hole_clearance=args.hole_to_hole_clearance,
                                verbose=args.verbose,
                                project_from=args.input_file,
                                net_clearances_by_name=LAST_NET_CLEARANCES_BY_NAME)
        try:
            from kicad_oracle import serialize_oracle_summary as _ser_orc
            print('JSON_ORACLE: ' + _ser_orc(_orc))
        except Exception as _j_err:
            import json as _json_fb
            print(f"  WARNING: failed to serialize JSON_ORACLE summary: {type(_j_err).__name__}: {_j_err}")
            print('JSON_ORACLE: ' + _json_fb.dumps({
                'available': bool(_orc.get('available')) if isinstance(_orc, dict) else False,
                'reason': 'serialize_error',
                'why': f"{type(_j_err).__name__}: {_j_err}",
            }, allow_nan=False))
        if not _orc.get('available'):
            # Was hardcoded to "kicad-cli not found", which was the cause for
            # only one of the ways to get here (#713 item 3). The oracle now
            # says which, so print what it said.
            print(f"NOTE: {_orc.get('why', 'the oracle could not run')} -- "
                  f"the oracle reconnect pass did not run; output may differ "
                  f"from machines where it can (replay-determinism caveat).")

    # Wave 86 (GitHub #59): verify/anchor any remaining unanchored mode-0 poured
    # zones on processed (net, plane_layer) scope after clean_plane_copper +
    # oracle_reconnect so no pruning pass can strip the anchor -> 0 isolated_copper.
    _anch_cli_res = None
    if not args.dry_run and args.output_file and os.path.isfile(args.output_file) and not any(isinstance(_z, dict) and _z.get('reason') == 'invalid_config' for _z in ((_rp_anch_post or {}).get('ungradable_zones') or ())):
        try:
            from plane_region_connector import anchor_unanchored_plane_zones_file as _anch_uz_file
            _az_scope_cli = {}
            for _az_n, _az_l in zip(net_names, plane_layers):
                _az_scope_cli.setdefault(_az_n, set()).add(_az_l)
            try:
                from fix_kicad_drc_settings import effective_board_edge_clearance as _az_eff_edge
                _az_edge = _az_eff_edge(
                    args.input_file, args.board_edge_clearance if _edge_given else 0.0
                )
            except Exception:
                _az_edge = float(args.board_edge_clearance or 0.0)
            if args.same_net_pad_clearance is not None:
                _az_snpc = args.same_net_pad_clearance
            else:
                from protected_nets import read_snpc_for_pcb_data as _az_read_snpc
                _az_snpc = _az_read_snpc(None, args.input_file)
            _az_strict = bool(
                getattr(args, 'strict_sizes', False)
                or (getattr(args, 'min_track_width', 0.0) >= getattr(args, 'track_width', 0.0) - 1e-6)
            )
            _anch_cli = _anch_uz_file(
                args.output_file,
                net_names=net_names,
                scoped_net_layers=_az_scope_cli,
                clearance=args.clearance,
                track_width=args.track_width,
                min_track_width=args.min_track_width,
                via_size=args.via_size,
                via_drill=args.via_drill,
                net_clearances_by_name=LAST_NET_CLEARANCES_BY_NAME,
                layer_costs=(list(args.layer_costs) if getattr(args, 'layer_costs', None) else None),
                routing_layers=(list(args.layers) if getattr(args, 'layers', None) else None),
                power_nets=(list(args.power_nets) if getattr(args, 'power_nets', None) else None),
                power_nets_widths=(list(args.power_nets_widths) if getattr(args, 'power_nets_widths', None) else None),
                hole_clearance=_in_st_hc,
                hole_to_hole_clearance=args.hole_to_hole_clearance,
                board_edge_clearance=_az_edge,
                same_net_pad_clearance=(_az_snpc if _az_snpc > 0 else -1.0),
                strict_sizes=_az_strict,
                project_from=args.input_file,
                preserve_board_mins=bool(getattr(args, 'no_fix_drc_settings', False)),
            )
            _anch_cli_res = {
                'anchored_zones': list(_anch_cli.get('anchored_zones') or ()),
                'unresolved_zones': list(_anch_cli.get('unresolved_zones') or ()),
                'ungradable_zones': list(_anch_cli.get('ungradable_zones') or ()),
            }
            if _anch_cli.get('post_commit_unstable'):
                _anch_cli_res['post_commit_unstable'] = _anch_cli.get('post_commit_unstable')
                _anch_cli_res['resync_required'] = True
            if _anch_cli.get('post_commit_mismatch'):
                _anch_cli_res['post_commit_mismatch'] = _anch_cli.get('post_commit_mismatch')
                _anch_cli_res['resync_required'] = True
            if _anch_cli.get('preserved_backup'):
                _anch_cli_res['preserved_backup'] = _anch_cli.get('preserved_backup')
            if _anch_cli.get('displaced_paths'):
                _anch_cli_res['displaced_paths'] = list(_anch_cli.get('displaced_paths') or ())
            if _anch_cli.get('residual_recovery_paths'):
                _anch_cli_res['residual_recovery_paths'] = list(_anch_cli.get('residual_recovery_paths') or ())
            if _anch_cli.get('residual_quarantine_dirs'):
                _anch_cli_res['residual_quarantine_dirs'] = list(_anch_cli.get('residual_quarantine_dirs') or ())
            if _anch_cli.get('restored_original'):
                _anch_cli_res['restored_original'] = True
            if _anch_cli.get('publish_warnings'):
                _anch_cli_res['publish_warnings'] = list(_anch_cli.get('publish_warnings') or ())
            if _anch_cli['anchored_zones']:
                _az_lbls = ', '.join(
                    f"{_r['net']}/{_r['layer']}({_r['mode']})"
                    for _r in _anch_cli['anchored_zones'][:8]
                )
                print(f"  Anchored {len(_anch_cli['anchored_zones'])} unanchored plane zone(s): {_az_lbls}")
            if _anch_cli.get('unresolved_zones') or _anch_cli.get('ungradable_zones'):
                print(f"  WARNING: {len(_anch_cli.get('unresolved_zones') or ())} unanchored zone(s) unresolved, "
                      f"{len(_anch_cli.get('ungradable_zones') or ())} ungradable")
        except Exception as _az_ce:
            _anch_cli_res = {
                'anchored_zones': [],
                'unresolved_zones': [],
                'ungradable_zones': [{'error': f'{type(_az_ce).__name__}: {_az_ce}'}],
            }
            print(f"  (unanchored plane zone anchoring skipped: {type(_az_ce).__name__}: {_az_ce})")

    # Codex P61-H5 & P62-H3: fatal gate immediately after final standalone anchoring pass!
    # Abort BEFORE thermal reinforcement, via-protection, or project writeback if
    # final anchoring failed closed (`invalid_config`, raised an exception `'error'`,
    # hit a fatal policy/keepout/sizing error, or the output PCB vanished).
    _FATAL_ANCH_PREFIXES = (
        'invalid_config', 'anchor_exception', 'clearance_policy_error',
        'routing_keepouts_error', 'keepout_parse_error',
        'via_size_lookup_error', 'sizing_rule_resolution_error',
        'rule_resolution_error', 'sense_graph_error',
    )
    _post_anch_invalid = (
        isinstance(_anch_cli_res, dict)
        and (
            bool(_anch_cli_res.get('post_commit_unstable'))
            or bool(_anch_cli_res.get('post_commit_mismatch'))
            or any(
                isinstance(_z, dict) and (
                    bool(_z.get('error'))
                    or str(_z.get('reason') or '').startswith(_FATAL_ANCH_PREFIXES)
                )
                for _z in (_anch_cli_res.get('ungradable_zones') or ())
            )
        )
    )
    _post_anch_missing = bool(not args.dry_run and args.output_file and not os.path.isfile(args.output_file))
    _post_anch_fatal = _post_anch_invalid or _post_anch_missing
    if _post_anch_fatal:
        import json as _json_paf
        _paf_ug = list((_anch_cli_res or {}).get('ungradable_zones') or ())
        _paf_has_inv_cfg = (
            bool((_anch_cli_res or {}).get('post_commit_unstable'))
            or any(isinstance(_z, dict) and _z.get('reason') == 'invalid_config' for _z in _paf_ug)
        )
        if _post_anch_missing and not _post_anch_invalid:
            _paf_status = "output_missing"
        elif _paf_has_inv_cfg:
            _paf_status = "invalid_config"
        else:
            _paf_status = "ungraded"
        _paf_sum = {
            "status": _paf_status,
            "complete": False,
            "zones_complete": False,
            "successful": 0,
            "failed": len(net_names),
            "ungradable_zones": _paf_ug,
        }
        if _paf_ug:
            _paf_sum["unanchored_zones_ungradable"] = _paf_ug
        if isinstance(_anch_cli_res, dict) and _anch_cli_res.get('post_commit_unstable'):
            _paf_sum["post_commit_unstable"] = _anch_cli_res.get('post_commit_unstable')
            _paf_sum["resync_required"] = True
        if isinstance(_anch_cli_res, dict) and _anch_cli_res.get('post_commit_mismatch'):
            _paf_sum["post_commit_mismatch"] = _anch_cli_res.get('post_commit_mismatch')
            _paf_sum["resync_required"] = True
        if isinstance(_anch_cli_res, dict):
            if _anch_cli_res.get('preserved_backup'):
                _paf_sum["preserved_backup"] = _anch_cli_res['preserved_backup']
            if _anch_cli_res.get('displaced_paths'):
                _paf_sum["displaced_paths"] = list(_anch_cli_res['displaced_paths'])
            if _anch_cli_res.get('residual_recovery_paths'):
                _paf_sum["residual_recovery_paths"] = list(_anch_cli_res['residual_recovery_paths'])
            if _anch_cli_res.get('residual_quarantine_dirs'):
                _paf_sum["residual_quarantine_dirs"] = list(_anch_cli_res['residual_quarantine_dirs'])
            if _anch_cli_res.get('restored_original'):
                _paf_sum["restored_original"] = True
            if _anch_cli_res.get('publish_warnings'):
                _paf_sum["publish_warnings"] = list(_anch_cli_res['publish_warnings'])
        _paf_prov = list((_rp_anch_post or {}).get('anchored_zones') or ())
        if _paf_prov:
            _paf_sum["unanchored_zones_provisional"] = _paf_prov
        if _post_anch_missing:
            print(f"{RED}ERROR: plane repair output PCB is missing after anchoring stage: {args.output_file}{RESET}")
        else:
            print(f"{RED}ERROR: final unanchored-zone anchoring aborted due to invalid/conflicting "
                  f"project/DRU configuration or publication divergence.{RESET}")
        print("JSON_SUMMARY: " + _json_paf.dumps(_paf_sum, allow_nan=False))
        from fab_tiers import finish_design_rules as _fin_dr_paf
        _fin_dr_paf(args, 2)
        return 2

    # GitHub #51: reinforce any remaining 1-spoke inner-layer starved_thermal
    # PTH pads on processed plane nets (e.g. J_SS2.8 on In1.Cu) with a short
    # DRC-verified direct-connect plane-layer track into the connected pour.
    # Runs after clean_plane_copper + oracle_reconnect so no pruning pass can
    # strip the reinforcement and the final audit/DRC sees 0 starved thermals.
    if not args.dry_run and args.output_file and os.path.isfile(args.output_file):
        try:
            from plane_fragility import reinforce_starved_thermals_file as _rf_st_file
            try:
                from fix_kicad_drc_settings import effective_board_edge_clearance as _rf_eff_edge
                _rf_edge = _rf_eff_edge(
                    args.input_file, args.board_edge_clearance if _edge_given else 0.0
                )
            except Exception:
                _rf_edge = float(args.board_edge_clearance or 0.0)
            _rf_strict = bool(
                getattr(args, 'strict_sizes', False)
                or (getattr(args, 'min_track_width', 0.0) >= getattr(args, 'track_width', 0.0) - 1e-6)
            )
            _rf_added_cli = _rf_st_file(
                args.output_file,
                net_names=net_names,
                clearance=args.clearance,
                track_width=args.track_width,
                min_track_width=args.min_track_width,
                net_clearances_by_name=LAST_NET_CLEARANCES_BY_NAME,
                hole_clearance=_in_st_hc,
                strict_sizes=_rf_strict,
                board_edge_clearance=_rf_edge,
                project_from=args.input_file,
            )
            if _rf_added_cli:
                _rf_lbls = ', '.join(
                    f"{_r['ref']}.{_r['pad']} ({_r['net']}/{_r['layer']})"
                    for _r in _rf_added_cli[:8]
                )
                print(f"  Reinforced {len(_rf_added_cli)} starved thermal pad(s): {_rf_lbls}")
        except Exception as _rf_ce:
            print(f"  (starved-thermal reinforcement skipped: {type(_rf_ce).__name__}: {_rf_ce})")

    # #962: declare Type VII on every via this run put in a pad or a paste
    # opening -- AFTER the oracle reconnect above, which lays vias of its own,
    # so the record describes the board that ships. GUI twin: the planes tab's
    # engine call stamps its dicts inside repair (route_planes/plane_io), and
    # gui_utils.run_kicad_oracle_on_live_board stamps the oracle's vias with
    # the same fab_notes.via_protection_stamps.
    if not args.dry_run and args.output_file and os.path.isfile(args.output_file):
        try:
            from kicad_parser import parse_kicad_pcb as _parse962
            from fab_notes import via_snapshot, ship_via_protection_file
            if _in_via_snap962 is not None:
                _snap962 = _in_via_snap962
            elif _in_via_snap962_failed and _same_in_out:
                raise RuntimeError("pre-repair input via snapshot unavailable under --overwrite")
            else:
                _in962 = _parse962(args.input_file)
                _snap962 = via_snapshot(_in962.vias, _in962)  # #1171
                del _in962
            _rec962 = ship_via_protection_file(
                args.output_file, _snap962,
                'repair_planes')
            if _rec962 and _rec962.get('count'):
                import json as _json962
                print('VIA_IN_PAD_JSON: ' + _json962.dumps(_rec962))
        except Exception as _e962:                              # noqa: BLE001
            print(f"  (via protection stamp skipped: {type(_e962).__name__}: {_e962})")

    # Make the output project's DRC design rules consistent with the floors we
    # just routed to (issue #160), mirroring route_planes.py, so a manual DRC in
    # KiCad flags only genuine problems instead of stock-default noise.
    if not args.no_fix_drc_settings and not args.dry_run \
            and args.output_file and os.path.isfile(args.output_file):
        try:
            import clearance_ledger
            eff_clearance = clearance_ledger.effective(args.clearance)
            if eff_clearance < args.clearance:
                print(f"  Min clearance used: {eff_clearance:.4g} mm "
                      f"(below nominal {args.clearance:.4g}; fine-pitch taps) - "
                      f"grading at this floor")
            from fix_kicad_drc_settings import (fix_project_for_output, drc_fix_kwargs,
                                                read_project_edge_clearance)
            # #338: record the PROJECT's edge rule, not the plane-zone inset
            # (see route_planes.py -- openstint 0.3-design/0.5-recorded).
            fix_project_for_output(
                args.output_file, input_pcb=args.input_file,
                clearance=eff_clearance, hole_to_hole=args.hole_to_hole_clearance,
                edge_clearance=read_project_edge_clearance(args.input_file),
                track_width=args.track_width,
                via_diameter=args.via_size, via_drill=args.via_drill,
                **drc_fix_kwargs(args))
        except Exception as e:
            print(f"  (skipped DRC-settings fix: {e})")

    # Machine-readable summary (mirrors route.py/route_diff.py) so an orchestrator
    # and the next pipeline step can read the clearance this step actually used.
    import json as _json, clearance_ledger as _cl
    _routes, _regions = (_rdp_result if isinstance(_rdp_result, tuple)
                         and len(_rdp_result) >= 2 else (0, 0))
    if isinstance(_anch_cli_res, dict) and _anch_cli_res.get('anchored_zones'):
        _eng_ak = {
            (_it.get('net'), _it.get('layer'), _it.get('zone_uuid'))
            for _it in ((_rp_anch_post or {}).get('anchored_zones') or ())
        }
        _new_cli_cnt = sum(
            1 for _it in _anch_cli_res['anchored_zones']
            if (_it.get('net'), _it.get('layer'), _it.get('zone_uuid')) not in _eng_ak
        )
        _routes += _new_cli_cnt
    # Informational only: the zone nets this step actually processed (never
    # args.power_nets -- those are track-width hints, not planes; #479).
    _plane_nets = sorted(set(net_names))
    _summary = {
        "total_routes": _routes,
        "total_regions": _regions,
        "min_clearance_used": _cl.effective(args.clearance),
        "plane_nets": _plane_nets,
    }
    if isinstance(_orc, dict) and _orc.get("kicad_drc_unconnected") is not None:
        _summary["kicad_drc_unconnected"] = int(_orc["kicad_drc_unconnected"])
        _summary["kicad_drc_unconnected_by_net"] = dict(
            _orc.get("kicad_drc_unconnected_by_net") or {})
    if LAST_RIPPED_RECONNECT is not None:
        _summary["ripped_reconnect"] = LAST_RIPPED_RECONNECT
    if LAST_FORCED_VIA_REMOVED:
        _summary["forced_via_removed"] = list(LAST_FORCED_VIA_REMOVED)
    if LAST_RIPPED_CUSTODY is not None:
        _summary["ripped_custody"] = LAST_RIPPED_CUSTODY
    # A10: nets this step ripped and could neither reconnect nor restore. They
    # ship OPEN, so they belong in the summary by name and in the exit code.
    _summary["ripped_still_open"] = list(LAST_RIPPED_STILL_OPEN)
    _az_merged_anchored = []
    _az_seen_keys = set()
    for _az_src in (_rp_anch_post, _anch_cli_res):
        if isinstance(_az_src, dict):
            for _az_item in (_az_src.get('anchored_zones') or ()):
                _ak = (_az_item.get('net'), _az_item.get('layer'), _az_item.get('zone_uuid'))
                if _ak not in _az_seen_keys:
                    _az_seen_keys.add(_ak)
                    _az_merged_anchored.append(_az_item)
    _az_final = _anch_cli_res if isinstance(_anch_cli_res, dict) else _rp_anch_post
    _az_fail_keys = set()
    _az_global_ungradable = False
    if isinstance(_az_final, dict):
        for _fk_list in (_az_final.get('unresolved_zones') or (), _az_final.get('ungradable_zones') or ()):
            for _fi in _fk_list:
                if isinstance(_fi, dict) and 'zone_uuid' in _fi:
                    _az_fail_keys.add((_fi.get('net'), _fi.get('layer'), _fi.get('zone_uuid')))
        for _fi in (_az_final.get('ungradable_zones') or ()):
            if isinstance(_fi, dict) and not _fi.get('zone_uuid'):
                _az_global_ungradable = True
        if _az_final.get('unresolved_zones'):
            _summary["unanchored_zones_unresolved"] = list(_az_final['unresolved_zones'])
        if _az_final.get('ungradable_zones'):
            _summary["unanchored_zones_ungradable"] = list(_az_final['ungradable_zones'])
    if _az_fail_keys:
        _az_merged_anchored = [
            _it for _it in _az_merged_anchored
            if (_it.get('net'), _it.get('layer'), _it.get('zone_uuid')) not in _az_fail_keys
        ]
    if _az_global_ungradable:
        # Codex P6-L1: global final-grading failure leaves engine-stage anchors unconfirmed.
        if _az_merged_anchored:
            _summary["unanchored_zones_provisional"] = _az_merged_anchored
    elif _az_merged_anchored:
        _summary["unanchored_zones_anchored"] = _az_merged_anchored
    # Codex P72-M2: surface preserved_backup, displaced_paths, restored_original, and
    # publish_warnings from BOTH initial repair AND final anchoring in normal CLI summary!
    _rec_pb = []
    _rec_dp = []
    _rec_rr = []
    _rec_rq = []
    _rec_pw = []
    _rec_ro = False
    for _rsrc in (_rp_anch_post, _anch_cli_res):
        if not isinstance(_rsrc, dict):
            continue
        if _rsrc.get('preserved_backup') and _rsrc['preserved_backup'] not in _rec_pb:
            _rec_pb.append(_rsrc['preserved_backup'])
        for _dp in (_rsrc.get('displaced_paths') or ()):
            if _dp not in _rec_dp:
                _rec_dp.append(_dp)
        for _rr in (_rsrc.get('residual_recovery_paths') or ()):
            if _rr not in _rec_rr:
                _rec_rr.append(_rr)
        for _rq in (_rsrc.get('residual_quarantine_dirs') or ()):
            if _rq not in _rec_rq:
                _rec_rq.append(_rq)
        for _pw in (_rsrc.get('publish_warnings') or ()):
            if _pw not in _rec_pw:
                _rec_pw.append(_pw)
        if _rsrc.get('restored_original'):
            _rec_ro = True
    for _pw in get_last_publish_cleanup_warnings():
        if _pw and _pw not in _rec_pw:
            _rec_pw.append(_pw)
    if _rec_pb:
        _summary["preserved_backup"] = _rec_pb[-1]
        if len(_rec_pb) > 1:
            _summary["preserved_backups"] = _rec_pb
    if _rec_dp:
        _summary["displaced_paths"] = _rec_dp
    if _rec_rr:
        _summary["residual_recovery_paths"] = _rec_rr
    if _rec_rq:
        _summary["residual_quarantine_dirs"] = _rec_rq
    if _rec_ro:
        _summary["restored_original"] = True
    if _rec_pw:
        _summary["publish_warnings"] = _rec_pw
    # What this run leaves unconnected, graded on the board it wrote, after
    # the oracle reconnect above (the last pass that lays copper). Without it
    # the summary said `status: ok` over open plane pads. A shortfall is
    # `status: incomplete-pads` (route_planes' word for the same thing) with
    # route.py's failure keys; the exit code stays 0, as route.py's and
    # route_planes' do for a routing shortfall -- 4 is reserved for rip
    # casualties, damage this run DID.
    _open = []
    if not args.dry_run and args.output_file and not os.path.isfile(args.output_file):
        _summary["status"] = "output_missing"
        _summary["complete"] = False
    if not args.dry_run and args.output_file and os.path.isfile(args.output_file):
        try:
            _graded = grade_plane_completion(args.output_file, net_names)
            _summary.update(_graded)
            _open = _graded['unconnected_pads']
            if _open or _graded['failed']:
                _summary["status"] = "incomplete-pads"
        except Exception as _ge:                                # noqa: BLE001
            _summary["status"] = "ungraded"
            _summary["completion_error"] = f"{type(_ge).__name__}: {_ge}"
        if _summary.get("unanchored_zones_ungradable"):
            _summary["zones_complete"] = False
            if "status" not in _summary:
                _summary["status"] = "ungraded"
        elif _summary.get("unanchored_zones_unresolved"):
            _summary["zones_complete"] = False
            if "status" not in _summary:
                _summary["status"] = "incomplete-zones"
        # #1279: every declared sense branch, on the board this step wrote.
        try:
            _sense = sense_branches_shipped(args.input_file, args.output_file)
            if _sense:
                _summary["sense_branches"] = _sense
        except Exception as _se:                                # noqa: BLE001
            print(f"  (sense-branch summary skipped: {type(_se).__name__}: {_se})")
        # GitHub #39: audit inner-layer thermal-relieved PTH pads for starved
        # thermal spokes on the written board vs pre-repair baseline.
        _out_pcb_post = None
        try:
            from plane_fragility import (
                audit_starved_thermals as _audit_st,
                diff_starved_thermal_findings as _diff_st,
                format_starved_thermal_finding as _fmt_st,
            )
            _out_pcb_post = parse_kicad_pcb(args.output_file)
            _rp_st_nc = None
            _rp_st_hc = _in_st_hc
            if _in_pcb_pre is not None:
                from plane_fragility import (
                    _remap_net_clearances_by_name as _remap_nc_rp,
                    _resolve_audit_clearances as _rac_rp,
                )
                _rp_in_nc, _rp_st_hc = _rac_rp(_in_pcb_pre)
                _rp_st_nc = _remap_nc_rp(_in_pcb_pre, _out_pcb_post, _rp_in_nc)
            elif _in_st_nc_by_name is not None:
                _out_nets_st = getattr(_out_pcb_post, 'nets', None) or {}
                _rp_st_nc = {
                    _dnid: _in_st_nc_by_name[_dnm]
                    for _dnid, _dnobj in _out_nets_st.items()
                    for _dnm in (getattr(_dnobj, 'name', None),)
                    if _dnm and _dnm in _in_st_nc_by_name
                }
            _out_st = _audit_st(
                _out_pcb_post, net_clearances=_rp_st_nc, hole_clearance=_rp_st_hc
            )
            if _in_st_map is None:
                if _in_st_failed and _same_in_out:
                    _new_st = []
                else:
                    _in_st_pcb = _in_pcb_pre if _in_pcb_pre is not None else parse_kicad_pcb(args.input_file)
                    _in_st_map = {
                        (d["layer"], d["ref"], d["pad"], d["net"], d["x"], d["y"]): d
                        for d in _audit_st(_in_st_pcb)
                    }
                    _new_st = _diff_st(_in_st_map, _out_st)
            else:
                _new_st = _diff_st(_in_st_map, _out_st)
            if _out_st:
                _summary["starved_thermals"] = _out_st
            if _new_st:
                _summary["new_starved_thermals"] = _new_st
                _drc_st = [d for d in _new_st if d.get("kicad_drc_expected", True)]
                _det_st = [d for d in _new_st if not d.get("kicad_drc_expected", True)]
                if _drc_st:
                    _names_drc = ", ".join(_fmt_st(d) for d in _drc_st[:8])
                    print(f"{YELLOW}WARNING: plane repair left {len(_drc_st)} new "
                          f"starved-thermal DRC risk(s): {_names_drc}{RESET}")
                if _det_st:
                    _names_det = ", ".join(_fmt_st(d) for d in _det_st[:8])
                    print(f"{YELLOW}WARNING: plane repair detached {len(_det_st)} inner-layer "
                          f"thermal pad(s) from pour: {_names_det}{RESET}")
        except Exception as _ste:                               # noqa: BLE001
            print(f"  (starved-thermal audit skipped: {type(_ste).__name__}: {_ste})")
    # `complete` keeps its route_summary meaning: the run FINISHED (it is never
    # a partial tally -- the CLI has no cancel source, so it finished or
    # raised). Whether the plane pads are connected is `status` and the
    # failure keys above.
    _summary.setdefault("complete", True)
    _summary.setdefault("status", "ok")
    try:                       # #653: env knobs into the machine-readable
        import env_knobs as _ek653   # summary, so a harness can detect a
        _summary['env_knobs'] = _ek653.active_env_knobs()   # dirty baseline
    except Exception:          # without re-reading logs
        pass
    # Found reviewing #1282: a --power-nets net's taps and straps are drawn at
    # the call's width, and the tap router ledgers each one per ATTEMPT (a
    # `plane tap` row for a tap the oracle then rejected still failed
    # --strict-sizes). route.py replaces such rows from the copper it ships
    # (#1033); this standalone CLI now does the same for the copper IT laid:
    # one `power copper shipped under width` row per power net whose new
    # copper on the written board is narrower than its width.
    if (not args.dry_run and args.power_nets and args.power_nets_widths
            and os.path.isfile(args.output_file)):
        try:
            from kicad_parser import parse_kicad_pcb as _pk1282
            from routing_common import (new_copper_width_shortfall,
                                        segment_identity)
            from fab_tiers import replace_track_rows
            _out1282 = _out_pcb_post if '_out_pcb_post' in locals() and _out_pcb_post is not None else _pk1282(args.output_file)
            _outn1282 = {_n: _nn.name for _n, _nn in _out1282.nets.items()}
            if _in_pw1282 is not None:
                _req1282, _ids1282, _orig_keys1282 = _in_pw1282
            elif _in_pw1282_failed and _same_in_out:
                raise RuntimeError("pre-repair power-width snapshot unavailable under --overwrite")
            else:
                _in1282 = _in_pcb_pre if _in_pcb_pre is not None else _pk1282(args.input_file)
                _req1282 = {_nm: max(_w, args.track_width or 0.0)
                            for _nm, _w in zip(args.power_nets,
                                               args.power_nets_widths)}
                _inn1282 = {_n: _nn.name for _n, _nn in _in1282.nets.items()}
                # the ledger keys on the engine's net ids: its parse of the input
                _ids1282 = {_nm: _n for _n, _nm in _inn1282.items()
                            if _nm in _req1282}
                _orig_keys1282 = {segment_identity(_s, _inn1282[_s.net_id])
                                  for _s in _in1282.segments if _s.net_id in _inn1282}
            _short1282 = new_copper_width_shortfall(
                _out1282.segments, lambda _n: _outn1282.get(_n, f"Net {_n}"),
                _orig_keys1282,
                lambda _nm, _ly: _req1282.get(_nm))
            replace_track_rows(
                set(_ids1282.values()),
                [(_ids1282[_nm], _nm, _r['requested_mm'], _r['min_mm'],
                  _r['under_mm'])
                 for _nm, _r in _short1282.items() if _nm in _ids1282],
                'power copper shipped under width')
        except Exception as _pwe1282:                           # noqa: BLE001
            print(f"  (power-width disclosure skipped: {_pwe1282})")
    # #857: what this run delivered below a requested size (route.py's
    # key), when it delivered anything there.
    from fab_tiers import narrowed_summary, finish_design_rules
    _dr857 = narrowed_summary()
    if _dr857 is not None:
        _summary['design_rules'] = _dr857
    # Codex P62-M3: verify output PCB still exists BEFORE serializing JSON_SUMMARY
    # so JSON status/complete can NEVER contradict the non-zero missing-output exit!
    _out_missing_pre_js = bool(not args.dry_run and args.output_file and not os.path.isfile(args.output_file))
    if _out_missing_pre_js:
        _summary["status"] = "output_missing"
        _summary["complete"] = False
    print('JSON_SUMMARY: ' + json.dumps(_summary, sort_keys=True, default=str),
          flush=True)

    if _open or _summary.get("failed"):
        print(f"{RED}PLANE PADS LEFT UNCONNECTED ({len(_open)} pad(s) by internal fill model) "
              f"on the written board: {', '.join(_open[:20])}"
              f"{f' (+{len(_open) - 20} more)' if len(_open) > 20 else ''}"
              f"{RESET}")
        try:
            from fab_tiers import get_escalation_policy
            _pol = get_escalation_policy()[0]
        except Exception:                                       # noqa: BLE001
            _pol = None
        if _pol in ('board', 'off'):
            print(f"  --escalation {_pol} bounds the fine-pitch tap descent; "
                  f"--escalation fab lets it step down to the fab floor.")
    elif _summary.get("status") == "ungraded":
        print(f"{YELLOW}Plane completion NOT graded "
              f"({_summary.get('completion_error')}); verify with "
              f"check_connected.py before reading this run as clean.{RESET}")
    if _summary.get("kicad_drc_unconnected") is not None and (
            _summary["kicad_drc_unconnected"] > 0 or _open or _summary.get("failed")):
        _kd_tot = _summary["kicad_drc_unconnected"]
        _kd_map = _summary.get("kicad_drc_unconnected_by_net") or {}
        _kd_br = ", ".join(f"{k}: {v}" for k, v in _kd_map.items())
        _kd_s = f" ({_kd_br})" if _kd_br else ""
        print(f"  KiCad DRC plane unconnected items: {_kd_tot}{_kd_s}")

    if LAST_RIPPED_STILL_OPEN:
        print(f"{RED}RIP CASUALTIES SHIP OPEN ({len(LAST_RIPPED_STILL_OPEN)}): "
              f"{', '.join(LAST_RIPPED_STILL_OPEN)}{RESET}")
        print("  These nets were ripped to clear a plane corridor and are not "
              "connected on the written board. Reconnect them (the chain's "
              "reconnect step) or re-run without --rip-blocker-nets; do not "
              "read this run as clean.")
        finish_design_rules(args, 4)     # the line only: exit 4 outranks 3
        return 4
    _out_missing_final = bool(_out_missing_pre_js or (not args.dry_run and args.output_file and not os.path.isfile(args.output_file)))
    if _out_missing_final:
        print(f"{RED}ERROR: plane repair output PCB is missing at completion: {args.output_file}{RESET}")
        finish_design_rules(args, 2)
        return 2
    return finish_design_rules(args, 0)


# Naming (#562): this module's engine used to be called route_planes,
# colliding with route_planes.py (the pours-CREATION script) -- the GUI
# already imported it 'as repair_planes'. The old name stays as an alias
# for external callers; new code should import repair_planes. Defined BEFORE
# the __main__ block: run-8 made that block sys.exit(), which would otherwise
# never reach a trailing assignment.
route_planes = repair_planes


if __name__ == "__main__":
    from console_encoding import enable_utf8_console
    enable_utf8_console()  # cp1252-safe non-ASCII prints (issue #152)
    # CMD/EXIT self-echo (run-3 B1). Caveat, same as route.py's: an EXTERNAL
    # kill skips `atexit`, so the promised EXIT= line never arrives. This tool
    # has no self-budget to fall back on -- deliberately, since no result it
    # produces may depend on a wall clock -- so a harness that kills it owns
    # that gap. It is also the script whose exit code was hardest to tell from
    # the shell's, which is why the banner is here at all.
    import cli_banner
    cli_banner.install()
    # run-8: propagate main()'s verdict -- it returns 4 when plane repair
    # leaves rip casualties unconnected, which used to be one red line and
    # exit 0.
    sys.exit(main())

"""Bus corridor planning (#296 R9 / #424): plan ONE centerline per bus group.

The neighbor-attraction bus router has a structural flaw: the guide (middle)
member routes FIRST with no guidance, so the group's corridor is whatever the
guide's solo shortest path happened to be -- chosen with no knowledge that
N-1 siblings must fit beside it. When that corridor threads a one-track gap,
the siblings' attraction loses to real obstacle costs and the group scatters
(measured corpus-wide in #296: 2.57 vs 1.24 vias/member vs the human).

This module plans the corridor BEFORE any member routes, with capacity chosen
SOFTLY (no hard rejection): the group's representative net is probe-routed at
a ladder of inflated clearances -- extra clearance k*(track+clearance) is
"room for k sibling tracks on each side" -- and the winner minimizes

    score = probe_length_mm + (k_max - k) * room_mm * ROOM_WEIGHT

i.e. a corridor with room for the whole bus wins unless it costs too much
length. The winning probe's path (grid coords + layers) is then fed as the
attraction path to EVERY member, including the guide, so the whole group
packs into a corridor that was chosen with group knowledge. Probes commit
nothing; members still route individually with full rip-up, so everything
stays soft -- a member that genuinely cannot follow the corridor routes
around it exactly as before.

The inflation mechanism is the existing wide-power-net machinery: the probe
temporarily gives the representative a track width of track + 2k*(track+
clearance), so the router itself keeps k sibling-rooms of margin per side on
the SHARED obstacle map (track_margin) -- no per-rung map builds. The power
neck-down ladder is disabled for probes (power_tap_neckdown=False) so a wide
probe either routes at its full margin or fails the rung honestly. One probe
map is still built, excluding ALL bus members' stubs (the siblings will pack
into the corridor; their present stubs must not veto it).
"""

from dataclasses import replace

import env_knobs
from typing import Dict, List, Optional, Tuple

from bus_detection import BusGroup, get_bus_routing_order
from obstacle_map import build_base_obstacle_map

# A missing sibling-room costs this many mm of detour before the planner
# prefers the narrower corridor: k rungs below k_max is penalized like
# ROOM_WEIGHT * k * (track + clearance) millimetres of extra length.
ROOM_WEIGHT = 40.0
# Rung cap: k_max = min(ceil((N-1)/2), MAX_RUNG) sibling-rooms per side.
MAX_RUNG = 3
# Probe via-cost multiplier (#296 R9 phase C): the human routes a bus as a
# river on ONE layer; a centerline probed at normal via cost hops layers
# freely and then guides every member incoherently. Pricing vias up in the
# PROBE ONLY makes the planned corridor layer-coherent; members still pay
# normal via costs. Override with KICAD_BUS_CORRIDOR_VIA_MULT (1 = off).
CORRIDOR_VIA_COST_MULT = 4.0


def _sample_dense(path: List[Tuple[int, int, int]], step: int = 1
                  ) -> List[Tuple[int, int, int]]:
    """Densify a simplified (gx, gy, layer) waypoint path so the Rust
    attraction lookup sees a point every `step` grid cells (same contract as
    single_ended_loop's neighbor-path sampling)."""
    if len(path) < 2:
        return list(path)
    out: List[Tuple[int, int, int]] = []
    for (x1, y1, l1), (x2, y2, l2) in zip(path, path[1:]):
        dx, dy = x2 - x1, y2 - y1
        n = max(abs(dx), abs(dy))
        if n == 0:
            out.append((x1, y1, l1))
            continue
        for i in range(0, n, step):
            t = i / n
            out.append((int(round(x1 + dx * t)), int(round(y1 + dy * t)), l1))
    out.append(path[-1])
    return out


def plan_bus_corridors(pcb_data, config, bus_groups: List[BusGroup],
                       verbose: bool = False
                       ) -> Tuple[Dict[str, List[Tuple[int, int, int]]], List[str]]:
    """Plan a corridor centerline per bus group. Returns (corridors,
    demoted_group_names): corridors is {group.name: dense (gx, gy, layer)
    path}; demoted lists groups whose centerline needs more than the
    allowed layer changes even at the laminar probe price -- the caller
    must strip their bus treatment (members route as plain nets). Groups
    whose every probe rung fails are in neither (callers fall back to
    neighbor attraction)."""
    # Deferred import: single_ended_routing must not import this module.
    from single_ended_routing import (route_net_with_obstacles,
                                      uncommit_dropped_result)
    from net_queries import calculate_route_length

    corridors: Dict[str, List[Tuple[int, int, int]]] = {}
    demoted: List[str] = []
    if not bus_groups:
        return corridors, demoted

    all_member_ids = [nid for g in bus_groups for nid in g.net_ids]
    room_mm = config.track_width + config.clearance
    probe_map = build_base_obstacle_map(
        pcb_data, config, all_member_ids,
        net_clearances=config.net_clearances)

    print(f"\n=== Bus corridor planning: {len(bus_groups)} group(s), "
          f"room unit {room_mm:.3f}mm ===")
    for g in bus_groups:
        rep = get_bus_routing_order(g)[0]
        rep_name = pcb_data.nets[rep].name if rep in pcb_data.nets else str(rep)
        k_max = min(MAX_RUNG, max(1, (len(g.net_ids)) // 2))
        best = None      # (score, k, length, result)
        for k in range(k_max, -1, -1):
            # Probe via the wide-power mechanism: a track k sibling-rooms
            # wider per side keeps that much margin from every obstacle on
            # the shared map. Neck-down is disabled so the rung fails
            # honestly instead of silently degrading to rung 0.
            # LAMINAR probe: the corridor centerline is the reference every
            # member is attracted to -- if the probe itself wanders layers,
            # "same-layer attraction" chases a different layer every span
            # and no river can form (observed: SDC0's corridor spanned all
            # four layers at the old 4x). The probe pays a much stiffer
            # layer-change price than member routing, so the skeleton stays
            # on one layer unless a change is genuinely unavoidable.
            via_mult = env_knobs.BUS_CORRIDOR_PROBE_VIA_MULT
            cfg_k = replace(
                config, power_tap_neckdown=False,
                via_cost=int(round(config.via_cost * via_mult)),
                power_net_widths={**config.power_net_widths,
                                  rep: config.track_width + 2 * k * room_mm})
            result = route_net_with_obstacles(
                pcb_data, rep, cfg_k, probe_map,
                reverse_direction=(g.clique_endpoint == "target"))
            # A corridor probe commits nothing, so neither may the #189
            # unblock copper it committed to the live pcb_data (#803).
            uncommit_dropped_result(pcb_data, result)
            if not result or result.get('failed') or not result.get('path'):
                if verbose:
                    print(f"  {g.name}: rung {k} (+{k * room_mm:.2f}mm "
                          f"clearance) no route")
                continue
            length = calculate_route_length(
                result['new_segments'], result.get('new_vias', []), pcb_data)
            score = length + (k_max - k) * room_mm * ROOM_WEIGHT
            if verbose:
                print(f"  {g.name}: rung {k} routes, length {length:.1f}mm, "
                      f"score {score:.1f}")
            if best is None or score < best[0]:
                best = (score, k, length, result)
        if best is None:
            print(f"  {g.name}: no corridor at any rung -- falling back to "
                  f"neighbor attraction")
            continue
        _score, k, length, result = best
        # Demotion rule: a bus whose CENTERLINE still needs more than
        # KICAD_BUS_MAX_CORRIDOR_LAYER_CHANGES (default 1) layer changes at
        # the stiff probe price has no laminar lane to offer -- routing it
        # "as a bus" would just attract members to a wandering skeleton.
        # Such a group is DEMOTED: no corridor, and the caller strips its
        # bus treatment entirely (members route as plain nets).
        # Count MID-PATH layer changes only: a transition within ~3mm of
        # either endpoint is the river's on-ramp (the dogbone dive from a
        # surface stub into the lane and back out -- the human's exact PCM
        # topology), not wander. Only changes in the middle demote. The
        # path is simplified waypoints, so measure geometric distance.
        import math as _math
        _path = result['path']
        _cum = [0.0]
        for i in range(1, len(_path)):
            _cum.append(_cum[-1] + _math.hypot(
                _path[i][0] - _path[i - 1][0], _path[i][1] - _path[i - 1][1]))
        _total = _cum[-1] or 1.0
        _ramp = 3.0 / config.grid_step
        _changes = sum(
            1 for i in range(1, len(_path))
            if _path[i][2] != _path[i - 1][2]
            and _ramp < _cum[i] < _total - _ramp)
        _max_changes = env_knobs.BUS_MAX_CORRIDOR_LAYER_CHANGES
        if _changes > _max_changes:
            demoted.append(g.name)
            print(f"  {g.name}: corridor needs {_changes} layer change(s) "
                  f"(> {_max_changes}) even at the laminar probe price -- "
                  f"DEMOTED, members route as plain nets")
            continue
        corridors[g.name] = _sample_dense(result['path'], step=1)
        lay = sorted({p[2] for p in result['path']})
        print(f"  {g.name}: corridor via {rep_name} at rung {k} "
              f"(room for {k} sibling(s)/side), {length:.1f}mm, "
              f"{_changes} layer change(s), layers {lay}, "
              f"{len(corridors[g.name])} pts")
    return corridors, demoted


def compute_lane_terms(config, net_id: int, lane_path,
                       cost: Optional[float] = None,
                       free_mm: Optional[float] = None,
                       ramp_mm: Optional[float] = None
                       ) -> Tuple[int, int, Optional[List[int]]]:
    """Compute `(lane_free_grid, lane_ramp_grid, lane_prices)` for Track 4A's
    `GridRouter.set_lane_path` (upstream 1bc3c0803 off-lane pricing contract).

    Returns `(0, 0, None)` when `lane_path` is empty.
    """
    if not lane_path:
        return 0, 0, None
    import routing_defaults as _defaults
    gplan = getattr(env_knobs, 'GLOBAL_PLAN', None) or {}
    price = (gplan.get('lane_cost', 0) or _defaults.LANE_COST) if cost is None else float(cost)
    g = float(config.grid_step or 0.1)
    if free_mm is None:
        free_mm = max(
            float(gplan.get('lane_free', _defaults.LANE_FREE)),
            float((getattr(config, '_lane_free_mm', None) or {}).get(net_id, 0.0)),
        )
    if ramp_mm is None:
        ramp_mm = float(gplan.get('lane_ramp', _defaults.LANE_RAMP))
    costs = [c / 1000.0 for c in config.get_layer_costs()]
    on = {p[2] for p in lane_path}
    c_way = max([costs[li] for li in on if 0 <= li < len(costs) and costs[li] > 0] or [1.0])
    prices = [
        int(round(1000.0 * max((1.0 + price) * c_way - c, 0.0))) if c > 0 else 0
        for c in costs
    ]
    return max(0, int(round(free_mm / g))), max(1, int(round(ramp_mm / g))), prices


def lane_router_init_kwargs(router_cls, config, net_id: int, lane_path) -> dict:
    """Return `{'lane_free': ..., 'lane_ramp': ..., 'lane_prices': ...}` if `lane_path`
    is non-empty and `router_cls` exposes `set_lane_path` with off-lane pricing enabled;
    empty dict otherwise. Safely handles routers whose `__init__` predates lane kwargs."""
    if not lane_path:
        return {}
    import os as _bc_os
    if (_bc_os.environ.get('KICAD_OFF_LANE_PRICING', '1').strip().lower()
            in ('0', 'false', 'off', 'no')):
        return {}
    if not hasattr(router_cls, 'set_lane_path'):
        return {}
    lf, lr, lp = compute_lane_terms(config, net_id, lane_path)
    return {'lane_free': lf, 'lane_ramp': lr, 'lane_prices': lp}


def apply_router_lane_or_attraction(router, config, net_id: int,
                                    lane_path,
                                    verbose: bool = False,
                                    lane_terms_configured: bool = False) -> Optional[str]:
    """Attach a bus corridor / lane guide to `router`, feature-detecting Track 4A's
    `set_lane_path` (off-lane pricing) and falling back cleanly to `set_attraction_path`.

    For 1-arg upstream `set_lane_path(path)` bindings, only uses `'lane'` when
    `lane_terms_configured=True` (i.e. lane terms were passed to `GridRouter.__init__`),
    otherwise falls back to `set_attraction_path` so unpriced lanes are never silently used.

    Returns `'lane'`, `'attraction'`, or None if `lane_path` is empty.
    """
    if not lane_path:
        return None
    import os as _bc_os
    use_lane = (
        hasattr(router, 'set_lane_path')
        and _bc_os.environ.get('KICAD_OFF_LANE_PRICING', '1').strip().lower()
        not in ('0', 'false', 'off', 'no')
    )
    if use_lane:
        lane_free_g, lane_ramp_g, lane_prices = compute_lane_terms(config, net_id, lane_path)
        try:
            router.set_lane_path(
                lane_path,
                lane_free=lane_free_g,
                lane_ramp=lane_ramp_g,
                lane_prices=lane_prices,
            )
            if verbose:
                layers_in_path = set(p[2] for p in lane_path)
                print(f"    Lane pricing: {len(lane_path)} pts, layers={layers_in_path}, "
                      f"free={lane_free_g}, ramp={lane_ramp_g}, prices={lane_prices}")
            return 'lane'
        except TypeError:
            if lane_terms_configured:
                router.set_lane_path(lane_path)
                if verbose:
                    layers_in_path = set(p[2] for p in lane_path)
                    print(f"    Lane pricing (ctor): {len(lane_path)} pts, layers={layers_in_path}")
                return 'lane'
            # 1-arg binding without constructor lane terms -> fall back to attraction
    if hasattr(router, 'set_attraction_path'):
        router.set_attraction_path(lane_path)
        if verbose:
            layers_in_path = set(p[2] for p in lane_path)
            print(f"    Bus attraction: {len(lane_path)} path points, layers={layers_in_path}")
        return 'attraction'
    return None

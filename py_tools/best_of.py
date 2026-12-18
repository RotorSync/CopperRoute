#!/usr/bin/env python3
"""Route a board at several parameter sets and keep the best result.

WHY THIS EXISTS
---------------
Rounds 145-150 of the qb6 investigation tested three STATIC predictors of
whether a board-wide re-route at different parameters would help -- a finer
grid, the router's own `boxed_in_static` verdict, and a count of the pad
lanes a narrower track would open. All three failed:

    round 146  blanket finer grid        fails the directional gate
    round 147  boxed_in_static verdict    fires on every board
    round 150  lane-gain count            ulx3s: highest gain, worst result

They failed for one reason: a geometric opportunity is not a routing
outcome. Counting the lanes a change would open measures the BOARD; it does
not measure what the SEARCH does with them.

So this tool does not predict. It routes, grades, and keeps the winner.
Measured on 14 boards, best-of-2 (track 0.3 vs 0.15) is never worse than
either arm and improves four:

    board                       0.3    0.15   best   gain
    tigard                        2      0      0     +2
    watchy                        1      0      0     +1
    interf_u_unrouted_placed      1      0      0     +1
    glasgow_revC                  7      3      3     +4
    ulx3s                         7     19      7      0
    kit-dev-coldfire              2     12      2      0
    orangecrab                  102    135    102      0
    haasoscope                   60     65     60      0

The cost is one extra route per variant. That is the honest price of not
guessing.

USAGE
-----
    python py_tools/best_of.py board.kicad_pcb --out best.kicad_pcb
    python py_tools/best_of.py board.kicad_pcb --variants track=0.3 track=0.15

Exit code is 0 when a variant was written, 1 when every variant failed to
route at all.
"""
#: #937 registry: which door(s) show this tool, and whether it changes
#: the board. Read by krt_registry.py -- by AST, never imported.
KRT_TOOL = {'scope': ['routing', 'combined'], 'kind': 'instrument'}

import argparse
import concurrent.futures
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ROUTE = os.path.join(ROOT, "py_router", "route.py")
PLAN_TOGETHER = os.path.join(ROOT, "py_router", "plan_together.py")
SCORE = os.path.join(HERE, "board_score.py")
CYCLES = os.path.join(HERE, "check_cycles.py")

# The default arms.
#
# track=0.3   route.py's own fallback width.
# track=0.15  the width that rescued interf_u_unrouted_placed, tigard and
#             watchy. Both widths are legal on every board measured --
#             neither is below a declared minimum.
# via_cost=150  cuts vias 20-38% on nine of twelve boards (interf_u_unrouted
#             199->136, interf_u_plane 183->123, sonde_u 16->10) and turns
#             watchy 1->0. It regresses kit-dev-coldfire 2->19, which is
#             exactly why it is an ARM and not a default: the directional
#             gate forbids shipping it, and the search picks it only where
#             it wins.
# layer_costs=1.0,1.0  balances the copper across the two outer layers.
# The default leaves 76% of copper on F.Cu (1046 vs 347 on
# interf_u_unrouted); this arm flips it (856 vs 1186) and drops vias
# 199->120. It wins outright on interf_u_unrouted (120), splitflap_driver
# (130) and esp_prog (23), but breaks interf_u_unrouted_placed 1->10 -- so
# again an ARM, not a default. Only valid on 2-layer boards; on 4-layer
# boards route.py rejects a 2-value list, and that arm simply fails and is
# skipped.
# via_cost=2000  the aggressive end of the via-cost sweep. On
# interf_u_unrouted it takes 199 vias to 73 at blocking=0, and across the
# corpus it is the single biggest quality win measured: interf_u_plane
# 183->65, flat_hierarchy 39->1, sonde_u 16->0, splitflap_driver 165->114.
# It regresses lvds_converter_dualclk 0->4 and interf_u_unrouted_placed
# 1->4 at EVERY value tried (500, 1000, 2000), so it is an arm, not a
# default -- the search takes it on the six boards it wins and leaves the
# two it breaks on another arm.
# grid_step=0.05  a finer search grid. It is the only arm that recovers
# interf_u_unrouted_placed at BLOCKING=0 (the default is 1, and via_cost=2000
# breaks it to 4). The terminal escalation ladder varies track width and via
# size but NEVER grid step (net_rescue._escalation_ladder), so a pad the
# coarse grid cannot reach is never retried at a finer one -- this arm is
# that retry. It costs vias (252 vs 307 on that board) and is slower.
# ordering=original  route nets in file order instead of MPS crossing order.
# Round 165: /PC-A6 is routed 47th of 110 under MPS, by which time earlier
# nets occupy the F.Cu corridor its clean path needs; routed alone it takes
# 13 segs / 0 vias / 69.5mm, on the full board 18 segs / 6 vias / 83.8mm.
# On interf_u_unrouted this arm gives 70 vias vs the default 73. Small, and
# the other two orderings are worse (bus 83, inside_out 105), so it is an
# arm rather than a default.
# The FIRST arm must pass NO flags. It is the board's own defaults, and it
# is what the tool falls back to when every other arm is worse. It used to
# be "track=0.3", which forces --track-width 0.3 over whatever the board
# declares: on fanout_output1 that alone turns 17 blocking into 39, so the
# tool was reporting a baseline worse than the router it wraps. A bare
# "default" arm is the only honest floor.
# The fine-pitch arm is the router's OWN hint, printed when a BGA cannot
# escape: "--grid-step 0.05 --clearance 0.15 --track-width 0.15". Measured
# on the five BGA boards: orangecrab 91->67, haasoscope 42->16 (wins),
# ulx3s 6->24, glasgow 3->7, routed_output 6->13 (loses). It is a big win
# where it wins and a real loss where it loses, so it is an ARM, not a
# default -- best_of picks per board.
# The via-economy arm: a higher via cost plus a weaker layer-direction
# preference. Measured on the boards where KRT used 3-5x FreeRouting's
# vias: interf_u_unrouted 199->89, interf_u_unrouted_placed 185->93,
# sonde_u 16->0, flat_hierarchy 39->6, all at 0 blocking. tigard 154->163
# (the one regression), so it is an ARM, not a default.
# The 2L GND-preserving arm: higher via cost + 4x B.Cu penalty keeps signals
# on F.Cu to preserve a continuous B.Cu ground plane on 2-layer boards. On 4L+
# boards _expand_layer_costs normalizes it cleanly to uniform layer costs.
DEFAULT_VARIANTS = ["default", "track=0.15", "via_cost=150",
                    "layer_costs=1.0,1.0",
                    "via_cost=320+layer_costs=1.0,4.0",
                    "via_cost=2000",
                    "grid_step=0.05", "via_cost=2000+ordering=original",
                    "grid_step=0.05+clearance=0.15+track=0.15",
                    "via_cost=500+direction_preference_cost=100",
                    "fanout",
                    "plan_together"]


def _parse_variant(text):
    """`track=0.15` -> ["--track-width", "0.15"]. Unknown keys are passed
    through as --<key> so a caller can vary anything route.py accepts.

    Several keys may be combined with `+`: `via_cost=2000+ordering=original`
    -> ["--via-cost", "2000", "--ordering", "original"]. A comma is NOT the
    separator because a comma is already the LIST separator inside one value
    (`layer_costs=1.0,1.0`). Combining matters: ordering=original alone gives
    210 vias on interf_u_unrouted and via_cost=2000 alone gives 73, but the
    two together give 70 -- the arm has to be able to say both.
    """
    # "default" is the board's own settings: no flags at all. It is the
    # floor every other arm is measured against, so it must be expressible.
    if text == "default":
        return []
    if "=" not in text:
        raise SystemExit(f"variant {text!r} is not key=value")
    if "+" in text:
        out = []
        for part in text.split("+"):
            out.extend(_parse_variant(part))
        return out
    key, val = text.split("=", 1)
    # `track` is the short spelling of route.py's --track-width; every other
    # key maps straight through (via_size -> --via-size, grid_step ->
    # --grid-step). Without this alias `track=0.15` became `--track 0.15`,
    # which argparse rejects with exit 2 -- and the tool reported that as
    # "route failed" for every arm.
    key = {"track": "track_width"}.get(key, key)
    flag = "--" + key.replace("_", "-")
    # A comma-separated value is a LIST argument (--layer-costs takes one
    # value per routing layer). `layer_costs=1.0,1.0` must become
    # ["--layer-costs", "1.0", "1.0"], not ["--layer-costs", "1.0,1.0"],
    # which argparse rejects.
    return [flag] + val.split(",")


_BOARD_RULE_FLOOR_KEYS = (
    "min_clearance",
    "min_track_width",
    "min_via_diameter",
    "min_via_drill",
    "min_via_annular_width",
    "min_microvia_diameter",
    "min_microvia_drill",
    "min_through_hole_diameter",
    "min_hole_clearance",
    "min_hole_to_hole",
    "min_copper_edge_clearance",
    "min_connection",
)

_SIGNED_FLOOR_KEYS = frozenset({"min_copper_edge_clearance", "min_clearance"})

_NETCLASS_FLOOR_KEYS = (
    "clearance",
    "track_width",
    "via_diameter",
    "via_drill",
    "microvia_diameter",
    "microvia_drill",
)

_DRU_SEVERITY_RANK = {"ignore": 0, "exclusion": 0, "warning": 1, "error": 2}


def _is_finite_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _read_dru_floors(board):
    """Parse declared .kicad_dru rules via design_rules.parse_dru (proper S-expr
    tokenizer handling mm/mil/in, comments, multi-line constraints, severity, and
    layer/condition scope). Returns (floors_dict, parse_ok)."""
    dru = os.path.splitext(board)[0] + ".kicad_dru"
    if not os.path.isfile(dru):
        return {}, True
    try:
        with open(dru, "r", encoding="utf-8") as fh:
            text = fh.read()
        py_router_dir = os.path.join(ROOT, "py_router")
        if py_router_dir not in sys.path:
            sys.path.insert(0, py_router_dir)
        from design_rules import parse_dru
        rules, _notes = parse_dru(text)
    except Exception:
        return {}, False
    out = {}
    for idx, rule in enumerate(rules):
        sev_rank = _DRU_SEVERITY_RANK.get(str(getattr(rule, "severity", "error") or "error").lower(), 2)
        if sev_rank == 0:
            continue
        rname = getattr(rule, "name", f"rule_{idx}")
        layer_clause = str(getattr(rule, "layer_clause", None) or "*")
        cond_src = str(getattr(rule, "condition_src", None) or "").strip()
        for kind, spec in (getattr(rule, "constraints", None) or {}).items():
            if not isinstance(spec, dict):
                continue
            min_v = spec.get("min")
            if _is_finite_num(min_v) and min_v >= 0.0:
                key = f"dru:{rname}:{kind}"
                entry = (float(min_v), sev_rank, layer_clause, cond_src)
                if key not in out or entry[0] > out[key][0]:
                    out[key] = entry
            dis = spec.get("disallow")
            if dis:
                key = f"dru_disallow:{rname}:{kind}"
                dis_set = frozenset(str(x).lower() for x in dis)
                prev = out.get(key)
                if prev is None:
                    out[key] = (dis_set, sev_rank, layer_clause, cond_src)
                else:
                    out[key] = (prev[0] | dis_set, max(prev[1], sev_rank), layer_clause, cond_src)
    return out, True


def _read_rule_floors(board):
    """Read declared design-rule floors (board rules, all named net classes,
    netclass pattern bindings, and .kicad_dru constraints) from the board's
    sibling files. Returns a dict mapping keys to floor values/tuples."""
    out = {}
    pro = os.path.splitext(board)[0] + ".kicad_pro"
    if os.path.isfile(pro):
        try:
            with open(pro, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            return {"__parse_error__": True}
        if not isinstance(data, dict):
            return {"__parse_error__": True}
        board_obj = data.get("board")
        ds_obj = board_obj.get("design_settings") if isinstance(board_obj, dict) else None
        con = ds_obj.get("rules") if isinstance(ds_obj, dict) else None
        if isinstance(con, dict):
            for k in _BOARD_RULE_FLOOR_KEYS:
                v = con.get(k)
                if _is_finite_num(v) and (v > 0.0 or (k in _SIGNED_FLOOR_KEYS and v >= 0.0)):
                    out[k] = float(v)
        ns = data.get("net_settings")
        if isinstance(ns, dict):
            classes = ns.get("classes")
            if isinstance(classes, list):
                for cls in classes:
                    if not isinstance(cls, dict):
                        continue
                    cname = cls.get("name")
                    if not cname:
                        continue
                    for fk in _NETCLASS_FLOOR_KEYS:
                        v = cls.get(fk)
                        if _is_finite_num(v) and v > 0.0:
                            out[f"class:{cname}:{fk}"] = float(v)
                            if cname == "Default" and fk in ("clearance", "track_width"):
                                out[f"default_{fk}"] = float(v)
            patterns = ns.get("netclass_patterns")
            if isinstance(patterns, list):
                for pat in patterns:
                    if not isinstance(pat, dict):
                        continue
                    p_str = pat.get("pattern")
                    p_cls = pat.get("netclass")
                    if p_str and p_cls:
                        out[f"netclass_pattern:{p_str}"] = str(p_cls)
    dru_floors, dru_ok = _read_dru_floors(board)
    if not dru_ok:
        out["__parse_error__"] = True
    else:
        out.update(dru_floors)
    return out


def _rule_floor_relaxed(input_floors, out_board):
    """Return 1 if the arm lowered, zeroed, weakened severity/scope, or dropped
    ANY declared input floor by more than 1e-4 mm (fails closed on missing,
    malformed, or zeroed output floors), else 0."""
    if not input_floors:
        return 0
    if input_floors.get("__parse_error__"):
        return 1
    out_floors = _read_rule_floors(out_board)
    if out_floors.get("__parse_error__"):
        return 1
    for k, in_v in input_floors.items():
        if k == "__parse_error__":
            continue
        out_v = out_floors.get(k)
        if out_v is None:
            return 1
        if k.startswith("dru_disallow:"):
            # (frozenset(disallowed_items), sev_rank, layer_clause, cond_src)
            if not isinstance(out_v, tuple) or len(out_v) != 4:
                return 1
            if not in_v[0].issubset(out_v[0]):
                return 1
            if out_v[1] < in_v[1] or out_v[2] != in_v[2] or out_v[3] != in_v[3]:
                return 1
            continue
        if k.startswith("dru:"):
            # (min_val, sev_rank, layer_clause, cond_src)
            if not isinstance(out_v, tuple) or len(out_v) < 4:
                return 1
            if out_v[0] < in_v[0] - 1e-4:
                return 1
            if out_v[1] < in_v[1]:
                return 1
            if out_v[2] != in_v[2] or out_v[3] != in_v[3]:
                return 1
        elif k.startswith("netclass_pattern:"):
            if out_v != in_v:
                return 1
        else:
            if not _is_finite_num(out_v):
                return 1
            if in_v > 0.0 and out_v <= 0.0:
                return 1
            if out_v < in_v - 1e-4:
                return 1
    return 0


def _split_plan_together_variant(variant):
    """Parse negotiated-congestion variant specs such as `plan_together`,
    `plan_together=1`, `plan_together=0+grid_step=0.05`, or
    `plan_together+track=0.15`.

    Returns `(is_plan_together, had_selector, remaining_route_flags)` where
    `plan_together=...` is ALWAYS consumed so it never leaks to route.py.
    """
    if not variant:
        return False, False, []
    parts = [p.strip() for p in variant.split("+") if p.strip()]
    is_pt = False
    had_selector = False
    rest = []
    for part in parts:
        norm = part.replace("-", "_")
        if norm == "plan_together":
            is_pt = True
            had_selector = True
            continue
        if "=" in norm:
            k, v = norm.split("=", 1)
            if k.strip() == "plan_together":
                had_selector = True
                vl = v.strip().lower()
                if vl in ("1", "true", "yes", "on"):
                    is_pt = True
                elif vl in ("0", "false", "no", "off"):
                    is_pt = False
                else:
                    raise SystemExit(f"invalid boolean value for plan_together: {v!r}")
                continue
        rest.append(part)
    if not had_selector:
        return False, False, []
    flags = []
    for part in rest:
        flags.extend(_parse_variant(part))
    return is_pt, True, flags


def _is_slow_variant(variant):
    """Return True if this arm belongs in Tier 2 of 2-tier parallel scheduling
    (fine search grid e.g. grid_step=0.05, or negotiated-congestion plan_together
    arm so clean boards pay zero extra wall time)."""
    if not variant or variant == "default":
        return False
    is_pt, _had, _ = _split_plan_together_variant(variant)
    if is_pt:
        return True
    if "=" not in variant:
        return False
    for part in variant.split("+"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        if k.strip().replace("-", "_") == "grid_step":
            try:
                if float(v.strip()) < 0.08:
                    return True
            except ValueError:
                pass
    return False


_PARSE_LOCK = threading.Lock()


def _score_pcb_metrics(board, power_targets=None):
    """Single-parse output audit: parses `board` ONCE via parse_kicad_pcb
    (serialized under _PARSE_LOCK for thread-safe _PARSE_MEMO access, Codex #21)
    and returns `(cycles, skinny_power_mm, mounting_hole_violations)`, or None
    on audit failure so a broken audit can never earn a perfect score (Codex #7)."""
    try:
        pr = os.path.join(ROOT, "py_router")
        with _PARSE_LOCK:
            if pr not in sys.path:
                sys.path.insert(0, pr)
            if HERE not in sys.path:
                sys.path.insert(0, HERE)
            from collections import defaultdict
            from kicad_parser import parse_kicad_pcb, is_immutable_copper, pour_zones
            from check_cycles import net_cyclomatic
            from mounting_holes import hole_copper
            pcb = parse_kicad_pcb(board)

        # 1. Independent copper loops (same semantics as check_cycles.py)
        zoned = {z.net_id for z in pour_zones(getattr(pcb, "zones", None))}
        segs_by_net = defaultdict(list)
        vias_by_net = defaultdict(list)
        for s in pcb.segments:
            if s.net_id == 0 or getattr(s, "graphic", False):
                continue
            segs_by_net[s.net_id].append(s)
        for v in pcb.vias:
            if v.net_id != 0:
                vias_by_net[v.net_id].append(v)
        cycles = 0
        for net_id, segs in segs_by_net.items():
            if net_id in zoned:
                continue
            cyc, _comps, _E, _V = net_cyclomatic(
                segs, vias_by_net.get(net_id, []), pcb.pads_by_net.get(net_id, []))
            if cyc > 0:
                cycles += int(cyc)

        # 2. Skinny power-net length (mm)
        skinny = 0.0
        if power_targets:
            id2n = {nid: n.name for nid, n in pcb.nets.items()}
            for s in pcb.segments:
                if getattr(s, "graphic", False) or is_immutable_copper(s):
                    continue
                tw = power_targets.get(id2n.get(s.net_id, ""))
                if tw and s.width < tw - 0.02:
                    skinny += math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
        skinny = round(skinny, 1)

        # 3. Mounting-hole screw-head copper violations (#1442)
        mh_rows = hole_copper(pcb)
        mh_bad = sum(1 for _hole, hits in mh_rows if hits)
        return (int(cycles), float(skinny), int(mh_bad))
    except Exception as exc:
        print(f"    WARNING: single-parse audit failed for {board}: {exc}",
              file=sys.stderr, flush=True)
        return None


def _count_board_cycles(board):
    """Independent copper loop count (uses single-parse helper)."""
    res = _score_pcb_metrics(board, power_targets=None)
    return 0 if res is None else res[0]


def _extract_power_targets(board, route_args):
    """Build {net_name: target_width_mm} from explicit --power-nets /
    --power-nets-widths passthrough args plus wide netclasses in .kicad_pro."""
    targets = {}
    pro = os.path.splitext(board)[0] + ".kicad_pro"
    if os.path.isfile(pro):
        try:
            with open(pro, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            ns = data.get("net_settings") or {}
            cls_w = {c["name"]: float(c.get("track_width", 0.0) or 0.0)
                     for c in (ns.get("classes") or []) if c.get("name")}
            def_w = cls_w.get("Default", 0.2)
            for pat in (ns.get("netclass_patterns") or []):
                w = cls_w.get(pat.get("netclass", ""), 0.0)
                nm = pat.get("pattern", "")
                if nm and w > def_w + 0.02:
                    targets[nm] = w
        except Exception:
            pass
    if route_args:
        p_nets = []
        p_widths = []
        i = 0
        while i < len(route_args):
            tok = route_args[i]
            if tok == "--power-nets":
                i += 1
                while i < len(route_args) and not route_args[i].startswith("--"):
                    p_nets.append(route_args[i])
                    i += 1
                continue
            if tok == "--power-nets-widths":
                i += 1
                while i < len(route_args) and not route_args[i].startswith("--"):
                    try:
                        p_widths.append(float(route_args[i]))
                    except ValueError:
                        pass
                    i += 1
                continue
            i += 1
        for idx, nm in enumerate(p_nets):
            if idx < len(p_widths):
                targets[nm] = p_widths[idx]
    return targets


def _skinny_power_mm(board, power_targets):
    """Length (mm) of unlocked, non-held copper on wide/power nets narrower
    than target_width - 0.02 mm."""
    if not power_targets:
        return 0.0
    try:
        pr = os.path.join(ROOT, "py_router")
        if pr not in sys.path:
            sys.path.insert(0, pr)
        from kicad_parser import parse_kicad_pcb, is_immutable_copper
        pcb = parse_kicad_pcb(board)
        id2n = {nid: n.name for nid, n in pcb.nets.items()}
        skinny = 0.0
        for s in pcb.segments:
            if getattr(s, "graphic", False) or is_immutable_copper(s):
                continue
            tw = power_targets.get(id2n.get(s.net_id, ""))
            if tw and s.width < tw - 0.02:
                skinny += math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
        return round(skinny, 1)
    except Exception:
        return 0.0


def _score(board, input_floors=None, power_targets=None):
    """Quality-aware composite score tuple from board_score + single-parse
    cycles / skinny-power / mounting-hole + rule-floor audits, or None when
    board_score cannot grade:

        (blocking, rule_relaxed, mounting_holes, cycles, skinny_power_mm,
         vias, copper_mm, segments)

    Blocking and rule_relaxed lead (strict rule_relaxed == 0 preference in
    winner selection). Single-parse output scoring folds cycles, skinny power,
    and mounting-hole screw-head violations in one parse_kicad_pcb pass.
    """
    try:
        out = subprocess.run([sys.executable, SCORE, board],
                             capture_output=True, text=True, timeout=3600)
    except subprocess.TimeoutExpired:
        return None
    for line in out.stdout.splitlines():
        if line.startswith("SCORE_JSON="):
            try:
                d = json.loads(line[len("SCORE_JSON="):])
            except Exception:
                return None
            q = d.get("quality") or {}
            blocking = d.get("blocking")
            if blocking is None:
                return None
            relaxed = _rule_floor_relaxed(input_floors or {}, board)
            metrics = _score_pcb_metrics(board, power_targets or {})
            if metrics is None:
                return None
            cycles, skinny, mh_bad = metrics
            vias = int(q.get("vias", 0) or 0)
            copper_mm = round(float(q.get("copper_mm", 0.0) or 0.0), 1)
            segments = int(q.get("segments", 0) or 0)
            return (int(blocking), int(relaxed), int(mh_bad), int(cycles),
                    float(skinny), vias, copper_mm, segments)
    return None


def _select_winner(graded, variants, strict_rules=True):
    """Select the winning graded `(score, variant, path, why)` entry, or None
    when `strict_rules=True` and every graded arm relaxed declared rule floors
    (Codex #6: never silently publish a rule-relaxed board unless the caller
    passes `--allow-relaxed-rules`).

    Within the winning pool, lowest composite score wins; ties keep the earlier
    variant in `variants`.
    """
    if not graded:
        return None
    pool = graded
    if strict_rules:
        pool = [r for r in graded if r[0][1] == 0]
        if not pool:
            return None
    return min(pool, key=lambda r: (r[0], variants.index(r[1])))


def _board_layer_count(board):
    """Number of copper layers the board declares, or None if unreadable."""
    try:
        with open(board, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(400000)
    except OSError:
        return None
    m = re.search(r"\(layers\b(.*?)\n\s*\)", head, re.S)
    if not m:
        return None
    # Copper layers are the ones named *.Cu; "*.Cu" is a wildcard, not a layer.
    return len(re.findall(r'\(\s*\d+\s+"[^"]*\.Cu"', m.group(1)))


def _expand_layer_costs(board, flags):
    """`--layer-costs 1.0` -> one value per routing layer on this board."""
    if "--layer-costs" not in flags:
        return flags
    i = flags.index("--layer-costs")
    vals = []
    j = i + 1
    while j < len(flags):
        try:
            float(flags[j])
        except ValueError:
            break
        vals.append(flags[j])
        j += 1
    n = _board_layer_count(board)
    if not n or n < 2:
        return flags
    if len(vals) == n:
        return flags  # already correct for this board
    if len(vals) == 1:
        return flags[:i + 1] + [vals[0]] * n + flags[j:]
    # A fixed multi-value list (the "1.0,1.0" arm) is a 2-layer assumption.
    # On a board with a different layer count it is not a measurement, it is
    # an error: route.py exits 1 with "got 2 value(s)". Repeat the FIRST
    # value so the arm still means "every layer costs the same".
    return flags[:i + 1] + [vals[0]] * n + flags[j:]


def _sibling_exts():
    """The canonical sibling list, from copy_board (test_711 holds every
    consumer to it). Imported lazily so `--help` works without py_router on
    the path."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_router"))
    from copy_board import SIBLING_EXTS
    return SIBLING_EXTS


def _fanout_chain(board, workdir, timeout):
    """Run bga_fanout -> place_fanout_clearance on `board`.

    Returns the path of the fanned-out board, or None when the board has no
    BGA or the chain failed.

    WHY THIS IS AN ARM AND NOT A STEP. Round 203 measured the chain on the
    five BGA boards: glasgow_revC 3->1 blocking (better), and ulx3s 5->6,
    haasoscope 16->28, orangecrab 67->72, routed_output 6->7 (worse). The
    fanout is a LAYOUT decision made before the router sees the board, so it
    commits to an escape the router would have chosen differently. No static
    property predicts which way it goes -- glasgow (4 layers, 121 balls, 3
    blocking) helps while ulx3s (4 layers, 389 balls, 5 blocking) hurts, and
    the fanout's own escape rate does not separate them either (68% vs 52%).
    So it is routed as an ARM and the search keeps it only where it wins.

    The clearance step is NOT optional: bga_fanout deliberately excludes
    movable 2-pad passives (C*/R*/FB*) from its foreign-pad obstacle set,
    assuming place_fanout_clearance will move them off the vias afterwards.
    Run the fanout alone and that assumption is false -- glasgow ships 33
    DRC (22 pad-segment, 11 pad-via), every one of them on a back-side
    decoupling cap. The clearance step resolves all 13 grazes and takes DRC
    to 0.
    """
    fan = os.path.join(workdir, "fan.kicad_pcb")
    try:
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "py_router", "bga_fanout.py"),
             board, "--output", fan],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    if r.returncode != 0 or not os.path.isfile(fan):
        return None
    # place_fanout_clearance writes <stem>_capcleared.kicad_pcb beside its
    # input and takes no --output.
    try:
        r = subprocess.run(
            [sys.executable,
             os.path.join(ROOT, "py_router", "place_fanout_clearance.py"),
             fan],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    cleared = os.path.join(workdir, "fan_capcleared.kicad_pcb")
    if r.returncode != 0 or not os.path.isfile(cleared):
        return None
    return cleared


def _copy_siblings(src_board, dst_board, only_missing=False):
    """Copy all canonical sibling files (copy_board.SIBLING_EXTS) beside a board."""
    s_base = os.path.splitext(src_board)[0]
    d_base = os.path.splitext(dst_board)[0]
    for ext in _sibling_exts():
        s_path = s_base + ext
        d_path = d_base + ext
        if not os.path.isfile(s_path):
            continue
        if only_missing and os.path.isfile(d_path):
            continue
        if os.path.abspath(s_path) == os.path.abspath(d_path):
            continue
        shutil.copyfile(s_path, d_path)


def _route(board, flags, out_path, timeout, route_args=None, script=ROUTE, extra_env=None):
    # route.py reads the .kicad_pro BESIDE ITS OUTPUT as the board's design
    # rules (route.py:9341-9349 carries the input's siblings to the output
    # only when the input HAS them). A stale project left at the output path
    # therefore becomes an input: planting min_track_width 0.0762 beside
    # ulx3s's output made the run route at 0.0762 instead of the 0.3 asked,
    # and graded 31 instead of 30. Clear the siblings before every arm so
    # each one starts from the board alone.
    # The sibling list is copy_board.SIBLING_EXTS, not a hand-written tuple:
    # tests/test_711_sibling_lists.py holds every consumer to the one list,
    # and a local copy silently misses a sibling added later (the design
    # brief, .design-brief.json, is the one that would have been missed).
    _base = os.path.splitext(out_path)[0]
    for _ext in _sibling_exts():
        try:
            os.remove(_base + _ext)
        except OSError:
            pass
    # --layer-costs needs ONE VALUE PER ROUTING LAYER, so a fixed
    # "1.0,1.0" arm is invalid on any board that is not 2-layer: orangecrab
    # (6 layers) exits 1 with "got 2 value(s)", and the arm is silently
    # skipped. Expand a single-value layer_costs arm to the board's own
    # layer count so the arm means the same thing on every board.
    flags = _expand_layer_costs(board, list(route_args or ()) + list(flags))
    cmd = [sys.executable, script, board, "--output", out_path] + flags
    env = None
    if extra_env is not None:
        env = os.environ.copy()
        for k, v in extra_env.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = str(v)
    use_pg = hasattr(os, "killpg")
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env, start_new_session=use_pg,
    )
    try:
        proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if use_pg:
            try:
                os.killpg(proc.pid, getattr(signal, "SIGKILL", 9))
            except OSError:
                proc.kill()
        else:
            if sys.platform == "win32":
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                except Exception:
                    pass
            proc.kill()
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        return False, "timeout"
    if proc.returncode != 0 or not os.path.isfile(out_path):
        return False, f"exit {proc.returncode}"
    # Carry any siblings route.py does not rewrite (e.g. .kicad_dru,
    # .design-brief.json) so board_score grades against the full spec (#441).
    _copy_siblings(board, out_path, only_missing=True)
    return True, ""


def _parse_route_args(raw_list):
    out = []
    for item in (raw_list or ()):
        out.extend(shlex.split(item))
    return out


def _run_arm(idx, total, variant, board, tmp_root, timeout, route_args,
             input_floors, power_targets):
    """Run one arm in its own isolated temp directory (safe for --jobs N)."""
    arm_dir = os.path.join(tmp_root, f"arm_{idx}")
    os.makedirs(arm_dir, exist_ok=True)
    staged_in = os.path.join(arm_dir, "in.kicad_pcb")
    shutil.copyfile(board, staged_in)
    _copy_siblings(board, staged_in)

    src = staged_in
    script = ROUTE
    extra_env = None
    is_pt, had_pt, pt_flags = _split_plan_together_variant(variant)
    if variant == "fanout":
        flags = []
        src = _fanout_chain(staged_in, arm_dir, timeout)
        if src is None:
            print(f"[{idx+1}/{total}] {variant}: "
                  f"no BGA or fanout chain failed, skipped", flush=True)
            return (idx, None, variant, "", "no fanout")
        _copy_siblings(staged_in, src, only_missing=True)
    elif is_pt:
        flags = pt_flags
        script = PLAN_TOGETHER
        extra_env = {"KICAD_PLAN_TOGETHER": "1", "KICAD_PLAN_ONLY": None}
    elif had_pt:
        flags = pt_flags
    else:
        flags = _parse_variant(variant)

    out = os.path.join(arm_dir, "out.kicad_pcb")
    print(f"[{idx+1}/{total}] {variant} ...", flush=True)
    ok, why = _route(src, flags, out, timeout, route_args=route_args,
                     script=script, extra_env=extra_env)
    if not ok:
        print(f"    {variant}: route failed ({why})", flush=True)
        return (idx, None, variant, out, why)
    score = _score(out, input_floors=input_floors, power_targets=power_targets)
    print(f"    {variant}: score={score}", flush=True)
    return (idx, score, variant, out, "")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Route a board at several parameter sets; keep the best.")
    ap.add_argument("board")
    ap.add_argument("--out", required=True, help="where to write the winner")
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS,
                    help="key=value arms (default: built-in portfolio)")
    ap.add_argument("--timeout", type=int, default=7200,
                    help="per-variant route timeout, seconds")
    ap.add_argument("--jobs", "-j", type=int, default=None,
                    help="number of variants to route in parallel (default: auto up to cpu_count-2)")
    ap.add_argument("--route-args", action="append", default=[],
                    help="extra route.py flags forwarded to every arm (quoted string; repeatable)")
    ap.add_argument("--keep", metavar="DIR",
                    help="keep every variant's board + siblings here for inspection")
    ap.add_argument("--no-tiered", action="store_true",
                    help="run all arms together instead of 2-tier fast-first scheduling")
    ap.add_argument("--include-plan-together", action="store_true",
                    help="ensure the negotiated-congestion plan_together Tier-2 arm is included")
    ap.add_argument("--allow-relaxed-rules", action="store_true",
                    help="allow rule-relaxed arms to beat non-relaxed arms when blocking is lower")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.board):
        raise SystemExit(f"no such board: {args.board}")
    args.variants = list(args.variants)
    if args.include_plan_together and not any(_split_plan_together_variant(v)[0] for v in args.variants):
        args.variants.append("plan_together")
    if args.jobs is None:
        _cores = max(1, (os.cpu_count() or 2) - 2)
        args.jobs = max(1, min(len(args.variants), _cores))
    if args.jobs < 1:
        raise SystemExit("--jobs must be >= 1")

    route_args = _parse_route_args(args.route_args)
    input_floors = _read_rule_floors(args.board)
    power_targets = _extract_power_targets(args.board, route_args)

    def _run_batch(batch_items, total_count):
        if not batch_items:
            return []
        if args.jobs == 1 or len(batch_items) <= 1:
            return [
                _run_arm(i, total_count, v, args.board, tmp, args.timeout,
                         route_args, input_floors, power_targets)
                for i, v in batch_items
            ]
        out_rows = []
        workers = min(args.jobs, len(batch_items))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(_run_arm, i, total_count, v, args.board, tmp,
                          args.timeout, route_args, input_floors,
                          power_targets)
                for i, v in batch_items
            ]
            for fut in concurrent.futures.as_completed(futs):
                out_rows.append(fut.result())
        out_rows.sort(key=lambda r: r[0])
        return out_rows

    tmp = tempfile.mkdtemp(prefix="best_of_")
    results = []
    try:
        total = len(args.variants)
        indexed = list(enumerate(args.variants))
        tier1 = [(i, v) for i, v in indexed if not _is_slow_variant(v)]
        tier2 = [(i, v) for i, v in indexed if _is_slow_variant(v)]

        if args.no_tiered or not tier1 or not tier2:
            raw_results = _run_batch(indexed, total)
        else:
            raw_results = _run_batch(tier1, total)
            tier1_clean = any(
                r[1] is not None and r[1][0] == 0 and r[1][1] == 0 and r[1][2] == 0
                for r in raw_results
            )
            if tier1_clean:
                print(f"Tier 1 achieved blocking=0 (rule_relaxed=0, mounting_holes=0); "
                      f"skipping {len(tier2)} Tier-2 arm(s) (fine-grid / plan_together)", flush=True)
            else:
                raw_results.extend(_run_batch(tier2, total))
                raw_results.sort(key=lambda r: r[0])

        results = [(r[1], r[2], r[3], r[4]) for r in raw_results]
        graded = [r for r in results if r[0] is not None]
        if not graded:
            print("no variant produced a gradeable board", file=sys.stderr)
            return 1

        # Strict rule_relaxed == 0 preference (unless --allow-relaxed-rules),
        # then lowest composite score, ties broken by earlier variant index.
        best = _select_winner(
            graded, args.variants, strict_rules=not args.allow_relaxed_rules)
        if best is None:
            print("no variant satisfied strict rule floors "
                  "(pass --allow-relaxed-rules to accept relaxed arms)",
                  file=sys.stderr)
            return 1
        # Write ATOMICALLY: copy to a temp name beside the destination, then
        # rename. A plain copyfile leaves a partially-written .kicad_pcb at
        # the destination if the process is killed mid-copy.
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        _tmp_out = args.out + ".partial"
        shutil.copyfile(best[2], _tmp_out)
        os.replace(_tmp_out, args.out)
        # Copy ALL canonical sibling files (copy_board.SIBLING_EXTS: .kicad_pro,
        # .kicad_dru, .kicad_prl, .design-brief.json) so the winner ships with
        # its full DRC floor, custom rules, and brief (#441).
        _copy_siblings(best[2], args.out)
        # Remove destination-only stale siblings (e.g. an older board .kicad_dru)
        _sb = os.path.splitext(best[2])[0]
        _db = os.path.splitext(args.out)[0]
        for _ext in _sibling_exts():
            if not os.path.isfile(_sb + _ext) and os.path.isfile(_db + _ext):
                try:
                    os.remove(_db + _ext)
                except FileNotFoundError:
                    pass
        print(f"winner: {best[1]} (score={best[0]}) -> {args.out}")

        if args.keep:
            os.makedirs(args.keep, exist_ok=True)
            for score, variant, path, _ in results:
                if path and os.path.isfile(path):
                    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", variant)
                    dst = os.path.join(args.keep, safe_name + ".kicad_pcb")
                    shutil.copyfile(path, dst)
                    _copy_siblings(path, dst)
                    _ksb = os.path.splitext(path)[0]
                    _kdb = os.path.splitext(dst)[0]
                    for _ext in _sibling_exts():
                        if not os.path.isfile(_ksb + _ext) and os.path.isfile(_kdb + _ext):
                            try:
                                os.remove(_kdb + _ext)
                            except FileNotFoundError:
                                pass
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
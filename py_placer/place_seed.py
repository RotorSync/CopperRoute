#!/usr/bin/env python3
"""Generate an initial placement for an UNPLACED board from its floorplan intent.

Usage:
  python place_seed.py input.kicad_pcb output.kicad_pcb --intent floorplan.json

The placement stack refines and deliberately does not place from scratch
UNAIDED -- but a declared intent carries the constraints a from-scratch run
lacks: zones, edge bands, locks, decap rules. This tool turns that intent into
a legal starting placement (see placement/seeder.py for exactly what each
construct becomes), stamps the intent's must_lock refs `(locked yes)` into the
output, runs a quench polish over the free parts, and then GRADES its own
output against the same intent -- a seed that fails the intent it was built
from is a defect, not a result. An intent that declares `replicate[]`
(#1211) has each declared channel copy applied after the polish, through
`place_pose replicate`'s engine and verdict: written only when the copy
grades no worse than the seed (`summary.replicate[]` says which, and why).

Different --seed values produce genuinely different legal seeds (packing order
and target jitter); the same seed reproduces byte for byte. Compose with
place_portfolio.py to diversify and rank what this emits.

Exit codes: 0 seeded and graded clean; 2 bad arguments; 3 the board cannot be
seeded (no Edge.Cuts outline -- the outline is spec-owned and will not be
invented -- or the board is already placed / carries copper); 4 the seed was
written but parts could not be seated, a declared fixed pose was not
honoured (`fixed_refused`, #1054), or the intent grade has errors ON
PARTS THE SEED PLACED. A grade error on a part the seed was told not to move
-- `(locked yes)` in the file, or matched by the intent's `must_lock` -- is
printed and counted in `grade_errors_pinned`, and does not fail the gate:
it is a contradiction between the board and the intent, which only their
author can settle. Measured, run 27: a fixed USB socket declared
`along_edge: center` within 0.6 mm sits 1.75 mm off centre, and every one of
ten seeds failed on it, so nothing the seeder did could ever be ranked.
`--repair` keeps the same contract (#1193): a violator it may not move
because it is locked (`(locked yes)`, a `--lock` glob, a `fixed_poses[]`
ref) is named in `unrepairable_pinned_refs` and does not fail the gate; a
free violator it could not seat (`unrepairable_failed_refs`) does. The one
exception is pad copper past the board outline, where a lock is no waiver
(as in the seed gate, #1241): such a pinned ref is also named in
`unrepairable_pinned_off_board_refs` and fails the gate, since placement
stamps its own locks and check_assembly exempts none. The gate also charges
pad copper the DELIVERED board leaves past the outline (#1241,
`pad_copper_off_board_charged`): on any part `--repair` could move -- its
census charges every such part, a declared edge connector's band exempting
the body's overhang and never pad copper -- and, on a `--reseat` alone, on a
part the pass moved. A pinned part's copper there is named in
`pad_copper_off_board_pinned` and fails the gate by the same rule; an
unmoved part outside a `--reseat` scope is the board's own
(`pad_copper_off_board_unscoped`), reported and not charged. It also charges
the body pairs check_assembly gates on the delivered board (#1258,
`repair_pair_split`): a drawn body inside another's
(`containment_charged`) when a member moved, or on `--repair`, whose census
charges every such pair with a free member; and a courtyard pair past
check_assembly's blocking floors (`courtyard_blocking_charged`) when a
member moved against `--baseline`, else against the pass's input. A pair
of two pinned parts keeps the #1193 contract (`containment_pinned`,
`courtyard_blocking_pinned`: reported, not a gate failure), and the rest is
the board's own (`*_inherited`).

Exit 5 (#959): the PLAN is refused before anything is written --
`floorplan.plan_check` found an ERROR no arrangement can satisfy and the
seeder has no per-member answer for (`floorplan.PLAN_SEED_REFUSES`: a zone
smaller than its members' summed area, a part longer than its edge, a board
too small by area, a real reference used as a glob). Fix the zone plan; the
board is untouched. `JSON_SUMMARY.refused` is `plan_check` and the findings
ride with it. Every other plan finding is PRINTED (`PLAN [...]`) and the seed
proceeds: a zone a keep-out or a stranger's exclusive zone swallows is seeded
so the seeder can name the member it could not seat and why (#701, #797), and
a FILE-locked member already outside its zone keeps the pinned-part contract
above. `--repair` / `--reseat` REPORT everything and proceed, since a repair
works from a placement rather than a plan.

Every JSON_SUMMARY also carries `connector_requirements` (#974): which declared
edge-connector requirements were graded and on what basis, which were not
measured, and the connector errors on each side of the pinned split. It
reports; it never withholds the board and never changes an exit code.

The pad conflicts in the written board are reported in three buckets that
PARTITION `pad_conflicts_after` (#982): `pad_conflicts_seeded` is the seed's
own, a pair with a part it moved on at least one side; `pad_conflicts_unseated`
is a pair against a part it could NOT seat, which was written at the pose it
came in with, so whether anything lands on it is incidental to the seed;
`pad_conflicts_inherited` is the board's own. Only the first fails the gate,
and only when nothing is unseated -- an unseated part already fails it for a
better reason. All three are named on the console, because every one of them
is copper a fab will see. "Moved" is read off the WRITTEN board (#1241): a
part the polish or the post-polish re-seat moved counts too, charged on the
delta -- a pair the input board did not have, or one it made deeper -- as is
its rule-area band copper (`keepout_copper_seeded`).

It also carries `edge_floor_fallback` (#975): the declared edge connectors whose
seat leaves pad copper inside the board-edge floor because no pose the seat
ladder tried clears it, by ref, with the pads and why the seat could not move.
An edge seat prefers a pose that clears the floor and otherwise keeps the seat
it always chose, since an unseated connector is an unrouted one. Like
`connector_requirements`, it never changes an exit code. A seat is never kept
with pad copper PAST the outline, though (#1241): it is moved inward onto the
board, or it is not a seat. When the declared band can be met only with
copper past the outline, the band contradicts the footprint, and the
connector is seated on its edge with its pads on the board, clear of the
floor where any pose is: `edge_band_contradiction` names it, by ref, and the
grade's band error stands, so the seed exits 4 on the band. The
copper is also charged at the gate, wherever it comes from:
`pad_copper_off_board_seeded` names the parts whose pad copper the WRITTEN
seed leaves past the board outline, by the per-pad measure check_assembly
gates on -- wherever stage 1, the polish or the re-seat put them, or kept
them -- and a non-empty list fails the gate, since such a part can be neither
assembled nor routed. `pad_copper_off_board_locked` fails it too: a part
`(locked yes)` in the input that the seed could not move, since placement
stamps its own locks and check_assembly exempts none, so a lock would launder
the last lap's overrun. The board's own is an unlocked part outside a
partially-unplaced run's scope: named on the console and not charged at its
input pose, nor after the polish moves it, unless the move took its copper
further past the outline. `must_lock` alone exempts nothing: stage 1.5 seats
every unlocked, in-scope must_lock part. An unseated part is charged as
unseated. `oob_pad_copper_gating_count` is the written board's total,
inherited parts included.

The gate charges the BODY pairs check_assembly gates on, too (#1258), read
off its own grader (`grade_body_overlap`, through `body_gate_pairs`) on the
written board: `containment_seeded`, a part's drawn body inside another's
(`[a, b, area_mm2, contained_frac]`; no class waiver exempts it there), and
`courtyard_blocking_seeded`, a courtyard interpenetration past the run-23
floors (`[a, b, area_mm2, depth_mm]`; check_assembly gates it against a
baseline, and a seed's baseline is its input). Stage 1 keeps an edge seat
that crowds a placed courtyard when no rung clears it and leaves that
overlap to check_assembly; before this, glasgow_revC's pile seeded J3's body
71% inside SW1's and exited 0 on a NOT BUILDABLE board. A pair is the seed's
when a member is a part it placed -- moved, or unlocked and in the run's
scope at a pose it kept -- and is charged on the delta when its only moved
member is an out-of-scope part the polish nudged. `*_unseated` is a pair
against a part the seed could not seat, and `*_inherited` the board's own:
both members locked in the input, or outside a partial run's scope and
unmoved. Those two are named on the console and not charged. A locked
pair keeps #1193's pinned-part contract here, unlike off-board copper:
it is a contradiction between the board and the intent, which an
`overlap_waivers` entry settles as check_assembly does, and failing every
seed on it would leave compare_seeds nothing to rank (run 27).

And `reseat_declined` (#1117) on every summary of a seed (not of --repair /
--reseat, which run no post-polish re-seat):
the parts the post-polish re-seat could not put back into their zone, out of
a keep-out or out of another block's exclusive zone, by ref, with the rules
they broke and the rotation claim the search was held to. The re-seat
searches a declared part's `rotation` / `rotation_candidates` ladder ONLY,
never the fallback lattice, and the polish's swaps refuse to trade a declared
angle away, so a declared angle survives the polish. A part the re-seat
declines stays where the polish left it, named on a `NOT repaired` line, and
its grade error stands, so the seed exits 4. Before #1117 a declared part was
instead turned to fit and the seed exited 0. A declared EDGE claim is first
re-seated on its edge (#1240, `reseat_on_edge`: the repair's edge seat, aimed
at its zone's centre), kept when the part then grades no zone, keep-out,
exclusive-zone or edge error; the ordinary search, which wants the whole
courtyard on the board, would pull it off its edge. The line printed for a
re-seat names who broke the rule: the polish when it walked the part out of a
seeded pose that kept it, the seed otherwise.
"""

#: #937 registry: which door(s) show this tool, and whether it changes
#: the board. Read by krt_registry.py -- by AST, never imported.
KRT_TOOL = {'scope': ['placement'], 'kind': 'actor'}

import _path  # noqa: F401  (py_placer -> py_router/py_tools on sys.path)
import argparse
import json
import os
import sys

#: #959 (#998): the zone plan is refused before anything is written -- a
#: plan no arrangement can satisfy. Distinct from 3 (the BOARD cannot be
#: seeded) and 4 (a seed WAS written and its grade failed): a caller acting
#: on 3 stops, on 4 inspects the board, and on 5 fixes the plan.
PLAN_REFUSED_EXIT = 5


def _split_pinned(graded, output_file, intent, pcb_data=None):
    """(own, pinned): the grade errors the seed is answerable for, and the
    ones that sit on a part it was told not to move -- `(locked yes)` in the
    written file (which is where `must_lock` lands after stamping) or matched
    by a `must_lock` pattern. Block-level findings (no `ref`) are always own.
    """
    import fnmatch
    if pcb_data is None:
        from kicad_parser import parse_kicad_pcb
        pcb_data = parse_kicad_pcb(output_file)
    locked = {r for r, f in pcb_data.footprints.items()
              if getattr(f, 'locked', False)}
    pats = tuple(getattr(intent, 'must_lock', ()) or ())

    def pinned(v):
        ref = getattr(v, 'ref', None)
        return bool(ref) and (ref in locked
                              or any(fnmatch.fnmatchcase(ref, p) for p in pats))
    return ([v for v in graded.errors if not pinned(v)],
            [v for v in graded.errors if pinned(v)])


def pose_moved(a, b, tol_mm=1e-3, tol_deg=1e-3):
    """Do two `(x, y, rotation)` poses differ by more than a write can?

    `write_placed_output` writes x/y at 6 decimals and the rotation at 6
    SIGNIFICANT digits, so a part rewritten at its own pose reads back up to
    ~5e-4 off (an input angle of 180.1234567 comes back 180.123). Rotations
    compare on the circle: -90 is 270, and 359.9999999 is 0.
    """
    return (abs(a[0] - b[0]) > tol_mm or abs(a[1] - b[1]) > tol_mm
            or abs((a[2] - b[2] + 180.0) % 360.0 - 180.0) > tol_deg)


def _print_grade(own, pinned):
    """The gate's errors, then the set-aside ones NAMED -- never silent."""
    for v in own[:10]:
        print(f"  GRADE ERROR [{v.rule}] {v.message}")
    if pinned:
        by = {}
        for v in pinned:
            by.setdefault(v.ref, set()).add(v.rule)
        print(f"  {len(pinned)} grade error(s) sit on locked part(s) the seed "
              f"did not place -- "
              + '; '.join(f"{r}: {', '.join(sorted(rs))}"
                          for r, rs in sorted(by.items()))
              + ". Reported, not the seed's failure: a pinned pose that "
              "breaks a declared clause is a contradiction between the board "
              "and the intent, and only their author can say which is wrong.")
        for v in pinned[:10]:
            print(f"  GRADE ERROR (pinned) [{v.rule}] {v.message}")


def staged_refs(result) -> list:
    """The parts the seed could not seat AND moved below the board (#1151):
    they have a placement row but are not seated."""
    return sorted(r for r, d in (result.get('unseated_disposition')
                                 or {}).items()
                  if d.get('disposition') == 'staged')


def placed_count(result) -> int:
    """Placement rows that are SEATS: every row but the staged parts'."""
    return len(result['placements']) - len(staged_refs(result))


def repairable_refs(errors, repairable, staged) -> list:
    """Refs the post-polish re-seat repairs: a grade error of a repairable
    rule naming a ref -- never a STAGED one (#1151), which its own seat
    search already refused and which is off the board on purpose."""
    staged = set(staged)
    return sorted({v.ref for v in errors
                   if v.rule in repairable and v.ref
                   and v.ref not in staged})


def split_pad_pairs(worst, seeded, unseated, late=(), before=None):
    """Split the written board's pad pairs into the seed's and the unseated's.

    #1241: `late` names the parts the polish or the post-polish re-seat moved
    after stage 1 (`seeded` is read off stage 1's poses, which never saw
    them). A pair whose only moved members are late is charged on the DELTA
    against the input board, `before` ({frozenset pair: mm}): a pair the input
    did not have, or one moved deeper, is the seed's; one moved no deeper is
    the board's own -- the off-board and band channels' rule for a move after
    stage 1. With `before` None every late pair is charged.

    Returns `(mine, against_unseated)`, both in `worst` order. A pair is the
    seed's when either member is a ref it MOVED, and lands in the second list
    instead when the other member is a ref it could not seat. Pairs with
    neither member moved are in neither list: they are the board's own, counted
    from the total by the caller -- and a pair between TWO unseated parts is one
    of those, since the seed moved neither of them.

    #982. A part the seed cannot seat keeps the pose it came in with, and THAT
    pose is what gets written -- `placements` has no row for it and the writer
    leaves its block alone. (Since #1151 only when that pose makes no HARD
    conflict with what the seed seated, or the part is locked or already off
    the board; any other unseated part is STAGED below the board and written
    there, see `seeder._dispose_unseated`. A staged part has a placement row,
    so it is in `seeded` too and any pair on it is charged to the seed --
    staged parts sit 1 mm apart below everything, so none has been
    measured. The pairs below are, from #1151 on, the ones a clear or
    locked input pose still makes.) Later stages pass the pile as `exclude`
    (`seeder._try_place`: "the pile they still form at their meaningless input
    coordinates must not veto real poses"), so they pack onto that copper, and
    the pair then reaches the count through the partner the seed DID move. It
    is real copper -- on ulx3s SEED 1, `py_tools/check_assembly.py` grades
    `H4 <-> J1` a 1.5089 mm2 `pad_intersection`, BLOCKING, and the board NOT
    BUILDABLE -- so it stays named and counted. A pair in this bucket is not
    always that severe: ulx3s seed 0's H4-J2 is a 0.191 mm graze on a board
    `check_assembly` still grades buildable. What it is not is the seed's answer
    for the parts it placed: whether a hole lands on an unseated part is
    incidental to the seed, and the count swung 0 -> 1 at seed 0 and 5 -> 8 over
    seeds 0..9 when AUDIO1 was seated 0.386 mm further inward for a board-edge
    copper fix (#975's A/B; a sham nudge of the same size on the unmodified
    engine reproduces it, so the cause is the displacement, not the fix). Its
    own bucket keeps `pad_conflicts_seeded` a number the seed can be held to.

    How widespread this is, measured over seven boards at seed 0 (19 charged
    pairs, 17 of them against a part that could not be seated) plus ulx3s at ten
    seeds (5 of 5): ulx3s 5 of 5, rp2350 15 of 16, orangecrab 2 of 3, and
    nothing at all on the four boards that seat everything. On rp2350 those
    fifteen are ONE unseated part, U6, whose 75 pads sit at the designer's pose.
    Every number here is re-measured by `tests/measure_982_unseated_pairs.py`,
    which prepares its boards the way the issue does; read that file's
    docstring for the recipe, because these numbers do NOT reproduce from a
    board prepared some other way.

    The exit code cannot move by this split: `gate_reason` returns the intent
    arm whenever anything is unseated, and when nothing is unseated the second
    list is empty by construction. A ref that is somehow BOTH moved and
    unseated is charged to the seed, the direction that keeps the gate honest;
    the seeder keeps the two disjoint, so this is a tie-break nothing reaches.

    The alternative reading -- treat the written pose as an obstacle for later
    stages -- was prototyped and MEASURED WORSE. It unseats parts that were
    seated: ulx3s 20 -> 25 unseated over ten seeds (H4 at seeds 1 and 4, H1, H2
    and H3 at seed 7), rp2350 1 -> 3, and hole conflicts up on two boards. It
    does not even buy stability, because at ulx3s seed 7 it swapped three pairs
    against J1/J2 for three against the H1/H2/H3 it had just unseated -- the
    seat predicate is courtyard-level, so an unseated part's whole courtyard
    (14.5 x 52 mm for ulx3s J1/J2) becomes a keep-out. It also ran about 20%
    slower. Trading seats for a cleaner count is the wrong way round when an
    unseated part's nets cannot be routed at all, so the search is left alone
    here; this judgement is the branch's, not a rule quoted from CLAUDE.md.
    """
    if isinstance(unseated, str) or isinstance(seeded, str):
        # A bare ref would split by CHARACTER and mis-sort every pair in
        # silence, which is the kind of thing a summary key hides for a year.
        raise TypeError('seeded and unseated are collections of refs, not a ref')
    if isinstance(late, str):
        raise TypeError('late is a collection of refs, not a ref')
    unseated, seeded = set(unseated), set(seeded)
    late = set(late) - seeded
    if late:
        # #1241: a pair moved only after stage 1 is charged on the delta, so
        # one the input had, no deeper, is dropped here as the board's own.
        def _no_deeper(w):
            moved = {w[0], w[1]} & (seeded | late)
            was = (before.get(frozenset((w[0], w[1])))
                   if before is not None else None)
            return (bool(moved) and moved <= late and was is not None
                    and w[2] <= was + 1e-6)
        worst = [w for w in worst if not _no_deeper(w)]
        seeded = seeded | late
    mine, against_unseated = [], []
    for w in worst:
        if not (w[0] in seeded or w[1] in seeded):
            continue
        charged = {w[0], w[1]} & seeded
        (against_unseated if (unseated & {w[0], w[1]}) - charged
         else mine).append(w)
    return mine, against_unseated


def body_gate_pairs(pcb_data, pcb_file, clearance, intent,
                    *, include_pad_stacks: bool = False):
    """#1258: check_assembly's GATING body pairs at `pcb_data`'s poses,
    `(containment, courtyard)` (or `(containment, courtyard, pad_stacks)` when
    `include_pad_stacks=True`).

    The call check_assembly makes -- `grade_body_overlap` at the project's
    own courtyard severity, with the intent's `overlap_waivers` -- read where
    check_assembly reads its verdict: `containment_blocking_pairs`,
    `courtyard_blocking_pairs`, and (exact cross-footprint pad stacks)
    `blocking_pairs`. Called, never mirrored: a copy here could disagree with
    the verdict it answers to.
    """
    from placement.legality import grade_body_overlap
    g = grade_body_overlap(
        pcb_data, clearance, pcb_file=pcb_file,
        intent_waivers=intent.waiver_pairs() if intent is not None else ())
    cont = list(g.get('containment_blocking_pairs') or ())
    cy = list(g.get('courtyard_blocking_pairs') or ())
    if include_pad_stacks:
        return cont, cy, list(g.get('blocking_pairs') or ())
    return cont, cy


def _pair_needs_before(pairs, mine, late):
    """Does any pair's moved side consist of `late` parts only? Only those
    are judged on the delta, so only then is the input board graded -- a
    pile's body grade is the expensive one (glasgow_revC's 272-part pile:
    12.9 s, against 0.4 s for the seed written from it)."""
    mine = set(mine)
    late = set(late) - mine
    for q in pairs:
        moved = {q.a, q.b} & (mine | late)
        if moved and moved <= late:
            return True
    return False


def split_body_pairs(pairs, mine, unseated, late=(), before=None):
    """#1258: check_assembly's gating body pairs on the written seed, split
    `(seeded, against_unseated, inherited)`, each a list of the pairs.

    The attribution is `split_pad_pairs`', called rather than copied, keyed
    on the overlap AREA (`area_mm2`, the number check_assembly prints):
      * a pair with a member in `mine` -- a part this seed placed: it moved
        it, or it was the seed's to place (unlocked and in the run's scope)
        and kept it where it was -- is the seed's;
      * a pair whose only moved members are `late` (moved after stage 1 and
        outside the run's scope: the polish nudged it) is the seed's on the
        DELTA against `before` ({frozenset pair: area} on the input board): a
        pair the input did not have, or a deeper one;
      * a pair against a part the seed could NOT seat, at the pose it came in
        with, is reported apart, as the pad channel's #982 bucket is;
      * every other pair -- both members locked in the input, or outside a
        partial run's scope and unmoved -- is the board's own. #1193's
        pinned-part contract: a locked pair is a contradiction between the
        board and the intent, settled by its author (an `overlap_waivers`
        entry accepts it, as check_assembly does), and failing every seed on
        it would leave compare_seeds nothing to rank (run 27). Pad copper
        past the outline is the one finding where a lock is no waiver.
    """
    rows = [(q.a, q.b, float(q.area_mm2 or 0.0), i)
            for i, q in enumerate(pairs)]
    m, u = split_pad_pairs(rows, mine, unseated, late=late, before=before)
    seeded = [pairs[w[3]] for w in m]
    against = [pairs[w[3]] for w in u]
    taken = {w[3] for w in m} | {w[3] for w in u}
    inherited = [q for i, q in enumerate(pairs) if i not in taken]
    return seeded, against, inherited


def pair_areas(pairs):
    """{frozenset pair: area mm2}, the deepest where a pair is listed on
    more than one side -- the `before` of `split_body_pairs`."""
    out = {}
    for q in pairs:
        k = frozenset((q.a, q.b))
        out[k] = max(out.get(k, 0.0), float(q.area_mm2 or 0.0))
    return out


def containment_row(q):
    """`[a, b, area_mm2, contained_frac]`: a containment pair as the
    summary publishes it."""
    return [q.a, q.b, q.area_mm2, round(float(q.contained_frac or 0.0), 4)]


def courtyard_row(q):
    """`[a, b, area_mm2, depth_mm]`: a courtyard-blocking pair as the
    summary publishes it."""
    return [q.a, q.b, q.area_mm2, q.depth_mm]


def describe_containment(q):
    return (f"{q.a} <-> {q.b} ({float(q.area_mm2 or 0.0):.3f}mm2, "
            f"{float(q.contained_frac or 0.0):.0%} of the smaller body)")


def describe_courtyard(q):
    return (f"{q.a} <-> {q.b} ({float(q.area_mm2 or 0.0):.3f}mm2, depth "
            f"{float(q.depth_mm or 0.0):.3f}mm)")


def seed_structure_summary(result, graded, written):
    """The #1051 / #1053 / #1054 keys, judged at the WRITTEN poses.

    The seeder records what it did at the poses it SEEDED; the polish (and
    the post-polish zone re-seat) can move those parts afterwards, so each
    record is re-read against the board actually written, the way
    `edge_floor_fallback` is. A row the seeder formed and the polish broke
    must read broken:

    * `arrays_formed[name].verdict` is the GRADER's reading on the written
      board (`graded.array_measured`, the `array_formation` rule's own
      measurement -- called, not mirrored); `verdict_at_seed` is the
      seeder's self-check; `failed` is the written failure list.
    * `fixed_seated[ref].at_written_pose` compares the written pose with
      the seated one (a stamped part is frozen in the polish, so False
      means something else moved it).
    * `array_unseated`, `fixed_refused` and `decap_stage` are about what the
      SEEDER did and are passed through.

    Prints a `NOTE:` line for every row the seed formed that is not formed
    as written, every fixed pose not at its written pose, and a one-line
    tally of each key that is non-empty.
    """
    measured = {str(a.get('name')): a
                for a in (getattr(graded, 'array_measured', None) or ())}
    formed = {}
    for name, rec in sorted((result.get('arrays_formed') or {}).items()):
        m = measured.get(name) or {}
        w = m.get('formed')
        verdict = ('formed' if w else 'broken' if w is False
                   else 'unmeasured')
        formed[name] = dict(rec, verdict_at_seed=rec.get('verdict'),
                            verdict=verdict,
                            failed=list(m.get('failed') or ()))
        if verdict != 'formed':
            print(f"  NOTE: array {name} was seated as a row and is "
                  f"{verdict.upper()} at the written poses"
                  + (f" (failed: {', '.join(m.get('failed') or ())})"
                     if m.get('failed') else '')
                  + " -- the polish moved its members; place_seed "
                    "--no-polish keeps the seeded row")
    fixed = {}
    for ref, rec in sorted((result.get('fixed_seated') or {}).items()):
        f = written.get(ref)
        at = (f is not None and abs(f.x - rec['x']) <= 1e-3
              and abs(f.y - rec['y']) <= 1e-3
              and abs(((f.rotation or 0.0) - rec['rot'] + 180.0) % 360.0
                      - 180.0) <= 1e-6)
        fixed[ref] = dict(rec, at_written_pose=at)
        if not at:
            print(f"  NOTE: fixed pose {ref} is NOT at its declared pose on "
                  f"the written board")
    unseated_rows = dict(result.get('array_unseated') or {})
    refused = dict(result.get('fixed_refused') or {})
    decap = result.get('decap_stage')
    if formed or unseated_rows:
        n_ok = sum(1 for r in formed.values() if r['verdict'] == 'formed')
        print(f"  NOTE: arrays: {n_ok} formed at the written poses, "
              f"{len(formed) - n_ok} seated but not formed as written, "
              f"{len(unseated_rows)} not seated as rows"
              + (f" ({', '.join(sorted(unseated_rows))})"
                 if unseated_rows else ''))
    if fixed or refused:
        print(f"  NOTE: fixed poses: {len(fixed)} seated, {len(refused)} "
              f"refused" + (f" ({', '.join(sorted(refused))})"
                            if refused else ''))
    if decap and decap.get('armed'):
        late = decap.get('late') or {}
        if not late.get('armed'):
            tail = ('; stage 3.5 is off ('
                    + ('the input is not a pile, where it is on by default; '
                       if late.get('armed_by') == 'not a pile' else
                       '--no-decap-claim-after-ics; ')
                    + '--decap-claim-after-ics arms it)' if late else '')
        else:
            tail = (f"; {late.get('claimed')} after the centroid stage seated "
                    f"their owner IC(s) (3.5"
                    + (f", on by default for a pile, {late.get('variant')}"
                       if late.get('armed_by') == 'pile' else '')
                    + ": " + (', '.join(late.get('owners') or ()) or 'none')
                    + ")"
                    + (f" -- {late['reason']}" if late.get('reason') else ''))
        print(f"  NOTE: decap stage: {decap.get('claimed')} of "
              f"{decap.get('scope')} cap(s) claimed at a supply pin"
              + (f" -- {decap['reason']}" if decap.get('reason') else '')
              + tail)
    return {'arrays_formed': formed, 'array_unseated': unseated_rows,
            'fixed_seated': fixed, 'fixed_refused': refused,
            'decap_stage': decap}


def fixed_pose_reason(summary):
    """The stderr line for a declared fixed pose this seed did NOT honour
    (#1054), or None. Every `fixed_refused` entry, and every `fixed_seated`
    one not at its written pose, fails the gate: a pose the intent declares
    is a fact, and a seed that leaves it unmet is not the seed that intent
    asked for. `gate_reason` already fires for a refusal the seeder counted
    UNSEATED (an illegal pose); this is the rest -- a ref the board does not
    have or that carries no pads, and a part locked in the FILE off its
    declared pose, none of which is unseated (Phase-5 fact-check: those
    exited 0)."""
    bad = sorted(set(summary.get('fixed_refused') or ())
                 | {r for r, rec in (summary.get('fixed_seated') or {}).items()
                    if not rec.get('at_written_pose', True)})
    if not bad:
        return None
    return (f"place_seed: {len(bad)} declared fixed pose(s) NOT honoured "
            f"({', '.join(bad)}) -- see fixed_refused / fixed_seated in the "
            f"JSON_SUMMARY. It was still written, for inspection.")


#: How a decline line names what a re-seat had to stay clear of (#1117).
_CLEAR_OF = {'keepout': 'keep-out', 'zone_exclusive': 'exclusive zone of another block'}


def reseat_decline_record(ref, errors, repairable, zone, claim):
    """The `reseat_declined` entry for `ref` (#1117): the repairable rules IT
    broke (not another part's, not a rule the re-seat does not repair), its
    zone's name, and the rotation claim the search was held to."""
    rot, cands = claim or (None, None)
    return {'rules': sorted({v.rule for v in errors
                             if v.ref == ref and v.rule in repairable}),
            'zone': zone.name if zone is not None else None,
            'rotation': rot,
            'rotation_candidates': list(cands) if cands else None}


def reseat_decline_line(ref, rec):
    """The console line for a part the post-polish re-seat could not put back
    (#1117). `rec` is its `reseat_declined` entry.

    A declared angle is named as the claim it is: the re-seat searched only
    that ladder, and a reader who sees the grade error must not conclude the
    part could have been turned. An undeclared part searched its current
    angle and each quarter turn, and says so.
    """
    zone = rec.get('zone')
    clear = [_CLEAR_OF[r] for r in (rec.get('rules') or ()) if r in _CLEAR_OF]
    where = ' '.join(([f"in zone {zone!r}"] if zone else [])
                     + ([f"clear of the declared {' and '.join(clear)}"]
                        if clear else [])) or 'anywhere on the board'
    rot, cands = rec.get('rotation'), rec.get('rotation_candidates')
    if rot is not None:
        how = (f"at its declared rotation {rot:g} -- the angle is the claim, "
               f"not a fallback")
    elif cands:
        how = (f"at any of its declared rotation_candidates "
               f"[{', '.join(f'{c:g}' for c in cands)}] -- the angles are the "
               f"claim, not a fallback")
    else:
        how = "at its current angle or any quarter turn of it"
    return (f"  NOT repaired, {ref}: no legal pose {where} {how}. It stays "
            f"where the polish left it, and its grade error stands")


def reseat_on_edge(st, ref, claim, zone, ladder, grader, rules):
    """#1240: the post-polish re-seat of a declared EDGE claim, on its edge.

    `_try_place`, the re-seat's ordinary search, demands the whole courtyard
    inside the zone and on the board (`zone_gate`, `pose_ok`), so it pulled an
    edge connector stage 1 had seated outside its zone in off its edge, giving
    up the overhang its band declares: the round-3 lateral board, band minimum
    1.5, went (20, 0.851) -> (8.0, 2.851) and exited 4 on the band; at band
    minimum 0 it exited 0 with the overhang silently gone. This seats it the
    way `--repair` does, through `seeder._seat_edge` -- the band, the facing,
    pads on the board -- aimed at the zone's centre, at the declared angles
    when there are any. The seat is KEPT only when the board grades no
    `rules` error and no `edge_connector` error on `ref` there (`grader`, the
    intent's own rules at the state's poses), with no #975 floor fallback and
    no #1241 band contradiction; otherwise the pose is restored and the
    caller searches as before. Returns the seat's notes when kept, else None.
    """
    from placement import floorplan, seeder
    part = st.parts[ref]
    was = (part.x, part.y, part.rot)
    target = None
    if zone is not None and zone.rect is not None:
        target = ((zone.rect[0] + zone.rect[2]) / 2.0,
                  (zone.rect[1] + zone.rect[3]) / 2.0)
    notes, floor, contra = [], {}, {}
    ok = seeder._seat_edge(st, ref, claim, set(), notes, target=target,
                           rotations=ladder or None, disclose=floor,
                           contradictions=contra, grade=grader)
    if ok and not floor and not contra and not [
            v for v in grader.violations()
            if v.ref == ref and v.severity == floorplan.ERROR
            and (v.rule in rules or v.rule == 'edge_connector')]:
        return notes
    st.apply_move(ref, *was)
    return None


def repair_oob_split(gating, overrun, pinned, moved, whole_board):
    """#1241: the parts `--repair` / `--reseat` deliver with pad copper past
    the outline, split `(charged, pinned, unscoped)`, each `[(ref, mm)]`.

    `gating` is check_assembly's gating list (`oob_pad_copper_gating_refs`)
    on the DELIVERED board and `overrun` its distances. The seed's gate, in
    this path's contract:
      * PINNED -- `(locked yes)` in the input board, or a declared fixed pose
        -- is listed apart, and the caller charges it too: pad copper past
        the outline is the one finding where a lock is no waiver, as in the
        seed gate (placement stamps its own locks, check_assembly exempts
        none). The #1193 contract keeps every OTHER pinned finding out of
        the gate;
      * a part either pass MOVED is charged: it put that copper there, or
        left it there having moved the part;
      * any other part is charged when `whole_board` -- `--repair`, whose
        census charges every movable part with pad copper past the outline,
        so one left there is a violator it did not repair -- and is the
        board's own otherwise (`--reseat` alone, outside its scope).
    """
    charged, held, unscoped = [], [], []
    for ref in sorted(gating or ()):
        row = (ref, float((overrun or {}).get(ref, 0.0)))
        if ref in pinned:
            held.append(row)
        elif ref in moved or whole_board:
            charged.append(row)
        else:
            unscoped.append(row)
    return charged, held, unscoped


def repair_pair_split(pairs, pinned, moved, whole_board):
    """#1258: check_assembly's gating body pairs on the board `--repair` /
    `--reseat` DELIVER, split `(charged, pinned, inherited)`.

      * a pair whose every member is PINNED -- `(locked yes)` in the input,
        or a declared fixed pose -- is the #1193 contract's: reported, not a
        gate failure (the pass may move neither; the author settles it, and
        an `overlap_waivers` entry is how check_assembly accepts it);
      * a pair with a member either pass MOVED is charged: the pass put it
        there, or moved a member and left it;
      * any other pair is charged when `whole_board` -- `--repair` on
        containment, whose census charges every containment pair with a free
        member (check_assembly's gating pairs are a subset of it), so one
        still on the board is a violator it did not repair -- and is the
        board's own otherwise (`--reseat` alone, outside its scope; a
        courtyard pair with no member moved against the baseline, which
        check_assembly itself calls the baseline's own).
    """
    charged, held, inherited = [], [], []
    for q in pairs:
        if q.a in pinned and q.b in pinned:
            held.append(q)
        elif q.a in moved or q.b in moved or whole_board:
            charged.append(q)
        else:
            inherited.append(q)
    return charged, held, inherited


def error_rules(errors):
    """`{rule: count}` of graded violations: WHICH rules a gate failure is
    made of (#1191). A count names nothing, so compare_seeds could not tell
    a seed failing only `decap_distance` -- which `--repair --repair-decaps`
    is for -- from one failing anything else."""
    out = {}
    for v in errors:
        out[v.rule] = out.get(v.rule, 0) + 1
    return out


def gate_reason(unseated, own, my_pads, hole_delta, band=(), oob=(),
                contained=(), courtyard=(), pad_stacks=()):
    """The one stderr line that says WHY this seed did not pass its gate.

    Two failures reach exit 4 and they are not the same failure, so the line
    names which: a seed that misses the document it was built from, and a
    seed that satisfies that document and still leaves copper that cannot be
    assembled. `None` when nothing fired -- the caller returns 0.

    The second arm names ONLY the channel that actually fired. A hole
    conflict has no pair to look at (`grade_pad_legality` counts holes
    without recording the pair, which is exactly why it is judged on the
    DELTA), so a hole-only refusal that said "pads ... see the pairs above"
    named the wrong channel and pointed at output that is not printed in
    that case.

    `oob` (#1241): parts this seed placed whose pad copper reaches past the
    board outline -- the measure check_assembly gates on. #975's floor
    fallback keeps such a seat rather than leave the connector unseated, and
    nothing after stage 1 charged it, so the seed exited 0 on a board
    check_assembly calls NOT BUILDABLE.

    `contained` / `courtyard` (#1258): `(a, b)` pairs this seed placed that
    check_assembly gates on -- a drawn body inside another's, and a
    courtyard interpenetration past its blocking floors. Stage 1 keeps an
    edge seat that crowds a placed courtyard when no rung clears it, and
    defers that overlap to "the courtyard budget and check_assembly"; nothing
    here charged it, so glasgow_revC's pile seeded J3's body 71% inside SW1's
    and exited 0 on a board check_assembly calls NOT BUILDABLE.
    """
    if not (unseated or own or my_pads or hole_delta or band or oob
            or contained or courtyard or pad_stacks):
        return None
    tail = " It was still written, for inspection."
    if unseated:
        # #1099: NAME them. Run 36's seed exited 4 with this line and no
        # refs, the agent read "grade errors" and routed a board with C20
        # still in the staging pile. An unseated part is not on the board.
        names = (sorted(unseated)
                 if isinstance(unseated, (list, tuple, set, frozenset))
                 else [])
        shown = ', '.join(names[:12]) + (f" ... +{len(names) - 12} more"
                                         if len(names) > 12 else '')
        if not names:
            return ("place_seed: the seed does NOT satisfy its intent -- see "
                    "the errors above." + tail)
        return (f"place_seed: {len(names)} part(s) UNSEATED -- left where "
                f"they came in or staged below the board, and NOT placed: "
                f"{shown}. The seed does NOT "
                f"satisfy its intent -- seat them (--repair, or "
                f"place_pose.py) before routing."
                + (" There are grade errors above as well." if own else '')
                + tail)
    if own:
        return ("place_seed: the seed does NOT satisfy its intent -- see the "
                "errors above." + tail)
    ch = []
    if my_pads:
        ch.append("pads closer than their clearance (the pairs are named "
                  "above)")
    if hole_delta:
        ch.append(f"{hole_delta} hole conflict(s) the board did not come in "
                  f"with")
    if band:
        ch.append(f"pad copper in a rule-area keep-out band on "
                  f"{', '.join(sorted(band))}, where no track can reach it")
    if oob:
        ch.append(f"pad copper past the board outline on "
                  f"{', '.join(sorted(oob))}, which can be neither assembled "
                  f"nor routed")

    def _pairs(rows):
        return ', '.join(f"{a} <-> {b}" for a, b in rows)
    if contained:
        ch.append(f"a part's drawn body inside another's on "
                  f"{_pairs(contained)}, which cannot be assembled")
    if courtyard:
        ch.append(f"courtyards interpenetrating past check_assembly's "
                  f"blocking floors on {_pairs(courtyard)}")
    if pad_stacks:
        ch.append(f"physically intersecting pads on {_pairs(pad_stacks)}, "
                  f"which cannot be assembled")
    return ("place_seed: the seed satisfies its intent but leaves "
            + " and ".join(ch) + "." + tail)


def main():
    import routing_defaults as defaults
    from placement.cli_gates import add_intent_arg

    p = argparse.ArgumentParser(
        description="Intent-driven initial placement for an unplaced board.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog="""
Examples:
  python place_seed.py board.kicad_pcb seed.kicad_pcb --intent floorplan.json
  python place_seed.py board.kicad_pcb seed.kicad_pcb --intent fp.json --seed 3
""")
    p.add_argument("input_file", help="Input KiCad PCB (unplaced parts + outline)")
    p.add_argument("output_file", help="Output board with the seeded placement")
    add_intent_arg(p, required=True, extra=(
        "Here it is also the CONSTRUCTION source for the seed and the "
        "acceptance gate the emitted seed is graded against."))
    p.add_argument("--seed", type=int, default=0,
                   help="Packing-order/jitter seed; same seed reproduces byte "
                        "for byte (default: 0)")
    p.add_argument("--group-by", default="auto",
                   help="Block sources for resolving the intent's `group` "
                        "references (default: auto = kicad,sheet)")
    p.add_argument("--ignore-nets", nargs="+", default=None, metavar="NET",
                   help="Net patterns excluded from the polish's airwire "
                        "scoring (plane-routed rails)")
    p.add_argument("--clearance", type=float, default=None)
    p.add_argument("--board-edge-clearance", type=float, default=None)
    p.add_argument("--grid-step", type=float, default=defaults.GRID_STEP)
    p.add_argument("--max-displacement", type=float, default=3.0,
                   help="Polish displacement cap in mm (default: 3.0)")
    p.add_argument("--no-polish", action="store_true",
                   help="Skip the quench polish; emit the raw packed seed")
    p.add_argument("--corridor-weight", type=float, default=0.0, metavar="W",
                   help="Price the length each foreign airwire cuts through "
                        "the intent's health.bus_corridors during the polish, "
                        "at W per mm. 0 = off (default). See "
                        "place_portfolio.py --corridor-weight")
    p.add_argument("--force", action="store_true",
                   help="Re-seed a board that already looks placed. The "
                        "existing placement is DISCARDED; to explore around "
                        "it instead, use place_portfolio.py")
    p.add_argument("--anchors-first", action="store_true",
                   help="Seed the ANCHOR tier (pad-extent >= the P75 "
                        "threshold, the same tiering reconstruct uses) by "
                        "descending extent BEFORE any small part -- the "
                        "default queue is pin-count descending, which seeds "
                        "a large low-pin connector late, after the smalls "
                        "claimed its space. The smalls are parked as "
                        "non-obstacles either way (the existing exclude "
                        "mechanism); this changes only WHO goes first "
                        "(run-4 C)")
    p.add_argument("--rotate-by-facing", action="store_true",
                   help="Among the rotations that fit, seat the one that leaves "
                        "the fewest connected pads on a row facing the board "
                        "outline with nothing beyond (placement.edge_facing, "
                        "the same number placement_score reports). OFF by "
                        "default, and measured: tests/test_placement_ab.py "
                        "REJECTED it as a default on three boards (fewer "
                        "pads face the edge, more crossings and pin-order "
                        "inversions). Opt in when that trade is the one you "
                        "want; a tie keeps the input rotation first.")
    p.add_argument("--diagonal-rotations", action="store_true",
                   help="Also try the 45-degree lattice (#1099): a part that "
                        "fits at no 90-degree angle at any clearance step "
                        "gets a second pass at 45/135/225/315 relative to its "
                        "current angle, and a decoupling cap on a chip seated "
                        "off the 90-degree lattice tries the chip's angles "
                        "first. A part that fits orthogonally seats exactly "
                        "as it would without this. OFF by default: "
                        "tests/test_placement_ab.py measured it inert on all "
                        "five tracked boards it was tried on. Use it when "
                        "the design's reference placement is diagonal.")
    p.add_argument("--decap-claim-after-ics",
                   action=argparse.BooleanOptionalAction, default=None,
                   help="Stage 3.5 (#1105): once the centroid stage has seated "
                        "the owner ICs the per-supply-pin decap stage (2.5) "
                        "found unplaced -- every IC on a pile or a flat board "
                        "-- claim their decaps at their supply pins, before "
                        "the caps' own centroid turn. ICs seat exactly as "
                        "without it. Passed, it runs on any input and keeps "
                        "every seat it finds (the after-ics variant). "
                        "Omitted, it is ON when the input board is a pile, "
                        "undoing a seat that lands past "
                        "decaps.max_distance_mm (the within-limit variant, "
                        "measured on seven piles: it pulls decaps in at some "
                        "cost in wire length), and OFF otherwise -- the "
                        "corpus A/B rejected it on placed boards "
                        "(DECAP_CLAIM_AFTER_ICS_DEFAULT). "
                        "--no-decap-claim-after-ics turns it off on a pile; "
                        "JSON_SUMMARY.decap_stage.late says what it did, "
                        "which variant ran and why.")
    p.add_argument("--evict-depth", type=int, default=0, choices=(0, 1, 2),
                   metavar="N",
                   help="Eviction rung (#630, #699). At every depth a part "
                        "with NO legal pose gets a census of its seated "
                        "neighbours (JSON_SUMMARY no_pose_blockers: how many "
                        "poses lifting each one would free). 0 (default) "
                        "moves nothing. 1 evicts the neighbour that frees "
                        "the most, seats the part, then re-seats the "
                        "neighbour (inside its own zone) with the part in "
                        "place; the trade is kept only if both seats are "
                        "legal against every seated part and the seated "
                        "board's overlap count did not rise, else both parts "
                        "are put back and the revert is recorded. 2 also "
                        "censuses PAIRS when no single lift frees a pose, "
                        "and trades the best pair under the same rule -- at "
                        "most 16 of the pairs its 8 candidates form, so it "
                        "costs nothing on a part a single lift already "
                        "solves. APPLIES TO --reseat TOO, and there it "
                        "relaxes that pass's contract: --reseat normally "
                        "holds every part outside its scope fixed, and a "
                        "depth >= 1 lets it trade one out. Those parts are "
                        "named in the JSON's `evicted` and in a NOTE, and "
                        "the pass additionally refuses any trade that raised "
                        "the board's stack count or overlap area. Parts "
                        "locked in the file or by the intent's must_lock, "
                        "and declared edge connectors, are never evicted; a "
                        "blocker's own blocker is not chased, at either "
                        "depth, and there is one trade per part. Only fires "
                        "on a part that was going to be reported unseated. "
                        "Opt-in until an A/B row on three boards exists")
    p.add_argument("--anchor-rounds", type=int, default=1,
                   help="With --anchors-first: gated re-seat passes after "
                        "the first full placement (default 1 = none). Each "
                        "round re-seats anchors then smalls at their partner "
                        "centroids over the FULL placement and keeps the "
                        "round only if the legality/hpwl gate tuple does not "
                        "worsen; stops early when a round moves nothing")
    p.add_argument("--repair", action="store_true",
                   help="Violation-driven minimal-move repair of a PLACED "
                        "board: only parts violating the intent or pad/hole "
                        "legality move, worst first, each seated nearest its "
                        "current pose with an escalating displacement cap. "
                        "The opposite contract of --force")
    p.add_argument("--repair-decaps", action="store_true",
                   help="With --repair (#1066): also seat each cap a "
                        "decap_distance / decap_pin_distance error charges "
                        "at its IC's pin -- the nearest legal pose within the "
                        "rule's limit of that pin (then twice it), kept only "
                        "when that finding is gone, no finding is new or "
                        "worse, and the move is proportionate. Off by "
                        "default: without it a decap violator is not moved, "
                        "and is reported unresolved")
    p.add_argument("--body-model", action="store_true",
                   help="#1182: seat, polish, repair and re-seat on the "
                        "occupancy check_assembly grades courtyards on "
                        "(courtyard, else the drawn .Fab body, each united "
                        "with the pads) instead of courtyard-else-pad-box. "
                        "Changes the neighbour spacing only: zones, keep-outs, "
                        "edge claims and the board term keep the rect the "
                        "floorplan grade reads. For a library that draws "
                        "bodies and no courtyards (One-Air-Max: 197 of 204 "
                        "parts), where pad boxes let bodies overlap. Off by "
                        "default: measured on tests/test_placement_ab.py's "
                        "body-seed-* rows it costs wirelength or an intent "
                        "error on every board")
    p.add_argument("--baseline", metavar="BOARD", default=None,
                   help="#1182: with --repair, charge the parts in "
                        "check_assembly's GATING courtyard pairs -- the "
                        "blocking pairs with a member moved against BOARD, "
                        "the same set `check_assembly --baseline BOARD` "
                        "gates -- and re-grade them after the moves. Without "
                        "it --repair reports the courtyard census and "
                        "charges nothing, as check_assembly gates nothing")
    p.add_argument("--reseat", nargs="*", default=None, metavar="REF",
                   help="LIFT the named parts and re-seat them FROM SCRATCH "
                        "at their net centroids, holding every other part "
                        "fixed as an obstacle. With no REF the scope is the "
                        "off-outline pad-CENTRE census "
                        "(reconstruct.damage_witnesses), which is zero on all "
                        "33 corpus boards -- so a bare --reseat on a healthy "
                        "board is a no-op that exits 0. Unlike --repair, the "
                        "part's CURRENT POSE IS NOT THE SEARCH CENTRE: a part "
                        "30mm from where it belongs carries no information "
                        "about where it belongs, and --repair's cap ladder "
                        "tops out at 5mm from the wrong centre. REF accepts "
                        "fnmatch globs. Any edge_connector declaration on a "
                        "scope ref is DROPPED (the band was measured off the "
                        "pose being discarded). Composes with --repair and "
                        "runs BEFORE it. Judge it on witnesses_after, not on "
                        "how far anything moved")
    p.add_argument("--reseat-region", nargs=4, type=float, action="append",
                   default=None, metavar=("X0", "Y0", "X1", "Y1"),
                   help="Name the reseat scope by GEOMETRY instead of by ref: "
                        "every part with a pad in the rectangle X0 Y0 X1 Y1 "
                        "(board mm, half-open on X1/Y1) joins the scope. "
                        "Repeatable; unions with any --reseat REF. This is "
                        "#459's 'a way to name a REGION rather than a ref "
                        "list', whose other half -- a gate that can accept an "
                        "on-board part -- landed as #698. "
                        "`check_pockets` prints a ready-made rectangle for "
                        "its top cold region. IT IS SCOPE NAMING, NOT AIMING: "
                        "nothing in the seeder aims at the rectangle you pass "
                        "-- a lifted part goes to its declared zone, its edge "
                        "band, its owner's pin cluster if it is a decap, else "
                        "its net centroid (else the board centre when it has "
                        "no placed partner) -- so passing an EMPTY region "
                        "moves nothing INTO it. Declaring the rectangle as an "
                        "intent block `zone` is what makes it a destination. "
                        "Resolves "
                        "through placement.utility.refs_in_rect, the same "
                        "call check_pockets names its windows with, so the "
                        "rectangle cannot mean two different sets of parts")
    p.add_argument("--reseat-min-gain", type=float, default=0.0, metavar="MM",
                   help="With --reseat REF (an EXPLICIT scope): the smallest "
                        "wirelength win, in mm, that counts as a re-seat. 0 "
                        "(the default) means any strict win. It gates the "
                        "MILLIMETRE basis only -- the scope's own HPWL, which "
                        "is where a sideways shuffle can score. The "
                        "intent-violation, blocking-pair and stack bases are "
                        "COUNTS, whose smallest meaningful gain is one whole "
                        "defect: one number compared against both currencies "
                        "would be asserting an exchange rate between half a "
                        "millimetre of wire and half a keep-out violation. "
                        "Inert on the AUTO scope (bare --reseat), whose rule "
                        "is unchanged. JSON_SUMMARY accept_basis reports every "
                        "basis, whether this applied to it, and by how much "
                        "each one missed")
    p.add_argument("--dry-run", action="store_true",
                   help="With --repair/--reseat: print the move list and "
                        "grades, write nothing")
    args = p.parse_args()

    # Run-7 S1 / run-13 F6: unset floors come from the BOARD, not a constant.
    # A fixed 0.25 on a board declaring 0.2 measured 34% more shortfall and
    # double the oob count -- and these tools VETO candidate moves on it, so a
    # wrong floor steers the search, it does not merely mis-report.
    from list_nets import board_floor_knobs
    args.clearance, args.board_edge_clearance, _knobs = board_floor_knobs(
        args.input_file, args.clearance, args.board_edge_clearance)
    print(f"legality at clearance {args.clearance} "
          f"({_knobs['clearance']['source']}), edge {args.board_edge_clearance} "
          f"({_knobs['board_edge_clearance']['source']})")
    # #459: a region is an EXPLICIT scope that stands on its own, so it turns
    # --reseat on without the flag being typed. Normalised before every check
    # below, so `--reseat-region ... --dry-run` is not rejected by a rule that
    # only knows about --reseat.
    if args.reseat_region:
        for _r in args.reseat_region:
            if _r[2] <= _r[0] or _r[3] <= _r[1]:
                p.error("--reseat-region takes X0 Y0 X1 Y1 with X1>X0 and "
                        "Y1>Y0 (board mm); got %g %g %g %g" % tuple(_r))
        if args.reseat == []:
            # #698 gave the two scopes DIFFERENT acceptance policies: an
            # explicit scope is graded on its own terms, the AUTO damage-
            # witness scope on 'the off-board amount strictly improved'.
            # Silently picking one of the two is how that distinction gets
            # lost, so a bare --reseat beside a region is a usage error rather
            # than a quiet merge.
            p.error("--reseat-region is an EXPLICIT scope and a bare --reseat "
                    "is the AUTO damage-witness scope; #698 grades them by "
                    "different rules, so they do not combine. Use "
                    "--reseat-region on its own (it implies an explicit "
                    "--reseat), or name refs: --reseat REF ... "
                    "--reseat-region X0 Y0 X1 Y1")
        if args.reseat is None:
            args.reseat = []          # explicit; the refs come from the rects
    if (args.repair or args.reseat is not None) and args.force:
        p.error("--repair/--reseat and --force are mutually exclusive (they "
                "move only the parts that need it; force re-derives "
                "everything)")
    if args.repair_decaps and not args.repair:
        p.error("--repair-decaps only applies to --repair")
    if args.baseline is not None:
        # #1182: only --repair reads it, and an unreadable one would leave the
        # courtyard gate unarmed with nothing said.
        if not args.repair:
            p.error("--baseline only applies to --repair")
        if not os.path.isfile(args.baseline):
            p.error(f"--baseline {args.baseline}: no such board file")
    if args.dry_run and not (args.repair or args.reseat is not None):
        p.error("--dry-run only applies to --repair / --reseat")
    if args.reseat_min_gain and args.reseat is None:
        p.error("--reseat-min-gain only applies to --reseat")
    if args.reseat_min_gain < 0:
        p.error("--reseat-min-gain is a magnitude in mm; negative is not a "
                "looser threshold, it is a typo")
    if args.reseat_min_gain and args.reseat == [] and not args.reseat_region:
        # An inert knob says so, rather than reading as a threshold that
        # happened to find nothing wrong (cli_gates' own disclosure rule).
        print("--reseat-min-gain is inert on the AUTO scope: that rule is "
              "'the off-board amount strictly improved', which this does not "
              "gate", file=sys.stderr)

    try:
        from redo_record import record_invocation
        record_invocation()
    except Exception:
        pass

    import random
    from kicad_parser import parse_kicad_pcb
    from placement import floorplan, seeder
    from placement.groups import GroupError, parse_sources
    from placement.placement_state import UNPLACED_EXIT, assess_placement
    from placement.portfolio import copy_siblings
    from placement.writer import write_placed_output

    try:
        sources = parse_sources(args.group_by)
    except GroupError as exc:
        p.error(str(exc))
    try:
        intent = floorplan.load_intent(args.intent)
    except (OSError, ValueError) as exc:
        print(f"cannot load intent {args.intent}: {exc}", file=sys.stderr)
        return 2

    print(f"Loading {args.input_file}...")
    pcb = parse_kicad_pcb(args.input_file)
    if pcb.board_info.board_bounds is None:
        print("place_seed: this board has no Edge.Cuts outline. The outline "
              "is spec-owned -- draw it (or have the repo's seeder write it "
              "from the spec) before seeding a placement.", file=sys.stderr)
        return UNPLACED_EXIT
    st = assess_placement(pcb, args.input_file)
    if st.has_copper:
        print(f"place_seed: this board carries {st.copper_carried}; seeding "
              f"moves footprints and would strand every track. Seed the "
              f"unrouted board.", file=sys.stderr)
        return UNPLACED_EXIT
    # #959 (#998): the plan, checked against itself and the board BEFORE the
    # first write. Run 29 found its zone plan's errors at lap 5 because the
    # only check ran after the seed had been written.
    try:
        _plan_found, _plan_meas = floorplan.plan_check(
            intent, pcb, args.input_file, group_sources=sources or (),
            clearance=args.clearance,
            board_edge_clearance=args.board_edge_clearance)
    except floorplan.UntrustworthyOutline:
        _plan_found, _plan_meas = [], {}
    # Only the findings the seeder has no per-member answer for refuse
    # here (`PLAN_SEED_REFUSES` says which and why); the rest are printed.
    _plan_err = [v for v in _plan_found if v.severity == floorplan.ERROR
                 and v.rule in floorplan.PLAN_SEED_REFUSES]
    for _v in _plan_found:
        print(f"  PLAN [{'ERROR' if _v.severity == floorplan.ERROR else 'warn'}]"
              f" {_v.rule}: {_v.message}")
    if _plan_err and not (args.repair or args.reseat is not None):
        print(f"place_seed: the zone plan is refused before anything is "
              f"written -- {len(_plan_err)} finding(s) no arrangement can "
              f"satisfy. Fix the plan and re-run; "
              f"`check_floorplan.py {args.input_file} --intent {args.intent} "
              f"--plan-only` checks it without seeding.", file=sys.stderr)
        print("JSON_SUMMARY: " + json.dumps({
            'refused': 'plan_check', 'exit_code': PLAN_REFUSED_EXIT,
            'output': None, 'written': False,
            'plan_findings': [_v.to_dict() for _v in _plan_found],
            'plan_measured': _plan_meas}, sort_keys=True, default=str))
        return PLAN_REFUSED_EXIT
    if args.repair or args.reseat is not None:
        import math as _math
        import tempfile
        if st.unplaced:
            print("place_seed: --repair/--reseat need a PLACED board (this "
                  "one is unplaced -- seed it instead).", file=sys.stderr)
            return UNPLACED_EXIT
        summary = {'dry_run': args.dry_run,
                   'output': None if args.dry_run else args.output_file,
                   # #975: filled by whichever pass seats an edge part below.
                   'edge_floor_fallback': {},
                   # #1241: likewise.
                   'edge_band_contradiction': {}}

        # Both passes stage into a temp dir and the finished board is copied
        # to the output path once, at the end. That keeps --dry-run honest
        # (--reseat then --repair previews the repair against the RE-SEATED
        # board, which is what the real run would do) and keeps the output
        # path from ever holding a half-finished result (run-7 A11).
        _stage = tempfile.TemporaryDirectory()
        cur, cur_pcb = args.input_file, pcb
        exit_rc = 0
        # Every move either pass applied, keyed by ref, later passes winning
        # key by key. The staged writes happen outside any regime, so this --
        # not the temp files -- is what the delivery row claims (#973).
        delivered_moves = {}

        def _advance(moves, tag):
            """Apply `moves` onto a fresh staged board; advances cur/cur_pcb."""
            nonlocal cur, cur_pcb
            if not moves:
                return
            nxt = os.path.join(_stage.name, f'{tag}.kicad_pcb')
            write_placed_output(cur, nxt, moves)
            copy_siblings(cur, nxt)
            cur = nxt
            cur_pcb = parse_kicad_pcb(cur)
            from placement.provenance import accumulate_moves
            accumulate_moves(delivered_moves, moves)

        reseat = None
        if args.reseat is not None:
            # `nargs='*'`: bare --reseat is [] and means AUTO scope; None is
            # the flag being absent.
            _refs = list(args.reseat or ())
            _selector = None
            if args.reseat_region:
                # #459's "a way to name a REGION rather than a ref list".
                # Resolved HERE, at the CLI layer, into the ordinary `refs`
                # argument -- never by inventing a new scope_source. The
                # acceptance policy in seeder.reseat_accept switches on
                # `scope_source != 'explicit'` by string equality, so a
                # 'region:...' source would drop every region re-seat into the
                # auto:oob-strict policy, which a legal on-board part can
                # never satisfy: the pass would refuse everything and look
                # broken rather than wrong.
                #
                # refs_in_rect is the same call check_pockets names its own
                # windows with, so the rectangle it prints and the rectangle
                # this lifts cannot mean two different sets of parts.
                from placement.utility import refs_in_rect
                _hits = []
                #: A typed --reseat opts into glob semantics; a GEOMETRIC
                #: selection did not. `reseat_scope` runs every ref through
                #: fnmatch, so a literal reference carrying glob
                #: metacharacters -- `D[1]` -- would resolve to `D1` and then
                #: report "matches no reference on this board". Escape them.
                from placement.utility import literal_ref_glob as _literal
                for _r in args.reseat_region:
                    _in = refs_in_rect(cur_pcb, tuple(_r))
                    print("  region [%g,%g]-[%g,%g]: %d part(s)%s"
                          % (_r[0], _r[1], _r[2], _r[3], len(_in),
                             ('  ' + ', '.join(_in[:12])
                              + (' ...' if len(_in) > 12 else ''))
                             if _in else ''))
                    _hits.extend(_in)
                _region_refs = sorted(set(_hits))
                if not _region_refs:
                    # A result, not a failure. It goes THROUGH reseat_scope on
                    # the explicit branch rather than returning here: an early
                    # return skipped the output board, the JSON summary and the
                    # whole --repair pass, so `--repair --reseat-region <empty>`
                    # exited 0 having produced nothing. `--reseat ZZ99` is the
                    # same event -- an explicit scope that resolved to zero
                    # refs -- and seeder's own `_empty()` already handles it,
                    # returning the full schema so a reader can tell "the
                    # census found nothing" from "no census ran".
                    print("  region(s) contain no part; the scope is empty. "
                          "This is a RESULT, not a failure -- an empty region "
                          "is exactly what check_pockets ranks.")
                _refs.extend(_literal(r) for r in _region_refs)
                _selector = 'region:' + ';'.join(
                    # Full precision, not %g: this string is the audit trail
                    # for which rectangle was resolved, and 6 significant
                    # digits turns 142.8125 into 142.812, which need not
                    # re-resolve the same parts.
                    '%r,%r,%r,%r' % tuple(_r) for _r in args.reseat_region)
                _refs = sorted(set(_refs))
            reseat = seeder.reseat_scope(
                cur_pcb, cur, intent,
                # `[]` is NOT `None`: an explicit scope that resolved to
                # nothing must stay explicit, because `reseat_accept` switches
                # policy on `scope_source != 'explicit'` and `None` is the AUTO
                # damage-witness scope under a different acceptance rule.
                refs=(_refs if (args.reseat_region or _refs) else None),
                group_sources=sources,
                clearance=args.clearance,
                board_edge_clearance=args.board_edge_clearance,
                grid_step=args.grid_step, seed=args.seed,
                # The same flag, not a second one: it was parsed and
                # silently ignored on this path (#699).
                evict_depth=args.evict_depth,
                min_gain=args.reseat_min_gain,
                decap_claim_after_ics=args.decap_claim_after_ics,
                body_model=args.body_model)
            for note in reseat['notes']:
                print(f"  NOTE: {note}")
            # Over the SCOPE only: the line prints it as "{n} re-seated
            # (max X mm)", and `n` deliberately excludes the parts the
            # eviction rung moved, so measuring over both mixes the two
            # counts the engine went to the trouble of separating.
            _scope = set(reseat['scope'])
            _rmax = 0.0
            for mv in reseat['moves']:
                if mv['reference'] not in _scope:
                    continue
                fp = cur_pcb.footprints.get(mv['reference'])
                if fp is not None:
                    _rmax = max(_rmax, _math.hypot(mv['new_x'] - fp.x,
                                                  mv['new_y'] - fp.y))
            if _selector:
                # A SEPARATE key. Overloading scope_source is what would have
                # broken the acceptance policy switch, so the provenance of
                # the scope is reported beside it rather than inside it.
                #
                # The split is over the RESOLVED scope, not over the argument
                # lists: `len(args.reseat)` counts PATTERNS (`--reseat 'U*'`
                # is one), and a named ref that also lies in the region would
                # be counted twice, so the two numbers did not add up to the
                # scope they described.
                _named = set(reseat['scope']) - set(_region_refs)
                _both = set(reseat['scope']) & set(_region_refs)
                print(f"  scope_selector: {_selector} "
                      f"({len(_both)} of {len(reseat['scope'])} in scope came "
                      f"from the region, {len(_named)} from --reseat)")
            print(f"Reseat ({reseat['scope_source']}): "
                  f"{len(reseat['scope'])} in scope, "
                  f"{len(reseat['reseated'])} re-seated "
                  f"(max {_rmax:.2f}mm), {len(reseat['unseated'])} unseated, "
                  f"{len(reseat['refused'])} refused, "
                  f"{len(reseat.get('evicted') or [])} evicted; "
                  f"OFF-OUTLINE PARTS {len(reseat['witnesses_before'])} -> "
                  f"{len(reseat['witnesses_after'])}"
                  + ('' if reseat['accepted'] else '  [GATE REFUSED]'))
            print(f"  gate {reseat['gate_before']} -> {reseat['gate_after']}")
            # #698: WHICH scope-relevant term carried the pass, or -- on a
            # refusal -- what every basis measured. A verdict with no basis is
            # how this pass came to refuse on a term the operator never asked
            # about for a whole release.
            _ab = reseat.get('accept_basis') or {}
            # #1068: `intent` is labelled with the rules it counts, so
            # `intent 0->0` cannot read as a measurement of the WHOLE intent
            # while the grade below prints errors of a rule the count never
            # had.
            _ir = ','.join(_ab.get('intent_rules') or ()) or 'none declared'

            def _label(term):
                return f"intent[{_ir}]" if term == 'intent' else term
            if _ab.get('fired'):
                _t = next((t for t in _ab.get('terms') or []
                           if t['term'] == _ab['fired']), {})
                print(f"  accepted on {_label(_ab['fired'])}: "
                      f"{_t.get('before')} -> {_t.get('after')} "
                      f"({_t.get('units')}); {_ab.get('policy')}")
            elif _ab.get('policy') == 'explicit:one-term-strict':
                # "would have fired", never "no basis fired": on a safety or
                # licence refusal the top-level `fired` is None by design while
                # a term still carries `first`, and printing "no basis fired"
                # then contradicts the record right beside it.
                _first = next((t['term'] for t in (_ab.get('terms') or [])
                               if t.get('first')), None)
                print(("  refused despite " + _first + " improving: "
                       if _first else "  no basis improved: ") + ", ".join(
                    f"{_label(t['term'])} {t['before']}->{t['after']}"
                    for t in (_ab.get('terms') or [])))
            summary.update({
                'reseat': True,
                'scope': reseat['scope'],
                'scope_source': reseat['scope_source'],
                # #459: how the scope was NAMED, beside (never inside) what
                # policy graded it. None when refs were typed directly.
                'scope_selector': _selector,
                'reseated': len(reseat['reseated']),
                'reseated_refs': reseat['reseated'],
                'unseated': reseat['unseated'],
                'no_pose_blockers': reseat.get('no_pose_blockers') or {},
                'no_pose_verdict': reseat.get('no_pose_verdict') or {},
                # Parts moved OUTSIDE the declared scope by the eviction
                # rung. Empty at depth 0, which is the default.
                'evicted': reseat.get('evicted') or [],
                'no_pose_census': reseat.get('no_pose_census') or {},
                'evictions': reseat.get('evictions', 0),
                'evictions_reverted': reseat.get('evictions_reverted', 0),
                'refused': reseat['refused'],
                'edge_bands_dropped': reseat['edge_bands_dropped'],
                # THE load-bearing number: it is the one that predicts
                # routability. `reseated` counts moves, which is effort.
                'witnesses_before': len(reseat['witnesses_before']),
                'witnesses_after': len(reseat['witnesses_after']),
                'witnesses_after_refs': reseat['witnesses_after'],
                'gate_before': reseat['gate_before'],
                'gate_after': reseat['gate_after'],
                'accepted': reseat['accepted'],
                # #698: the whole basis record, not just the winner -- a basis
                # that measured nothing and a basis that measured no change
                # must not look alike to a reader of the summary either.
                'accept_basis': reseat.get('accept_basis'),
                'reseat_min_gain': args.reseat_min_gain,
                'reseat_max_move_mm': round(_rmax, 3),
            })
            summary['edge_floor_fallback'].update(
                reseat.get('edge_floor_fallback') or {})
            summary['edge_band_contradiction'].update(
                reseat.get('edge_band_contradiction') or {})
            _advance(reseat['moves'], 'reseat')
            if reseat['edge_bands_dropped']:
                # Grade against what the pass actually honoured. Keeping the
                # dropped declarations would charge the repair for repairing:
                # a part brought home from 160mm out then reads "sits nearest
                # the west edge but is declared on the east edge".
                intent = reseat['intent_used']
                print(f"  (final grade excludes the "
                      f"{len(reseat['edge_bands_dropped'])} dropped edge "
                      f"declaration(s): a band measured off a discarded pose "
                      f"is not a spec to grade the homecoming against)")
            if reseat['unseated'] or reseat['refused'] \
                    or not reseat['accepted']:
                exit_rc = 4

        result = None
        if args.repair:
            result = seeder.repair_placement(
                cur_pcb, cur, intent, group_sources=sources,
                clearance=args.clearance,
                board_edge_clearance=args.board_edge_clearance,
                grid_step=args.grid_step,
                repair_decaps=args.repair_decaps,
                baseline_file=args.baseline,
                body_model=args.body_model)
            for note in result['notes']:
                print(f"  NOTE: {note}")
            max_move = 0.0
            for mv in result['moves']:
                fp = cur_pcb.footprints.get(mv['reference'])
                if fp is not None:
                    max_move = max(max_move, _math.hypot(mv['new_x'] - fp.x,
                                                         mv['new_y'] - fp.y))
            # #1193: `unrepairable` is two populations. A PINNED one is
            # locked (file, --lock, fixed pose) -- the pinned-part contract
            # in this module's docstring: reported, not a gate failure (but
            # see pad copper off the board, below). A FAILED one is a free
            # violator no seat could place: exit 4.
            _pinned = list(result.get('unrepairable_pinned') or [])
            _failed = list(result.get('unrepairable_failed') or [])
            # ...except pad copper past the outline, where a LOCK IS NO
            # WAIVER, as in the seed gate (#1241): placement stamps its own
            # locks, so a lock would launder an earlier lap's off-board seat,
            # and check_assembly, which this answers to, exempts none
            # (#1096). Graded by its gating measure on the board the repair
            # started from -- a pinned part does not move.
            _pinned_oob: list = []
            if _pinned:
                from placement.legality import grade_pad_legality as _gpl
                _gating = set(_gpl(
                    cur_pcb, args.clearance,
                    edge_margin=args.board_edge_clearance,
                    pcb_file=cur).get('oob_pad_copper_gating_refs') or ())
                _pinned_oob = [r for r in _pinned if r in _gating]
            print(f"Repair: {len(result['violators'])} violator(s), "
                  f"{len(result['repaired'])} repaired "
                  f"({len(result['moves'])} moved, max {max_move:.2f}mm), "
                  f"{len(result.get('unresolved') or [])} unresolved, "
                  f"{len(result['unrepairable'])} unrepairable"
                  + (f" ({len(_pinned)} pinned: {', '.join(_pinned)} -- "
                     f"locked, reported"
                     + (", not a gate failure)" if not _pinned_oob else
                        f"; {', '.join(_pinned_oob)} with pad copper past "
                        f"the board outline fail the gate -- a lock is no "
                        f"waiver, since placement stamps its own: unlock "
                        f"it, or fix the step that seated it)")
                     if _pinned else ''))
            # #1066: the refs behind every count. `unresolved` was printed and
            # never written, so a caller reading JSON_SUMMARY could not tell
            # a repaired violator from one still carrying its finding. An
            # unresolved ref does NOT set exit 4 -- that code stays reserved
            # for a free violator this tool could not seat
            # (`unrepairable_failed_refs`).
            _unres = list(result.get('unresolved') or [])
            _by_rule: dict = {}
            for _rules in (result.get('unresolved_claims') or {}).values():
                for _rule in _rules:
                    _by_rule[_rule] = _by_rule.get(_rule, 0) + 1
            summary.update({
                'violators': len(result['violators']),
                'repaired': len(result['repaired']),
                'repaired_refs': list(result['repaired']),
                'unresolved': len(_unres),
                'unresolved_refs': _unres,
                'unresolved_by_rule': _by_rule,
                # #1066 (b): what the decap rung did per cap; {} when off.
                'decap_rung': result.get('decap_rung') or {},
                'unrepairable': len(result['unrepairable']),
                # #1193: by ref, split. The count above used to be the only
                # record, with the ref left to a NOTE line.
                'unrepairable_refs': list(result['unrepairable']),
                'unrepairable_pinned_refs': _pinned,
                'unrepairable_failed_refs': _failed,
                # The pinned refs whose pad copper is past the outline: they
                # fail the gate (a lock is no waiver there, as in the seed's
                # `pad_copper_off_board_locked`).
                'unrepairable_pinned_off_board_refs': _pinned_oob,
                'moved_refs': [m['reference'] for m in result['moves']],
                'max_move_mm': round(max_move, 3),
                # #1182: check_assembly's gating courtyard pairs against
                # --baseline, before and after; null without one.
                'courtyard_gating_before': result.get(
                    'courtyard_gating_before'),
                'courtyard_gating_after': result.get(
                    'courtyard_gating_after'),
            })
            summary['edge_floor_fallback'].update(
                result.get('edge_floor_fallback') or {})
            summary['edge_band_contradiction'].update(
                result.get('edge_band_contradiction') or {})
            summary.update({f'{k}_before': v
                            for k, v in result['pad_report_before'].items()})
            _advance(result['moves'], 'repair')
            if _failed or _pinned_oob:
                exit_rc = 4

        if not args.dry_run:
            # A no-op still writes a board: the next step in a chain is handed
            # a path, and "nothing needed doing" must not look like "the tool
            # produced nothing".
            #
            # Written in the stage, then COPIED onto the output inside a
            # recorded delivery (#973). An empty writer call straight to the
            # output recorded a row that claimed nothing and read a temp board
            # no row produced, so every part the passes moved came back
            # unclaimed under an armed regime.
            import shutil
            from placement import provenance
            _final = os.path.join(_stage.name, 'delivered.kicad_pcb')
            write_placed_output(cur, _final, [])
            with provenance.recorded_delivery(
                    args.input_file, args.output_file,
                    list(delivered_moves.values())):
                shutil.copyfile(_final, args.output_file)
            copy_siblings(cur, args.output_file)
            print(f"Delivered {args.output_file}")
            from placement.legality import grade_pad_legality
            pcb_out = parse_kicad_pcb(args.output_file)
            pads_after = grade_pad_legality(pcb_out, args.clearance,
                                            edge_margin=args.board_edge_clearance,
                                            pcb_file=args.output_file)
            graded = floorplan.grade(intent, pcb_out, args.output_file,
                                     group_sources=sources,
                                     clearance=args.clearance,
                                     board_edge_clearance=args.board_edge_clearance)
            own, pinned = _split_pinned(graded, args.output_file, intent, pcb_data=pcb_out)
            _print_grade(own, pinned)
            summary['grade_errors'] = len(own)
            summary['grade_error_rules'] = error_rules(own)
            summary['grade_errors_pinned'] = len(pinned)
            # #974: the same own/pinned lists that decide exit_rc below.
            summary['connector_requirements'] = floorplan.connector_requirements(
                graded, own, pinned,
                bands_dropped=(reseat['edge_bands_dropped']
                               if reseat is not None else None))
            summary['pad_conflicts_after'] = pads_after['pad_conflicts']
            # #697: the requirement each counted pair was graded at, when it
            # sits above args.clearance, so the count is explainable.
            summary['pad_clearance_required'] = pads_after.get('required') or []
            from placement.legality import format_required_clause as _req_cl
            if _req_cl(pads_after):
                print(f"  above the {args.clearance}mm floor: "
                      f"{_req_cl(pads_after)}")
            summary['hole_conflicts_after'] = pads_after['hole_conflicts']
            summary['oob_pad_count_after'] = pads_after['oob_pad_count']
            summary['pad_edge_after'] = pads_after['pad_edge']
            # #1241: pad copper past the outline on the delivered board, by
            # the measure check_assembly gates on -- the seed's gate, which
            # this path lacked: `--repair` on a seed that kept a connector's
            # pads 1.2 mm past the north edge exited 0. A pinned part's copper
            # is charged too -- a lock is no waiver here, as in the repair's
            # own `unrepairable_pinned_off_board_refs`; see `repair_oob_split`.
            _pinned_in = {r for r, f in pcb.footprints.items()
                          if getattr(f, 'locked', False)}
            _pinned_in |= {str(f.get('ref')) for f in
                           (getattr(intent, 'fixed_poses', ()) or ())}
            _oob_c, _oob_p, _oob_u = repair_oob_split(
                pads_after.get('oob_pad_copper_gating_refs'),
                pads_after.get('oob_pad_copper_overrun_mm'),
                _pinned_in, set(delivered_moves), bool(args.repair))
            _pass = 'repair' if args.repair else 're-seat'
            for _rows, _what in (
                    (_oob_c, f"left with pad copper past the board outline "
                             f"by this {_pass}, which can be neither "
                             f"assembled nor routed"),
                    (_oob_p, "(locked yes) in the input, or at a declared "
                             "fixed pose, with pad copper past the board "
                             "outline -- a lock is no waiver, since "
                             "placement stamps its own: unlock it, or fix "
                             "the step that seated it"),
                    (_oob_u, "outside this re-seat's scope with pad copper "
                             "past the board outline -- the board's own, "
                             "reported not charged")):
                if _rows:
                    print(f"  {len(_rows)} part(s) {_what}: "
                          + '; '.join(f"{r} ({mm:.3f}mm past)"
                                      for r, mm in _rows))
            summary['pad_copper_off_board_charged'] = [
                [r, mm] for r, mm in _oob_c]
            summary['pad_copper_off_board_pinned'] = [
                [r, mm] for r, mm in _oob_p]
            summary['pad_copper_off_board_unscoped'] = [
                [r, mm] for r, mm in _oob_u]
            summary['oob_pad_copper_gating_count'] = (
                pads_after.get('oob_pad_copper_gating_count') or 0)
            if _oob_c:
                exit_rc = 4
                print(f"place_seed: the {_pass} leaves pad copper past the "
                      f"board outline on "
                      f"{', '.join(r for r, _mm in _oob_c)}, which can be "
                      f"neither assembled nor routed. It was still written, "
                      f"for inspection.", file=sys.stderr)
            if _oob_p:
                exit_rc = 4
                print(f"place_seed: pad copper past the board outline on the "
                      f"pinned {', '.join(r for r, _mm in _oob_p)} -- a lock "
                      f"is no waiver, since placement stamps its own: unlock "
                      f"it, or fix the step that seated it.", file=sys.stderr)
            # #1258: check_assembly's gating BODY pairs on the delivered
            # board. The repair charges containment by check_assembly's
            # census and re-grades it (#1153), and courtyard pairs against
            # --baseline (#1182), but an unresolved violator does not set
            # exit 4 -- so a repair that could not clear a body inside
            # another's exited 0 on a board check_assembly calls NOT
            # BUILDABLE. Containment is absolute in check_assembly; the
            # courtyard gate is moved-vs-baseline there, and this pass's
            # baseline is --baseline when given, else its own input.
            from placement.legality import moved_refs as _moved_refs
            _cont_d, _cy_d, _stack_d = body_gate_pairs(
                pcb_out, args.output_file, args.clearance, intent,
                include_pad_stacks=True)
            _moved_d = _moved_refs(pcb_out, pcb)
            _cy_moved = (_moved_refs(pcb_out, parse_kicad_pcb(args.baseline))
                         if args.baseline else _moved_d)
            _cont_c, _cont_p, _cont_i = repair_pair_split(
                _cont_d, _pinned_in, _moved_d, bool(args.repair))
            _cy_c, _cy_p, _cy_i = repair_pair_split(
                _cy_d, _pinned_in, _cy_moved, False)
            _stack_c, _stack_p, _stack_i = repair_pair_split(
                _stack_d, _pinned_in, _moved_d, bool(args.repair))
            for _rows, _fmt, _what in (
                    (_cont_c, describe_containment,
                     f"containment pair(s) -- a drawn body inside "
                     f"another's -- left by this {_pass}"),
                    (_cy_c, describe_courtyard,
                     f"courtyard-blocking pair(s) left by this {_pass}, a "
                     f"member moved against "
                     + ("--baseline" if args.baseline else "its input")),
                    (_cont_p, describe_containment,
                     "containment pair(s) between pinned parts (locked "
                     "yes, or a declared fixed pose) -- reported, not a "
                     "gate failure: name the pair in the intent's "
                     "overlap_waivers, or unlock one"),
                    (_cy_p, describe_courtyard,
                     "courtyard-blocking pair(s) between pinned parts -- "
                     "reported, not a gate failure"),
                    (_cont_i, describe_containment,
                     "containment pair(s) outside this re-seat's scope -- "
                     "the board's own, reported not charged"),
                    (_cy_i, describe_courtyard,
                     "courtyard-blocking pair(s) with no member moved -- "
                     "the board's own, reported not charged")):
                if _rows:
                    print(f"  {len(_rows)} {_what}: "
                          + '; '.join(_fmt(q) for q in _rows[:10])
                          + ("" if len(_rows) <= 10 else
                             f" ... and {len(_rows) - 10} more"))
            summary['containment_charged'] = [containment_row(q)
                                              for q in _cont_c]
            summary['containment_pinned'] = [containment_row(q)
                                             for q in _cont_p]
            summary['containment_inherited'] = [containment_row(q)
                                                for q in _cont_i]
            summary['courtyard_blocking_charged'] = [courtyard_row(q)
                                                     for q in _cy_c]
            summary['courtyard_blocking_pinned'] = [courtyard_row(q)
                                                    for q in _cy_p]
            summary['courtyard_blocking_inherited'] = [courtyard_row(q)
                                                       for q in _cy_i]
            if _cont_c or _cy_c or _stack_c:
                exit_rc = 4
                _ch = []
                if _cont_c:
                    _ch.append("a part's drawn body inside another's on "
                               + ', '.join(f"{q.a} <-> {q.b}"
                                           for q in _cont_c))
                if _cy_c:
                    _ch.append("courtyards interpenetrating past "
                               "check_assembly's blocking floors on "
                               + ', '.join(f"{q.a} <-> {q.b}"
                                           for q in _cy_c))
                if _stack_c:
                    _ch.append("physically intersecting pads on "
                               + ', '.join(f"{q.a} <-> {q.b}"
                                           for q in _stack_c))
                print(f"place_seed: the {_pass} leaves " + " and ".join(_ch)
                      + ", which check_assembly calls NOT BUILDABLE. It was "
                        "still written, for inspection.", file=sys.stderr)
            if own:
                exit_rc = 4
        else:
            summary['connector_requirements'] = (
                floorplan.connector_requirements_ungraded('dry-run'))
        _stage.cleanup()
        summary.setdefault('complete', True)
        summary.setdefault('status', 'ok')
        print('JSON_SUMMARY: ' + json.dumps(summary, sort_keys=True,
                                            default=str), flush=True)
        return exit_rc

    # #1165: `seed_scope` is the one answer (rank_rotations and
    # check_floorplan's forecast read it too). A board whose unlocked parts
    # sit off the outline is a seeding target whatever its locked parts do:
    # the skill places and locks the fixed parts FIRST, which widened the
    # spread (s2) and diluted the off-outline share (s3) until `unplaced`
    # read False, and this gate refused the pile as "already PLACED".
    from placement.placement_state import SEED_NONE, SEED_STACKED
    if st.seed_scope == SEED_NONE and not args.force:
        # PARTIALLY unplaced boards (a stacked pile beside real placements --
        # a netlist re-import, or a seeder that pinned only the spec-fixed
        # parts) are a legitimate seeding target, not a refusal: locked parts
        # are treated as authoritative and the pile is what gets placed.
        print("place_seed: this board already looks PLACED. Seeding would "
              "discard that placement; use place_portfolio.py to explore "
              "variations of it, or --force to re-seed anyway.",
              file=sys.stderr)
        return UNPLACED_EXIT
    if st.off_outline and not st.unplaced and not args.force:
        _whole = bool(st.signals.get('s3_outside'))
        _frac = st.outside_fraction if _whole else st.movable_outside_fraction
        print(f"place_seed: {_frac:.0%} of the "
              f"{'' if _whole else 'unlocked '}parts sit off the outline -- "
              f"seeding every unlocked part; the locked ones stand.")

    # Partially unplaced without --force: seed ONLY the stacked pile. The
    # genuinely-placed unlocked parts are someone's work, not this tool's to
    # re-derive; --force widens the scope back to everything unlocked.
    seed_refs = None
    if st.seed_scope == SEED_STACKED and not args.force:
        # SCOPE FOLLOWS THE GATE. `partially_unplaced` is now decided on the
        # SUSPECT subset -- co-located parts that are not markers and not on
        # opposite sides -- so scoping the seed from the full `stacked_refs`
        # would re-seed the very parts the gate had just exonerated. A
        # front/back fiducial pair shares a coordinate BY DESIGN; a run that
        # tripped over one genuine pile would have moved every such pair on the
        # board as a side effect, and nothing downstream would attribute it.
        seed_refs = set(st.stacked_suspect_refs)
        _benign = len(set(st.stacked_refs) - seed_refs)
        print(f"place_seed: partially unplaced -- seeding only the "
              f"{len(seed_refs)} stacked part(s) that look like a pile; the "
              f"rest stand as placed (--force re-seeds everything unlocked)"
              + (f". {_benign} other co-located part(s) are left alone "
                 f"(markers, or opposite sides of the board)" if _benign else ""))
        # ...unless every one of them is (locked yes) IN THE FILE, in which
        # case `seed_from_intent` treats them as authoritatively placed
        # (seeder.py:396-400) and THE PILE CANNOT BE SEEDED AT ALL. Not exotic:
        # this toolchain STAMPS its own locks (seeder.stamp_locked, on
        # place_seed's own output), so a pile created by an earlier seeding run
        # arrives here locked and gets announced as the scope of a run that
        # then cannot touch it.
        #
        # Care with the claim: this is NOT "the run does nothing". The polish
        # pass is on by default and moves plenty -- measured on a 65-part
        # fixture, 41 parts moved while all three piled refs stayed put. That
        # is exactly why refusing is right rather than pedantic: continuing
        # would exit 0 having rearranged two thirds of the board and left the
        # one thing this branch exists to fix untouched.
        _movable = [r for r in sorted(seed_refs)
                    if not getattr(pcb.footprints.get(r), 'locked', False)]
        if not _movable:
            print(f"place_seed: all {len(seed_refs)} of those part(s) are "
                  f"(locked yes) in the file, so the pile CANNOT be seeded -- "
                  f"seed_from_intent treats a file-locked ref as already "
                  f"placed. Continuing would still move other parts (the "
                  f"polish pass is on by default) and exit 0 with the pile "
                  f"exactly as it is, so this refuses instead. Unlock those "
                  f"refs to seed them; --force re-seeds the WHOLE board and "
                  f"discards the existing placement; place_optimize.py is the "
                  f"tool if polish was all you wanted.", file=sys.stderr)
            return UNPLACED_EXIT

    rng = random.Random(f"{args.seed}")
    result = seeder.seed_from_intent(
        pcb, args.input_file, intent, rng, group_sources=sources,
        clearance=args.clearance,
        board_edge_clearance=args.board_edge_clearance,
        grid_step=args.grid_step, seed_refs=seed_refs,
        anchors_first=args.anchors_first,
        anchor_rounds=args.anchor_rounds,
        evict_depth=args.evict_depth,
        # #1172: the pile verdict stage 1 reads to decide whether an edge
        # connector's input angle means anything.
        input_assessment=st,
        rotate_by_facing=args.rotate_by_facing,
        diagonal_rotations=args.diagonal_rotations,
        decap_claim_after_ics=args.decap_claim_after_ics,
        body_model=args.body_model)
    for note in result['notes']:
        print(f"  NOTE: {note}")
    # #1151: a STAGED part has a placement row (it is written off the board)
    # and is still unseated, so it is not counted as seeded.
    print(f"Seeded {placed_count(result)} part(s); "
          f"{len(result['unseated'])} unseated; "
          f"{len(result['lock_refs'])} to lock")
    # #893. A DECLARED rotation that could not be seated is a different fact
    # from a part that merely found no pose, and it is the one the author can
    # act on -- their claim is the reason. Without this the operator saw a
    # generic "no legal pose within any cap" and had no way to know which
    # declaration caused it.
    _rot_unseated = result.get('rotation_unseated') or {}
    if _rot_unseated:
        print(f"  {len(_rot_unseated)} declared rotation(s) could not be "
              f"seated -- the angle is the claim, not a fallback:")
        for _r in sorted(_rot_unseated):
            print(f"    {_r}: declared {_rot_unseated[_r]}")

    write_placed_output(args.input_file, args.output_file,
                        result['placements'])
    # #1151: the parts the seed could not seat whose input pose was not legal
    # against what it seated were moved off the board, and are written there.
    # The polish below holds them: it would otherwise walk them back onto a
    # board their own seat search had already refused.
    _disp = result.get('unseated_disposition') or {}
    _staged = staged_refs(result)
    if _staged:
        print(f"  {len(_staged)} unseated part(s) STAGED off the board, "
              f"not written on top of a neighbour: {', '.join(_staged)}")
    n_locked = seeder.stamp_locked(args.output_file, result['lock_refs'])
    copy_siblings(args.input_file, args.output_file)
    print(f"Stamped (locked yes) on {n_locked} part(s)")

    def _replace_output(moves, suffix):
        """Write `moves` beside the output, then rename it into place.

        The staged write records a row naming `<out><suffix>`, a file that is
        gone a moment later; the rename is what delivers, so the rename is
        recorded against the output itself (#973), before it happens.
        """
        from placement import provenance
        tmp = args.output_file + suffix
        write_placed_output(args.output_file, tmp, moves)
        with provenance.recorded_delivery(args.output_file, args.output_file,
                                          moves):
            os.replace(tmp, args.output_file)

    ratsnest = {}
    if not args.no_polish:
        from placement.quench import quench
        pcb_seeded = parse_kicad_pcb(args.output_file)
        # #1240: the poses as WRITTEN before the polish, read back the way the
        # re-seat below reads the polished board, so the two compare at one
        # quantisation (`result['placements']` holds the unrounded floats).
        _seeded_poses = {r: (f.x, f.y, f.rotation or 0.0)
                         for r, f in pcb_seeded.footprints.items()}
        # #1151: the polish runs as if the STAGED parts were not on the board
        # -- they are not. Held in place but priced, their airwires to the
        # staging row pulled seated parts toward it (phase-1 verifier,
        # StickHub: 15 seated parts moved, hpwl 577 -> 659.5). They stay in
        # the written file, where the polish's moves do not touch them.
        for _r in _staged:
            pcb_seeded.footprints.pop(_r, None)
        # Guidance weights, same as place_portfolio: the seed should be
        # polished by the objective the later steps rank with. Locks ride in
        # from the file (must_lock was just stamped); edge connectors are
        # locked per-call so the polish cannot walk them off their band.
        # #702: edge_claims(), must_lock and the declared zones all now
        # ride in through `intent_gate`, resolved by the ONE function
        # every quenching CLI uses. The edge_claims()-not-edge_connectors
        # filter that used to live here moved with it -- see
        # `floorplan.resolve_intent_gate`, which is the point: a filter
        # that must be remembered at each call site is one that will be
        # forgotten at the next.
        from placement.cli_gates import resolve_intent_gate_for_cli
        _gate, _ = resolve_intent_gate_for_cli(
            intent, pcb_seeded, sources, args.intent)
        placements = quench(
            pcb_seeded, pcb_file=args.output_file,
            max_displacement=args.max_displacement,
            step=1.0, grid_step=args.grid_step, clearance=args.clearance,
            board_edge_clearance=args.board_edge_clearance,
            crossing_penalty=30.0, length_weight=0.3, halo_base=0.5,
            halo_coef=0.15, halo_weight=2.0, edge_halo=2.0, edge_weight=2.0,
            ignore_nets=args.ignore_nets,
            metrics_out=ratsnest, intent_gate=_gate,
            body_model=args.body_model,
            corridor_weight=args.corridor_weight,
            corridor_specs=list((intent.health or {}).get('bus_corridors')
                                or ()) or None)
        if placements:
            _replace_output(placements, '.polish')

    # ---- self-check: the seed must grade clean against its own intent ------
    def _grade():
        pcb_out = parse_kicad_pcb(args.output_file)
        return floorplan.grade(intent, pcb_out, args.output_file,
                               group_sources=sources,
                               clearance=args.clearance,
                               board_edge_clearance=args.board_edge_clearance)

    # #1117: parts the post-polish re-seat below could NOT put back, by ref.
    # Bound before the `try` so the key is present (empty) on every summary
    # from here on, including --no-polish, where the re-seat never runs.
    reseat_declined = {}
    try:
        graded = _grade()
        # The quench has no zone term, so a polish nudge can walk a declared
        # zone member past its tolerance (measured: a crystal load cap,
        # 0.86mm past its zone's edge at one seed). A plain revert to the
        # seeded pose is not enough -- the polish moved NEIGHBORS into that
        # space too (measured: 0.784mm2 of new overlap) -- so the part is
        # RE-SEATED: the seeder's own search, targeted at its seeded pose,
        # constrained to its zone, against the post-polish board.
        # #701: and it has no keep-out term either, so the same nudge can walk
        # a part into a declared keep-out -- on a board this tool's own seeder
        # placed correctly, which then exits 4 against its own intent. Same
        # repair, same reason, one more rule name.
        #
        # #797 adds the third, and it only WORKS because of #797: before the
        # seat predicate had an exclusive-zone conjunct, this re-seat was free
        # to put the stranger straight back into the zone it was moved out of,
        # so listing the rule here would have been a repair that cannot
        # repair. The quench does gate `zone_exclusive` per move (#702), and
        # monotonically, so it can hold a clean seed clean but never fixes a
        # breach that reaches the written board by any other route -- which is
        # what this net is for.
        if not args.no_polish:
            _repairable = ('zone_containment', 'keepout', 'zone_exclusive')
            # #1151: a STAGED part was searched and refused already; it is
            # off the board on purpose and this repair would search it again.
            broke = repairable_refs(graded.errors, _repairable, _staged)
            _rules = sorted({v.rule for v in graded.errors
                             if v.rule in _repairable and v.ref})
            if broke:
                import pose_score
                pcb_cur = parse_kicad_pcb(args.output_file)
                blocks2, _p = floorplan.resolve_blocks(intent, pcb_cur,
                                                       sources)
                # #1117: the declared angles, from the same blocks the zones
                # and the grade use. Without them `_try_place` searched its
                # fallback lattice (the polished angle, then each quarter
                # turn), so this re-seat could turn a part whose rotation the
                # intent declares -- e.g. the `rotation:<ref>` block
                # rank_rotations --write-intent hands to the next seed.
                _declared = floorplan.rotations_for_ref(intent, blocks2)
                st = pose_score.make_state(
                    pcb_cur, args.output_file, clearance=args.clearance,
                    board_edge_clearance=args.board_edge_clearance,
                    grid_step=args.grid_step,
                    # #701: the ONLY seat-predicate call site outside
                    # seeder.py. Without this the re-seat below would be free
                    # to put the part back into a declared keep-out while
                    # fixing its zone.
                    keepouts=intent.keepouts,
                    # #797: and the same for a declared exclusive zone --
                    # without it this repair could move a part out of its
                    # containment breach and straight into somebody's reserved
                    # region, so `place_seed` would exit 4 on a board it had
                    # just repaired. Resolved with `sources`, the same blocks
                    # the grade below uses.
                    exclusive_zones=floorplan.zone_entries(intent, blocks2),
                    # #1182: the same occupancy the seed and polish used.
                    body_model=args.body_model)
                zone_of = {}
                for z in intent.blocks:
                    if z.rect is None:
                        continue
                    for r in blocks2.get(z.name, ()):
                        zone_of.setdefault(r, z)
                seeded_pose = {p['reference']: p for p in result['placements']}
                # #1240: the declared edge claims, seated on their edge first
                # (`reseat_on_edge`), and the grade it asks, built once.
                _edge_claim = {c['ref']: c for c in intent.edge_claims()
                               if c.get('edge')}
                _pg = []

                def _grader():
                    if not _pg:
                        _pg.append(floorplan.PoseGrader(
                            intent, st, blocks=blocks2,
                            clearance=args.clearance,
                            board_edge_clearance=args.board_edge_clearance))
                    return _pg[0]
                fixes = []
                pinned = []
                for ref in broke:
                    z = zone_of.get(ref)
                    sp = seeded_pose.get(ref)
                    # #701: a keep-out violation does NOT imply a zone. The
                    # zone-only version required one and skipped a zone-less
                    # part entirely, which would have left the keep-out half
                    # of this repair silently inert on most boards.
                    if sp is None or ref not in st.parts:
                        continue
                    # A KiCad-LOCKED part is not this repair's to move (#797).
                    # `_try_place` does not consult `locked` -- it is a seat
                    # search, and every OTHER caller filters its candidates
                    # first -- so without this the repair silently relocates a
                    # part the user pinned. Measured on glasgow_revC, which is
                    # what found it: adding `zone_exclusive` to `_repairable`
                    # made the loop reach two locked FIDUCIALS and move them,
                    # FID3 from (122.000, 118.500) to (128.000, 92.500) -- a
                    # 26mm move of an optical alignment target, which is a
                    # manufacturing fact and not a placement opinion.
                    #
                    # The violation is REPORTED instead. A locked part inside
                    # a declared zone is a contradiction between the file and
                    # the intent, and only its author can say which one is
                    # wrong; silently moving the part picks for them.
                    if getattr(st.parts[ref], 'locked', False):
                        pinned.append(ref)
                        continue
                    _claim = _declared.get(ref)
                    _ladder = floorplan.declared_ladder(_claim)
                    # A candidate SET: the angle the polish chose goes first
                    # when it is one of them. Both are inside the
                    # declaration, and the nudge picked it as a strict
                    # improvement; the author's order would discard that for
                    # no reason (#1117's code review: [0, 90] re-seated a part
                    # the polish had turned to 90 back to 0).
                    if _ladder and len(_ladder) > 1:
                        _cur = st.parts[ref].rot % 360.0
                        _ladder = sorted(_ladder, key=lambda c: abs(
                            (c - _cur + 180.0) % 360.0 - 180.0) >= 1e-6)
                    if ref in _edge_claim:
                        _kept = reseat_on_edge(st, ref, _edge_claim[ref], z,
                                               _ladder, _grader(), _repairable)
                        if _kept is not None:
                            for _n in _kept:
                                print(f"  NOTE: {_n}")
                            p2 = st.parts[ref]
                            fixes.append({'reference': ref, 'new_x': p2.x,
                                          'new_y': p2.y,
                                          'new_rotation': p2.rot})
                            continue
                    clr = seeder._try_place(
                        st, ref, sp['new_x'], sp['new_y'], set(),
                        constraint=z.rect if z is not None else None,
                        tol=intent.zone_tolerance(z) if z is not None else 0.5,
                        rotations=_ladder)
                    if clr is not None:
                        p2 = st.parts[ref]
                        fixes.append({'reference': ref, 'new_x': p2.x,
                                      'new_y': p2.y, 'new_rotation': p2.rot})
                    else:
                        # #1117: the part stays where the polish left it --
                        # reverting it would recreate the overlap the comment
                        # above measured -- and its grade error stands, so
                        # the seed exits 4. What changes is that the decline
                        # is NAMED (it used to print nothing), and that a
                        # declared part is no longer turned to fit, which
                        # used to be an exit 0 on a turned part.
                        reseat_declined[ref] = reseat_decline_record(
                            ref, graded.errors, _repairable, z, _claim)
                if pinned:
                    # Named, never silent: a reader who sees the grade error
                    # and no repair line would otherwise conclude the repair
                    # is broken, when it declined on purpose.
                    print(f"  NOT repaired, {', '.join(pinned)} "
                          f"{'is' if len(pinned) == 1 else 'are'} "
                          f"(locked yes) in the file: a pinned part inside a "
                          f"declared {' / '.join(_rules)} is a contradiction "
                          f"between the board and the intent, and only its "
                          f"author can say which is wrong. Unlock it, or move "
                          f"the claim off it")
                for ref in sorted(reseat_declined):
                    print(reseat_decline_line(ref, reseat_declined[ref]))
                if fixes:
                    # #1240: say WHO broke the rule. The polish locks edge
                    # claims, so an edge connector stage 1 seated past its
                    # zone was never walked anywhere; the line used to blame
                    # the polish for every re-seat. Decided on the poses
                    # (seeded vs polished, both as written), not on a class
                    # of part.
                    def _polish_moved(ref):
                        sp, fp = _seeded_poses.get(ref), pcb_cur.footprints.get(ref)
                        return sp is None or fp is None or pose_moved(
                            sp, (fp.x, fp.y, fp.rotation or 0.0))
                    _walked = [f['reference'] for f in fixes
                               if _polish_moved(f['reference'])]
                    _placed = [f['reference'] for f in fixes
                               if f['reference'] not in _walked]
                    # #1240: and a part the polish DID move was walked out
                    # only if its seeded pose kept the rule -- the intent's
                    # own rules at the seeded poses, as written.
                    _left = []
                    if _walked:
                        _seed_broke = {
                            v.ref for v in _grader().violations(poses={
                                r: _seeded_poses[r] for r in st.parts
                                if r in _seeded_poses})
                            if v.rule in _repairable
                            and v.severity == floorplan.ERROR}
                        _left = [r for r in _walked if r in _seed_broke]
                        _walked = [r for r in _walked if r not in _seed_broke]
                    if _walked:
                        print(f"  polish walked {', '.join(_walked)} out of "
                              f"a declared {' / '.join(_rules)}; re-seated "
                              f"against the polished board")
                    if _left:
                        print(f"  the seed placed {', '.join(_left)} outside "
                              f"a declared {' / '.join(_rules)} and the "
                              f"polish moved "
                              f"{'it' if len(_left) == 1 else 'them'} "
                              f"without bringing "
                              f"{'it' if len(_left) == 1 else 'them'} back; "
                              f"re-seated against the polished board")
                    if _placed:
                        print(f"  the seed placed {', '.join(_placed)} "
                              f"outside a declared {' / '.join(_rules)} and "
                              f"the polish did not move "
                              f"{'it' if len(_placed) == 1 else 'them'}; "
                              f"re-seated against the polished board")
                    _replace_output(fixes, '.reseat')
                    graded = _grade()
    except floorplan.UntrustworthyOutline as exc:
        print(f"place_seed: outline cannot be trusted for grading: {exc}",
              file=sys.stderr)
        return UNPLACED_EXIT
    # #1211: the intent's declared channel copies (`replicate[]`), AFTER the
    # polish and the re-seat, so nothing in this run moves a copied part
    # again. Each declaration goes through `place_pose replicate`'s own engine
    # and verdict (`replicate.apply_declared`): a copy that grades worse than
    # the seeded board, or would move a locked part, is NOT written -- the
    # seed stands and the record says which members collide. The gates below
    # then judge the written board, copied parts included (`_late`). An
    # intent that declares none runs nothing here.
    replicate_records = []
    if getattr(intent, 'replicate', ()):
        from placement.replicate import apply_declared
        replicate_records = apply_declared(
            args.output_file, intent, clearance=args.clearance,
            board_edge_clearance=args.board_edge_clearance,
            group_sources=sources)
        for rec in replicate_records:
            head = (f"  replicate[{rec['index']}] {rec['from']} -> "
                    f"{', '.join(rec['to'])}: ")
            if rec['applied']:
                print(head + f"copied, {len(rec['moved'])} part(s) moved")
            else:
                print(head + f"NOT copied -- {rec['reason'][:300]}")
                for ref, why in sorted(rec['new_conflicts'].items())[:8]:
                    print(f"    {ref}: {', '.join(why[:4])}")
        if any(rec['applied'] for rec in replicate_records):
            graded = _grade()
            if ratsnest.get('after'):
                # The summary's crossings / hpwl are the polish's, measured
                # BEFORE the copy moved parts: re-measured on the written
                # board with the polish's own objective (make_state's
                # defaults are its knobs), the staged parts left out as the
                # polish left them out. The polish's figures are kept.
                import fnmatch
                from pose_score import make_state
                _now = parse_kicad_pcb(args.output_file)
                for _r in _staged:
                    _now.footprints.pop(_r, None)
                _ign = {nid for nid, n in _now.nets.items()
                        if any(fnmatch.fnmatchcase(n.name, p)
                               for p in (args.ignore_nets or ()))}
                _cost = make_state(
                    _now, args.output_file, clearance=args.clearance,
                    board_edge_clearance=args.board_edge_clearance,
                    grid_step=args.grid_step, ignore_net_ids=_ign or None,
                    body_model=args.body_model).total_cost()
                for rec in replicate_records:
                    rec['polish_metrics'] = {
                        k: ratsnest['after'].get(k)
                        for k in ('crossings', 'hpwl')}
                ratsnest['after'] = dict(ratsnest['after'],
                                         crossings=_cost['crossings'],
                                         hpwl=_cost['hpwl'])
                print(f"  after the copies: crossings "
                      f"{replicate_records[0]['polish_metrics']['crossings']}"
                      f" -> {_cost['crossings']}, hpwl "
                      f"{replicate_records[0]['polish_metrics']['hpwl']:.1f}"
                      f" -> {_cost['hpwl']:.1f}mm")
    _final_pcb = parse_kicad_pcb(args.output_file)
    own, pinned = _split_pinned(graded, args.output_file, intent, pcb_data=_final_pcb)
    _print_grade(own, pinned)
    # THE GATE LOOKS AT THE COPPER IT JUST ARRANGED (run 27).
    #
    # The intent grade above answers "does this satisfy the document it was
    # built from", and a pad conflict is not in that document: `legality_budget`
    # carries `oob_count` (the emitter bakes that one) and, on an emitted
    # intent, withholds `overlap_area`, while pad and hole conflicts are not a
    # budgeted channel at all. So a seed could put one part's pin through
    # another's pad, grade clean against its own intent, and be RANKED clean
    # by compare_seeds -- and `check_assembly` would then call the board NOT
    # BUILDABLE for the pad_intersection nobody upstream had looked for.
    # Measured on esp_prog: ten seeds of ten, all passing, all unbuildable.
    #
    # Attribution, so the seed answers for its own work and not the board's
    # (the same split `_split_pinned` makes for the intent grade): a PAD pair
    # is the seed's when either member is a part it placed -- precise, by ref
    # -- and not when the other member is a part it could not seat (#982,
    # below). A hole conflict cannot be attributed that way, because
    # `grade_pad_legality` counts holes without recording the pair, so it is
    # judged on the DELTA against the input board: a count that rose is the
    # seed's, one that was already there is not.
    from placement.legality import grade_pad_legality
    _pads_in = grade_pad_legality(pcb, args.clearance,
                                  edge_margin=args.board_edge_clearance,
                                  pcb_file=args.input_file,
                                  # #1241: every input pair, the baseline a
                                  # later move's pair is judged against.
                                  worst_n=0)
    _pads_out = grade_pad_legality(_final_pcb,
                                   args.clearance,
                                   edge_margin=args.board_edge_clearance,
                                   pcb_file=args.output_file,
                                   worst_n=0)
    # THE PARTS IT MOVED, not `placements`. That list carries every part the
    # seeder wrote, locked and out-of-scope ones included at the pose they
    # came in with -- so reading it as "what the seed placed" charges the seed
    # for a short between two parts it never touched. Measured on a fixture
    # with two locked, already-overlapping parts: 2 seeded pairs reported,
    # both of them the board's.
    def _moved(p):
        fp_in = pcb.footprints.get(p['reference'])
        return fp_in is None or (
            abs(p['new_x'] - fp_in.x) > 1e-6
            or abs(p['new_y'] - fp_in.y) > 1e-6
            or abs((p['new_rotation'] - fp_in.rotation) % 360.0) > 1e-6)
    _seeded = {p['reference'] for p in result['placements'] if _moved(p)}
    # #1241: ...and the parts the WRITTEN board moved after stage 1 -- the
    # polish and the post-polish re-seat both move parts `placements` never
    # saw, so reading "moved" off it missed every pair and band pad they
    # made. Written pose against the board parsed BEFORE seeding, not the
    # input file, which an in-place run has overwritten; a part locked in
    # the input is never moved, so it never lands here. Charged on the DELTA
    # (`split_pad_pairs`' `late`, the band's own test below), as the
    # off-board channel charges an out-of-scope move.
    _late = set()
    for _r, _fo in _final_pcb.footprints.items():
        _fi = pcb.footprints.get(_r)
        if (_r not in _seeded and _fi is not None and pose_moved(
                (_fi.x, _fi.y, _fi.rotation or 0.0),
                (_fo.x, _fo.y, _fo.rotation or 0.0))):
            _late.add(_r)
    # #982: the pairs against a part that could not be seated are the seed's
    # doing only incidentally -- see `split_pad_pairs`.
    _my_pads, _unseated_pads = split_pad_pairs(
        _pads_out.get('worst') or (), _seeded, result['unseated'],
        late=_late, before={frozenset((a, b)): mm for a, b, mm
                            in (_pads_in.get('worst') or ())})
    # From the COUNT, not from `len(worst)`: `worst` is capped by `worst_n`
    # (10 by default, 0 above meaning uncapped), and subtracting a capped list
    # from itself would report 0 inherited on a board with 50 shorts. This way
    # the three numbers always sum to `pad_conflicts` whatever the cap is, and a
    # cap that ever came back would cost detail in the NAMES rather than
    # silence in the totals.
    _their_pads = max(0, (_pads_out.get('pad_conflicts') or 0)
                      - len(_my_pads) - len(_unseated_pads))
    if 'hole_conflict_pairs' in _pads_out and 'hole_conflict_pairs' in _pads_in:
        from placement.pose_ops import new_pairs as _new_pairs
        _new_hole_pairs = _new_pairs(_pads_in, _pads_out, 'hole_conflict_pairs')
        _hole_delta = len(_new_hole_pairs)
    else:
        _new_hole_pairs = []
        _hole_delta = max(0, (_pads_out.get('hole_conflicts') or 0)
                          - (_pads_in.get('hole_conflicts') or 0))
    if _my_pads:
        print(f"  {len(_my_pads)} pad conflict(s) among the parts this seed "
              f"placed: "
              + '; '.join(f"{a} <-> {b} ({mm:.3f}mm)"
                          for a, b, mm in _my_pads[:10])
              + ("" if len(_my_pads) <= 10 else
                 f" ... and {len(_my_pads) - 10} more"))
    if _unseated_pads:
        print(f"  {len(_unseated_pads)} pad conflict(s) against a part this "
              f"seed could NOT seat, which was written at the pose it came in "
              f"with: "
              + '; '.join(f"{a} <-> {b} ({mm:.3f}mm)"
                          for a, b, mm in _unseated_pads[:10])
              + ("" if len(_unseated_pads) <= 10 else
                 f" ... and {len(_unseated_pads) - 10} more")
              + " -- reported not charged; seat the part and they go with it")
    if _their_pads:
        print(f"  {_their_pads} further pad conflict(s) between parts this seed "
              f"did not place -- the board's own, reported not charged")
    if _hole_delta:
        print(f"  hole conflicts rose {_pads_in.get('hole_conflicts')} -> "
              f"{_pads_out.get('hole_conflicts')} across this seed")
    # #1044: pad copper in a `(tracks not_allowed)` rule-area band that THIS
    # seed put there -- a part it moved whose band reach grew past its input
    # pose's. An inherited band pad (the part came in that way, or the seed
    # never touched it) is reported, not charged, like an inherited short.
    _band_in = {r: a for r, a in (_pads_in.get('oob_keepout_copper_refs')
                                  or ())}
    _band_out = [(r, a) for r, a in (_pads_out.get('oob_keepout_copper_refs')
                                     or ())]
    # #1241: a part moved after stage 1 too; the band test is a delta
    # already, so it needs no rule of its own.
    _stage1 = set(_seeded)
    _seeded = _seeded | _late
    _band_seeded = [(r, a) for r, a in _band_out
                    if r in _seeded and a > _band_in.get(r, 0.0) + 1e-6]
    if _band_seeded:
        print(f"  {len(_band_seeded)} part(s) this seed placed with pad copper "
              f"in a rule-area keep-out band: "
              + '; '.join(f"{r} ({a:.3f}mm)" for r, a in _band_seeded))
    # #1241: pad copper past the outline, by the measure check_assembly gates
    # on, at the WRITTEN poses. Not a delta for a part the seed seats: a pile
    # comes in off the board. Not `_seeded` either, which compares stage 1's
    # poses with the input: the polish and the re-seat move parts after it,
    # and a pose the seed KEPT (an unlocked part already at its seat) is the
    # seed's choice as much as one it moved. `must_lock` exempts nothing:
    # stage 1.5 seats every unlocked, in-scope must_lock part itself. An
    # unseated part is charged as unseated, not here.
    #
    # A LOCK EXEMPTS NOTHING EITHER. A part `(locked yes)` in the input is
    # charged and named as locked, so the fix is known to be upstream:
    # placement stamps its own locks (must_lock, fixed_poses), so a lock
    # would launder the last lap's off-board seat into this lap's exit 0,
    # and check_assembly, which this gate answers to, exempts none (#1096).
    #
    # The board's own is an UNLOCKED part outside a partially-unplaced run's
    # scope (`seed_refs`, "someone's work"): not charged at its input pose,
    # and charged after the polish moves it only when its copper went
    # further past the outline than it came in -- the #1044 band channel's
    # delta, so a nudge that leaves it no worse is reported, not charged.
    #
    # The input is the board parsed BEFORE seeding, not the file: an in-place
    # run (`place_seed X X`) has overwritten it, and would read every part as
    # unmoved and every lock this run stamped as the input's.
    _in_fps = pcb.footprints
    _out_fps = _final_pcb.footprints
    _overrun = _pads_out.get('oob_pad_copper_overrun_mm') or {}
    _overrun_in = _pads_in.get('oob_pad_copper_overrun_mm') or {}

    def _oob_cause(r):
        """Whose off-board copper `r` carries: 'seeded', 'worsened' and
        'locked' are charged; 'inherited' and 'nudged' are reported."""
        fi, fo = _in_fps.get(r), _out_fps.get(r)
        if fi is None or fo is None:
            return 'seeded'
        if getattr(fi, 'locked', False):
            return 'locked'
        if seed_refs is None or r in seed_refs:
            return 'seeded'
        if not pose_moved((fi.x, fi.y, fi.rotation or 0.0),
                          (fo.x, fo.y, fo.rotation or 0.0)):
            return 'inherited'
        grew = _overrun.get(r, 0.0) > _overrun_in.get(r, 0.0) + 1e-6
        return 'worsened' if grew else 'nudged'
    _oob_refs = [r for r in (_pads_out.get('oob_pad_copper_gating_refs') or ())
                 if r not in result['unseated']]
    _oob_by = {r: _oob_cause(r) for r in _oob_refs}
    _oob_seeded = [(r, _overrun.get(r, 0.0)) for r in _oob_refs
                   if _oob_by[r] in ('seeded', 'worsened')]
    _oob_locked = [(r, _overrun.get(r, 0.0)) for r in _oob_refs
                   if _oob_by[r] == 'locked']

    def _past(r):
        return f"{r} ({_overrun.get(r, 0.0):.3f}mm past)"

    def _grew(r):
        return (f"{r} ({_overrun_in.get(r, 0.0):.3f} -> "
                f"{_overrun.get(r, 0.0):.3f}mm past)")
    for _cause, _fmt, _what in (
            ('seeded', _past, "this seed placed with pad copper past the "
                              "board outline"),
            ('worsened', _grew, "outside this run's scope that the polish "
                                "moved FURTHER past the board outline"),
            ('locked', _past, "(locked yes) in the input with pad copper "
                              "past the board outline, which this seed "
                              "cannot move -- a lock is no waiver, since "
                              "placement stamps its own: unlock it, or fix "
                              "the step that seated it"),
            # ...and the board's own, like an inherited short: not charged.
            ('inherited', _past, "with pad copper past the board outline "
                                 "that this seed did not place -- the "
                                 "board's own, reported not charged"),
            ('nudged', _grew, "outside this run's scope that the polish "
                              "moved no further past the board outline -- "
                              "the board's own, reported not charged")):
        _refs = [r for r in _oob_refs if _oob_by[r] == _cause]
        if _refs:
            print(f"  {len(_refs)} part(s) {_what}: "
                  + '; '.join(_fmt(r) for r in _refs))
    # #1258: the BODY pairs check_assembly gates on, at the WRITTEN poses --
    # a drawn body inside another's (`containment_blocking`, which no class
    # waiver exempts) and a courtyard interpenetration past its blocking
    # floors (gated there when a member moved against the baseline; this
    # run's baseline is its input). Stage 1 keeps an edge seat that crowds a
    # placed courtyard when no rung clears it and defers the overlap to
    # check_assembly, which nothing here charged: glasgow_revC's pile seeded
    # J3 71% inside SW1's body and exited 0 on a NOT BUILDABLE board.
    #
    # A pair is the seed's when a member is a part it placed: one it moved,
    # or one that was its to place -- unlocked and in the run's scope -- at a
    # pose it kept (#1241's escape: an unlocked part re-seated where it came
    # in "did not move"). A part outside the scope that the polish nudged is
    # judged on the delta. A pair between two parts the seed never placed --
    # locked in the input, or out of scope and unmoved -- is the board's
    # own, named and not charged (`split_body_pairs` says why a lock is a
    # waiver here and not for off-board copper).
    _in_scope = {r for r, f in _in_fps.items()
                 if not getattr(f, 'locked', False)
                 and (seed_refs is None or r in seed_refs)}
    _body_mine = _stage1 | (_in_scope - set(result['unseated']))
    _cont_out, _cy_out, _stack_out = body_gate_pairs(
        _final_pcb, args.output_file, args.clearance,
        intent, include_pad_stacks=True)
    _body_in = []

    def _before(pairs, which):
        """The input board's pairs of channel `which`, graded at most once
        and only when a late-only pair needs them (`_pair_needs_before`)."""
        if not _pair_needs_before(pairs, _body_mine, _late):
            return None
        if not _body_in:
            _body_in.append(body_gate_pairs(pcb, args.input_file,
                                            args.clearance, intent,
                                            include_pad_stacks=True))
        return pair_areas(_body_in[0][which])
    _cont_seeded, _cont_unseated, _cont_inherited = split_body_pairs(
        _cont_out, _body_mine, result['unseated'], late=_late,
        before=_before(_cont_out, 0))
    _cy_seeded, _cy_unseated, _cy_inherited = split_body_pairs(
        _cy_out, _body_mine, result['unseated'], late=_late,
        before=_before(_cy_out, 1))
    _stack_seeded, _stack_unseated, _stack_inherited = split_body_pairs(
        _stack_out, _body_mine, result['unseated'], late=_late,
        before=_before(_stack_out, 2))
    for _rows, _fmt, _what in (
            (_cont_seeded, describe_containment,
             "containment pair(s) among the parts this seed placed -- a "
             "drawn body inside another's, which check_assembly gates"),
            (_cy_seeded, describe_courtyard,
             "courtyard-blocking pair(s) among the parts this seed placed, "
             "past check_assembly's blocking floors"),
            (_cont_unseated, describe_containment,
             "containment pair(s) against a part this seed could NOT seat, "
             "which was written at the pose it came in with -- reported not "
             "charged"),
            (_cy_unseated, describe_courtyard,
             "courtyard-blocking pair(s) against a part this seed could NOT "
             "seat -- reported not charged"),
            (_cont_inherited, describe_containment,
             "containment pair(s) between parts this seed did not place -- "
             "the board's own, reported not charged"),
            (_cy_inherited, describe_courtyard,
             "courtyard-blocking pair(s) between parts this seed did not "
             "place -- the board's own, reported not charged")):
        if _rows:
            print(f"  {len(_rows)} {_what}: "
                  + '; '.join(_fmt(q) for q in _rows[:10])
                  + ("" if len(_rows) <= 10 else
                     f" ... and {len(_rows) - 10} more"))
    after = ratsnest.get('after', {})
    summary = {'placed': placed_count(result),
               'unseated': len(result['unseated']),
               # NAMES, not just a count. #629's complaint is that a verdict
               # you cannot act on is a dead end, and a count names nobody.
               'unseated_refs': list(result['unseated']),
               # #1151: where each of them was WRITTEN, and why --
               # {ref: {disposition, input, written, refused_by}}.
               'unseated_disposition': _disp,
               # #893: WHICH declared angle was refused, by ref. A caller that
               # sees only `unseated_refs` cannot tell a declaration it must
               # revisit from a board that is simply full.
               'rotation_unseated': result.get('rotation_unseated') or {},
               # #1117: parts the post-polish re-seat could not put back, by
               # ref, with the rules they broke and the claim it held them
               # to. NOT `rotation_unseated`, which names parts the seed did
               # not SEAT: these were seated, and stay where the polish left
               # them.
               'reseat_declined': reseat_declined,
               # #1211: one record per declared `replicate[]` copy -- applied
               # (with the parts it moved), or not and why. [] when none is
               # declared.
               'replicate': replicate_records,
               # #1172: edge connectors stage 1 turned to an angle IT chose
               # or reordered -- {ref: {from, to, why, candidates}}: nothing
               # declared their angle and their input angle carried no
               # information, or their strong mating face pointed away from
               # their edge, or a declared candidate set was reordered with
               # its facing members first. A declared turn (#893/#1120) is
               # not here.
               'edge_angle_chosen': result.get('edge_angle_chosen') or {},
               # #975: declared edge connectors seated with pad copper inside
               # the board-edge floor because no pose the seat ladder tried
               # clears it -- the alternative was not seating them.
               # `pad_edge_after` grades the copper; this says which seats
               # chose it, and why. Filtered below against the WRITTEN poses:
               # the post-polish re-seat can move a stage-1 connector.
               'edge_floor_fallback': result.get('edge_floor_fallback') or {},
               # #1241: declared edge connectors whose overhang band could be
               # met only with pad copper past the outline, seated on their
               # edge with their pads on the board instead -- the band's
               # grade error stands, so the seed exits 4 on it. Filtered
               # below against the WRITTEN poses, as the floor records are.
               'edge_band_contradiction':
                   result.get('edge_band_contradiction') or {},
               'no_pose_blockers': result.get('no_pose_blockers') or {},
               # WHY each of them has no pose, not just who is nearby (#699).
               # "nothing is near it" and "everything near it is locked" were
               # the same empty dict, and they need different answers.
               'no_pose_verdict': result.get('no_pose_verdict') or {},
               'no_pose_census': result.get('no_pose_census') or {},
               # Trades KEPT, and trades REVERTED, separately: a reader who
               # sees `evictions: 1` must not have to guess whether the board
               # changed. The records themselves are in the NOTE lines.
               'evictions': sum(1 for e in (result.get('evictions') or [])
                                if e.get('accepted')),
               'evictions_reverted': sum(
                   1 for e in (result.get('evictions') or [])
                   if not e.get('accepted')),
               'locked': n_locked,
               'grade_errors': len(own),
               'grade_error_rules': error_rules(own),
               'grade_errors_pinned': len(pinned),
               # run 27: the copper this seed arranged, graded. `_seeded`
               # names the pairs; `_inherited` is the board's own and is
               # reported rather than charged.
               'pad_conflicts_seeded': len(_my_pads),
               'pad_conflicts_seeded_pairs': [[a, b, mm]
                                              for a, b, mm in _my_pads],
               # #982: against a part it could not seat, at that part's input
               # pose. Real copper, reported apart so the seeded count does
               # not swing with poses that have nothing to do with it.
               'pad_conflicts_unseated': len(_unseated_pads),
               'pad_conflicts_unseated_pairs': [[a, b, mm]
                                                for a, b, mm in _unseated_pads],
               'pad_conflicts_inherited': _their_pads,
               # The total the three buckets partition, so a reader can check
               # the arithmetic instead of trusting it. The repair path
               # publishes the same key from the same grade.
               'pad_conflicts_after': _pads_out.get('pad_conflicts') or 0,
               'hole_conflicts_added': _hole_delta,
               # #1044: the band pads this seed caused, and the board total.
               'keepout_copper_seeded': [[r, a] for r, a in _band_seeded],
               'oob_keepout_copper_count':
                   _pads_out.get('oob_keepout_copper_count') or 0,
               # #1241: parts this seed placed (or moved further) with pad
               # copper past the outline, [ref, mm past], and the locked
               # ones it could not move: the two lists the gate charges.
               # The board total, inherited included, is check_assembly's.
               'pad_copper_off_board_seeded': [[r, a]
                                               for r, a in _oob_seeded],
               'pad_copper_off_board_locked': [[r, a]
                                               for r, a in _oob_locked],
               'oob_pad_copper_gating_count':
                   _pads_out.get('oob_pad_copper_gating_count') or 0,
               # #1258: check_assembly's gating body pairs on the written
               # board, partitioned three ways like the pad pairs: the
               # seed's (charged), against a part it could not seat, and
               # the board's own. Containment rows are [a, b, area_mm2,
               # contained_frac]; courtyard rows [a, b, area_mm2, depth_mm].
               'containment_seeded': [containment_row(q)
                                      for q in _cont_seeded],
               'containment_unseated': [containment_row(q)
                                        for q in _cont_unseated],
               'containment_inherited': [containment_row(q)
                                         for q in _cont_inherited],
               'courtyard_blocking_seeded': [courtyard_row(q)
                                             for q in _cy_seeded],
               'courtyard_blocking_unseated': [courtyard_row(q)
                                               for q in _cy_unseated],
               'courtyard_blocking_inherited': [courtyard_row(q)
                                                for q in _cy_inherited],
               'grade_warnings': len(graded.warnings),
               'crossings': after.get('crossings'),
               'hpwl': (round(after['hpwl'], 3)
                        if after.get('hpwl') is not None else None),
               'output': args.output_file}
    summary['pad_edge_before'] = _pads_in['pad_edge']
    summary['pad_edge_after'] = _pads_out['pad_edge']
    _written = _final_pcb.footprints
    summary['edge_floor_fallback'] = seeder.floor_records_at_poses(
        summary['edge_floor_fallback'],
        {r: (f.x, f.y, f.rotation) for r, f in _written.items()})
    summary['edge_band_contradiction'] = seeder.floor_records_at_poses(
        summary['edge_band_contradiction'],
        {r: (f.x, f.y, f.rotation) for r, f in _written.items()})
    summary.update(seed_structure_summary(result, graded, _written))
    # #1043/#1051/#1052: what the polish's rigid groups and tethers did,
    # each key only when the intent declared its channel.
    from placement.quench import disclosure as _disclosure
    summary.update(_disclosure(ratsnest))
    # #974: after the split above, from the lists gate_reason reads below.
    summary['connector_requirements'] = floorplan.connector_requirements(
        graded, own, pinned)
    print("JSON_SUMMARY: " + json.dumps(summary, sort_keys=True))
    _reason = gate_reason(result['unseated'], own, _my_pads, _hole_delta,
                          band=[r for r, _a in _band_seeded],
                          contained=[(q.a, q.b) for q in _cont_seeded],
                          courtyard=[(q.a, q.b) for q in _cy_seeded],
                          oob=[r for r, _a in _oob_seeded + _oob_locked],
                          pad_stacks=[(q.a, q.b) for q in _stack_seeded])
    if _reason is None:
        _reason = fixed_pose_reason(summary)
    if _reason is not None:
        print(_reason, file=sys.stderr)
        return 4
    if pinned:
        print(f"place_seed: {len(pinned)} grade error(s) on locked part(s) set "
              f"aside (named above); the seed's own work grades clean.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    # Declare the lever for the WHOLE run, so every pose this CLI writes
    # carries its name in the provenance record -- place_reconstruct.py
    # does the same. Without it a seeded board carries no lever at all, and
    # the provenance instrument is silent about where its poses came from.
    from placement.provenance import declare_lever
    with declare_lever('place_seed.py', sys.argv):
        import cli_banner; cli_banner.install()  # CMD/EXIT self-echo (run-3 B1)
        sys.exit(main())

"""An intact restore outranks partial copper that connects nothing.

When a PRE-EXISTING net is ripped to unblock another net and its reroute lands
PARTIAL, route.py restores the original -- unless restoring would now collide
with copper that moved into the corridor meanwhile (#134). That refusal is
right when a working net holds the corridor. It is wrong when the holder is
ITSELF a pre-existing victim whose own reroute is still disconnected: that
copper connects nothing, so protecting it costs a fully connected restore and
buys not one pad.

MEASURED on watchy, which shipped exactly that cascade:

    SDA ripped BTN3  ->  BTN3 ripped EN  ->  both rerouted PARTIAL
    EN's intact original refused: "original corridor taken"
    result: 2 nets open to gain 1

    before   2 unconnected (EN, BTN3)
    after    0 unconnected, DRC still clean -- the v0.22.0 baseline

The tap rip-up path has had this accounting since #310 ("tap rip-up lost N
pad(s) to gain M; abandoning tap"); the pre-existing path never got it.

R3-5 considers every disconnected blocker. Small nets and pre-existing
victims can be ripped whole; on larger nets only the colliding pieces can
be stripped, preserving previously connected pad groups. A connected holder
or a failed corridor preflight vetoes the rollback.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py_router'))

FAILS = []


def check(name, cond, detail=''):
    print(f"--- {name}")
    if cond:
        print(f"  PASS{': ' + detail if detail else ''}")
    else:
        print(f"  FAIL: {detail}")
        FAILS.append(name)


def _source():
    with open(os.path.join(os.path.dirname(__file__), '..',
                           'py_router', 'route.py')) as f:
        return f.read()


def t_the_rule_exists_and_is_wired():
    """The colliders helper must be imported and consulted, not just the bool.

    `_saved_route_collides` answers yes/no; deciding whether the blocker is
    worth protecting needs `_saved_route_colliders`, which names it.
    """
    s = _source()
    check('t_the_rule_exists_and_is_wired',
          '_saved_route_colliders as _pe_colliders' in s
          and '_pe_colliders(_orig_pe[0]' in s,
          'route.py imports and calls the named-collider helper')


def t_atomic_rollback_guards():
    # Inspect the executable guards in order, including the refusal branch.
    # Ignore comments and line wrapping so neither can satisfy a guard.
    src = _source().partition('if _orig_collides:')[2]
    code = ' '.join(' '.join(line.split('#')[0] for line in src.splitlines()).split())
    guards = [
        ('connected holder', 'if not _blk or any(_pe_connected(_b) for _b in _blk): continue'),
        ('every blocker', 'for _b in sorted(_blk):'),
        ('missing result', 'if _br is None: _can_clear_all = False break'),
        ('intact existing route', "if _b not in _pe_ripped_reg and _br.get('is_existing_route'): _can_clear_all = False break"),
        ('immutable collider', 'if any(_pe_imm(_co) for _ck, _co in _citems): _can_clear_all = False break'),
        ('whole-net eligibility', 'if _b in _pe_ripped_reg or len(_b_pads) <= 4:'),
        ('connected diff-pair partner', 'if _partner != _b and _pe_connected(_partner): _can_clear_all = False break'),
        ('planned whole-net rip', "_planned_actions.append(('rip', _b, None, None))"),
        ('preserve every pad group', 'if not all(any(g <= ag for ag in _groups_after) for g in _groups_before): _can_clear_all = False break'),
        ('planned colliding-piece strip', "_planned_actions.append(('strip', _b, _cs_ids, _cv_ids))"),
        ('all blockers clearable', 'if not _can_clear_all: continue'),
        ('combined trial', '_still_blocked = _pe_collides(_orig_pe[0]'),
        ('refuse before commit', 'if _still_blocked: continue'),
        ('commit planned actions', 'for _act, _b, _cs_ids, _cv_ids in _planned_actions:'),
        ('recheck after clearing', '_post_blocked = _pe_collides(_orig_pe[0]'),
        ('refuse blocked restore', 'if _post_blocked: continue'),
        ('restore original', '_pe_restore( _rid, _orig_pe[0]'),
    ]
    for name, guard in guards:
        _, found, tail = code.partition(guard)
        check(name, bool(found), guard)
        if found:
            code = tail


def t_the_helpers_behave_as_the_rule_assumes():
    """Non-vacuity: the two helpers exist and disagree the way the rule needs.

    A source-shape test proves nothing if `_saved_route_colliders` cannot
    actually name a blocker, so exercise it on real geometry: one saved
    segment, one foreign segment lying on top of it.
    """
    from kicad_parser import PCBData, BoardInfo, Segment
    from rip_up_reroute import _saved_route_collides, _saved_route_colliders
    saved = {'new_segments': [Segment(start_x=10.0, start_y=10.0,
                                      end_x=12.0, end_y=10.0, width=0.2,
                                      layer='F.Cu', net_id=1)],
             'new_vias': []}
    foreign = Segment(start_x=10.0, start_y=10.02, end_x=12.0, end_y=10.02,
                      width=0.2, layer='F.Cu', net_id=2)
    pcb = PCBData(board_info=BoardInfo(layers={0: 'F.Cu'},
                                       copper_layers=['F.Cu'],
                                       board_bounds=(0.0, 0.0, 50.0, 50.0),
                                       stackup=[]),
                  nets={}, footprints={}, vias=[], segments=[foreign],
                  pads_by_net={})
    hit = _saved_route_collides(saved, pcb, [1], 0.2)
    who = {getattr(o, 'net_id', None)
           for _k, o in _saved_route_colliders(saved, pcb, [1], 0.2)}
    check('t_the_helpers_behave_as_the_rule_assumes',
          hit and who == {2},
          f'collides={hit}, named blocker(s)={sorted(w for w in who if w)}')
    # And the control: move the foreign copper away and both go quiet, so the
    # row above is not passing on a helper that always says yes.
    pcb.segments = [Segment(start_x=10.0, start_y=30.0, end_x=12.0, end_y=30.0,
                            width=0.2, layer='F.Cu', net_id=2)]
    check('t_a_clear_corridor_names_nobody',
          not _saved_route_collides(saved, pcb, [1], 0.2),
          'far-away copper is not reported as a blocker')


def main():
    t_the_rule_exists_and_is_wired()
    t_atomic_rollback_guards()
    t_the_helpers_behave_as_the_rule_assumes()
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILURE(S): {', '.join(FAILS)}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == '__main__':
    sys.exit(main())

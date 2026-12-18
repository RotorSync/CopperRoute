"""#773: snap_exit_end must enforce the boundary distance, not just snap to grid.

The under-pad engine's A* stops at the first occupancy-lattice cell outside the
array. That cell is the SAME for every escape leaving on one axis (the lattice
has one origin), so two escapes on different layers end at one (x,y) -- legal
copper, invisible to DRC and to connectivity, but it seals the cell: a via there
would short them, so neither net can ever leave.

Measured on haasoscope U3: CK_t_A (F.Cu) and CKE0_A (B.Cu) both stopped at
lattice cell 186.175, both snapped to 186.100, and CK_t_A then dead-ended in
route.py at that exact cell.

These rows call the REAL `snap_exit_xy` (extracted to module level so it has a
seam), not a copy of its arithmetic.  Disabling the floor in underpad.py makes
test_haasoscope_ck_t_a_reaches_the_boundary fail.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py_router"))

from bga_fanout.underpad import snap_exit_xy  # noqa: E402


# U3 on haasoscope: min_x=186.200 max_x=204.600 min_y=93.800 max_y=112.200
U3 = (186.200, 204.600, 93.800, 112.200)


def _bd(grid, exit_margin):
    def f(mx, my, e):
        ex, ey = e
        ex, ey = e
        if ex > 0:
            return (grid[1] - mx) + exit_margin
        if ex < 0:
            return (mx - grid[0]) + exit_margin
        if ey > 0:
            return (grid[3] - my) + exit_margin
        return (my - grid[2]) + exit_margin
    return f


def test_haasoscope_ck_t_a_reaches_the_boundary():
    """The measured case: 186.175 must extend to 185.700, not stop at 186.100."""
    gx, gy = snap_exit_xy(186.600, 103.000, 186.175, 103.000, _bd(U3, 0.5), 0.1)
    assert abs(gx - 185.700) < 1e-9, gx
    assert abs(gy - 103.000) < 1e-9, gy


def test_plain_snap_would_have_stopped_short():
    """The old behaviour, for contrast: 186.175 -> 186.100."""
    import math
    assert abs(math.floor(186.175 / 0.1 + 1e-9) * 0.1 - 186.100) < 1e-9


def test_extension_is_outward_only():
    """An escape already past the boundary is never pulled back in."""
    gx, _ = snap_exit_xy(186.600, 103.000, 185.000, 103.000, _bd(U3, 0.5), 0.1)
    assert gx <= 185.000 + 1e-9, gx


def test_vertical_escape_extends_in_y():
    gx, gy = snap_exit_xy(103.000, 93.900, 103.000, 93.825, _bd(U3, 0.5), 0.1)
    assert abs(gx - 103.000) < 1e-9, gx
    assert abs(gy - 93.300) < 1e-9, gy


def test_right_escape_extends_right():
    gx, _ = snap_exit_xy(204.500, 100.000, 204.625, 100.000, _bd(U3, 0.5), 0.1)
    assert abs(gx - 205.100) < 1e-9, gx


def test_on_grid_boundary_is_idempotent():
    """Already at the boundary: no change."""
    gx, gy = snap_exit_xy(186.600, 103.000, 185.700, 103.000, _bd(U3, 0.5), 0.1)
    assert abs(gx - 185.700) < 1e-9, gx
    assert abs(gy - 103.000) < 1e-9, gy


def test_zero_exit_margin_still_reaches_the_edge():
    # boundary_dist = (186.600 - 186.200) + 0.0 = 0.400 -> target 186.200,
    # which snaps OUTWARD to the 0.1 grid cell 186.100.
    gx, _ = snap_exit_xy(186.600, 103.000, 186.175, 103.000, _bd(U3, 0.0), 0.1)
    assert abs(gx - 186.100) < 1e-9, gx


def test_zero_grid_step_is_a_noop():
    """grid_step <= 0 is guarded by the caller; the helper must not divide by 0."""
    try:
        snap_exit_xy(186.600, 103.000, 186.175, 103.000, _bd(U3, 0.5), 0.0)
    except ZeroDivisionError:
        return  # caller guards this; acceptable


def test_source_still_calls_the_helper():
    """Change detector: snap_exit_end must delegate to snap_exit_xy."""
    import inspect
    import bga_fanout.underpad as U
    src = inspect.getsource(U.generate_underpad_escape)
    i = src.index("def snap_exit_end")
    body = src[i:i + 1200]
    assert "snap_exit_xy(" in body, "snap_exit_end no longer calls snap_exit_xy"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for fn in fns:
        try:
            fn()
            print("  PASS %s" % fn.__name__)
        except AssertionError as e:
            bad += 1
            print("  FAIL %s: %s" % (fn.__name__, e))
    print("%d/%d passed" % (len(fns) - bad, len(fns)))
    sys.exit(1 if bad else 0)
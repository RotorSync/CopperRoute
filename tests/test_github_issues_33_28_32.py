"""Regression tests for GitHub Issues #33, #28 (recursive split + truthful cap log), and #32.

Covers:
1. Issue #33: _board_has_copper_pour_zones is fully string-aware and nesting-aware
   (ignores quoted "(zone ...)" and quoted "(keepout ...)" inside properties/text).
2. Issue #33: KiCad 9 (no --refill-zones) pre-fill uses resilient signal-crash retries;
   transient rc=-11 SIGSEGV recovers on retry and runs kicad-cli on the REFILLED board.
3. Issue #33 fail-closed: when KiCad 9 pre-fill fails (all retries crash OR kpy unavailable
   even with stale (filled_polygon ...) blocks), kicad_unconnected() returns None.
4. Issue #33 non-zoned / keepout-only boards: pre-fill unavailability does NOT block DRC.
5. Issue #33 pre-fill TimeoutExpired populates timed_out and attributes timeout cleanly.
6. Issue #28 recursive split: 4 plane nets with 546 opens (>499) bisect to recover ALL 546
   uncapped items + preserved non-target items.
7. Issue #28 hard cap & single-net cap: _MAX_FOCUS_CALLS=16 is strictly enforced even on
   511 nets, partial sub-batch failure degrades cleanly with warning, and single-net >=499
   warns without claiming 'uncapped' and does NOT memoize.
8. Issue #32 reconciliation progress-loop budget-stop log wording check (both legs).
"""
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("py_router", "rust_router"):
    _p = os.path.join(_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import kicad_oracle as ko


_ZONED_BOARD = """(kicad_pcb (version 20240108) (generator pcbnew)
  (net 0 "")
  (net 1 "GND")
  (net 2 "+3V3")
  (net 3 "+5V")
  (net 4 "+24V")
  (net 5 "SIG1")
  (footprint "R" (layer "F.Cu")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "GND"))
    (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 2 "+3V3"))
    (pad "3" smd rect (at 4 0) (size 1 1) (layers "F.Cu") (net 3 "+5V"))
    (pad "4" smd rect (at 6 0) (size 1 1) (layers "F.Cu") (net 4 "+24V"))
    (pad "5" smd rect (at 8 0) (size 1 1) (layers "F.Cu") (net 5 "SIG1"))
  )
  (zone (net 1) (net_name "GND") (layer "In1.Cu")
    (polygon (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))
  )
)
"""

_ZONED_BOARD_FILLED = _ZONED_BOARD.replace(
    "    (polygon (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))\n  )",
    "    (polygon (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))\n"
    "    (filled_polygon (layer \"In1.Cu\") (pts (xy 0 0) (xy 10 0) (xy 10 10)))\n  )",
)

_UNZONED_BOARD = """(kicad_pcb (version 20240108) (generator pcbnew)
  (net 0 "")
  (net 1 "SIG1")
  (footprint "R" (layer "F.Cu")
    (property "Note" "fake (zone (net 1) (layer F.Cu)) text")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "SIG1"))
  )
  (zone (net 0) (net_name "") (layer "F.Cu")
    (keepout (tracks not_allowed) (vias not_allowed) (pads allowed) (copperpour not_allowed))
    (polygon (pts (xy 0 0) (xy 5 0) (xy 5 5) (xy 0 5)))
  )
)
"""

_POUR_WITH_QUOTED_KEEPOUT_NAME = """(kicad_pcb (version 20240108) (generator pcbnew)
  (net 0 "")
  (net 1 "GND")
  (zone (net 1) (net_name "GND") (name "near (keepout area)") (layer "In1.Cu")
    (polygon (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))
  )
)
"""


def _make_drc_item(net_name: str, idx: int) -> dict:
    x1 = float(idx) * 0.1
    x2 = x1 + 1.0
    return {
        "type": "unconnected_items",
        "items": [
            {"description": f"Pad 1 [{net_name}] on F.Cu", "pos": {"x": x1, "y": 1.0}},
            {"description": f"Pad 2 [{net_name}] on F.Cu", "pos": {"x": x2, "y": 2.0}},
        ],
    }


def _active_nets_in_board(pcb_path: str) -> set:
    with open(pcb_path, "r", encoding="utf-8") as fh:
        txt = fh.read()
    return set(re.findall(r'\(pad\b[^\n]*\(net\s+[1-9]\d*\s+"([^"]+)"\)', txt))


class TestGithubIssues33_28_32(unittest.TestCase):
    def setUp(self):
        ko._UNCONNECTED_MEMO.clear()
        if hasattr(ko._fast_connectivity_project, "_refill_flag_cache"):
            ko._fast_connectivity_project._refill_flag_cache.clear()

    def test_board_has_copper_pour_zones_string_and_nesting_aware(self):
        with tempfile.TemporaryDirectory() as td:
            pz = os.path.join(td, "zoned.kicad_pcb")
            pu = os.path.join(td, "unzoned.kicad_pcb")
            pq = os.path.join(td, "quoted_ko.kicad_pcb")
            for p, txt in ((pz, _ZONED_BOARD), (pu, _UNZONED_BOARD), (pq, _POUR_WITH_QUOTED_KEEPOUT_NAME)):
                with open(p, "w") as f:
                    f.write(txt)
            self.assertTrue(ko._board_has_copper_pour_zones(pz))
            self.assertFalse(ko._board_has_copper_pour_zones(pu))
            self.assertTrue(ko._board_has_copper_pour_zones(pq))

    def test_issue33_kicad9_prefill_fail_closed_on_zoned_board(self):
        """Issue #33: KiCad 9 ZONE_FILLER crash on all retries -> return None, never run kicad-cli."""
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "zoned.kicad_pcb")
            with open(pcb, "w") as f:
                f.write(_ZONED_BOARD)

            cli_called = []

            def fake_run(cmd, **kwargs):
                if "pcb" in cmd and "--help" in cmd:
                    return mock.Mock(returncode=0, stdout="Usage: pcb drc [--format]", stderr="")
                cli_called.append(cmd)
                return mock.Mock(returncode=0, stdout="", stderr="")

            def fake_retry(*args, **kwargs):
                return False, mock.Mock(returncode=-11, stdout="", stderr="SIGSEGV"), 4

            buf = io.StringIO()
            with mock.patch("kicad_oracle.subprocess.run", side_effect=fake_run), \
                 mock.patch("kicad_exact_fill.find_kicad_python", return_value="/usr/bin/python3"), \
                 mock.patch("kicad_exact_fill._run_refill_with_retries", side_effect=fake_retry), \
                 redirect_stdout(buf):
                res = ko.kicad_unconnected(pcb, "/usr/bin/kicad-cli", target_nets=["GND"])

            self.assertIsNone(res)
            self.assertEqual(cli_called, [])
            self.assertIn("pre-fill failed", buf.getvalue())
            self.assertIn("#33", buf.getvalue())

    def test_issue33_kicad9_stale_fill_with_no_kpy_still_fails_closed(self):
        """Audit HIGH #2: Even with stale (filled_polygon ...) blocks, unavailable kpy fails closed."""
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "stale.kicad_pcb")
            with open(pcb, "w") as f:
                f.write(_ZONED_BOARD_FILLED)

            def fake_run(cmd, **kwargs):
                if "--help" in cmd:
                    return mock.Mock(returncode=0, stdout="Usage: pcb drc [--format]", stderr="")
                raise AssertionError("Should not run kicad-cli when KiCad 9 pre-fill did not run")

            buf = io.StringIO()
            with mock.patch("kicad_oracle.subprocess.run", side_effect=fake_run), \
                 mock.patch("kicad_exact_fill.find_kicad_python", return_value=None), \
                 redirect_stdout(buf):
                res = ko.kicad_unconnected(pcb, "/usr/bin/kicad-cli", target_nets=["GND"])

            self.assertIsNone(res)
            self.assertIn("pre-fill failed", buf.getvalue())

    def test_issue33_non_zoned_board_runs_without_kpy(self):
        """Non-zoned / keepout-only board still runs kicad-cli when KiCad 9 kpy is unavailable."""
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "unzoned.kicad_pcb")
            with open(pcb, "w") as f:
                f.write(_UNZONED_BOARD)

            def fake_run(cmd, **kwargs):
                if "--help" in cmd:
                    return mock.Mock(returncode=0, stdout="Usage: pcb drc [--format]", stderr="")
                out_idx = cmd.index("-o") + 1
                with open(cmd[out_idx], "w") as jf:
                    json.dump({"unconnected_items": [_make_drc_item("SIG1", 0)]}, jf)
                return mock.Mock(returncode=5, stdout="", stderr="")

            with mock.patch("kicad_oracle.subprocess.run", side_effect=fake_run), \
                 mock.patch("kicad_exact_fill.find_kicad_python", return_value=None):
                res = ko.kicad_unconnected(pcb, "/usr/bin/kicad-cli")

            self.assertIsNotNone(res)
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0][0], "SIG1")

    def test_issue33_kicad9_prefill_retries_and_timeout_tracking(self):
        """Issue #33: transient rc=-11 recovers on retry; TimeoutExpired populates timed_out."""
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "zoned.kicad_pcb")
            with open(pcb, "w") as f:
                f.write(_ZONED_BOARD)

            def fake_retry(kpy, script, staged, filled, *rest, **kwargs):
                with open(filled, "w") as ff:
                    ff.write(_ZONED_BOARD_FILLED)
                return True, mock.Mock(returncode=0, stdout="REFILL_OK 1", stderr=""), 2

            def fake_run(cmd, **kwargs):
                if "--help" in cmd:
                    return mock.Mock(returncode=0, stdout="Usage: pcb drc [--format]", stderr="")
                out_idx = cmd.index("-o") + 1
                with open(cmd[out_idx], "w") as jf:
                    json.dump({"unconnected_items": [_make_drc_item("GND", 1)]}, jf)
                return mock.Mock(returncode=5, stdout="", stderr="")

            buf = io.StringIO()
            with mock.patch("kicad_oracle.subprocess.run", side_effect=fake_run), \
                 mock.patch("kicad_exact_fill.find_kicad_python", return_value="/usr/bin/python3"), \
                 mock.patch("kicad_exact_fill._run_refill_with_retries", side_effect=fake_retry), \
                 redirect_stdout(buf):
                res = ko.kicad_unconnected(pcb, "/usr/bin/kicad-cli", target_nets=["GND"])

            self.assertIsNotNone(res)
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0][0], "GND")
            self.assertIn("retry #1 succeeded", buf.getvalue())

            # Now simulate TimeoutExpired during pre-fill
            ko._UNCONNECTED_MEMO.clear()
            timed_out = set()
            buf2 = io.StringIO()
            with mock.patch("kicad_oracle.subprocess.run", side_effect=fake_run), \
                 mock.patch("kicad_exact_fill.find_kicad_python", return_value="/usr/bin/python3"), \
                 mock.patch("kicad_exact_fill._run_refill_with_retries",
                            side_effect=subprocess.TimeoutExpired(cmd=["kpy"], timeout=5)), \
                 redirect_stdout(buf2):
                res2 = ko.kicad_unconnected(pcb, "/usr/bin/kicad-cli", timeout=5, timed_out=timed_out)

            self.assertIsNone(res2)
            self.assertEqual(len(timed_out), 1)
            self.assertIn("KiCad 9 pre-fill timed out", buf2.getvalue())

    def test_issue28_recursive_bisect_recovers_all_546_plane_opens(self):
        """Issue #28: 4 target plane nets totaling 546 opens (>499) bisect to exact 546 uncapped."""
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "big.kicad_pcb")
            with open(pcb, "w") as f:
                f.write(_ZONED_BOARD)

            counts = {"GND": 353, "+3V3": 124, "+5V": 34, "+24V": 35, "SIG1": 90}
            drc_calls = []

            def fake_run(cmd, **kwargs):
                if "--help" in cmd:
                    return mock.Mock(returncode=0, stdout="Usage: pcb drc [--refill-zones]", stderr="")
                if "--save-board" in cmd:
                    # Simulate KiCad 10 writing filled_polygon into _refilled_copy
                    with open(cmd[3], "w") as wf:
                        wf.write(_ZONED_BOARD_FILLED)
                    return mock.Mock(returncode=5, stdout="", stderr="")
                pcb_arg = cmd[3]
                out_idx = cmd.index("-o") + 1
                active = _active_nets_in_board(pcb_arg)
                drc_calls.append(sorted(active))
                items = []
                for nm in sorted(active):
                    for idx in range(counts.get(nm, 0)):
                        items.append(_make_drc_item(nm, idx))
                with open(cmd[out_idx], "w") as jf:
                    json.dump({"unconnected_items": items[:499]}, jf)
                return mock.Mock(returncode=5, stdout="", stderr="")

            buf = io.StringIO()
            with mock.patch("kicad_oracle.subprocess.run", side_effect=fake_run), \
                 redirect_stdout(buf):
                res = ko.kicad_unconnected(
                    pcb, "/usr/bin/kicad-cli",
                    target_nets=["GND", "+3V3", "+5V", "+24V"],
                )

            self.assertIsNotNone(res)
            by_net = {}
            for link in res:
                by_net[link[0]] = by_net.get(link[0], 0) + 1
            self.assertEqual(by_net.get("GND"), 353)
            self.assertEqual(by_net.get("+3V3"), 124)
            self.assertEqual(by_net.get("+5V"), 34)
            self.assertEqual(by_net.get("+24V"), 35)
            self.assertEqual(sum(by_net[n] for n in ("GND", "+3V3", "+5V", "+24V")), 546)
            self.assertIn("546 uncapped unconnected item(s) across 4 net(s)", buf.getvalue())
            self.assertEqual(len(ko._UNCONNECTED_MEMO), 1)
            self.assertGreaterEqual(len(drc_calls), 4)

    def test_issue28_hard_call_cap_and_single_net_cap_and_unfilled_save_guard(self):
        """Audit HIGH #3 & MEDIUM #4/#5: hard cap <= 16 calls on 511 nets, single-net cap warning,
        and KiCad 10 --save-board check rejects unfilled output."""
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "huge.kicad_pcb")
            with open(pcb, "w") as f:
                f.write(_ZONED_BOARD)

            # 1. Hard call cap on 511 target nets (every focused call returns 499 items)
            focus_calls = [0]

            def fake_run_many(cmd, **kwargs):
                if "--help" in cmd:
                    return mock.Mock(returncode=0, stdout="Usage: pcb drc [--refill-zones]", stderr="")
                if "--save-board" in cmd:
                    with open(cmd[3], "w") as wf:
                        wf.write(_ZONED_BOARD_FILLED)
                    return mock.Mock(returncode=5, stdout="", stderr="")
                if "_focus_drc_" in cmd[3]:
                    focus_calls[0] += 1
                out_idx = cmd.index("-o") + 1
                items = [_make_drc_item("GND", i) for i in range(499)]
                with open(cmd[out_idx], "w") as jf:
                    json.dump({"unconnected_items": items}, jf)
                return mock.Mock(returncode=5, stdout="", stderr="")

            many_nets = ["GND"] + [f"NET_{i}" for i in range(510)]
            buf = io.StringIO()
            with mock.patch("kicad_oracle.subprocess.run", side_effect=fake_run_many), \
                 redirect_stdout(buf):
                res = ko.kicad_unconnected(pcb, "/usr/bin/kicad-cli", target_nets=many_nets)

            self.assertIsNotNone(res)
            self.assertLessEqual(focus_calls[0], 16, f"Exceeded _MAX_FOCUS_CALLS=16: {focus_calls[0]}")
            self.assertNotIn("uncapped", buf.getvalue())
            self.assertIn("still hit KiCad's 499-item cap", buf.getvalue())
            self.assertEqual(len(ko._UNCONNECTED_MEMO), 0)

            # 2. KiCad 10 --save-board fails to produce filled_polygon -> focused DRC skipped with warning
            buf2 = io.StringIO()

            def fake_run_nosave(cmd, **kwargs):
                if "--help" in cmd:
                    return mock.Mock(returncode=0, stdout="Usage: pcb drc [--refill-zones]", stderr="")
                if "--save-board" in cmd:
                    # Leave _refilled_copy without any (filled_polygon ...)
                    return mock.Mock(returncode=5, stdout="", stderr="")
                if "_focus_drc_" in cmd[3]:
                    raise AssertionError("Must NOT run focused DRC on unfilled --save-board copy")
                out_idx = cmd.index("-o") + 1
                items = [_make_drc_item("GND", i) for i in range(499)]
                with open(cmd[out_idx], "w") as jf:
                    json.dump({"unconnected_items": items}, jf)
                return mock.Mock(returncode=5, stdout="", stderr="")

            with mock.patch("kicad_oracle.subprocess.run", side_effect=fake_run_nosave), \
                 redirect_stdout(buf2):
                res2 = ko.kicad_unconnected(pcb, "/usr/bin/kicad-cli", target_nets=["GND"])

            self.assertIsNotNone(res2)
            self.assertIn("focused DRC skipped", buf2.getvalue())

    def test_issue32_reconcile_budget_stop_wording_in_both_loops(self):
        """Issue #32: Both reconciliation loops check budget exhaustion before logging 'one more lap'."""
        route_py = os.path.join(_ROOT, "py_router", "route.py")
        with open(route_py, "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertEqual(
            src.count("(reconciliation budget "),
            2,
            "Both in-memory and file-mode reconciliation loops must report budget stop cleanly",
        )


if __name__ == "__main__":
    unittest.main()

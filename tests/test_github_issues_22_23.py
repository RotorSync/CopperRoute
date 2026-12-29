"""Regression tests for GitHub Issues #22 and #23."""
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))


class TestGitHubIssue22ParallelFrontiersCLI(unittest.TestCase):
    def tearDown(self):
        import single_ended_routing as ser
        ser.set_parallel_frontiers_override(None)

    def test_resolve_parallel_frontiers_defaults_env_and_cli_flags(self):
        import single_ended_routing as ser

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KICAD_PARALLEL_FRONTIERS", None)
            en, src, thr, note = ser.resolve_parallel_frontiers()
            self.assertTrue(en)
            self.assertEqual(src, "default")
            self.assertEqual(thr, 2)
            self.assertIn("enabled (default; up to 2 threads)", ser.parallel_frontiers_status_line())

            # --no-parallel & --workers 1 disable
            self.assertEqual(ser.resolve_parallel_frontiers(parallel_flag=False)[:2], (False, "--no-parallel"))
            self.assertIn("disabled (--no-parallel)", ser.parallel_frontiers_status_line(parallel_flag=False))
            self.assertEqual(ser.resolve_parallel_frontiers(workers_flag=1)[:2], (False, "--workers 1"))

            # --workers 8 caps at 2 with clear note
            en8, src8, thr8, note8 = ser.resolve_parallel_frontiers(workers_flag=8)
            self.assertTrue(en8)
            self.assertEqual(thr8, 2)
            self.assertIn("capped at 2", note8)

            # Conflicts / invalid values raise ValueError
            with self.assertRaises(ValueError):
                ser.resolve_parallel_frontiers(workers_flag=0)
            with self.assertRaises(ValueError):
                ser.resolve_parallel_frontiers(parallel_flag=False, workers_flag=2)
            with self.assertRaises(ValueError):
                ser.resolve_parallel_frontiers(parallel_flag=True, workers_flag=1)

        # Env var KICAD_PARALLEL_FRONTIERS=0 disables unless CLI overrides
        with mock.patch.dict(os.environ, {"KICAD_PARALLEL_FRONTIERS": "0"}):
            self.assertFalse(ser.resolve_parallel_frontiers()[0])
            self.assertIn("disabled (KICAD_PARALLEL_FRONTIERS=0)", ser.parallel_frontiers_status_line())
            self.assertTrue(ser.resolve_parallel_frontiers(parallel_flag=True)[0])
            self.assertTrue(ser.resolve_parallel_frontiers(workers_flag=2)[0])

            # Runtime override works without mutating os.environ
            ser.set_parallel_frontiers_override(True)
            self.assertTrue(ser._parallel_frontiers_enabled())
            self.assertEqual(os.environ.get("KICAD_PARALLEL_FRONTIERS"), "0")
            ser.set_parallel_frontiers_override(False)
            self.assertFalse(ser._parallel_frontiers_enabled())

    def test_readme_and_configuration_doc_mention_knobs_and_flags(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        with open(os.path.join(ROOT, "docs", "configuration.md"), encoding="utf-8") as f:
            cfg = f.read()
        for doc in (readme, cfg):
            self.assertIn("KICAD_PARALLEL_FRONTIERS", doc)
            self.assertIn("KICAD_INTERLEAVE_FRONTIERS", doc)
            self.assertIn("--no-parallel", doc)
            self.assertIn("--workers", doc)
            self.assertIn("--strict-exact-fill", doc)


class TestGitHubIssue23ExactFillRetriesAndFallbackDisclosure(unittest.TestCase):
    def tearDown(self):
        import kicad_exact_fill as kef
        kef.reset_exact_fill_fallbacks()
        kef.set_strict_exact_fill(False)
        kef._REFILL_MEMO.clear()
        kef._REFILL_FAILED.clear()

    def test_retries_transient_sigsegv_even_without_filled_polygons(self):
        """Issue #23: input with NO (filled_polygon ...) blocks MUST still retry
        transient rc=-11 at STAGE:fill and succeed when retry #2 passes."""
        import kicad_exact_fill as kef

        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "cr_in.kicad_pcb")
            # Deliberately NO (filled_polygon ...) block in input!
            with open(pcb, "w") as f:
                f.write('(kicad_pcb (version 20240108) (zone (net 1) (net_name "GND") (layer "In1.Cu") (polygon (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))))')

            calls = []
            def _flaky_fill(cmd, **kw):
                calls.append((cmd, kw.get("env")))
                if len(calls) == 1:
                    return mock.MagicMock(returncode=-11, stdout="STAGE:load\nSTAGE:repin\nSTAGE:fill\n", stderr="")
                dst = cmd[3]
                with open(dst, "w") as df:
                    df.write('(kicad_pcb (version 20240108) (zone (net 1) (net_name "GND") (layer "In1.Cu") (filled_polygon (layer "In1.Cu") (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))))')
                return mock.MagicMock(returncode=0, stdout="STAGE:load\nSTAGE:fill\nSTAGE:save\nREFILL_OK 1\n", stderr="")

            with mock.patch.object(kef, "find_kicad_python", return_value="/usr/bin/true"), \
                 mock.patch.object(kef.subprocess, "run", side_effect=_flaky_fill), \
                 mock.patch.object(kef.time, "sleep"):
                res, st = kef.refill_islands_ex(pcb)

            self.assertEqual(len(calls), 2, "Must retry transient rc=-11 even without filled_polygon in input")
            self.assertIsNotNone(calls[1][1], "Retry must pass isolated env")
            self.assertEqual(calls[1][1].get("OMP_NUM_THREADS"), "1")
            self.assertIsNotNone(res)
            self.assertTrue(st.ok)
            self.assertIn(("GND", "In1.Cu"), res)

    def test_write_filled_board_also_retries_transient_sigsegv(self):
        import kicad_exact_fill as kef

        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.kicad_pcb")
            dst_out = os.path.join(td, "out_filled.kicad_pcb")
            with open(src, "w") as f:
                f.write('(kicad_pcb (version 20240108))')

            calls = [0]
            def _flaky_wfb(cmd, **kw):
                calls[0] += 1
                if calls[0] <= 2:
                    return mock.MagicMock(returncode=-11, stdout="STAGE:fill\n", stderr="")
                with open(cmd[3], "w") as df:
                    df.write('(kicad_pcb (version 20240108) (filled_polygon))')
                return mock.MagicMock(returncode=0, stdout="REFILL_OK 1\n", stderr="")

            with mock.patch.object(kef, "find_kicad_python", return_value="/usr/bin/true"), \
                 mock.patch.object(kef.subprocess, "run", side_effect=_flaky_wfb), \
                 mock.patch.object(kef.time, "sleep"):
                st = kef.write_filled_board(src, dst_out)

            self.assertEqual(calls[0], 3)
            self.assertTrue(st.ok)
            self.assertTrue(os.path.isfile(dst_out))

    def test_fallback_ledger_and_strict_exact_fill(self):
        import kicad_exact_fill as kef

        kef.reset_exact_fill_fallbacks()
        kef.set_strict_exact_fill(False)
        st = kef.RefillStatus("refill_failed", "rc=-11 last=STAGE:fill attempts=3")
        kef.record_exact_fill_fallback("pour_guard", st)
        fbs = kef.get_exact_fill_fallbacks()
        self.assertEqual(len(fbs), 1)
        self.assertEqual(fbs[0]["stage"], "pour_guard")
        self.assertEqual(fbs[0]["reason"], "refill_failed")

        kef.set_strict_exact_fill(True)
        with self.assertRaises(RuntimeError) as ctx:
            kef.record_exact_fill_fallback("plane_fragility", st)
        self.assertIn("--strict-exact-fill", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

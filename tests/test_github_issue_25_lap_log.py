"""Regression test for GitHub Issue #25: reconciliation progress-loop lap-cap log."""
import os
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestIssue25ReconcileLapLog(unittest.TestCase):
    def test_both_reconcile_loops_report_lap_cap_on_final_lap(self):
        with open(os.path.join(_ROOT, "py_router", "route.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertEqual(
            src.count("if _lap10 + 1 < 3:"),
            2,
            "Both return_results=True and return_results=False reconciliation loops must guard lap-cap log",
        )
        self.assertEqual(
            src.count("stopping \"\n                              f\"(reached lap cap of 3)"),
            2,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

import subprocess
import unittest
from unittest import mock

from CryoNetRefine.data.output.metrics_validation import compute_qscore_chimerax


class QScoreTests(unittest.TestCase):
    @mock.patch("CryoNetRefine.data.output.metrics_validation.subprocess.run")
    def test_waits_for_chimerax_without_default_timeout(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=["ChimeraX"],
            returncode=0,
            stdout="Overall mean Q-Score: 0.4567\n",
        )

        score = compute_qscore_chimerax("model.cif", "map.mrc", 4.36)

        self.assertAlmostEqual(score, 0.4567)
        self.assertIsNone(run.call_args.kwargs["timeout"])

    @mock.patch("CryoNetRefine.data.output.metrics_validation.subprocess.run")
    def test_allows_an_explicit_timeout(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=["ChimeraX"],
            returncode=0,
            stdout="Overall mean Q-Score: 0.5\n",
        )

        compute_qscore_chimerax(
            "model.cif", "map.mrc", 3.0, timeout_sec=1200
        )

        self.assertEqual(run.call_args.kwargs["timeout"], 1200)


if __name__ == "__main__":
    unittest.main()

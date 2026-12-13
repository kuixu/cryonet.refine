"""Regression tests: geometry setup errors must stop refinement."""
from unittest.mock import patch
import unittest

import torch

import CryoNetRefine.libs.geometry.GeoMetric as geometry_module
from CryoNetRefine.libs.geometry.GeoMetric import GeoMetric


def _bare_metric():
    metric = GeoMetric.__new__(GeoMetric)
    metric._rmsd_grm_cache = None
    metric._rmsd_sites_cart_cache = None
    metric._rmsd_perm_tensor_cache = None
    metric._rmsd_cache_key = None
    metric._rmsd_failed_cache_keys = set()
    return metric


class GeometryFailFastTests(unittest.TestCase):
    def test_setup_failure_raises_preserves_cause_and_marks_key(self):
        calls = 0

        def fail_input(*args, **kwargs):
            nonlocal calls
            calls += 1
            raise KeyError("injected geometry initialization failure")

        metric = _bare_metric()
        coords = torch.zeros((3, 3), dtype=torch.float32)
        with patch.object(geometry_module.iotbx.pdb, "input", side_effect=fail_input):
            with self.assertRaisesRegex(
                RuntimeError, "GEOMETRY_RESTRAINT_SETUP_FAILED"
            ) as first:
                metric.compute_bond_angle_rmsd_from_pdb(
                    "broken.cif", coords, cache_key="case-crop-2"
                )
            self.assertIsInstance(first.exception.__cause__, KeyError)
            self.assertIn("case-crop-2", metric._rmsd_failed_cache_keys)
            self.assertIsNone(metric._rmsd_cache_key)
            self.assertIsNone(metric._rmsd_grm_cache)

            with self.assertRaisesRegex(
                RuntimeError, "previous setup failed"
            ):
                metric.compute_bond_angle_rmsd_from_pdb(
                    "broken.cif", coords, cache_key="case-crop-2"
                )

        self.assertEqual(calls, 1)


if __name__ == "__main__":
    unittest.main()

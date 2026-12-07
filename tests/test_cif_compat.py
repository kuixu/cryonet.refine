import tempfile
import unittest
from pathlib import Path

import gemmi

from CryoNetRefine.data.parse.cif_compat import remove_redundant_struct_asym


class CifCompatTest(unittest.TestCase):
    def test_removes_identical_id_only_loop(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "in.cif", Path(d) / "out.cif"
            src.write_text("data_x\nloop_\n_struct_asym.id\nA\nB\nloop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\nB 2\n")
            original = src.read_bytes()
            self.assertEqual(remove_redundant_struct_asym(src, dst), dst)
            self.assertEqual(src.read_bytes(), original)
            self.assertEqual(list(gemmi.cif.read(str(dst))[0].find_values("_struct_asym.id")), ["A", "B"])

    def test_rejects_conflicting_ids(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "in.cif", Path(d) / "out.cif"
            src.write_text("data_x\nloop_\n_struct_asym.id\nA\nloop_\n_struct_asym.id\n_struct_asym.entity_id\nB 1\n")
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                remove_redundant_struct_asym(src, dst)
            self.assertFalse(dst.exists())

    def test_valid_input_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.cif"
            src.write_text("data_x\n_entry.id x\n")
            self.assertEqual(remove_redundant_struct_asym(src, Path(d) / "out.cif"), src)


if __name__ == "__main__":
    unittest.main()

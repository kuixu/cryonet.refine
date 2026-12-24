from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from CryoNetRefine.data.output import metrics_validation as validation


PDB = """ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C
HETATM    2  P   ATP A   2       1.000   0.000   0.000  1.00 20.00           P
HETATM    3 MG    MG Z   3       2.000   0.000   0.000  1.00 20.00          MG
"""
CIF = """data_test
loop_
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.label_alt_id
_atom_site.occupancy
_atom_site.B_iso_or_equiv
1 C CA ALA X 1 A 1 0 0 0 . 1 20
2 P P ATP Y . A 2 1 0 0 . 1 20
3 MG MG MG W . Z 3 2 0 0 . 1 20
"""


class ValidationChainTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_author_ids_and_real_loss(self):
        for name, text, expected in (("a.pdb", PDB, 2), ("b.cif", CIF, 2),
                                     ("c.mmcif", CIF.split("3 MG")[0], 1)):
            path = self.folder / name
            path.write_text(text)
            result = validation._author_chain_metrics(path, {"chains": 3})
            self.assertEqual(result, dict(chains=expected, author_chain_ids=expected,
                                          protein_chains=1, phenix_chains=3))
            self.assertEqual(validation._author_chain_metrics(path, result), result)

    def test_no_assumed_author_ids(self):
        for name, text in (("a.pdb", "MODEL        1\n" + PDB + "ENDMDL\nMODEL        2\n" + PDB + "ENDMDL\n"),
                           ("b.cif", CIF.replace("_atom_site.auth_asym_id", "_atom_site.other_id"))):
            path = self.folder / name
            path.write_text(text)
            self.assertEqual(validation._author_chain_metrics(path, {"chains": 3}), {})

    @mock.patch.object(validation, "_run_bash_with_env", side_effect=AssertionError)
    @mock.patch.object(validation, "compute_qscore_chimerax", return_value=0.25)
    def test_fresh_and_legacy_reports(self, qscore, _run):
        path = self.folder / "model.mmcif"
        path.write_text(CIF)
        log = path.with_suffix(".vc")
        log.write_text("Clashscore EMRinger Score: CaBLAM found have outlier conformations.\n"
                       + validation.PHENIX_RNA_VALIDATE_DONE_MARKER)
        vcx = path.with_suffix(".vcx")
        with mock.patch.object(validation, "parse_vc", return_value={"chains": 3}), \
             mock.patch.object(validation, "compute_csscore", return_value=0.5):
            validation.run_validation("a.map", path, 3)
        metrics = validation.load_vcx_metrics(vcx)
        self.assertEqual(metrics["chains"], 2)
        self.assertEqual(metrics["phenix_chains"], 3)
        legacy = {**metrics, "chains": 3}
        for key in ("phenix_chains", "author_chain_ids", "protein_chains"):
            legacy.pop(key)
        validation._write_vcx_from_metrics(vcx, "original", legacy)
        validation.run_validation("a.map", path, 3)
        updated = vcx.read_bytes()
        validation.run_validation("a.map", path, 3)
        self.assertEqual(vcx.read_bytes(), updated)
        self.assertTrue(updated.startswith(b"original "))
        self.assertEqual(validation.load_vcx_metrics(vcx)["chains"], 2)
        self.assertEqual(validation.load_vcx_metrics(vcx)["QScore"], 0.25)
        qscore.assert_called_once()
        self.assertEqual(path.read_text(), CIF)

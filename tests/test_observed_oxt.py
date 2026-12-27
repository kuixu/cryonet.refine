"""Observed terminal atoms must survive the real polymer parser."""
import os
from pathlib import Path
import pickle
import unittest

import gemmi

from CryoNetRefine.data.parse.mmcif import parse_polymer


class ObservedOXT(unittest.TestCase):
    def parse(self, with_oxt):
        mols_dir = Path(os.environ.get("CRYONET_REFINE_ASSET_DIR",
            "/mnt/cryonet/data3/xk/data/cryomodels/cryonet.refine")) / "mols"
        with (mols_dir / "ALA.pkl").open("rb") as handle:
            mol = pickle.load(handle)
        chain = gemmi.Chain("A")
        residue = gemmi.Residue()
        residue.name = "ALA"
        residue.seqid = gemmi.SeqId(17, " ")
        residue.entity_type = gemmi.EntityType.Polymer
        names = ["N", "CA", "C", "O", "CB"] + (["OXT"] if with_oxt else [])
        for index, name in enumerate(names):
            atom = gemmi.Atom()
            atom.name = name
            atom.element = gemmi.Element(name[0])
            atom.pos = gemmi.Position(index + 1, 2, 3)
            atom.b_iso = 27
            residue.add_atom(atom)
        chain.add_residue(residue)
        return parse_polymer(chain.get_polymer(), gemmi.PolymerType.PeptideL,
            ["ALA"], "A", "A", "1", {"ALA": mol}, str(mols_dir))

    def test_observed_terminal_oxygen_is_not_dropped(self):
        residue = self.parse(True).residues[0]
        atoms = {atom.name: atom for atom in residue.atoms}
        self.assertEqual(len(atoms), 6)
        self.assertEqual(atoms["OXT"].coords, (6.0, 2.0, 3.0))
        self.assertEqual(atoms["OXT"].bfactor, 27)
        self.assertTrue(atoms["OXT"].is_present)

    def test_absent_terminal_oxygen_is_not_invented(self):
        names = [atom.name for atom in self.parse(False).residues[0].atoms]
        self.assertEqual(len(names), 5)
        self.assertNotIn("OXT", names)


if __name__ == "__main__":
    unittest.main()

import contextlib
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Optional
from pathlib import Path
import gemmi
import numpy as np
from rdkit import rdBase
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import Mol
from sklearn.neighbors import KDTree
from CryoNetRefine.data import const
from CryoNetRefine.data.mol import load_molecules
from CryoNetRefine.data.parse.metal_coordination import (
    AutoMetalRestraintOptions,
    build_default_metal_restraints,
)
from CryoNetRefine.data.parse.secondary_structure_restraints import (
    build_default_secondary_structure_restraints,
    merge_restraint_payloads,
)
from CryoNetRefine.data.utils import status_payload, update_status
from CryoNetRefine.data.types import (
    AtomV2,
    BondV2,
    Chain,
    Coords,
    Ensemble,
    Interface,
    Residue,
    StructureInfo,
    StructureV2,
)

####################################################################################################
# DATACLASSES
####################################################################################################


@dataclass(frozen=True, slots=True)
class ParsedAtom:
    """A parsed atom object."""

    name: str
    coords: tuple[float, float, float]
    is_present: bool
    bfactor: float
    plddt: Optional[float] = None


@dataclass(frozen=True, slots=True)
class ParsedBond:
    """A parsed bond object."""

    atom_1: int
    atom_2: int
    type: int


@dataclass(frozen=True, slots=True)
class ParsedResidue:
    """A parsed residue object."""

    name: str
    type: int
    idx: int
    atoms: list[ParsedAtom]
    bonds: list[ParsedBond]
    orig_idx: Optional[str]
    auth_seq_id: str
    ins_code: str
    auth_comp_id: str
    atom_center: int
    atom_disto: int
    is_standard: bool
    is_present: bool


@dataclass(frozen=True, slots=True)
class ParsedChain:
    """A parsed chain object."""

    name: str
    auth_asym_id: str
    entity: str
    type: int
    residues: list[ParsedResidue]
    sequence: Optional[str] = None


@dataclass(frozen=True, slots=True)
class ParsedConnection:
    """A parsed connection object."""

    chain_1: str
    chain_2: str
    residue_index_1: int
    residue_index_2: int
    atom_index_1: str
    atom_index_2: str
    connection_type: str


@dataclass(frozen=True, slots=True)
class ParsedStructure:
    """A parsed structure object."""

    data: StructureV2
    info: StructureInfo
    sequences: dict[str, str]
    default_user_restraints: dict[str, Any] | None = None


####################################################################################################
# HELPERS
####################################################################################################


def get_mol(ccd: str, mols: dict, moldir: str) -> Mol:
    """Get mol from CCD code.

    Return mol with ccd from mols if it is in mols. Otherwise load it from moldir,
    add it to mols, and return the mol. Returns None if the molecule cannot be found.
    """
    mol = mols.get(ccd)
    if mol is None:
        # Load molecule
        try:
            mol = load_molecules(moldir, [ccd])[ccd]
            
            # Add to resource
            if isinstance(mols, dict):
                mols[ccd] = mol
            else:
                mols.set(ccd, mol)
        except (ValueError, KeyError) as e:
            # Skip molecules that cannot be found (e.g., metal ions like MG)
            if ccd != "N": # gap token
                print(f"⚠️  Warning: Skipping ligand '{ccd}' - not found in CCD database: {e}")
            return None

    return mol


def get_dates(block: gemmi.cif.Block) -> tuple[str, str, str]:
    """Get the deposited, released, and last revision dates.

    Parameters
    ----------
    block : gemmi.cif.Block
        The block to process.

    Returns
    -------
    str
        The deposited date.
    str
        The released date.
    str
        The last revision date.

    """
    deposited = "_pdbx_database_status.recvd_initial_deposition_date"
    revision = "_pdbx_audit_revision_history.revision_date"
    deposit_date = revision_date = release_date = ""
    with contextlib.suppress(Exception):
        deposit_date = block.find([deposited])[0][0]
        release_date = block.find([revision])[0][0]
        revision_date = block.find([revision])[-1][0]

    return deposit_date, release_date, revision_date


def get_resolution(block: gemmi.cif.Block) -> float:
    """Get the resolution from a gemmi structure.

    Parameters
    ----------
    block : gemmi.cif.Block
        The block to process.

    Returns
    -------
    float
        The resolution.

    """
    resolution = 0.0
    for res_key in (
        "_refine.ls_d_res_high",
        "_em_3d_reconstruction.resolution",
        "_reflns.d_resolution_high",
    ):
        with contextlib.suppress(Exception):
            resolution = float(block.find([res_key])[0].str(0))
            break
    return resolution


def get_method(block: gemmi.cif.Block) -> str:
    """Get the method from a gemmi structure.

    Parameters
    ----------
    block : gemmi.cif.Block
        The block to process.

    Returns
    -------
    str
        The method.

    """
    method = ""
    method_key = "_exptl.method"
    with contextlib.suppress(Exception):
        methods = block.find([method_key])
        method = ",".join([m.str(0).lower() for m in methods])

    return method


def get_experiment_conditions(
    block: gemmi.cif.Block,
) -> tuple[Optional[float], Optional[float]]:
    """Get temperature and pH.

    Parameters
    ----------
    block : gemmi.cif.Block
        The block to process.

    Returns
    -------
    tuple[float, float]
        The temperature and pH.
    """
    temperature = None
    ph = None

    keys_t = [
        "_exptl_crystal_grow.temp",
        "_pdbx_nmr_exptl_sample_conditions.temperature",
    ]
    for key in keys_t:
        with contextlib.suppress(Exception):
            temperature = float(block.find([key])[0][0])
            break

    keys_ph = ["_exptl_crystal_grow.pH", "_pdbx_nmr_exptl_sample_conditions.pH"]
    with contextlib.suppress(Exception):
        for key in keys_ph:
            ph = float(block.find([key])[0][0])
            break

    return temperature, ph


def get_unk_token(dtype: gemmi.PolymerType) -> str:
    """Get the unknown token for a given entity type.

    Parameters
    ----------
    dtype : gemmi.EntityType
        The entity type.

    Returns
    -------
    str
        The unknown token.

    """
    if dtype == gemmi.PolymerType.PeptideL:
        unk = const.unk_token["PROTEIN"]
    elif dtype == gemmi.PolymerType.Dna:
        unk = const.unk_token["DNA"]
    elif dtype == gemmi.PolymerType.Rna:
        unk = const.unk_token["RNA"]
    else:
        msg = f"Unknown polymer type: {dtype}"
        raise ValueError(msg)

    return unk


def get_author_seq_fields(seqid: gemmi.SeqId) -> tuple[str, str, str]:
    """Extract author residue numbering fields from a gemmi SeqId."""

    auth_seq_id = str(seqid.num)
    ins_code = str(seqid.icode).strip() or "?"
    orig_idx = auth_seq_id if ins_code == "?" else f"{auth_seq_id}{ins_code}"
    return auth_seq_id, ins_code, orig_idx


def extract_sequence_from_polymer_with_gaps(
    polymer: gemmi.ResidueSpan,
    polymer_type: gemmi.PolymerType,
    chain_id: str,
) -> tuple[list[str], dict[int, int]]:
    """
    Extract sequence from polymer structure, filling gaps to preserve missing residue positions.
    
    This function:
    1. Detects gaps in residue numbering
    2. Fills gaps with UNK tokens to preserve sequence positions
    3. Returns both the sequence and a mapping from sequence index to polymer index
    
    Parameters
    ----------
    polymer : gemmi.ResidueSpan
        The polymer to process.
    polymer_type : gemmi.PolymerType
        The polymer type.
    chain_id : str
        The chain identifier for logging.
        
    Returns
    -------
    tuple[list[str], dict[int, int]]
        - Extracted sequence with gaps filled with UNK
        - Mapping from sequence index to polymer index (for residues that exist)
    """
    print(f"Extracting sequence with gap detection for chain {chain_id}...")
    
    # Get unknown token
    unk_token = get_unk_token(polymer_type)
    
    residue_info = []
    
    # Collect all residues with their sequence numbers
    for polymer_idx, residue in enumerate(polymer):
        res_name = residue.name
        seq_id = residue.seqid
        res_number = seq_id.num
        residue_info.append((res_number, res_name, polymer_idx))
    
    if not residue_info:
        print(f"    ⚠️  No residues found in chain {chain_id}")
        return [], {}
    
    # Sort by residue number
    residue_info.sort(key=lambda x: x[0])
    
    # Build sequence with gaps filled
    filled_sequence = []
    seq_to_polymer_map = {}  # Maps sequence index to polymer index
    prev_number = None
    
    for res_number, res_name, polymer_idx in residue_info:
        # Check for gaps and fill with UNK
        if prev_number is not None:
            gap_size = res_number - prev_number - 1
            if gap_size > 0:
                print(f"    🔍 Gap detected: positions {prev_number + 1} to {res_number - 1} ({gap_size} residues)")
                for gap_i in range(gap_size):
                    filled_sequence.append(unk_token)
                    # Gap positions don't map to polymer (will be marked as not present)
        
        # Add current residue
        seq_idx = len(filled_sequence)
        filled_sequence.append(res_name)
        seq_to_polymer_map[seq_idx] = polymer_idx
        prev_number = res_number
    
    print(f"    ✅ Extracted sequence length: {len(filled_sequence)} (includes {filled_sequence.count(unk_token)} gaps)")
    return filled_sequence, seq_to_polymer_map


def compute_covalent_ligands(
    connections: list[gemmi.Connection],
    subchain_map: dict[tuple[str, int], str],
    entities: dict[str, gemmi.Entity],
) -> set[str]:
    """Compute the covalent ligands from a list of connections.

    Parameters
    ----------
    connections: list[gemmi.Connection]
        The connections to process.
    subchain_map: dict[tuple[str, int], str]
        The mapping from chain, residue index to subchain name.
    entities: dict[str, gemmi.Entity]
        The entities in the structure.

    Returns
    -------
    set
        The covalent ligand subchains.

    """
    # Get covalent chain ids
    covalent_chain_ids = set()
    for connection in connections:
        if connection.type.name != "Covale":
            continue

        # Map to correct subchain
        chain_1_name = connection.partner1.chain_name
        chain_2_name = connection.partner2.chain_name

        res_1_id = connection.partner1.res_id.seqid
        res_1_id = str(res_1_id.num) + str(res_1_id.icode).strip()

        res_2_id = connection.partner2.res_id.seqid
        res_2_id = str(res_2_id.num) + str(res_2_id.icode).strip()

        subchain_1 = subchain_map[(chain_1_name, res_1_id)]
        subchain_2 = subchain_map[(chain_2_name, res_2_id)]

        # If non-polymer or branched, add to set
        entity_1 = entities[subchain_1].entity_type.name
        entity_2 = entities[subchain_2].entity_type.name

        if entity_1 in {"NonPolymer", "Branched"}:
            covalent_chain_ids.add(subchain_1)
        if entity_2 in {"NonPolymer", "Branched"}:
            covalent_chain_ids.add(subchain_2)

    return covalent_chain_ids


def compute_interfaces(atom_data: np.ndarray, chain_data: np.ndarray) -> np.ndarray:
    """Compute the chain-chain interfaces from a gemmi structure.

    Parameters
    ----------
    atom_data : list[tuple]
        The atom data.
    chain_data : list[tuple]
        The chain data.

    Returns
    -------
    list[tuple[int, int]]
        The interfaces.

    """
    # Compute chain_id per atom
    chain_ids = []
    for idx, chain in enumerate(chain_data):
        chain_ids.extend([idx] * chain["atom_num"])
    chain_ids = np.array(chain_ids)

    # Filter to present atoms
    coords = atom_data["coords"]
    mask = atom_data["is_present"]

    coords = coords[mask]
    chain_ids = chain_ids[mask]

    # Compute the distance matrix
    tree = KDTree(coords, metric="euclidean")
    query = tree.query_radius(coords, const.atom_interface_cutoff)

    # Get unique chain pairs
    interfaces = set()
    for c1, pairs in zip(chain_ids, query):
        chains = np.unique(chain_ids[pairs])
        chains = chains[chains != c1]
        interfaces.update((c1, c2) for c2 in chains)

    # Get unique chain pairs
    interfaces = [(min(i, j), max(i, j)) for i, j in interfaces]
    interfaces = list({(int(i), int(j)) for i, j in interfaces})
    interfaces = np.array(interfaces, dtype=Interface)
    return interfaces


####################################################################################################
# PARSING
####################################################################################################


def parse_ccd_residue(  # noqa: PLR0915, C901
    name: str,
    ref_mol: Mol,
    res_idx: int,
    gemmi_mol: Optional[gemmi.Residue] = None,
    is_covalent: bool = False,
) -> Optional[ParsedResidue]:
    """Parse an MMCIF ligand.

    First tries to get the SMILES string from the RCSB.
    Then, tries to infer atom ordering using RDKit.

    Parameters
    ---------- 
        The name of the molecule to parse.
    components : dict
        The preprocessed PDB components dictionary.
    res_idx : int
        The residue index.
    gemmi_mol : Optional[gemmi.Residue]
        The PDB molecule, as a gemmi Residue object, if any.

    Returns
    -------
    ParsedResidue, optional
       The output ParsedResidue, if successful.

    """
    # Check if we have a PDB structure for this residue,
    # it could be a missing residue from the sequence
    is_present = gemmi_mol is not None

    # Save original index (required for parsing connections)
    if is_present:
        auth_seq_id, ins_code, orig_idx = get_author_seq_fields(gemmi_mol.seqid)
        auth_comp_id = gemmi_mol.name
    else:
        auth_seq_id = str(res_idx + 1)
        ins_code = "?"
        orig_idx = "404"
        auth_comp_id = name

    # Remove hydrogens
    ref_mol = AllChem.RemoveHs(ref_mol, sanitize=False)

    # Check if this is a single atom CCD residue
    if ref_mol.GetNumAtoms() == 1:
        pos = (0, 0, 0)
        bfactor = 0
        if is_present:
            pos = (
                gemmi_mol[0].pos.x,
                gemmi_mol[0].pos.y,
                gemmi_mol[0].pos.z,
            )
            bfactor = gemmi_mol[0].b_iso
        ref_atom = ref_mol.GetAtoms()[0]
        atom = ParsedAtom(
            name=ref_atom.GetProp("name"),
            coords=pos,
            is_present=is_present,
            bfactor=bfactor,
        )
        unk_prot_id = const.unk_token_ids["PROTEIN"]
        residue = ParsedResidue(
            name=name,
            type=unk_prot_id,
            atoms=[atom],
            bonds=[],
            idx=res_idx,
            orig_idx=orig_idx,
            auth_seq_id=auth_seq_id,
            ins_code=ins_code,
            auth_comp_id=auth_comp_id,
            atom_center=0,  # Placeholder, no center
            atom_disto=0,  # Placeholder, no center
            is_standard=False,
            is_present=is_present,
        )
        return residue

    # If multi-atom, start by getting the PDB coordinates
    pdb_pos = {}
    bfactor = {}
    pdb_heavy_atom_names = set()
    if is_present:
        # Match atoms based on names
        for atom in gemmi_mol:
            atom: gemmi.Atom
            pos = (atom.pos.x, atom.pos.y, atom.pos.z)
            pdb_pos[atom.name] = pos
            bfactor[atom.name] = atom.b_iso
            element_name = atom.element.name.upper()
            if element_name not in {"H", "D", "T"}:
                pdb_heavy_atom_names.add(atom.name)
    # Parse each atom in order of the reference mol
    atoms = []
    atom_idx = 0
    idx_map = {}  # Used for bonds later
    ref_atom_names = set()

    for i, atom in enumerate(ref_mol.GetAtoms()):
        # Get atom name, charge, element and reference coordinates
        atom_name = atom.GetProp("name")
        ref_atom_names.add(atom_name)

        # If the atom is a leaving atom, skip if not in the PDB and is_covalent
        if (
            atom.HasProp("leaving_atom")
            and int(atom.GetProp("leaving_atom")) == 1
            and is_covalent
            and (atom_name not in pdb_pos)
        ):
            continue

        # Get PDB coordinates, if any
        coords = pdb_pos.get(atom_name)
        if coords is None:
            atom_is_present = False
            coords = (0, 0, 0)
        else:
            atom_is_present = True

        # Add atom to list
        atoms.append(
            ParsedAtom(
                name=atom_name,
                coords=coords,
                is_present=atom_is_present,
                bfactor=bfactor.get(atom_name, 0),
            )
        )
        idx_map[i] = atom_idx
        atom_idx += 1

    unmatched_pdb_atoms = sorted(pdb_heavy_atom_names - ref_atom_names)
    if unmatched_pdb_atoms:
        # missing_ref_atoms = sorted(ref_atom_names - set(pdb_pos))

        ccd_url = f"https://www.rcsb.org/ligand/{name}"
        ccd_cif_url = f"https://files.rcsb.org/ligands/view/{name}.cif"

        expected_atoms = ", ".join(sorted(ref_atom_names))
        unmatched_atoms = ", ".join(unmatched_pdb_atoms)

        update_status(
            STATUS_DIR,
            status_payload(
            "Refining...Warning: Ligand atom-name mismatch while parsing "
            f"{name} auth_seq_id={auth_seq_id}: "
            f"{len(unmatched_pdb_atoms)} input heavy atoms do not match "
            f"the CCD/reference atom names ({unmatched_atoms}). "
            f"Expected CCD heavy atoms: ({expected_atoms}). "
            "This usually indicates that the input ligand definition differs "
            "from the wwPDB Chemical Component Dictionary (CCD) reference "
            "(e.g. renamed atoms or a non-standard/custom ligand export ...). "
            "This ligand instance will be skipped during refinement and "
            "geometry processing. "
            f"Please compare your ligand against the CCD definition: {ccd_url} "
            f"(CCD CIF: {ccd_cif_url})",
            progress=15,
            enable_progress=False,),
        )
        _record_unmatched_ccd_ligand(name)
        return None
    # Load bonds
    bonds = []
    unk_bond = const.bond_type_ids[const.unk_bond_type]
    for bond in ref_mol.GetBonds():
        idx_1 = bond.GetBeginAtomIdx()
        idx_2 = bond.GetEndAtomIdx()

        # Skip bonds with atoms ignored
        if (idx_1 not in idx_map) or (idx_2 not in idx_map):
            continue

        idx_1 = idx_map[idx_1]
        idx_2 = idx_map[idx_2]
        start = min(idx_1, idx_2)
        end = max(idx_1, idx_2)
        bond_type = bond.GetBondType().name
        bond_type = const.bond_type_ids.get(bond_type, unk_bond)
        bonds.append(ParsedBond(start, end, bond_type))

    unk_prot_id = const.unk_token_ids["PROTEIN"]
    return ParsedResidue(
        name=name,
        type=unk_prot_id,
        atoms=atoms,
        bonds=bonds,
        idx=res_idx,
        atom_center=0,
        atom_disto=0,
        orig_idx=orig_idx,
        auth_seq_id=auth_seq_id,
        ins_code=ins_code,
        auth_comp_id=auth_comp_id,
        is_standard=False,
        is_present=is_present,
    )


def parse_polymer(  # noqa: C901, PLR0915, PLR0912
    polymer: gemmi.ResidueSpan,
    polymer_type: gemmi.PolymerType,
    sequence: list[str],
    chain_id: str,
    auth_asym_id: str,
    entity: str,
    mols: dict[str, Mol],
    moldir: str,
) -> Optional[ParsedChain]:
    """Process a gemmi Polymer into a chain object.

    Performs alignment of the full sequence to the polymer
    residues. Loads coordinates and masks for the atoms in
    the polymer, following the ordering in const.atom_order.

    Parameters
    ----------
    polymer : gemmi.ResidueSpan
        The polymer to process.
    polymer_type : gemmi.PolymerType
        The polymer type.
    sequence : str
        The full sequence of the polymer.
    chain_id : str
        The chain identifier.
    entity : str
        The entity name.
    components : dict[str, Mol]
        The preprocessed PDB components dictionary.

    Returns
    -------
    ParsedChain, optional
        The output chain, if successful.

    Raises
    ------
    ValueError
        If the alignment fails.

    """
    # ====================== NEW: Handle missing sequence ======================
    # If sequence is empty or None, extract from structure with gap detection
    use_direct_mapping = False
    seq_to_polymer_map = None
    # if not sequence or len(sequence) == 0:
    if True:
        print(f"Chain {chain_id}: No header sequence, extracting from structure")
        sequence, seq_to_polymer_map = extract_sequence_from_polymer_with_gaps(
            polymer, polymer_type, chain_id
        )
        if not sequence:
            print(f"Chain {chain_id}: Failed to extract sequence")
            return None
        use_direct_mapping = True  # Use direct mapping instead of alignment
    # =========================================================================
    
    # Ignore microheterogeneities (pick first)
    sequence = [gemmi.Entity.first_mon(item) for item in sequence]

    # Get coordinates and masks
    ref_res = set(const.tokens)
    parsed = []
    
    # Prepare iteration: either direct mapping or alignment-based
    if use_direct_mapping:
        # ========== Direct mapping mode (no alignment needed) ==========
        print(f"    Using direct mapping mode for chain {chain_id}")
        # Create an iterable that yields (j, res_name, res, name_to_atom)
        def direct_map_iterator():
            for j, res_name in enumerate(sequence):
                if j in seq_to_polymer_map:
                    polymer_idx = seq_to_polymer_map[j]
                    res = polymer[polymer_idx]
                    name_to_atom = {a.name.upper(): a for a in res}
                else:
                    # This is a gap position (missing residue)
                    res = None
                    name_to_atom = {}
                yield j, res_name, res, name_to_atom
        residue_iterator = direct_map_iterator()
    else:
        # ========== Alignment mode (original logic) ==========
        # Align full sequence to polymer residues
        result = gemmi.align_sequence_to_polymer(
            sequence,
            polymer,
            polymer_type,
            gemmi.AlignmentScoring(),
        )
        # Create an iterable that yields (j, res_name, res, name_to_atom)
        def alignment_iterator():
            i = 0
            for j, match in enumerate(result.match_string):
                res_name = sequence[j]
                res = None
                name_to_atom = {}
                
                if match == "|":
                    res = polymer[i]
                    name_to_atom = {a.name.upper(): a for a in res}
                    
                    # Double check the match
                    if res.name != res_name:
                        msg = "Alignment mismatch!"
                        raise ValueError(msg, res.name, res_name)
                    
                    i += 1
                yield j, res_name, res, name_to_atom
        residue_iterator = alignment_iterator()
    
    # ========== Unified residue processing loop ==========
    for j, res_name, res, name_to_atom in residue_iterator:
        auth_comp_id = res.name if res is not None else res_name

        # Map MSE to MET, put the selenium atom in the sulphur column
        if res_name == "MSE":
            res_name = "MET"
            if "SE" in name_to_atom:
                name_to_atom["SD"] = name_to_atom["SE"]

        # Handle non-standard residues
        elif res_name not in ref_res:
            modified_mol = get_mol(res_name, mols, moldir)
            if modified_mol is None:
                # Skip residue if mol not found
                continue
            residue = parse_ccd_residue(
                name=res_name,
                ref_mol=modified_mol,
                res_idx=j,
                gemmi_mol=res,
                is_covalent=True,
            )
            if residue is not None:
                parsed.append(residue)
            continue

        # Load regular residues
        ref_mol = get_mol(res_name, mols, moldir)
        if ref_mol is None:
            # Skip residue if mol not found
            continue
        ref_mol = AllChem.RemoveHs(ref_mol, sanitize=False)

        # Only use reference atoms set in constants
        ref_name_to_atom = {a.GetProp("name"): a for a in ref_mol.GetAtoms()}
        ref_atoms = [ref_name_to_atom[a] for a in const.ref_atoms[res_name]]

        # OXT is outside the internal peptide atom template, but an observed
        # terminal oxygen is part of the user's model. Retain its actual
        # coordinates and CCD chemistry; never synthesize an absent OXT.
        if polymer_type in (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD):
            if "OXT" in name_to_atom and "OXT" not in const.ref_atoms[res_name]:
                if "OXT" not in ref_name_to_atom:
                    raise ValueError(f"Observed OXT has no CCD reference in {res_name}")
                ref_atoms.append(ref_name_to_atom["OXT"])

        # Check if this is the first residue (5'-terminal for DNA/RNA) and add OP3 atom
        is_first_residue = (j == 0)
        if is_first_residue and polymer_type in [gemmi.PolymerType.Dna, gemmi.PolymerType.Rna]:
            # Add OP3 atom to the reference atoms for the first residue
            # Find the P atom to calculate OP3 position
            p_atom = ref_name_to_atom.get("P")
            if p_atom is not None:
                # Create a virtual OP3 atom
                op3_atom = type('Atom', (), {
                    'GetProp': lambda self, prop: 'OP3' if prop == 'name' else None,
                    'GetIdx': lambda self: p_atom.GetIdx(),  # Use P atom's index as reference
                    'GetAtomicNum': lambda self: 8,  # Oxygen
                    'GetFormalCharge': lambda self: -1,  # Phosphate oxygen
                    'GetChiralTag': lambda self: 0
                })()
                ref_atoms.insert(0, op3_atom)  # Insert at the beginning

        # Check if this is the last residue (C-terminal) and add OXT atom
        # is_last_residue = (j == len(result.match_string) - 1) and (polymer_type == gemmi.PolymerType.PeptideL)
        # if is_last_residue:
        #     # Add OXT atom to the reference atoms for the last residue
        #     # Find the C atom to calculate OXT position
        #     c_atom = ref_name_to_atom.get("C")
        #     if c_atom is not None:
        #         # Create a virtual OXT atom
        #         oxt_atom = type('Atom', (), {
        #             'GetProp': lambda self, prop: 'OXT' if prop == 'name' else None,
        #             'GetIdx': lambda self: c_atom.GetIdx(),  # Use C atom's index as reference
        #             'GetAtomicNum': lambda self: 8,  # Oxygen
        #             'GetFormalCharge': lambda self: 0,
        #             'GetChiralTag': lambda self: 0
        #         })()
        #         ref_atoms.append(oxt_atom)

        # Iterate, always in the same order
        atoms: list[ParsedAtom] = []

        for ref_atom in ref_atoms:
            # Get atom name
            atom_name = ref_atom.GetProp("name")
            # if atom_name == "OXT":
            #     continue
            # Get coordinates from PDB
            if atom_name == "OP3":
                # For OP3, check if it exists in the CIF file
                if "OP3" in name_to_atom:
                    atom: gemmi.Atom = name_to_atom["OP3"]
                    atom_is_present = True
                    coords = (atom.pos.x, atom.pos.y, atom.pos.z)
                    bfactor = atom.b_iso
                else:
                    # If OP3 not in CIF, calculate position based on P atom
                    if "P" in name_to_atom:
                        p_atom: gemmi.Atom = name_to_atom["P"]
                        # Simple OP3 positioning: offset from P atom
                        coords = (p_atom.pos.x - 1.48, p_atom.pos.y, p_atom.pos.z)  # 1.48 Å is typical P-OP3 bond length
                        atom_is_present = False
                        bfactor = p_atom.b_iso
                    else:
                        atom_is_present = False
                        coords = (0, 0, 0)
                        bfactor = 0
            elif atom_name == "OXT":
                # For OXT, check if it exists in the CIF file
                if "OXT" in name_to_atom:
                    atom: gemmi.Atom = name_to_atom["OXT"]
                    atom_is_present = True
                    coords = (atom.pos.x, atom.pos.y, atom.pos.z)
                    bfactor = atom.b_iso
                else:
                    # If OXT not in CIF, calculate position based on C atom
                    if "C" in name_to_atom:
                        c_atom: gemmi.Atom = name_to_atom["C"]
                        # Simple OXT positioning: offset from C atom
                        coords = (c_atom.pos.x + 1.23, c_atom.pos.y, c_atom.pos.z)  # 1.23 Å is typical C-OXT bond length
                        atom_is_present = False
                        bfactor = c_atom.b_iso
                    else:
                        atom_is_present = False
                        coords = (0, 0, 0)
                        bfactor = 0
            elif atom_name in name_to_atom:
                atom: gemmi.Atom = name_to_atom[atom_name]
                atom_is_present = True
                coords = (atom.pos.x, atom.pos.y, atom.pos.z)
                bfactor = atom.b_iso
            else:
                atom_is_present = False
                coords = (0, 0, 0)
                bfactor = 0

            # Add atom to list
            atoms.append(
                ParsedAtom(
                    name=atom_name,
                    coords=coords,
                    is_present=atom_is_present,
                    bfactor=bfactor,
                )
            )

        # Fix naming errors in arginine residues where NH2 is
        # incorrectly assigned to be closer to CD than NH1
        if (res is not None) and (res_name == "ARG"):
            ref_atoms: list[str] = const.ref_atoms["ARG"]
            cd = atoms[ref_atoms.index("CD")]
            nh1 = atoms[ref_atoms.index("NH1")]
            nh2 = atoms[ref_atoms.index("NH2")]

            cd_coords = np.array(cd.coords)
            nh1_coords = np.array(nh1.coords)
            nh2_coords = np.array(nh2.coords)

            if all(atom.is_present for atom in (cd, nh1, nh2)) and (
                np.linalg.norm(nh1_coords - cd_coords)
                > np.linalg.norm(nh2_coords - cd_coords)
            ):
                atoms[ref_atoms.index("NH1")] = replace(nh1, coords=nh2.coords)
                atoms[ref_atoms.index("NH2")] = replace(nh2, coords=nh1.coords)

        # Add residue to parsed list
        if res is not None:
            auth_seq_id, ins_code, orig_idx = get_author_seq_fields(res.seqid)
        else:
            auth_seq_id = str(j + 1)
            ins_code = "?"
            orig_idx = None

        atom_center = const.res_to_center_atom_id[res_name]
        atom_disto = const.res_to_disto_atom_id[res_name]
        parsed.append(
            ParsedResidue(
                name=res_name,
                type=const.token_ids[res_name],
                atoms=atoms,
                bonds=[],
                idx=j,
                atom_center=atom_center,
                atom_disto=atom_disto,
                is_standard=True,
                is_present=res is not None,
                orig_idx=orig_idx,
                auth_seq_id=auth_seq_id,
                ins_code=ins_code,
                auth_comp_id=auth_comp_id,
            )
        )

    # Get polymer class
    if polymer_type == gemmi.PolymerType.PeptideL:
        chain_type = const.chain_type_ids["PROTEIN"]
    elif polymer_type == gemmi.PolymerType.Dna:
        chain_type = const.chain_type_ids["DNA"]
    elif polymer_type == gemmi.PolymerType.Rna:
        chain_type = const.chain_type_ids["RNA"]

    # Return polymer object
    return ParsedChain(
        name=chain_id,
        auth_asym_id=auth_asym_id,
        entity=entity,
        residues=parsed,
        type=chain_type,
        sequence=gemmi.one_letter_code(sequence),
    )


def parse_connection(
    connection: gemmi.Connection,
    chains: list[ParsedChain],
    subchain_map: dict[tuple[str, int], str],
) -> ParsedConnection:
    """Parse (covalent) connection from a gemmi Connection.

    Parameters
    ----------
    connections : gemmi.Connectionlist
        The connection list to parse.
    chains : list[Chain]
        The parsed chains.
    subchain_map : dict[tuple[str, int], str]
        The mapping from chain, residue index to subchain name.

    Returns
    -------
    list[Connection]
        The parsed connections.

    """
    # Map to correct subchains
    chain_1_name = connection.partner1.chain_name
    chain_2_name = connection.partner2.chain_name

    res_1_id = connection.partner1.res_id.seqid
    res_1_id = str(res_1_id.num) + str(res_1_id.icode).strip()

    res_2_id = connection.partner2.res_id.seqid
    res_2_id = str(res_2_id.num) + str(res_2_id.icode).strip()

    subchain_1 = subchain_map[(chain_1_name, res_1_id)]
    subchain_2 = subchain_map[(chain_2_name, res_2_id)]

    # Get chain indices
    chain_1 = next(chain for chain in chains if (chain.name == subchain_1))
    chain_2 = next(chain for chain in chains if (chain.name == subchain_2))

    # Get residue indices
    res_1_idx, res_1 = next(
        (idx, res)
        for idx, res in enumerate(chain_1.residues)
        if (res.orig_idx == res_1_id)
    )
    res_2_idx, res_2 = next(
        (idx, res)
        for idx, res in enumerate(chain_2.residues)
        if (res.orig_idx == res_2_id)
    )

    # Get atom indices
    atom_index_1 = next(
        idx
        for idx, atom in enumerate(res_1.atoms)
        if atom.name == connection.partner1.atom_name
    )
    atom_index_2 = next(
        idx
        for idx, atom in enumerate(res_2.atoms)
        if atom.name == connection.partner2.atom_name
    )

    conn = ParsedConnection(
        chain_1=subchain_1,
        chain_2=subchain_2,
        residue_index_1=res_1_idx,
        residue_index_2=res_2_idx,
        atom_index_1=atom_index_1,
        atom_index_2=atom_index_2,
        connection_type=connection.type.name,
    )

    return conn

STATUS_DIR = None
UNMATCHED_CCD_LIGANDS: set[str] = set()


def _record_unmatched_ccd_ligand(name: str) -> None:
    UNMATCHED_CCD_LIGANDS.add(name.upper())


def _emit_unmatched_ccd_ligand_summary(status_dir: Path) -> None:
    if not UNMATCHED_CCD_LIGANDS:
        return

    codes = sorted(UNMATCHED_CCD_LIGANDS)
    ccd_links = [
        f"{code}: https://www.rcsb.org/ligand/{code} "
        f"(CIF: https://files.rcsb.org/ligands/view/{code}.cif)"
        for code in codes
    ]
    message =( "Refining...Warning: "
            f"{len(codes)} ligand(s) skipped due to atom-name mismatch with CCD: "
            f"{', '.join(codes)}. "
            "These instances will be omitted from refinement and geometry processing. "
            "CCD references: " + "; ".join(ccd_links) )
    update_status(
        status_dir,
        status_payload(
            message,
            progress=15,
            enable_progress=False,
        ),
    )


def parse_mmcif(  # noqa: C901, PLR0915, PLR0912
    path: str,
    status_dir: Optional[Path] = None,
    mols: Optional[dict[str, Mol]] = None,
    moldir: Optional[str] = None,
    use_assembly: bool = True,
    compute_interfaces: bool = True,
    auto_metal_restraints: bool = True,
    metal_restraint_distance_strategy: str = "input",
    metal_coordination_cutoff: float = 3.0,
    protein_secondary_structure_restraints: bool = False,
    nucleic_secondary_structure_restraints: bool = False,
    secondary_structure_mode: str = "auto",
    secondary_structure_include_single_strands: bool = False,
) -> ParsedStructure:
    """Parse a structure in MMCIF format.

    Parameters
    ----------
    mmcif_file : PathLike
        Path to the MMCIF file.
    components: Mapping[str, Mol]
        The preprocessed PDB components dictionary.

    Returns
    -------
    ParsedStructure
        The parsed structure.

    """
    # Disable rdkit warnings
    blocker = rdBase.BlockLogs()  # noqa: F841
    global STATUS_DIR
    if status_dir is not None:
        STATUS_DIR = status_dir
    else:
        STATUS_DIR = Path(path).parent
    UNMATCHED_CCD_LIGANDS.clear()
    # set mols
    mols = {} if mols is None else mols

    # Parse MMCIF input file
    block = gemmi.cif.read(str(path))[0]

    # Extract medatadata
    deposit_date, release_date, revision_date = get_dates(block)
    resolution = get_resolution(block)
    method = get_method(block)
    temperature, ph = get_experiment_conditions(block)

    # Load structure object
    structure = gemmi.make_structure_from_block(block)
    # Some minimal CIFs only have atom_site records and no entity categories.
    # In that case, infer entities from coordinates so downstream subchain->entity
    # mapping does not end up empty.
    if not structure.entities:
        structure.setup_entities()

    # Clean up the structure
    structure.merge_chain_parts()
    structure.remove_waters()
    structure.remove_hydrogens()
    structure.remove_alternative_conformations()
    structure.remove_empty_chains()

    # Expand assembly 1
    if use_assembly and structure.assemblies:
        how = gemmi.HowToNameCopiedChain.AddNumber
        assembly_name = structure.assemblies[0].name
        structure.transform_to_assembly(assembly_name, how=how)

    # Parse entities
    # Create mapping from subchain id to entity
    entities: dict[str, gemmi.Entity] = {}
    entity_ids: dict[str, int] = {}
    for entity_id, entity in enumerate(structure.entities):
        entity: gemmi.Entity
        if entity.entity_type.name == "Water":
            continue
        for subchain_id in entity.subchains:
            entities[subchain_id] = entity
            entity_ids[subchain_id] = entity_id

    # Create mapping from chain, residue to subchains
    # since a Connection uses the chains and not subchins
    subchain_map = {}
    subchain_to_auth_asym = {}
    for chain in structure[0]:
        for residue in chain:
            seq_id = residue.seqid
            seq_id = str(seq_id.num) + str(seq_id.icode).strip()
            subchain_map[(chain.name, seq_id)] = residue.subchain
            # Keep first-seen mapping if duplicate subchain ids exist.
            subchain_to_auth_asym.setdefault(residue.subchain, chain.name)
    # Find covalent ligands
    covalent_chain_ids = compute_covalent_ligands(
        connections=structure.connections,
        subchain_map=subchain_map,
        entities=entities,
    )
    # Parse chains
    chains: list[ParsedChain] = []
    for raw_chain in structure[0].subchains():
        # Check chain type
        subchain_id = raw_chain.subchain_id()
        entity: gemmi.Entity = entities[subchain_id]
        entity_type = entity.entity_type.name

        # Parse a polymer
        if entity_type == "Polymer":
            # Check polymer type
            polymer_type_name = entity.polymer_type.name
            
            # If polymer type is Unknown, try to infer from residues
            if polymer_type_name == "Unknown":
                # Sample first few residues to infer type
                sample_residues = list(raw_chain)[:10]
                sample_names = [r.name for r in sample_residues]
                
                # Check if it's protein (standard amino acids)
                protein_residues = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 
                                   'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 
                                   'THR', 'TRP', 'TYR', 'VAL', 'MSE'}
                # Check if it's nucleic acid
                nucleic_residues = {'A', 'C', 'G', 'T', 'U', 'DA', 'DC', 'DG', 'DT'}
                
                protein_count = sum(1 for n in sample_names if n in protein_residues)
                nucleic_count = sum(1 for n in sample_names if n in nucleic_residues)
                
                if protein_count > nucleic_count:
                    print(f"⚠️  Inferred polymer type 'PeptideL' from residues for chain {subchain_id}")
                    polymer_type_name = "PeptideL"
                elif nucleic_count > 0:
                    # Check if DNA or RNA
                    has_thymine = any(n in {'T', 'DT'} for n in sample_names)
                    has_uracil = any(n == 'U' for n in sample_names)
                    if has_thymine:
                        print(f"⚠️  Inferred polymer type 'Dna' from residues for chain {subchain_id}")
                        polymer_type_name = "Dna"
                    else:
                        print(f"⚠️  Inferred polymer type 'Rna' from residues for chain {subchain_id}")
                        polymer_type_name = "Rna"
                else:
                    print(f"⚠️  Could not infer polymer type for chain {subchain_id}, skipping")
                    continue
            
            # Skip PeptideD, DnaRnaHybrid, Pna, Other
            if polymer_type_name not in {
                "PeptideL",
                "Dna",
                "Rna",
            }:
                continue

            # ====================== NEW: Handle missing sequence in entity ======================
            # Get sequence from entity, or empty list if not available
            sequence_from_entity = entity.full_sequence if hasattr(entity, 'full_sequence') and entity.full_sequence else []
            
            # Use inferred polymer type if available, otherwise use entity's polymer type
            if polymer_type_name != entity.polymer_type.name:
                # Create a new PolymerType object from the inferred name
                if polymer_type_name == "PeptideL":
                    actual_polymer_type = gemmi.PolymerType.PeptideL
                elif polymer_type_name == "Dna":
                    actual_polymer_type = gemmi.PolymerType.Dna
                elif polymer_type_name == "Rna":
                    actual_polymer_type = gemmi.PolymerType.Rna
                else:
                    actual_polymer_type = entity.polymer_type
            else:
                actual_polymer_type = entity.polymer_type
            
            # Add polymer if successful
            parsed_polymer = parse_polymer(
                polymer=raw_chain,
                polymer_type=actual_polymer_type,
                sequence=sequence_from_entity,
                chain_id=subchain_id,
                auth_asym_id=subchain_to_auth_asym.get(subchain_id, subchain_id),
                entity=entity.name,
                mols=mols,
                moldir=moldir,
            )
            # ================================================================================
            if parsed_polymer is not None:
                chains.append(parsed_polymer)

        # Parse a non-polymer
        elif entity_type in {"NonPolymer", "Branched"}:
            # Skip UNL
            if any(lig.name == "UNL" for lig in raw_chain):
                continue

            residues = []
            for lig_idx, ligand in enumerate(raw_chain):
                # Check if ligand is covalent
                if entity_type == "Branched":
                    is_covalent = True
                else:
                    is_covalent = subchain_id in covalent_chain_ids

                ligand: gemmi.Residue
                ligand_mol = get_mol(ligand.name, mols, moldir)
                
                # Skip ligand if mol not found (e.g., metal ions)
                if ligand_mol is None:
                    continue

                residue = parse_ccd_residue(
                    name=ligand.name,
                    ref_mol=ligand_mol,
                    res_idx=lig_idx,
                    gemmi_mol=ligand,
                    is_covalent=is_covalent,
                )
                if residue is not None:
                    residues.append(residue)
                continue

            if residues:
                chains.append(
                    ParsedChain(
                        name=subchain_id,
                        auth_asym_id=subchain_to_auth_asym.get(subchain_id, subchain_id),
                        entity=entity.name,
                        residues=residues,
                        type=const.chain_type_ids["NONPOLYMER"],
                    )
                )
    # If no chains parsed fail
    if not chains:
        msg = "No chains parsed!"
        raise ValueError(msg)

    # Want to traverse subchains in same order as reference structure
    ref_chain_map = {ref_chain.name: i for i, ref_chain in enumerate(chains)}
    all_ensembles = [chains]

    # Loop through different structures in model
    for struct in list(structure)[1:]:
        struct: gemmi.Model
        ensemble_chains = {}

        for raw_chain in struct.subchains():
            # Check chain type
            subchain_id = raw_chain.subchain_id()
            entity: gemmi.Entity = entities[subchain_id]
            entity_type = entity.entity_type.name

            # Parse a polymer
            if entity_type == "Polymer":
                # Skip PeptideD, DnaRnaHybrid, Pna, Other
                if entity.polymer_type.name not in {
                    "PeptideL",
                    "Dna",
                    "Rna",
                }:
                    continue
                # ====================== NEW: Handle missing sequence in entity ======================
                # Get sequence from entity, or empty list if not available
                sequence_from_entity = entity.full_sequence if hasattr(entity, 'full_sequence') and entity.full_sequence else []
                
                # Add polymer if successful
                parsed_polymer = parse_polymer(
                    polymer=raw_chain,
                    polymer_type=entity.polymer_type,
                    sequence=sequence_from_entity,
                    chain_id=subchain_id,
                    auth_asym_id=subchain_to_auth_asym.get(subchain_id, subchain_id),
                    entity=entity.name,
                    mols=mols,
                    moldir=moldir,
                )
                # ================================================================================
                if parsed_polymer is not None:
                    ensemble_chains[ref_chain_map[subchain_id]] = parsed_polymer

            # Parse a non-polymer
            elif entity_type in {"NonPolymer", "Branched"}:
                # Skip UNL
                if any(lig.name == "UNL" for lig in raw_chain):
                    continue

                residues = []
                for lig_idx, ligand in enumerate(raw_chain):
                    # Check if ligand is covalent
                    if entity_type == "Branched":
                        is_covalent = True
                    else:
                        is_covalent = subchain_id in covalent_chain_ids

                    ligand: gemmi.Residue
                    ligand_mol = get_mol(ligand.name, mols, moldir)
                    
                    # Skip ligand if mol not found (e.g., metal ions)
                    if ligand_mol is None:
                        continue

                    residue = parse_ccd_residue(
                        name=ligand.name,
                        ref_mol=ligand_mol,
                        res_idx=lig_idx,
                        gemmi_mol=ligand,
                        is_covalent=is_covalent,
                    )
                    if residue is not None:
                        residues.append(residue)
                    continue

                if residues:
                    parsed_non_polymer = ParsedChain(
                        name=subchain_id,
                        auth_asym_id=subchain_to_auth_asym.get(subchain_id, subchain_id),
                        entity=entity.name,
                        residues=residues,
                        type=const.chain_type_ids["NONPOLYMER"],
                    )
                    ensemble_chains[ref_chain_map[subchain_id]] = parsed_non_polymer

        # Ensure ensemble chains are in the same order as reference structure
        ensemble_chains = [ensemble_chains[idx] for idx in range(len(ensemble_chains))]
        all_ensembles.append(ensemble_chains)

    # Parse covalent and metal coordination connections
    covalent_connections: list[ParsedConnection] = []
    metal_connections: list[ParsedConnection] = []
    for connection in structure.connections:
        connection: gemmi.Connection
        if connection.type.name not in {"Covale", "MetalC"}:
            continue
        try:
            parsed_connection = parse_connection(
                connection=connection,
                chains=chains,
                subchain_map=subchain_map,
            )
        except Exception:  # noqa: S112, BLE001
            continue
        if parsed_connection.connection_type == "Covale":
            covalent_connections.append(parsed_connection)
        elif parsed_connection.connection_type == "MetalC":
            metal_connections.append(parsed_connection)

    # Create tables
    atom_data = []
    bond_data = []
    res_data = []
    chain_data = []
    ensemble_data = []
    coords_data = defaultdict(list)

    # Convert parsed chains to tables
    atom_idx = 0
    res_idx = 0
    sym_count = {}
    chain_to_idx = {}
    res_to_idx = {}
    chain_to_seq = {}

    for asym_id, chain in enumerate(chains):
        # Compute number of atoms and residues
        res_num = len(chain.residues)
        atom_num = sum(len(res.atoms) for res in chain.residues)

        # Get same chain across models in ensemble
        ensemble_chains = [ensemble[asym_id] for ensemble in all_ensembles]
        assert len(ensemble_chains) == len(all_ensembles)
        for ensemble_chain in ensemble_chains:
            assert len(ensemble_chain.residues) == res_num
            assert sum(len(res.atoms) for res in ensemble_chain.residues) == atom_num

        # Find all copies of this chain in the assembly
        entity_id = entity_ids[chain.name]
        sym_id = sym_count.get(entity_id, 0)
        chain_data.append(
            (
                chain.name,
                chain.type,
                entity_id,
                sym_id,
                asym_id,
                atom_idx,
                atom_num,
                res_idx,
                res_num,
                0,
                chain.auth_asym_id,
            )
        )
        chain_to_idx[chain.name] = asym_id
        sym_count[entity_id] = sym_id + 1
        if chain.sequence is not None:
            chain_to_seq[chain.name] = chain.sequence

        # Add residue, atom, bond, data
        for i, res in enumerate(chain.residues):
            # Get same residue across models in ensemble
            ensemble_residues = [
                ensemble_chain.residues[i] for ensemble_chain in ensemble_chains
            ]
            assert len(ensemble_residues) == len(all_ensembles)
            for ensemble_res in ensemble_residues:
                assert ensemble_res.name == res.name

            atom_center = atom_idx + res.atom_center
            atom_disto = atom_idx + res.atom_disto
            res_data.append(
                (
                    res.name,
                    res.type,
                    res.idx,
                    atom_idx,
                    len(res.atoms),
                    atom_center,
                    atom_disto,
                    res.is_standard,
                    res.is_present,
                    res.auth_seq_id,
                    res.ins_code,
                    res.auth_comp_id,
                )
            )
            res_to_idx[(chain.name, i)] = (res_idx, atom_idx)

            for bond in res.bonds:
                chain_1 = asym_id
                chain_2 = asym_id
                res_1 = res_idx
                res_2 = res_idx
                atom_1 = atom_idx + bond.atom_1
                atom_2 = atom_idx + bond.atom_2
                bond_data.append(
                    (
                        chain_1,
                        chain_2,
                        res_1,
                        res_2,
                        atom_1,
                        atom_2,
                        bond.type,
                    )
                )

            for a_idx, atom in enumerate(res.atoms):
                # Get same atom across models in ensemble
                ensemble_atoms = [
                    ensemble_res.atoms[a_idx] for ensemble_res in ensemble_residues
                ]
                assert len(ensemble_atoms) == len(all_ensembles)
                for e_idx, ensemble_atom in enumerate(ensemble_atoms):
                    assert ensemble_atom.name == atom.name
                    assert atom.is_present == ensemble_atom.is_present

                    coords_data[e_idx].append(ensemble_atom.coords)

                atom_data.append(
                    (
                        atom.name,
                        atom.coords,
                        atom.is_present,
                        atom.bfactor,
                        1.0,  # plddt is 1 for real data
                    )
                )
                atom_idx += 1

            res_idx += 1

    # Create coordinates table
    coords_data_ = []
    for e_idx in range(len(coords_data)):
        ensemble_data.append((e_idx * atom_idx, atom_idx))
        coords_data_.append(coords_data[e_idx])
    coords_data = [(x,) for xs in coords_data_ for x in xs]

    # Convert covalent connections to bond tables
    for conn in covalent_connections:
        chain_1_idx = chain_to_idx[conn.chain_1]
        chain_2_idx = chain_to_idx[conn.chain_2]
        res_1_idx, atom_1_offset = res_to_idx[(conn.chain_1, conn.residue_index_1)]
        res_2_idx, atom_2_offset = res_to_idx[(conn.chain_2, conn.residue_index_2)]
        atom_1_idx = atom_1_offset + conn.atom_index_1
        atom_2_idx = atom_2_offset + conn.atom_index_2
        bond_data.append(
            (
                chain_1_idx,
                chain_2_idx,
                res_1_idx,
                res_2_idx,
                atom_1_idx,
                atom_2_idx,
                const.bond_type_ids["COVALENT"],
            )
        )

    explicit_metal_pairs: list[tuple[int, int]] = []
    for conn in metal_connections:
        chain_1_idx = chain_to_idx[conn.chain_1]
        chain_2_idx = chain_to_idx[conn.chain_2]
        res_1_idx, atom_1_offset = res_to_idx[(conn.chain_1, conn.residue_index_1)]
        res_2_idx, atom_2_offset = res_to_idx[(conn.chain_2, conn.residue_index_2)]
        atom_1_idx = atom_1_offset + conn.atom_index_1
        atom_2_idx = atom_2_offset + conn.atom_index_2

        explicit_metal_pairs.append((atom_1_idx, atom_2_idx))

    # Convert into datatypes
    atoms = np.array(atom_data, dtype=AtomV2)
    bonds = np.array(bond_data, dtype=BondV2)
    residues = np.array(res_data, dtype=Residue)
    chains = np.array(chain_data, dtype=Chain)
    mask = np.ones(len(chain_data), dtype=bool)
    ensemble = np.array(ensemble_data, dtype=Ensemble)
    coords = np.array(coords_data, dtype=Coords)

    # Compute interface chains (find chains with a heavy atom within 5A)
    if compute_interfaces:
        interfaces = compute_interfaces(atoms, chains)
    else:
        interfaces = np.array([], dtype=Interface)
    # Return parsed structure
    info = StructureInfo(
        deposited=deposit_date,
        revised=revision_date,
        released=release_date,
        resolution=resolution,
        method=method,
        num_chains=len(chains),
        num_interfaces=len(interfaces),
        temperature=temperature,
        pH=ph,
    )
    data = StructureV2(
        atoms=atoms,
        bonds=bonds,
        residues=residues,
        chains=chains,
        interfaces=interfaces,
        mask=mask,
        ensemble=ensemble,
        coords=coords,
    )
    metal_restraints = build_default_metal_restraints(
        structure=data,
        explicit_pairs=explicit_metal_pairs,
        options=AutoMetalRestraintOptions(
            enabled=auto_metal_restraints,
            ideal_distance_strategy=metal_restraint_distance_strategy,
            coordination_cutoff=metal_coordination_cutoff,
        ),
    )
    _emit_unmatched_ccd_ligand_summary(STATUS_DIR)
    UNMATCHED_CCD_LIGANDS.clear()
    secondary_restraints = build_default_secondary_structure_restraints(
        path=path,
        protein_enabled=protein_secondary_structure_restraints,
        nucleic_enabled=nucleic_secondary_structure_restraints,
        mode=secondary_structure_mode,
        include_single_strands=secondary_structure_include_single_strands,
    )
    default_user_restraints = merge_restraint_payloads(metal_restraints, secondary_restraints)
    return ParsedStructure(
        data=data,
        info=info,
        sequences=chain_to_seq,
        default_user_restraints=default_user_restraints,
    )

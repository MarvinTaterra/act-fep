"""Maximum-common-substructure atom mapping on small congeneric pairs."""
import pytest

Chem = pytest.importorskip("rdkit.Chem")

from act.mapping import (map_ligands, map_ligands_canonical, mapping_score,  # noqa: E402
                         mol_from_smiles)

CASES = [
    ("toluene -> phenol", "Cc1ccccc1", "Oc1ccccc1", 6),                        # ring core
    ("benzene -> toluene", "c1ccccc1", "Cc1ccccc1", 6),                        # add methyl
    ("ethane -> ethanol", "CC", "CCO", 2),                                     # add hydroxyl
    ("N-methyl -> N-ethyl benzamide", "c1ccccc1C(=O)NC", "c1ccccc1C(=O)NCC", 9),  # extend chain
]


@pytest.mark.parametrize("name, smiles_a, smiles_b, expected_core", CASES,
                         ids=[case[0] for case in CASES])
def test_common_core_is_found(name, smiles_a, smiles_b, expected_core):
    mapping = map_ligands(mol_from_smiles(smiles_a), mol_from_smiles(smiles_b))
    assert len(mapping.core_A) == len(mapping.core_B) > 0
    assert len(mapping.core_A) >= expected_core - 1       # the MCS may vary by one atom


def test_stereo_validation_accounts_for_neighbor_order():
    """The same enantiomer written in a different atom order must still map.

    RDKit stores a chirality tag relative to the neighbour order of each atom, so the raw tags
    of one tetrahedron can differ between two ways of writing the molecule.
    """
    a = Chem.AddHs(Chem.MolFromSmiles("C[C@H](N)C(=O)O"))
    reordered_same = Chem.AddHs(Chem.MolFromSmiles("N[C@@H](C)C(=O)O"))
    mapping = map_ligands(a, reordered_same, use_3d=False)
    assert mapping.n_core == a.GetNumAtoms() == reordered_same.GetNumAtoms()

    # The identical reordering of the opposite enantiomer must still be rejected.
    reordered_opposite = Chem.AddHs(Chem.MolFromSmiles("N[C@H](C)C(=O)O"))
    with pytest.raises(ValueError, match="stereochemistry-changing core atom"):
        map_ligands(a, reordered_opposite, use_3d=False)


def test_canonical_mapping_is_exactly_reversible_and_chemistry_aware():
    """A->B and B->A give the same atom pairs, and a hydroxyl-to-fluorine edit lowers the score."""
    oh = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1O"))
    fluorine = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1F"))
    forward = map_ligands_canonical(oh, fluorine, use_3d=False)
    reverse = map_ligands_canonical(fluorine, oh, use_3d=False)
    assert list(zip(forward.core_A, forward.core_B)) == [
        (b, a) for a, b in zip(reverse.core_A, reverse.core_B)]
    assert mapping_score(forward) == mapping_score(reverse)
    assert mapping_score(forward) < 0.8
    assert forward.score_details["hbond_feature_changes"] > 0

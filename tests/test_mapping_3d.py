"""Atom mapping with coordinates: 3D disambiguation, chemistry filters, score and network."""
import pytest

Chem = pytest.importorskip("rdkit.Chem")
AllChem = pytest.importorskip("rdkit.Chem.AllChem")

from act.mapping import (_coords, _kabsch_rmsd, map_ligands, map_ligands_3d,  # noqa: E402
                         mapping_score, plan_network)


def _mol(smiles, embed=True):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if embed:
        AllChem.EmbedMolecule(m, randomSeed=1)
        AllChem.MMFFOptimizeMolecule(m)
    return m


def _swap_element(mol, from_z, to_z):
    """Copy `mol` with one atom changed from_z -> to_z, keeping the conformer (a common frame)."""
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        if a.GetAtomicNum() == from_z:
            a.SetAtomicNum(to_z)
            a.SetNoImplicit(True)
            a.SetNumExplicitHs(0)
            return rw.GetMol(), a.GetIdx()
    raise ValueError("element not found")


@pytest.mark.parametrize("smiles_a, smiles_b, expected", [
    ("c1ccccc1", "c1ccccc1O", (11, 1, 2)),      # benzene -> phenol
    ("c1ccccc1", "Cc1ccccc1", (11, 1, 4)),      # benzene -> toluene
])
def test_explicit_hydrogen_mapping_counts(smiles_a, smiles_b, expected):
    m = map_ligands(_mol(smiles_a), _mol(smiles_b))
    assert (m.n_core, len(m.unique_A), len(m.unique_B)) == expected


def test_3d_disambiguation_picks_the_overlapping_match():
    """B is built in A's frame with one Cl changed to Br, so the right match overlaps exactly."""
    A = _mol("Clc1ccccc1Cl")
    B, _ = _swap_element(A, 17, 35)
    m3, m0 = map_ligands(A, B, use_3d=True), map_ligands(A, B, use_3d=False)
    cA, cB = _coords(A), _coords(B)
    naive = _kabsch_rmsd(cA[m0.core_A], cB[m0.core_B])     # RMSD of the arbitrary first match
    assert m3.rmsd < 0.1
    assert m3.rmsd <= naive + 1e-6


def test_3d_mapper_does_not_map_across_an_element_change():
    A = _mol("c1ccccc1")
    B, n_idx = _swap_element(A, 6, 7)                      # one ring carbon -> nitrogen
    m = map_ligands_3d(A, B)
    assert n_idx in m.unique_B and n_idx not in m.core_B
    assert m.n_core >= 10                                  # the rest of the ring and its H map


@pytest.fixture(scope="module")
def naphthalene_to_naphthol():
    mA, mB = _mol("c1ccc2ccccc2c1"), _mol("c1ccc2ccccc2c1O")
    return mA, mB, map_ligands(mA, mB)


def test_ring_atoms_map_only_to_ring_atoms(naphthalene_to_naphthol):
    mA, mB, m = naphthalene_to_naphthol
    assert all(mA.GetAtomWithIdx(a).IsInRing() == mB.GetAtomWithIdx(b).IsInRing()
               for a, b in zip(m.core_A, m.core_B))


def test_mapped_core_is_connected(naphthalene_to_naphthol):
    mA, _, m = naphthalene_to_naphthol
    core = set(m.core_A)
    seen, stack = set(), [m.core_A[0]]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mA.GetBonds()]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        for u, v in bonds:
            if x == u and v in core:
                stack.append(v)
            elif x == v and u in core:
                stack.append(u)
    assert len(seen) == len(core)


def test_score_is_higher_for_the_more_similar_pair():
    close = mapping_score(map_ligands(_mol("c1ccccc1O"), _mol("Oc1ccccc1O")))    # phenol, catechol
    far = mapping_score(map_ligands(_mol("c1ccccc1"), _mol("c1ccc2ccccc2c1")))   # benzene, naphthalene
    assert close > far


def test_planned_network_connects_every_ligand():
    mols = [_mol(s) for s in ("c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "c1ccccc1O")]
    edges = plan_network(mols, min_similarity=0.3)
    nodes = {i for e in edges for i in e}
    assert len(nodes) == 4
    assert len(edges) >= 3

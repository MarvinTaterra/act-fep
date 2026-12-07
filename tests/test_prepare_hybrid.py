"""Hybrid preparation from two posed ligands: atom bookkeeping between each ligand's own
ordering and the hybrid's core-first ordering."""
import shutil

import numpy as np
import pytest
from openmm import unit

pytest.importorskip("openff.toolkit")
pytest.importorskip("rdkit")

from act import forcefield, rbfe  # noqa: E402
from act.parametrize import parametrize_molecule  # noqa: E402

FIELDS = [forcefield.SAGE, forcefield.DEFAULT]


def _posed(smiles):
    from openff.toolkit import Molecule
    molecule = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
    molecule.generate_conformers(n_conformers=1)
    return molecule


def _element(system, index):
    """Element from the particle mass. Windows are wide because hydrogen masses may be
    repartitioned, which makes hydrogens heavier and their parent atoms lighter."""
    value = system.getParticleMass(index).value_in_unit(unit.dalton)
    for symbol, low, high in (("H", 0.0, 5.0), ("C", 10.4, 12.5), ("N", 12.6, 14.5),
                              ("O", 14.6, 16.5)):
        if low <= value <= high:
            return symbol
    raise AssertionError(f"mass {value} did not classify")


@pytest.fixture(scope="module", params=FIELDS, ids=lambda field: field.id)
def prepared(request):
    """Phenol to aniline: a six-carbon ring in common, OH on one side and NH2 on the other."""
    field = request.param
    if field.ligand_backend == "gaff2" and shutil.which("antechamber") is None:
        pytest.skip("AmberTools (antechamber) is not on PATH")
    phenol, aniline = _posed("c1ccccc1O"), _posed("c1ccccc1N")
    result = rbfe._prepare_hybrid(phenol, aniline, return_ordering=True, force_field=field)
    own_system, _, _ = parametrize_molecule(
        phenol, forcefield=field.ligand_forcefield, backend=field.ligand_backend)
    return phenol, aniline, own_system, result


def test_hybrid_holds_the_core_once_and_each_unique_group_once(prepared):
    phenol, aniline, _, (hybrid, unique_a, unique_b, positions, morph, ordering) = prepared
    n_core = ordering["n_core"]
    assert len(morph) == n_core
    assert len(unique_a) == phenol.n_atoms - n_core
    assert len(unique_b) == aniline.n_atoms - n_core
    assert hybrid.getNumParticles() == n_core + len(unique_a) + len(unique_b)
    assert np.asarray(positions).shape == (hybrid.getNumParticles(), 3)
    assert np.isfinite(np.asarray(positions)).all()
    assert not set(unique_a) & set(unique_b)
    assert not (set(unique_a) | set(unique_b)) & set(morph)
    assert n_core >= 11                                # at least the ring and its hydrogens


def test_ordering_maps_each_ligand_atom_to_its_own_particle(prepared):
    """Hybrid particle `hybrid_index_of_A[j]` has the element of ligand A's atom `j`."""
    phenol, _, own_system, (hybrid, _, _, _, _, ordering) = prepared
    index_of_a = ordering["hybrid_index_of_A"]
    assert len(index_of_a) == own_system.getNumParticles()
    assert sorted(index_of_a.values()) == list(range(ordering["n_atoms_A"]))
    for own, hybrid_index in index_of_a.items():
        assert _element(hybrid, hybrid_index) == _element(own_system, own), (
            f"ligand A atom {own} does not land on hybrid particle {hybrid_index}")

    # The oxygen sits mid-molecule in the ligand's own numbering and is moved by the mapping,
    # so an untranslated index would pick up a carbon.
    oxygens = [i for i, atom in enumerate(phenol.atoms) if atom.atomic_number == 8]
    assert oxygens and all(_element(hybrid, index_of_a[i]) == "O" for i in oxygens)
    # The permutation is not the identity, or the check above would prove nothing.
    assert any(own != hybrid_index for own, hybrid_index in index_of_a.items())


def test_ordering_places_ligand_b_on_the_core_and_after_ligand_a(prepared):
    _, aniline, _, (hybrid, _, unique_b, _, _, ordering) = prepared
    index_of_b = ordering["hybrid_index_of_B"]
    assert len(index_of_b) == aniline.n_atoms
    assert len(set(index_of_b.values())) == aniline.n_atoms
    n_core, n_atoms_a = ordering["n_core"], ordering["n_atoms_A"]
    on_core = {index for index in index_of_b.values() if index < n_core}
    beyond = {index for index in index_of_b.values() if index >= n_core}
    assert on_core == set(range(n_core))
    assert beyond == set(unique_b) and min(beyond) >= n_atoms_a
    nitrogens = [i for i, atom in enumerate(aniline.atoms) if atom.atomic_number == 7]
    assert nitrogens and all(_element(hybrid, index_of_b[i]) == "N" for i in nitrogens)


def test_hybrid_is_neutral_at_both_endpoints(prepared):
    """Both ligands are neutral, so the hybrid must be neutral as A and as B."""
    _, _, _, (hybrid, unique_a, unique_b, positions, morph, _) = prepared
    from act.charge import relative_endpoint_charges
    leg = rbfe.run_relative_leg(hybrid, unique_a, unique_b, morph,
                                np.asarray(positions) * unit.nanometer, 298.15, run=False)
    qa, qb = relative_endpoint_charges(leg["alch"].system)
    assert abs(qa) < 1e-3 and abs(qb) < 1e-3

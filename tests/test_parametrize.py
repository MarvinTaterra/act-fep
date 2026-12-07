"""Small-molecule parametrization: SMILES to an OpenMM System through the OpenFF toolkit."""
import numpy as np
import openmm as mm
import pytest
from openmm import unit

pytest.importorskip("openff.toolkit")

from act.parametrize import _record_parameterization, parametrize_smiles  # noqa: E402


@pytest.mark.parametrize("smiles, name, expected_atoms", [
    ("c1ccccc1O", "phenol", 13),       # 6 C + 1 O + 6 H
    ("CCO", "ethanol", 9),             # 2 C + 1 O + 6 H
])
def test_smiles_gives_a_neutral_system_with_finite_energy(smiles, name, expected_atoms):
    system, positions, _ = parametrize_smiles(smiles, name=name)
    n = system.getNumParticles()
    assert n == expected_atoms
    nb = next((f for f in (system.getForce(i) for i in range(system.getNumForces()))
               if isinstance(f, mm.NonbondedForce)), None)
    assert nb is not None
    net = sum(nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
              for i in range(n))
    assert abs(net) < 1e-3
    integ = mm.VerletIntegrator(1.0 * unit.femtosecond)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    energy = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole)
    del ctx, integ
    assert np.isfinite(energy)


def test_parameterization_provenance_is_kept_on_the_molecule():
    """The charge method and force field used are recorded in the molecule's properties."""
    from openff.toolkit import Molecule
    molecule = Molecule.from_smiles("CCO")
    _record_parameterization(
        molecule, charge_method="am1bcc", ligand_forcefield="gaff-2.11",
        parameterization_backend="gaff2")
    assert molecule.properties["act_charge_method"] == "am1bcc"
    assert molecule.properties["act_ligand_forcefield"] == "gaff-2.11"
    assert molecule.properties["act_parameterization_backend"] == "gaff2"

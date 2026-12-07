"""System surgery: reordering particles keeps the energy, appending a system adds its energy."""
import copy

import numpy as np
import openmm as mm
import pytest
from openmm import unit

pytest.importorskip("openff.toolkit")

from act.parametrize import parametrize_smiles  # noqa: E402
from act.rbfe import append_system, reorder_system  # noqa: E402


def _energy(system, pos_nm):
    integ = mm.VerletIntegrator(1.0 * unit.femtosecond)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(pos_nm * unit.nanometer)
    e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    del ctx, integ
    return e


@pytest.fixture(scope="module")
def phenol():
    system, positions, _ = parametrize_smiles("c1ccccc1O")
    return system, np.array(positions.value_in_unit(unit.nanometer))


@pytest.fixture(scope="module")
def benzene():
    system, positions, _ = parametrize_smiles("c1ccccc1")
    return system, np.array(positions.value_in_unit(unit.nanometer))


def test_reorder_is_energy_invariant(phenol):
    system, pos = phenol
    perm = list(np.random.default_rng(0).permutation(system.getNumParticles()))
    reordered = reorder_system(system, perm)
    assert abs(_energy(reordered, pos[perm]) - _energy(system, pos)) < 1e-3


def test_append_preserves_energy_of_a_distant_fragment(phenol, benzene):
    """With the fragment 20 nm away the merged energy is the sum of the two parts."""
    system_a, pos_a = phenol
    system_b, pos_b = benzene
    merged = copy.deepcopy(system_a)
    append_system(merged, system_b, system_a.getNumParticles())
    far = pos_b - pos_b.mean(0) + np.array([20.0, 0.0, 0.0])
    e_merged = _energy(merged, np.vstack([pos_a, far]))
    assert abs(e_merged - (_energy(system_a, pos_a) + _energy(system_b, pos_b))) < 0.05


def test_append_adds_every_particle(phenol, benzene):
    system_a, _ = phenol
    system_b, _ = benzene
    merged = copy.deepcopy(system_a)
    offset = append_system(merged, system_b, system_a.getNumParticles())
    assert offset == system_a.getNumParticles()
    assert merged.getNumParticles() == system_a.getNumParticles() + system_b.getNumParticles()
    assert merged.getNumConstraints() == (system_a.getNumConstraints()
                                          + system_b.getNumConstraints())

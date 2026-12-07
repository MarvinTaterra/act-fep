"""Core morph: `lambda_core` interpolates the mapped core from its state-A to its state-B terms.

Both endpoints have to be exact, and the morph has to cover every term that differs between the
two ligands: particle parameters, 1-4 exceptions and bonded terms.
"""
import copy

import numpy as np
import openmm as mm
import pytest
from openmm import unit

from act.factory import LAMBDA_CORE, create_morph_system
from act.hybrid import build_hybrid_system


def _energy(system, positions, parameters=None):
    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    for name, value in (parameters or {}).items():
        context.setParameter(name, value)
    value = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole)
    del context, integrator
    return value


def _chain_system(q, sigma, epsilon, bond_r=0.15, bond_k=1000.0):
    """Three bonded particles with one explicit 1-3 exception."""
    system = mm.System()
    for _ in q:
        system.addParticle(12.0)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for values in zip(q, sigma, epsilon):
        nb.addParticle(*values)
    nb.addException(0, 2, q[0] * q[2] * 0.5, 0.27, 0.2)
    system.addForce(nb)
    bonds = mm.HarmonicBondForce()
    bonds.addBond(0, 1, bond_r, bond_k)
    bonds.addBond(1, 2, bond_r, bond_k)
    system.addForce(bonds)
    return system


POSITIONS = np.array([[0, 0, 0], [0.16, 0, 0], [0.33, 0.04, 0]]) * unit.nanometer


def test_morph_includes_nonbonded_exceptions():
    a = _chain_system([0.4, -0.2, -0.2], [0.30] * 3, [0.4] * 3)
    b = copy.deepcopy(a)
    nb_b = next(f for f in b.getForces() if isinstance(f, mm.NonbondedForce))
    nb_b.setParticleParameters(0, 0.7, 0.32, 0.6)
    p1, p2, *_ = nb_b.getExceptionParameters(0)
    nb_b.setExceptionParameters(0, p1, p2, -0.09, 0.29, 0.35)
    morph = {0: (0.7, 0.32, 0.6)}
    morphed = create_morph_system(a, morph, exception_morph={0: (-0.09, 0.29, 0.35)})
    assert _energy(morphed.system, POSITIONS, {LAMBDA_CORE: 1}) == pytest.approx(
        _energy(b, POSITIONS), abs=1e-8)


def test_morph_leaves_state_a_unchanged():
    a = _chain_system([0.4, -0.2, -0.2], [0.30] * 3, [0.4] * 3)
    morphed = create_morph_system(a, {0: (0.7, 0.32, 0.6)},
                                  exception_morph={0: (-0.09, 0.29, 0.35)})
    assert _energy(morphed.system, POSITIONS, {LAMBDA_CORE: 0}) == pytest.approx(
        _energy(a, POSITIONS), abs=1e-8)


def test_hybrid_morphs_core_particles_exceptions_and_bonds():
    a = _chain_system([0.3, -0.1, -0.2], [0.30] * 3, [0.3] * 3, 0.15, 900)
    b = _chain_system([0.5, -0.2, -0.3], [0.32] * 3, [0.5] * 3, 0.17, 1300)
    hybrid = build_hybrid_system(a, b, n_core=3)
    assert _energy(hybrid, POSITIONS, {LAMBDA_CORE: 0}) == pytest.approx(
        _energy(a, POSITIONS), abs=1e-8)
    assert _energy(hybrid, POSITIONS, {LAMBDA_CORE: 1}) == pytest.approx(
        _energy(b, POSITIONS), abs=1e-8)


def test_hybrid_rejects_a_core_whose_exception_topology_changes():
    """A pair that is an exception in one ligand only cannot be expressed as a parameter offset."""
    a = _chain_system([0.3, -0.1, -0.2], [0.30] * 3, [0.3] * 3)
    b = mm.System()
    for _ in range(3):
        b.addParticle(12.0)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for _ in range(3):
        nb.addParticle(0.0, 0.3, 0.3)
    b.addForce(nb)
    with pytest.raises(ValueError, match="exception topology"):
        build_hybrid_system(a, b, n_core=3)

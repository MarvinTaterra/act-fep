"""Endpoints of the relative (hybrid A<->B) force split.

lambda = 0 (state A) must have the energy of the system with the nonbonded interactions of the
atoms unique to B removed, and lambda = 1 (state B) that of the system with the atoms unique to
A removed. The synthetic PME system holds an environment, a bonded chain unique to A and a
bonded chain unique to B; the two chains never interact with each other.
"""
import numpy as np
import openmm as mm
import pytest
from openmm import unit

from act import RelativeAlchemicalRegion, create_relative_alchemical_system
from act.factory import (LAMBDA_A_ELECTROSTATICS, LAMBDA_A_STERICS,
                         LAMBDA_B_ELECTROSTATICS, LAMBDA_B_STERICS)

UNIQUE_A = list(range(0, 5))      # bonded chain, unique to A
UNIQUE_B = list(range(5, 9))      # bonded chain, unique to B
N_ENV = 55
BOX = 2.6

STATE_A = {LAMBDA_A_STERICS: 1.0, LAMBDA_A_ELECTROSTATICS: 1.0,
           LAMBDA_B_STERICS: 0.0, LAMBDA_B_ELECTROSTATICS: 0.0}
STATE_B = {LAMBDA_A_STERICS: 0.0, LAMBDA_A_ELECTROSTATICS: 0.0,
           LAMBDA_B_STERICS: 1.0, LAMBDA_B_ELECTROSTATICS: 1.0}


def build_system():
    rng = np.random.default_rng(12345)
    n = len(UNIQUE_A) + len(UNIQUE_B) + N_ENV
    system = mm.System()
    for _ in range(n):
        system.addParticle(16.0 * unit.amu)
    a = BOX * unit.nanometer
    system.setDefaultPeriodicBoxVectors(mm.Vec3(a, 0, 0), mm.Vec3(0, a, 0), mm.Vec3(0, 0, a))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(0.9 * unit.nanometer)
    nb.setEwaldErrorTolerance(1e-5)
    nb.setUseDispersionCorrection(False)
    charges = rng.uniform(-0.7, 0.7, n)
    for i in range(n):
        nb.addParticle(charges[i], rng.uniform(0.26, 0.34) * unit.nanometer,
                       rng.uniform(0.2, 0.7) * unit.kilojoule_per_mole)
    bonds = [(UNIQUE_A[i], UNIQUE_A[i + 1]) for i in range(len(UNIQUE_A) - 1)]
    bonds += [(UNIQUE_B[i], UNIQUE_B[i + 1]) for i in range(len(UNIQUE_B) - 1)]
    nb.createExceptionsFromBonds(bonds, 0.8333, 0.5)
    system.addForce(nb)
    # Jittered grid, so no pair starts in a clash.
    side = int(np.ceil(n ** (1.0 / 3.0)))
    pts = [(i % side, (i // side) % side, i // (side * side)) for i in range(n)]
    pos = (np.array(pts) + 0.5) * (BOX / side) + rng.uniform(-0.04, 0.04, (n, 3))
    return system, pos * unit.nanometer


def remove_nonbonded(system, atoms):
    """Copy of `system` with the charge and LJ of `atoms` (and their exceptions) set to zero."""
    s = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    rm = set(atoms)
    nb = next(f for f in (s.getForce(i) for i in range(s.getNumForces()))
              if isinstance(f, mm.NonbondedForce))
    for i in range(s.getNumParticles()):
        q, sig, eps = nb.getParticleParameters(i)
        if i in rm:
            nb.setParticleParameters(i, 0.0, sig, 0.0)
    for k in range(nb.getNumExceptions()):
        p1, p2, qp, sig, eps = nb.getExceptionParameters(k)
        if p1 in rm or p2 in rm:
            nb.setExceptionParameters(k, p1, p2, 0.0, sig, 0.0)
    return s


def energy(system, pos, parameters=None):
    integ = mm.VerletIntegrator(1.0 * unit.femtosecond)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(pos)
    for name, value in (parameters or {}).items():
        ctx.setParameter(name, value)
    e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    del ctx, integ
    return e


def close(got, want):
    return abs(got - want) <= 2e-4 + 1e-8 * max(abs(want), 1.0)


@pytest.fixture(scope="module")
def case():
    system, pos = build_system()
    alch = create_relative_alchemical_system(system, RelativeAlchemicalRegion(UNIQUE_A, UNIQUE_B))
    return system, pos, alch


def test_lambda_zero_is_state_a_with_b_as_dummy(case):
    system, pos, alch = case
    want = energy(remove_nonbonded(system, UNIQUE_B), pos)
    assert close(energy(alch.system, pos, STATE_A), want)


def test_lambda_one_is_state_b_with_a_as_dummy(case):
    system, pos, alch = case
    want = energy(remove_nonbonded(system, UNIQUE_A), pos)
    assert close(energy(alch.system, pos, STATE_B), want)


def test_the_two_endpoints_differ(case):
    """The transformation must do something, or the two checks above prove nothing."""
    system, pos, alch = case
    assert abs(energy(alch.system, pos, STATE_A) - energy(alch.system, pos, STATE_B)) > 1.0

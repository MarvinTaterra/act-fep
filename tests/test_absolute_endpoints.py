"""Endpoints of the absolute alchemical force split.

  lambda = 1 (fully coupled)   -> energy equals the reference system
  lambda = 0 (fully decoupled) -> energy equals the system with the alchemical nonbonded removed

Checked on the Reference platform with a tight tolerance. The synthetic system uses PME, a
net-charged box and a bonded "ligand", so scaled 1-4 exceptions and the PME charge offsets are
both exercised.
"""
import copy

import numpy as np
import openmm as mm
import pytest
from openmm import unit

from act import AlchemicalRegion, create_alchemical_system
from act.factory import LAMBDA_ELECTROSTATICS, LAMBDA_STERICS

LIG = list(range(8))      # bonded "ligand" chain -> alchemical
N_SOLVENT = 60
BOX = 2.6                 # nm


def build_reference_system():
    rng = np.random.default_rng(20260609)
    n = len(LIG) + N_SOLVENT
    system = mm.System()
    for _ in range(n):
        system.addParticle(16.0 * unit.amu)
    a = BOX * unit.nanometer
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(a, 0, 0), mm.Vec3(0, a, 0), mm.Vec3(0, 0, a)
    )
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(0.9 * unit.nanometer)
    nb.setUseSwitchingFunction(True)
    nb.setSwitchingDistance(0.8 * unit.nanometer)
    nb.setEwaldErrorTolerance(1e-5)
    # The analytic LJ dispersion correction is switched off for the exact comparison. In the
    # alchemical system it becomes an environment-only, lambda-independent constant and is left
    # out of the soft-core force, so with it on lambda = 1 would differ from the reference by
    # exactly that constant.
    nb.setUseDispersionCorrection(False)
    charges = rng.uniform(-0.8, 0.8, n)
    for i in range(n):
        sigma = rng.uniform(0.25, 0.35)
        eps = rng.uniform(0.2, 0.8)
        nb.addParticle(charges[i], sigma * unit.nanometer, eps * unit.kilojoule_per_mole)
    # bonded ligand chain -> 1-2/1-3 exclusions + 1-4 scaled exceptions
    bonds = [(LIG[i], LIG[i + 1]) for i in range(len(LIG) - 1)]
    nb.createExceptionsFromBonds(bonds, 0.8333, 0.5)
    system.addForce(nb)
    # Clash-free jittered grid: the spacing (0.65 nm) exceeds twice the largest sigma, so the
    # comparison is not dominated by overlap energies.
    side = int(np.ceil(n ** (1.0 / 3.0)))
    spacing = BOX / side
    pts = [(i % side, (i // side) % side, i // (side * side)) for i in range(n)]
    coords = (np.array(pts) + 0.5) * spacing + rng.uniform(-0.04, 0.04, (n, 3))
    return system, coords * unit.nanometer


def remove_alchemical_nonbonded(system):
    """Reference for the lambda = 0 endpoint: alchemical nonbonded fully removed."""
    s = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    alch = set(LIG)
    nb = next(f for f in (s.getForce(i) for i in range(s.getNumForces()))
              if isinstance(f, mm.NonbondedForce))
    for i in range(s.getNumParticles()):
        q, sig, eps = nb.getParticleParameters(i)
        if i in alch:
            nb.setParticleParameters(i, 0.0, sig, 0.0)
    for k in range(nb.getNumExceptions()):
        p1, p2, qp, sig, eps = nb.getExceptionParameters(k)
        if p1 in alch or p2 in alch:
            nb.setExceptionParameters(k, p1, p2, 0.0, sig, 0.0)
    return s


def potential(system, positions, parameters=None):
    integ = mm.VerletIntegrator(1.0 * unit.femtosecond)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    for name, value in (parameters or {}).items():
        ctx.setParameter(name, value)
    e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole)
    del ctx, integ
    return e


def close(got, want, atol=2e-4, rtol=1e-8):
    return abs(got - want) <= atol + rtol * max(abs(want), 1.0)


@pytest.fixture(scope="module")
def case():
    reference, positions = build_reference_system()
    alch = create_alchemical_system(reference, AlchemicalRegion(LIG))
    return reference, positions, alch


def test_fully_coupled_reproduces_the_reference(case):
    reference, positions, alch = case
    coupled = potential(alch.system, positions,
                        {LAMBDA_STERICS: 1.0, LAMBDA_ELECTROSTATICS: 1.0})
    assert close(coupled, potential(reference, positions))


def test_fully_decoupled_equals_nonbonded_removed(case):
    reference, positions, alch = case
    decoupled = potential(alch.system, positions,
                          {LAMBDA_STERICS: 0.0, LAMBDA_ELECTROSTATICS: 0.0})
    assert close(decoupled, potential(remove_alchemical_nonbonded(reference), positions))


def test_coupling_changes_the_energy(case):
    """The two endpoints must differ, or the comparisons above are empty."""
    reference, positions, _ = case
    span = potential(reference, positions) - potential(
        remove_alchemical_nonbonded(reference), positions)
    assert abs(span) > 1.0


def test_decouple_preserves_internal_endpoint():
    """In "decouple" mode the region keeps its own internal interactions at lambda = 0.

    Atoms 0 and 1 are decoupled from atom 2 but still interact with each other, so the energy
    must equal that of the system in which only atom 2 is switched off.
    """
    base = mm.System()
    for _ in range(3):
        base.addParticle(12.0)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for p in ((0.4, 0.30, 0.5), (-0.4, 0.32, 0.6), (0.2, 0.31, 0.4)):
        nb.addParticle(*p)
    base.addForce(nb)
    reference = copy.deepcopy(base)
    nb_ref = next(f for f in reference.getForces() if isinstance(f, mm.NonbondedForce))
    nb_ref.setParticleParameters(2, 0.0, 0.31, 0.0)
    pos = np.array([[0, 0, 0], [0.23, 0, 0], [0.75, 0, 0]]) * unit.nanometer
    dec = create_alchemical_system(base, AlchemicalRegion([0, 1], mode="decouple"))
    decoupled = potential(dec.system, pos, {LAMBDA_STERICS: 0, LAMBDA_ELECTROSTATICS: 0})
    assert decoupled == pytest.approx(potential(reference, pos), abs=2e-6)

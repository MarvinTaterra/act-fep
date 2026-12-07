"""Hybrid-system merge and the bonded terms of dummy atoms.

A state-A and a state-B system that share an environment and a ligand core are merged with
`build_hybrid_system` and passed through the relative factory. The checks are:

1. the endpoints are exact on the merged system (lambda = 0 equals unique-B nonbonded removed,
   lambda = 1 equals unique-A nonbonded removed);
2. the dummy atoms stay bonded to the core, and the report says so. A lambda-independent dummy
   energy does not by itself prove that it cancels in a thermodynamic cycle, which is why the
   bonded terms that cross into the core are counted and flagged.
"""
import numpy as np
import openmm as mm
import pytest
from openmm import unit

from act import RelativeAlchemicalRegion, create_relative_alchemical_system
from act.factory import (LAMBDA_A_ELECTROSTATICS, LAMBDA_A_STERICS,
                         LAMBDA_B_ELECTROSTATICS, LAMBDA_B_STERICS)
from act.hybrid import build_hybrid_system, dummy_bonded_diagnostics

N_ENV = 40
N_SHARED_CORE = 3            # ligand core atoms shared by A and B
N_UNIQUE_A = 3
N_UNIQUE_B = 4
N_CORE = N_ENV + N_SHARED_CORE
BOX = 2.8

STATE_A = {LAMBDA_A_STERICS: 1.0, LAMBDA_A_ELECTROSTATICS: 1.0,
           LAMBDA_B_STERICS: 0.0, LAMBDA_B_ELECTROSTATICS: 0.0}
STATE_B = {LAMBDA_A_STERICS: 0.0, LAMBDA_A_ELECTROSTATICS: 0.0,
           LAMBDA_B_STERICS: 1.0, LAMBDA_B_ELECTROSTATICS: 1.0}


def _add_nb(system, n, charges, rng):
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(0.9 * unit.nanometer)
    nb.setUseDispersionCorrection(False)
    for i in range(n):
        nb.addParticle(charges[i], rng.uniform(0.26, 0.34) * unit.nanometer,
                       rng.uniform(0.2, 0.6) * unit.kilojoule_per_mole)
    system.addForce(nb)
    return nb


def build_AB(rng):
    """State-A and state-B systems: shared environment and core, then a bonded unique chain."""
    a = BOX * unit.nanometer
    core_charges = rng.uniform(-0.5, 0.5, N_CORE)
    a_charges = np.concatenate([core_charges, rng.uniform(-0.5, 0.5, N_UNIQUE_A)])
    b_charges = np.concatenate([core_charges, rng.uniform(-0.5, 0.5, N_UNIQUE_B)])

    def make(n, charges):
        s = mm.System()
        for _ in range(n):
            s.addParticle(16.0 * unit.amu)
        s.setDefaultPeriodicBoxVectors(mm.Vec3(a, 0, 0), mm.Vec3(0, a, 0), mm.Vec3(0, 0, a))
        nb = _add_nb(s, n, charges, rng)
        bond = mm.HarmonicBondForce()
        # connect the last core atom to the unique chain, and the chain internally
        prev = N_CORE - 1
        for u in range(N_CORE, n):
            bond.addBond(prev, u, 0.15 * unit.nanometer,
                         300000.0 * unit.kilojoule_per_mole / unit.nanometer**2)
            prev = u
        s.addForce(bond)
        bonds = [(N_CORE - 1 if u == N_CORE else u - 1, u) for u in range(N_CORE, n)]
        nb.createExceptionsFromBonds(bonds, 0.8333, 0.5)
        return s

    system_A = make(N_CORE + N_UNIQUE_A, a_charges)
    system_B = make(N_CORE + N_UNIQUE_B, b_charges)
    return system_A, system_B


def positions(n_total, rng):
    side = int(np.ceil(n_total ** (1.0 / 3.0)))
    pts = [(i % side, (i // side) % side, i // (side * side)) for i in range(n_total)]
    return ((np.array(pts) + 0.5) * (BOX / side)
            + rng.uniform(-0.03, 0.03, (n_total, 3))) * unit.nanometer


def remove_nb(system, atoms):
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
    rng = np.random.default_rng(99)
    system_A, system_B = build_AB(rng)
    hybrid, unique_A, unique_B = build_hybrid_system(system_A, system_B, N_CORE,
                                                     return_regions=True)
    pos = positions(hybrid.getNumParticles(), rng)
    alch = create_relative_alchemical_system(hybrid, RelativeAlchemicalRegion(unique_A, unique_B))
    return {"hybrid": hybrid, "unique_A": unique_A, "unique_B": unique_B, "pos": pos,
            "alch": alch}


def test_hybrid_index_layout(case):
    """Core first, then the atoms unique to A, then those unique to B."""
    assert case["hybrid"].getNumParticles() == N_CORE + N_UNIQUE_A + N_UNIQUE_B
    assert case["unique_A"] == list(range(N_CORE, N_CORE + N_UNIQUE_A))
    assert case["unique_B"] == list(range(N_CORE + N_UNIQUE_A,
                                          N_CORE + N_UNIQUE_A + N_UNIQUE_B))


def test_lambda_zero_is_state_a_on_the_merged_system(case):
    want = energy(remove_nb(case["hybrid"], case["unique_B"]), case["pos"])
    assert close(energy(case["alch"].system, case["pos"], STATE_A), want)


def test_lambda_one_is_state_b_on_the_merged_system(case):
    want = energy(remove_nb(case["hybrid"], case["unique_A"]), case["pos"])
    assert close(energy(case["alch"].system, case["pos"], STATE_B), want)


def test_dummy_atoms_stay_bonded_and_the_risk_is_reported(case):
    report = dummy_bonded_diagnostics(case["hybrid"], case["unique_A"], case["unique_B"])
    # Each unique chain is attached to the core by exactly one bond.
    assert report["A"]["bonds"] == 1
    assert report["B"]["bonds"] == 1
    assert report["nonseparable_dummy_risk"] is True

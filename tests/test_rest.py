"""REST2 solute scaling.

1. rest_scale = 1 reproduces the original energy (PME and torsions).
2. On a decomposable system REST(s) = s*U_ss + sqrt(s)*U_sx + U_xx for the solute-solute,
   solute-solvent and solvent-solvent parts, which is the defining REST2 identity.
3. The solute torsion energy scales linearly with rest_scale.
"""
import numpy as np
import openmm as mm
import pytest
from openmm import unit

from act.rest import RESTState, create_rest_system

SOLUTE = list(range(0, 6))     # a small "hot" solute
N = 50
BOX = 2.6


def energy(system, pos, scale=None):
    integ = mm.VerletIntegrator(1.0 * unit.femtosecond)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(pos)
    if scale is not None:
        RESTState(scale).apply_to(ctx)
    e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    del ctx, integ
    return e


def positions(n, rng):
    side = int(np.ceil(n ** (1.0 / 3.0)))
    pts = [(i % side, (i // side) % side, i // (side * side)) for i in range(n)]
    return ((np.array(pts) + 0.5) * (BOX / side)
            + rng.uniform(-0.03, 0.03, (n, 3))) * unit.nanometer


def build(rng, nonbonded_method, with_torsions):
    s = mm.System()
    for _ in range(N):
        s.addParticle(16.0 * unit.amu)
    a = BOX * unit.nanometer
    s.setDefaultPeriodicBoxVectors(mm.Vec3(a, 0, 0), mm.Vec3(0, a, 0), mm.Vec3(0, 0, a))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(nonbonded_method)
    if nonbonded_method != mm.NonbondedForce.NoCutoff:
        nb.setCutoffDistance(0.9 * unit.nanometer)
        nb.setUseDispersionCorrection(False)
    charges = rng.uniform(-0.6, 0.6, N)
    for i in range(N):
        nb.addParticle(charges[i], rng.uniform(0.26, 0.34) * unit.nanometer,
                       rng.uniform(0.2, 0.6) * unit.kilojoule_per_mole)
    s.addForce(nb)
    if with_torsions:
        tor = mm.PeriodicTorsionForce()
        for q in range(len(SOLUTE) - 3):       # torsions inside the solute
            tor.addTorsion(SOLUTE[q], SOLUTE[q + 1], SOLUTE[q + 2], SOLUTE[q + 3],
                           2, 0.3 * unit.radian, 8.0 * unit.kilojoule_per_mole)
        s.addForce(tor)
    return s


def zeroed_nb(system, atoms):
    s = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    z = set(atoms)
    nb = next(f for f in (s.getForce(i) for i in range(s.getNumForces()))
              if isinstance(f, mm.NonbondedForce))
    for i in range(s.getNumParticles()):
        q, sig, eps = nb.getParticleParameters(i)
        if i in z:
            nb.setParticleParameters(i, 0.0, sig, 0.0)
    return s


@pytest.fixture(scope="module")
def case():
    rng = np.random.default_rng(2026)
    pos = positions(N, rng)
    return {
        "pos": pos,
        "pme_torsions": build(rng, mm.NonbondedForce.PME, with_torsions=True),
        "nocutoff": build(rng, mm.NonbondedForce.NoCutoff, with_torsions=False),
        "nocutoff_torsions": build(rng, mm.NonbondedForce.NoCutoff, with_torsions=True),
    }


def test_rest_scale_one_reproduces_the_original_energy(case):
    full = case["pme_torsions"]
    rest_full = create_rest_system(full, SOLUTE)
    assert abs(energy(rest_full, case["pos"], scale=1.0) - energy(full, case["pos"])) < 2e-4


@pytest.mark.parametrize("scale", [1.0, 0.7, 0.5, 0.3])
def test_rest2_hamiltonian_identity(case, scale):
    """Nonbonded only and no cutoff, so the three-way energy decomposition is exact."""
    nbsys, pos = case["nocutoff"], case["pos"]
    solvent = [i for i in range(N) if i not in SOLUTE]
    U_full = energy(nbsys, pos)
    U_ss = energy(zeroed_nb(nbsys, solvent), pos)      # solvent off
    U_xx = energy(zeroed_nb(nbsys, SOLUTE), pos)       # solute off
    U_sx = U_full - U_ss - U_xx
    rest_nb = create_rest_system(nbsys, SOLUTE, scale_torsions=False)
    want = scale * U_ss + np.sqrt(scale) * U_sx + U_xx
    assert abs(energy(rest_nb, pos, scale=scale) - want) < 2e-4


def test_solute_torsion_energy_scales_linearly(case):
    tor_only = mm.XmlSerializer.deserialize(
        mm.XmlSerializer.serialize(case["nocutoff_torsions"]))
    # isolate the torsion energy by zeroing every nonbonded parameter
    nb = next(f for f in (tor_only.getForce(k) for k in range(tor_only.getNumForces()))
              if isinstance(f, mm.NonbondedForce))
    for i in range(tor_only.getNumParticles()):
        _, sig, _ = nb.getParticleParameters(i)
        nb.setParticleParameters(i, 0.0, sig, 0.0)
    rest_tor = create_rest_system(tor_only, SOLUTE)
    e_one = energy(rest_tor, case["pos"], scale=1.0)
    e_half = energy(rest_tor, case["pos"], scale=0.5)
    assert abs(e_one) > 1e-3
    assert abs(e_half - 0.5 * e_one) < 2e-4


def test_rest_includes_sidechain_boundary_chi1_torsion():
    """A torsion that reaches into the solute across its boundary is scaled too.

    Atoms 2 and 3 are the solute; the torsion 0-1-2-3 has two solute atoms and its central
    bond touches the solute, so it moves from the plain torsion force to the scaled one.
    """
    system = mm.System()
    for _ in range(4):
        system.addParticle(12.0)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for _ in range(4):
        nb.addParticle(0.0, 0.3, 0.0)
    system.addForce(nb)
    torsion = mm.PeriodicTorsionForce()
    torsion.addTorsion(0, 1, 2, 3, 3, 0.0, 5.0)
    system.addForce(torsion)
    rest = create_rest_system(system, [2, 3])
    ptf = next(f for f in rest.getForces() if isinstance(f, mm.PeriodicTorsionForce))
    assert ptf.getTorsionParameters(0)[-1].value_in_unit(unit.kilojoule_per_mole) == 0.0
    assert any(isinstance(f, mm.CustomTorsionForce) and f.getNumTorsions() == 1
               for f in rest.getForces())

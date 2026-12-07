"""The relative alchemical Hamiltonian and its tempering coordinate.

Covers which torsions enter the tempering coordinate, the value of that coordinate, the
tabulated bias at and beyond the ends of its grid, and the lambda path A to B.
"""
import numpy as np
import openmm as mm
import pytest
from openmm import unit

from act.factory import (LAMBDA_A_ELECTROSTATICS, LAMBDA_A_STERICS, LAMBDA_B_ELECTROSTATICS,
                         LAMBDA_B_STERICS, LAMBDA_CORE, RelativeAlchemicalRegion,
                         create_morph_system, create_relative_alchemical_system)
from act.hybrid import build_hybrid_system
from act.unified_ee import RelativeEEFep, torsion_phi

BOND_K = 250000.0 * unit.kilojoule_per_mole / unit.nanometer ** 2


def _system(masses, bonds, torsions, charges=None):
    """Particles, harmonic bonds and periodic torsions `(a, b, c, d, periodicity, phase, k)`."""
    system = mm.System()
    for mass in masses:
        system.addParticle(mass * unit.amu)
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for index in range(len(masses)):
        charge = 0.0 if charges is None else charges[index]
        nonbonded.addParticle(charge, 0.3 * unit.nanometer, 0.2 * unit.kilojoule_per_mole)
    nonbonded.createExceptionsFromBonds(list(bonds), 0.8333, 0.5)
    system.addForce(nonbonded)
    bond = mm.HarmonicBondForce()
    for a, b in bonds:
        bond.addBond(a, b, 0.153 * unit.nanometer, BOND_K)
    system.addForce(bond)
    torsion = mm.PeriodicTorsionForce()
    for a, b, c, d, periodicity, phase, k in torsions:
        torsion.addTorsion(a, b, c, d, periodicity, phase * unit.radian,
                           k * unit.kilojoule_per_mole)
    system.addForce(torsion)
    return system


def _context(system, positions):
    integrator = mm.VerletIntegrator(0.001 * unit.picosecond)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(np.asarray(positions, float) * unit.nanometer)
    return context, integrator


CHAIN_BONDS = [(0, 1), (1, 2), (2, 3)]
CHAIN_POSITIONS = [[0, 0, 0], [0.1, 0, 0], [0.2, 0.1, 0], [0.3, 0.1, 0.1]]


# --------------------------------------------------------------------------------------------
# Which torsions are tempered
# --------------------------------------------------------------------------------------------

def test_a_rotatable_torsion_inside_the_region_is_tempered():
    system = _system([12.0] * 4, CHAIN_BONDS, [(0, 1, 2, 3, 3, 0.0, 6.0)])
    fep = RelativeEEFep(system, range(4), rest_min=0.1)
    assert fep.tempered == [(0, 1, 2, 3)]
    assert fep.track == (0, 1, 2, 3)


def test_core_torsions_of_both_endpoints_are_tempered():
    """A mapped-core torsion that differs between A and B is held as two lambda-scaled terms."""
    def endpoint(k):
        return _system([12.0] * 4, CHAIN_BONDS, [(0, 1, 2, 3, 3, 0.0, k)])

    hybrid = build_hybrid_system(endpoint(5.0), endpoint(8.0), n_core=4)
    fep = RelativeEEFep(hybrid, range(4), rest_min=0.1)
    assert len(fep.tempered) == 2                    # one A-side and one B-side core term
    assert fep.track is not None


def test_ring_torsions_stay_stiff():
    """A four-membered ring with a two-atom tail: only the tail bond may rotate."""
    bonds = [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4), (4, 5)]
    torsions = [(0, 1, 2, 3, 3, 0.0, 6.0),           # central bond 1-2 is in the ring
                (2, 3, 4, 5, 3, 0.0, 6.0)]           # central bond 3-4 is the tail
    fep = RelativeEEFep(_system([12.0] * 6, bonds, torsions), range(6), rest_min=0.1)
    assert fep.tempered == [(2, 3, 4, 5)]


def test_heavy_atom_torsion_represents_a_bond_that_also_has_hydrogen_torsions():
    masses = [12.0, 12.0, 12.0, 12.0, 1.008]
    bonds = CHAIN_BONDS + [(2, 4)]
    torsions = [(0, 1, 2, 3, 3, 0.0, 6.0), (0, 1, 2, 4, 3, 0.0, 0.7)]
    fep = RelativeEEFep(_system(masses, bonds, torsions), range(5), rest_min=0.1)
    assert fep.tempered == [(0, 1, 2, 3)]


def test_hydrogen_torsion_is_used_when_a_bond_has_no_heavy_one():
    """A hydroxyl-like rotor: its only torsion ends on the hydrogen."""
    masses = [12.0, 12.0, 16.0, 1.008]
    fep = RelativeEEFep(_system(masses, CHAIN_BONDS, [(0, 1, 2, 3, 3, 0.0, 2.0)]), range(4),
                        rest_min=0.1)
    assert fep.tempered == [(0, 1, 2, 3)]


def test_improper_and_barrierless_torsions_are_ignored():
    bonds = [(0, 1), (0, 2), (0, 3)]                 # a trigonal centre: no proper torsion
    torsions = [(1, 0, 2, 3, 2, np.pi, 10.0)]
    assert RelativeEEFep(_system([12.0] * 4, bonds, torsions), range(4)).tempered == []
    flat = _system([12.0] * 4, CHAIN_BONDS, [(0, 1, 2, 3, 3, 0.0, 0.0)])
    assert RelativeEEFep(flat, range(4)).tempered == []


def test_torsions_outside_the_region_need_an_explicit_hot_bond():
    """Atoms 4-7 form a second molecule; it is tempered only when its bond is named."""
    bonds = CHAIN_BONDS + [(4, 5), (5, 6), (6, 7)]
    torsions = [(0, 1, 2, 3, 3, 0.0, 6.0), (4, 5, 6, 7, 3, 0.0, 6.0)]

    plain = RelativeEEFep(_system([12.0] * 8, bonds, torsions), range(4), rest_min=0.1)
    assert plain.tempered == [(0, 1, 2, 3)]

    with_bond = RelativeEEFep(_system([12.0] * 8, bonds, torsions), range(4), rest_min=0.1,
                              hot_bonds=[(6, 5)])    # either atom order
    assert sorted(with_bond.tempered) == [(0, 1, 2, 3), (4, 5, 6, 7)]
    assert with_bond.track == (0, 1, 2, 3)           # the ligand's own torsion is followed


# --------------------------------------------------------------------------------------------
# The coordinate and its bias
# --------------------------------------------------------------------------------------------

def test_coordinate_is_the_scaled_torsion_energy_difference():
    """s = (rest_min - 1) * k * (1 + cos(n * theta - phase)) for the one tempered torsion."""
    rest_min, k, periodicity, phase = 0.3, 6.0, 3, 0.4
    system = _system([12.0] * 4, CHAIN_BONDS, [(0, 1, 2, 3, periodicity, phase, k)])
    fep = RelativeEEFep(system, range(4), rest_min=rest_min)
    context, integrator = _context(fep.system, CHAIN_POSITIONS)
    theta = torsion_phi(fep.track)(context)
    expected = (rest_min - 1.0) * k * (1.0 + np.cos(periodicity * theta - phase))
    assert fep.delta_h(context) == pytest.approx(expected, abs=1e-6)
    assert expected < -0.1                           # not a geometry where the term vanishes
    del context, integrator


def test_grid_covers_every_reachable_value_of_the_coordinate():
    rest_min, k = 0.2, 6.0
    system = _system([12.0] * 5, CHAIN_BONDS + [(3, 4)],
                     [(0, 1, 2, 3, 3, 0.0, k), (1, 2, 3, 4, 3, 0.0, k)])
    fep = RelativeEEFep(system, range(5), rest_min=rest_min, n_grid=51)
    lowest = (rest_min - 1.0) * 2.0 * (2 * k)        # both torsions on top of their barrier
    assert fep.s_min < lowest and fep.s_max > 0.0
    assert fep.s_grid[0] == fep.s_min and fep.s_grid[-1] == fep.s_max
    assert len(fep.s_grid) == fep.n_grid == 51


@pytest.mark.parametrize("s_min, s_max, expected", [
    (-1.0, 1.0, 7.0),          # the coordinate lies below the grid: first table value
    (-500.0, -200.0, 9.0),     # the coordinate lies above the grid: last table value
])
def test_bias_table_is_held_constant_outside_its_grid(s_min, s_max, expected):
    system = _system([12.0] * 4, CHAIN_BONDS, [(0, 1, 2, 3, 1, 0.0, 100.0)])
    fep = RelativeEEFep(system, [0, 1, 2, 3], rest_min=0.1, s_min=s_min, s_max=s_max, n_grid=3)
    context, integrator = _context(fep.system, CHAIN_POSITIONS)
    fep.set_bias_table(context, np.array([7.0, 8.0, 9.0]))
    s = fep.delta_h(context)
    assert not s_min <= s <= s_max
    bias = context.getState(getEnergy=True, groups={fep.BIAS_GROUP}).getPotentialEnergy()
    assert bias.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(expected, abs=1e-8)
    del context, integrator


def test_physical_energy_excludes_the_tempering_bias():
    system = _system([12.0] * 4, CHAIN_BONDS, [(0, 1, 2, 3, 3, 0.0, 6.0)])
    reference, reference_integrator = _context(system, CHAIN_POSITIONS)
    plain = reference.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole)
    del reference, reference_integrator

    fep = RelativeEEFep(system, range(4), rest_min=0.1, n_grid=5)
    context, integrator = _context(fep.system, CHAIN_POSITIONS)
    physical = set(range(32)) - {fep.BIAS_GROUP}
    fep.set_bias_table(context, np.full(5, 50.0))
    energy = context.getState(getEnergy=True, groups=physical).getPotentialEnergy()
    assert energy.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(plain, abs=1e-6)
    total = context.getState(getEnergy=True).getPotentialEnergy()
    assert total.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(plain + 50.0, abs=1e-6)
    del context, integrator


# --------------------------------------------------------------------------------------------
# The lambda path
# --------------------------------------------------------------------------------------------

def _path_fep():
    return RelativeEEFep(_system([12.0] * 4, CHAIN_BONDS, [(0, 1, 2, 3, 3, 0.0, 6.0)]),
                         range(4))


@pytest.mark.parametrize("m, expected", [
    (0.0, (0.0, 1.0, 1.0, 0.0, 0.0)),        # endpoint A: A fully on, B absent
    (0.125, (0.125, 1.0, 0.5, 0.0, 0.0)),    # A half discharged
    (0.25, (0.25, 1.0, 0.0, 0.0, 0.0)),      # A discharged, sterics still on
    (0.5, (0.5, 0.5, 0.0, 0.5, 0.0)),        # sterics half swapped
    (0.75, (0.75, 0.0, 0.0, 1.0, 0.0)),      # B sterics on, still uncharged
    (0.875, (0.875, 0.0, 0.0, 1.0, 0.5)),    # B half charged
    (1.0, (1.0, 0.0, 0.0, 1.0, 1.0)),        # endpoint B
])
def test_lambda_path_stages(m, expected):
    """(core, A sterics, A electrostatics, B sterics, B electrostatics) along the path."""
    assert _path_fep()._path(m) == pytest.approx(expected)


def test_lambda_path_is_continuous_monotonic_and_clamped():
    fep = _path_fep()
    path = np.array([fep._path(m) for m in np.linspace(0.0, 1.0, 401)])
    assert np.abs(np.diff(path, axis=0)).max() < 0.011          # no jump at the stage joins
    core, a_sterics, a_charge, b_sterics, b_charge = path.T
    assert np.all(np.diff(core) > 0)
    assert np.all(np.diff(a_sterics) <= 0) and np.all(np.diff(a_charge) <= 0)
    assert np.all(np.diff(b_sterics) >= 0) and np.all(np.diff(b_charge) >= 0)
    # A group is charged only while its sterics are fully on.
    assert np.all(a_sterics[a_charge > 0] == 1.0)
    assert np.all(b_sterics[b_charge > 0] == 1.0)
    assert fep._path(-0.3) == fep._path(0.0)
    assert fep._path(1.7) == fep._path(1.0)


def test_set_lambda_writes_the_five_context_parameters():
    """Atoms 0-3 are the core, atom 4 exists only in A and atom 5 only in B."""
    bonds = CHAIN_BONDS + [(3, 4), (3, 5)]
    system = _system([12.0] * 6, bonds,
                     [(0, 1, 2, 3, 3, 0.0, 6.0), (1, 2, 3, 4, 3, 0.0, 6.0),
                      (1, 2, 3, 5, 3, 0.0, 6.0)],
                     charges=[-0.1, 0.05, -0.05, 0.2, -0.1, -0.2])
    morphed = create_morph_system(system, {3: (0.3, 0.33, 0.45)})
    alchemical = create_relative_alchemical_system(
        morphed.system, RelativeAlchemicalRegion(unique_A=[4], unique_B=[5]))
    fep = RelativeEEFep(alchemical.system, range(6))
    positions = [[0.0, 0.0, 0.0], [0.125, 0.088, 0.0], [0.25, 0.0, 0.0],
                 [0.375, 0.088, 0.0], [0.5, 0.0, 0.06], [0.44, 0.2, -0.08]]
    context, integrator = _context(fep.system, positions)
    names = (LAMBDA_CORE, LAMBDA_A_STERICS, LAMBDA_A_ELECTROSTATICS,
             LAMBDA_B_STERICS, LAMBDA_B_ELECTROSTATICS)
    for m in (0.0, 0.3, 0.6, 1.0):
        fep.set_lambda(context, m)
        assert [context.getParameter(name) for name in names] == pytest.approx(fep._path(m))
    # The reduced energy is the physical energy over kT, evaluated at the requested lambda.
    kT = 2.479
    u_a = fep.u_physical(context, 0.0, kT)
    assert context.getParameter(LAMBDA_CORE) == 0.0
    energy = context.getState(getEnergy=True, groups=fep._phys).getPotentialEnergy()
    assert u_a == pytest.approx(energy.value_in_unit(unit.kilojoule_per_mole) / kT)
    assert abs(fep.u_physical(context, 1.0, kT) - u_a) > 1e-3   # the endpoints differ
    del context, integrator

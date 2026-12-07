"""Charge-changing transformations.

A co-alchemical counterion keeps the net charge of the box constant along lambda, so PME never
sees a net-charged cell. The Rocklin finite-size term is checked for sign and order of
magnitude.
"""
import numpy as np
import openmm as mm
import pytest
from openmm import unit

from act import AlchemicalRegion, create_alchemical_system
from act.charge import (net_charge_at_parameters, neutralize_with_counterion,
                        relative_endpoint_charges, rocklin_finite_size_correction,
                        select_neutralizing_coion)
from act.factory import (LAMBDA_A_ELECTROSTATICS, LAMBDA_B_ELECTROSTATICS, LAMBDA_CORE,
                         LAMBDA_ELECTROSTATICS, RelativeAlchemicalRegion,
                         add_coalchemical_counterion, create_morph_system,
                         create_relative_alchemical_system)

LIG = list(range(0, 5))     # charged ligand (net +1)
COUNTERION = 5              # a monovalent anion that neutralises the box
N = 40
BOX = 2.5


def build():
    s = mm.System()
    for _ in range(N):
        s.addParticle(20.0 * unit.amu)
    a = BOX * unit.nanometer
    s.setDefaultPeriodicBoxVectors(mm.Vec3(a, 0, 0), mm.Vec3(0, a, 0), mm.Vec3(0, 0, a))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(0.9 * unit.nanometer)
    # the ligand carries net +1 (0.2 on each of 5 atoms), the counterion -1, the rest is neutral
    charges = [0.2] * 5 + [-1.0] + [0.0] * (N - 6)
    for i in range(N):
        nb.addParticle(charges[i], 0.3 * unit.nanometer, 0.4 * unit.kilojoule_per_mole)
    s.addForce(nb)
    return s


def net_charge(system, lam_elec):
    """Net charge of the box at `lambda_electrostatics = lam_elec`, summed by hand."""
    nb = next(f for f in (system.getForce(i) for i in range(system.getNumForces()))
              if isinstance(f, mm.NonbondedForce))
    q = sum(nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
            for i in range(system.getNumParticles()))
    for k in range(nb.getNumParticleParameterOffsets()):
        param, idx, qs, ss, es = nb.getParticleParameterOffset(k)
        if param == LAMBDA_ELECTROSTATICS:
            scale = qs.value_in_unit(unit.elementary_charge) if unit.is_quantity(qs) else qs
            q += lam_elec * scale
    return q


def test_net_charge_drifts_without_a_counterion():
    """Decharging a charged ligand on its own changes the net charge of the box."""
    base = build()
    assert net_charge(base, 1.0) == pytest.approx(0.0, abs=1e-9)
    alch = create_alchemical_system(base, AlchemicalRegion(LIG))
    coupled = net_charge(alch.system, 1.0)
    assert any(abs(net_charge(alch.system, le) - coupled) > 1e-6 for le in (0.5, 0.0))


def test_counterion_conserves_net_charge_across_lambda():
    alch = create_alchemical_system(build(), AlchemicalRegion(LIG))
    Q = neutralize_with_counterion(alch.system, LIG, COUNTERION)
    assert Q == pytest.approx(1.0)
    charges = [net_charge(alch.system, le) for le in (1.0, 0.75, 0.5, 0.25, 0.0)]
    assert max(charges) - min(charges) < 1e-6
    assert abs(charges[0]) < 1e-6


def test_counterion_neutralisation_cannot_be_applied_twice():
    alch = create_alchemical_system(build(), AlchemicalRegion(LIG))
    neutralize_with_counterion(alch.system, LIG, COUNTERION)
    with pytest.raises(ValueError, match="not idempotent"):
        neutralize_with_counterion(alch.system, LIG, COUNTERION)


def test_rocklin_term_is_negative_and_small():
    """Unit charge in a 2.5 nm cubic water box: about -1 kJ/mol."""
    dg = rocklin_finite_size_correction(1.0, 2.5)
    assert -5.0 < dg < 0.0


def test_existing_counterion_makes_relative_endpoints_neutral():
    system = mm.System()
    system.addParticle(12.0)
    system.addParticle(35.45)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    nb.addParticle(0.0, 0.3, 0.2)
    nb.addParticle(-1.0, 0.44, 0.1)
    system.addForce(nb)
    morphed = create_morph_system(system, {0: (-1.0, 0.3, 0.2)}).system
    before = relative_endpoint_charges(morphed)
    pos = np.array([[0, 0, 0], [1, 0, 0]]) * unit.nanometer
    add_coalchemical_counterion(morphed, pos, counterion_index=1)
    after = relative_endpoint_charges(morphed)
    assert before == pytest.approx((-1.0, -2.0))
    assert after == pytest.approx((0.0, 0.0), abs=1e-12)


@pytest.mark.parametrize("reverse", [False, True])
def test_relative_coion_is_neutral_and_direction_symmetric(reverse):
    """Whichever endpoint carries the charge, the anion is chosen and the box stays at Q = 0."""
    system = mm.System()
    for mass in (12.0, 16.0, 19.0, 22.99, 35.45):
        system.addParticle(mass)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    if reverse:  # neutral A -> anionic B
        charges = (0.2, -0.2, -0.6, 1.0, -1.0)
        morph = {0: (-0.4, 0.3, 0.2)}
    else:        # anionic A -> neutral B
        charges = (-0.4, -0.6, -0.2, 1.0, -1.0)
        morph = {0: (0.2, 0.3, 0.2)}
    for q in charges:
        nb.addParticle(q, 0.3, 0.2)
    system.addForce(nb)
    morphed = create_morph_system(system, morph).system
    relative = create_relative_alchemical_system(
        morphed, RelativeAlchemicalRegion(unique_A=[1], unique_B=[2]))
    before = relative_endpoint_charges(relative.system)
    expected = (0.0, -1.0) if reverse else (-1.0, 0.0)
    assert before == pytest.approx(expected, abs=1e-12)
    positions = np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0],
                          [1.0, 0, 0], [2.0, 0, 0]]) * unit.nanometer
    ion = select_neutralizing_coion(relative.system, positions, {0, 1, 2}, before)
    assert ion == 4  # the anion; the cation would have to become a +2 ion
    add_coalchemical_counterion(relative.system, positions, counterion_index=ion)
    assert relative_endpoint_charges(relative.system) == pytest.approx((0.0, 0.0), abs=1e-12)
    for lc in (0.0, 0.37, 1.0):
        for la in (0.0, 0.41, 1.0):
            for lb in (0.0, 0.73, 1.0):
                charge = net_charge_at_parameters(relative.system, {
                    LAMBDA_CORE: lc,
                    LAMBDA_A_ELECTROSTATICS: la,
                    LAMBDA_B_ELECTROSTATICS: lb,
                })
                assert charge == pytest.approx(0.0, abs=1e-12)

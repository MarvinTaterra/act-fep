"""Net-charge-changing transforms: counterion co-alchemy + Rocklin correction.

Decoupling a charged ligand (or a charge-changing mutation) changes the box net
charge with lambda; PME then adds a neutralizing background that introduces a
finite-size artifact. Two standard remedies, both provided here:

1. :func:`neutralize_with_counterion` — transform a distant ion *oppositely* so the
   box net charge is conserved at **every** lambda. This removes the leading
   periodicity artifact entirely (the box stays neutral), and rides the existing
   exact-PME charge offset (no extra force, no rebuild).

2. :func:`rocklin_finite_size_correction` — the analytic leading periodicity (Wigner)
   term, for when you instead let the net charge change and correct post-hoc, or to
   estimate the residual.

Reference: Rocklin, Mobley, Dill, Hünenberger, J. Chem. Phys. 139, 184103 (2013);
Hummer, Pratt, Garcia, J. Phys. Chem. 100, 1206 (1996).
"""
from __future__ import annotations

import openmm as mm
from openmm import unit

from .factory import LAMBDA_ELECTROSTATICS

# Ewald/Wigner self-term constant for a cubic lattice.
XI_EWALD = -2.837297
# Coulomb constant 1/(4 pi eps0) in MD units: kJ*nm/(mol*e^2).
ONE_OVER_4PI_EPS0 = 138.935456


def _offset_value(value, target_unit):
    return value.value_in_unit(target_unit) if hasattr(value, "value_in_unit") else float(value)


def net_charge_at_parameters(system, parameters=None):
    """Total particle charge after applying NonbondedForce global offsets."""
    parameters = dict(parameters or {})
    nb = next(f for f in (system.getForce(i) for i in range(system.getNumForces()))
              if isinstance(f, mm.NonbondedForce))
    defaults = {nb.getGlobalParameterName(i): nb.getGlobalParameterDefaultValue(i)
                for i in range(nb.getNumGlobalParameters())}
    total = sum(nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                for i in range(nb.getNumParticles()))
    for i in range(nb.getNumParticleParameterOffsets()):
        name, _, dq, _, _ = nb.getParticleParameterOffset(i)
        total += float(parameters.get(name, defaults.get(name, 0.0))) * \
            _offset_value(dq, unit.elementary_charge)
    return float(total)


def relative_endpoint_charges(system):
    """Return total charges at the standard relative A and B endpoints."""
    from .factory import (LAMBDA_CORE, LAMBDA_A_ELECTROSTATICS,
                          LAMBDA_B_ELECTROSTATICS)
    qa = net_charge_at_parameters(system, {LAMBDA_CORE: 0.0,
                                           LAMBDA_A_ELECTROSTATICS: 1.0,
                                           LAMBDA_B_ELECTROSTATICS: 0.0})
    qb = net_charge_at_parameters(system, {LAMBDA_CORE: 1.0,
                                           LAMBDA_A_ELECTROSTATICS: 0.0,
                                           LAMBDA_B_ELECTROSTATICS: 1.0})
    return qa, qb


def select_bulk_counterion(system, positions, ligand_atoms, ligand_delta_charge):
    """Select a monatomic ±1 ion farthest from the ligand for charge co-alchemy."""
    import numpy as np
    dq_ion = -float(ligand_delta_charge)
    if abs(dq_ion) < 1e-7:
        return None
    nb = next(f for f in (system.getForce(i) for i in range(system.getNumForces()))
              if isinstance(f, mm.NonbondedForce))
    xyz = np.asarray(positions.value_in_unit(unit.nanometer)
                     if unit.is_quantity(positions) else positions)
    center = xyz[sorted(int(i) for i in ligand_atoms)].mean(axis=0)
    candidates = []
    for i in range(system.getNumParticles()):
        mass = system.getParticleMass(i).value_in_unit(unit.dalton)
        q = nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        if 18.0 < mass < 40.0 and abs(abs(q) - 1.0) < 0.2 and q * dq_ion < 0:
            candidates.append((float(np.linalg.norm(xyz[i] - center)), i))
    if not candidates:
        raise ValueError("charge-changing transformation needs an oppositely charged bulk ion; "
                         "prepare the box with a neutral salt pair or pass an explicit ion index")
    return max(candidates)[1]


def select_neutralizing_coion(system, positions, ligand_atoms, endpoint_charges):
    """Select one existing bulk ion that can neutralize both relative endpoints.

    The salt ion must be physical or neutral at each endpoint.  For example, a Cl-
    becomes neutral while phenolate is present and returns to Cl- as phenolate is
    transformed into a neutral ligand.  Transformations requiring a doubled or
    sign-flipped pseudo-ion are rejected.
    """
    import numpy as np
    qa, qb = (float(x) for x in endpoint_charges)
    if max(abs(qa), abs(qb)) < 1e-7:
        return None
    nb = next(f for f in (system.getForce(i) for i in range(system.getNumForces()))
              if isinstance(f, mm.NonbondedForce))
    xyz = np.asarray(positions.value_in_unit(unit.nanometer)
                     if unit.is_quantity(positions) else positions)
    from .rbfe import _minimum_periodic_distance
    ligand_positions = xyz[sorted(ligand_atoms)]
    box = np.array([v.value_in_unit(unit.nanometer) for v in system.getDefaultPeriodicBoxVectors()])
    candidates = []
    for i in range(system.getNumParticles()):
        mass = system.getParticleMass(i).value_in_unit(unit.dalton)
        q = nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        if not (18.0 < mass < 40.0 and abs(abs(q) - 1.0) < 0.2):
            continue
        targets = (q - qa, q - qb)
        deviations = [min(abs(target), abs(target - q)) for target in targets]
        if max(deviations) > 1e-5:
            continue
        distance = _minimum_periodic_distance(xyz[[i]], ligand_positions, box)
        candidates.append((distance, i))
    if not candidates:
        raise ValueError(
            "relative endpoint charges cannot be neutralized with one existing "
            f"monovalent salt ion: endpoints ({qa:+.6f}, {qb:+.6f}) e")
    return max(candidates)[1]


def alchemical_net_charge(system, alchemical_atoms):
    """Net charge (e) of the alchemical region from the system's NonbondedForce."""
    nb = next(f for f in (system.getForce(i) for i in range(system.getNumForces()))
              if isinstance(f, mm.NonbondedForce))
    q = 0.0
    for i in alchemical_atoms:
        # in an already-alchemified system the base charge is 0 + an offset; sum the
        # offset scale instead, else the live particle charge.
        q += nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
    # include lambda_electrostatics offsets for the alchemical atoms
    for k in range(nb.getNumParticleParameterOffsets()):
        param, idx, qs, ss, es = nb.getParticleParameterOffset(k)
        if param == LAMBDA_ELECTROSTATICS and idx in set(alchemical_atoms):
            q += _offset_value(qs, unit.elementary_charge)
    return q


def neutralize_with_counterion(alchemical_system, alchemical_atoms, counterion_index,
                               lambda_param=LAMBDA_ELECTROSTATICS, in_place=True):
    """Co-alchemically transform ``counterion_index`` so the box net charge is held
    constant across ``lambda_param``.

    As lambda_elec goes 1->0 the alchemical region loses its net charge Q; the
    counterion gains Q so the total is conserved. Implemented as base charge
    q_ci + Q with an offset (lambda_param, -Q), reusing exact PME.
    Returns Q (the compensated net charge, e).
    """
    system = alchemical_system if in_place else \
        mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(alchemical_system))
    nb = next(f for f in (system.getForce(i) for i in range(system.getNumForces()))
              if isinstance(f, mm.NonbondedForce))
    # Idempotency guard: the base-charge set and the offset are both cumulative, so a second
    # call on the same system would double-count (q_ci+2Q, two -Q offsets). Refuse it loudly.
    for k in range(nb.getNumParticleParameterOffsets()):
        param, idx, _, _, _ = nb.getParticleParameterOffset(k)
        if idx == counterion_index and param == lambda_param:
            raise ValueError(
                f"counterion {counterion_index} already carries a {lambda_param} charge offset; "
                "neutralize_with_counterion is not idempotent — call it once per system.")
    Q = alchemical_net_charge(system, alchemical_atoms)
    if abs(Q) < 1e-8:
        return 0.0 if in_place else (system, 0.0)
    q_ci, sig, eps = nb.getParticleParameters(counterion_index)
    q_ci = q_ci.value_in_unit(unit.elementary_charge)
    nb.setParticleParameters(counterion_index, q_ci + Q, sig, eps)
    nb.addParticleParameterOffset(lambda_param, counterion_index, -Q, 0.0, 0.0)
    return Q if in_place else (system, Q)


def rocklin_finite_size_correction(net_charge, box_length_nm, solvent_dielectric=78.4):
    """Leading periodicity (Wigner) self-energy of net charge ``net_charge`` (e) in a
    cubic box of edge ``box_length_nm`` (nm), kJ/mol:

        dG_self(Q) = xi_EW / (8 pi eps0) * Q^2 / (eps_s * L)

    This is the spurious self-interaction of the periodic net charge. For a
    decoupling Q -> 0 with **no** counterion, the finite-size correction to add to
    the raw free energy is ``-dG_self(Q)`` (the charged endpoint is artificially
    stabilised). With a counterion (net charge held at 0) this leading term is
    already removed and only sub-leading shape terms remain.
    """
    return (XI_EWALD * 0.5 * ONE_OVER_4PI_EPS0 * net_charge ** 2
            / (solvent_dielectric * box_length_nm))

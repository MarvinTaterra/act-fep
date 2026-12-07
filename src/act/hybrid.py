"""Hybrid-system builder for relative transformations (single-topology).

Merges a state-A System and a state-B System that share a common core into one
hybrid System containing env + core + unique-A + unique-B. The relative factory
(``create_relative_alchemical_system``) then scales only the *nonbonded* of the
unique atoms; this builder's job is the topology merge, in particular keeping
**both** unique sets' bonded terms always-on so dummy atoms stay tethered to the
core. Their bonded energy is a λ-independent constant that cancels between the
complex and solvent legs of a ΔΔG cycle (Boresch & Karplus 1999; perses
``HybridTopologyFactory``).

Index convention (kept deliberately simple and explicit):
  * state A System: atoms [0, n_core) = env+core, [n_core, nA) = unique-A.
  * state B System: atoms [0, n_core) = env+core (identical to A), [n_core, nB) = unique-B.
  * hybrid System:  [0, n_core) env+core, [n_core, nA) unique-A,
                    [nA, nA + (nB-n_core)) unique-B  (remapped from B).

Handles NonbondedForce + HarmonicBond/Angle + PeriodicTorsion (the common set);
other force types in B that touch unique-B would need adding the same way.
"""
from __future__ import annotations

import copy

import openmm as mm
from openmm import unit

from .factory import LAMBDA_CORE


def _force_of(system, cls):
    for f in (system.getForce(i) for i in range(system.getNumForces())):
        if isinstance(f, cls):
            return f
    return None


def _ensure_global(force, name, default=0.0):
    for i in range(force.getNumGlobalParameters()):
        if force.getGlobalParameterName(i) == name:
            return
    force.addGlobalParameter(name, default)


def _morph_core_nonbonded(nb_a, nb_b, n_core):
    """Install endpoint-exact A->B offsets for mapped-core particles/exceptions.

    Exception topology must be identical on the mapped core.  Turning a PME regular
    pair into an exception (or the reverse) is not representable by a parameter
    offset because exceptions also alter the reciprocal-space calculation; mappings
    that change that topology are therefore rejected rather than silently producing
    a non-physical endpoint.
    """
    _ensure_global(nb_a, LAMBDA_CORE, 0.0)
    for i in range(n_core):
        qa, sa, ea = nb_a.getParticleParameters(i)
        qb, sb, eb = nb_b.getParticleParameters(i)
        nb_a.addParticleParameterOffset(
            LAMBDA_CORE, i,
            qb.value_in_unit(unit.elementary_charge) - qa.value_in_unit(unit.elementary_charge),
            sb.value_in_unit(unit.nanometer) - sa.value_in_unit(unit.nanometer),
            eb.value_in_unit(unit.kilojoule_per_mole) - ea.value_in_unit(unit.kilojoule_per_mole),
        )

    def core_exceptions(nb):
        out = {}
        for k in range(nb.getNumExceptions()):
            a, b, qp, sig, eps = nb.getExceptionParameters(k)
            if a < n_core and b < n_core:
                out[tuple(sorted((int(a), int(b))))] = (k, qp, sig, eps)
        return out

    ex_a, ex_b = core_exceptions(nb_a), core_exceptions(nb_b)
    if set(ex_a) != set(ex_b):
        missing_a = sorted(set(ex_b) - set(ex_a))
        missing_b = sorted(set(ex_a) - set(ex_b))
        raise ValueError(
            "mapped core changes NonbondedForce exception topology; this is not an "
            f"endpoint-exact PME mapping (only_in_B={missing_a}, only_in_A={missing_b})"
        )
    for pair, (ka, qpa, siga, epsa) in ex_a.items():
        _, qpb, sigb, epsb = ex_b[pair]
        nb_a.addExceptionParameterOffset(
            LAMBDA_CORE, ka,
            qpb.value_in_unit(unit.elementary_charge**2)
            - qpa.value_in_unit(unit.elementary_charge**2),
            sigb.value_in_unit(unit.nanometer) - siga.value_in_unit(unit.nanometer),
            epsb.value_in_unit(unit.kilojoule_per_mole)
            - epsa.value_in_unit(unit.kilojoule_per_mole),
        )


def _morph_core_bonded(hybrid, system_b, n_core):
    """Replace mapped-core bonded terms by A/B endpoint-scaled custom terms."""
    bond_a, bond_b = _force_of(hybrid, mm.HarmonicBondForce), _force_of(system_b, mm.HarmonicBondForce)
    cb = mm.CustomBondForce("((1-side)*(1-lambda_core)+side*lambda_core)*0.5*k*(r-r0)^2")
    cb.addGlobalParameter(LAMBDA_CORE, 0.0)
    for name in ("side", "r0", "k"):
        cb.addPerBondParameter(name)
    n_cb = 0
    if bond_a is not None:
        for i in range(bond_a.getNumBonds()):
            a, b, r0, k = bond_a.getBondParameters(i)
            if a < n_core and b < n_core:
                cb.addBond(a, b, [0.0, r0, k])
                bond_a.setBondParameters(i, a, b, r0, 0.0)
                n_cb += 1
    if bond_b is not None:
        for i in range(bond_b.getNumBonds()):
            a, b, r0, k = bond_b.getBondParameters(i)
            if a < n_core and b < n_core:
                cb.addBond(a, b, [1.0, r0, k]); n_cb += 1
    if n_cb:
        hybrid.addForce(cb)

    angle_a, angle_b = _force_of(hybrid, mm.HarmonicAngleForce), _force_of(system_b, mm.HarmonicAngleForce)
    ca = mm.CustomAngleForce("((1-side)*(1-lambda_core)+side*lambda_core)*0.5*k*(theta-theta0)^2")
    ca.addGlobalParameter(LAMBDA_CORE, 0.0)
    for name in ("side", "theta0", "k"):
        ca.addPerAngleParameter(name)
    n_ca = 0
    if angle_a is not None:
        for i in range(angle_a.getNumAngles()):
            a, b, c, theta0, k = angle_a.getAngleParameters(i)
            if max(a, b, c) < n_core:
                ca.addAngle(a, b, c, [0.0, theta0, k])
                angle_a.setAngleParameters(i, a, b, c, theta0, 0.0)
                n_ca += 1
    if angle_b is not None:
        for i in range(angle_b.getNumAngles()):
            a, b, c, theta0, k = angle_b.getAngleParameters(i)
            if max(a, b, c) < n_core:
                ca.addAngle(a, b, c, [1.0, theta0, k]); n_ca += 1
    if n_ca:
        hybrid.addForce(ca)

    tors_a, tors_b = _force_of(hybrid, mm.PeriodicTorsionForce), _force_of(system_b, mm.PeriodicTorsionForce)
    ct = mm.CustomTorsionForce(
        "((1-side)*(1-lambda_core)+side*lambda_core)*k*(1+cos(periodicity*theta-phase))"
    )
    ct.addGlobalParameter(LAMBDA_CORE, 0.0)
    for name in ("side", "periodicity", "phase", "k"):
        ct.addPerTorsionParameter(name)
    n_ct = 0
    if tors_a is not None:
        for i in range(tors_a.getNumTorsions()):
            a, b, c, d, per, phase, k = tors_a.getTorsionParameters(i)
            if max(a, b, c, d) < n_core:
                ct.addTorsion(a, b, c, d, [0.0, per, phase, k])
                tors_a.setTorsionParameters(i, a, b, c, d, per, phase, 0.0)
                n_ct += 1
    if tors_b is not None:
        for i in range(tors_b.getNumTorsions()):
            a, b, c, d, per, phase, k = tors_b.getTorsionParameters(i)
            if max(a, b, c, d) < n_core:
                ct.addTorsion(a, b, c, d, [1.0, per, phase, k]); n_ct += 1
    if n_ct:
        hybrid.addForce(ct)


def _validate_core_constraints(system_a, system_b, n_core):
    def values(system):
        out = {}
        for i in range(system.getNumConstraints()):
            a, b, d = system.getConstraintParameters(i)
            if a < n_core and b < n_core:
                out[tuple(sorted((int(a), int(b))))] = d.value_in_unit(unit.nanometer)
        return out
    a, b = values(system_a), values(system_b)
    if set(a) != set(b) or any(abs(a[p] - b[p]) > 1e-8 for p in set(a) & set(b)):
        raise ValueError("mapped core changes constraints; constrained core transformations are unsupported")


def build_hybrid_system(system_A, system_B, n_core, return_regions=False):
    """Merge A and B into a hybrid System. Returns the System (and, optionally,
    the (unique_A, unique_B) hybrid atom-index lists)."""
    nA = system_A.getNumParticles()
    nB = system_B.getNumParticles()
    n_uniqueB = nB - n_core
    unique_A = list(range(n_core, nA))
    unique_B = list(range(nA, nA + n_uniqueB))

    # B atom index -> hybrid index
    def mapB(i):
        return i if i < n_core else nA + (i - n_core)

    hybrid = copy.deepcopy(system_A)              # env+core+uniqueA with all A forces
    for j in range(n_uniqueB):                    # append unique-B particles
        hybrid.addParticle(system_B.getParticleMass(n_core + j))

    nbH = _force_of(hybrid, mm.NonbondedForce)
    nbB = _force_of(system_B, mm.NonbondedForce)
    if nbH is None or nbB is None:
        raise ValueError("both endpoint systems need a NonbondedForce")
    _validate_core_constraints(system_A, system_B, n_core)
    _morph_core_nonbonded(nbH, nbB, n_core)
    _morph_core_bonded(hybrid, system_B, n_core)
    # unique-B nonbonded particle params
    for i in range(n_core, nB):
        q, sig, eps = nbB.getParticleParameters(i)
        nbH.addParticle(q, sig, eps)
    # exceptions in B that involve a unique-B atom
    for k in range(nbB.getNumExceptions()):
        p1, p2, qp, sig, eps = nbB.getExceptionParameters(k)
        if p1 >= n_core or p2 >= n_core:
            nbH.addException(mapB(p1), mapB(p2), qp, sig, eps)
    # unique-A <-> unique-B never interact (alternate realities)
    for a in unique_A:
        for b in unique_B:
            nbH.addException(a, b, 0.0, 0.3, 0.0, replace=True)

    # bonded terms in B that involve a unique-B atom (core-only terms already in A)
    bondB = _force_of(system_B, mm.HarmonicBondForce)
    if bondB is not None:
        bondH = _force_of(hybrid, mm.HarmonicBondForce)
        for k in range(bondB.getNumBonds()):
            a, b, length, kk = bondB.getBondParameters(k)
            if a >= n_core or b >= n_core:
                bondH.addBond(mapB(a), mapB(b), length, kk)
    angB = _force_of(system_B, mm.HarmonicAngleForce)
    if angB is not None:
        angH = _force_of(hybrid, mm.HarmonicAngleForce)
        for k in range(angB.getNumAngles()):
            a, b, c, ang, kk = angB.getAngleParameters(k)
            if a >= n_core or b >= n_core or c >= n_core:
                angH.addAngle(mapB(a), mapB(b), mapB(c), ang, kk)
    torB = _force_of(system_B, mm.PeriodicTorsionForce)
    if torB is not None:
        torH = _force_of(hybrid, mm.PeriodicTorsionForce)
        for k in range(torB.getNumTorsions()):
            a, b, c, d, per, phase, kk = torB.getTorsionParameters(k)
            if a >= n_core or b >= n_core or c >= n_core or d >= n_core:
                torH.addTorsion(mapB(a), mapB(b), mapB(c), mapB(d), per, phase, kk)

    # constraints in B that involve a unique-B atom (e.g. an O-H whose bond is a constraint, not
    # a force term) — without these the unique-B hydrogen is unbonded and flies off in dynamics
    for c in range(system_B.getNumConstraints()):
        p1, p2, dist = system_B.getConstraintParameters(c)
        if p1 >= n_core or p2 >= n_core:
            hybrid.addConstraint(mapB(p1), mapB(p2), dist)

    if return_regions:
        return hybrid, unique_A, unique_B
    return hybrid


def dummy_bonded_diagnostics(system, unique_A, unique_B):
    """Count nonseparable dummy-to-core bonded terms in a hybrid topology.

    Keeping these terms is the conventional Perses/OpenFE construction, but a
    lambda-independent dummy energy is not proof that its partition function
    cancels between solvent and complex.  The returned report makes that risk an
    explicit preparation artifact so difficult edges can be routed through an
    intermediate or a future separable-dummy treatment.
    """
    regions = {"A": set(map(int, unique_A)), "B": set(map(int, unique_B))}
    report = {side: {"bonds": 0, "angles": 0, "torsions": 0, "constraints": 0}
              for side in regions}

    def crossing(indices, unique):
        atoms = set(map(int, indices))
        return bool(atoms & unique) and bool(atoms - unique)

    for i in range(system.getNumForces()):
        force = system.getForce(i)
        if isinstance(force, mm.HarmonicBondForce):
            terms = [force.getBondParameters(k)[:2] for k in range(force.getNumBonds())]
            key = "bonds"
        elif isinstance(force, mm.HarmonicAngleForce):
            terms = [force.getAngleParameters(k)[:3] for k in range(force.getNumAngles())]
            key = "angles"
        elif isinstance(force, mm.PeriodicTorsionForce):
            terms = [force.getTorsionParameters(k)[:4] for k in range(force.getNumTorsions())]
            key = "torsions"
        else:
            continue
        for side, unique in regions.items():
            report[side][key] += sum(crossing(term, unique) for term in terms)
    constraints = [system.getConstraintParameters(k)[:2]
                   for k in range(system.getNumConstraints())]
    for side, unique in regions.items():
        report[side]["constraints"] = sum(crossing(term, unique) for term in constraints)
        report[side]["total"] = sum(report[side].values())
    report["nonseparable_dummy_risk"] = bool(report["A"]["total"] or report["B"]["total"])
    return report

"""REST2 scaling of a solute region (Wang, Friesner, Berne 2011).

"Heats" a designated solute region by scaling only the solute's force-field terms,
so the whole system stays at one temperature. The effective-temperature factor is
``rest_scale = T0/T_m in (0,1]`` (1 = real temperature, smaller = hotter solute).
ACT uses it without replica exchange: one walker hops along a ladder of ``rest_scale``
values by simulated tempering (``ee_walk(rest_ladder=...)``) and only the frames at
``rest_scale = 1`` enter the free energy.

Scaling (so the cross terms come out right through the combining rules):
  * solute charge   x sqrt(rest_scale)   -> solute-solute q.q scales by rest_scale,
                                            solute-solvent by sqrt(rest_scale)
  * solute epsilon  x rest_scale         -> solute-solute LJ scales by rest_scale,
                                            solute-solvent by sqrt(rest_scale)
  * solute torsions x rest_scale         -> melts rotamer barriers (the point of REST)

**Performance:** the nonbonded scaling rides ``NonbondedForce`` parameter offsets,
so it reuses the exact-PME kernel with **no extra force and no rebuild** — REST is
essentially free per step (unlike soft-core sterics). Only a small
``CustomTorsionForce`` is added for the (few) solute torsions. Everything is driven
by global parameters, so a change of ``rest_scale`` is a ``setParameter``.

This scales the solute against itself and the environment; combining it with the
alchemical lambda on the *same* atoms needs multiplicative charge handling and is
noted in the docstring of :func:`create_rest_system`.
"""
from __future__ import annotations

import copy
import math

import openmm as mm
from openmm import unit

REST_CHARGE = "rest_charge_scale"   # = sqrt(rest_scale)
REST_EPS = "rest_eps_scale"         # = rest_scale
REST_BONDED = "rest_bonded_scale"   # = rest_scale (torsions + solute-solute 1-4)


def _find(system, cls):
    for f in (system.getForce(i) for i in range(system.getNumForces())):
        if isinstance(f, cls):
            return f
    return None


def _temper_torsion(a, b, c, d, solute, include_boundary=True):
    atoms = {int(a), int(b), int(c), int(d)}
    if atoms <= solute:
        return True
    # Side-chain selections commonly exclude backbone N/CA.  χ1 nevertheless
    # controls the selected side chain, so include a boundary torsion when its
    # central bond reaches the solute and at least two torsion atoms are selected.
    return bool(include_boundary and len(atoms & solute) >= 2
                and (int(b) in solute or int(c) in solute))


def create_rest_system(system, solute_atoms, scale_torsions=True, in_place=False,
                       include_boundary_torsions=True):
    """Add REST2 scaling of ``solute_atoms`` to a System.

    Adds globals ``rest_charge_scale``, ``rest_eps_scale``, ``rest_bonded_scale``
    (all default 1.0 -> unscaled). Use :class:`RESTState` to set them from a single
    ``rest_scale``.

    Note: do not also apply the alchemical factory's charge offset to the same
    atoms; the two would need a multiplicative (not additive) combination. Keep the
    REST solute and the alchemical region disjoint for now, or drive both through a
    single custom expression (future work).
    """
    system = system if in_place else copy.deepcopy(system)
    solute = set(int(a) for a in solute_atoms)
    nb = _find(system, mm.NonbondedForce)
    # Refuse a second build on the same System. A repeat call does not raise on its own: it
    # appends duplicate global parameters with the same names, which makes
    # `context.setParameter("rest_charge_scale", ...)` ambiguous, and it reads the already
    # zeroed base parameters so the second pass adds offsets of zero -- i.e. the solute's
    # charges and epsilons are lost outright. The current ACT path happens to deserialise a
    # fresh System per walker start, so this never fires today; it is one refactor away from
    # firing silently.
    existing = {nb.getGlobalParameterName(i) for i in range(nb.getNumGlobalParameters())}
    already = existing & {REST_CHARGE, REST_EPS, REST_BONDED}
    if already:
        raise ValueError(
            f"create_rest_system has already been applied to this System (found "
            f"{sorted(already)}). It is not idempotent: a second pass would duplicate the "
            f"global parameters and zero the solute's nonbonded parameters. Build from a "
            f"fresh System, or pass in_place=False.")
    nb.addGlobalParameter(REST_CHARGE, 1.0)
    nb.addGlobalParameter(REST_EPS, 1.0)
    nb.addGlobalParameter(REST_BONDED, 1.0)

    for i in solute:
        q, sig, eps = nb.getParticleParameters(i)
        qv = q.value_in_unit(unit.elementary_charge)
        ev = eps.value_in_unit(unit.kilojoule_per_mole)
        nb.setParticleParameters(i, 0.0, sig, 0.0)            # base 0; re-add scaled
        if qv != 0.0:
            nb.addParticleParameterOffset(REST_CHARGE, i, qv, 0.0, 0.0)
        if ev != 0.0:
            nb.addParticleParameterOffset(REST_EPS, i, 0.0, 0.0, ev)

    # 1-4 exceptions scale by rest^(n/2), n = #solute atoms in the pair (the exact REST
    # rule). Both atoms hot (n=2) -> rest, driven by REST_BONDED. Boundary pair (n=1,
    # one atom hot) -> sqrt(rest), driven by REST_CHARGE (= sqrt(rest)). Dropping the
    # boundary pairs (the old behaviour) leaves the solute-environment 1-4 contacts
    # unscaled, which under-heats the solute edge.
    for k in range(nb.getNumExceptions()):
        p1, p2, qp, sig, eps = nb.getExceptionParameters(k)
        n_rest = (p1 in solute) + (p2 in solute)
        if n_rest == 0:
            continue
        qpv = qp.value_in_unit(unit.elementary_charge ** 2)
        ev = eps.value_in_unit(unit.kilojoule_per_mole)
        if qpv == 0.0 and ev == 0.0:        # pure exclusion -> leave untouched
            continue
        driver = REST_BONDED if n_rest == 2 else REST_CHARGE   # rest vs sqrt(rest)
        nb.setExceptionParameters(k, p1, p2, 0.0, sig, 0.0)
        # ONE offset carrying BOTH the chargeProd and the epsilon scale, not two offsets with
        # the same parameter name.
        #
        # OpenMM keeps one offset per (global parameter, exception) pair. Two calls naming the
        # same driver for the same exception do not raise and do not accumulate -- the second
        # supersedes the first -- and because the base chargeProd was zeroed on the line
        # above, the 1-4 electrostatics of that exception is then gone at EVERY rest_scale,
        # rest=1 included. Measured on a two-particle system with chargeProd -0.045 e^2 and
        # epsilon 0.2 kJ/mol at 0.4504 nm: reference -13.944966 kJ/mol, two offsets
        # -0.063759 (only the LJ survives), one merged offset -13.944966 (exact). On a real
        # amber14SB protein with a 47-atom side-chain selection the error at rest=1 was
        # +95.98 kJ/mol over 138 touched exceptions.
        #
        # It biases the estimate rather than only the sampling, because the physical rung is
        # the rung the free energy is taken from, and it is geometry-dependent, so it does not
        # cancel between endpoints: it shifts the rotamer populations of exactly the side
        # chains a REST region is selected to control.
        if qpv != 0.0 or ev != 0.0:
            nb.addExceptionParameterOffset(driver, k, qpv, 0.0, ev)

    if scale_torsions:
        ptf = _find(system, mm.PeriodicTorsionForce)
        if ptf is not None:
            custom = mm.CustomTorsionForce(
                "rest_bonded_scale*k*(1 + cos(periodicity*theta - phase))")
            custom.addGlobalParameter(REST_BONDED, 1.0)
            custom.addPerTorsionParameter("periodicity")
            custom.addPerTorsionParameter("phase")
            custom.addPerTorsionParameter("k")
            moved = 0
            for t in range(ptf.getNumTorsions()):
                a, b, c, d, per, phase, kk = ptf.getTorsionParameters(t)
                if _temper_torsion(a, b, c, d, solute, include_boundary_torsions):
                    # disable in the built-in force, re-add scaled in the custom one
                    ptf.setTorsionParameters(t, a, b, c, d, per, phase, 0.0)
                    custom.addTorsion(a, b, c, d,
                                      [per, phase.value_in_unit(unit.radian),
                                       kk.value_in_unit(unit.kilojoule_per_mole)])
                    moved += 1
            if moved:
                system.addForce(custom)
    return system


class RESTState:
    """One REST rung: a ``rest_scale`` mapped to the three global parameters."""

    def __init__(self, rest_scale: float):
        self.rest_scale = float(rest_scale)

    def apply_to(self, context) -> None:
        if not (0.0 < self.rest_scale <= 1.0):
            raise ValueError(f"rest_scale must be in (0, 1], got {self.rest_scale}")
        context.setParameter(REST_CHARGE, math.sqrt(self.rest_scale))
        context.setParameter(REST_EPS, self.rest_scale)
        context.setParameter(REST_BONDED, self.rest_scale)


def rest_temperature_ladder(t_min=298.15, t_max=600.0, n=6):
    """Geometric effective-temperature ladder -> rest_scale = t_min / T_m, with the
    real temperature (rest_scale=1) first."""
    if n < 1:
        raise ValueError(f"rest_temperature_ladder needs n>=1, got {n}")
    if n == 1:
        return [RESTState(1.0)]          # single rung is the physical temperature
    ts = [t_min * (t_max / t_min) ** (i / (n - 1)) for i in range(n)]
    return [RESTState(t_min / T) for T in ts]

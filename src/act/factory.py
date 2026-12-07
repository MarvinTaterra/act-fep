"""Alchemical force-splitting factories.

Three builders, all driven entirely by global parameters on a persistent Context
(changing lambda is a `setParameter`, never a rebuild):

* :func:`create_alchemical_system` — absolute decoupling or annihilation of one
  region. Exact-PME charge offsets plus Beutler soft-core sterics.
* :func:`create_relative_alchemical_system` — **relative / hybrid** A<->B. Two
  regions: unique-A decouples as lambda 0->1, unique-B couples. Used for RBFE
  between congeneric ligands.
* :func:`create_morph_system` — linear A->B interpolation of the charge and
  Lennard-Jones parameters of atoms that exist at both endpoints (the mapped core).

The first two share one per-region helper, so the relative builder is the absolute
builder applied twice with linked lambdas plus unique-A/unique-B exclusions.

References: Beutler et al. Chem. Phys. Lett. 222, 529 (1994); openmmtools
``AbsoluteAlchemicalFactory`` (choderalab/openmmtools); perses
``HybridTopologyFactory`` (choderalab/perses).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import openmm as mm
from openmm import unit

# --- Absolute global parameter names ---
LAMBDA_STERICS = "lambda_sterics"
LAMBDA_ELECTROSTATICS = "lambda_electrostatics"

# --- Relative global parameter names ---
LAMBDA_CORE = "lambda_core"
LAMBDA_A_STERICS = "lambdaA_sterics"
LAMBDA_A_ELECTROSTATICS = "lambdaA_electrostatics"
LAMBDA_B_STERICS = "lambdaB_sterics"
LAMBDA_B_ELECTROSTATICS = "lambdaB_electrostatics"

_SIGMA_FLOOR = 0.06  # nm; guards (sigma/reff) for epsilon==0 particles


def _offset_value(value, target_unit):
    """OpenMM versions expose parameter-offset scales as either float or Quantity."""
    return value.value_in_unit(target_unit) if hasattr(value, "value_in_unit") else float(value)


def _sterics_expr(lam: str) -> str:
    """Beutler soft-core sterics, annihilation form, scaled by global `lam`.
    reff -> r as lam -> 1, so it reduces to exact Lennard-Jones at full coupling."""
    return (
        f"{lam}*4.0*epsilon*x*(x-1.0);"
        "x=(sigma/reff)^6;"
        f"reff=sigma*(softcore_alpha*(1.0-{lam})^softcore_b+(r/sigma)^softcore_c)^(1.0/softcore_c);"
        "epsilon=sqrt(epsilon1*epsilon2);"
        "sigma=0.5*(sigma1+sigma2);"
    )


@dataclass
class AlchemicalRegion:
    alchemical_atoms: list[int]
    mode: str = "annihilate"
    softcore_alpha: float = 0.5
    name: str = "ligand"

    def __post_init__(self):
        self.alchemical_atoms = sorted(set(int(a) for a in self.alchemical_atoms))
        if self.mode not in ("annihilate", "decouple"):
            raise ValueError(f"unknown mode {self.mode!r}")


@dataclass
class RelativeAlchemicalRegion:
    """Hybrid-topology region: A<->B single-topology transformation.

    ``unique_A`` are atoms present only in state A (real at lambda=0, dummy at
    lambda=1); ``unique_B`` only in state B (dummy at lambda=0, real at lambda=1).
    Shared "core" atoms are everything else and are left unchanged here (their
    parameters are interpolated separately, by :func:`create_morph_system`).
    unique-A and unique-B never interact.
    """

    unique_A: list[int]
    unique_B: list[int]
    softcore_alpha: float = 0.5
    name: str = "A->B"

    def __post_init__(self):
        self.unique_A = sorted(set(int(a) for a in self.unique_A))
        self.unique_B = sorted(set(int(a) for a in self.unique_B))
        if set(self.unique_A) & set(self.unique_B):
            raise ValueError("unique_A and unique_B must be disjoint")


@dataclass
class AlchemicalSystem:
    system: mm.System
    region: object
    global_parameters: dict = field(default_factory=dict)
    nonbonded_index: int = -1
    sterics_force_indices: list = field(default_factory=list)


def _find_nonbonded(system: mm.System):
    for i in range(system.getNumForces()):
        f = system.getForce(i)
        if isinstance(f, mm.NonbondedForce):
            return i, f
    raise ValueError("system has no NonbondedForce")


def _mirror_nonbonded_method(nb, cnb):
    method = nb.getNonbondedMethod()
    NB, CNB = mm.NonbondedForce, mm.CustomNonbondedForce
    if method in (NB.PME, NB.LJPME, NB.CutoffPeriodic, NB.Ewald):
        cnb.setNonbondedMethod(CNB.CutoffPeriodic)
        cnb.setCutoffDistance(nb.getCutoffDistance())
        if nb.getUseSwitchingFunction():
            cnb.setUseSwitchingFunction(True)
            cnb.setSwitchingDistance(nb.getSwitchingDistance())
    elif method == NB.CutoffNonPeriodic:
        cnb.setNonbondedMethod(CNB.CutoffNonPeriodic)
        cnb.setCutoffDistance(nb.getCutoffDistance())
    else:
        cnb.setNonbondedMethod(CNB.NoCutoff)


def _ensure_global(force, name, default=1.0):
    for i in range(force.getNumGlobalParameters()):
        if force.getGlobalParameterName(i) == name:
            return
    force.addGlobalParameter(name, default)


def _setup_region(system, nb, atoms, lam_st, lam_el, partners, softcore_alpha,
                  preserve_intra=False):
    """Carve one region out for soft-core decoupling, keyed to (lam_st, lam_el).

    * main NB: region atoms get base charge 0, base epsilon 0; charge re-added via
      offset keyed to ``lam_el`` (exact PME). Region exceptions zeroed + offset.
    * a soft-core CustomNonbondedForce over {atoms} x {partners}, scaled by ``lam_st``.
    Returns the index of the added sterics force.
    """
    alch = set(atoms)
    cnb = mm.CustomNonbondedForce(_sterics_expr(lam_st))
    cnb.addGlobalParameter(lam_st, 1.0)
    cnb.addGlobalParameter("softcore_alpha", softcore_alpha)
    cnb.addGlobalParameter("softcore_b", 1.0)
    cnb.addGlobalParameter("softcore_c", 6.0)
    cnb.addPerParticleParameter("sigma")
    cnb.addPerParticleParameter("epsilon")
    cnb.addEnergyParameterDerivative(lam_st)
    _mirror_nonbonded_method(nb, cnb)
    cnb.setUseLongRangeCorrection(False)

    _ensure_global(nb, lam_el, 1.0)
    _ensure_global(nb, lam_st, 1.0)

    original = {}
    for i in range(system.getNumParticles()):
        charge, sigma, epsilon = nb.getParticleParameters(i)
        sig_nm = sigma.value_in_unit(unit.nanometer)
        eps_kj = epsilon.value_in_unit(unit.kilojoule_per_mole)
        q_e = charge.value_in_unit(unit.elementary_charge)
        # Floor sigma only for zero-epsilon atoms (where it just guards the soft-core
        # reff against a 0/0); a real LJ atom keeps its true sigma even if < floor.
        sig_sc = sig_nm if eps_kj != 0.0 else max(sig_nm, _SIGMA_FLOOR)
        original[i] = (q_e, sig_sc, eps_kj)
        cnb.addParticle([sig_sc, eps_kj])
        if i in alch:
            q = q_e
            nb.setParticleParameters(i, 0.0, sigma, 0.0)
            if q != 0.0:
                nb.addParticleParameterOffset(lam_el, i, q, 0.0, 0.0)

    exception_pairs = set()
    exception_restore = []
    for k in range(nb.getNumExceptions()):
        p1, p2, qprod, sig, eps = nb.getExceptionParameters(k)
        exception_pairs.add(tuple(sorted((int(p1), int(p2)))))
        cnb.addExclusion(p1, p2)
        if p1 in alch or p2 in alch:
            qp = qprod.value_in_unit(unit.elementary_charge ** 2)
            ep = eps.value_in_unit(unit.kilojoule_per_mole)
            nb.setExceptionParameters(k, p1, p2, 0.0, sig, 0.0)
            if qp != 0.0:
                nb.addExceptionParameterOffset(lam_el, k, qp, 0.0, 0.0)
            if ep != 0.0:
                nb.addExceptionParameterOffset(lam_st, k, 0.0, 0.0, ep)
            if preserve_intra and p1 in alch and p2 in alch:
                exception_restore.append((int(p1), int(p2), qp,
                                          sig.value_in_unit(unit.nanometer), ep))

    cnb.addInteractionGroup(alch, set(partners))
    cnb_index = system.addForce(cnb)

    if preserve_intra and len(alch) > 1:
        # The main PME and soft-core forces are exact at the coupled endpoint.  These
        # pair corrections restore the ligand's internal Coulomb/LJ interactions as
        # it is decoupled from the environment, avoiding an annihilated internal
        # partition function while leaving lambda=1 bit-for-bit unchanged.
        regular = mm.CustomBondForce(
            f"ONE*qprod*(1-{lam_el}^2)/r + 4*epsilon*(x*(x-1)-{lam_st}*xs*(xs-1));"
            "x=(sigma/r)^6; xs=(sigma/reff)^6;"
            f"reff=sigma*(softcore_alpha*(1-{lam_st})^softcore_b+(r/sigma)^softcore_c)^(1/softcore_c)"
        )
        regular.addGlobalParameter(lam_el, 1.0)
        regular.addGlobalParameter(lam_st, 1.0)
        regular.addGlobalParameter("ONE", 138.935456)
        regular.addGlobalParameter("softcore_alpha", softcore_alpha)
        regular.addGlobalParameter("softcore_b", 1.0)
        regular.addGlobalParameter("softcore_c", 6.0)
        for name in ("qprod", "sigma", "epsilon"):
            regular.addPerBondParameter(name)
        atoms_sorted = sorted(alch)
        for ia, p1 in enumerate(atoms_sorted):
            q1v, sig1, eps1 = original[p1]
            for p2 in atoms_sorted[ia + 1:]:
                if (p1, p2) in exception_pairs:
                    continue
                q2v, sig2, eps2 = original[p2]
                sig = 0.5 * (sig1 + sig2)
                eps = (eps1 * eps2) ** 0.5
                regular.addBond(p1, p2, [q1v * q2v, sig, eps])
        if regular.getNumBonds():
            system.addForce(regular)

        exc = mm.CustomBondForce(
            f"ONE*qprod*(1-{lam_el})/r + (1-{lam_st})*4*epsilon*x*(x-1);x=(sigma/r)^6"
        )
        exc.addGlobalParameter(lam_el, 1.0); exc.addGlobalParameter(lam_st, 1.0)
        exc.addGlobalParameter("ONE", 138.935456)
        for name in ("qprod", "sigma", "epsilon"):
            exc.addPerBondParameter(name)
        for p1, p2, qp, sig, ep in exception_restore:
            exc.addBond(p1, p2, [qp, sig if ep != 0 else _SIGMA_FLOOR, ep])
        if exc.getNumBonds():
            system.addForce(exc)
    return cnb_index


def add_coalchemical_counterion(alch_system, positions, reference_system=None, morph=None,
                                unique_A=(), unique_B=(), counterion_index=None):
    """Transform an existing bulk ion so total charge is zero along the RBFE path.

    Inserting a bare ion coordinate into an already constrained water box is unsafe and
    can omit it from pre-existing interaction groups.  The caller must therefore provide
    the index of an ion already present in the prepared topology.  All alchemical charge
    coefficients and the complete base charge are cancelled on that ion.  Charged-A
    and charged-B orientations therefore use the same neutral PME ensemble.
    """
    if counterion_index is None:
        raise ValueError("counterion_index is required; prepare/select a real bulk ion in the topology")
    ion = int(counterion_index)
    _, nb = _find_nonbonded(alch_system)
    if not 0 <= ion < alch_system.getNumParticles():
        raise IndexError(f"counterion_index {ion} outside system with {alch_system.getNumParticles()} particles")
    names = (LAMBDA_CORE, LAMBDA_A_ELECTROSTATICS, LAMBDA_B_ELECTROSTATICS)
    coeff = {name: 0.0 for name in names}
    for k in range(nb.getNumParticleParameterOffsets()):
        name, idx, dq, _, _ = nb.getParticleParameterOffset(k)
        if name in coeff:
            if int(idx) == ion:
                raise ValueError(
                    f"counterion {ion} already carries a {name} charge offset; "
                    "co-alchemical neutralization is not idempotent")
            coeff[name] += _offset_value(dq, unit.elementary_charge)
    base_total = sum(
        nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        for i in range(nb.getNumParticles()))
    q, sig, eps = nb.getParticleParameters(ion)
    nb.setParticleParameters(
        ion, q.value_in_unit(unit.elementary_charge) - base_total, sig, eps)
    for name, value in coeff.items():
        if abs(value) > 1e-12:
            nb.addParticleParameterOffset(name, ion, -value, 0.0, 0.0)
    return ion, positions


def create_alchemical_system(reference_system, region: AlchemicalRegion, in_place=False):
    """Absolute decoupling or annihilation of ``region``. Globals lambda_sterics/electrostatics,
    both default 1.0 (fully coupled)."""
    system = reference_system if in_place else copy.deepcopy(reference_system)
    nb_index, nb = _find_nonbonded(system)
    all_atoms = set(range(system.getNumParticles()))
    idx = _setup_region(system, nb, region.alchemical_atoms,
                        LAMBDA_STERICS, LAMBDA_ELECTROSTATICS,
                        all_atoms, region.softcore_alpha,
                        preserve_intra=(region.mode == "decouple"))
    return AlchemicalSystem(
        system=system, region=region,
        global_parameters={LAMBDA_STERICS: 1.0, LAMBDA_ELECTROSTATICS: 1.0},
        nonbonded_index=nb_index, sterics_force_indices=[idx],
    )


def create_morph_system(reference_system, morph: dict, lambda_core=LAMBDA_CORE,
                        in_place=False, exception_morph=None):
    """Pure parameter morph A->B on a *fixed* topology (no atoms added/removed).

    ``morph`` maps atom index -> target (charge_e, sigma_nm, epsilon_kJ). The
    current parameters are state A; a global ``lambda_core`` (0=A, 1=B) linearly
    interpolates charge, sigma and epsilon through ``NonbondedForce`` offsets, so
    this reuses the exact-PME kernel with **no extra force** and is exact at both
    endpoints. Suitable for charge/identity mutations of a shared core (e.g. a
    protonation change or a topology-preserving residue mutation).

    Linear sigma/epsilon interpolation is stable for atoms that stay bonded
    (the core never overlaps); it is *not* a substitute for soft-core when atoms
    appear or vanish — use the relative factory's unique-A/unique-B regions there.
    """
    system = reference_system if in_place else copy.deepcopy(reference_system)
    nb_index, nb = _find_nonbonded(system)
    _ensure_global(nb, lambda_core, 0.0)
    existing_particles = {}
    for k in range(nb.getNumParticleParameterOffsets()):
        name, idx, dq, ds, de = nb.getParticleParameterOffset(k)
        if name == lambda_core:
            existing_particles[int(idx)] = (
                _offset_value(dq, unit.elementary_charge),
                _offset_value(ds, unit.nanometer),
                _offset_value(de, unit.kilojoule_per_mole),
            )
    for i, target in morph.items():
        i = int(i)
        qB, sigB, epsB = target
        qA, sigA, epsA = nb.getParticleParameters(i)
        if i in existing_particles:
            dq, ds, de = existing_particles[i]
            got = (qA.value_in_unit(unit.elementary_charge) + dq,
                   sigA.value_in_unit(unit.nanometer) + ds,
                   epsA.value_in_unit(unit.kilojoule_per_mole) + de)
            if max(abs(got[0] - qB), abs(got[1] - sigB), abs(got[2] - epsB)) > 1e-7:
                raise ValueError(f"existing {lambda_core} offset for particle {i} has endpoint "
                                 f"{got}, requested {target}")
            continue
        nb.addParticleParameterOffset(
            lambda_core, i,
            qB - qA.value_in_unit(unit.elementary_charge),
            sigB - sigA.value_in_unit(unit.nanometer),
            epsB - epsA.value_in_unit(unit.kilojoule_per_mole),
        )
    if exception_morph:
        existing_exceptions = set()
        for k in range(nb.getNumExceptionParameterOffsets()):
            name, idx, *_ = nb.getExceptionParameterOffset(k)
            if name == lambda_core:
                existing_exceptions.add(int(idx))
        for idx, target in exception_morph.items():
            idx = int(idx)
            if idx in existing_exceptions:
                continue
            qB, sigB, epsB = target
            p1, p2, qA, sigA, epsA = nb.getExceptionParameters(idx)
            nb.addExceptionParameterOffset(
                lambda_core, idx,
                qB - qA.value_in_unit(unit.elementary_charge**2),
                sigB - sigA.value_in_unit(unit.nanometer),
                epsB - epsA.value_in_unit(unit.kilojoule_per_mole),
            )
    return AlchemicalSystem(
        system=system, region=None,
        global_parameters={lambda_core: 0.0},
        nonbonded_index=nb_index, sterics_force_indices=[],
    )


def create_relative_alchemical_system(reference_system, region: RelativeAlchemicalRegion,
                                      in_place=False):
    """Relative / hybrid A<->B transformation.

    Globals: lambdaA_sterics/electrostatics (region A, full at endpoint A),
    lambdaB_sterics/electrostatics (region B, full at endpoint B).
    :class:`act.unified_ee.RelativeEEFep` maps a master lambda onto the four.
    """
    system = reference_system if in_place else copy.deepcopy(reference_system)
    nb_index, nb = _find_nonbonded(system)
    A, B = set(region.unique_A), set(region.unique_B)
    all_atoms = set(range(system.getNumParticles()))

    # unique-A and unique-B are alternate realities: they must never interact.
    for a in region.unique_A:
        for b in region.unique_B:
            nb.addException(a, b, 0.0, 0.3, 0.0, replace=True)

    # region A interacts with everything except B; region B with everything except A.
    idx_A = _setup_region(system, nb, region.unique_A,
                          LAMBDA_A_STERICS, LAMBDA_A_ELECTROSTATICS,
                          all_atoms - B, region.softcore_alpha)
    idx_B = _setup_region(system, nb, region.unique_B,
                          LAMBDA_B_STERICS, LAMBDA_B_ELECTROSTATICS,
                          all_atoms - A, region.softcore_alpha)

    return AlchemicalSystem(
        system=system, region=region,
        global_parameters={
            LAMBDA_A_STERICS: 1.0, LAMBDA_A_ELECTROSTATICS: 1.0,
            LAMBDA_B_STERICS: 1.0, LAMBDA_B_ELECTROSTATICS: 1.0,
        },
        nonbonded_index=nb_index, sterics_force_indices=[idx_A, idx_B],
    )

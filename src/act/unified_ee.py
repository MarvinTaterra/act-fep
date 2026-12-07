"""The ACT sampler: an expanded-ensemble walk over λ under an OPES bias on a tempering coordinate.

A walker random-walks the alchemical coordinate λ (expanded ensemble, SAMS λ-weights) while a
shared OPES-γ bias tempers the slow internal mode; the physical ΔG is a weighted adjacent-BAR over
λ. `run_unified_ee` runs the stages in order: a pilot that places the λ states, an adaptation walk
that learns the bias and the λ-weights, and production with both frozen. `ee_walk` is one walk.
Built in:

  * **thermodynamic-length spacing** (`pilot_grid`, tl=True) — places the K λ-windows at equal
    ∫√Var(∂u/∂λ) dλ instead of uniformly, so windows auto-densify where ∂F/∂λ is steep (the LJ
    decoupling endpoint). Attacks the endpoint *bias* and the overlap *variance* at once.
  * **transient discard** — with frozen production (the default) no frame of the adaptation walk
    enters the estimate, and the first tenth of every production trajectory is dropped as well.
  * **SAMS-weight comparison** — the result carries both the reweighted-BAR ΔG and the endpoint
    span of the SAMS weights (`dG_sams`, `consistency_kJ`). With adaptive production the weights
    converge to βF, and a gap between the two flags an unconverged bias. With frozen production
    they come from the short adaptation walk only, so the span records that walk and is not an
    estimate.

The `fep` object must expose set_lambda(ctx, λ), u_physical(ctx, λ, kT), delta_h(ctx),
set_bias_table(ctx, V), s_grid, n_grid (as AlchemEEFep and RelativeEEFep do).
"""
from __future__ import annotations

import collections

import numpy as np
import openmm as mm
from openmm import unit
from scipy.special import logsumexp, expit
from scipy.optimize import brentq

from .diagnostics import discrete_state_diagnostics, statistical_inefficiency
from .opes_expanded import OPESExpandedBias, auto_ladder
from .poseabort import PoseLostAbort
from .factory import (create_alchemical_system, AlchemicalRegion,
                      LAMBDA_STERICS, LAMBDA_ELECTROSTATICS, LAMBDA_CORE,
                      LAMBDA_A_STERICS, LAMBDA_A_ELECTROSTATICS,
                      LAMBDA_B_STERICS, LAMBDA_B_ELECTROSTATICS)

KB = 0.0083144621


def _context_box(ctx, state=None):
    """Periodic box vectors, or ``None`` for lightweight/mock nonperiodic contexts."""
    state = ctx.getState() if state is None else state
    getter = getattr(state, "getPeriodicBoxVectors", None)
    return getter() if getter is not None else None


def _restore_box(ctx, box):
    setter = getattr(ctx, "setPeriodicBoxVectors", None)
    if box is not None and setter is not None:
        setter(*box)


def _box_nm(ctx):
    """Box vectors of the context as a (3, 3) array in nm, or ``None`` for lightweight/mock
    contexts without box vectors. A real nonperiodic context still reports OpenMM's default box."""
    box = _context_box(ctx)
    return (None if box is None else np.asarray(
        [v.value_in_unit(unit.nanometer) for v in box], float))


class EssSummary(tuple):
    """``(min, max)`` fractional ESS, carrying the full per-state vector alongside.

    The extremes alone say that the ESS collapsed somewhere, not where.  Subclassing ``tuple``
    keeps ``min_ess, max_ess = ess`` unpacking and ``tuple(float(e) for e in ess)`` round-trips
    working, while ``.per_state`` holds the whole profile (length ``K``, ``nan`` for a state
    with no samples).
    """

    def __new__(cls, per_state):
        values = [float(v) for v in per_state]
        finite = [v for v in values if np.isfinite(v)]
        obj = super().__new__(cls, (min(finite), max(finite)) if finite else (0.0, 0.0))
        obj.per_state = tuple(values)
        return obj

    @property
    def min_finite(self):
        finite = [v for v in self.per_state if np.isfinite(v)]
        return min(finite) if finite else 0.0

    @property
    def argmin_state(self):
        """Which λ state carries the worst reweighting — the actionable part."""
        finite = [(v, k) for k, v in enumerate(self.per_state) if np.isfinite(v)]
        return min(finite)[1] if finite else None


def _ess_per_state(ess, K):
    """Per-state ESS vector from either an :class:`EssSummary` or a legacy 2-tuple."""
    per_state = getattr(ess, "per_state", None)
    if per_state is not None:
        return [float(v) for v in per_state]
    return [float("nan")] * int(K)


def _flood_molecule(system, seed):
    """Full bonded molecule(s) containing `seed` — flood through HarmonicBondForce bonds *and*
    constraints (H–X bonds are constrained, not in the bond force). Lets the relative fep recover the
    whole ligand (all ring atoms + H) from just the changing/unique atoms, so ring detection sees a
    complete graph. Water/protein aren't bonded to the ligand, so they're never reached."""
    adj = collections.defaultdict(set)
    bf = next((f for f in (system.getForce(i) for i in range(system.getNumForces()))
               if isinstance(f, mm.HarmonicBondForce)), None)
    if bf is not None:
        for i in range(bf.getNumBonds()):
            a, b, _, _ = bf.getBondParameters(i); adj[a].add(b); adj[b].add(a)
    for i in range(system.getNumConstraints()):
        a, b, _ = system.getConstraintParameters(i); adj[a].add(b); adj[b].add(a)
    seen, stack = set(int(s) for s in seed), [int(s) for s in seed]
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if w not in seen:
                seen.add(w); stack.append(w)
    return seen


def _ring_bonds(system, region):
    """Central bonds (b,c) that sit *in a ring* — found by deleting each region heavy-atom bond and
    asking whether its endpoints are still connected. Ring/conjugated torsions are stiff and must NOT
    be tempered (rest_min would gut the ring barrier and blow up the s-range); only rotatable single
    bonds carry the slow rotamer we want to free."""
    bf = next((f for f in (system.getForce(i) for i in range(system.getNumForces()))
               if isinstance(f, mm.HarmonicBondForce)), None)
    adj = collections.defaultdict(set); bonds = []
    if bf is not None:
        for i in range(bf.getNumBonds()):
            a, b, _, _ = bf.getBondParameters(i)
            if a in region and b in region:
                adj[a].add(b); adj[b].add(a); bonds.append((a, b))
    ring = set()
    for a, b in bonds:
        adj[a].discard(b); adj[b].discard(a)                   # cut the direct edge
        seen, stack = {a}, [a]                                 # path a→b without it ⇒ ring bond
        while stack:
            u = stack.pop()
            if u == b:
                ring.add((a, b)); ring.add((b, a)); break
            for w in adj[u]:
                if w not in seen:
                    seen.add(w); stack.append(w)
        adj[a].add(b); adj[b].add(a)                           # restore
    return ring


def _build_tempering_cv(system, region_atoms, rest_min, temper_min_overlap, n_grid, s_min, s_max,
                        bias_group, hot_bonds=frozenset()):
    """Add an auto γ-tempering CV to `system`: a tabulated bias Vtab(dtor) on the rest-difference
    torsion energy dtor = Σ (rest_min−1)·k·(1+cos(per·θ−phase)) over every torsion reaching into
    `region_atoms` (≥ temper_min_overlap atoms, real barrier) — flattening this s-coordinate fills
    the barrier and frees the rotamer. Auto-sizes the s-grid to the ΔH₁ range [(rest_min−1)·2·Σk, 0]
    so a fixed grid can't silently clip the bias to nothing. Shared by the absolute and relative feps.
    Returns a dict of handles. Mutates `system` (adds one force in `bias_group`)."""
    region = set(int(a) for a in region_atoms)
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton)
              for i in range(system.getNumParticles())]
    ring = _ring_bonds(system, region)                         # heavy ring bonds to leave stiff
    bf = next((f for f in (system.getForce(i) for i in range(system.getNumForces()))
               if isinstance(f, mm.HarmonicBondForce)), None)
    heavy_bonds = set(); full = collections.defaultdict(set)    # heavy (rotatable test) + full (proper test)
    if bf is not None:
        for i in range(bf.getNumBonds()):
            a, b, _, _ = bf.getBondParameters(i)
            heavy_bonds.add((a, b)); heavy_bonds.add((b, a)); full[a].add(b); full[b].add(a)
    for i in range(system.getNumConstraints()):                # H–X bonds are constrained, not in bf
        a, b, _ = system.getConstraintParameters(i); full[a].add(b); full[b].add(a)
    rotatable = heavy_bonds - ring                             # real, non-ring central bonds
    ptf = next(f for f in (system.getForce(i) for i in range(system.getNumForces()))
               if isinstance(f, mm.PeriodicTorsionForce))
    # ``build_hybrid_system`` moves mapped-core torsions into a lambda_core-scaled
    # CustomTorsionForce to make both physical endpoints exact.  The ACT coordinate
    # must include those terms too; scanning only PeriodicTorsionForce silently left
    # fully mapped ligands with no ligand tempering at all.
    dtor = mm.CustomTorsionForce(
        "rest_diff*((1-morph)+morph*((1-side)*(1-lambda_core)+side*lambda_core))"
        "*k*(1 + cos(per*theta - phase))")
    dtor.addGlobalParameter("rest_diff", rest_min - 1.0)
    dtor.addGlobalParameter(LAMBDA_CORE, 0.0)
    for n in ("morph", "side", "per", "phase", "k"):
        dtor.addPerTorsionParameter(n)
    # gather candidate torsions per central bond, then keep one rotamer representative per bond: prefer
    # the heavy-atom torsions (protein χ is heavy-defined; this drops the ~9 redundant H–X–Y–H terms),
    # but fall back to H-terminal torsions when none are all-heavy (a ligand O–H / N–H *is* the rotamer).
    cand = collections.defaultdict(list)
    for t in range(ptf.getNumTorsions()):
        a, b, c, d, per, phase, k = ptf.getTorsionParameters(t)
        kj = k.value_in_unit(unit.kilojoule_per_mole)
        proper = b in full[a] and c in full[b] and d in full[c]          # bonded chain, not an improper
        ligand_rot = (b, c) in rotatable and len({a, b, c, d} & region) >= temper_min_overlap
        if kj > 0 and proper and (ligand_rot or (b, c) in hot_bonds):
            cand[(b, c)].append((a, b, c, d, 0.0, 0.0, per,
                                 phase.value_in_unit(unit.radian), kj,
                                 all(masses[x] > 2.0 for x in (a, b, c, d))))
    for force_index in range(system.getNumForces()):
        force = system.getForce(force_index)
        if not isinstance(force, mm.CustomTorsionForce):
            continue
        names = [force.getPerTorsionParameterName(i)
                 for i in range(force.getNumPerTorsionParameters())]
        required = {"side", "periodicity", "phase", "k"}
        if not required.issubset(names) or LAMBDA_CORE not in force.getEnergyFunction():
            continue
        index = {name: names.index(name) for name in required}
        for t in range(force.getNumTorsions()):
            a, b, c, d, params = force.getTorsionParameters(t)
            side = float(params[index["side"]])
            per = float(params[index["periodicity"]])
            phase_value = params[index["phase"]]
            phase = (phase_value.value_in_unit(unit.radian)
                     if unit.is_quantity(phase_value) else float(phase_value))
            k_value = params[index["k"]]
            kj = (k_value.value_in_unit(unit.kilojoule_per_mole)
                  if unit.is_quantity(k_value) else float(k_value))
            proper = b in full[a] and c in full[b] and d in full[c]
            ligand_rot = ((b, c) in rotatable
                          and len({a, b, c, d} & region) >= temper_min_overlap)
            if kj > 0 and proper and (ligand_rot or (b, c) in hot_bonds):
                cand[(b, c)].append((a, b, c, d, 1.0, side, per, phase, kj,
                                     all(masses[x] > 2.0 for x in (a, b, c, d))))
    tempered, heavy = [], []; sumk = 0.0
    for terms in cand.values():
        heavy_terms = [x for x in terms if x[9]]
        for a, b, c, d, morph, side, per, phase, kj, ah in (heavy_terms or terms):
            dtor.addTorsion(a, b, c, d, [morph, side, per, phase, kj])
            tempered.append((a, b, c, d)); sumk += kj
            if ah:
                heavy.append((a, b, c, d))
    lig_tors = [tu for tu in tempered if set(tu) <= region]              # track the *ligand* rotamer
    if s_min is None:
        s_min = -(1.0 - rest_min) * 2.0 * sumk * 1.2 - 5.0
    if s_max is None:
        s_max = max(2.0, abs(s_min) * 0.02)
    cv = mm.CustomCVForce(
        f"Vtab(min({float(s_max):.17g}, max({float(s_min):.17g}, dtor)))")
    cv.addCollectiveVariable("dtor", dtor)
    fn = mm.Continuous1DFunction(np.zeros(int(n_grid)).tolist(), float(s_min), float(s_max))
    cv.addTabulatedFunction("Vtab", fn)
    cv.setForceGroup(bias_group)
    system.addForce(cv)
    track = (lig_tors[0] if lig_tors else (heavy[0] if heavy else (tempered[0] if tempered else None)))
    return {"cv": cv, "fn": fn, "tempered": tempered, "track": track,
            "sumk": sumk, "s_min": float(s_min), "s_max": float(s_max)}


class AlchemEEFep:
    """Absolute decoupling (electrostatics first, then soft-core sterics) of `alch_atoms` under one
    master coordinate m∈[0,1] (0 coupled, 1 decoupled), plus auto γ-tempering of every torsion
    internal to the region. Exposes the unified-EE interface."""
    BIAS_GROUP = 30

    def __init__(self, system, alch_atoms, rest_min=0.05, s_min=None, s_max=None, n_grid=401,
                 temper_min_overlap=4, hot_bonds=None, rest_atoms=None):
        alch = create_alchemical_system(system, AlchemicalRegion(list(alch_atoms), mode="decouple"))
        self.system = alch.system
        self.alch = set(int(a) for a in alch_atoms)
        hb = frozenset()
        if hot_bonds:                                          # temper *bystander* rotamers too (e.g. a
            hb = frozenset((int(i), int(j)) for i, j in hot_bonds)   # pocket χ that gates the alch group)
            hb |= frozenset((j, i) for i, j in hb)
        t = _build_tempering_cv(self.system, self.alch, rest_min, temper_min_overlap, n_grid,
                                s_min, s_max, self.BIAS_GROUP, hot_bonds=hb)
        self.cv, self._fn, self.tempered, self.track = t["cv"], t["fn"], t["tempered"], t["track"]
        self.s_min, self.s_max, self.n_grid = t["s_min"], t["s_max"], int(n_grid)
        self.s_grid = np.linspace(self.s_min, self.s_max, self.n_grid)
        self._phys = set(range(32)) - {self.BIAS_GROUP}
        self.rest_enabled = False                              # REST2 collective tempering of a disjoint
        if rest_atoms:                                         # region (see ee_walk rest_ladder)
            from .rest import create_rest_system, RESTState
            create_rest_system(self.system, sorted(int(a) for a in rest_atoms), in_place=True)
            self._RESTState = RESTState; self.rest_enabled = True

    def set_rest(self, ctx, rest_scale):
        if self.rest_enabled:
            self._RESTState(rest_scale).apply_to(ctx)

    def rest_energy(self, ctx, rest_scale, kT_kJ):
        self.set_rest(ctx, rest_scale)
        e = ctx.getState(getEnergy=True, groups=self._phys).getPotentialEnergy()
        return e.value_in_unit(unit.kilojoule_per_mole) / kT_kJ

    def set_lambda(self, ctx, m):
        m = float(m)
        ctx.setParameter(LAMBDA_ELECTROSTATICS, max(0.0, 1.0 - 2.0 * m))
        ctx.setParameter(LAMBDA_STERICS, min(1.0, 2.0 * (1.0 - m)))

    def delta_h(self, ctx):
        return float(self.cv.getCollectiveVariableValues(ctx)[0])

    def set_bias_table(self, ctx, V):
        self._fn.setFunctionParameters(np.asarray(V, float).tolist(), self.s_min, self.s_max)
        self.cv.updateParametersInContext(ctx)

    def u_physical(self, ctx, m, kT_kJ):
        self.set_lambda(ctx, m)
        e = ctx.getState(getEnergy=True, groups=self._phys).getPotentialEnergy()
        return e.value_in_unit(unit.kilojoule_per_mole) / kT_kJ


class RelativeEEFep:
    """Single-topology RELATIVE alchemy A→B under one master m∈[0,1] (0=A, 1=B), traversing a
    three-stage path — decharge-A (m≤m1) → swap-sterics A↔B (m1<m≤m2) → charge-B (m>m2) — with the core morphing
    (lambda_core) linearly throughout, plus auto γ-tempering of the *whole-ligand* torsions so a
    rotamer that A and B disagree on can interconvert under the bias at every λ.

    `system` must already be morphed + relative-alchemical (the 5 globals lambda_core / lambda{A,B}_
    {sterics,electrostatics}, as built by create_morph_system → create_relative_alchemical_system).
    `ligand_atoms` is the full ligand (core ∪ uniqueA ∪ uniqueB) — tempering targets its torsions, not
    only the mutating atoms, because the slow conformational mode is usually a shared/core rotatable
    bond. Exposes the same interface as AlchemEEFep, so run_unified_ee drives it unchanged.

    Unlike absolute annihilation, *neither* endpoint is decoupled (both A and B are fully interacting),
    so there is no 'free-flip' end — the OPES bias does all the barrier-filling. Build it (lam_build)
    wherever the rotamer is least hindered; the soft-core midpoint m≈(m1+m2)/2 (uniques half-decoupled)
    is often the freest, which build_shared_bias reaches via its own pre-accumulation."""
    BIAS_GROUP = 30

    def __init__(self, system, ligand_atoms, rest_min=0.05, s_min=None, s_max=None, n_grid=401,
                 temper_min_overlap=4, frac=(0.25, 0.75), hot_bonds=None, rest_atoms=None):
        self.system = system
        self.ligand = set(int(a) for a in ligand_atoms)
        self.m1, self.m2 = float(frac[0]), float(frac[1])
        hb = frozenset()
        if hot_bonds:                                          # pocket side-chain χ central bonds —
            hb = frozenset((int(i), int(j)) for i, j in hot_bonds)   # temper these too
            hb |= frozenset((j, i) for i, j in hb)
        t = _build_tempering_cv(system, self.ligand, rest_min, temper_min_overlap, n_grid,
                                s_min, s_max, self.BIAS_GROUP, hot_bonds=hb)
        self.cv, self._fn, self.tempered, self.track = t["cv"], t["fn"], t["tempered"], t["track"]
        self.s_min, self.s_max, self.n_grid = t["s_min"], t["s_max"], int(n_grid)
        self.s_grid = np.linspace(self.s_min, self.s_max, self.n_grid)
        self._phys = set(range(32)) - {self.BIAS_GROUP}
        # REST2 collective tempering of a *disjoint* pocket region (induced-fit / packing reorganization
        # that the ligand-torsion γ-bias can't reach). The walker traverses a rest_scale ladder by
        # simulated tempering; only the rest=1 rung feeds the free energy. See ee_walk(rest_ladder=).
        self.rest_enabled = False
        if rest_atoms:
            from .rest import create_rest_system, RESTState
            create_rest_system(system, sorted(int(a) for a in rest_atoms), in_place=True)
            self._RESTState = RESTState; self.rest_enabled = True

    def set_rest(self, ctx, rest_scale):
        if self.rest_enabled:
            self._RESTState(rest_scale).apply_to(ctx)

    def rest_energy(self, ctx, rest_scale, kT_kJ):
        """Physical (REST-scaled) reduced energy of the current config at `rest_scale` — for the
        simulated-tempering acceptance. The γ-bias (group 30) and λ are untouched, so they cancel."""
        self.set_rest(ctx, rest_scale)
        e = ctx.getState(getEnergy=True, groups=self._phys).getPotentialEnergy()
        return e.value_in_unit(unit.kilojoule_per_mole) / kT_kJ

    def _path(self, m):
        """m∈[0,1] → (lambda_core, lambdaA_st, lambdaA_el, lambdaB_st, lambdaB_el). Continuous (C0)
        and monotonic."""
        m = min(1.0, max(0.0, float(m))); m1, m2 = self.m1, self.m2
        if m <= m1:                                                # decharge A (A sterics held on)
            t = m / m1 if m1 > 0 else 1.0;            return m, 1.0, 1.0 - t, 0.0, 0.0
        if m <= m2:                                                # swap sterics A→B (both decharged)
            t = (m - m1) / (m2 - m1);                 return m, 1.0 - t, 0.0, t, 0.0
        t = (m - m2) / (1.0 - m2) if m2 < 1.0 else 1.0             # charge B (B sterics held on)
        return m, 0.0, 0.0, 1.0, t

    def set_lambda(self, ctx, m):
        lc, lAs, lAe, lBs, lBe = self._path(m)
        ctx.setParameter(LAMBDA_CORE, lc)
        ctx.setParameter(LAMBDA_A_STERICS, lAs); ctx.setParameter(LAMBDA_A_ELECTROSTATICS, lAe)
        ctx.setParameter(LAMBDA_B_STERICS, lBs); ctx.setParameter(LAMBDA_B_ELECTROSTATICS, lBe)

    def delta_h(self, ctx):
        return float(self.cv.getCollectiveVariableValues(ctx)[0])

    def set_bias_table(self, ctx, V):
        self._fn.setFunctionParameters(np.asarray(V, float).tolist(), self.s_min, self.s_max)
        self.cv.updateParametersInContext(ctx)

    def u_physical(self, ctx, m, kT_kJ):
        self.set_lambda(ctx, m)
        e = ctx.getState(getEnergy=True, groups=self._phys).getPotentialEnergy()
        return e.value_in_unit(unit.kilojoule_per_mole) / kT_kJ


def torsion_phi(tors):
    """Return a phi(ctx)->dihedral-angle tracker for atom 4-tuple `tors` (or None)."""
    if tors is None:
        return None
    def phi(ctx):
        p = np.array(ctx.getState(getPositions=True).getPositions().value_in_unit(unit.nanometer))
        b1, b2, b3 = p[tors[1]] - p[tors[0]], p[tors[2]] - p[tors[1]], p[tors[3]] - p[tors[2]]
        n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
        return np.arctan2(np.dot(np.cross(n1, n2), b2 / np.linalg.norm(b2)), np.dot(n1, n2))
    return phi


def pilot_grid(fep, ctx, kT, K, n_pilot=28, equil=150, n_samp=18, stride=8, h=0.02, tl=True,
               auto_K=False, target_kT=6.0, K_min=8, K_max=32):
    """Short pilot → (λ-grid, SAMS g-seed, diagnostics). With tl=True the grid is placed at equal
    thermodynamic length m(λ)=√Var(∂u/∂λ); with tl=False uniform. With auto_K=True the number of
    windows is set from the integrated thermodynamic length so adjacent metric distance is about
    ``target_kT``. This remains sensitive to overlap even when the net endpoint ΔF is near zero."""
    integ = ctx.getIntegrator()
    lp = np.linspace(0.0, 1.0, n_pilot)
    mean_dudl = np.zeros(n_pilot)
    var_dudl = np.zeros(n_pilot)
    for p, lam in enumerate(lp):
        fep.set_lambda(ctx, float(lam)); integ.step(equil)
        s = []
        for _ in range(n_samp):
            fep.set_lambda(ctx, float(lam))           # u_physical below leaves λ at lam-h; re-assert
            integ.step(stride)
            a, b = min(1.0, lam + h), max(0.0, lam - h)
            s.append((fep.u_physical(ctx, a, kT) - fep.u_physical(ctx, b, kT)) / (a - b))
        mean_dudl[p] = np.mean(s); var_dudl[p] = np.var(s)
    F = np.concatenate([[0.0], np.cumsum(0.5 * (mean_dudl[1:] + mean_dudl[:-1]) * np.diff(lp))])
    m = np.sqrt(np.maximum(var_dudl, 0.0))
    if tl and np.any(m > 0):
        m = m + 0.10 * np.median(m[m > 0])                      # floor: never starve a region of windows
        M = np.concatenate([[0.0], np.cumsum(0.5 * (m[1:] + m[:-1]) * np.diff(lp))])
        if auto_K:
            K = int(np.clip(np.ceil(M[-1] / target_kT) + 1, K_min, K_max))
        lam_k = np.interp(np.linspace(0.0, M[-1], K), M, lp)
    else:
        if auto_K:
            K = K_min
        lam_k = np.linspace(0.0, 1.0, K)
    lam_k[0], lam_k[-1] = 0.0, 1.0
    g_seed = np.interp(lam_k, lp, F); g_seed = g_seed - g_seed[0]
    return list(lam_k), g_seed, {"lp": lp, "F": F, "m": m, "lam_k": np.array(lam_k),
                                 "K": len(lam_k), "span_kT": float(abs(F[-1] - F[0])),
                                 "thermodynamic_length": float(M[-1]) if tl and np.any(m > 0) else 0.0}


# OpenMM raise-messages that mean "the dynamics blew up" (recoverable by reset), as opposed
# to a programming error (bad force-group, OOM, kernel-compile failure) which must surface.
_INSTABILITY_TOKENS = ("nan", "inf", "illegal memory", "invoking kernel",
                       "particle coordinate", "energy is")
_MAX_CONSEC_FAIL = 50              # abort a walk that NaN-flings this many sweeps in a row


def _md_safe(ctx, integ, n, kT, last_good):
    """Run `n` MD steps with NaN recovery. The tempering bias can occasionally fling the fragile
    geometry of an appearing group to a NaN (the torsion-CV gradient is singular near collinear
    atoms); rather than crash the whole edge, restore the pre-step positions, re-randomize velocities,
    and report the failure so the caller skips that frame. Returns (ok, positions_for_next_call).
    `integ.step` may either return NaN positions *or* raise on the NaN, so both are caught — but only
    genuine instability messages are swallowed; any other exception (a real bug) is re-raised."""
    try:
        integ.step(n)
        pos = ctx.getState(getPositions=True).getPositions()
        if np.isfinite(np.asarray(pos.value_in_unit(unit.nanometer))).all():
            return True, pos
    except Exception as ex:
        if not any(tok in str(ex).lower() for tok in _INSTABILITY_TOKENS):
            raise                          # not a NaN-fling — surface it, don't mask as a skip
    ctx.setPositions(last_good)
    ctx.setVelocitiesToTemperature((kT / KB) * unit.kelvin)
    return False, last_good


# Start recovery for the adaptation walk. ``pilot_grid`` walks this same path in steps of 1/27
# with about 300 MD steps per point and is stable there, so the recovery reuses that spacing.
_RAMP_DLAMBDA = 1.0 / 27.0
_RAMP_STEPS_PER_POINT = 300


def _ramp_from_endpoint_a(fep, ctx, integ, kT, lam_target, positions, box, seed):
    """Walk λ gradually from 0 to ``lam_target`` starting from an endpoint-A configuration.

    The adaptation walk starts mid-ladder from the frame equilibrated at λ=0, where the atoms
    unique to ligand B do not interact. Solvent or protein atoms that drifted into their volume
    are harmless there, but a ladder whose middle state lies beyond the point where those atoms
    acquire a repulsive core (λ of roughly 0.70-0.75 for this schedule) materialises them on top
    of the intruder. ``_md_safe`` then restores the same overlapping frame at the same λ, so the
    failure repeats identically until the walk aborts.

    The ramp runs with zero tempering bias; the caller re-applies its bias on the next sweep.
    A second, twice-finer attempt follows a failed first one. Returns a JSON-safe record plus
    the final positions under ``"positions"`` (``None`` when both attempts failed).
    """
    record = {"triggered": True, "target_lambda": float(lam_target), "attempts": [],
              "md_steps": 0}
    for refine in (1, 2):
        n_points = max(1, int(np.ceil(float(lam_target) / (_RAMP_DLAMBDA / refine))))
        path = np.linspace(0.0, float(lam_target), n_points + 1)[1:]
        _restore_box(ctx, box)
        ctx.setPositions(positions)
        fep.set_bias_table(ctx, np.zeros(fep.n_grid))
        # λ must be 0 before the velocities are drawn. For a leapfrog-type integrator OpenMM
        # shifts new velocities by half a step along the forces at the context's current
        # parameters; at the failed start state those forces are the clash itself, and the
        # shifted velocities destroy the first ramp point.
        fep.set_lambda(ctx, 0.0)
        ctx.setVelocitiesToTemperature((kT / KB) * unit.kelvin, int(seed) + 7919 * refine)
        current, failed_at = positions, None
        for lam in path:
            fep.set_lambda(ctx, float(lam))
            ok, current = _md_safe(ctx, integ, _RAMP_STEPS_PER_POINT, kT, current)
            record["md_steps"] += _RAMP_STEPS_PER_POINT
            if not ok:
                failed_at = float(lam)
                break
        record["attempts"].append({"lambda_points": int(n_points),
                                   "md_steps_per_point": _RAMP_STEPS_PER_POINT,
                                   "failed_at_lambda": failed_at})
        if failed_at is None:
            record["positions"] = current
            return record
    record["positions"] = None
    return record


def rest_pilot(fep, ctx, kT, rest_min=0.3, equil=200, n_samp=12, stride=20, target_len=1.0, max_rungs=16):
    """Auto-build the REST simulated-tempering ladder: place rungs at equal *thermodynamic length*
    between rest=1 and `rest_min`, and TI-seed the ST weights gr=∫⟨∂U/∂rest⟩ — without this the rungs
    are tens of kT apart and every hop is rejected (the walker can't climb the REST energy ladder, so the
    SAMS weights never bootstrap). Returns (rest_ladder, gr_seed). Cheap: ~grid×n_samp energy evals."""
    integ = ctx.getIntegrator()
    rgrid = np.linspace(1.0, rest_min, 21); h = (1.0 - rest_min) / 40.0
    mean_du = np.zeros(21); var_du = np.zeros(21)
    fep.set_rest(ctx, 1.0); integ.step(equil)
    for p, rs in enumerate(rgrid):
        fep.set_rest(ctx, float(rs)); integ.step(equil // 4)
        s = []
        for _ in range(n_samp):
            fep.set_rest(ctx, float(rs))              # rest_energy below leaves rest at rs-h; re-assert
            integ.step(stride)
            hi, lo = min(1.0, rs + h), max(rest_min, rs - h)
            s.append((fep.rest_energy(ctx, hi, kT) - fep.rest_energy(ctx, lo, kT)) / (hi - lo))
        mean_du[p] = np.mean(s); var_du[p] = np.var(s)
    m = np.sqrt(np.maximum(var_du, 1e-6))
    M = np.concatenate([[0.0], np.cumsum(0.5 * (m[1:] + m[:-1]) * np.abs(np.diff(rgrid)))])
    n_rungs = int(np.clip(round(M[-1] / target_len) + 1, 2, max_rungs))      # rungs ∝ thermodynamic length
    rungs = np.interp(np.linspace(0.0, M[-1], n_rungs), M, rgrid); rungs[0] = 1.0
    F = np.concatenate([[0.0], np.cumsum(0.5 * (mean_du[1:] + mean_du[:-1]) * np.diff(rgrid))])
    gr_seed = np.interp(rungs, rgrid[::-1], F[::-1])                          # TI free energy per rung (kT)
    fep.set_rest(ctx, 1.0)
    return list(rungs), np.asarray(gr_seed) - gr_seed[0]


def build_shared_bias(fep, ctx, temperature, lam_build=0.0, equil=400, n_pre=120, stride=20,
                      kt_per_rung=1.5, n_pilot=7):
    """One OPES-γ bias on the tempering coordinate, shared by all λ states. The γ-ladder is sized
    and the bias pre-accumulated at `lam_build`, which should be the λ where the internal mode
    flips most freely, so the bias sees the full ΔH₁ range. `run_relative_leg` uses the soft-core
    midpoint 0.5 of the relative path; for a decoupling fep it is the decoupled end, 1."""
    integ = ctx.getIntegrator(); kT = KB * temperature
    fep.set_lambda(ctx, lam_build)
    ctx.setVelocitiesToTemperature(temperature * unit.kelvin); integ.step(equil)
    g, _ = auto_ladder(fep, ctx, temperature=temperature, kt_per_rung=kt_per_rung,
                       n_pilot=n_pilot, equil_steps=200, sample_steps=500)
    op = OPESExpandedBias(fep, temperature=temperature, gammas=g, update_stride=stride)
    last_good = ctx.getState(getPositions=True).getPositions()
    for _ in range(n_pre):
        fep.set_bias_table(ctx, op.grid_V())
        ok, last_good = _md_safe(ctx, integ, stride, kT, last_good)   # bias-fling NaN safe
        if ok:
            op._accumulate(fep.delta_h(ctx)); op._refresh_dF()
    return op


def reweighted_bar(su, slw, K, kT):
    """Weighted BAR chained over the *visited* λ-states (reweighting the shared tempering out per
    frame, logw=βV). A Gibbs walker jumps over windows, so it leaves interior gaps — we bridge them
    by pairing consecutive visited states (TL spacing keeps even a skipped-window pair overlapping)
    rather than failing. Needs both endpoints (0, K-1) visited to span the range. Returns
    (ΔG_kJ, (min_ess, max_ess))."""
    a_of = [np.exp(np.asarray(lw) - logsumexp(lw)) if len(lw) else np.array([]) for lw in slw]
    visited = [k for k in range(K) if len(su[k]) > 0]
    if len(visited) < 2 or visited[0] != 0 or visited[-1] != K - 1:
        raise ValueError(f"endpoints not both visited (range {visited[:1]}..{visited[-1:]})")
    total = 0.0
    for k0, k1 in zip(visited[:-1], visited[1:]):
        uk0 = np.asarray(su[k0]).reshape(-1, K); uk1 = np.asarray(su[k1]).reshape(-1, K)
        WF = uk0[:, k1] - uk0[:, k0]; WR = uk1[:, k0] - uk1[:, k1]
        a, b = a_of[k0], a_of[k1]
        eq = lambda dF: float(np.sum(a * expit(-(WF - dF))) - np.sum(b * expit(-(WR + dF))))
        total += brentq(eq, -800.0, 800.0, xtol=1e-6)
    ev = [float(1.0 / (len(a) * np.sum(a ** 2))) if len(a) else float("nan") for a in a_of]
    return total * kT, EssSummary(ev)


def bar_bootstrap_walkers(walkers, K, kT, n_boot=40, seed=0, block=1):
    """Per-run uncertainty on the reweighted-BAR ΔG from a bootstrap over each state's frames.

    `block>1` makes it a *moving-block* bootstrap: contiguous runs of `block` frames are resampled
    with replacement, so the resampled series keeps the MD autocorrelation (per-frame resampling,
    block=1, under-counts correlation and reports too tight a bar). `walkers` is one `(su, slw)`
    pair per independent trajectory, and a block never crosses from one trajectory into the next."""
    rng = np.random.default_rng(seed); values = []
    for _ in range(n_boot):
        bsu, bslw = [[] for _ in range(K)], [[] for _ in range(K)]
        for su, slw in walkers:
            for k in range(K):
                n = len(su[k])
                if n == 0:
                    continue
                if block <= 1:
                    idx = rng.integers(0, n, n)
                else:
                    width = min(block, n); nb = -(-n // width)
                    starts = rng.integers(0, max(1, n - width + 1), nb)
                    idx = np.concatenate([np.arange(s, s + width) for s in starts])[:n]
                bsu[k].extend(su[k][j] for j in idx)
                bslw[k].extend(slw[k][j] for j in idx)
        try:
            values.append(reweighted_bar(bsu, bslw, K, kT)[0])
        except Exception:
            pass
    return float(np.std(values)) if len(values) > 2 else float("nan")


def _augmented_mbar_inputs(su, slw, K, g_seed=None):
    """Arrays of the augmented MBAR problem, ``(u_kn, N_k, initial_f_k)``, or ``None`` when an
    end state has no frames.

    The first K states are the sampled, biased ones (reduced potential u_l+βV) and the last K the
    physical target states (u_l), which carry no samples. ``g_seed`` seeds both blocks."""
    rows, logw, N_k = [], [], []
    for k in range(K):
        N_k.append(len(su[k])); rows.extend(su[k]); logw.extend(slw[k])
    if not rows or N_k[0] == 0 or N_k[-1] == 0:
        return None
    rows = np.asarray(rows, float); logw = np.asarray(logw, float)
    u_kn = np.empty((2 * K, rows.shape[0]))
    u_kn[:K] = (rows + logw[:, None]).T               # biased sampled states u_l + βV
    u_kn[K:] = rows.T                                  # physical target states u_l (zero samples)
    N_full = np.array(N_k + [0] * K)
    f0 = None
    if g_seed is not None:                            # TI/SAMS seed → robust on a large-span solve
        gg = np.asarray(g_seed, float); f0 = np.concatenate([gg, gg]); f0 = f0 - f0[0]
    return u_kn, N_full, f0


def reweighted_mbar(su, slw, K, kT, g_seed=None):
    """Global augmented MBAR — the K *biased* sampled states (reduced potential u_l+βV, the shared
    tempering bias) plus the K *physical* zero-sample target states (u_l), solved at
    once. Uses all pairwise overlap (lower variance than the neighbour-chained BAR) and estimates
    skipped/zero-count λ from overlap (no bridging needed). Returns (ΔG_kJ, (min_ess, max_ess)).

    Each frame's bias βV is taken at the λ it was sampled at and used for all K biased states.
    That is exact when the tempering coordinate does not move with λ. Mapped-core torsions whose
    parameters differ between the endpoints enter the coordinate with a λ-dependent weight, so
    for such a pair this estimate is an approximation, while ``reweighted_bar`` stays exact
    because it reweights every state with its own frames only."""
    from pymbar import MBAR
    problem = _augmented_mbar_inputs(su, slw, K, g_seed)
    if problem is None:
        raise ValueError("endpoints unsampled")
    u_kn, N_full, f0 = problem
    Df = MBAR(u_kn, N_full, initial_f_k=f0).compute_free_energy_differences()["Delta_f"]
    ev = [float(1.0 / (len(np.asarray(lw)) * np.sum(np.exp(np.asarray(lw) - logsumexp(lw)) ** 2)))
          if len(lw) else float("nan") for lw in slw]
    return Df[K, 2 * K - 1] * kT, EssSummary(ev)


def sampled_overlap_matrix(su, slw, K, kT, g_seed=None):
    """Nearest-neighbour phase-space overlap among the K SAMPLED states.

    Every production frame has its reduced potential evaluated at all K states, so the overlap
    of neighbouring states can be read off the same augmented problem that ``reweighted_mbar``
    assembles. This only reads a diagnostic off the solved object; it touches no estimate.

    It reports the **biased-ensemble** overlap, and must be labelled that way. MBAR's overlap is
    O_ij = N_i sum_n W_in W_jn, so the K physical target states -- which carry zero samples by
    construction -- have identically zero rows; reading that block returns a matrix of zeros.
    The sampled block is the one with samples.
    That is the right quantity to gate on anyway: the ACT tempering bias V is treated as
    lambda-independent (``_augmented_mbar_inputs`` adds the same βV column to every sampled state;
    see ``reweighted_mbar`` for when that is exact), so adjacent differences -- which is what
    sets overlap -- are identical in the biased and physical blocks.
    What it cannot tell you is the overlap of the reweighted target ensembles.

    Returns (K, K) as a nested list, or None if MBAR cannot solve.
    """
    from pymbar import MBAR
    problem = _augmented_mbar_inputs(su, slw, K, g_seed)
    if problem is None:
        return None
    u_kn, N_full, f0 = problem
    try:
        o = MBAR(u_kn, N_full, initial_f_k=f0).compute_overlap()["matrix"]
    except Exception:
        return None
    sampled = np.asarray(o)[:K, :K]
    return [[float(x) for x in row] for row in sampled]


def _estimate(su, slw, K, kT, g):
    """BAR primary (robust small/mid spans); seeded-MBAR rescue when BAR's brentq breaks on large
    adjacent gaps. Returns (dG_kJ, ess, dG_mbar). Raises if *both* estimators fail — a non-finite
    ΔG must be a loud failure, not a success-shaped NaN that silently poisons a network/cycle."""
    dG_bar, ess, e_bar = float("nan"), (0.0, 0.0), None
    try:
        dG_bar, ess = reweighted_bar(su, slw, K, kT)
    except Exception as ex:
        e_bar = str(ex).splitlines()[0]
    dG_mbar, em, e_mbar = float("nan"), (0.0, 0.0), None
    try:
        dG_mbar, em = reweighted_mbar(su, slw, K, kT, g_seed=g)
    except Exception as ex:
        e_mbar = str(ex).splitlines()[0]
    if not np.isfinite(dG_bar) and np.isfinite(dG_mbar):     # span-aware rescue
        dG_bar, ess = dG_mbar, em
    if not np.isfinite(dG_bar):
        raise RuntimeError(
            f"free-energy estimate failed: reweighted-BAR ({e_bar}) and "
            f"seeded-MBAR ({e_mbar}) both returned non-finite ΔG "
            "(check λ-coverage / overlap)")
    return dG_bar, ess, dG_mbar


def _positions_nm(positions):
    """Return OpenMM positions or an ndarray as a finite ``(N, 3)`` nm array."""
    try:
        values = positions.value_in_unit(unit.nanometer)
    except AttributeError:
        values = positions
    xyz = np.asarray(values, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("diagnostic positions must be a finite (N, 3) array")
    return xyz


def _kabsch_rotation(mobile, reference):
    """Return the rotation mapping centered ``mobile`` coordinates onto ``reference``."""
    covariance = np.asarray(mobile, float).T @ np.asarray(reference, float)
    u, _, vh = np.linalg.svd(covariance)
    rotation = vh.T @ u.T
    if np.linalg.det(rotation) < 0:
        vh[-1] *= -1
        rotation = vh.T @ u.T
    return rotation


def _structural_metrics(positions, reference, diagnostic_atoms, alignment_atoms=None):
    """Internal core RMSD and, when possible, environment-aligned pose RMSD."""
    xyz = _positions_nm(positions)
    ref = _positions_nm(reference)
    atoms = np.asarray(tuple(diagnostic_atoms or ()), dtype=int)
    if not len(atoms):
        return None, None
    current_core, reference_core = xyz[atoms], ref[atoms]
    x = current_core - current_core.mean(axis=0)
    y = reference_core - reference_core.mean(axis=0)
    if len(atoms) >= 3:
        rotation = _kabsch_rotation(x, y)
        internal = np.sqrt(np.mean(np.sum((x @ rotation.T - y) ** 2, axis=1)))
    else:
        internal = np.sqrt(np.mean(np.sum((x - y) ** 2, axis=1)))

    pose = None
    align = np.asarray(tuple(alignment_atoms or ()), dtype=int)
    if len(align) >= 3:
        current_align, reference_align = xyz[align], ref[align]
        center_current = current_align.mean(axis=0)
        center_reference = reference_align.mean(axis=0)
        rotation = _kabsch_rotation(
            current_align - center_current, reference_align - center_reference)
        aligned_core = (current_core - center_current) @ rotation.T + center_reference
        pose = np.sqrt(np.mean(np.sum((aligned_core - reference_core) ** 2, axis=1)))
    return float(internal), None if pose is None else float(pose)


def _series_summary(values):
    values = [float(x) for x in values]
    split = len(values) // 2
    first, second = values[:split], values[split:]
    first_median = float(np.median(first)) if first else None
    second_median = float(np.median(second)) if second else None
    return {
        "samples": len(values),
        "median_nm": float(np.median(values)) if values else None,
        "max_nm": float(np.max(values)) if values else None,
        "first_half_median_nm": first_median,
        "second_half_median_nm": second_median,
        "median_drift_nm": (None if first_median is None or second_median is None
                            else float(abs(second_median - first_median))),
    }


def _summarize_structural_diagnostics(internal, pose, diagnostic_atoms, alignment_atoms):
    per_state = []
    all_internal, all_pose = [], []
    for core_values, pose_values in zip(internal, pose):
        all_internal.extend(core_values); all_pose.extend(pose_values)
        per_state.append({
            "internal_core_rmsd": _series_summary(core_values),
            "environment_aligned_pose_rmsd": _series_summary(pose_values),
        })
    return {
        "diagnostic_atom_count": len(tuple(diagnostic_atoms or ())),
        "alignment_atom_count": len(tuple(alignment_atoms or ())),
        "per_state": per_state,
        "internal_core_rmsd": _series_summary(all_internal),
        "environment_aligned_pose_rmsd": _series_summary(all_pose),
    }


def ee_walk(fep, ctx, LAM, op, g, kT, n_sweep, n_md, phi=None, warmup=0, seed=0, lambda_move="gibbs", pose_abort=None,
            start_i=None, wl_explore=False, wl_f0=1.0, wl_flat=0.6, rest_ladder=None, rest_g=None,
            adapt_bias=True, adapt_weights=True, record_trace=True,
            capture_state_positions=False, diagnostic_atoms=None,
            diagnostic_reference=None, pose_alignment_atoms=None,
            structural_stride=10, retain_frames=False, contact_groups=None,
            frame_stride=0, start_recovery=False):
    """One EE×γ-tempering walk; returns the *raw* per-state samples (su, slw), final SAMS weights and
    diagnostics — estimation is done by the caller so multiple walkers can be pooled. `start_i` sets
    the initial λ-index (default mid-ladder); spreading it across walkers guarantees endpoint coverage.
    `op=None` → no tempering (pure λ-EE baseline). `lambda_move`: gibbs (independence + RB-SAMS),
    fixed (stay at `start_i`, used for stratified production), anything else ±1 Metropolis.

    `wl_explore` adds a Wang-Landau flat-histogram penalty `wl` to the *λ-move only* (push the walker out
    of over-visited states so it is *forced* to reach both endpoints). This is safe for the estimate: in
    EE+BAR/MBAR the λ-marginal is a free knob — it changes only per-state sample *counts* (coverage), not
    the per-state energy distributions. The SAMS `g`-update keeps using the true posterior exp(-u+g) with
    *no* `wl`, so `g→f` stays an unbiased MBAR seed; only the *proposal* sees `g+wl`.

    ``adapt_bias=False, adapt_weights=False`` is stationary production: OPES and
    SAMS are frozen, Wang-Landau exploration is disabled, and every retained frame
    is generated by one fixed extended-ensemble Hamiltonian.

    ``start_recovery=True`` is for a walk entered with an endpoint-A (λ=0) configuration and a
    start state above it, i.e. the adaptation walk. If the very first MD attempt blows up, λ is
    walked up gradually from 0 to the start state once (see ``_ramp_from_endpoint_a``) and the
    walk continues from there. A walk whose first sweep succeeds never enters this path. The
    outcome is returned under ``"start_recovery"`` (``None`` when it did not fire).
    """
    K = len(LAM); integ = ctx.getIntegrator(); rng = np.random.default_rng(seed)
    g = np.asarray(g, float).copy(); i = K // 2 if start_i is None else int(start_i)
    su = [[] for _ in range(K)]; slw = [[] for _ in range(K)]
    wl = np.zeros(K); H = np.zeros(K); f_wl = wl_f0
    cross = jump = nan_skips = consec_fail = 0; prev = None
    state_trace = []
    rest_trace = []
    state_positions = [None for _ in range(K)]
    state_boxes = [None for _ in range(K)]
    diagnostic_atoms = tuple(int(x) for x in (diagnostic_atoms or ()))
    pose_alignment_atoms = tuple(int(x) for x in (pose_alignment_atoms or ()))
    diagnostic_reference = (ctx.getState(getPositions=True).getPositions()
                            if diagnostic_reference is None else diagnostic_reference)
    internal_rmsd = [[] for _ in range(K)]
    pose_rmsd = [[] for _ in range(K)]
    # Named ligand<->receptor contact distances, tracked on the same stride as the RMSDs. Each
    # group reports the shortest distance between its ligand atoms and its receptor atoms.
    contact_groups = {str(name): {"ligand": tuple(int(i) for i in spec.get("ligand", ())),
                                  "receptor": tuple(int(i) for i in spec.get("receptor", ()))}
                      for name, spec in (contact_groups or {}).items()}
    contact_groups = {name: spec for name, spec in contact_groups.items()
                      if spec["ligand"] and spec["receptor"]}
    contact_distances = {name: [[] for _ in range(K)] for name in contact_groups}
    structural_stride = max(1, int(structural_stride))
    # Coordinate retention. Keeping the worst-pose frame plus a final frame per state costs a
    # few MB and shows where the ligand went if the pose drifts.
    retain_frames = bool(retain_frames)
    frame_stride = max(0, int(frame_stride))
    # Periodic coordinate frames. Per-state final coordinates show where a walker *ended*;
    # counting transitions between basins needs a time series.
    stride_frames = []
    # Raw structural log: sweep, λ state and observables of every recorded frame.
    series_sweep, series_state = [], []
    series_internal, series_pose = [], []
    series_contacts = {name: [] for name in (contact_groups or {})}
    worst_pose = {"rmsd_nm": -1.0, "state": None, "sweep": None,
                  "positions_nm": None, "box_nm": None}
    retained_final = [None for _ in range(K)]
    retained_final_box = [None for _ in range(K)]
    if not adapt_weights:
        wl_explore = False
    # REST simulated-tempering axis: the walker hops a rest_scale ladder (rung 0 = 1.0 = physical) to let
    # the pocket collectively reorganize at the hot rungs; ONLY rung-0 frames feed the free energy, so the
    # rest=1 conditional is the correct physical ensemble (the hops just carry reorganized configs back).
    Kr = len(rest_ladder) if (rest_ladder is not None and len(rest_ladder) > 1) else 1
    rj = 0; rest_phys = 0
    rest_target = np.full(Kr, (0.5 / (Kr - 1)) if Kr > 1 else 1.0)       # spend ~50% at the physical rung
    rest_target[0] = 0.5 if Kr > 1 else 1.0
    # ST weight for a *target* marginal π is gr[j] = f[j]/kT + log π[j]; the TI seed gives f/kT, so add
    # log(target) (favours the physical rung) — without it the hot rungs are over-visited (rest_phys ≪ 0.5).
    gr = np.asarray(rest_g, float).copy() if (rest_g is not None and Kr > 1) else np.zeros(Kr)
    if Kr > 1:
        gr = gr + np.log(rest_target); gr -= gr[0]
    last_good = ctx.getState(getPositions=True).getPositions()
    entry_box = _context_box(ctx)
    recovery = None                    # outcome of the one-off start recovery, if it fired
    any_md_ok = False                  # becomes True at the first MD attempt that survives
    for sweep in range(n_sweep):
        fep.set_lambda(ctx, LAM[i])
        if Kr > 1:
            fep.set_rest(ctx, rest_ladder[rj])
        if op is not None:
            fep.set_bias_table(ctx, op.grid_V())
        ok, last_good = _md_safe(ctx, integ, n_md, kT, last_good)        # bias-fling NaN safe
        if (not ok and start_recovery and recovery is None and not any_md_ok
                and float(LAM[i]) > 0.0):
            # The first attempt failed from the entry frame: retrying it is deterministic, so
            # reach this state by a gradual walk from λ=0 instead. Counted as one skipped sweep.
            recovery = _ramp_from_endpoint_a(fep, ctx, integ, kT, float(LAM[i]), last_good,
                                             entry_box, seed)
            ramped = recovery.pop("positions")
            recovery.update(state=int(i), failed_sweep=int(sweep),
                            recovered=bool(ramped is not None))
            if ramped is None:
                raise RuntimeError(
                    f"_md_safe: start recovery could not reach λ-index {i} "
                    f"(λ={float(LAM[i]):.4f}) by a gradual walk from λ=0; attempts "
                    f"{recovery['attempts']}; system is unrecoverably unstable")
            last_good = ramped
            nan_skips += 1
            continue
        any_md_ok = any_md_ok or ok
        if not ok:                                                       # blew up → skip this frame
            nan_skips += 1; consec_fail += 1
            if consec_fail >= _MAX_CONSEC_FAIL:
                raise RuntimeError(f"_md_safe: {consec_fail} consecutive NaN-flings at sweep "
                                   f"{sweep} (λ-index {i}); system is unrecoverably unstable")
            continue
        phys = (rj == 0)                                                 # physical rung: collect + learn g
        if op is not None and phys:
            s = fep.delta_h(ctx)
            lw = op.V(s) / kT                 # bias that generated this configuration
            if adapt_bias:
                op._accumulate(s); op._refresh_dF()
        else:
            lw = 0.0
        u_row = np.array([fep.u_physical(ctx, LAM[l], kT) for l in range(K)])   # at the current rest rung
        if not np.isfinite(u_row).all():                                 # energy blew up though positions were finite
            nan_skips += 1; consec_fail += 1
            if consec_fail >= _MAX_CONSEC_FAIL:
                raise RuntimeError(f"u_physical non-finite for {consec_fail} consecutive sweeps "
                                   f"at sweep {sweep} (λ-index {i}); aborting walk")
            continue                                                     # next sweep re-asserts λ at line top
        consec_fail = 0
        if capture_state_positions and phys:
            # Keep a physically valid configuration for every lambda reached during
            # adaptation.  Frozen production walkers must not all be initialized from
            # the lambda-A geometry: appearing endpoint-B atoms can otherwise begin in
            # a permanently clashing configuration and NaN on every recovery attempt.
            state_positions[i] = last_good
            state_boxes[i] = _context_box(ctx)
        if sweep >= warmup and phys:
            su[i].append(u_row); slw[i].append(lw)
            if diagnostic_atoms and (sweep - warmup) % structural_stride == 0:
                internal, pose = _structural_metrics(
                    last_good, diagnostic_reference, diagnostic_atoms,
                    pose_alignment_atoms)
                internal_rmsd[i].append(internal)
                series_sweep.append(int(sweep))
                series_state.append(int(i))
                series_internal.append(float(internal))
                series_pose.append(float("nan") if pose is None else float(pose))
                if pose is not None:
                    pose_rmsd[i].append(pose)
                    if contact_groups:
                        xyz_now = np.asarray(_positions_nm(last_good))
                        for name, spec in contact_groups.items():
                            distance = float(np.min(
                                np.linalg.norm(
                                    xyz_now[list(spec["ligand"])][:, None, :]
                                    - xyz_now[list(spec["receptor"])][None, :, :],
                                    axis=-1)))
                            contact_distances[name][i].append(distance)
                            series_contacts[name].append(distance)
                        # Live pose-loss abort. Evaluated on the trailing window of the same
                        # series a check on the finished record uses, so an aborted run and a completed one are
                        # judged by identical numbers. Off unless the caller supplies calibrated
                        # thresholds -- see act.poseabort for why they cannot be defaulted.
                        if pose_abort is not None and pose_abort.enabled:
                            verdict = pose_abort.evaluate(
                                series_contacts, (sweep + 1) / max(1, n_sweep))
                            if verdict.get("abort"):
                                verdict["sweep"] = int(sweep)
                                verdict["state"] = int(i)
                                raise PoseLostAbort(verdict)
                    if retain_frames and pose > worst_pose["rmsd_nm"]:
                        worst_pose = {
                            "rmsd_nm": float(pose), "state": int(i), "sweep": int(sweep),
                            "positions_nm": np.asarray(_positions_nm(last_good)).copy(),
                            "box_nm": _box_nm(ctx),
                        }
            if retain_frames:
                retained_final[i] = np.asarray(_positions_nm(last_good)).copy()
                retained_final_box[i] = _box_nm(ctx)
                if frame_stride and (sweep - warmup) % frame_stride == 0:
                    stride_frames.append({
                        "state": int(i), "sweep": int(sweep),
                        "positions_nm": np.asarray(_positions_nm(last_good)).copy(),
                        "box_nm": _box_nm(ctx),
                    })
        ge = g + wl if wl_explore else g                                # proposal sees WL penalty
        if lambda_move == "fixed":
            new_i = i
        elif lambda_move == "gibbs":
            Pm = np.exp((-u_row + ge) - logsumexp(-u_row + ge)); new_i = int(rng.choice(K, p=Pm / Pm.sum()))
        else:
            j = i + (1 if rng.random() < 0.5 else -1)
            new_i = j if (0 <= j < K and rng.random() < np.exp(-((u_row[j]-u_row[i])-(ge[j]-ge[i])))) else i
        jump += abs(new_i - i); i = new_i
        if phys and adapt_weights:                                      # keep g→physical f (MBAR seed)
            P = np.exp((-u_row + g) - logsumexp(-u_row + g)); P /= P.sum()
            upd = P if lambda_move == "gibbs" else (np.arange(K) == i).astype(float)
            g = g - min(0.5, K / (sweep + K)) * (upd - 1.0 / K); g -= g[0]
        if wl_explore and adapt_weights:
            H[i] += 1; wl[i] -= f_wl; wl -= wl[0]                        # penalise the state just visited
            if (sweep + 1) % K == 0 and H.min() > 0 and H.min() >= wl_flat * H.mean():
                f_wl *= 0.5; H[:] = 0                                    # histogram flat → refine penalty
        if Kr > 1:                                                      # REST simulated-tempering hop
            fep.set_lambda(ctx, LAM[i])     # u_row loop left λ at LAM[K-1]; the REST acceptance
            #                                 (ua-ub) is λ-dependent via PME cross-terms, so restore λ_i
            rjp = rj + (1 if rng.random() < 0.5 else -1)
            if 0 <= rjp < Kr:
                ua = fep.rest_energy(ctx, rest_ladder[rjp], kT); ub = fep.rest_energy(ctx, rest_ladder[rj], kT)
                if rng.random() < np.exp(-(ua - ub) + (gr[rjp] - gr[rj])):
                    rj = rjp
            fep.set_rest(ctx, rest_ladder[rj])
            if adapt_weights:
                gr = gr - min(0.5, Kr / (sweep + Kr)) * ((np.arange(Kr) == rj).astype(float) - rest_target)
                gr -= gr[0]
            rest_phys += int(rj == 0)
        if phi is not None:
            cur = np.sign(np.cos(phi(ctx))); cross += int(prev is not None and cur != prev); prev = cur
        if record_trace:
            state_trace.append(int(i)); rest_trace.append(int(rj))
    return {"su": su, "slw": slw, "g": g, "cross": cross, "mix": jump / max(1, n_sweep),
            "N_k": np.array([len(s) for s in su]), "f_wl": f_wl, "nan_skips": nan_skips,
            "start_recovery": recovery,
            # `rest_g` is returned WITHOUT the log(target) term, i.e. in the same convention
            # it is accepted in: a free-energy seed f/kT, not a finished ST weight. The caller
            # feeds the adaptation walk's output into the production walk, and this function
            # adds log(rest_target) on entry -- so returning the finished weight meant the
            # target term was applied twice in production. Measured on a 16-rung ladder, that
            # put an extra -2.708 kT on every hot rung, cutting their target marginal to
            # 0.0667 of the intended value: production spent about 96% of its sweeps at the
            # physical rung instead of 50%, so the ladder was paid for and barely traversed.
            # `rest_phys` is the number that reveals it -- expect ~0.5, not ~0.95.
            "rest_phys": rest_phys / max(1, n_sweep), "Kr": Kr,
            "rest_g": (gr - np.log(rest_target) if Kr > 1 else gr),
            "rest_ladder": (list(map(float, rest_ladder)) if Kr > 1 else None),
            "rest_occupancy": ([float(np.mean(np.asarray(rest_trace) == j))
                                for j in range(Kr)]
                               if (Kr > 1 and record_trace and rest_trace) else None),
            "state_trace": state_trace, "rest_trace": rest_trace,
            "internal_core_rmsd": internal_rmsd, "pose_rmsd": pose_rmsd,
            "contact_distances": contact_distances,
            "state_positions": state_positions, "state_boxes": state_boxes,
            "retained_worst_pose": (worst_pose if worst_pose["positions_nm"] is not None
                                    else None),
            "retained_final_positions": retained_final,
            "retained_final_boxes": retained_final_box,
            "retained_stride_frames": stride_frames,
            "structural_series": {"sweep": series_sweep, "state": series_state,
                                  "internal_core_rmsd_nm": series_internal,
                                  "environment_aligned_pose_rmsd_nm": series_pose,
                                  "contacts": series_contacts}}


def _slice_walker_samples(outputs, K, start_fraction, stop_fraction):
    """Pool the same temporal slice from every independent production trajectory."""
    su, slw = [[] for _ in range(K)], [[] for _ in range(K)]
    for output in outputs:
        for state in range(K):
            n_samples = len(output["su"][state])
            start = int(np.floor(float(start_fraction) * n_samples))
            stop = int(np.floor(float(stop_fraction) * n_samples))
            if stop_fraction >= 1.0:
                stop = n_samples
            su[state].extend(output["su"][state][start:stop])
            slw[state].extend(output["slw"][state][start:stop])
    return su, slw


def _temporal_diagnostics(outputs, K, kT, g):
    """Independent first/second-half BAR and MBAR estimates for stationary production."""
    estimates = []
    for label, start, stop in (("first", 0.0, 0.5), ("second", 0.5, 1.0)):
        su, slw = _slice_walker_samples(outputs, K, start, stop)
        row = {"half": label, "N_k": [len(values) for values in su]}
        try:
            primary, ess, mbar = _estimate(su, slw, K, kT, g)
            row.update(status="complete", dG_bar=float(primary), dG_mbar=float(mbar),
                       ess=[float(x) for x in ess],
                       bar_mbar_difference_kJ_mol=float(abs(primary - mbar)))
        except Exception as exc:
            row.update(status="insufficient_samples", error=str(exc)[:500])
        estimates.append(row)
    if all(row["status"] == "complete" for row in estimates):
        first, second = estimates
        primary = [first["dG_bar"], second["dG_bar"]]
        mbar = [first["dG_mbar"], second["dG_mbar"]]
        return {
            "halves": estimates,
            "half_dG_bar_kJ_mol": primary,
            "half_dG_mbar_kJ_mol": mbar,
            "half_drift_bar_kJ_mol": float(abs(primary[1] - primary[0])),
            "half_drift_mbar_kJ_mol": float(abs(mbar[1] - mbar[0])),
        }
    return {
        "halves": estimates,
        "half_dG_bar_kJ_mol": [], "half_dG_mbar_kJ_mol": [],
        "half_drift_bar_kJ_mol": None, "half_drift_mbar_kJ_mol": None,
    }


def _checkpoint_estimates(outputs, K, kT, g, checkpoint_fractions, n_trajectories,
                          sweeps_per_trajectory, n_md):
    """BAR and MBAR estimates from the leading fraction of every production trajectory."""
    checkpoints = []
    for fraction in sorted(set(float(x) for x in (checkpoint_fractions or ()))):
        if not 0.0 < fraction <= 1.0:
            raise ValueError("checkpoint fractions must be in (0, 1]")
        csu, cslw = [[] for _ in range(K)], [[] for _ in range(K)]
        for ow in outputs:
            for k in range(K):
                count = int(np.ceil(fraction * len(ow["su"][k])))
                csu[k].extend(ow["su"][k][:count])
                cslw[k].extend(ow["slw"][k][:count])
        row = {
            "fraction": fraction,
            "production_md_steps": int(round(
                fraction * n_trajectories * sweeps_per_trajectory * n_md)),
            "N_k": [len(values) for values in csu],
        }
        try:
            cdg, cess, cmbar = _estimate(csu, cslw, K, kT, g)
            row.update(status="complete", dG_bar=float(cdg), dG_mbar=float(cmbar),
                       ess=[float(x) for x in cess],
                       bar_mbar_difference_kJ_mol=float(abs(cdg - cmbar)))
        except Exception as exc:
            row.update(status="insufficient_samples", error=str(exc)[:500])
        checkpoints.append(row)
    return checkpoints


def _collect_retained_frames(outputs, K):
    """Frames the production walkers kept: the worst-pose frame over all walkers, the last frame
    of every (walker, state) and the frames written on the stride."""
    worst = None
    for output in outputs:
        candidate = output.get("retained_worst_pose")
        if candidate is None:
            continue
        if worst is None or candidate["rmsd_nm"] > worst["rmsd_nm"]:
            worst = candidate
    per_state_final = []
    for walker, output in enumerate(outputs):
        for state, positions in enumerate(output.get("retained_final_positions") or ()):
            if positions is None:
                continue
            per_state_final.append({
                "walker": int(walker), "state": int(state),
                "positions_nm": positions,
                "box_nm": (output.get("retained_final_boxes") or [None] * K)[state],
            })
    stride_frames = []
    for walker, output in enumerate(outputs):
        for row in output.get("retained_stride_frames") or ():
            stride_frames.append({
                "walker": int(walker), "state": int(row["state"]),
                "iteration": int(row["sweep"]), "sweep": int(row["sweep"]),
                "positions_nm": row["positions_nm"], "box_nm": row.get("box_nm"),
            })
    return {"maximum_pose_rmsd_frame": worst,
            "per_state_final": per_state_final,
            "stride_frames": stride_frames}


def _concat_structural_series(outputs):
    """Raw structural series of all production walkers, concatenated with walker identity."""
    series = {"walker": [], "sweep": [], "state": [],
              "internal_core_rmsd_nm": [], "environment_aligned_pose_rmsd_nm": []}
    contact_names = sorted({name for output in outputs
                            for name in (output.get("structural_series") or {}).get("contacts", {})})
    for name in contact_names:
        series[f"contact__{name}_nm"] = []
    for walker, output in enumerate(outputs):
        block = output.get("structural_series") or {}
        sweeps = block.get("sweep") or []
        series["walker"].extend([int(walker)] * len(sweeps))
        series["sweep"].extend(int(s) for s in sweeps)
        series["state"].extend(int(s) for s in (block.get("state") or []))
        series["internal_core_rmsd_nm"].extend(
            float(v) for v in (block.get("internal_core_rmsd_nm") or []))
        series["environment_aligned_pose_rmsd_nm"].extend(
            float(v) for v in (block.get("environment_aligned_pose_rmsd_nm") or []))
        for name in contact_names:
            series[f"contact__{name}_nm"].extend(
                float(v) for v in (block.get("contacts", {}).get(name) or []))
    return series


def run_unified_ee(fep, ctx, temperature=298.15, K=16, n_sweep=800, n_md=250, tl=True,
                   phi=None, warmup=None, seed=0, n_pilot=28, lam_build=0.0, lambda_move="auto",
                   temper=True, op=None, auto_K=False, target_kT=6.0, K_min=8, K_max=32,
                   n_walkers=1,
                   bias_kwargs=None, wl_explore="auto", grid=None, bootstrap=0, rest_ladder=None,
                   frozen_production=True, adaptation_sweeps=None, context_factory=None,
                   parallel_walkers=False, max_production_nan_fraction=0.001,
                   walker_initializer=None, production_mode="expanded",
                   stratified_replicates=1, max_parallel_workers=None,
                   checkpoint_fractions=None, diagnostic_atoms=None,
                   pose_alignment_atoms=None, structural_stride=10,
                   retain_frames=False, contact_groups=None, frame_stride=0,
                   pose_abort=None, adaptation_start_recovery=False):
    """Orchestrate one unified-EE estimate: pilot → adaptation → frozen-bias production.

    ``adaptation_start_recovery=True`` declares that the context enters at an endpoint-A (λ=0)
    configuration, so a mid-ladder adaptation start that blows up on its first attempt may be
    reached by a gradual λ walk instead (``ee_walk(start_recovery=True)``). The outcome is
    reported in ``adaptation_lambda_diagnostics["start_recovery"]``.

    By default no adaptive frames enter the estimate.  OPES and SAMS first learn on a
    dedicated trajectory, then independent production walkers use frozen copies of the
    learned bias.  ``context_factory(walker_index)`` may return an independent ``(fep,
    context)`` pair for every walker; with ``parallel_walkers=True`` those contexts run
    concurrently and must be assigned to suitable separate devices by the factory.
    ``production_mode='stratified'`` fixes independent production trajectories at
    every lambda state, guaranteeing endpoint and neighbour coverage while retaining
    ACT torsional tempering and exact local reweighting.

    `temper=False` switches the tempering bias off, leaving a plain λ expanded ensemble. `auto_K=True`
    lets `pilot_grid` size K from the thermodynamic length of the path (adjacent states about
    `target_kT` apart in that metric, between `K_min` and `K_max`), raises `n_sweep` to at least 60
    sweeps per state and uses at least 3 spread walkers — a single walker can't reliably reach
    both endpoints of a long ladder. Raise `K_max` when the pilot's thermodynamic length exceeds
    `target_kT·(K_max − 1)`."""
    kT = KB * temperature
    initial_state = ctx.getState(getPositions=True)
    pos0 = initial_state.getPositions()
    box0 = _context_box(ctx, initial_state)
    if grid is not None:                                        # pinned shared ladder (LAM, g_seed) — for a
        LAM, g_seed = list(grid[0]), np.asarray(grid[1], float)  # start-dependence comparison both runs MUST
        diag = {"K": len(LAM)}                                  # use the *same* grid, else auto-K discretises
    else:                                                       # the two runs differently → pure |ΔΔG| noise
        LAM, g_seed, diag = pilot_grid(
            fep, ctx, kT, K, n_pilot=n_pilot, tl=tl, auto_K=auto_K,
            target_kT=target_kT, K_min=max(2, int(K_min)), K_max=K_max)
    K = len(LAM)                                                # may have been auto-sized to the span
    if lambda_move == "auto":                                   # large auto-K ladders need ±1's forced
        lambda_move = "metropolis" if auto_K else "gibbs"       # diffusion to cover; Gibbs is for good seeds
    if wl_explore == "auto":                                    # WL flat-histogram forces endpoint coverage
        wl_explore = bool(auto_K)                               # in the coverage-limited (span-sized) regime
    if auto_K:
        n_sweep = max(n_sweep, 60 * K); n_walkers = max(n_walkers, 3)   # coverage is SWEEP-limited not
        # walker-limited: splitting a fixed budget over more walkers starves each of the diffusion it needs
        # (8 walkers covered WORSE than 3) — so keep ~3 spread walkers and raise the per-walker sweeps
    _restore_box(ctx, box0)
    ctx.setPositions(pos0); ctx.setVelocitiesToTemperature(temperature * unit.kelvin)
    if not temper:
        fep.set_bias_table(ctx, np.zeros(fep.n_grid)); op = None
    elif op is None:
        op = build_shared_bias(fep, ctx, temperature, lam_build=lam_build, **(bias_kwargs or {}))
        _restore_box(ctx, box0)
        ctx.setPositions(pos0); ctx.setVelocitiesToTemperature(temperature * unit.kelvin)
    rest_g = None                                                       # REST simulated-tempering axis
    if isinstance(rest_ladder, (int, float)):                          # a rest_min float → auto-pilot the
        rest_ladder, rest_g = rest_pilot(fep, ctx, kT, rest_min=float(rest_ladder))   # ladder + TI weights
        _restore_box(ctx, box0)
        ctx.setPositions(pos0); ctx.setVelocitiesToTemperature(temperature * unit.kelvin)
    if production_mode not in ("expanded", "stratified"):
        raise ValueError("production_mode must be 'expanded' or 'stratified'")
    stratified_replicates = max(1, int(stratified_replicates))
    if rest_ladder is not None and len(rest_ladder) > 1:
        n_sweep *= 2                                                    # ~50% of frames go to the hot rungs
    if production_mode == "stratified":
        starts = [state for state in range(K) for _ in range(stratified_replicates)]
        # Preserve the expanded-production integration budget.  Under auto-K the
        # expanded protocol runs n_sweep for each of n_walkers spread walkers.
        total_sweeps = n_sweep * n_walkers if auto_K else n_sweep
        per = max(1, int(np.ceil(total_sweeps / len(starts))))
    else:
        starts = [None] if n_walkers == 1 else [int(round(x)) for x in np.linspace(0, K - 1, n_walkers)]
        per = max(1, n_sweep if auto_K else n_sweep // len(starts))
    warmup = per // 10 if warmup is None else warmup

    # Dedicated learning: adaptive weights/bias are never mixed into stationary production.
    adaptation = None
    g_production = np.asarray(g_seed, float).copy()
    if frozen_production:
        adaptation_sweeps = (max(20 * K, min(max(1, n_sweep // 2), 400))
                             if adaptation_sweeps is None else int(adaptation_sweeps))
        if adaptation_sweeps < K:
            raise ValueError("adaptation_sweeps must be at least the number of lambda states")
        _restore_box(ctx, box0)
        ctx.setPositions(pos0); ctx.setVelocitiesToTemperature(temperature * unit.kelvin, seed)
        adaptation = ee_walk(
            fep, ctx, LAM, op, g_production, kT, adaptation_sweeps, n_md,
            phi=phi, warmup=adaptation_sweeps, seed=seed + 0xA17,
            lambda_move=lambda_move, start_i=K // 2, wl_explore=wl_explore,
            rest_ladder=rest_ladder, rest_g=rest_g, adapt_bias=True,
            adapt_weights=True, record_trace=True, capture_state_positions=True,
            start_recovery=bool(adaptation_start_recovery))
        g_production = np.asarray(adaptation["g"], float); g_production -= g_production[0]
        rest_g = np.asarray(adaptation["rest_g"], float)
    elif parallel_walkers:
        raise ValueError("parallel walkers require frozen_production=True")
    if parallel_walkers and context_factory is None:
        raise ValueError("parallel_walkers=True requires an independent context_factory")

    def run_one(item):
        w, si = item
        owns_context = context_factory is not None
        wfep, wctx = context_factory(w) if owns_context else (fep, ctx)
        wop = op.frozen_copy(wfep) if (frozen_production and op is not None) else op
        start_index = K // 2 if si is None else int(si)
        start_positions = pos0
        start_box = box0
        used_adaptation_snapshot = False
        if frozen_production and adaptation is not None:
            snapshot = adaptation["state_positions"][start_index]
            if snapshot is not None:
                start_positions = snapshot
                snapshot_box = adaptation["state_boxes"][start_index]
                if snapshot_box is not None:
                    start_box = snapshot_box
                used_adaptation_snapshot = True
        _restore_box(wctx, start_box)
        if walker_initializer is None:
            wctx.setPositions(start_positions)
        else:
            walker_initializer(
                w, wfep, wctx, float(LAM[start_index]), start_positions,
                wop, used_adaptation_snapshot)
        wctx.setVelocitiesToTemperature(temperature * unit.kelvin, seed + 10000 + w)
        try:
            return ee_walk(
                wfep, wctx, LAM, wop, g_production if frozen_production else g_seed,
                kT, per, n_md, phi=phi, warmup=warmup, seed=seed + w,
                lambda_move="fixed" if production_mode == "stratified" else lambda_move, start_i=si,
                wl_explore=False if frozen_production else wl_explore,
                rest_ladder=rest_ladder, rest_g=rest_g,
                adapt_bias=not frozen_production, adapt_weights=not frozen_production,
                record_trace=True, diagnostic_atoms=diagnostic_atoms,
                diagnostic_reference=pos0, pose_alignment_atoms=pose_alignment_atoms,
                structural_stride=structural_stride, retain_frames=retain_frames,
                contact_groups=contact_groups, frame_stride=frame_stride,
                # Production only. The adaptation walk is still learning its bias, so an
                # excursion there is expected behaviour rather than a lost pose.
                pose_abort=pose_abort)
        finally:
            if owns_context:
                del wctx, wfep

    work = list(enumerate(starts))
    if parallel_walkers:
        from concurrent.futures import ThreadPoolExecutor
        workers = (len(work) if max_parallel_workers is None else
                   max(1, min(len(work), int(max_parallel_workers))))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(run_one, work))
    else:
        workers = 1
        outputs = [run_one(item) for item in work]

    psu = [[] for _ in range(K)]; pslw = [[] for _ in range(K)]; cross = 0; mix = 0.0; nan_skips = 0
    internal_rmsd = [[] for _ in range(K)]; pose_rmsd = [[] for _ in range(K)]
    contact_pool = {}
    gs = []; rest_phys_list = []; walker_samples = []; traces = []; walker_dG = []
    rest_occupancy_list = []; realised_ladder = None; realised_Kr = None
    for ow in outputs:
        for k in range(K):
            psu[k] += ow["su"][k]; pslw[k] += ow["slw"][k]
        walker_samples.append((ow["su"], ow["slw"]))
        for k in range(K):
            internal_rmsd[k].extend(ow.get("internal_core_rmsd", [[] for _ in range(K)])[k])
            pose_rmsd[k].extend(ow.get("pose_rmsd", [[] for _ in range(K)])[k])
        for name, rows in (ow.get("contact_distances") or {}).items():
            pooled = contact_pool.setdefault(name, [[] for _ in range(K)])
            for k in range(K):
                pooled[k].extend(rows[k])
        traces.append(ow["state_trace"])
        cross += ow["cross"]; mix += ow["mix"]; nan_skips += ow.get("nan_skips", 0)
        gs.append(np.asarray(ow["g"], float)); rest_phys_list.append(ow.get("rest_phys", 1.0))
        if ow.get("rest_occupancy"):
            rest_occupancy_list.append(np.asarray(ow["rest_occupancy"], float))
        if ow.get("rest_ladder"):
            realised_ladder = ow["rest_ladder"]; realised_Kr = int(ow.get("Kr") or 0)
        try:
            walker_dG.append(float(_estimate(ow["su"], ow["slw"], K, kT, g_production)[0]))
        except Exception:
            walker_dG.append(float("nan"))
    production_attempts = max(1, len(starts) * per)
    production_nan_fraction = nan_skips / production_attempts
    if frozen_production and production_nan_fraction > float(max_production_nan_fraction):
        raise RuntimeError(
            f"unstable frozen production: {nan_skips}/{production_attempts} sweeps "
            f"({production_nan_fraction:.3%}) required NaN recovery; limit is "
            f"{float(max_production_nan_fraction):.3%}")
    gfin = g_production if frozen_production else np.mean(gs, axis=0)
    gfin = np.asarray(gfin, float); gfin = gfin - gfin[0]
    rest_phys = float(np.mean(rest_phys_list))
    # The ladder that `rest_pilot` actually built, and how much time each rung got. Without
    # these there is no way to tell a traversed ladder from one whose floor was never reached:
    # `rest_pilot` clips at 16 rungs, so when the thermodynamic length between rest=1 and the
    # requested floor needs more than that, the rungs crowd near 1.0 and the last gap becomes
    # large enough that no hop is ever accepted. That costs the whole mechanism and, with only
    # a scalar `rest_phys` reported, looked identical to a ladder that worked.
    rest_occupancy = (np.mean(np.vstack(rest_occupancy_list), axis=0).tolist()
                      if rest_occupancy_list else None)
    rest_floor_reached = (bool(rest_occupancy and rest_occupancy[-1] > 0.0)
                          if rest_occupancy else None)
    dG_bar, ess, dG_mbar = _estimate(psu, pslw, K, kT, gfin)
    temporal = _temporal_diagnostics(outputs, K, kT, gfin)
    checkpoints = _checkpoint_estimates(outputs, K, kT, gfin, checkpoint_fractions,
                                        len(starts), per, n_md)
    nmed = int(np.median([len(s) for s in psu if len(s)] or [1]))   # moving-block bootstrap: block ~ N^⅓
    blk = max(2, int(round(nmed ** (1.0 / 3.0))))
    sigma = (bar_bootstrap_walkers(walker_samples, K, kT, n_boot=bootstrap,
                                   seed=seed, block=blk)
             if bootstrap else float("nan"))

    # --- sampling-quality diagnostics -----------------------------------------------------------
    # g on the series the estimator actually consumes -- the sampled state's own reduced
    # potential -- not on a structural proxy. N/g is the ABSOLUTE effective sample size, which
    # is what to gate on: the fractional Kish ESS already reported is a weight-degeneracy
    # measure and is uncorrelated with the edge error.
    g_per_state, eff_frames = [], []
    for k in range(K):
        own_u = (np.asarray([row[k] for row in psu[k]], float) if psu[k]
                 else np.empty(0, dtype=float))
        g_k = float(statistical_inefficiency(own_u)) if own_u.size >= 3 else 1.0
        g_per_state.append(g_k)
        eff_frames.append(float(own_u.size) / g_k if g_k > 0 else 0.0)
    # The N^(1/3) block above is short (about 20 ps) against ns-scale drift and can understate
    # sigma. A correlation-aware block is reported ALONGSIDE it rather than instead of it.
    blk_corr = max(2, int(np.ceil(float(np.median(g_per_state)))))
    sigma_corr = (bar_bootstrap_walkers(walker_samples, K, kT, n_boot=bootstrap,
                                        seed=seed, block=blk_corr)
                  if bootstrap else float("nan"))
    overlap_sampled = sampled_overlap_matrix(psu, pslw, K, kT, gfin)
    lambda_diag = discrete_state_diagnostics(traces, K)
    adaptation_diag = (None if adaptation is None else
                       discrete_state_diagnostics([adaptation["state_trace"]], K))
    if adaptation_diag is not None:
        adaptation_diag["start_recovery"] = adaptation.get("start_recovery")
    structural_diag = _summarize_structural_diagnostics(
        internal_rmsd, pose_rmsd, diagnostic_atoms, pose_alignment_atoms)
    structural_diag["contact_retention"] = {
        name: {"per_state": [_series_summary(row) for row in rows],
               "all_states": _series_summary([x for row in rows for x in row])}
        for name, rows in contact_pool.items()}
    finite_walker_dG = np.asarray([x for x in walker_dG if np.isfinite(x)], float)
    walker_std = (float(np.std(finite_walker_dG, ddof=1)) if len(finite_walker_dG) > 1
                  else float("nan"))
    walker_sem = walker_std / np.sqrt(len(finite_walker_dG)) if len(finite_walker_dG) > 1 else float("nan")
    res = {"dG_bar": dG_bar, "ess": ess, "dG_mbar": dG_mbar,
           "ess_per_state": _ess_per_state(ess, K),
           "ess_argmin_state": getattr(ess, "argmin_state", None),
           "cross": cross, "torsion_crossings": cross, "mix": mix / len(starts),
           "N_k": np.array([len(s) for s in psu]), "dG_sams": float((gfin[-1] - gfin[0]) * kT), "sigma": sigma,
           "sigma_corr": sigma_corr, "sigma_block_frames": int(blk),
           "sigma_corr_block_frames": int(blk_corr),
           "g_per_state": g_per_state, "effective_frames_per_state": eff_frames,
           "sampled_overlap_matrix": overlap_sampled,
           "lam_grid": LAM, "dG_ti": float(g_seed[-1] * kT), "tl": tl, "op": op, "n_walkers": len(starts),
           "nan_skips": nan_skips, "rest_phys": rest_phys,
           "rest_ladder_realised": realised_ladder, "rest_rungs": realised_Kr,
           "rest_occupancy": rest_occupancy, "rest_floor_reached": rest_floor_reached,
           "production_nan_fraction": float(production_nan_fraction),
           "production_md_steps": int(len(starts) * per * n_md),
           "adaptation_md_steps": int((adaptation_sweeps or 0) * n_md),
           "production_state_energy_evaluations": int(len(starts) * per * K),
           "adaptation_state_energy_evaluations": int((adaptation_sweeps or 0) * K),
           "frozen_production": bool(frozen_production), "adaptation_sweeps": int(adaptation_sweeps or 0),
           "production_mode": production_mode,
           "stratified_replicates": stratified_replicates if production_mode == "stratified" else 0,
           "parallel_walkers": bool(parallel_walkers),
           "parallel_contexts": int(workers), "lambda_diagnostics": lambda_diag,
           "temporal_diagnostics": temporal,
           "structural_diagnostics": structural_diag,
           "checkpoints": checkpoints,
           "state_traces": traces, "walker_dG": walker_dG,
           "walker_dG_std": walker_std, "walker_dG_sem": walker_sem,
           "adaptation_lambda_diagnostics": adaptation_diag,
           "lambda_grid": [float(x) for x in LAM],
           "pilot_diagnostics": {
               key: ([float(x) for x in np.asarray(value).ravel()]
                     if isinstance(value, np.ndarray) else value)
               for key, value in diag.items()
           },
           "adaptation_weights": [float(x) for x in g_production],
           "adaptation_weight_rms_change": float(np.sqrt(np.mean(
               (np.asarray(g_production) - np.asarray(g_seed)) ** 2))),
           }
    res["consistency_kJ"] = float(abs(res["dG_bar"] - res["dG_sams"]))
    if retain_frames:
        res["retained_frames"] = _collect_retained_frames(outputs, K)
    # Emitted whether or not coordinates were retained: the scalar series is what carries the
    # correlation-aware intervals, and it is cheap.
    res["structural_series"] = _concat_structural_series(outputs)
    return res

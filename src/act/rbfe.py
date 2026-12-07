"""Relative free-energy legs with ACT: hybrid ligand in water, in vacuum or in a protein complex.

Two pieces of System surgery that a relative leg needs:
  * `reorder_system` — `build_hybrid_system` assumes atoms are core-first, but OpenFF emits
    SMILES order; we reorder each ligand System so the MCS core leads (aligned A↔B), uniques
    trail.
  * `append_system` / `combine_protein_hybrid` — the pre-built hybrid `System` can't go through
    the template path, so it is merged into a solvated protein (or water) at the System level.

`run_rbfe` chains: parametrize×2 → `map_ligands` → align/reorder → `build_hybrid_system` →
assemble complex + solvent legs → `create_relative_alchemical_system` → two-leg ΔΔG.

`run_relative_leg` is the entry point for a prepared system: it takes a hybrid in its environment
and samples one leg with ACT (`_run_relative_leg_act`).
"""
from __future__ import annotations

import copy
import contextlib
import random
import hashlib

import numpy as np
import openmm as mm
import openmm.app as app
from openmm import unit

# The force field is defined once, in act.forcefield, which also carries the OPC water
# reasoning. The names below are aliases of its default, and every assembly builder below
# takes an explicit `force_field=`.
from .forcefield import DEFAULT as _DEFAULT_FORCE_FIELD, resolve as _resolve_force_field
from .poseabort import PoseLostAbort

_PROTEIN_FF = _DEFAULT_FORCE_FIELD.protein
_WATER_MODEL = _DEFAULT_FORCE_FIELD.water_model
_LIGAND_BACKEND = _DEFAULT_FORCE_FIELD.ligand_backend   # GAFF2/AM1-BCC; needs antechamber on PATH
_LIGAND_PARAMETER_CACHE = {}


def _nb(system):
    return next(f for f in (system.getForce(i) for i in range(system.getNumForces()))
               if isinstance(f, mm.NonbondedForce))


def reorder_system(system, new_order):
    """New System with particles permuted to `new_order` (new index i = old `new_order[i]`),
    all forces/constraints remapped. Energy-invariant. Handles the amber/OpenFF force set."""
    o2n = {old: new for new, old in enumerate(new_order)}
    out = mm.System()
    out.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    for old in new_order:
        out.addParticle(system.getParticleMass(old))
    for c in range(system.getNumConstraints()):
        p1, p2, d = system.getConstraintParameters(c)
        out.addConstraint(o2n[p1], o2n[p2], d)
    for fi in range(system.getNumForces()):
        f = system.getForce(fi)
        out.addForce(_remap_force(f, o2n, len(new_order)))
    return out


def _remap_force(f, o2n, n):
    if isinstance(f, mm.NonbondedForce):
        g = copy.deepcopy(f)
        while g.getNumParticles() < n:
            g.addParticle(0.0, 0.3, 0.0)
        for old, new in o2n.items():
            g.setParticleParameters(new, *f.getParticleParameters(old))
        for k in range(f.getNumExceptions()):
            p1, p2, qp, s, e = f.getExceptionParameters(k)
            g.setExceptionParameters(k, o2n[p1], o2n[p2], qp, s, e)
        return g
    if isinstance(f, mm.HarmonicBondForce):
        g = mm.HarmonicBondForce()
        for b in range(f.getNumBonds()):
            p1, p2, l, k = f.getBondParameters(b); g.addBond(o2n[p1], o2n[p2], l, k)
        return g
    if isinstance(f, mm.HarmonicAngleForce):
        g = mm.HarmonicAngleForce()
        for a in range(f.getNumAngles()):
            p1, p2, p3, t, k = f.getAngleParameters(a)
            g.addAngle(o2n[p1], o2n[p2], o2n[p3], t, k)
        return g
    if isinstance(f, mm.PeriodicTorsionForce):
        g = mm.PeriodicTorsionForce()
        for t in range(f.getNumTorsions()):
            p1, p2, p3, p4, n_, ph, k = f.getTorsionParameters(t)
            g.addTorsion(o2n[p1], o2n[p2], o2n[p3], o2n[p4], n_, ph, k)
        return g
    if isinstance(f, mm.CMMotionRemover):
        return mm.CMMotionRemover()
    raise NotImplementedError(f"reorder: unhandled force {type(f).__name__}")


def append_system(base, add, n_base):
    """Append `add`'s particles + forces into `base` (indices shifted by `n_base`), merging into
    base's matching force objects so ligand–environment interactions come from the combining
    rules. `base` is mutated; returns `n_base` (the ligand's index offset)."""
    base_nb = _nb(base); add_nb = _nb(add)
    base_globals = {base_nb.getGlobalParameterName(i)
                    for i in range(base_nb.getNumGlobalParameters())}
    for i in range(add_nb.getNumGlobalParameters()):
        name = add_nb.getGlobalParameterName(i)
        default = add_nb.getGlobalParameterDefaultValue(i)
        if name in base_globals:
            j = next(j for j in range(base_nb.getNumGlobalParameters())
                     if base_nb.getGlobalParameterName(j) == name)
            if abs(base_nb.getGlobalParameterDefaultValue(j) - default) > 1e-12:
                raise ValueError(f"global parameter {name!r} has inconsistent defaults")
        else:
            base_nb.addGlobalParameter(name, default); base_globals.add(name)
    for i in range(add.getNumParticles()):
        base.addParticle(add.getParticleMass(i))
        base_nb.addParticle(*add_nb.getParticleParameters(i))
    for i in range(add_nb.getNumParticleParameterOffsets()):
        name, particle, dq, ds, de = add_nb.getParticleParameterOffset(i)
        base_nb.addParticleParameterOffset(name, int(particle) + n_base, dq, ds, de)
    exception_map = {}
    for k in range(add_nb.getNumExceptions()):
        p1, p2, qp, s, e = add_nb.getExceptionParameters(k)
        exception_map[k] = base_nb.addException(p1 + n_base, p2 + n_base, qp, s, e)
    for i in range(add_nb.getNumExceptionParameterOffsets()):
        name, exception, dq, ds, de = add_nb.getExceptionParameterOffset(i)
        base_nb.addExceptionParameterOffset(name, exception_map[int(exception)], dq, ds, de)
    for c in range(add.getNumConstraints()):
        p1, p2, d = add.getConstraintParameters(c)
        base.addConstraint(p1 + n_base, p2 + n_base, d)

    def _force(cls):
        for fi in range(base.getNumForces()):
            if isinstance(base.getForce(fi), cls):
                return base.getForce(fi)
        g = cls(); base.addForce(g); return g

    def _copy_common(src, dst):
        dst.setForceGroup(src.getForceGroup())
        dst.setName(src.getName())
        for i in range(src.getNumGlobalParameters()):
            dst.addGlobalParameter(src.getGlobalParameterName(i),
                                   src.getGlobalParameterDefaultValue(i))
        for i in range(src.getNumEnergyParameterDerivatives()):
            dst.addEnergyParameterDerivative(src.getEnergyParameterDerivativeName(i))
        if hasattr(src, "usesPeriodicBoundaryConditions") and hasattr(dst, "setUsesPeriodicBoundaryConditions"):
            dst.setUsesPeriodicBoundaryConditions(src.usesPeriodicBoundaryConditions())
        if hasattr(src, "getNumTabulatedFunctions") and src.getNumTabulatedFunctions():
            raise NotImplementedError(f"append: tabulated functions in {type(src).__name__}")
        return dst

    def _shift_custom_bond(src):
        dst = _copy_common(src, mm.CustomBondForce(src.getEnergyFunction()))
        for i in range(src.getNumPerBondParameters()):
            dst.addPerBondParameter(src.getPerBondParameterName(i))
        for i in range(src.getNumBonds()):
            a, b, pars = src.getBondParameters(i)
            dst.addBond(int(a) + n_base, int(b) + n_base, pars)
        return dst

    def _shift_custom_angle(src):
        dst = _copy_common(src, mm.CustomAngleForce(src.getEnergyFunction()))
        for i in range(src.getNumPerAngleParameters()):
            dst.addPerAngleParameter(src.getPerAngleParameterName(i))
        for i in range(src.getNumAngles()):
            a, b, c, pars = src.getAngleParameters(i)
            dst.addAngle(int(a) + n_base, int(b) + n_base, int(c) + n_base, pars)
        return dst

    def _shift_custom_torsion(src):
        dst = _copy_common(src, mm.CustomTorsionForce(src.getEnergyFunction()))
        for i in range(src.getNumPerTorsionParameters()):
            dst.addPerTorsionParameter(src.getPerTorsionParameterName(i))
        for i in range(src.getNumTorsions()):
            a, b, c, d, pars = src.getTorsionParameters(i)
            dst.addTorsion(int(a) + n_base, int(b) + n_base,
                           int(c) + n_base, int(d) + n_base, pars)
        return dst

    for fi in range(add.getNumForces()):
        f = add.getForce(fi)
        if isinstance(f, mm.HarmonicBondForce):
            g = _force(mm.HarmonicBondForce)
            for b in range(f.getNumBonds()):
                p1, p2, l, k = f.getBondParameters(b); g.addBond(p1 + n_base, p2 + n_base, l, k)
        elif isinstance(f, mm.HarmonicAngleForce):
            g = _force(mm.HarmonicAngleForce)
            for a in range(f.getNumAngles()):
                p1, p2, p3, t, k = f.getAngleParameters(a)
                g.addAngle(p1 + n_base, p2 + n_base, p3 + n_base, t, k)
        elif isinstance(f, mm.PeriodicTorsionForce):
            g = _force(mm.PeriodicTorsionForce)
            for t in range(f.getNumTorsions()):
                p1, p2, p3, p4, n_, ph, k = f.getTorsionParameters(t)
                g.addTorsion(p1 + n_base, p2 + n_base, p3 + n_base, p4 + n_base, n_, ph, k)
        elif isinstance(f, mm.CustomBondForce):
            base.addForce(_shift_custom_bond(f))
        elif isinstance(f, mm.CustomAngleForce):
            base.addForce(_shift_custom_angle(f))
        elif isinstance(f, mm.CustomTorsionForce):
            base.addForce(_shift_custom_torsion(f))
        elif isinstance(f, (mm.NonbondedForce, mm.CMMotionRemover)):
            pass                                            # NB handled above; one CMM is enough
        else:
            raise NotImplementedError(f"append: unhandled force {type(f).__name__}")
    return n_base


def align_for_hybrid(system_A, system_B, mapping):
    """Reorder both ligand Systems to (shared core in A↔B correspondence, then uniques) so
    `build_hybrid_system` can consume them. Returns (rA, rB, n_core, order_A, order_B)."""
    order_A = list(mapping.core_A) + list(mapping.unique_A)
    order_B = list(mapping.core_B) + list(mapping.unique_B)
    n_core = len(mapping.core_A)
    return reorder_system(system_A, order_A), reorder_system(system_B, order_B), n_core, order_A, order_B


_WATER = {"HOH", "WAT", "TIP3", "TIP3P", "T3P", "SOL"}
_ION_CHARGE = {"NA": 1, "NA+": 1, "K": 1, "K+": 1,
               "CL": -1, "CL-": -1}


def _box_vectors_nm(topology):
    """Return the periodic box as a row-vector matrix in nanometers, if present."""
    vectors = topology.getPeriodicBoxVectors()
    if vectors is None:
        return None
    if unit.is_quantity(vectors):
        return np.asarray(vectors.value_in_unit(unit.nanometer), dtype=float)
    rows = []
    for vector in vectors:
        rows.append(np.asarray(
            vector.value_in_unit(unit.nanometer) if unit.is_quantity(vector) else vector,
            dtype=float))
    return np.asarray(rows, dtype=float)


def _minimum_periodic_distance(first, second, box_vectors_nm=None):
    """Minimum inter-set distance, including neighboring triclinic images.

    OpenMM's solvent coordinates are not guaranteed to be wrapped into the same
    displayed unit cell as an appended solute.  Direct Cartesian clash checks can
    therefore miss a water that overlaps the solute through a periodic image.
    """
    delta = (np.asarray(first, dtype=float)[:, None, :]
             - np.asarray(second, dtype=float)[None, :, :])
    if box_vectors_nm is None:
        return float(np.linalg.norm(delta, axis=-1).min())
    box = np.asarray(box_vectors_nm, dtype=float)
    fractional = delta @ np.linalg.inv(box)
    centered = fractional - np.round(fractional)
    # Fractional rounding is exact for orthorhombic cells.  Checking the adjacent
    # lattice images also makes the result robust for reduced triclinic cells.
    best = np.inf
    for i in (-1.0, 0.0, 1.0):
        for j in (-1.0, 0.0, 1.0):
            for k in (-1.0, 0.0, 1.0):
                image = (centered + np.array((i, j, k))) @ box
                best = min(best, float(np.linalg.norm(image, axis=-1).min()))
    return best


def _solvent_clash_deletions(modeller, environment_positions_nm,
                             ligand_positions, clash_nm, box_vectors_nm):
    """Select overlapping solvent plus charge-balanced ion pairs for deletion."""
    waters = []
    ions = []
    ligand_positions = [np.asarray(position, dtype=float)
                        for position in ligand_positions]
    for residue in modeller.topology.residues():
        name = residue.name.upper()
        if name not in _WATER and name not in _ION_CHARGE:
            continue
        atoms = [atom.index for atom in residue.atoms()]
        distance = min(_minimum_periodic_distance(
            environment_positions_nm[atoms], position, box_vectors_nm)
            for position in ligand_positions)
        if name in _WATER:
            if distance < clash_nm:
                waters.append(residue)
        else:
            ions.append((residue, _ION_CHARGE[name], distance))

    selected = [row for row in ions if row[2] < clash_nm]
    removed_charge = sum(row[1] for row in selected)
    if removed_charge:
        balancing_sign = -1 if removed_charge > 0 else 1
        needed = abs(int(removed_charge))
        selected_residues = {row[0] for row in selected}
        candidates = sorted(
            (row for row in ions
             if row[1] == balancing_sign and row[0] not in selected_residues),
            key=lambda row: (-row[2], str(row[0].id)))
        if len(candidates) < needed:
            raise RuntimeError("cannot remove clashing ions while preserving net charge")
        selected.extend(candidates[:needed])
    if sum(row[1] for row in selected) != 0:
        raise RuntimeError("internal ion-pair deletion failed charge-balance invariant")
    return waters + [row[0] for row in selected]


def _create_env(forcefield, topology, cutoff_nm, hmr):
    return forcefield.createSystem(
        topology, nonbondedMethod=app.PME, nonbondedCutoff=cutoff_nm * unit.nanometer,
        constraints=app.HBonds, rigidWater=True,
        hydrogenMass=(1.5 * unit.amu if hmr else None))


def _assemble(modeller, forcefield, hybrid_system, hybrid_pos, target,
              clash_nm=0.25, cutoff_nm=0.9, hmr=True, fixed_chloride=False):
    """Place the hybrid ligand at `target`, delete clashing waters, build the env System
    (protein/water) and append the hybrid. Returns (system, positions, topology, lig_offset)."""
    hp = np.asarray(hybrid_pos) - np.asarray(hybrid_pos).mean(0) + np.asarray(target)
    env_pos = np.array(modeller.positions.value_in_unit(unit.nanometer))
    box_vectors = _box_vectors_nm(modeller.topology)
    drop = _solvent_clash_deletions(
        modeller, env_pos, [hp], clash_nm, box_vectors)
    if drop:
        modeller.delete(drop)
    if fixed_chloride:
        # Add the basal ligand countercharge after overlapping waters have been removed.
        # Sample bulk water oxygens and choose the most distant from any solute atom
        # or ion under minimum-image distances in the reduced OpenMM cell.
        atoms = list(modeller.topology.atoms())
        xyz = np.asarray(modeller.positions.value_in_unit(unit.nanometer))
        obstacles = [a.index for a in atoms if a.residue.name.upper() not in _WATER
                     and a.element != app.element.hydrogen]
        solutes = np.vstack((hp, xyz[obstacles]))
        waters = [a for a in atoms if a.element == app.element.oxygen
                  and a.residue.name.upper() in _WATER]
        subset = waters[::max(1, len(waters) // 200)]
        def clearance(atom):
            return _minimum_periodic_distance(xyz[[atom.index]], solutes, box_vectors)
        site = max(subset, key=clearance)
        if clearance(site) < 0.7:
            raise RuntimeError("Could not place fixed chloride in bulk water")
        chloride_pos = [modeller.positions[site.index].value_in_unit(unit.nanometer)] * unit.nanometer
        modeller.delete([site.residue])
        ion = app.Topology()
        residue = ion.addResidue("CL", ion.addChain())
        ion.addAtom("CL", app.element.chlorine, residue)
        modeller.add(ion, chloride_pos)
    env_sys = _create_env(forcefield, modeller.topology, cutoff_nm, hmr)
    n_env = env_sys.getNumParticles()
    append_system(env_sys, hybrid_system, n_env)
    positions = np.vstack([np.array(modeller.positions.value_in_unit(unit.nanometer)), hp])
    return env_sys, positions * unit.nanometer, modeller.topology, n_env


def _solvent_box_vectors(hybrid_positions, padding_nm=1.5, box_shape="dodecahedron",
                         box_nm=None):
    """Return solvent-cell vectors sized from the actual hybrid geometry.

    A fixed ligand-solvent box is unsafe for congeneric series: a hybrid about
    2 nm long in a 2.6 nm cube has periodic images inside the nonbonded
    cutoff.  For a rhombic dodecahedron we bound all supplied hybrids by a
    sphere and set the Wigner-Seitz inradius to ``radius + padding``.  An
    explicit ``box_nm`` gives a cube of that edge instead.
    """
    poses = [np.asarray(p, dtype=float) for p in hybrid_positions]
    if not poses or any(p.ndim != 2 or p.shape[1] != 3 or not len(p) for p in poses):
        raise ValueError("hybrid_positions must contain non-empty (n,3) arrays")
    if box_nm is not None:
        d = float(box_nm)
        if d <= 2 * 0.9:
            raise ValueError("explicit solvent box must exceed twice the 0.9 nm cutoff")
        return (mm.Vec3(d, 0, 0), mm.Vec3(0, d, 0), mm.Vec3(0, 0, d))
    padding_nm = float(padding_nm)
    if padding_nm <= 0:
        raise ValueError("solvent padding must be positive")
    shape = str(box_shape).lower()
    if shape == "dodecahedron":
        radius = max(float(np.linalg.norm(p - p.mean(0), axis=1).max()) for p in poses)
        d = 2.0 * (radius + padding_nm)
        return (mm.Vec3(d, 0, 0), mm.Vec3(0, d, 0),
                mm.Vec3(0.5 * d, 0.5 * d, np.sqrt(0.5) * d))
    if shape == "cube":
        span = np.max(np.vstack([np.ptp(p, axis=0) for p in poses]), axis=0)
        size = span + 2.0 * padding_nm
        return (mm.Vec3(size[0], 0, 0), mm.Vec3(0, size[1], 0),
                mm.Vec3(0, 0, size[2]))
    raise ValueError("box_shape must be 'dodecahedron' or 'cube'")


def _cell_center(box_vectors):
    return 0.5 * sum((np.asarray(v, dtype=float) for v in box_vectors), np.zeros(3))


@contextlib.contextmanager
def solvation_rng(seed):
    """Make `Modeller.addSolvent` reproducible, and leave the global RNG as it was found.

    OpenMM's Modeller draws from Python's **global** `random` module -- `random.choice` when
    swapping waters for ions, and `random.random`/`random.gauss` in placement -- and exposes no
    `randomSeed` argument. Unseeded solvation is therefore nondeterministic: the same pose,
    protein and mapping give a different water box on every call, and a start that passes a
    preparation check in one build can fail it in the next.

    Verified: seeding this way gives byte-identical solvated coordinates across repeat calls,
    where unseeded repeats differ.

    The previous global state is restored on exit so seeding a preparation cannot silently
    determine unrelated draws elsewhere in the process.
    """
    if seed is None:
        yield
        return
    state = random.getstate()
    try:
        random.seed(int(seed))
        yield
    finally:
        random.setstate(state)


def solvate_hybrid(hybrid_system, hybrid_pos, box_nm=None, cutoff_nm=0.9, hmr=True,
                   ionic_strength_molar=0.05, solvent_padding_nm=1.5,
                   box_shape="dodecahedron", solvation_seed=None, force_field=None,
                   return_topology=False, fixed_chloride=False):
    """Hybrid ligand in a solute-sized periodic water box.

    Returns ``(system, positions, n_env)``.  ``box_nm`` is an explicit cubic
    override; ``solvent_padding_nm`` is the recommended way to size the box.
    """
    field = _resolve_force_field(force_field)
    ff = field.openmm_forcefield()
    modeller = app.Modeller(app.Topology(), [] * unit.nanometer)
    vectors = _solvent_box_vectors([hybrid_pos], solvent_padding_nm, box_shape, box_nm)
    with solvation_rng(solvation_seed):
        modeller.addSolvent(ff, model=field.water_model,
                            boxVectors=tuple(v * unit.nanometer for v in vectors),
                            ionicStrength=float(ionic_strength_molar) * unit.molar)
    center = _cell_center(vectors)
    sys_, pos, top, n_env = _assemble(modeller, ff, hybrid_system, hybrid_pos,
                                      target=center, cutoff_nm=cutoff_nm, hmr=hmr, fixed_chloride=fixed_chloride)
    # The topology is only built here, so a caller that wants to write the prepared leg as a
    # structure file has to ask for it now.
    return (sys_, pos, n_env, top) if return_topology else (sys_, pos, n_env)


def combine_protein_hybrid(protein, hybrid_system, hybrid_pos, box_padding_nm=1.2,
                           place=None, cutoff_nm=0.9, hmr=True, return_topology=False,
                           ionic_strength_molar=0.05, solvation_seed=None, force_field=None,
                           fixed_chloride=False):
    """Hybrid ligand in a solvated protein (the complex leg). `protein` is path/id/(top,pos).
    Returns (system, positions, n_env), or (system, positions, n_env, topology) if return_topology
    (the topology is needed for pocket χ-bond selection)."""
    if place not in ("keep", "surface"):
        raise ValueError("place must be explicit: 'keep' for positioned ligand coordinates or "
                         "'surface' for a non-binding demo system")
    if isinstance(protein, tuple):
        prot_top, prot_pos = protein
    else:
        import pdbfixer
        fixer = (pdbfixer.PDBFixer(filename=protein) if protein.endswith(".pdb")
                 else pdbfixer.PDBFixer(pdbid=protein))
        fixer.findMissingResidues(); fixer.findMissingAtoms(); fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.0)
        prot_top, prot_pos = fixer.topology, fixer.positions
    field = _resolve_force_field(force_field)
    ff = field.openmm_forcefield()
    modeller = app.Modeller(prot_top, prot_pos)
    n_prot = modeller.topology.getNumAtoms()
    with solvation_rng(solvation_seed):
        modeller.addSolvent(ff, model=field.water_model, padding=box_padding_nm * unit.nanometer,
                            ionicStrength=float(ionic_strength_molar) * unit.molar)
    prot = np.array(modeller.positions.value_in_unit(unit.nanometer))[:n_prot]   # protein only
    if place == "surface":
        target = prot.mean(0) + np.array([0, 0, (prot[:, 2].max() - prot[:, 2].min()) / 2 + 0.4])
    else:
        target = np.asarray(hybrid_pos).mean(0)              # keep docked coords
    sys_, pos, top, n_env = _assemble(modeller, ff, hybrid_system, hybrid_pos,
                                      target=target, cutoff_nm=cutoff_nm, hmr=hmr, fixed_chloride=fixed_chloride)
    return (sys_, pos, n_env, top) if return_topology else (sys_, pos, n_env)


def assemble_shared_hybrid_legs(hybrid_systems, hybrid_positions, protein=None,
                                box_nm=None, box_padding_nm=1.2, clash_nm=0.25,
                                cutoff_nm=0.9, hmr=True, ionic_strength_molar=0.05,
                                solvent_padding_nm=1.5, box_shape="dodecahedron",
                                solvation_seed=None, force_field=None):
    """Assemble several directional hybrids in one identical solvent environment.

    The environment is solvated once and waters clashing with *any* supplied hybrid are
    removed as a union.  Each hybrid is then appended to a freshly parameterized copy of
    that exact topology and coordinate set.  This is intended for forward/reverse closure
    tests where separate calls to :func:`solvate_hybrid` or
    :func:`combine_protein_hybrid` would otherwise differ by random ion placement or one
    direction-specific clashing water.
    """
    if len(hybrid_systems) != len(hybrid_positions) or not hybrid_systems:
        raise ValueError("hybrid_systems and hybrid_positions must have the same nonzero length")
    field = _resolve_force_field(force_field)
    ff = field.openmm_forcefield()
    if protein is None:
        modeller = app.Modeller(app.Topology(), [] * unit.nanometer)
        vectors = _solvent_box_vectors(
            hybrid_positions, solvent_padding_nm, box_shape, box_nm)
        with solvation_rng(solvation_seed):
            modeller.addSolvent(
                ff, model=field.water_model,
                boxVectors=tuple(v * unit.nanometer for v in vectors),
                ionicStrength=float(ionic_strength_molar) * unit.molar)
        center = _cell_center(vectors)
        placed = [np.asarray(pos) - np.asarray(pos).mean(0) + center
                  for pos in hybrid_positions]
    else:
        if not isinstance(protein, tuple):
            raise TypeError("shared complex assembly requires prepared (topology, positions) protein")
        modeller = app.Modeller(*protein)
        with solvation_rng(solvation_seed):
            modeller.addSolvent(
                ff, model=field.water_model, padding=box_padding_nm * unit.nanometer,
                ionicStrength=float(ionic_strength_molar) * unit.molar)
        placed = [np.asarray(pos, dtype=float) for pos in hybrid_positions]

    env_xyz = np.asarray(modeller.positions.value_in_unit(unit.nanometer))
    box_vectors = _box_vectors_nm(modeller.topology)
    drop = _solvent_clash_deletions(
        modeller, env_xyz, placed, clash_nm, box_vectors)
    if drop:
        modeller.delete(drop)
    shared_xyz = np.asarray(modeller.positions.value_in_unit(unit.nanometer))
    outputs = []
    for hybrid, hp in zip(hybrid_systems, placed):
        environment = _create_env(ff, modeller.topology, cutoff_nm, hmr)
        n_env = environment.getNumParticles()
        append_system(environment, hybrid, n_env)
        positions = np.vstack([shared_xyz, hp]) * unit.nanometer
        outputs.append((environment, positions, n_env, modeller.topology))
    return outputs


# χ rotatable-bond axes by atom-name pair — the IUPAC side-chain dihedral bonds. Selecting by name
# (not graph search) naturally excludes backbone (no N–CA / CA–C) and ring bonds (no CG–CD1), so only
# the genuinely rotatable side-chain axes are tempered.
_CHI_AXES = {frozenset(p) for p in (("CA", "CB"), ("CB", "CG"), ("CB", "CG1"), ("CB", "OG"),
             ("CB", "OG1"), ("CB", "SG"), ("CG", "CD"), ("CG", "SD"), ("SD", "CE"),
             ("CD", "CE"), ("CD", "NE"), ("NE", "CZ"))}
# PRO χ bonds (CA–CB, CB–CG) are part of the pyrrolidine ring — tempering them would fight ring
# closure — so proline is excluded; GLY/ALA simply have no χ axis to match.
_NONPROTEIN = {"HOH", "WAT", "TIP3", "TIP", "SOL", "NA", "CL", "K", "MG", "ZN", "CA2", "PRO"}


def pocket_chi_bonds(topology, positions, ligand_atoms, cutoff_nm=0.6):
    """Side-chain χ central bonds of protein residues whose heavy atoms come within `cutoff_nm` of the
    ligand — the pocket 'hot' bonds whose torsions join the tempering coordinate. Returns a set of (i,j) atom-index
    pairs to hand to RelativeEEFep(hot_bonds=...). Backbone and ring bonds are excluded by construction
    (χ-axis name pairs only)."""
    pos = np.asarray(positions.value_in_unit(unit.nanometer)) if unit.is_quantity(positions) else np.asarray(positions)
    lig = sorted(int(a) for a in ligand_atoms)
    lig_xyz = pos[lig]
    hot = set()
    for res in topology.residues():
        if res.name in _NONPROTEIN:
            continue
        ridx = [a.index for a in res.atoms()]
        if set(ridx) & set(lig):
            continue                                          # skip the ligand residue itself
        heavy = [a.index for a in res.atoms() if a.element is not None and a.element.symbol != "H"]
        if not heavy or np.linalg.norm(pos[heavy][:, None, :] - lig_xyz[None, :, :], axis=-1).min() > cutoff_nm:
            continue
        # pocket residue → collect its χ-axis bonds
        rset = set(ridx)
        for bond in topology.bonds():
            i, j = bond.atom1.index, bond.atom2.index
            if i in rset and j in rset and frozenset((bond.atom1.name, bond.atom2.name)) in _CHI_AXES:
                hot.add((i, j))
    return hot


def _superpose_core(pA, pB, core_A, core_B):
    """Kabsch-rotate B's coords so its core overlays A's core (places unique-B sensibly)."""
    a = pA[list(core_A)]; b = pB[list(core_B)]
    ca, cb = a.mean(0), b.mean(0)
    H = (b - cb).T @ (a - ca)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return (pB - cb) @ R.T + ca


def _prepare_hybrid(ligand_A, ligand_B, return_ordering=False, force_field=None):
    """Parametrize both ligands, map, align core-first, build the hybrid System + its core-morph
    targets (state-B core params) + a starting geometry. Returns (hybrid, unique_A, unique_B,
    hybrid_pos, morph_local).

    With `return_ordering=True` a sixth element is appended: the permutation that relates each
    ligand's OWN atom ordering to the hybrid's. Callers that carry per-atom annotations recorded
    against a ligand's own indices (pose groups, pharmacophore atoms) MUST translate them through
    this -- `align_for_hybrid` reorders both ligands to core-first, so a ligand's index `j` is not
    the hybrid's index `j` for either endpoint. Silently skipping the translation produces contact
    groups that point at unrelated atoms.
    """
    from openff.toolkit import Molecule
    from .parametrize import parametrize_molecule
    from .mapping import map_ligands_canonical
    from .hybrid import build_hybrid_system

    # ligand_A/B may be a SMILES string OR a pre-posed OpenFF Molecule (with a conformer) —
    # the latter lets a caller supply a pose, for example one anchored on a crystal structure.
    molA = ligand_A if isinstance(ligand_A, Molecule) else Molecule.from_smiles(ligand_A, allow_undefined_stereo=True)
    molB = ligand_B if isinstance(ligand_B, Molecule) else Molecule.from_smiles(ligand_B, allow_undefined_stereo=True)
    if molA.n_conformers == 0: molA.generate_conformers(n_conformers=1)
    if molB.n_conformers == 0: molB.generate_conformers(n_conformers=1)
    field = _resolve_force_field(force_field)

    def cached_parametrize(molecule):
        from rdkit import Chem
        smiles = Chem.MolToSmiles(
            molecule.to_rdkit(), canonical=True, isomericSmiles=True)
        xyz = np.asarray(molecule.conformers[0].m_as("nanometer"), dtype=np.float64)
        # The force field id is part of the cache key. Keying on the backend alone would let two
        # force fields that share a backend -- Sage 2.1 and Sage 2.2, say -- collide, and the
        # second one would silently receive the first one's parameters.
        key = (smiles, hashlib.sha256(xyz.tobytes()).hexdigest(), field.id)
        cached = _LIGAND_PARAMETER_CACHE.get(key)
        if cached is None:
            system, positions, topology = parametrize_molecule(
                molecule, forcefield=field.ligand_forcefield, backend=field.ligand_backend)
            cached = {
                "system_xml": mm.XmlSerializer.serialize(system),
                "positions_nm": np.asarray(
                    positions.value_in_unit(unit.nanometer), dtype=np.float64),
                "topology": topology,
                "properties": dict(getattr(molecule, "properties", {}) or {}),
            }
            _LIGAND_PARAMETER_CACHE[key] = cached
        else:
            molecule.properties.update(cached["properties"])
        return (mm.XmlSerializer.deserialize(cached["system_xml"]),
                cached["positions_nm"].copy() * unit.nanometer,
                cached["topology"])

    sA, pA, _ = cached_parametrize(molA)
    sB, pB, _ = cached_parametrize(molB)
    pA = np.array(pA.value_in_unit(unit.nanometer)); pB = np.array(pB.value_in_unit(unit.nanometer))

    mapping = map_ligands_canonical(molA.to_rdkit(), molB.to_rdkit())
    rA, rB, n_core, order_A, order_B = align_for_hybrid(sA, sB, mapping)
    hybrid, uA, uB = build_hybrid_system(rA, rB, n_core, return_regions=True)

    # Choose the coordinate reference in canonical molecule order, not call
    # direction.  A->B and B->A therefore start from the same hybrid geometry
    # up to particle permutation, which makes closure a sampling diagnostic
    # instead of a hidden pose-initialization comparison.
    from rdkit import Chem
    key_a = (Chem.MolToSmiles(Chem.RemoveHs(molA.to_rdkit()), canonical=True,
                              isomericSmiles=True), molA.n_atoms)
    key_b = (Chem.MolToSmiles(Chem.RemoveHs(molB.to_rdkit()), canonical=True,
                              isomericSmiles=True), molB.n_atoms)
    if key_a <= key_b:
        pB_sup = _superpose_core(pA, pB, mapping.core_A, mapping.core_B)
        hybrid_pos = np.vstack([pA[order_A], pB_sup[order_B[n_core:]]])
    else:
        pA_sup = _superpose_core(pB, pA, mapping.core_B, mapping.core_A)
        hybrid_pos = np.vstack([pB[order_B[:n_core]], pA_sup[order_A[n_core:]],
                                pB[order_B[n_core:]]])

    nbB = _nb(rB)
    morph_local = {}
    for i in range(n_core):
        q, s, e = nbB.getParticleParameters(i)
        morph_local[i] = (q.value_in_unit(unit.elementary_charge),
                          s.value_in_unit(unit.nanometer), e.value_in_unit(unit.kilojoule_per_mole))
    if return_ordering:
        n_atoms_A = len(order_A)
        # hybrid particle i (i < n_atoms_A) is ligand A's original atom order_A[i]; B's unique
        # atoms follow at n_atoms_A + k for order_B[n_core + k].
        ordering = {
            "n_core": int(n_core),
            "n_atoms_A": int(n_atoms_A),
            "order_A": [int(i) for i in order_A],
            "order_B": [int(i) for i in order_B],
            "hybrid_index_of_A": {int(atom): i for i, atom in enumerate(order_A)},
            "hybrid_index_of_B": {
                **{int(atom): i for i, atom in enumerate(order_B[:n_core])},
                **{int(atom): n_atoms_A + k
                   for k, atom in enumerate(order_B[n_core:])},
            },
        }
        return hybrid, uA, uB, hybrid_pos, morph_local, ordering
    return hybrid, uA, uB, hybrid_pos, morph_local


def _ensure_barostat(system, temperature=298.15, pressure_bar=1.0, frequency=25):
    """Install exactly one Monte Carlo barostat on a periodic alchemical system.

    The helper is deliberately idempotent because prepared endpoint systems may
    already contain a barostat.  Vacuum legs are left unchanged.
    """
    if pressure_bar is None or not system.usesPeriodicBoundaryConditions():
        return False
    found = [system.getForce(i) for i in range(system.getNumForces())
             if isinstance(system.getForce(i), mm.MonteCarloBarostat)]
    if len(found) > 1:
        raise ValueError("periodic system contains more than one MonteCarloBarostat")
    if found:
        barostat = found[0]
        barostat.setDefaultPressure(float(pressure_bar) * unit.bar)
        barostat.setDefaultTemperature(float(temperature) * unit.kelvin)
        barostat.setFrequency(int(frequency))
    else:
        system.addForce(mm.MonteCarloBarostat(
            float(pressure_bar) * unit.bar, float(temperature) * unit.kelvin,
            int(frequency)))
    return True


def run_rbfe(protein, ligand_A, ligand_B, temperature=298.15, run=False, leg_kwargs=None,
             box_nm=None, solvent_padding_nm=1.5, solvent_box_shape="dodecahedron",
             box_padding_nm=1.4, temper_pocket=False, pocket_cutoff_nm=0.6, place=None,
             pocket_residues=()):
    """Relative binding ΔΔG for A→B: parametrize×2 → map → align → hybrid (core morph + unique
    soft-core) → assemble complex + solvent legs → relative alchemy. `run=False` returns the
    built legs; `run=True` returns ΔΔG_bind = ΔG_complex − ΔG_solvent. With `temper_pocket`
    the complex leg also tempers the χ rotamers of pocket residues within `pocket_cutoff_nm` of
    the ligand (all of them, or only `pocket_residues` when given) — the solvent leg has no pocket,
    so it is unaffected."""
    if (isinstance(ligand_A, str) or isinstance(ligand_B, str)) and place != "surface":
        raise ValueError("RBFE requires two positioned OpenFF Molecules with conformers; SMILES "
                         "alone does not define a protein binding pose. Pass place='surface' only "
                         "for an explicit non-binding demo")
    if place != "surface" and (getattr(ligand_A, "n_conformers", 0) == 0
                               or getattr(ligand_B, "n_conformers", 0) == 0):
        raise ValueError("RBFE ligand molecules must already contain positioned conformers")
    place = "surface" if place == "surface" else "keep"
    hybrid, uA, uB, hybrid_pos, morph_local = _prepare_hybrid(ligand_A, ligand_B)
    out = {"n_core": len(morph_local), "n_uniqueA": len(uA), "n_uniqueB": len(uB)}
    n_hyb = hybrid.getNumParticles()
    legs = {}
    s_sys, s_pos, s_env = solvate_hybrid(
        hybrid, hybrid_pos, box_nm=box_nm, solvent_padding_nm=solvent_padding_nm,
        box_shape=solvent_box_shape)
    c_sys, c_pos, c_env, c_top = combine_protein_hybrid(
        protein, hybrid, hybrid_pos, box_padding_nm=box_padding_nm,
        place=place, return_topology=True)
    for name, (sys_, pos, n_env, top) in (("solvent", (s_sys, s_pos, s_env, None)),
                                          ("complex", (c_sys, c_pos, c_env, c_top))):
        morph = {i + n_env: t for i, t in morph_local.items()}
        lk = dict(leg_kwargs or {})
        if name == "complex" and temper_pocket and top is not None:
            ligand = [n_env + i for i in range(n_hyb)]
            if pocket_residues:
                # Targeted ACT pocket torsion CV: only the named residues.  The cutoff-only
                # path below selects every nearby χ bond, often dozens, so a targeted selection
                # has to be an explicit list, not a distance.  These are torsional terms in
                # ACT's biased coordinate, not a scaled protein region.
                from .restregion import select_pocket_chi_bonds
                hot, provenance = select_pocket_chi_bonds(
                    top, pos, ligand, pocket_residues, cutoff_nm=pocket_cutoff_nm)
                out["act_targeted_pocket_torsion_cv"] = provenance
            else:
                hot = pocket_chi_bonds(top, pos, ligand, cutoff_nm=pocket_cutoff_nm)
                out["act_targeted_pocket_torsion_cv"] = {
                    "selector": "cutoff_all_nearby_chi_bonds",
                    "bond_count": len(hot), "cutoff_nm": float(pocket_cutoff_nm),
                    "warning": "untargeted: every χ bond within the cutoff is tempered",
                }
            ak = dict(lk.get("act_kwargs") or {}); bk = dict(ak.get("build_kwargs") or {})
            bk["hot_bonds"] = hot; ak["build_kwargs"] = bk; lk["act_kwargs"] = ak
            out["n_pocket_bonds"] = len(hot)
        legs[name] = run_relative_leg(sys_, [a + n_env for a in uA], [b + n_env for b in uB],
                                      morph, pos, temperature, run, **lk)
    if not run:
        out.update(solvent=legs["solvent"], complex=legs["complex"])
        return out
    sig = float(np.hypot(legs["complex"].get("sigma", legs["complex"].get("ddG", 0.0)),
                         legs["solvent"].get("sigma", legs["solvent"].get("ddG", 0.0))))
    out.update(ddG_bind=legs["complex"]["dG"] - legs["solvent"]["dG"], ddG_sigma=sig,
               solvent=legs["solvent"], complex=legs["complex"])
    return out


def _environment_alignment_atoms(system, ligand_atoms, max_atoms=512):
    """Select heavy atoms from the largest bonded non-ligand component (the protein).

    A prepared leg may consist of an OpenMM System and coordinates only, without residue
    metadata.  The largest covalently connected component is therefore the robust
    topology-free protein identifier; solvent molecules are tiny components.
    """
    ligand_atoms = set(map(int, ligand_atoms))
    adjacency = {i: set() for i in range(system.getNumParticles()) if i not in ligand_atoms}
    for force in system.getForces():
        if not hasattr(force, "getNumBonds") or not hasattr(force, "getBondParameters"):
            continue
        for index in range(force.getNumBonds()):
            try:
                parameters = force.getBondParameters(index)
                a, b = int(parameters[0]), int(parameters[1])
            except (TypeError, ValueError, IndexError):
                continue
            if a in adjacency and b in adjacency:
                adjacency[a].add(b); adjacency[b].add(a)
    components, unseen = [], set(adjacency)
    while unseen:
        root = unseen.pop(); component = {root}; stack = [root]
        while stack:
            atom = stack.pop()
            neighbours = adjacency[atom] & unseen
            unseen.difference_update(neighbours)
            component.update(neighbours); stack.extend(neighbours)
        components.append(component)
    if not components:
        return []
    largest = max(components, key=len)
    if len(largest) < 20:  # solvent/vacuum legs do not have a protein alignment frame
        return []
    heavy = sorted(atom for atom in largest
                   if system.getParticleMass(atom).value_in_unit(unit.dalton) > 1.5)
    if len(heavy) > int(max_atoms):
        take = np.linspace(0, len(heavy) - 1, int(max_atoms), dtype=int)
        heavy = [heavy[index] for index in take]
    return heavy


def _context_box_nm(context):
    state = context.getState()
    getter = getattr(state, "getPeriodicBoxVectors", None)
    if getter is None:
        return None
    return np.asarray([np.asarray(v.value_in_unit(unit.nanometer), dtype=float)
                       for v in getter()])


def _with_equilibrated_frame(frames, positions, box):
    """Attach the equilibrated-endpoint frame the retention policy declares."""
    if positions is None:
        return frames
    frames = dict(frames or {})
    frames["equilibrated_endpoint"] = {"positions_nm": positions, "box_nm": box}
    return frames


def run_relative_leg(system, unique_A, unique_B, morph, positions, temperature, run,
                     platform="CUDA", sampler="act", act_kwargs=None, coion="auto",
                     pressure_bar=1.0, barostat_frequency=25):
    """One single-topology relative leg A→B sampled with ACT.

    ``system`` holds the hybrid ligand in its environment at endpoint A. ``morph`` maps each
    mapped-core atom to its endpoint-B ``(charge, sigma, epsilon)``; ``unique_A`` and ``unique_B``
    are the atoms that exist at one endpoint only. The function morphs the core (``lambda_core``),
    puts the unique atoms on soft-core, adds a barostat to periodic systems and, for a
    charge-changing edge, turns one existing bulk ion into the co-alchemical counter-charge.

    ``run=False`` returns the alchemical system for inspection or endpoint checks. ``run=True``
    samples the leg with :func:`_run_relative_leg_act` and returns its ΔG, a bootstrap σ and the
    diagnostics. ``act_kwargs`` are passed to that function, apart from the hot-region options
    (``hot_region``, ``prest_atoms``, ``boundary_atoms``, ``include_region_hydrogens``,
    ``region_topology``, ``anchor_atoms``) and ``pose_abort``, which are resolved here.
    ``sampler`` is kept for call compatibility and accepts only ``"act"``."""
    from .factory import (create_morph_system, create_relative_alchemical_system,
                          RelativeAlchemicalRegion)
    morphed = create_morph_system(system, morph)               # core charge/LJ A→B (lambda_core)
    alch = create_relative_alchemical_system(morphed.system,
                                             RelativeAlchemicalRegion(unique_A=unique_A,
                                                                      unique_B=unique_B))
    uses_npt = _ensure_barostat(alch.system, temperature, pressure_bar, barostat_frequency)
    from .charge import relative_endpoint_charges
    qa, qb = relative_endpoint_charges(alch.system)
    if coion == "auto" and max(abs(qa), abs(qb)) > 1e-6:
        from .charge import select_neutralizing_coion
        ligand_atoms = set(morph) | set(unique_A) | set(unique_B)
        coion = select_neutralizing_coion(
            alch.system, positions, ligand_atoms, (qa, qb))
    if coion not in (False, None, "auto"):
        from .factory import add_coalchemical_counterion
        if isinstance(coion, bool):
            raise ValueError("coion must be the atom index of an existing bulk counterion, not True")
        _, positions = add_coalchemical_counterion(
            alch.system, positions, counterion_index=int(coion))
    q_after = relative_endpoint_charges(alch.system)
    if coion not in (False, None, "auto") and max(abs(x) for x in q_after) > 1e-7:
        raise RuntimeError(
            f"co-alchemical ion failed zero-charge invariant: endpoints {q_after}")
    if not run:
        return {"alch": alch, "positions": positions, "n_states": None}
    if sampler != "act":
        raise ValueError("sampler must be 'act': this package provides the ACT sampler only")
    from .unified_ee import _flood_molecule
    from .restregion import resolve_hot_region
    act_options = dict(act_kwargs or {})
    # Hot-region selection. The default "whole_ligand" tempers the torsions of the whole
    # bonded ligand; the other modes of act.restregion narrow it. ACT biases a single
    # trajectory and has no cold replica to fall back to, so a conserved anchor group inside
    # the hot region can let the ligand leave its pose ("ligand_minus_anchor" keeps it cold).
    hot_region_mode = str(act_options.pop("hot_region", "whole_ligand"))
    act_prest_atoms = tuple(int(a) for a in (act_options.pop("prest_atoms", ()) or ()))
    act_boundary_atoms = tuple(int(a) for a in (act_options.pop("boundary_atoms", ()) or ()))
    act_region_hydrogens = bool(act_options.pop("include_region_hydrogens", True))
    act_region_topology = act_options.pop("region_topology", None)
    act_anchor_atoms = tuple(int(a) for a in (act_options.pop("anchor_atoms", ()) or ()))
    # Live pose-loss abort. Off unless the caller supplies calibrated thresholds; see
    # act.poseabort for why they cannot be defaulted.
    from .poseabort import policy_from_options
    act_pose_abort = policy_from_options(act_options.pop("pose_abort", None))

    seed = set(int(a) for a in morph) | set(int(a) for a in unique_A) | set(int(a) for a in unique_B)
    full_ligand = _flood_molecule(alch.system, seed)       # the whole bonded ligand
    hot_atoms, act_hot_region = resolve_hot_region(
        alch.system, hot_region_mode, unique_A, unique_B, morph,
        prest_atoms=act_prest_atoms, boundary_atoms=act_boundary_atoms,
        include_hydrogens=act_region_hydrogens, topology=act_region_topology,
        anchor_atoms=act_anchor_atoms)
    ligand = list(hot_atoms)
    # Diagnostics keep the WHOLE ligand as their alignment frame regardless of how much of it
    # is tempered -- narrowing the region must not silently narrow the frame a pose loss is
    # measured against.
    alignment_atoms = _environment_alignment_atoms(alch.system, full_ligand)
    try:
        result = _run_relative_leg_act(alch, ligand, positions, temperature, platform,
                                       diagnostic_atoms=sorted(map(int, morph)),
                                       pose_alignment_atoms=alignment_atoms,
                                       pose_abort=act_pose_abort,
                                       **act_options)
    except PoseLostAbort as abort:
        # A labelled outcome, not a crash. The run stopped on purpose and the record has to
        # say so -- an aborted leg that looks like a failure would be indistinguishable from
        # a node dying, and someone would resubmit it.
        return {"status": "aborted_pose_lost", "success": False,
                "dG_kJ_mol": None, "sigma_kJ_mol": None, "n_states": None,
                "pose_abort": abort.report,
                "act_hot_region": act_hot_region,
                "act_hot_atom_count": len(ligand),
                "act_ligand_atom_count": len(full_ligand),
                "endpoint_charges": tuple(float(x) for x in q_after),
                "uncorrected_endpoint_charges": (float(qa), float(qb)),
                "counterion": None if coion in (False, None, "auto") else int(coion),
                "ensemble": "NPT" if uses_npt else "NVT",
                "pressure_bar": float(pressure_bar) if uses_npt else None}
    result["act_hot_region"] = act_hot_region
    result["act_hot_atom_count"] = len(ligand)
    result["act_ligand_atom_count"] = len(full_ligand)
    result["endpoint_charges"] = tuple(float(x) for x in q_after)
    result["uncorrected_endpoint_charges"] = (float(qa), float(qb))
    result["counterion"] = None if coion in (False, None, "auto") else int(coion)
    result["ensemble"] = "NPT" if uses_npt else "NVT"
    result["pressure_bar"] = float(pressure_bar) if uses_npt else None
    result["success"] = True
    return result


def _run_relative_leg_act(alch, ligand_atoms, positions, temperature, platform="CUDA",
                          n_sweep=1500, n_md=250, rest_min=0.05, lam_build=0.5, bootstrap=40,
                          equil_steps=2000, seed=0, dt_ps=0.002, friction=1.0, build_kwargs=None,
                          max_retries=4, rest_ladder=None, n_walkers=3,
                          frozen_production=True, adaptation_sweeps=None,
                          parallel_walkers=False, device_indices=None,
                          max_production_nan_fraction=0.001,
                          production_mode="expanded", stratified_replicates=1,
                          checkpoint_fractions=None, minimum_lambda_states=8,
                          minimum_physical_ess=0.2,
                          maximum_bar_mbar_difference_kJ=1.0,
                          maximum_half_drift_kJ=1.0,
                          maximum_pose_rmsd_nm=None,
                          diagnostic_atoms=None, pose_alignment_atoms=None,
                          structural_stride=10, retain_frames=False, frame_stride=0,
                          contact_groups=None, pose_abort=None):
    """ACT (λ-EE × γ-tempering) on one relative leg. Equilibrate at state A, then run_unified_ee
    along the three-stage path with auto-K + Wang-Landau coverage + a bootstrap σ. The slow ligand
    rotamer interconverts under the OPES bias at every λ and is reweighted out, so the leg ΔG is
    rotamer-equilibrated rather than frozen at the input pose. Returns the leg record: ``dG``,
    its bootstrap ``sigma`` (also under the older key ``ddG``), the diagnostics and the
    ``convergence`` checks.

    The tempering bias on a fragile hybrid geometry can occasionally fling a torsion to NaN,
    depending on the trajectory. `_md_safe` recovers in-loop; the staged soft-core minimization
    clears the worst overlaps; and on top of those, the *whole leg* is retried up to `max_retries` with
    fresh velocities + a new walk seed, because a different trajectory avoids the fling."""
    from .unified_ee import RelativeEEFep, run_unified_ee, torsion_phi
    if not unit.is_quantity(positions):
        positions = positions * unit.nanometer
    base_system_xml = mm.XmlSerializer.serialize(alch.system)
    platform_obj = mm.Platform.getPlatformByName(platform)
    if isinstance(device_indices, str):
        device_indices = [x.strip() for x in device_indices.split(",") if x.strip()]
    elif device_indices is not None:
        device_indices = [str(x) for x in device_indices]
    if parallel_walkers and platform == "CUDA" and not device_indices:
        raise ValueError("parallel CUDA ACT requires explicit device_indices")
    max_parallel_workers = (len(device_indices or []) if parallel_walkers else 1)

    def make_context(walker_index):
        system = mm.XmlSerializer.deserialize(base_system_xml)
        wfep = RelativeEEFep(system, ligand_atoms, rest_min=rest_min, **(build_kwargs or {}))
        winteg = mm.LangevinMiddleIntegrator(
            temperature * unit.kelvin, friction / unit.picosecond, dt_ps * unit.picosecond)
        properties = {}
        if device_indices and platform in ("CUDA", "OpenCL"):
            properties["DeviceIndex"] = device_indices[walker_index % len(device_indices)]
        wctx = (mm.Context(wfep.system, winteg, platform_obj, properties)
                if properties else mm.Context(wfep.system, winteg, platform_obj))
        return wfep, wctx

    def initialize_walker(walker_index, wfep, wctx, start_lambda, start_positions,
                          frozen_bias, used_adaptation_snapshot):
        """Prepare the actual lambda state before stationary production.

        Adaptation snapshots are already valid at their lambda and need only a local
        relaxation.  The fallback path first relaxes at the soft-core midpoint so an
        endpoint-B walker is never launched directly from endpoint-A dummy geometry.
        The learned bias is applied only after the physical target state is stable.
        """
        wctx.setPositions(start_positions)
        wfep.set_bias_table(wctx, np.zeros(wfep.n_grid))
        if not used_adaptation_snapshot:
            wfep.set_lambda(wctx, 0.5)
            mm.LocalEnergyMinimizer.minimize(wctx, maxIterations=300)
        wfep.set_lambda(wctx, start_lambda)
        mm.LocalEnergyMinimizer.minimize(wctx, maxIterations=700)
        if frozen_bias is not None:
            wfep.set_bias_table(wctx, frozen_bias.grid_V())

    max_retries = max(1, int(max_retries))     # always attempt once (else `r` is unbound below)
    for attempt in range(max_retries):
        try:
            fep, ctx = make_context(0)
            integ = ctx.getIntegrator()
            phi = torsion_phi(fep.track)
            fep.set_bias_table(ctx, np.zeros(fep.n_grid))
            ctx.setPositions(positions)                            # fresh start each attempt
            # staged minimization: relax at the soft-core midpoint FIRST (both unique-A and unique-B
            # partially coupled, so each group feels its surroundings) to clear fragile overlaps that
            # let the tempering bias fling a torsion to NaN; then settle at state A.
            fep.set_lambda(ctx, 0.5); mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=500)
            fep.set_lambda(ctx, 0.0); mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=1000)
            ctx.setVelocitiesToTemperature(temperature * unit.kelvin, seed + attempt)   # fresh trajectory
            integ.step(equil_steps)
            # Keep the equilibrated endpoint-A frame; it is returned with the result.
            equilibrated = np.asarray(ctx.getState(getPositions=True).getPositions()
                                      .value_in_unit(unit.nanometer), dtype=float)
            equilibrated_box = _context_box_nm(ctx)
            r = run_unified_ee(fep, ctx, temperature=temperature, n_sweep=n_sweep, n_md=n_md, tl=True,
                               phi=phi, lam_build=lam_build, seed=seed + 1000 * attempt, auto_K=True,
                               K_min=max(2, int(minimum_lambda_states)),
                               bootstrap=bootstrap, rest_ladder=rest_ladder, n_walkers=n_walkers,
                               frozen_production=frozen_production,
                               adaptation_sweeps=adaptation_sweeps,
                               context_factory=make_context,
                               parallel_walkers=parallel_walkers,
                               max_production_nan_fraction=max_production_nan_fraction,
                               walker_initializer=initialize_walker,
                               production_mode=production_mode,
                               stratified_replicates=stratified_replicates,
                               max_parallel_workers=max_parallel_workers,
                               checkpoint_fractions=checkpoint_fractions,
                               diagnostic_atoms=diagnostic_atoms,
                               pose_alignment_atoms=pose_alignment_atoms,
                               structural_stride=structural_stride,
                               retain_frames=retain_frames,
                               # Without a stride, ACT keeps per-state finals and no time series.
                               frame_stride=frame_stride,
                               contact_groups=contact_groups,
                               pose_abort=pose_abort,
                               # The warm-up above ends at endpoint A, which is the
                               # precondition for the gradual-walk start recovery.
                               adaptation_start_recovery=True)
            break
        except PoseLostAbort:
            # NEVER retried. A lost pose is a deterministic verdict about this trajectory, not a
            # stochastic blow-up -- retrying would spend the GPU-hours the abort exists to save.
            # It must also be caught BEFORE the generic handler below, whose retry tokens include
            # "consecutive", which the abort message legitimately contains.
            raise
        except Exception as ex:                                    # retry only stochastic blow-ups
            msg = str(ex).lower()
            retry = any(t in msg for t in ("nan", "inf", "illegal memory", "invoking kernel",
                                           "estimate failed", "unrecoverably unstable",
                                           "consecutive", "endpoints"))
            if attempt < max_retries - 1 and retry:
                continue
            raise
    lambda_diag = r["lambda_diagnostics"]
    estimator_delta = abs(float(r["dG_bar"]) - float(r["dG_mbar"]))
    ess_min = float(min(r["ess"]))
    temporal = dict(r.get("temporal_diagnostics") or {})
    half_drift = temporal.get("half_drift_bar_kJ_mol")
    structural = dict(r.get("structural_diagnostics") or {})
    adaptation_diag = r.get("adaptation_lambda_diagnostics")
    adaptation_complete = bool(
        adaptation_diag is not None
        and adaptation_diag.get("states_visited") == len(r["lam_grid"]))
    structural_present = bool(
        structural.get("diagnostic_atom_count", 0) > 0
        and structural.get("internal_core_rmsd", {}).get("samples", 0) > 0)
    # Pose retention. A leg that quietly walks out of its binding mode produces a precise,
    # reversible, meaningless number, so the receptor-aligned core RMSD is a gate and not
    # only a recorded value. ``None`` leaves it
    # unjudged (a solvent leg has no receptor frame).
    pose_median = (structural.get("environment_aligned_pose_rmsd") or {}).get("median_nm")
    pose_retained = None
    if maximum_pose_rmsd_nm is not None and pose_median is not None:
        pose_retained = bool(float(pose_median) <= float(maximum_pose_rmsd_nm))
    convergence = {
        "all_states_visited": bool(np.all(np.asarray(r["N_k"]) > 0)),
        "lambda_mixing_required": bool(r["production_mode"] == "expanded"),
        "every_walker_crossed_lambda": (None if r["production_mode"] == "stratified" else bool(
            lambda_diag["walkers"] and all(
                row["endpoint_passages"] > 0 for row in lambda_diag["walkers"]))),
        "ess_min_at_least_0_2": bool(ess_min >= float(minimum_physical_ess)),
        "bar_mbar_within_1_kJ": bool(
            estimator_delta <= float(maximum_bar_mbar_difference_kJ)),
        "half_drift_within_gate": bool(
            half_drift is not None and half_drift <= float(maximum_half_drift_kJ)),
        "adaptation_coverage_complete": adaptation_complete,
        "structural_diagnostics_present": structural_present,
        "pose_retained": pose_retained,
        "pose_median_rmsd_nm": (None if pose_median is None else float(pose_median)),
        "maximum_pose_rmsd_nm": (None if maximum_pose_rmsd_nm is None
                                 else float(maximum_pose_rmsd_nm)),
        "no_nan_skips": bool(int(r.get("nan_skips", 0)) == 0),
        "lambda_refinement_recommended": bool(
            ess_min < float(minimum_physical_ess)
            or estimator_delta > float(maximum_bar_mbar_difference_kJ)),
    }
    return {"dG": float(r["dG_bar"]), "ddG": float(r["sigma"]), "sigma": float(r["sigma"]),
            "attempts": attempt + 1,
            "dt_ps": float(dt_ps), "equilibration_md_steps": int(equil_steps),
            "n_states": len(r["lam_grid"]), "cross": int(r["cross"]),
            "torsion_crossings": int(r["torsion_crossings"]),
            "ess": tuple(float(e) for e in r["ess"]), "unvisited": int((r["N_k"] == 0).sum()),
            # Full per-λ reweighting profile.  The (min, max) pair alone said ESS collapsed
            # somewhere without saying where, and the profile could not be recovered afterwards
            # because the log weights were never stored.
            "ess_per_state": [float(v) for v in (r.get("ess_per_state") or ())],
            "ess_argmin_state": r.get("ess_argmin_state"),
            "structural_series": r.get("structural_series"),
            "lambda_mix": float(r["mix"]),
            "lambda_round_trips": int(lambda_diag["round_trips"]),
            "lambda_endpoint_passages": int(lambda_diag["endpoint_passages"]),
            "lambda_walker_diagnostics": tuple(lambda_diag["walkers"]),
            "lambda_state_traces": tuple(tuple(int(x) for x in trace) for trace in r["state_traces"]),
            "consistency_kJ": float(r["consistency_kJ"]),
            # Not a free-energy estimate: in frozen stratified production the SAMS weights come
            # only from the short adaptation phase, so this is a provenance span.
            "adaptation_lambda_weight_endpoint_span_kJ_mol": float(r["dG_sams"]),
            "dG_mbar": float(r["dG_mbar"]),
            "half_dG": tuple(float(x) for x in temporal.get("half_dG_bar_kJ_mol", ())),
            "half_drift": (None if half_drift is None else float(half_drift)),
            "half_dG_mbar": tuple(float(x) for x in temporal.get("half_dG_mbar_kJ_mol", ())),
            "half_drift_mbar": temporal.get("half_drift_mbar_kJ_mol"),
            "temporal_diagnostics": temporal,
            "structural_diagnostics": structural,
            "adaptation_lambda_diagnostics": adaptation_diag,
            "adaptation_weights": tuple(float(x) for x in r.get("adaptation_weights", ())),
            "adaptation_weight_rms_change": float(
                r.get("adaptation_weight_rms_change", float("nan"))),
            "pilot_diagnostics": r.get("pilot_diagnostics"),
            "lambda_grid": tuple(float(x) for x in r.get("lambda_grid", ())),
            "n_walkers": int(r["n_walkers"]),
            "walker_dG": tuple(float(x) for x in r["walker_dG"]),
            "walker_dG_std": float(r["walker_dG_std"]),
            "walker_dG_sem": float(r["walker_dG_sem"]),
            # Uncertainty and overlap diagnostics computed in run_unified_ee.
            "sigma_corr": r.get("sigma_corr"),
            "sigma_block_frames": r.get("sigma_block_frames"),
            "sigma_corr_block_frames": r.get("sigma_corr_block_frames"),
            "g_per_state": r.get("g_per_state"),
            "effective_frames_per_state": r.get("effective_frames_per_state"),
            "sampled_overlap_matrix": r.get("sampled_overlap_matrix"),
            "N_k": tuple(int(n) for n in r["N_k"]),
            "n_tempered": len(fep.tempered), "nan_skips": int(r.get("nan_skips", 0)),
            "production_nan_fraction": float(r.get("production_nan_fraction", 0.0)),
            "production_md_steps": int(r.get("production_md_steps", 0)),
            "adaptation_md_steps": int(r.get("adaptation_md_steps", 0)),
            "production_state_energy_evaluations": int(
                r.get("production_state_energy_evaluations", 0)),
            "adaptation_state_energy_evaluations": int(
                r.get("adaptation_state_energy_evaluations", 0)),
            # `rest_on` from the REALISED ladder, not from whether a float was passed in.
            # The argument being non-None only means a ladder was requested; it says nothing
            # about whether `rest_pilot` built one with more than one rung or whether the
            # walker ever left the physical rung.
            "rest_phys": float(r.get("rest_phys", 1.0)),
            "rest_on": bool((r.get("rest_rungs") or 0) > 1),
            "rest_requested": rest_ladder is not None,
            "rest_rungs": r.get("rest_rungs"),
            "rest_ladder_realised": r.get("rest_ladder_realised"),
            "rest_occupancy": r.get("rest_occupancy"),
            "rest_floor_reached": r.get("rest_floor_reached"),
            "frozen_production": bool(r["frozen_production"]),
            "production_mode": str(r["production_mode"]),
            "stratified_replicates": int(r["stratified_replicates"]),
            "adaptation_sweeps": int(r["adaptation_sweeps"]),
            "parallel_walkers": bool(r["parallel_walkers"]),
            "logical_contexts": int(r["n_walkers"]),
            "resident_contexts": int(r["parallel_contexts"]),
            "parallel_contexts": int(r["parallel_contexts"]),
            "allocated_gpus": max(1, len(set(device_indices or ()))),
            "checkpoints": r.get("checkpoints", []),
            "retained_frames": _with_equilibrated_frame(
                r.get("retained_frames"), equilibrated, equilibrated_box),
            "convergence": convergence, "sampler": "act"}


def run_rhfe(ligand_A, ligand_B, temperature=298.15, run=True, leg_kwargs=None,
             box_nm=None, solvent_padding_nm=1.5,
             solvent_box_shape="dodecahedron"):
    """Relative hydration free energy ΔΔG_hyd(A→B) = ΔG_solvent − ΔG_vacuum — a protein-free,
    known-answer validation of the whole RBFE stack (e.g. benzene→phenol ≈ −24 kJ/mol from
    FreeSolv). Same hybrid (core morph + unique soft-core) transformed in water and in vacuum."""
    hybrid, uA, uB, hybrid_pos, morph_local = _prepare_hybrid(ligand_A, ligand_B)
    kw = leg_kwargs or {}
    vac = run_relative_leg(hybrid, list(uA), list(uB), dict(morph_local),
                           hybrid_pos * unit.nanometer, temperature, run, **kw)
    s_sys, s_pos, n_env = solvate_hybrid(
        hybrid, hybrid_pos, box_nm=box_nm, solvent_padding_nm=solvent_padding_nm,
        box_shape=solvent_box_shape)
    morph_s = {i + n_env: t for i, t in morph_local.items()}
    solv = run_relative_leg(s_sys, [a + n_env for a in uA], [b + n_env for b in uB], morph_s,
                            s_pos, temperature, run, **kw)
    if not run:
        return {"vacuum": vac, "solvent": solv}
    return {"ddG_hyd": solv["dG"] - vac["dG"], "solvent": solv, "vacuum": vac}


def run_rbfe_network(ligands, protein, ref=0, run=False, min_similarity=0.4, redundancy=1,
                     leg_kwargs=None, low_score_warn=0.5, runner=None, runner_kwargs=None,
                     posed_ligands=None):
    """RBFE over a ligand set: `plan_network` chooses the edges from the pair scores, each runs `run_rbfe` with the
    3D-disambiguated mapping, and `solve_network` + `cycle_closures` combine them into
    cycle-closed per-ligand binding free energies with a consistency QC. Each edge carries its
    `mapping_score` (low scores flagged) for triage.

    `ligands` are SMILES. `run=False` returns just the plan (edges + per-edge map quality, no
    compute); `run=True` runs every edge and returns per-ligand ΔG_bind (relative to `ref`)."""
    from openff.toolkit import Molecule
    from .mapping import map_ligands, mapping_score, plan_network
    from .network import solve_network, cycle_closures
    runner = runner or run_rbfe
    if run and runner is run_rbfe and posed_ligands is None:
        raise ValueError("production RBFE networks require posed_ligands (one positioned OpenFF "
                         "Molecule per SMILES); network SMILES are used only for planning")

    mols = []
    for smi in ligands:
        m = Molecule.from_smiles(smi, allow_undefined_stereo=True)
        m.generate_conformers(n_conformers=1)
        mols.append(m.to_rdkit())
    n = len(ligands)
    edges = plan_network(mols, min_similarity=min_similarity, redundancy=redundancy)
    edge_info = []
    for (i, j) in edges:
        mp = map_ligands(mols[i], mols[j])
        sc = mapping_score(mp)
        edge_info.append({"edge": (i, j), "map_score": sc, "n_core": mp.n_core,
                          "warn_low_similarity": sc < low_score_warn})
    out = {"n_ligands": n, "edges": edges, "edge_info": edge_info, "reference": ref}
    if not run:
        return out

    ddG, err = [], []
    for info in edge_info:
        i, j = info["edge"]
        inputs = posed_ligands if posed_ligands is not None else ligands
        res = runner(protein, inputs[i], inputs[j], run=True, leg_kwargs=leg_kwargs,
                     **(runner_kwargs or {}))
        d = res["ddG_bind"]
        e = res.get("ddG_sigma") or (res["complex"]["ddG"] ** 2 + res["solvent"]["ddG"] ** 2) ** 0.5
        info.update(ddG_bind=d, ddG_bind_err=e)
        ddG.append(d); err.append(e)
    dG, dG_err = solve_network(n, edges, ddG, err, ref=ref)
    closures = cycle_closures(n, edges, ddG)
    out.update(dG_bind=dG, dG_bind_err=dG_err, cycle_closures=closures,
               max_cycle_closure=max((abs(c) for c in closures), default=0.0))
    return out

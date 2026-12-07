"""Explicit selection of the hot region and of targeted pocket bonds.

The hot region is the set of atoms whose torsions ACT tempers. It is resolved chemically, from
the unique atoms outward, and every selection comes back with its exact indices, readable labels
and a hash, so a result records what was tempered. Nothing downstream infers a hot region; it is
handed one.

``morph`` is **not** "the perturbed atoms". It carries every mapped atom whose parameters differ
at all between the endpoints, and for separately charged endpoints that is nearly the whole core.
A "compact" region defined from the ``morph`` keys would reproduce the whole ligand, which is why
``morph`` is recorded in the provenance and never unioned into a region.

Modes
-----
``whole_ligand``
    The full bonded ligand.  This is the default.
``alchemical_region``
    ``unique_A | unique_B``, plus the mapped attachment atom(s) bonded to them, plus any
    explicitly listed one-bond boundary atoms, plus (by default) the hydrogens bonded to
    those heavy atoms.  The conserved core stays cold.
``ligand_minus_anchor``
    The whole ligand except a listed anchor group and the hydrogens on it.
``alchemical_plus_prest``
    ``alchemical_region`` plus an explicitly listed protein atom set.  The protein atoms are
    never inferred from a distance cutoff here; they are passed in and recorded.
"""
from __future__ import annotations

import collections
import hashlib

import numpy as np
import openmm as mm
from openmm import unit

HOT_REGION_MODES = ("alchemical_region", "whole_ligand", "alchemical_plus_prest",
                    "ligand_minus_anchor")

# Mass bands wide enough to survive hydrogen-mass repartitioning, which moves H up to ~3-4 amu
# and shaves the heavy partner.  A zero mass is a virtual site (OPC extra point), not hydrogen.
_HYDROGEN_MAX_AMU = 4.5


def _bond_adjacency(system):
    """Bonded adjacency from the harmonic bond force *and* constraints.

    H-X bonds are usually constrained rather than represented in the bond force, so a
    bond-force-only graph silently drops every hydrogen.
    """
    adjacency = collections.defaultdict(set)
    force = next((f for f in (system.getForce(i) for i in range(system.getNumForces()))
                  if isinstance(f, mm.HarmonicBondForce)), None)
    if force is not None:
        for i in range(force.getNumBonds()):
            a, b, _, _ = force.getBondParameters(i)
            adjacency[int(a)].add(int(b))
            adjacency[int(b)].add(int(a))
    for i in range(system.getNumConstraints()):
        a, b, _ = system.getConstraintParameters(i)
        adjacency[int(a)].add(int(b))
        adjacency[int(b)].add(int(a))
    return adjacency


def _flood(adjacency, seed):
    seen, stack = set(int(s) for s in seed), [int(s) for s in seed]
    while stack:
        node = stack.pop()
        for neighbour in adjacency[node]:
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    return seen


def _is_hydrogen(system, atom):
    mass = system.getParticleMass(int(atom)).value_in_unit(unit.amu)
    return 0.0 < mass <= _HYDROGEN_MAX_AMU


def _atom_labels(topology, atoms):
    """``{index: "RESNAME<resid>:ATOMNAME"}`` so a saved region is readable without the System."""
    if topology is None:
        return {}
    wanted = set(int(a) for a in atoms)
    labels = {}
    for residue in topology.residues():
        for atom in residue.atoms():
            if int(atom.index) in wanted:
                labels[int(atom.index)] = f"{residue.name}{residue.id}:{atom.name}"
    return labels


def _region_hash(mode, atoms):
    digest = hashlib.sha256()
    digest.update(str(mode).encode())
    for atom in sorted(int(a) for a in atoms):
        digest.update(b":")
        digest.update(str(atom).encode())
    return digest.hexdigest()


def cmap_conflicts(system, atoms):
    """Indices of CMAP torsion terms that intersect ``atoms``.

    A hot region may not intersect a CMAP term, because the torsion scaling does not cover
    CMAP.  Checking here gives a clear error at selection time.  A force field without CMAP
    (Amber14, for example) always returns an empty list.
    """
    hot = set(int(a) for a in atoms)
    conflicts = []
    for index in range(system.getNumForces()):
        force = system.getForce(index)
        if not isinstance(force, mm.CMAPTorsionForce):
            continue
        for torsion in range(force.getNumTorsions()):
            row = force.getTorsionParameters(torsion)
            if any(int(a) in hot for a in row[1:]):
                conflicts.append({"force": index, "torsion": torsion})
    return conflicts


def resolve_hot_region(system, mode, unique_A, unique_B, morph=(), *,
                       prest_atoms=(), boundary_atoms=(), include_hydrogens=True,
                       topology=None, anchor_atoms=()):
    """Resolve a hot region and its provenance.

    Returns ``(atoms, provenance)`` where ``atoms`` is a sorted tuple of ints.  ``morph`` is
    accepted only so the provenance can record how much *smaller* the compact region is than the
    morph set; it is deliberately **never** unioned into the region (see the module docstring).
    """
    if mode not in HOT_REGION_MODES:
        raise ValueError(f"unknown hot-region mode {mode!r}; expected one of {HOT_REGION_MODES}")

    n_particles = system.getNumParticles()
    unique = set(int(a) for a in unique_A) | set(int(a) for a in unique_B)
    if not unique:
        raise ValueError("hot-region resolution needs a non-empty unique-atom set")
    for atom in unique:
        if not 0 <= atom < n_particles:
            raise IndexError(f"unique atom {atom} outside System of {n_particles} particles")

    adjacency = _bond_adjacency(system)
    ligand = _flood(adjacency, unique)

    boundary = set(int(a) for a in boundary_atoms)
    unknown_boundary = sorted(boundary - ligand)
    if unknown_boundary:
        raise ValueError(
            f"preregistered boundary atoms are not part of the ligand: {unknown_boundary}")

    # Mapped core *heavy* atoms directly bonded to a unique atom: the chemical attachment point.
    # Restricted to heavy atoms deliberately — a hydrogen hanging off a unique atom is part of the
    # perturbed group, not an attachment point, and letting it land here would make
    # ``include_hydrogens=False`` a no-op for exactly those hydrogens.
    attachment = {
        neighbour for atom in unique for neighbour in adjacency[atom]
        if neighbour not in unique and neighbour in ligand and not _is_hydrogen(system, neighbour)
    }

    if mode == "whole_ligand":
        core = set(ligand)
        hydrogens = set()
    elif mode == "ligand_minus_anchor":
        # The whole ligand EXCEPT a listed anchor, plus the hydrogens on the anchor.
        #
        # ACT has no replica exchange: the hot region IS its sampling engine. A region narrowed
        # to the alchemical atoms can leave the ligand too cold to cross its torsion barriers,
        # while a hot anchor can let the ligand leave its pose. This mode sits between the two:
        # hot enough to drive the rotamers that matter, cold on the anchor.
        anchor = set(int(a) for a in anchor_atoms)
        if not anchor:
            raise ValueError("ligand_minus_anchor requires a non-empty anchor_atoms selection")
        outside = sorted(anchor - ligand)
        if outside:
            raise ValueError(f"anchor atoms are not part of the ligand: {outside}")
        # Hydrogens on anchor heavy atoms follow the anchor, or the anchor is only half cold.
        for atom in list(anchor):
            for neighbour in adjacency[atom]:
                if neighbour in ligand and _is_hydrogen(system, neighbour):
                    anchor.add(neighbour)
        core = set(ligand) - anchor
        if not core:
            raise ValueError("ligand_minus_anchor left an empty hot region")
        # The unique atoms must stay hot whatever the anchor claims -- they are what changes.
        core |= unique
        hydrogens = set()
    else:
        core = set(unique) | attachment | boundary
        hydrogens = set()
        if include_hydrogens:
            for atom in list(core):
                for neighbour in adjacency[atom]:
                    if neighbour in ligand and neighbour not in core and _is_hydrogen(system, neighbour):
                        hydrogens.add(neighbour)
        core |= hydrogens

    protein = set()
    if mode == "alchemical_plus_prest":
        protein = set(int(a) for a in prest_atoms)
        if not protein:
            raise ValueError("alchemical_plus_prest requires a non-empty prest_atoms selection")
        overlap = sorted(protein & ligand)
        if overlap:
            raise ValueError(f"prest_atoms overlap the ligand: {overlap}")
        for atom in protein:
            if not 0 <= atom < n_particles:
                raise IndexError(f"pREST atom {atom} outside System")
    elif prest_atoms:
        raise ValueError(f"prest_atoms given but mode is {mode!r}")
    if anchor_atoms and mode != "ligand_minus_anchor":
        raise ValueError(f"anchor_atoms given but mode is {mode!r}")

    atoms = tuple(sorted(core | protein))
    conflicts = cmap_conflicts(system, atoms)
    if conflicts:
        raise NotImplementedError(
            f"hot region intersects {len(conflicts)} CMAP torsion term(s); REST2 cannot scale "
            f"CMAP. Narrow the pREST selection or use a force field without CMAP.")

    labels = _atom_labels(topology, atoms)
    provenance = {
        "mode": mode,
        "atom_count": len(atoms),
        "atoms": list(atoms),
        "hot_region_sha256": _region_hash(mode, atoms),
        "ligand_atom_count": len(ligand),
        "unique_atom_count": len(unique),
        "attachment_atoms": sorted(attachment & set(atoms)),
        "boundary_atoms": sorted(boundary),
        "hydrogens_added": sorted(hydrogens),
        "anchor_atom_count": len(set(int(a) for a in anchor_atoms)),
        "prest_atom_count": len(protein),
        "prest_atoms": sorted(protein),
        "include_hydrogens": bool(include_hydrogens),
        # Recorded to make the "morph is not the perturbed set" trap visible in every result.
        "morph_atom_count": len(set(int(a) for a in morph)),
        "morph_union_unique_count": len(set(int(a) for a in morph) | unique),
        "fraction_of_ligand": (len(set(atoms) & ligand) / len(ligand)) if ligand else None,
        "labels": {str(k): labels[k] for k in sorted(labels)} if labels else {},
        "cmap_conflicts": 0,
    }
    return atoms, provenance


def select_pocket_chi_bonds(topology, positions, ligand_atoms, residues, *,
                            cutoff_nm=0.6, require_all=True):
    """ACT targeted pocket torsion CV: χ central bonds of *named* residues only.

    A distance cutoff alone selects every χ bond near the ligand, often dozens.  This selects
    an explicitly named residue subset and records what it found, so a targeted selection means
    those residues and not whatever was nearby.

    The bonds enter ACT's biased energy coordinate as torsional terms.  This does not scale a
    protein region's internal and environment interactions across a ladder.

    ``residues`` accepts ``"ARG45"``, ``("ARG", 45)`` or ``45``.  Returns
    ``(bonds, provenance)`` with ``bonds`` a sorted tuple of ``(i, j)`` index pairs.
    """
    from .rbfe import _CHI_AXES, _NONPROTEIN

    wanted = set()
    for entry in residues:
        if isinstance(entry, (tuple, list)) and len(entry) == 2:
            wanted.add((str(entry[0]).upper(), str(entry[1])))
        elif isinstance(entry, int):
            wanted.add((None, str(entry)))
        else:
            text = str(entry).strip().upper()
            digits = "".join(ch for ch in text if ch.isdigit())
            name = "".join(ch for ch in text if ch.isalpha()) or None
            if not digits:
                raise ValueError(f"cannot parse residue selector {entry!r}")
            wanted.add((name, digits))
    if not wanted:
        raise ValueError("targeted pocket-bond selection needs a non-empty residue list")

    xyz = (np.asarray(positions.value_in_unit(unit.nanometer))
           if unit.is_quantity(positions) else np.asarray(positions))
    ligand = sorted(int(a) for a in ligand_atoms)
    ligand_xyz = xyz[ligand]

    bonds, matched, rows = set(), set(), []
    for residue in topology.residues():
        key_named = (residue.name.upper(), str(residue.id))
        key_any = (None, str(residue.id))
        if key_named not in wanted and key_any not in wanted:
            continue
        if residue.name in _NONPROTEIN:
            rows.append({"residue": key_named[0] + key_named[1], "status": "excluded_residue_type"})
            continue
        indices = set(a.index for a in residue.atoms())
        if indices & set(ligand):
            rows.append({"residue": key_named[0] + key_named[1], "status": "is_ligand"})
            continue
        heavy = [a.index for a in residue.atoms()
                 if a.element is not None and a.element.symbol != "H"]
        distance = (float(np.linalg.norm(
            xyz[heavy][:, None, :] - ligand_xyz[None, :, :], axis=-1).min())
            if heavy else float("inf"))
        found = []
        for bond in topology.bonds():
            i, j = bond.atom1.index, bond.atom2.index
            if i in indices and j in indices and frozenset(
                    (bond.atom1.name, bond.atom2.name)) in _CHI_AXES:
                pair = (int(min(i, j)), int(max(i, j)))
                bonds.add(pair)
                found.append({"atoms": list(pair),
                              "names": sorted((bond.atom1.name, bond.atom2.name))})
        matched.add(key_named)
        rows.append({
            "residue": key_named[0] + key_named[1],
            "status": "selected" if found else "no_chi_axis",
            "min_distance_to_ligand_nm": distance,
            "within_cutoff": distance <= float(cutoff_nm),
            "bonds": found,
        })

    requested = sorted(f"{n or ''}{i}" for n, i in wanted)
    missing = sorted(f"{n or ''}{i}" for n, i in wanted
                     if not any(m[1] == i and (n is None or m[0] == n) for m in matched))
    if require_all and missing:
        raise ValueError(
            f"targeted pocket residues not found in topology: {missing}. "
            f"Selection must be explicit; refusing to silently temper a different set.")

    ordered = tuple(sorted(bonds))
    digest = hashlib.sha256()
    digest.update(b"act_targeted_pocket_torsion_cv")
    for i, j in ordered:
        digest.update(f":{i}-{j}".encode())
    provenance = {
        "selector": "act_targeted_pocket_torsion_cv",
        "requested_residues": requested,
        "missing_residues": missing,
        "bond_count": len(ordered),
        "bonds": [list(pair) for pair in ordered],
        "bond_set_sha256": digest.hexdigest(),
        "cutoff_nm": float(cutoff_nm),
        "residue_details": rows,
    }
    return ordered, provenance

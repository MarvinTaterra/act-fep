"""Small-molecule parametrization: SMILES/SDF -> OpenMM System via OpenFF (SMIRNOFF).

This is the ligand-RBFE entry point — arbitrary ligands need force-field parameters and
partial charges, which the sampler itself doesn't produce. OpenFF Toolkit (SMIRNOFF FF +
AM1-BCC charges) is the standard open path; imported lazily so the rest of the package works
without it. The output (System, positions, topology) feeds `create_relative_alchemical_system`
(after `map_ligands` + `build_hybrid_system`) for RBFE, or absolute decoupling for solvation.
"""
from __future__ import annotations

import warnings


def _record_parameterization(molecule, **values):
    """Attach lightweight provenance to an OpenFF molecule when supported."""
    try:
        # ``Molecule.properties`` is a live mutable mapping in the OpenFF
        # Toolkit, but deliberately has no public setter.  Reassigning a copied
        # dictionary therefore raises and used to silently discard provenance.
        props = getattr(molecule, "properties", None)
        if props is None:
            return
        props.update({f"act_{key}": value for key, value in values.items()})
    except Exception:
        pass


def _warn_undefined_stereo(molecule, label=""):
    """Warn if the molecule has unassigned stereocenters. ``allow_undefined_stereo=True`` lets
    parametrization proceed, but the configuration is then chosen arbitrarily — a silent
    correctness trap for a chiral ligand. Best-effort: skipped if RDKit is unavailable."""
    try:
        from rdkit.Chem import FindMolChiralCenters
        centers = FindMolChiralCenters(molecule.to_rdkit(), includeUnassigned=True,
                                       useLegacyImplementation=False)
        undefined = [idx for idx, lab in centers if lab == "?"]
        if undefined:
            warnings.warn(
                f"molecule {label or getattr(molecule, 'name', '')!r} has "
                f"{len(undefined)} undefined stereocenter(s) at atoms {undefined}; an arbitrary "
                "configuration was assigned. Provide isomeric SMILES for a chiral ligand.",
                stacklevel=3)
    except Exception:
        pass        # RDKit missing or conversion failed — don't block parametrization


def assign_charges(molecule, prefer=("am1bcc", "nagl", "gasteiger")):
    """Assign partial charges in-place via the first available method: AM1-BCC (AmberTools/OpenEye)
    → NAGL GNN AM1-BCC surrogate (production `openff-gnn-am1bcc-1.0.0`, publication-grade) → gasteiger
    (wiring-only). Returns the method used. Decouples charge assignment from the SMIRNOFF FF so RBFE
    works on machines without sqm; swap in QM-derived charges by assigning before this is reached."""
    for method in prefer:
        try:
            if method == "nagl":
                from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper
                molecule.assign_partial_charges("openff-gnn-am1bcc-1.0.0.pt",
                                                toolkit_registry=NAGLToolkitWrapper())
            else:
                molecule.assign_partial_charges(method)
            _record_parameterization(molecule, charge_method=method)
            return method
        except Exception:
            continue
    raise RuntimeError("no partial-charge backend available (tried %s)" % (prefer,))


def _parametrize_gaff(molecule, gaff_version="gaff-2.11", hydrogen_mass_amu=1.5):
    """OpenFF `Molecule` (with partial charges assigned) -> (openmm System, positions, topology)
    using GAFF/GAFF2 via openmmforcefields' `GAFFTemplateGenerator` (AmberTools atom typing).
    Requires `antechamber` on PATH (run in the activated env). H bonds are constrained to match
    the SMIRNOFF path so the hybrid-System surgery behaves identically."""
    import openmm.app as app
    from openmm import unit
    from openmmforcefields.generators import GAFFTemplateGenerator
    gaff = GAFFTemplateGenerator(molecules=[molecule], forcefield=gaff_version)
    ff = app.ForceField()
    ff.registerTemplateGenerator(gaff.generator)
    top = molecule.to_topology().to_openmm()
    system = ff.createSystem(
        top, nonbondedMethod=app.NoCutoff, constraints=app.HBonds, rigidWater=False,
        hydrogenMass=float(hydrogen_mass_amu) * unit.amu)
    positions = molecule.conformers[0].to_openmm()
    return system, positions, top


def parametrize_molecule(molecule, forcefield="openff-2.1.0.offxml", generate_conformer=True,
                         charge_prefer=("am1bcc", "nagl", "gasteiger"), backend="smirnoff"):
    """OpenFF `Molecule` -> (openmm System, positions, topology) with best-available charges
    (see `assign_charges`). If the molecule already carries partial charges they are kept.

    `backend`: ``"smirnoff"`` (default, OpenFF SMIRNOFF `forcefield`) or ``"gaff2"`` (GAFF2 via
    AmberTools/antechamber). A `forcefield` string starting with ``"gaff"`` also selects GAFF."""
    from openff.toolkit import ForceField
    _warn_undefined_stereo(molecule)
    if generate_conformer and (molecule.conformers is None or len(molecule.conformers) == 0):
        molecule.generate_conformers(n_conformers=1)
    if molecule.partial_charges is None:
        method = assign_charges(molecule, prefer=charge_prefer)
        if method == "gasteiger":
            warnings.warn(
                "assign_charges fell back to Gasteiger charges (AM1-BCC and NAGL both "
                "unavailable). Gasteiger is wiring-only, NOT publication-grade — install "
                "AmberTools/OpenEye or openff-nagl for production free energies.", stacklevel=2)
    else:
        _record_parameterization(molecule, charge_method="preassigned")
    if backend == "gaff2" or str(forcefield).startswith("gaff"):
        gaff_version = forcefield if str(forcefield).startswith("gaff") else "gaff-2.11"
        _record_parameterization(
            molecule, ligand_forcefield=gaff_version,
            parameterization_backend="gaff2", hydrogen_mass_amu=1.5)
        return _parametrize_gaff(molecule, gaff_version, hydrogen_mass_amu=1.5)
    _record_parameterization(molecule, ligand_forcefield=str(forcefield),
                             parameterization_backend="smirnoff")
    ff = ForceField(forcefield)
    try:
        interchange = ff.create_interchange(molecule.to_topology(), charge_from_molecules=[molecule])
    except AttributeError:                                  # older API
        from openff.interchange import Interchange
        interchange = Interchange.from_smirnoff(ff, molecule.to_topology(),
                                                charge_from_molecules=[molecule])
    system = interchange.to_openmm()
    topology = interchange.to_openmm_topology()
    if interchange.positions is not None:
        positions = interchange.positions.to_openmm()
    else:
        positions = molecule.conformers[0].to_openmm()
    return system, positions, topology


def parametrize_smiles(smiles, name=None, **kw):
    """SMILES string -> (System, positions, topology)."""
    from openff.toolkit import Molecule
    mol = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
    if name:
        mol.name = name
    return parametrize_molecule(mol, **kw)


def parametrize_sdf(sdf_path, **kw):
    """SDF/MOL file (with 3D coords) -> (System, positions, topology)."""
    from openff.toolkit import Molecule
    return parametrize_molecule(Molecule.from_file(sdf_path), **kw)

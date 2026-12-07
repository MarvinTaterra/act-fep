"""The force field in one place.

A :class:`ForceField` names the protein and water files, the water model and the ligand backend
together, so the solvent and complex legs of a calculation cannot be parametrized differently by
accident. Every builder in :mod:`act.rbfe` takes an explicit ``force_field=`` argument and falls
back to :data:`DEFAULT`.

``id`` is the name that travels with the data: it belongs in prepared systems and in result
records. Anything calibrated under one force field, such as a contact envelope for the pose
abort, should be checked with :func:`require_matching` before it is used under another.

This is a frozen dataclass with a ``from_dict`` and a default, not a plugin registry.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Tuple

#: Backends `parametrize_molecule` understands, and the file convention each expects.
LIGAND_BACKENDS = {
    "gaff2": "gaff-",             # AmberTools/antechamber; needs antechamber on PATH
    "smirnoff": ".offxml",        # OpenFF SMIRNOFF, e.g. openff-2.1.0.offxml (Sage)
}


@dataclass(frozen=True)
class ForceField:
    """One complete force-field choice: protein, water, and ligand.

    `id` is the name that travels with the data. It goes into prepared artifacts, calibrated
    envelopes and result records, and it is what a gate compares. Two force fields that differ in
    any field must not share an id, or the mismatch check becomes decoration.
    """

    id: str
    protein: Tuple[str, ...]
    water_model: str
    ligand_backend: str
    ligand_forcefield: str

    def __post_init__(self):
        if not self.id:
            raise ValueError("force field id must be non-empty")
        object.__setattr__(self, "protein", tuple(self.protein))
        if not self.protein:
            raise ValueError(f"force field {self.id!r} declares no protein force field files")
        if self.ligand_backend not in LIGAND_BACKENDS:
            raise ValueError(
                f"force field {self.id!r} declares unknown ligand backend "
                f"{self.ligand_backend!r}; known backends are {sorted(LIGAND_BACKENDS)}")
        # A backend and a force-field file that disagree is the failure this class exists to
        # prevent: "gaff2" plus an .offxml would parametrize with GAFF while the record claimed
        # SMIRNOFF. Refuse rather than pick one.
        marker = LIGAND_BACKENDS[self.ligand_backend]
        if marker not in self.ligand_forcefield:
            raise ValueError(
                f"force field {self.id!r} pairs backend {self.ligand_backend!r} with "
                f"{self.ligand_forcefield!r}, which does not look like a "
                f"{self.ligand_backend} force field (expected {marker!r} in the name)")
        # The substring check above is not sufficient on its own, because it is not the rule
        # `parametrize_molecule` dispatches on. That rule is
        #     if backend == "gaff2" or str(forcefield).startswith("gaff")
        # so a name beginning with "gaff" is routed to GAFF whatever the declared backend says.
        # Without this, `ligand_backend="smirnoff"` with `"gaff-2.11.offxml"` passes validation
        # and then fails deep inside GAFFTemplateGenerator, which is the wrong place for a
        # configuration error. Mirror the dispatch so the contradiction is caught at declaration.
        routed_to_gaff = (self.ligand_backend == "gaff2"
                          or str(self.ligand_forcefield).startswith("gaff"))
        if routed_to_gaff != (self.ligand_backend == "gaff2"):
            raise ValueError(
                f"force field {self.id!r} declares backend {self.ligand_backend!r} but "
                f"{self.ligand_forcefield!r} would be routed to the GAFF path by "
                f"parametrize_molecule, which dispatches on a name starting with 'gaff'. "
                f"Rename the force field or declare the backend it will actually use.")

    def as_dict(self):
        return {"id": self.id, "protein": list(self.protein), "water_model": self.water_model,
                "ligand_backend": self.ligand_backend,
                "ligand_forcefield": self.ligand_forcefield}

    def openmm_forcefield(self):
        """An `openmm.app.ForceField` over the declared protein and water files."""
        from openmm import app
        return app.ForceField(*self.protein)

    def with_id(self, new_id):
        return replace(self, id=str(new_id))


#: ff19SB protein / OPC water / GAFF2 ligands.
#:
#: `water_model` is "tip4pew" because OpenMM's Modeller identifies OPC by its 4-site geometry;
#: opc.xml then supplies the OPC parameters. The water M-site charge was verified as -1.3582 e,
#: which is OPC and not TIP4P-Ew. opc_standard.xml supplies the monatomic Na+/Cl- templates that
#: neutralizing ions need, since ff19SB is protein-only and opc.xml is water-only.
DEFAULT = ForceField(
    id="ff19SB-OPC-GAFF2",
    protein=("amber/protein.ff19SB.xml", "amber/opc.xml", "amber/opc_standard.xml"),
    water_model="tip4pew",
    ligand_backend="gaff2",
    ligand_forcefield="gaff-2.11",
)

#: ff19SB protein / OPC water / OpenFF Sage 2.1 ligands. Used only when asked for by id.
SAGE = ForceField(
    id="ff19SB-OPC-Sage2.1",
    protein=("amber/protein.ff19SB.xml", "amber/opc.xml", "amber/opc_standard.xml"),
    water_model="tip4pew",
    ligand_backend="smirnoff",
    ligand_forcefield="openff-2.1.0.offxml",
)

KNOWN = {field.id: field for field in (DEFAULT, SAGE)}


def from_dict(block):
    """Build a `ForceField` from a configuration block, or return `DEFAULT` if there is none.

    A block naming a known id and nothing else is accepted as a reference to that id. A block
    that names an id AND spells out fields must agree with the known definition, so a
    configuration cannot quietly redefine `ff19SB-OPC-GAFF2` to mean something else while every
    record keeps carrying the familiar name.
    """
    if not block:
        return DEFAULT
    if isinstance(block, ForceField):
        return block
    if isinstance(block, str):
        # A free-text description is not machine-readable, so it is treated as undeclared
        # rather than guessed.
        return DEFAULT
    if not isinstance(block, dict):
        raise TypeError(f"force field block must be a mapping, got {type(block).__name__}")

    identifier = block.get("id")
    fields = {k: block[k] for k in
              ("protein", "water_model", "ligand_backend", "ligand_forcefield") if k in block}
    if identifier in KNOWN and not fields:
        return KNOWN[identifier]
    if not identifier:
        raise ValueError("force field block must declare an id")
    missing = {"protein", "water_model", "ligand_backend", "ligand_forcefield"} - set(fields)
    if missing:
        raise ValueError(
            f"force field block {identifier!r} is incomplete: missing {sorted(missing)}. "
            f"Declare every field, or name one of {sorted(KNOWN)} with no other fields.")
    built = ForceField(id=identifier, protein=tuple(fields["protein"]),
                       water_model=fields["water_model"],
                       ligand_backend=fields["ligand_backend"],
                       ligand_forcefield=fields["ligand_forcefield"])
    known = KNOWN.get(identifier)
    if known is not None and known != built:
        raise ValueError(
            f"force field block redefines the known id {identifier!r}. "
            f"Known: {known.as_dict()}. Declared: {built.as_dict()}. "
            f"Use a new id rather than changing what an existing one means, or records already "
            f"carrying this id would describe a different force field.")
    return built


def resolve(force_field=None):
    """Normalise the `force_field=` argument threaded through the assembly call chain.

    `None` means "the default".
    A string is taken as a known id, so callers can pass `"ff19SB-OPC-GAFF2"` without importing
    the object.
    """
    if force_field is None:
        return DEFAULT
    if isinstance(force_field, ForceField):
        return force_field
    if isinstance(force_field, str):
        if force_field not in KNOWN:
            raise KeyError(
                f"unknown force field id {force_field!r}; known ids are {sorted(KNOWN)}")
        return KNOWN[force_field]
    return from_dict(force_field)


def require_matching(declared_id, record, what="record", key="force_field_id"):
    """Refuse a calibrated artifact measured under a different force field.

    Envelopes are per force field. A contact q95 measured under GAFF2/OPC says nothing about the
    same contact under Sage, and reusing it would gate a run against a standard that was never
    measured for it. Raising is deliberate: a silent fallback here would be invisible.

    A record with no force field recorded at all is refused too, because accepting it would
    mean assuming the force field it was measured under. Re-record it.
    """
    found = (record or {}).get(key)
    if isinstance(found, dict):
        found = found.get("id")
    if not found:
        raise ValueError(
            f"{what} declares no force field. It cannot be matched against {declared_id!r}; "
            f"re-record it with the force field it was measured under.")
    if found != declared_id:
        raise ValueError(
            f"{what} was measured under force field {found!r} but the run declares "
            f"{declared_id!r}. Calibrated thresholds are force-field specific and must be "
            f"re-measured, not carried over.")
    return True

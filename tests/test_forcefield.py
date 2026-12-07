"""Force-field declaration: one object names the protein, water and ligand parameters, and
every system builder receives it explicitly."""
import inspect
import shutil

import pytest

from act import forcefield, rbfe


def test_default_force_field_definition():
    assert forcefield.DEFAULT.id == "ff19SB-OPC-GAFF2"
    assert forcefield.DEFAULT.protein == (
        "amber/protein.ff19SB.xml", "amber/opc.xml", "amber/opc_standard.xml")
    assert forcefield.DEFAULT.water_model == "tip4pew"
    assert forcefield.DEFAULT.ligand_backend == "gaff2"
    assert forcefield.DEFAULT.ligand_forcefield == "gaff-2.11"


def test_builders_share_the_one_definition():
    assert rbfe._PROTEIN_FF is forcefield.DEFAULT.protein
    assert rbfe._WATER_MODEL == forcefield.DEFAULT.water_model
    assert rbfe._LIGAND_BACKEND == forcefield.DEFAULT.ligand_backend


def test_omitting_the_argument_means_the_default():
    assert forcefield.resolve(None) is forcefield.DEFAULT
    assert forcefield.from_dict(None) is forcefield.DEFAULT
    assert forcefield.from_dict({}) is forcefield.DEFAULT
    # A free-text description is not machine-readable, so it is not parsed into a guess.
    assert forcefield.from_dict("ff19SB/OPC/GAFF2") is forcefield.DEFAULT


def test_a_force_field_can_be_named_by_id_object_or_block():
    sage = forcefield.SAGE
    assert forcefield.resolve(sage.id) is sage
    assert forcefield.resolve(sage) is sage
    assert forcefield.resolve({"id": sage.id}) is sage
    assert forcefield.resolve(sage.as_dict()) == sage
    assert forcefield.from_dict(forcefield.DEFAULT.as_dict()) == forcefield.DEFAULT


def test_force_field_is_immutable_and_renamable():
    with pytest.raises(AttributeError):
        forcefield.DEFAULT.water_model = "tip3p"
    renamed = forcefield.SAGE.with_id("another-name")
    assert renamed.id == "another-name" and renamed != forcefield.SAGE
    assert renamed.ligand_forcefield == forcefield.SAGE.ligand_forcefield
    assert forcefield.SAGE.id == "ff19SB-OPC-Sage2.1"


def test_every_builder_accepts_an_explicit_force_field():
    for function in (rbfe.solvate_hybrid, rbfe.combine_protein_hybrid,
                     rbfe.assemble_shared_hybrid_legs, rbfe._prepare_hybrid):
        assert "force_field" in inspect.signature(function).parameters, function.__name__


def test_the_openff_force_field_is_declared_but_is_not_the_default():
    assert forcefield.SAGE.ligand_backend == "smirnoff"
    assert forcefield.SAGE.ligand_forcefield.endswith(".offxml")
    assert forcefield.SAGE != forcefield.DEFAULT
    assert forcefield.KNOWN == {forcefield.DEFAULT.id: forcefield.DEFAULT,
                                forcefield.SAGE.id: forcefield.SAGE}


# --------------------------------------------------------------------------------------------
# Incoherent declarations are refused
# --------------------------------------------------------------------------------------------

def test_a_backend_and_a_file_that_disagree_are_refused():
    """GAFF with an .offxml file would parametrize with one and record the other."""
    with pytest.raises(ValueError, match="does not look like a gaff2 force field"):
        forcefield.ForceField(id="broken", protein=("a.xml",), water_model="tip4pew",
                              ligand_backend="gaff2", ligand_forcefield="openff-2.1.0.offxml")
    with pytest.raises(ValueError, match="unknown ligand backend"):
        forcefield.ForceField(id="broken", protein=("a.xml",), water_model="tip4pew",
                              ligand_backend="charmm", ligand_forcefield="whatever")
    with pytest.raises(ValueError, match="declares no protein"):
        forcefield.ForceField(id="broken", protein=(), water_model="tip4pew",
                              ligand_backend="gaff2", ligand_forcefield="gaff-2.11")
    with pytest.raises(ValueError, match="non-empty"):
        forcefield.ForceField(id="", protein=("a.xml",), water_model="tip4pew",
                              ligand_backend="gaff2", ligand_forcefield="gaff-2.11")


def test_a_file_name_that_would_be_dispatched_to_gaff_is_refused_for_another_backend():
    """The parametrizer sends any name starting with "gaff" down the GAFF path."""
    with pytest.raises(ValueError, match="would be routed to the GAFF path"):
        forcefield.ForceField(id="broken", protein=("a.xml",), water_model="tip4pew",
                              ligand_backend="smirnoff", ligand_forcefield="gaff-2.11.offxml")


def test_a_known_id_cannot_be_redefined():
    block = dict(forcefield.DEFAULT.as_dict())
    block["water_model"] = "tip3p"
    with pytest.raises(ValueError, match="redefines the known id"):
        forcefield.from_dict(block)
    # A new combination takes a new id.
    assert forcefield.from_dict({**block, "id": "ff19SB-TIP3P-GAFF2"}).water_model == "tip3p"


def test_an_unknown_or_incomplete_declaration_is_refused():
    with pytest.raises(ValueError, match="incomplete"):
        forcefield.from_dict({"id": "something-nobody-defined"})
    with pytest.raises(ValueError, match="must declare an id"):
        forcefield.from_dict({"water_model": "tip3p"})
    with pytest.raises(KeyError, match="unknown force field id"):
        forcefield.resolve("something-nobody-defined")
    with pytest.raises(TypeError, match="must be a mapping"):
        forcefield.from_dict(42)


# --------------------------------------------------------------------------------------------
# Calibrated records are tied to the force field they were measured under
# --------------------------------------------------------------------------------------------

def test_a_record_from_another_force_field_is_refused():
    with pytest.raises(ValueError, match="re-measured, not carried over"):
        forcefield.require_matching(
            "ff19SB-OPC-GAFF2", {"force_field_id": "ff19SB-OPC-Sage2.1"}, what="envelope")
    assert forcefield.require_matching(
        "ff19SB-OPC-GAFF2", {"force_field_id": "ff19SB-OPC-GAFF2"})
    # A nested block is accepted in place of the bare id.
    assert forcefield.require_matching(
        "ff19SB-OPC-GAFF2", {"force_field_id": {"id": "ff19SB-OPC-GAFF2"}})
    assert forcefield.require_matching(
        "ff19SB-OPC-GAFF2", {"measured_under": "ff19SB-OPC-GAFF2"}, key="measured_under")


def test_a_record_without_a_force_field_is_refused_rather_than_assumed():
    with pytest.raises(ValueError, match="declares no force field"):
        forcefield.require_matching("ff19SB-OPC-GAFF2", {}, what="old envelope")
    with pytest.raises(ValueError, match="declares no force field"):
        forcefield.require_matching("ff19SB-OPC-GAFF2", {"force_field_id": None})
    with pytest.raises(ValueError, match="declares no force field"):
        forcefield.require_matching("ff19SB-OPC-GAFF2", None)


# --------------------------------------------------------------------------------------------
# The declared force field reaches the ligand parametrizer
# --------------------------------------------------------------------------------------------

class _Stop(RuntimeError):
    pass


def _posed(smiles):
    from openff.toolkit import Molecule
    molecule = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
    molecule.generate_conformers(n_conformers=1)
    return molecule


@pytest.mark.parametrize("field", [forcefield.DEFAULT, forcefield.SAGE], ids=lambda f: f.id)
def test_hybrid_preparation_hands_backend_and_file_to_the_parametrizer(monkeypatch, field):
    pytest.importorskip("openff.toolkit")
    pytest.importorskip("rdkit")
    from act import parametrize
    seen = {}

    def spy(molecule, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(parametrize, "parametrize_molecule", spy)
    monkeypatch.setattr(rbfe, "_LIGAND_PARAMETER_CACHE", {})
    with pytest.raises(_Stop):
        rbfe._prepare_hybrid(_posed("c1ccccc1"), _posed("Cc1ccccc1"), force_field=field)
    assert seen == {"forcefield": field.ligand_forcefield, "backend": field.ligand_backend}


def test_parameter_cache_is_keyed_by_force_field_id(monkeypatch):
    """Two force fields that share a backend must not be served each other's parameters."""
    pytest.importorskip("openff.toolkit")
    pytest.importorskip("rdkit")
    from act import parametrize
    calls = []
    real = parametrize.parametrize_molecule

    def counting(molecule, **kwargs):
        calls.append(kwargs)
        return real(molecule, **kwargs)

    monkeypatch.setattr(parametrize, "parametrize_molecule", counting)
    monkeypatch.setattr(rbfe, "_LIGAND_PARAMETER_CACHE", {})
    benzene, toluene = _posed("c1ccccc1"), _posed("Cc1ccccc1")

    rbfe._prepare_hybrid(benzene, toluene, force_field=forcefield.SAGE)
    assert len(calls) == 2                               # one per ligand
    rbfe._prepare_hybrid(benzene, toluene, force_field=forcefield.SAGE)
    assert len(calls) == 2                               # served from the cache
    rbfe._prepare_hybrid(benzene, toluene, force_field=forcefield.SAGE.with_id("renamed"))
    assert len(calls) == 4                               # a different id is parametrized anew


@pytest.mark.integration
def test_both_declared_force_fields_parametrize_a_small_molecule():
    """Phenol has 13 atoms under either ligand force field."""
    pytest.importorskip("openff.toolkit")
    if shutil.which("antechamber") is None:
        pytest.skip("AmberTools (antechamber) is not on PATH")
    from act.parametrize import parametrize_molecule

    molecule = _posed("c1ccccc1O")
    built = {}
    for field in (forcefield.DEFAULT, forcefield.SAGE):
        system, _, _ = parametrize_molecule(
            molecule, forcefield=field.ligand_forcefield, backend=field.ligand_backend)
        built[field.id] = system.getNumParticles()
    assert built == {"ff19SB-OPC-GAFF2": 13, "ff19SB-OPC-Sage2.1": 13}

"""Hot-region selection: which atoms are tempered, and which pocket torsions join them."""
import numpy as np
import openmm as mm
import pytest
from openmm import unit

from act.restregion import (HOT_REGION_MODES, cmap_conflicts, resolve_hot_region,
                            select_pocket_chi_bonds)


def _synthetic_system():
    """A 12-atom ligand and a separate 3-atom chain standing in for the receptor.

    0-5    mapped core heavy atoms, bonded as a chain
    6,7    hydrogens on core atoms 0 and 1
    8      unique to A, bonded to core atom 5
    9      unique to B, bonded to core atom 5
    10,11  hydrogens on atom 9
    12-14  the receptor chain, not bonded to the ligand
    """
    system = mm.System()
    masses = [12.0] * 6 + [1.008, 1.008] + [19.0] + [12.0, 1.008, 1.008] + [14.0, 12.0, 12.0]
    for mass in masses:
        system.addParticle(mass * unit.amu)
    bond = mm.HarmonicBondForce()
    ligand_bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5),
                    (0, 6), (1, 7), (5, 8), (5, 9), (9, 10), (9, 11)]
    for i, j in ligand_bonds + [(12, 13), (13, 14)]:
        bond.addBond(i, j, 0.15 * unit.nanometer,
                     100000.0 * unit.kilojoule_per_mole / unit.nanometer ** 2)
    system.addForce(bond)
    nonbonded = mm.NonbondedForce()
    for k in range(system.getNumParticles()):
        nonbonded.addParticle(0.1 * (-1) ** k, 0.3 * unit.nanometer,
                              0.5 * unit.kilojoule_per_mole)
    system.addForce(nonbonded)
    return system


UNIQUE_A = (8,)
UNIQUE_B = (9, 10, 11)
MORPH = tuple(range(6))          # every mapped core atom, as a real morph dict would hold
LIGAND = tuple(range(12))


def test_hot_region_modes_are_the_declared_set():
    assert HOT_REGION_MODES == ("alchemical_region", "whole_ligand", "alchemical_plus_prest",
                                "ligand_minus_anchor")


def test_whole_ligand_is_the_bonded_molecule_and_nothing_else():
    system = _synthetic_system()
    atoms, provenance = resolve_hot_region(system, "whole_ligand", UNIQUE_A, UNIQUE_B, MORPH)
    assert set(atoms) == set(LIGAND)
    assert provenance["fraction_of_ligand"] == 1.0
    assert not ({12, 13, 14} & set(atoms))         # the receptor is never reached by bonds


def test_alchemical_region_is_compact_and_excludes_the_conserved_core():
    """Unique atoms, their hydrogens and the one core atom they attach to."""
    system = _synthetic_system()
    atoms, provenance = resolve_hot_region(
        system, "alchemical_region", UNIQUE_A, UNIQUE_B, MORPH)
    assert set(atoms) == {5, 8, 9, 10, 11}
    assert provenance["attachment_atoms"] == [5]
    assert not ({0, 1, 2, 3, 4, 6, 7} & set(atoms))
    assert provenance["atom_count"] == 5
    assert provenance["fraction_of_ligand"] == pytest.approx(5 / 12)


def test_morph_is_not_used_as_the_perturbed_set():
    """The morph set covers nearly the whole core, so adding it would undo the narrowing."""
    system = _synthetic_system()
    atoms, provenance = resolve_hot_region(
        system, "alchemical_region", UNIQUE_A, UNIQUE_B, MORPH)
    morph_union = set(MORPH) | set(UNIQUE_A) | set(UNIQUE_B)
    assert provenance["morph_atom_count"] == 6
    assert provenance["morph_union_unique_count"] == len(morph_union) == 10
    assert len(atoms) < len(morph_union)
    assert not set(MORPH[:5]) & set(atoms)


def test_ligand_minus_anchor_keeps_the_ligand_hot_and_the_anchor_cold():
    system = _synthetic_system()
    atoms, provenance = resolve_hot_region(
        system, "ligand_minus_anchor", UNIQUE_A, UNIQUE_B, MORPH, anchor_atoms=[0, 1])
    hot = set(atoms)
    # The anchor and the hydrogens on it stay cold; everything else is hot.
    assert hot == set(LIGAND) - {0, 1, 6, 7}
    assert provenance["anchor_atom_count"] == 2
    compact, _ = resolve_hot_region(system, "alchemical_region", UNIQUE_A, UNIQUE_B, MORPH)
    assert len(atoms) > len(compact)


def test_ligand_minus_anchor_refuses_a_missing_or_foreign_anchor():
    system = _synthetic_system()
    with pytest.raises(ValueError, match="anchor_atoms"):
        resolve_hot_region(system, "ligand_minus_anchor", UNIQUE_A, UNIQUE_B, MORPH)
    with pytest.raises(ValueError, match="not part of the ligand"):
        resolve_hot_region(system, "ligand_minus_anchor", UNIQUE_A, UNIQUE_B, MORPH,
                           anchor_atoms=[13])
    # A mode that ignores the anchor must not accept one silently.
    with pytest.raises(ValueError, match="anchor_atoms given but mode"):
        resolve_hot_region(system, "whole_ligand", UNIQUE_A, UNIQUE_B, MORPH, anchor_atoms=[0])


def test_unique_atoms_stay_hot_even_when_listed_as_anchor():
    system = _synthetic_system()
    atoms, _ = resolve_hot_region(
        system, "ligand_minus_anchor", UNIQUE_A, UNIQUE_B, MORPH, anchor_atoms=[0, 8])
    assert 8 in atoms and 0 not in atoms


def test_hot_region_is_direction_invariant():
    """A to B and B to A must temper the same atoms."""
    system = _synthetic_system()
    forward, prov_f = resolve_hot_region(
        system, "alchemical_region", UNIQUE_A, UNIQUE_B, MORPH)
    reverse, prov_r = resolve_hot_region(
        system, "alchemical_region", UNIQUE_B, UNIQUE_A, MORPH)
    assert forward == reverse
    assert prov_f["hot_region_sha256"] == prov_r["hot_region_sha256"]


def test_hot_region_hash_changes_with_mode_and_membership():
    system = _synthetic_system()
    _, compact = resolve_hot_region(system, "alchemical_region", UNIQUE_A, UNIQUE_B, MORPH)
    _, whole = resolve_hot_region(system, "whole_ligand", UNIQUE_A, UNIQUE_B, MORPH)
    assert compact["hot_region_sha256"] != whole["hot_region_sha256"]
    assert len(compact["hot_region_sha256"]) == 64


def test_hydrogens_can_be_excluded_and_are_recorded():
    system = _synthetic_system()
    with_h, prov_with = resolve_hot_region(
        system, "alchemical_region", UNIQUE_A, (9,), MORPH, include_hydrogens=True)
    without_h, prov_without = resolve_hot_region(
        system, "alchemical_region", UNIQUE_A, (9,), MORPH, include_hydrogens=False)
    assert set(with_h) - set(without_h) == {10, 11}
    assert prov_with["hydrogens_added"] == [10, 11]
    assert prov_without["hydrogens_added"] == []


def test_boundary_atoms_extend_the_compact_region():
    system = _synthetic_system()
    atoms, provenance = resolve_hot_region(
        system, "alchemical_region", UNIQUE_A, UNIQUE_B, MORPH, boundary_atoms=(4,))
    assert set(atoms) == {4, 5, 8, 9, 10, 11}
    assert provenance["boundary_atoms"] == [4]


def test_receptor_atoms_must_be_given_explicitly_and_are_recorded():
    system = _synthetic_system()
    atoms, provenance = resolve_hot_region(
        system, "alchemical_plus_prest", UNIQUE_A, UNIQUE_B, MORPH, prest_atoms=(13, 14))
    assert set(atoms) == {5, 8, 9, 10, 11, 13, 14}
    assert provenance["prest_atoms"] == [13, 14]
    assert provenance["prest_atom_count"] == 2
    with pytest.raises(ValueError, match="non-empty prest_atoms"):
        resolve_hot_region(system, "alchemical_plus_prest", UNIQUE_A, UNIQUE_B, MORPH)
    with pytest.raises(ValueError, match="overlap the ligand"):
        resolve_hot_region(system, "alchemical_plus_prest", UNIQUE_A, UNIQUE_B, MORPH,
                           prest_atoms=(3,))
    with pytest.raises(ValueError, match="prest_atoms given but mode"):
        resolve_hot_region(system, "alchemical_region", UNIQUE_A, UNIQUE_B, MORPH,
                           prest_atoms=(13,))


def test_unknown_mode_and_bad_selections_are_rejected():
    system = _synthetic_system()
    with pytest.raises(ValueError, match="unknown hot-region mode"):
        resolve_hot_region(system, "everything", UNIQUE_A, UNIQUE_B, MORPH)
    with pytest.raises(ValueError, match="not part of the ligand"):
        resolve_hot_region(system, "alchemical_region", UNIQUE_A, UNIQUE_B, MORPH,
                           boundary_atoms=(13,))
    with pytest.raises(ValueError, match="non-empty unique-atom set"):
        resolve_hot_region(system, "alchemical_region", (), (), MORPH)
    with pytest.raises(IndexError, match="outside System"):
        resolve_hot_region(system, "alchemical_region", (99,), UNIQUE_B, MORPH)


def test_cmap_intersection_is_caught_at_selection_time():
    """Torsion scaling does not cover CMAP terms, so a region that touches one is refused."""
    system = _synthetic_system()
    cmap = mm.CMAPTorsionForce()
    cmap.addMap(2, [0.0] * 4)
    cmap.addTorsion(0, 12, 13, 14, 13, 13, 14, 12, 13)
    system.addForce(cmap)
    assert cmap_conflicts(system, (13,))
    assert cmap_conflicts(system, (5,)) == []
    with pytest.raises(NotImplementedError, match="CMAP"):
        resolve_hot_region(system, "alchemical_plus_prest", UNIQUE_A, UNIQUE_B, MORPH,
                           prest_atoms=(13,))
    # A ligand-only region does not touch the receptor's CMAP term, so it still resolves.
    _, provenance = resolve_hot_region(
        system, "alchemical_region", UNIQUE_A, UNIQUE_B, MORPH)
    assert provenance["cmap_conflicts"] == 0


# --------------------------------------------------------------------------------------------
# Named pocket residues
# --------------------------------------------------------------------------------------------

class _Atom:
    def __init__(self, index, name, symbol="C"):
        self.index = index
        self.name = name
        self.element = None if symbol is None else type("E", (), {"symbol": symbol})()


class _Residue:
    def __init__(self, name, rid, atoms):
        self.name = name
        self.id = str(rid)
        self._atoms = atoms

    def atoms(self):
        return iter(self._atoms)


class _Bond:
    def __init__(self, a, b):
        self.atom1, self.atom2 = a, b


class _Topology:
    """Two arginines with a full side chain each (atoms 20-25 and 26-31), a glycine, a ligand."""

    def __init__(self):
        names = ["CA", "CB", "CG", "CD", "NE", "CZ"]
        self._residues, self._bonds = [], []
        index = 20
        for resname, rid in (("ARG", 10), ("ARG", 20), ("GLY", 30)):
            atoms = []
            local = names if resname == "ARG" else ["CA"]
            for name in local:
                atoms.append(_Atom(index, name))
                index += 1
            self._residues.append(_Residue(resname, rid, atoms))
            for a, b in zip(atoms[:-1], atoms[1:]):
                self._bonds.append(_Bond(a, b))
        ligand = [_Atom(i, f"C{i}") for i in range(12)]
        self._residues.append(_Residue("LIG", 1, ligand))

    def residues(self):
        return iter(self._residues)

    def bonds(self):
        return iter(self._bonds)


def test_targeted_pocket_bonds_select_only_the_named_residue():
    topology = _Topology()
    positions = np.zeros((40, 3))
    positions[20:26] = 0.2                      # first arginine next to the ligand at the origin
    positions[26:32] = 5.0                      # second arginine far away
    bonds, provenance = select_pocket_chi_bonds(
        topology, positions, list(range(12)), ["ARG10"])
    selected = {atom for pair in bonds for atom in pair}
    assert selected and selected <= set(range(20, 26))
    assert not (selected & set(range(26, 32)))
    assert provenance["selector"] == "act_targeted_pocket_torsion_cv"
    assert provenance["requested_residues"] == ["ARG10"]
    assert provenance["bond_count"] == len(bonds)
    assert len(provenance["bond_set_sha256"]) == 64


def test_targeted_selection_refuses_a_missing_residue():
    topology = _Topology()
    with pytest.raises(ValueError, match="not found in topology"):
        select_pocket_chi_bonds(topology, np.zeros((40, 3)), list(range(12)), ["ARG999"])


def test_targeted_selection_accepts_several_selector_spellings():
    topology = _Topology()
    positions = np.zeros((40, 3))
    a, _ = select_pocket_chi_bonds(topology, positions, list(range(12)), ["ARG10"])
    b, _ = select_pocket_chi_bonds(topology, positions, list(range(12)), [("ARG", 10)])
    c, _ = select_pocket_chi_bonds(topology, positions, list(range(12)), [10])
    assert a == b == c


def test_targeted_selection_records_distance_even_when_far():
    """A named residue outside the cutoff is still selected, with its distance on record."""
    topology = _Topology()
    positions = np.zeros((40, 3))
    positions[26:32] = 5.0
    bonds, provenance = select_pocket_chi_bonds(
        topology, positions, list(range(12)), ["ARG20"], cutoff_nm=0.6)
    row = next(r for r in provenance["residue_details"] if r["residue"] == "ARG20")
    assert bonds
    assert row["within_cutoff"] is False
    assert row["min_distance_to_ligand_nm"] > 0.6


def test_a_residue_without_a_side_chain_contributes_no_bond():
    topology = _Topology()
    bonds, provenance = select_pocket_chi_bonds(
        topology, np.zeros((40, 3)), list(range(12)), ["GLY30"])
    assert bonds == ()
    assert provenance["residue_details"][0]["status"] == "no_chi_axis"

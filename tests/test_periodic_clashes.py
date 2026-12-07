"""Solvent clash detection across periodic images, and charge-neutral removal of clashing ions."""
import numpy as np
import openmm.app as app
from openmm import unit

from act.rbfe import _minimum_periodic_distance, _solvent_clash_deletions


def test_periodic_clash_distance_finds_unwrapped_orthorhombic_image():
    box = np.diag([4.0, 4.0, 4.0])
    first = np.array([[-1.95, 0.0, 0.0]])
    second = np.array([[1.98, 0.0, 0.0]])
    assert np.linalg.norm(first - second) > 3.0
    assert np.isclose(_minimum_periodic_distance(first, second, box), 0.07)


def test_periodic_clash_distance_finds_unwrapped_triclinic_image():
    box = np.array([[5.2, 0.0, 0.0],
                    [0.0, 5.2, 0.0],
                    [2.6, 2.6, 3.68]])
    first = np.array([[4.76, 3.81, 1.61]])
    second = first - box[0] - box[1] + np.array([[0.03, -0.02, 0.01]])
    assert np.linalg.norm(first - second) > 7.0
    assert _minimum_periodic_distance(first, second, box) < 0.04


def test_distance_without_a_box_is_the_plain_cartesian_minimum():
    first = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    second = np.array([[0.0, 3.0, 0.0], [1.0, 0.5, 0.0]])
    assert np.isclose(_minimum_periodic_distance(first, second), 0.5)


def test_clashing_ion_removal_adds_opposite_ion_to_preserve_charge():
    """A water and a cation overlap the ligand; a distant anion goes too, so the charge stays."""
    topology = app.Topology()
    chain = topology.addChain()
    residues = []
    for name, element in (("HOH", app.element.oxygen),
                          ("NA", app.element.sodium),
                          ("CL", app.element.chlorine)):
        residue = topology.addResidue(name, chain)
        topology.addAtom(name, element, residue)
        residues.append(residue)
    topology.setPeriodicBoxVectors(np.diag([4.0, 4.0, 4.0]) * unit.nanometer)
    positions = np.asarray([[0.02, 0.0, 0.0],
                            [0.03, 0.0, 0.0],
                            [1.50, 0.0, 0.0]])
    modeller = app.Modeller(topology, positions * unit.nanometer)
    deleted = _solvent_clash_deletions(
        modeller, positions, [np.asarray([[0.0, 0.0, 0.0]])], 0.25,
        np.diag([4.0, 4.0, 4.0]))
    assert {residue.name for residue in deleted} == {"HOH", "NA", "CL"}

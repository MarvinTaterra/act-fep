"""Solvent leg setup: box sizing, the barostat and reproducible solvation."""
import inspect
import random

import numpy as np
import openmm as mm
import pytest
from openmm import unit

from act import rbfe
from act.rbfe import _ensure_barostat, _solvent_box_vectors, solvation_rng


def _shortest_lattice_vector(vectors):
    vec = [np.asarray(v, float) for v in vectors]
    candidates = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                if (i, j, k) != (0, 0, 0):
                    candidates.append(np.linalg.norm(i * vec[0] + j * vec[1] + k * vec[2]))
    return min(candidates)


def test_dodecahedron_is_sized_from_solute_radius():
    """The inscribed sphere of the cell leaves exactly the padding around the solute."""
    pose = np.array([[-1.05, 0.0, 0.0], [1.05, 0.0, 0.0]])
    vectors = _solvent_box_vectors([pose], padding_nm=1.5, box_shape="dodecahedron")
    inradius = 0.5 * _shortest_lattice_vector(vectors)
    np.testing.assert_allclose(inradius - 1.05, 1.5, atol=1e-12)


def test_explicit_box_must_exceed_twice_the_cutoff():
    pose = np.zeros((1, 3))
    with pytest.raises(ValueError, match="twice the 0.9 nm cutoff"):
        _solvent_box_vectors([pose], box_nm=1.8)
    vectors = _solvent_box_vectors([pose], box_nm=3.0)
    assert [tuple(v) for v in vectors] == [(3.0, 0, 0), (0, 3.0, 0), (0, 0, 3.0)]


def _periodic_system():
    system = mm.System()
    system.addParticle(12.0 * unit.amu)
    nonbonded = mm.NonbondedForce()
    nonbonded.addParticle(0.0, 0.3, 0.1)
    nonbonded.setNonbondedMethod(mm.NonbondedForce.PME)
    system.addForce(nonbonded)
    a = 3.0 * unit.nanometer
    system.setDefaultPeriodicBoxVectors(mm.Vec3(a, 0, 0), mm.Vec3(0, a, 0), mm.Vec3(0, 0, a))
    return system


def test_periodic_barostat_is_idempotent():
    """A second call updates the one barostat instead of adding another."""
    system = _periodic_system()
    assert _ensure_barostat(system, 298.15, 1.0, 25)
    assert _ensure_barostat(system, 300.0, 1.2, 50)
    bars = [system.getForce(i) for i in range(system.getNumForces())
            if isinstance(system.getForce(i), mm.MonteCarloBarostat)]
    assert len(bars) == 1
    assert bars[0].getFrequency() == 50


def test_vacuum_system_gets_no_barostat():
    system = mm.System()
    system.addParticle(12.0 * unit.amu)
    nonbonded = mm.NonbondedForce()
    nonbonded.addParticle(0.0, 0.3, 0.1)
    system.addForce(nonbonded)
    assert _ensure_barostat(system, 298.15, 1.0, 25) is False
    assert system.getNumForces() == 1


def test_solvation_is_seeded_and_restores_the_global_rng():
    """OpenMM's Modeller draws from Python's global `random`, so the seed is applied there."""
    # The global generator must be left exactly as it was found.
    random.seed(4321)
    expected = random.random()
    random.seed(4321)
    with solvation_rng(17):
        random.random()
    assert random.random() == expected

    # The same seed repeats, a different seed diverges.
    with solvation_rng(17):
        a = random.random()
    with solvation_rng(17):
        b = random.random()
    with solvation_rng(29):
        c = random.random()
    assert a == b and a != c

    # None leaves the generator alone rather than pinning a seed.
    random.seed(99)
    before = random.random()
    random.seed(99)
    with solvation_rng(None):
        assert random.random() == before


def test_every_solvation_call_is_seeded():
    """One unseeded `addSolvent` would make that preparation path irreproducible."""
    source = inspect.getsource(rbfe)
    assert source.count("modeller.addSolvent(") > 0
    assert source.count("modeller.addSolvent(") == source.count(
        "with solvation_rng(solvation_seed):")
    for function in (rbfe.solvate_hybrid, rbfe.combine_protein_hybrid,
                     rbfe.assemble_shared_hybrid_legs):
        assert "solvation_seed" in inspect.signature(function).parameters, function.__name__

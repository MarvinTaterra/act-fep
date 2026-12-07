"""Network-level relative binding run: real planning, then a cycle-closed solve.

The edges are planned from the actual mapping and similarity code; the free-energy runner is
replaced by a stand-in that returns exact differences, so the solve has a known answer.
"""
import numpy as np
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("openff.toolkit")

from act.rbfe import run_rbfe_network  # noqa: E402

LIGANDS = ["c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "c1ccccc1O"]   # benzene, toluene, ethylbenzene, phenol
TRUTH = {"c1ccccc1": 0.0, "Cc1ccccc1": -1.4, "CCc1ccccc1": -2.0, "c1ccccc1O": -5.0}


def _exact_runner(protein, a, b, run=True, leg_kwargs=None):
    return {"ddG_bind": TRUTH[b] - TRUTH[a],
            "complex": {"ddG": 0.5}, "solvent": {"ddG": 0.3}}


def test_planning_connects_every_ligand_and_scores_each_edge():
    plan = run_rbfe_network(LIGANDS, "PROT", run=False, min_similarity=0.2)
    nodes = {i for edge in plan["edges"] for i in edge}
    assert len(nodes) == 4
    assert all("map_score" in info and "n_core" in info for info in plan["edge_info"])
    assert "dG_bind" not in plan                       # planning only, nothing was run


def test_network_solve_recovers_the_per_ligand_values():
    result = run_rbfe_network(LIGANDS, "PROT", run=True, runner=_exact_runner, ref=0,
                              min_similarity=0.2)
    truth = np.array([TRUTH[s] for s in LIGANDS])
    assert np.max(np.abs(result["dG_bind"] - truth)) < 1e-6
    assert result["max_cycle_closure"] < 1e-6
    for info in result["edge_info"]:
        assert isinstance(info["warn_low_similarity"], bool)
        assert info["ddG_bind_err"] == pytest.approx(np.hypot(0.5, 0.3))


def test_a_production_network_needs_posed_ligands():
    """SMILES alone do not define a binding pose, so the default runner refuses them."""
    with pytest.raises(ValueError, match="posed_ligands"):
        run_rbfe_network(LIGANDS, "PROT", run=True)

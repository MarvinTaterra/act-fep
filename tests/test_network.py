"""Free-energy network: per-ligand values from edge differences, cycle closure, redundancy."""
import numpy as np
import pytest

from act.network import cycle_closures, plan_star, solve_network

TRUTH = np.array([0.0, 2.0, 5.0, 3.0, 7.0])              # per-ligand free energy, ligand 0 = 0
N = len(TRUTH)
EDGES = plan_star(N) + [(1, 2), (3, 4), (2, 4)]           # star plus redundant edges (cycles)
EXACT = np.array([TRUTH[j] - TRUTH[i] for i, j in EDGES])


def _noisy():
    return EXACT + np.random.default_rng(0).normal(0, 0.5, len(EDGES))


def test_exact_edges_recover_the_per_ligand_values():
    dG, _ = solve_network(N, EDGES, EXACT)
    assert np.allclose(dG, TRUTH, atol=1e-6)


def test_exact_edges_close_every_cycle():
    closures = cycle_closures(N, EDGES, EXACT)
    assert len(closures) == len(EDGES) - (N - 1)          # one closure per independent cycle
    assert np.max(np.abs(closures)) < 1e-6


def test_noisy_edges_recover_within_the_noise():
    dG, _ = solve_network(N, EDGES, _noisy())
    assert np.max(np.abs(dG - TRUTH)) < 1.5


def test_a_bad_edge_shows_up_in_a_cycle_closure():
    bad = _noisy()
    bad[5] += 6.0                                         # corrupt the (1, 2) edge
    assert np.max(np.abs(cycle_closures(N, EDGES, bad))) > 3.0


def test_redundant_edges_reduce_the_uncertainty():
    _, err_star = solve_network(N, plan_star(N), EXACT[:N - 1], ddG_err=[1.0] * (N - 1))
    _, err_redundant = solve_network(N, EDGES, EXACT, ddG_err=[1.0] * len(EDGES))
    assert err_redundant[1:].mean() < err_star[1:].mean()


def test_a_disconnected_network_is_rejected():
    """Ligands 2 and 3 have no path to the reference, so their values are undetermined."""
    with pytest.raises(ValueError, match="disconnected"):
        solve_network(4, [(0, 1), (2, 3)], [1.0, 1.0])

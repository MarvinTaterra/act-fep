"""Expanded-ensemble workflow: ladder diffusion, frozen production and pooled diagnostics.

The sampler is driven with light stand-in objects, so these tests check the bookkeeping of the
walk and of the orchestration without running any dynamics.
"""
import os

# pymbar solves MBAR through JAX, which takes a GPU when it can see one. Keep it on the CPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from act.diagnostics import discrete_state_diagnostics
from act.opes_expanded import OPESExpandedBias
from act import unified_ee


def test_discrete_state_diagnostics_requires_real_endpoint_diffusion():
    # Pooled coverage spans the ladder, but neither walker traverses it.
    stuck = discrete_state_diagnostics([[0, 0, 1, 1], [2, 3, 3, 3]], 4)
    assert stuck["states_visited"] == 4
    assert stuck["endpoint_passages"] == 0
    assert stuck["round_trips"] == 0

    mixed = discrete_state_diagnostics([[0, 1, 2, 3, 2, 1, 0, 1, 2, 3]], 4)
    assert mixed["endpoint_passages"] == 3
    assert mixed["round_trips"] == 1
    assert mixed["walkers"][0]["states_visited"] == 4


def test_discrete_state_diagnostics_rejects_invalid_indices():
    with pytest.raises(ValueError, match="out-of-range"):
        discrete_state_diagnostics([[0, 3]], 3)


def test_frozen_opes_copy_is_independent():
    class Fused:
        s_grid = np.linspace(-2.0, 2.0, 9)

    source = OPESExpandedBias(Fused(), gammas=[0.0, 0.5, 1.0])
    source.dF[:] = [0.0, 1.5, 2.0]
    frozen = source.frozen_copy()
    expected = frozen.grid_V().copy()
    source.dF[:] = [0.0, -5.0, -10.0]
    source._accumulate(0.3)
    source._refresh_dF()
    assert np.allclose(frozen.grid_V(), expected)
    assert frozen.s_hist == []


class _State:
    def getPositions(self):
        return np.zeros((1, 3))


class _Integrator:
    pass


class _Context:
    def getIntegrator(self):
        return _Integrator()

    def getState(self, **kwargs):
        return _State()

    def setPositions(self, positions):
        pass

    def setVelocitiesToTemperature(self, temperature, seed=None):
        pass


class _Fep:
    def __init__(self):
        self.lam = 0.0
        self.n_grid = 3

    def set_lambda(self, ctx, lam):
        self.lam = float(lam)

    def u_physical(self, ctx, lam, kT):
        return 0.0

    def delta_h(self, ctx):
        return 0.0

    def set_bias_table(self, ctx, values):
        pass


class _Bias:
    def __init__(self):
        self.updates = 0

    def V(self, s):
        return 0.0

    def grid_V(self):
        return np.zeros(3)

    def _accumulate(self, s):
        self.updates += 1

    def _refresh_dF(self):
        pass


def test_frozen_ee_walk_does_not_update_bias_or_sams(monkeypatch):
    monkeypatch.setattr(unified_ee, "_md_safe", lambda ctx, integ, n, kT, last: (True, last))
    bias = _Bias()
    initial_g = np.array([0.0, 0.2, -0.1])
    result = unified_ee.ee_walk(
        _Fep(), _Context(), [0.0, 0.5, 1.0], bias, initial_g, 2.5,
        n_sweep=40, n_md=1, warmup=0, seed=7, wl_explore=True,
        adapt_bias=False, adapt_weights=False,
    )
    assert bias.updates == 0
    assert np.array_equal(result["g"], initial_g)
    assert len(result["state_trace"]) == 40
    assert sum(result["N_k"]) == 40


def test_adaptation_captures_lambda_specific_starting_positions(monkeypatch):
    monkeypatch.setattr(unified_ee, "_md_safe", lambda ctx, integ, n, kT, last: (True, last))
    result = unified_ee.ee_walk(
        _Fep(), _Context(), [0.0, 0.5, 1.0], _Bias(), np.zeros(3), 2.5,
        n_sweep=200, n_md=1, warmup=200, seed=11,
        adapt_bias=True, adapt_weights=True, capture_state_positions=True,
    )
    assert all(position is not None for position in result["state_positions"])


def test_parallel_frozen_production_uses_independent_contexts(monkeypatch):
    monkeypatch.setattr(unified_ee, "_md_safe", lambda ctx, integ, n, kT, last: (True, last))
    monkeypatch.setattr(
        unified_ee, "_estimate",
        lambda su, slw, K, kT, g: (0.0, (1.0, 1.0), 0.0),
    )
    made = []
    initialized = []

    def factory(walker):
        made.append(walker)
        return _Fep(), _Context()

    def initializer(walker, fep, ctx, lam, positions, bias, used_snapshot):
        initialized.append((walker, lam, used_snapshot))
        ctx.setPositions(positions)

    result = unified_ee.run_unified_ee(
        _Fep(), _Context(), temperature=298.15, n_sweep=24, n_md=1,
        n_walkers=2, temper=False, grid=([0.0, 0.5, 1.0], [0.0, 0.0, 0.0]),
        adaptation_sweeps=60, frozen_production=True,
        context_factory=factory, parallel_walkers=True,
        walker_initializer=initializer, max_parallel_workers=1,
    )
    assert sorted(made) == [0, 1]
    assert result["parallel_walkers"] is True
    assert result["parallel_contexts"] == 1
    assert result["frozen_production"] is True
    assert result["production_md_steps"] == 24
    assert len(result["state_traces"]) == 2
    assert sorted((walker, used) for walker, _, used in initialized) == [(0, True), (1, True)]


def test_stratified_production_guarantees_every_lambda_at_matched_budget(monkeypatch):
    monkeypatch.setattr(unified_ee, "_md_safe", lambda ctx, integ, n, kT, last: (True, last))
    monkeypatch.setattr(
        unified_ee, "_estimate",
        lambda su, slw, K, kT, g: (0.0, (1.0, 1.0), 0.0),
    )

    def factory(walker):
        return _Fep(), _Context()

    result = unified_ee.run_unified_ee(
        _Fep(), _Context(), temperature=298.15, n_sweep=24, n_md=1,
        n_walkers=2, temper=False, grid=([0.0, 0.5, 1.0], [0.0, 0.0, 0.0]),
        adaptation_sweeps=60, frozen_production=True,
        context_factory=factory, production_mode="stratified",
        stratified_replicates=1, checkpoint_fractions=[0.5, 1.0],
    )
    assert result["production_mode"] == "stratified"
    assert result["production_md_steps"] == 24
    assert len(result["state_traces"]) == 3
    assert [set(trace) for trace in result["state_traces"]] == [{0}, {1}, {2}]
    assert np.all(result["N_k"] > 0)
    assert [row["fraction"] for row in result["checkpoints"]] == [0.5, 1.0]
    assert result["checkpoints"][-1]["production_md_steps"] == 24
    assert result["temporal_diagnostics"]["half_drift_bar_kJ_mol"] == 0.0
    assert [row["status"] for row in result["temporal_diagnostics"]["halves"]] == [
        "complete", "complete"]
    assert result["adaptation_lambda_diagnostics"]["states_visited"] == 3


def test_temporal_diagnostics_split_every_walker_before_pooling(monkeypatch):
    def estimate(su, slw, K, kT, g):
        values = np.asarray(su[0], float).reshape(-1)
        value = float(np.mean(values))
        return value, (1.0, 1.0), value + 0.25

    monkeypatch.setattr(unified_ee, "_estimate", estimate)
    outputs = [
        {"su": [[[0.0], [2.0], [10.0], [14.0]]],
         "slw": [[0.0, 0.0, 0.0, 0.0]]},
        {"su": [[[4.0], [6.0], [18.0], [22.0]]],
         "slw": [[0.0, 0.0, 0.0, 0.0]]},
    ]
    result = unified_ee._temporal_diagnostics(outputs, 1, 2.5, np.zeros(1))
    assert result["half_dG_bar_kJ_mol"] == [3.0, 16.0]
    assert result["half_drift_bar_kJ_mol"] == 13.0
    assert result["half_drift_mbar_kJ_mol"] == 13.0


def test_structural_metrics_distinguish_internal_and_environment_aligned_pose():
    reference = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 1.0],
    ])
    moved = reference.copy()
    moved[:3] += np.array([0.5, 0.0, 0.0])
    internal, pose = unified_ee._structural_metrics(
        moved, reference, diagnostic_atoms=[0, 1, 2], alignment_atoms=[3, 4, 5])
    assert internal == pytest.approx(0.0, abs=1e-12)
    assert pose == pytest.approx(0.5, abs=1e-12)

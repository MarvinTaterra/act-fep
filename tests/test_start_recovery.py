"""Start recovery of the adaptation walk.

The walk enters mid-ladder with a configuration equilibrated at lambda = 0. If the very first
MD attempt there is unstable, lambda is walked up gradually from 0 instead. These tests drive
the recovery with stand-in context, integrator and Hamiltonian objects that log every call, so
the order of operations and the lambda path can be checked without running dynamics.
"""
import json

import numpy as np
import openmm as mm
import pytest
from openmm import unit

from act import unified_ee
from act.unified_ee import (KB, _RAMP_DLAMBDA, _RAMP_STEPS_PER_POINT, _md_safe,
                            _ramp_from_endpoint_a, ee_walk)

KT = KB * 298.15
ENTRY = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.1, 0.0]])
STEP = 0.001                       # displacement of every successful MD call, in nm
LADDER = [0.0, 0.5, 1.0]
N_MD = 7                           # MD steps per sweep of the walk, unlike the ramp's 300


def _as_array(positions):
    values = getattr(positions, "value_in_unit", None)
    return np.array(values(unit.nanometer) if values else positions, dtype=float)


class _State:
    def __init__(self, positions):
        self._positions = positions

    def getPositions(self):
        return self._positions * unit.nanometer


class _Integrator:
    """Moves every atom by STEP per call; the calls listed in `fail` blow up instead."""

    def __init__(self, context, fail, mode, error):
        self.context, self.fail, self.mode, self.error = context, set(fail), mode, error
        self.calls = 0

    def step(self, n):
        index, self.calls = self.calls, self.calls + 1
        self.context.events.append(("md", int(n), self.context.lam))
        if index in self.fail:
            if self.error is not None:
                raise self.error
            if self.mode == "raise":
                raise mm.OpenMMException("Particle coordinate is NaN")
            self.context.positions = np.full_like(ENTRY, np.nan)
        else:
            self.context.positions = self.context.positions + STEP


class _Context:
    def __init__(self, fail=(), mode="nan", error=None):
        self.events = []
        self.lam = None
        self.positions = ENTRY.copy()
        self.integrator = _Integrator(self, fail, mode, error)

    def getIntegrator(self):
        return self.integrator

    def getState(self, **kwargs):
        return _State(self.positions.copy())

    def setPositions(self, positions):
        self.positions = _as_array(positions)
        self.events.append(("positions", self.positions.copy()))

    def setVelocitiesToTemperature(self, temperature, seed=None):
        self.events.append(("velocities", temperature.value_in_unit(unit.kelvin), seed))

    def setPeriodicBoxVectors(self, a, b, c):
        self.events.append(("box", (a, b, c)))


class _Fep:
    n_grid = 5

    def set_lambda(self, ctx, lam):
        ctx.lam = float(lam)
        ctx.events.append(("lambda", float(lam)))

    def set_bias_table(self, ctx, values):
        ctx.events.append(("bias", np.asarray(values, float).copy()))

    def u_physical(self, ctx, lam, kT):
        return 0.0

    def delta_h(self, ctx):
        return 0.0


class _Bias:
    """A frozen bias whose table is all ones, so it can be told apart from the ramp's zeros."""

    def grid_V(self):
        return np.ones(_Fep.n_grid)

    def V(self, s):
        return 0.0

    def _accumulate(self, s):
        pass

    def _refresh_dF(self):
        pass


def _ramp(context, target, seed=11, box=None):
    return _ramp_from_endpoint_a(_Fep(), context, context.getIntegrator(), KT, target,
                                 ENTRY.copy(), box, seed)


def _kinds(context, kind):
    return [event for event in context.events if event[0] == kind]


def _ramp_lambdas(context):
    """Lambda of every MD call that belongs to a ramp (the ones with 300 steps)."""
    return [event[2] for event in _kinds(context, "md") if event[1] == _RAMP_STEPS_PER_POINT]


def _split_passes(context):
    """Events of each ramp pass. A pass opens with a seeded velocity draw; the unseeded
    draws are the redraws that follow a failed MD call."""
    starts = [i for i, event in enumerate(context.events)
              if event[0] == "velocities" and event[2] is not None]
    bounds = starts + [len(context.events)]
    return [context.events[bounds[i]:bounds[i + 1]] for i in range(len(starts))]


# --------------------------------------------------------------------------------------------
# The ramp itself
# --------------------------------------------------------------------------------------------

def test_lambda_is_zero_before_the_velocities_are_drawn():
    """New velocities are shifted along the forces at the current lambda, so it must be 0."""
    context = _Context()
    _ramp(context, 0.5, seed=11)
    first_draw = next(i for i, event in enumerate(context.events) if event[0] == "velocities")
    before = context.events[:first_draw]
    assert [event[1] for event in before if event[0] == "lambda"][-1] == 0.0
    assert not [event for event in before if event[0] == "md"]
    assert np.allclose([event for event in before if event[0] == "positions"][-1][1], ENTRY)
    _, temperature, seed = context.events[first_draw]
    assert temperature == pytest.approx(298.15)
    assert seed == 11 + 7919


@pytest.mark.parametrize("target", [0.02, 0.26, 0.5, 0.74, 1.0])
def test_ramp_climbs_to_the_target_in_small_lambda_steps(target):
    context = _Context()
    record = _ramp(context, target)
    md = _kinds(context, "md")
    path = np.array([0.0] + [event[2] for event in md])
    spacing = np.diff(path)
    assert path[-1] == pytest.approx(target, abs=1e-12)
    assert np.all(spacing > 0.0)
    assert spacing.max() <= _RAMP_DLAMBDA * (1.0 + 1e-9)
    assert np.allclose(spacing, spacing[0])                      # evenly spaced
    if len(md) > 1:                                              # and no finer than needed
        assert spacing[0] > 0.5 * _RAMP_DLAMBDA
    assert all(event[1] == _RAMP_STEPS_PER_POINT for event in md)

    assert record["triggered"] is True
    assert record["target_lambda"] == pytest.approx(target)
    assert record["attempts"] == [{"lambda_points": len(md),
                                   "md_steps_per_point": _RAMP_STEPS_PER_POINT,
                                   "failed_at_lambda": None}]
    assert record["md_steps"] == len(md) * _RAMP_STEPS_PER_POINT
    # The returned configuration is the one reached after the last point.
    assert np.allclose(_as_array(record["positions"]), ENTRY + STEP * len(md))


def test_ramp_to_half_way_takes_fourteen_points():
    """0.5 / (1/27) = 13.5, so fourteen points are the fewest that keep the spacing."""
    context = _Context()
    record = _ramp(context, 0.5)
    assert record["attempts"][0]["lambda_points"] == 14
    assert _ramp_lambdas(context) == pytest.approx(np.linspace(0.0, 0.5, 15)[1:])


def test_ramp_runs_without_tempering_bias():
    context = _Context()
    _ramp(context, 0.5)
    tables = _kinds(context, "bias")
    assert len(tables) == 1
    assert tables[0][1].shape == (_Fep.n_grid,)
    assert not tables[0][1].any()
    first_md = next(i for i, event in enumerate(context.events) if event[0] == "md")
    assert context.events.index(tables[0]) < first_md


@pytest.mark.parametrize("mode", ["nan", "raise"])
def test_failed_first_pass_is_repeated_once_at_half_the_spacing(mode):
    """The third point of the first pass blows up; the second pass is twice as fine."""
    context = _Context(fail=[2], mode=mode)
    record = _ramp(context, 0.5, seed=11)
    first, second = record["attempts"]
    assert first == {"lambda_points": 14, "md_steps_per_point": _RAMP_STEPS_PER_POINT,
                     "failed_at_lambda": pytest.approx(3 * 0.5 / 14)}
    assert second["failed_at_lambda"] is None
    assert second["lambda_points"] in (2 * 14 - 1, 2 * 14)       # ceil(0.5 * 54) = 27
    assert record["md_steps"] == (3 + second["lambda_points"]) * _RAMP_STEPS_PER_POINT

    passes = _split_passes(context)
    assert len(passes) == 2
    assert [event[2] for event in passes[0] if event[0] == "md"] == pytest.approx(
        [0.5 / 14, 1.0 / 14, 1.5 / 14])                          # stops at the failed point
    refined = np.array([0.0] + [event[2] for event in passes[1] if event[0] == "md"])
    assert refined[-1] == pytest.approx(0.5)
    assert np.diff(refined).max() <= 0.5 * _RAMP_DLAMBDA * (1.0 + 1e-9)

    # The second pass starts over from the entry configuration at lambda = 0, with new
    # velocities from a different seed.
    draws = _kinds(context, "velocities")
    seeded = [event for event in draws if event[2] is not None]
    assert [event[2] for event in seeded] == [11 + 7919, 11 + 2 * 7919]
    second_draw = context.events.index(seeded[1])
    before = context.events[:second_draw]
    assert [event[1] for event in before if event[0] == "lambda"][-1] == 0.0
    assert np.allclose([event for event in before if event[0] == "positions"][-1][1], ENTRY)
    assert np.allclose(_as_array(record["positions"]),
                       ENTRY + STEP * second["lambda_points"])


def test_both_passes_failing_returns_no_positions():
    context = _Context(fail=[0, 1])                 # the first point of each pass
    record = _ramp(context, 0.5)
    assert record["positions"] is None
    assert len(record["attempts"]) == 2
    assert record["attempts"][0]["failed_at_lambda"] == pytest.approx(0.5 / 14)
    assert record["attempts"][1]["failed_at_lambda"] == pytest.approx(
        0.5 / record["attempts"][1]["lambda_points"])
    assert record["md_steps"] == 2 * _RAMP_STEPS_PER_POINT
    assert len(_kinds(context, "md")) == 2          # no third pass


def test_ramp_restores_the_entry_box_before_each_pass():
    box = ("a", "b", "c")
    context = _Context(fail=[0])
    _ramp(context, 0.5, box=box)
    restored = _kinds(context, "box")
    assert [event[1] for event in restored] == [box, box]
    for event in restored:                          # each one precedes that pass's dynamics
        index = context.events.index(event)
        assert context.events[index + 1][0] == "positions"


def test_md_safe_reports_an_instability_and_restores_the_last_good_frame():
    context = _Context(fail=[0])
    ok, positions = _md_safe(context, context.getIntegrator(), 10, KT, ENTRY.copy())
    assert ok is False
    assert np.allclose(positions, ENTRY)
    assert np.allclose(context.positions, ENTRY)
    assert _kinds(context, "velocities")[-1][1] == pytest.approx(298.15)


def test_md_safe_reraises_errors_that_are_not_instabilities():
    """Only blown-up dynamics are recoverable; any other failure has to surface."""
    context = _Context(fail=[0], error=ValueError("force group 40 is out of range"))
    with pytest.raises(ValueError, match="force group"):
        _md_safe(context, context.getIntegrator(), 10, KT, ENTRY.copy())
    with pytest.raises(ValueError, match="force group"):
        _ramp(_Context(fail=[0], error=ValueError("force group 40 is out of range")), 0.5)


# --------------------------------------------------------------------------------------------
# The walk that calls it
# --------------------------------------------------------------------------------------------

def _walk(context, n_sweep=6, **kwargs):
    """A walk held at the middle state (lambda = 0.5) unless `start_i` says otherwise."""
    kwargs.setdefault("lambda_move", "fixed")
    return ee_walk(_Fep(), context, LADDER, kwargs.pop("op", None), np.zeros(3), KT,
                   n_sweep, N_MD, seed=3, **kwargs)


def test_walk_recovers_when_its_first_md_attempt_fails():
    context = _Context(fail=[0])
    result = _walk(context, start_recovery=True)
    recovery = result["start_recovery"]
    assert recovery == {
        "triggered": True, "target_lambda": 0.5,
        "attempts": [{"lambda_points": 14, "md_steps_per_point": _RAMP_STEPS_PER_POINT,
                      "failed_at_lambda": None}],
        "md_steps": 14 * _RAMP_STEPS_PER_POINT,
        "state": 1, "failed_sweep": 0, "recovered": True}
    json.dumps(recovery)                             # plain data, no coordinates

    # One failed attempt, the ramp from 0 to 0.5, then the remaining five sweeps at 0.5.
    md = _kinds(context, "md")
    assert md[0] == ("md", N_MD, 0.5)
    assert [event[2] for event in md[1:15]] == pytest.approx(np.linspace(0.0, 0.5, 15)[1:])
    assert md[15:] == [("md", N_MD, 0.5)] * 5
    assert result["nan_skips"] == 1                  # the failed sweep yields no sample
    assert list(result["N_k"]) == [0, 5, 0]
    # The walk carries on from the configuration the ramp reached.
    assert np.allclose(context.positions, ENTRY + STEP * (14 + 5))


def test_walk_reapplies_its_own_bias_after_the_recovery():
    context = _Context(fail=[0])
    _walk(context, start_recovery=True, op=_Bias(), adapt_bias=False, adapt_weights=False)
    md = [i for i, event in enumerate(context.events) if event[0] == "md"]
    first_sweep_after_ramp = md[15]
    tables = [event[1] for event in context.events[:first_sweep_after_ramp]
              if event[0] == "bias"]
    assert not tables[-2].any()                      # the ramp ran unbiased
    assert np.all(tables[-1] == 1.0)                 # the sweep after it is biased again


def test_walk_whose_first_attempt_succeeds_reports_no_recovery():
    context = _Context()
    result = _walk(context, start_recovery=True)
    assert result["start_recovery"] is None
    assert result["nan_skips"] == 0
    assert list(result["N_k"]) == [0, 6, 0]
    assert _ramp_lambdas(context) == []
    assert _kinds(context, "md") == [("md", N_MD, 0.5)] * 6


def test_a_later_failure_is_an_ordinary_skipped_sweep():
    """Once dynamics have run from the entry frame, a blow-up is not a start problem."""
    context = _Context(fail=[2])
    result = _walk(context, start_recovery=True)
    assert result["start_recovery"] is None
    assert result["nan_skips"] == 1
    assert list(result["N_k"]) == [0, 5, 0]
    assert _ramp_lambdas(context) == []


def test_recovery_is_off_unless_requested():
    context = _Context(fail=[0])
    result = _walk(context)
    assert result["start_recovery"] is None
    assert result["nan_skips"] == 1
    assert _ramp_lambdas(context) == []


def test_no_recovery_for_a_walk_that_starts_at_lambda_zero():
    """There is nothing to ramp towards when the start state is endpoint A itself."""
    context = _Context(fail=[0])
    result = _walk(context, start_recovery=True, start_i=0)
    assert result["start_recovery"] is None
    assert result["nan_skips"] == 1
    assert _ramp_lambdas(context) == []


def test_recovery_fires_at_most_once():
    context = _Context(fail=[0, 15])                 # the first attempt, then the sweep after
    result = _walk(context, start_recovery=True)     # the 14-point ramp
    assert result["start_recovery"]["recovered"] is True
    assert len(_ramp_lambdas(context)) == 14
    assert result["nan_skips"] == 2
    assert list(result["N_k"]) == [0, 4, 0]


def test_walk_stops_when_the_ramp_cannot_reach_its_start_state():
    context = _Context(fail=[0, 1, 2])               # the attempt and both ramp passes
    with pytest.raises(RuntimeError, match="start recovery could not reach"):
        _walk(context, start_recovery=True)


# --------------------------------------------------------------------------------------------
# The orchestration around the walk
# --------------------------------------------------------------------------------------------

def _run(monkeypatch, context, **kwargs):
    """Pilot-free run on a fixed three-state ladder, with the estimators stubbed out."""
    monkeypatch.setattr(unified_ee, "_estimate",
                        lambda su, slw, K, kT, g: (0.0, (1.0, 1.0), 0.0))
    monkeypatch.setattr(unified_ee, "sampled_overlap_matrix", lambda *args, **kwargs: None)
    calls = []
    walk = unified_ee.ee_walk

    def recording_walk(*args, **walk_kwargs):
        calls.append(walk_kwargs)
        return walk(*args, **walk_kwargs)

    monkeypatch.setattr(unified_ee, "ee_walk", recording_walk)
    result = unified_ee.run_unified_ee(
        _Fep(), context, temperature=298.15, n_sweep=12, n_md=N_MD, temper=False,
        grid=(LADDER, [0.0, 0.0, 0.0]), adaptation_sweeps=6, production_mode="stratified",
        **kwargs)
    return result, calls


def test_only_the_adaptation_walk_may_ramp(monkeypatch):
    """Production walks start from frames the adaptation walk reached at their own lambda."""
    context = _Context(fail=[0])
    result, calls = _run(monkeypatch, context, adaptation_start_recovery=True)
    adaptation = [kwargs for kwargs in calls if kwargs["adapt_weights"]]
    production = [kwargs for kwargs in calls if not kwargs["adapt_weights"]]
    assert len(adaptation) == 1 and adaptation[0]["start_recovery"] is True
    assert len(production) == 3
    assert not any(kwargs.get("start_recovery") for kwargs in production)

    recovery = result["adaptation_lambda_diagnostics"]["start_recovery"]
    assert recovery["recovered"] is True
    assert recovery["state"] == 1 and recovery["failed_sweep"] == 0
    assert recovery["target_lambda"] == 0.5
    json.dumps(recovery)
    assert result["nan_skips"] == 0                  # production itself was stable


def test_a_stable_start_reports_no_recovery(monkeypatch):
    result, _ = _run(monkeypatch, _Context(), adaptation_start_recovery=True)
    assert result["adaptation_lambda_diagnostics"]["start_recovery"] is None


def test_recovery_is_not_requested_by_default(monkeypatch):
    result, calls = _run(monkeypatch, _Context(fail=[0]))
    adaptation = [kwargs for kwargs in calls if kwargs["adapt_weights"]]
    assert adaptation[0]["start_recovery"] is False
    assert result["adaptation_lambda_diagnostics"]["start_recovery"] is None

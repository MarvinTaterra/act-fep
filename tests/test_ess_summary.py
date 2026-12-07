"""Effective-sample-size summary: a (min, max) pair that also carries the per-state profile."""
import numpy as np
import pytest

from act.unified_ee import EssSummary, _ess_per_state


def test_ess_summary_unpacks_as_min_max_and_carries_the_vector():
    ess = EssSummary([0.5, float("nan"), 0.014, 0.9])
    low, high = ess
    assert (low, high) == (pytest.approx(0.014), pytest.approx(0.9))
    assert tuple(float(e) for e in ess) == (pytest.approx(0.014), pytest.approx(0.9))
    assert len(ess.per_state) == 4
    assert ess.argmin_state == 2                      # which state reweights worst
    assert ess.min_finite == pytest.approx(0.014)


def test_ess_per_state_falls_back_for_a_plain_two_tuple():
    assert _ess_per_state(EssSummary([0.2, 0.3]), 2) == [0.2, 0.3]
    plain = _ess_per_state((0.2, 0.3), 4)
    assert len(plain) == 4 and all(np.isnan(v) for v in plain)


def test_ess_summary_handles_an_all_nan_vector():
    ess = EssSummary([float("nan")] * 3)
    assert tuple(ess) == (0.0, 0.0)
    assert ess.argmin_state is None
    assert ess.min_finite == 0.0

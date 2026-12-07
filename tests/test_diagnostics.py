"""Statistical inefficiency on a series with a known correlation time, and subsampling."""
import numpy as np
import pytest

from act.diagnostics import statistical_inefficiency, subsample_indices


def _ar1(phi, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    series = np.zeros(n)
    for t in range(1, n):
        series[t] = phi * series[t - 1] + rng.normal()
    return series


@pytest.mark.parametrize("phi", [0.5, 0.8])
def test_statistical_inefficiency_of_an_ar1_series(phi):
    """For an AR(1) process the exact value is g = (1 + phi) / (1 - phi)."""
    g = statistical_inefficiency(_ar1(phi))
    g_true = (1 + phi) / (1 - phi)
    assert abs(g - g_true) / g_true < 0.15


def test_constant_or_very_short_series_have_unit_inefficiency():
    assert statistical_inefficiency(np.ones(50)) == 1.0
    assert statistical_inefficiency([1.0, 2.0]) == 1.0


def test_subsample_spacing_follows_the_inefficiency():
    indices = subsample_indices(np.zeros(1000), g=9.0)
    assert indices[1] - indices[0] == 9
    assert indices[0] == 0

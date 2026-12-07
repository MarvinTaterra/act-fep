"""OPES expanded-ensemble bias on the tempering coordinate.

The analytic part needs no dynamics: for s ~ N(mu, sigma^2) in the physical ensemble the
expanded free energies are dF_k = gamma_k mu - beta gamma_k^2 sigma^2 / 2, so samples drawn
from the expanded target must reweight back to mu and reproduce dF_k.

The dynamics part drives the tempering coordinate of a short torsion chain and checks the
bookkeeping that has to hold however short the run is.
"""
import numpy as np
import openmm as mm
import pytest
from openmm import unit
from scipy.special import logsumexp

from act.opes_expanded import OPESExpandedBias, auto_ladder
from act.unified_ee import RelativeEEFep


def test_expanded_target_reweights_to_the_physical_gaussian():
    kT, mu, sigma = 2.5, 300.0, 30.0
    beta = 1.0 / kT
    op = OPESExpandedBias(fused=None, n_states=16, gamma_max=1.0)
    op.kT, op.beta = kT, beta
    g = op.gammas
    true_dF = g * mu - 0.5 * beta * g ** 2 * sigma ** 2
    true_dF -= true_dF[0]
    op.dF = true_dF.copy()

    rng = np.random.default_rng(0)
    K, n = len(g), 400_000
    ks = rng.integers(0, K, n)
    s = rng.normal(mu - beta * g[ks] * sigma ** 2, sigma)    # samples of the expanded target

    bV = beta * op.V(s)                                      # log weight to the physical ensemble
    w = np.exp(bV - bV.max())
    reweighted_mean = float(np.sum(w * s) / np.sum(w))

    logW = logsumexp(bV)
    logS = logsumexp(bV[None, :] - beta * g[:, None] * s[None, :], axis=1)
    recovered = -kT * (logS - logW)
    recovered -= recovered[0]

    assert abs(reweighted_mean - mu) < 2.0
    assert float(np.max(np.abs(recovered - true_dF))) < 2.0


def test_online_estimator_matches_the_batch_formula():
    """Accumulating frame by frame gives the same dF as the closed-form sums."""
    op = OPESExpandedBias(fused=None, gammas=[0.0, 0.5, 1.0])
    s = np.array([-3.0, -1.0, -2.5, -0.5])
    for value in s:
        op._accumulate(value)          # dF stays 0 throughout, so V is the same for every frame
    op._refresh_dF()
    bV = op.beta * np.asarray([float(OPESExpandedBias(None, gammas=[0.0, 0.5, 1.0]).V(x))
                               for x in s])
    logS = logsumexp(bV[None, :] - op.beta * op.gammas[:, None] * s[None, :], axis=1)
    expected = -op.kT * (logS - logsumexp(bV))
    assert op.dF == pytest.approx(expected - expected[0])
    assert op.dF[0] == 0.0


def test_bias_is_flat_outside_the_materialised_grid():
    """The tabulated bias is held constant beyond its grid, so the analytic one must be too."""
    class Grid:
        s_grid = np.linspace(-1.0, 1.0, 11)

    op = OPESExpandedBias(Grid(), gammas=[0.0, 0.5, 1.0])
    op.dF[:] = [0.0, 1.0, 2.0]
    assert op.V(-100.0) == pytest.approx(op.V(-1.0))
    assert op.V(100.0) == pytest.approx(op.V(1.0))
    op._accumulate(100.0)
    assert op.out_of_grid == 1


def test_frozen_copy_keeps_the_bias_and_drops_the_history():
    class Grid:
        s_grid = np.linspace(-5.0, 1.0, 13)

    op = OPESExpandedBias(Grid(), temperature=310.0, gammas=[0.0, 0.3, 1.0], update_stride=7)
    for value in (-3.0, -1.0, -2.0):
        op._accumulate(value)
    op._refresh_dF()
    frozen = op.frozen_copy()
    assert np.allclose(frozen.grid_V(), op.grid_V())
    assert frozen.kT == pytest.approx(op.kT)
    assert frozen.s_hist == [] and frozen.logw_hist == []
    frozen.dF[1] += 1.0                                      # independent of the original
    assert not np.allclose(frozen.dF, op.dF)


# --------------------------------------------------------------------------------------------
# Driving a real tempering coordinate
# --------------------------------------------------------------------------------------------

def _torsion_chain(n_atoms=5, k=6.0):
    """A bonded zigzag chain with one threefold torsion per rotatable bond."""
    system = mm.System()
    for _ in range(n_atoms):
        system.addParticle(12.0 * unit.amu)
    bond = mm.HarmonicBondForce()
    for i in range(n_atoms - 1):
        bond.addBond(i, i + 1, 0.153 * unit.nanometer,
                     250000.0 * unit.kilojoule_per_mole / unit.nanometer ** 2)
    system.addForce(bond)
    angle = mm.HarmonicAngleForce()
    for i in range(n_atoms - 2):
        angle.addAngle(i, i + 1, i + 2, 1.911 * unit.radian,
                       500.0 * unit.kilojoule_per_mole / unit.radian ** 2)
    system.addForce(angle)
    torsion = mm.PeriodicTorsionForce()
    for i in range(n_atoms - 3):
        torsion.addTorsion(i, i + 1, i + 2, i + 3, 3, 0.0 * unit.radian,
                           k * unit.kilojoule_per_mole)
    system.addForce(torsion)
    positions = np.array([[0.125 * i, 0.088 * (i % 2), 0.02 * i] for i in range(n_atoms)])
    return system, positions * unit.nanometer


@pytest.fixture()
def chain():
    system, positions = _torsion_chain()
    fep = RelativeEEFep(system, range(system.getNumParticles()), rest_min=0.4)
    integrator = mm.LangevinMiddleIntegrator(298.15 * unit.kelvin, 2.0 / unit.picosecond,
                                             0.002 * unit.picosecond)
    integrator.setRandomNumberSeed(5)
    context = mm.Context(fep.system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    mm.LocalEnergyMinimizer.minimize(context, maxIterations=200)
    context.setVelocitiesToTemperature(298.15 * unit.kelvin, 5)
    yield fep, context
    del context, integrator


def _table(fep):
    return np.asarray(fep._fn.getFunctionParameters()[0], dtype=float)


def test_opes_drives_the_tempering_coordinate_consistently(chain):
    fep, context = chain
    op = OPESExpandedBias(fep, temperature=298.15, n_states=8, update_stride=10)
    op.run(context, 600)
    energy = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole)
    marginal = op.state_marginal()
    log_weights = op.frame_log_weights()

    assert np.isfinite(energy) and np.all(np.isfinite(op.dF))
    assert len(op.s_hist) == 600 // 10
    assert abs(op.dF[0]) < 1e-9                               # anchored at the physical state
    assert np.allclose(_table(fep), op.grid_V(), atol=1e-6)   # the context holds this bias
    assert abs(marginal.sum() - 1.0) < 1e-9
    assert abs(logsumexp(log_weights)) < 1e-9
    assert 0.0 < op.effective_sample_size() <= 1.0 + 1e-9
    assert op.out_of_grid == 0                                # the auto-sized grid covers s

    # The bias felt by the dynamics is the bias used for reweighting.
    s = fep.delta_h(context)
    applied = context.getState(getEnergy=True, groups={fep.BIAS_GROUP}).getPotentialEnergy()
    assert applied.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(op.V(s), abs=1e-3)


def test_reweighted_average_of_a_constant_is_that_constant(chain):
    fep, context = chain
    op = OPESExpandedBias(fep, temperature=298.15, n_states=4, update_stride=10)
    op.run(context, 200)
    assert op.reweight_average(np.full(len(op.s_hist), 3.5)) == pytest.approx(3.5)
    op.reset_history()
    assert op.s_hist == [] and not op.dF.any()
    assert np.isnan(op.effective_sample_size())


def test_auto_ladder_spans_gamma_zero_to_one(chain):
    fep, context = chain
    gammas, info = auto_ladder(fep, context, kt_per_rung=2.0, n_pilot=7,
                               equil_steps=120, sample_steps=300)
    assert np.all(np.diff(gammas) > 0)
    assert abs(gammas[0]) < 1e-9 and abs(gammas[-1] - 1.0) < 1e-9
    assert len(gammas) == info["n_rungs"] and len(gammas) >= 2
    assert np.all(info["var_s"] >= 0.0)
    assert not _table(fep).any()                              # the pilot bias is removed again


def test_gamma_pilot_samples_the_tilted_ensemble(chain):
    """A bias gamma * s softens the torsions, so the mean of s falls as gamma rises."""
    fep, context = chain
    _, info = auto_ladder(fep, context, n_pilot=3, equil_steps=1000, sample_steps=30000)
    mean_s = info["mean_s"]
    assert mean_s[2] < mean_s[1] < mean_s[0] < 0.0
    assert mean_s[0] - mean_s[2] > 1.0                        # about 2 kJ/mol for this chain
    # dF/dgamma = <s>, integrated by the trapezoid rule over the three pilot points.
    assert info["dF_total"] == pytest.approx(0.25 * (mean_s[0] + 2 * mean_s[1] + mean_s[2]))

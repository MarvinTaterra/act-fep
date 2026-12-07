"""Live pose-loss abort: the decision rule and its hook in the sampler."""
import numpy as np
import pytest
from openmm import unit

from act import unified_ee
from act.poseabort import (DEFAULT_MINIMUM_RETAINED, PoseAbortPolicy, PoseLostAbort,
                           policy_from_options, retained_contacts)

THRESHOLDS = {"hbond__a": 0.36, "hbond__b": 0.36, "hbond__c": 0.36,
              "hbond__d": 0.40, "hbond__e": 0.40}


def _series(values_by_name, n=250):
    return {name: [value] * n for name, value in values_by_name.items()}


# ----------------------------------------------------------------------------- the policy

def test_policy_is_disabled_without_calibrated_thresholds():
    """No thresholds, no abort: the policy never invents a limit of its own."""
    policy = PoseAbortPolicy(thresholds_nm={})
    assert not policy.enabled
    assert policy.evaluate(_series({}), progress=0.9)["abort"] is False
    assert policy_from_options(None) is None
    assert policy_from_options({}) is None
    assert policy_from_options({"thresholds_nm": {}}) is None
    assert policy_from_options({"thresholds_nm": THRESHOLDS}) is not None


def test_grace_period_protects_early_transients():
    policy = PoseAbortPolicy(THRESHOLDS, grace_fraction=0.25, window=10,
                             consecutive_required=1, minimum_retained=2)
    lost = _series({k: 0.90 for k in THRESHOLDS}, n=50)
    early = policy.evaluate(lost, progress=0.10)
    assert early["abort"] is False and early["reason"] == "within grace period"
    assert policy.evaluate(lost, progress=0.50)["abort"] is True


def test_a_single_bad_window_does_not_abort():
    """One failing window is noise; it takes `consecutive_required` in a row."""
    policy = PoseAbortPolicy(THRESHOLDS, grace_fraction=0.0, window=10,
                             consecutive_required=3, minimum_retained=2)
    lost = _series({k: 0.90 for k in THRESHOLDS}, n=50)
    held = _series({k: 0.30 for k in THRESHOLDS}, n=50)
    assert policy.evaluate(lost, 0.5)["abort"] is False
    assert policy.evaluate(lost, 0.5)["abort"] is False
    # A recovery resets the counter: a trajectory that comes back is not lost.
    assert policy.evaluate(held, 0.5)["abort"] is False
    assert policy.evaluate(lost, 0.5)["abort"] is False
    assert policy.evaluate(lost, 0.5)["abort"] is False
    assert policy.evaluate(lost, 0.5)["abort"] is True


def test_minimum_retained_is_the_number_of_contacts_that_must_hold():
    """With five contacts and the default floor of three, three held is enough and two is not."""
    assert DEFAULT_MINIMUM_RETAINED == 3
    policy = PoseAbortPolicy(THRESHOLDS, grace_fraction=0.0, window=5, consecutive_required=1)
    three = _series({"hbond__a": 0.30, "hbond__b": 0.30, "hbond__c": 0.30,
                     "hbond__d": 0.90, "hbond__e": 0.90}, n=20)
    verdict = policy.evaluate(three, 0.9)
    assert verdict["abort"] is False
    assert verdict["retained"] == ["hbond__a", "hbond__b", "hbond__c"]
    two = _series({"hbond__a": 0.30, "hbond__b": 0.30, "hbond__c": 0.90,
                   "hbond__d": 0.90, "hbond__e": 0.90}, n=20)
    assert policy.evaluate(two, 0.9)["abort"] is True


def test_windowed_median_ignores_a_transient_excursion():
    """A few bad frames inside an otherwise healthy window are thermal motion, not pose loss."""
    policy = PoseAbortPolicy(THRESHOLDS, grace_fraction=0.0, window=11,
                             consecutive_required=1, minimum_retained=5)
    series = {name: [0.30] * 8 + [0.99] * 3 for name in THRESHOLDS}
    assert policy.evaluate(series, 0.9)["abort"] is False


def test_incomplete_contacts_never_count_as_lost():
    """A contact with fewer samples than the window is not scored at all."""
    policy = PoseAbortPolicy(THRESHOLDS, grace_fraction=0.0, window=100,
                             consecutive_required=1, minimum_retained=2)
    partial = {name: [0.30] * 10 for name in THRESHOLDS}
    verdict = policy.evaluate(partial, 0.9)
    assert verdict["abort"] is False and verdict["reason"] == "insufficient samples"


def test_report_names_what_failed_and_why():
    policy = PoseAbortPolicy(THRESHOLDS, grace_fraction=0.0, window=5,
                             consecutive_required=1, minimum_retained=4)
    verdict = policy.evaluate(_series({k: 0.90 for k in THRESHOLDS}, n=10), 0.62)
    assert verdict["abort"] is True
    assert verdict["retained_count"] == 0 and verdict["minimum_retained"] == 4
    assert "62%" in verdict["message"]
    assert verdict["thresholds_nm"] == THRESHOLDS


def test_policy_rejects_incoherent_configuration():
    with pytest.raises(ValueError, match="grace_fraction"):
        PoseAbortPolicy(THRESHOLDS, grace_fraction=1.5)
    with pytest.raises(ValueError, match="minimum_retained"):
        PoseAbortPolicy(THRESHOLDS, minimum_retained=-1)


def test_contact_retention_rule_is_shared_between_gate_and_abort():
    """The live policy and the post-run check apply one rule, so they cannot disagree."""
    thresholds = {"hbond__a": 0.36, "hbond__b": 0.36, "hbond__c": 0.36}
    values = {"hbond__a": [0.30] * 50, "hbond__b": [0.30] * 50, "hbond__c": [0.90] * 50}
    held, detail = retained_contacts(values, thresholds)
    assert held == ["hbond__a", "hbond__b"]
    assert detail["hbond__c"]["retained"] is False

    policy = PoseAbortPolicy(thresholds, window=50, grace_fraction=0.0)
    assert policy.retained(values) == held


# ------------------------------------------------------------------------ the sampler hook

REFERENCE = np.array([
    [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],     # ligand core
    [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 1.0],     # receptor frame
])


class _State:
    def __init__(self, positions):
        self._positions = positions

    def getPositions(self):
        return self._positions * unit.nanometer


class _Integrator:
    """Each MD call moves the ligand core to the next offset along x."""

    def __init__(self, context, offsets):
        self.context, self.offsets, self.calls = context, list(offsets), 0

    def step(self, n):
        offset = self.offsets[min(self.calls, len(self.offsets) - 1)]
        self.calls += 1
        moved = REFERENCE.copy()
        moved[:3, 0] += offset
        self.context.positions = moved


class _Context:
    def __init__(self, offsets):
        self.positions = REFERENCE.copy()
        self.integrator = _Integrator(self, offsets)

    def getIntegrator(self):
        return self.integrator

    def getState(self, **kwargs):
        return _State(self.positions)

    def setPositions(self, positions):
        pass

    def setVelocitiesToTemperature(self, temperature, seed=None):
        pass


class _Fep:
    n_grid = 3

    def set_lambda(self, ctx, lam):
        pass

    def u_physical(self, ctx, lam, kT):
        return 0.0

    def delta_h(self, ctx):
        return 0.0

    def set_bias_table(self, ctx, values):
        pass


def _walk(offsets, policy, n_sweep=8):
    """A fixed-state walk that tracks one ligand-receptor contact (atom 0 to atom 3)."""
    return unified_ee.ee_walk(
        _Fep(), _Context(offsets), [0.0, 0.5, 1.0], None, np.zeros(3), 2.5,
        n_sweep=n_sweep, n_md=1, lambda_move="fixed", start_i=1,
        diagnostic_atoms=[0, 1, 2], pose_alignment_atoms=[3, 4, 5], structural_stride=1,
        contact_groups={"near": {"ligand": [0], "receptor": [3]}}, pose_abort=policy)


def test_walk_aborts_once_the_contact_is_lost_for_long_enough():
    """The contact starts at 2.0 nm, far outside its 1.0 nm limit, and never returns."""
    policy = PoseAbortPolicy({"near": 1.0}, minimum_retained=1, grace_fraction=0.0,
                             window=3, consecutive_required=2)
    with pytest.raises(PoseLostAbort) as raised:
        _walk([0.0] * 8, policy)
    report = raised.value.report
    # Three frames fill the window (sweeps 0-2), the first failing check is at sweep 2 and
    # the second, which confirms it, at sweep 3.
    assert report["sweep"] == 3
    assert report["state"] == 1
    assert report["retained_count"] == 0
    assert report["consecutive_failures"] == 2


def test_walk_runs_to_the_end_while_the_contact_holds():
    """The ligand sits 1.5 nm closer, so the contact (0.5 nm) is inside its limit."""
    policy = PoseAbortPolicy({"near": 1.0}, minimum_retained=1, grace_fraction=0.0,
                             window=3, consecutive_required=2)
    result = _walk([1.5] * 8, policy)
    assert sum(result["N_k"]) == 8
    assert result["contact_distances"]["near"][1] == pytest.approx([0.5] * 8)


def test_walk_without_a_policy_never_aborts():
    result = _walk([0.0] * 8, None)
    assert sum(result["N_k"]) == 8


def test_only_production_walks_are_checked_for_pose_loss(monkeypatch):
    """The adaptation walk is still learning its bias, so an excursion there is expected."""
    monkeypatch.setattr(unified_ee, "_estimate",
                        lambda su, slw, K, kT, g: (0.0, (1.0, 1.0), 0.0))
    monkeypatch.setattr(unified_ee, "sampled_overlap_matrix", lambda *args, **kwargs: None)
    calls = []
    walk = unified_ee.ee_walk

    def recording_walk(*args, **kwargs):
        calls.append(kwargs)
        return walk(*args, **kwargs)

    monkeypatch.setattr(unified_ee, "ee_walk", recording_walk)
    policy = PoseAbortPolicy({"near": 1.0}, minimum_retained=1, grace_fraction=0.0,
                             window=1000)
    unified_ee.run_unified_ee(
        _Fep(), _Context([1.5]), temperature=298.15, n_sweep=12, n_md=1, temper=False,
        grid=([0.0, 0.5, 1.0], [0.0, 0.0, 0.0]), adaptation_sweeps=6,
        production_mode="stratified", diagnostic_atoms=[0, 1, 2],
        pose_alignment_atoms=[3, 4, 5],
        contact_groups={"near": {"ligand": [0], "receptor": [3]}}, pose_abort=policy)
    adaptation = [kwargs for kwargs in calls if kwargs["adapt_weights"]]
    production = [kwargs for kwargs in calls if not kwargs["adapt_weights"]]
    assert len(adaptation) == 1
    assert adaptation[0].get("pose_abort") is None
    assert len(production) == 3
    assert all(kwargs["pose_abort"] is policy for kwargs in production)

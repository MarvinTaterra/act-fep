"""Coordinate frames and structural series kept by the sampler.

A stand-in context moves a three-atom ligand core by a known offset on every MD call while a
three-atom receptor stays put, so the pose RMSD of each frame is that offset and the retained
coordinates can be checked exactly.
"""
import inspect

import numpy as np
import openmm as mm
import pytest
from openmm import unit

from act import rbfe, unified_ee

REFERENCE = np.array([
    [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0],        # ligand core
    [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 1.0],        # receptor
])
LIGAND, RECEPTOR = [0, 1, 2], [3, 4, 5]
BOX = tuple(mm.Vec3(*row) * unit.nanometer
            for row in ([3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]))
BOX_NM = np.diag([3.0, 4.0, 5.0])
LADDER = [0.0, 0.5, 1.0]
KT = 2.479


class _State:
    def __init__(self, positions, box):
        self._positions = positions
        if box is not None:
            self.getPeriodicBoxVectors = lambda: box

    def getPositions(self):
        return self._positions * unit.nanometer


class _Integrator:
    """MD call number `n` leaves the ligand core displaced by `offsets[n]` along x."""

    def __init__(self, context, offsets):
        self.context, self.offsets, self.calls = context, list(offsets), 0

    def step(self, n):
        offset = self.offsets[min(self.calls, len(self.offsets) - 1)]
        self.calls += 1
        moved = REFERENCE.copy()
        moved[:3, 0] += offset
        self.context.positions = moved


class _Context:
    def __init__(self, offsets, box=None):
        self.positions = REFERENCE.copy()
        self.box = box
        self.integrator = _Integrator(self, offsets)

    def getIntegrator(self):
        return self.integrator

    def getState(self, **kwargs):
        return _State(self.positions, self.box)

    def setPositions(self, positions):
        pass

    def setVelocitiesToTemperature(self, temperature, seed=None):
        pass

    def setPeriodicBoxVectors(self, a, b, c):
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


def _shifted(offset):
    frame = REFERENCE.copy()
    frame[:3, 0] += offset
    return frame


def _walk(offsets, n_sweep=None, box=None, **kwargs):
    """A walk held at the middle state, with the receptor as the alignment frame."""
    kwargs.setdefault("diagnostic_atoms", LIGAND)
    kwargs.setdefault("pose_alignment_atoms", RECEPTOR)
    kwargs.setdefault("structural_stride", 1)
    return unified_ee.ee_walk(
        _Fep(), _Context(offsets, box), LADDER, None, np.zeros(3), KT,
        len(offsets) if n_sweep is None else n_sweep, 1, lambda_move="fixed", start_i=1,
        **kwargs)


OFFSETS = [0.00, 0.10, 0.50, 0.20, 0.30, 0.05, 0.25, 0.15, 0.40, 0.35]


def test_nothing_is_retained_unless_asked():
    result = _walk(OFFSETS)
    assert result["retained_worst_pose"] is None
    assert result["retained_final_positions"] == [None, None, None]
    assert result["retained_final_boxes"] == [None, None, None]
    assert result["retained_stride_frames"] == []
    # The scalar series costs nothing and is always there.
    assert len(result["structural_series"]["sweep"]) == len(OFFSETS)


def test_pose_rmsd_of_a_rigid_shift_is_the_shift():
    result = _walk(OFFSETS)
    assert result["pose_rmsd"][1] == pytest.approx(OFFSETS, abs=1e-9)
    assert result["internal_core_rmsd"][1] == pytest.approx([0.0] * len(OFFSETS), abs=1e-7)
    assert result["pose_rmsd"][0] == [] and result["pose_rmsd"][2] == []


def test_final_frame_is_kept_for_each_sampled_state():
    result = _walk(OFFSETS, retain_frames=True, box=BOX)
    finals = result["retained_final_positions"]
    assert finals[0] is None and finals[2] is None          # never visited
    assert np.allclose(finals[1], _shifted(OFFSETS[-1]))
    assert np.allclose(result["retained_final_boxes"][1], BOX_NM)
    assert result["retained_final_boxes"][0] is None


def test_worst_pose_frame_is_the_most_displaced_one():
    result = _walk(OFFSETS, retain_frames=True, box=BOX)
    worst = result["retained_worst_pose"]
    assert worst["rmsd_nm"] == pytest.approx(0.50)
    assert worst["sweep"] == 2 and worst["state"] == 1
    assert np.allclose(worst["positions_nm"], _shifted(0.50))
    assert np.allclose(worst["box_nm"], BOX_NM)


def test_frames_without_a_periodic_box_carry_no_box():
    result = _walk(OFFSETS, retain_frames=True, frame_stride=5)
    assert result["retained_worst_pose"]["box_nm"] is None
    assert result["retained_final_boxes"] == [None, None, None]
    assert all(frame["box_nm"] is None for frame in result["retained_stride_frames"])


def test_stride_frames_form_a_time_series():
    result = _walk(OFFSETS, retain_frames=True, frame_stride=3, box=BOX)
    frames = result["retained_stride_frames"]
    assert [frame["sweep"] for frame in frames] == [0, 3, 6, 9]
    assert all(frame["state"] == 1 for frame in frames)
    for frame in frames:
        assert np.allclose(frame["positions_nm"], _shifted(OFFSETS[frame["sweep"]]))
        assert np.allclose(frame["box_nm"], BOX_NM)


def test_no_time_series_without_a_stride():
    result = _walk(OFFSETS, retain_frames=True)
    assert result["retained_stride_frames"] == []
    assert result["retained_final_positions"][1] is not None


def test_warm_up_sweeps_are_neither_sampled_nor_retained():
    result = _walk(OFFSETS, retain_frames=True, frame_stride=1, warmup=7)
    assert list(result["N_k"]) == [0, 3, 0]
    assert [frame["sweep"] for frame in result["retained_stride_frames"]] == [7, 8, 9]
    assert result["structural_series"]["sweep"] == [7, 8, 9]
    # The worst frame is the worst of the retained sweeps, not of the whole walk.
    assert result["retained_worst_pose"]["rmsd_nm"] == pytest.approx(0.40)


def test_structural_series_logs_sweep_state_and_observables():
    contacts = {"near": {"ligand": [0], "receptor": [3]},
                "empty": {"ligand": [], "receptor": [3]}}          # dropped: no ligand atoms
    result = _walk(OFFSETS, structural_stride=2, contact_groups=contacts)
    series = result["structural_series"]
    assert series["sweep"] == [0, 2, 4, 6, 8]
    assert series["state"] == [1] * 5
    assert series["environment_aligned_pose_rmsd_nm"] == pytest.approx(OFFSETS[::2], abs=1e-9)
    assert series["internal_core_rmsd_nm"] == pytest.approx([0.0] * 5, abs=1e-7)
    # Atom 0 starts 2.0 nm from atom 3 and moves towards it by the offset.
    assert set(series["contacts"]) == {"near"}
    assert series["contacts"]["near"] == pytest.approx([2.0 - x for x in OFFSETS[::2]])
    assert result["contact_distances"]["near"][1] == pytest.approx(series["contacts"]["near"])


def test_without_an_alignment_frame_only_the_internal_rmsd_is_recorded():
    result = _walk(OFFSETS, pose_alignment_atoms=None, retain_frames=True)
    series = result["structural_series"]
    assert len(series["internal_core_rmsd_nm"]) == len(OFFSETS)
    assert np.isnan(series["environment_aligned_pose_rmsd_nm"]).all()
    assert result["pose_rmsd"][1] == []
    assert result["retained_worst_pose"] is None
    assert result["retained_final_positions"][1] is not None


# --------------------------------------------------------------------------------------------
# Pooling over walkers
# --------------------------------------------------------------------------------------------

def _run(monkeypatch, **kwargs):
    """Three stratified walkers of four sweeps each, after a six-sweep adaptation walk.

    MD call `n` of the shared context displaces the ligand by 0.01 * n nm, so the adaptation
    walk uses calls 0-5 and walker `w` uses calls 6 + 4w to 9 + 4w.
    """
    monkeypatch.setattr(unified_ee, "_estimate",
                        lambda su, slw, K, kT, g: (0.0, (1.0, 1.0), 0.0))
    monkeypatch.setattr(unified_ee, "sampled_overlap_matrix", lambda *args, **kwargs: None)
    context = _Context([0.01 * n for n in range(40)], BOX)
    return unified_ee.run_unified_ee(
        _Fep(), context, temperature=298.15, n_sweep=12, n_md=1, temper=False,
        grid=(LADDER, [0.0, 0.0, 0.0]), adaptation_sweeps=6, production_mode="stratified",
        diagnostic_atoms=LIGAND, pose_alignment_atoms=RECEPTOR, structural_stride=1, **kwargs)


def test_retained_frames_are_pooled_with_walker_identity(monkeypatch):
    result = _run(monkeypatch, retain_frames=True, frame_stride=2)
    frames = result["retained_frames"]
    assert set(frames) == {"maximum_pose_rmsd_frame", "per_state_final", "stride_frames"}

    finals = frames["per_state_final"]
    assert [(row["walker"], row["state"]) for row in finals] == [(0, 0), (1, 1), (2, 2)]
    for row in finals:                                        # the walker's last MD call
        assert np.allclose(row["positions_nm"], _shifted(0.01 * (9 + 4 * row["walker"])))
        assert np.allclose(row["box_nm"], BOX_NM)

    series = frames["stride_frames"]
    assert [(row["walker"], row["sweep"]) for row in series] == [
        (0, 0), (0, 2), (1, 0), (1, 2), (2, 0), (2, 2)]
    for row in series:
        assert row["iteration"] == row["sweep"] and row["state"] == row["walker"]
        assert np.allclose(row["positions_nm"],
                           _shifted(0.01 * (6 + 4 * row["walker"] + row["sweep"])))

    worst = frames["maximum_pose_rmsd_frame"]                 # the last call of the last walker
    assert worst["rmsd_nm"] == pytest.approx(0.17)
    assert worst["state"] == 2 and worst["sweep"] == 3


def test_structural_series_is_reported_with_or_without_coordinates(monkeypatch):
    result = _run(monkeypatch)
    assert "retained_frames" not in result
    series = result["structural_series"]
    assert series["walker"] == [0] * 4 + [1] * 4 + [2] * 4
    assert series["sweep"] == [0, 1, 2, 3] * 3
    assert series["state"] == series["walker"]
    assert series["environment_aligned_pose_rmsd_nm"] == pytest.approx(
        [0.01 * n for n in range(6, 18)])
    summary = result["structural_diagnostics"]
    assert summary["diagnostic_atom_count"] == 3 and summary["alignment_atom_count"] == 3
    assert summary["environment_aligned_pose_rmsd"]["max_nm"] == pytest.approx(0.17)
    assert summary["environment_aligned_pose_rmsd"]["samples"] == 12


# --------------------------------------------------------------------------------------------
# The equilibrated endpoint frame and the option plumbing
# --------------------------------------------------------------------------------------------

def test_equilibrated_endpoint_frame_is_attached_to_the_retained_set():
    positions, box = np.ones((2, 3)), np.eye(3)
    alone = rbfe._with_equilibrated_frame(None, positions, box)
    assert set(alone) == {"equilibrated_endpoint"}
    assert alone["equilibrated_endpoint"]["positions_nm"] is positions
    assert alone["equilibrated_endpoint"]["box_nm"] is box

    existing = {"stride_frames": [1, 2]}
    merged = rbfe._with_equilibrated_frame(existing, positions, None)
    assert set(merged) == {"stride_frames", "equilibrated_endpoint"}
    assert merged["equilibrated_endpoint"]["box_nm"] is None
    assert existing == {"stride_frames": [1, 2]}              # the input is left alone
    assert rbfe._with_equilibrated_frame(existing, None, None) is existing


def test_frame_options_exist_at_every_level_of_the_call_chain():
    for function in (rbfe._run_relative_leg_act, unified_ee.run_unified_ee,
                     unified_ee.ee_walk):
        parameters = inspect.signature(function).parameters
        for name in ("retain_frames", "frame_stride", "structural_stride", "contact_groups"):
            assert name in parameters, f"{function.__name__} lacks {name}"

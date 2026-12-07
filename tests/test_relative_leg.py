"""The relative leg runner: what it builds, which options it accepts, how the tempered region
and the retry policy reach the sampler, and one short end-to-end run.

All of it runs on a hand-built six-atom hybrid: a four-atom core chain 0-1-2-3 with atom 4
present only in A and atom 5 only in B, both bonded to core atom 3.
"""
import os

# pymbar solves MBAR through JAX, which takes a GPU when it can see one. Keep it on the CPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import inspect  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import openmm as mm  # noqa: E402
import pytest  # noqa: E402
from openmm import unit  # noqa: E402

import act  # noqa: E402
from act import rbfe, unified_ee  # noqa: E402
from act.charge import relative_endpoint_charges  # noqa: E402
from act.factory import (LAMBDA_A_ELECTROSTATICS, LAMBDA_A_STERICS,  # noqa: E402
                         LAMBDA_B_ELECTROSTATICS, LAMBDA_B_STERICS, LAMBDA_CORE)
from act.poseabort import PoseAbortPolicy, PoseLostAbort  # noqa: E402

LIGAND_POSITIONS = np.array([
    [0.000, 0.000, 0.000], [0.125, 0.088, 0.000], [0.250, 0.000, 0.000],
    [0.375, 0.088, 0.000], [0.500, 0.000, 0.060], [0.440, 0.200, -0.080]])
LIGAND_BONDS = [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5)]
LIGAND_TORSIONS = [(0, 1, 2, 3), (1, 2, 3, 4), (1, 2, 3, 5)]


def _hybrid(n_environment=0, periodic=False, ion=None, charged=False):
    """The six-atom hybrid, optionally with a bonded environment chain and one bulk cation.

    Neutral at both endpoints unless `charged`, in which case A carries -1 and B is neutral.
    `ion` is "first" or "last": where the cation sits in the particle order.
    """
    shift = 1 if ion == "first" else 0
    ligand = [shift + i for i in range(6)]
    environment = [shift + 6 + i for i in range(n_environment)]
    n_particles = shift + 6 + n_environment + (1 if ion == "last" else 0)
    ion_index = {"first": 0, "last": n_particles - 1}.get(ion)

    masses = np.full(n_particles, 12.0)
    charges = np.zeros(n_particles)
    sigmas = np.full(n_particles, 0.30)
    epsilons = np.full(n_particles, 0.10)
    charges[ligand] = [-0.10, 0.05, -0.05, 0.20, -1.10 if charged else -0.10, -0.20]
    sigmas[ligand] = [0.34, 0.34, 0.34, 0.34, 0.32, 0.30]
    epsilons[ligand] = [0.40, 0.40, 0.40, 0.40, 0.50, 0.60]
    positions = np.zeros((n_particles, 3))
    positions[ligand] = LIGAND_POSITIONS
    for k, atom in enumerate(environment):
        positions[atom] = [1.5 + 0.125 * k, 0.088 * (k % 2), 1.0]
    if ion_index is not None:
        masses[ion_index], charges[ion_index] = 22.99, 1.0
        positions[ion_index] = [-1.5, 0.0, 0.0]

    system = mm.System()
    for mass in masses:
        system.addParticle(mass * unit.amu)
    bonds = [(shift + a, shift + b) for a, b in LIGAND_BONDS]
    bonds += list(zip(environment[:-1], environment[1:]))
    bond = mm.HarmonicBondForce()
    for a, b in bonds:
        bond.addBond(a, b, 0.153 * unit.nanometer,
                     250000.0 * unit.kilojoule_per_mole / unit.nanometer ** 2)
    system.addForce(bond)
    angle = mm.HarmonicAngleForce()
    for a, b, c in [(0, 1, 2), (1, 2, 3), (2, 3, 4), (2, 3, 5)]:
        angle.addAngle(shift + a, shift + b, shift + c, 1.911 * unit.radian,
                       500.0 * unit.kilojoule_per_mole / unit.radian ** 2)
    system.addForce(angle)
    torsion = mm.PeriodicTorsionForce()
    for a, b, c, d in LIGAND_TORSIONS:
        torsion.addTorsion(shift + a, shift + b, shift + c, shift + d, 3, 0.0 * unit.radian,
                           6.0 * unit.kilojoule_per_mole)
    system.addForce(torsion)
    nonbonded = mm.NonbondedForce()
    if periodic:
        nonbonded.setNonbondedMethod(mm.NonbondedForce.PME)
        nonbonded.setCutoffDistance(0.9 * unit.nanometer)
        edge = 3.0 * unit.nanometer
        system.setDefaultPeriodicBoxVectors(mm.Vec3(edge, 0, 0), mm.Vec3(0, edge, 0),
                                            mm.Vec3(0, 0, edge))
    else:
        nonbonded.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for q, s, e in zip(charges, sigmas, epsilons):
        nonbonded.addParticle(q, s * unit.nanometer, e * unit.kilojoule_per_mole)
    nonbonded.createExceptionsFromBonds(bonds, 0.8333, 0.5)
    system.addForce(nonbonded)

    # Core atom 3 changes its charge and Lennard-Jones parameters from A to B.
    morph = {ligand[3]: (0.30, 0.33, 0.45)}
    return SimpleNamespace(system=system, positions=positions * unit.nanometer, morph=morph,
                           unique_a=[ligand[4]], unique_b=[ligand[5]], ligand=ligand,
                           environment=environment, ion=ion_index)


def _leg(case, run, **kwargs):
    kwargs.setdefault("platform", "Reference")
    return rbfe.run_relative_leg(case.system, case.unique_a, case.unique_b, case.morph,
                                 case.positions, 298.15, run, **kwargs)


# --------------------------------------------------------------------------------------------
# The interface
# --------------------------------------------------------------------------------------------

def test_signature_of_the_leg_runner():
    parameters = inspect.signature(rbfe.run_relative_leg).parameters
    assert list(parameters) == [
        "system", "unique_A", "unique_B", "morph", "positions", "temperature", "run",
        "platform", "sampler", "act_kwargs", "coion", "pressure_bar", "barostat_frequency"]
    defaults = {name: p.default for name, p in parameters.items()
                if p.default is not inspect.Parameter.empty}
    assert defaults == {"platform": "CUDA", "sampler": "act", "act_kwargs": None,
                        "coion": "auto", "pressure_bar": 1.0, "barostat_frequency": 25}


def test_leg_runner_is_exported_at_package_level():
    assert act.run_relative_leg is rbfe.run_relative_leg


def test_build_only_returns_the_alchemical_system():
    case = _hybrid()
    built = _leg(case, run=False)
    assert set(built) == {"alch", "positions", "n_states"}
    assert built["n_states"] is None
    assert built["positions"] is case.positions
    system = built["alch"].system
    assert system.getNumParticles() == 6

    integrator = mm.VerletIntegrator(0.001 * unit.picosecond)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    parameters = set(context.getParameters())
    assert {LAMBDA_CORE, LAMBDA_A_STERICS, LAMBDA_A_ELECTROSTATICS,
            LAMBDA_B_STERICS, LAMBDA_B_ELECTROSTATICS} <= parameters
    context.setPositions(case.positions)
    energy = context.getState(getEnergy=True).getPotentialEnergy()
    assert np.isfinite(energy.value_in_unit(unit.kilojoule_per_mole))
    del context, integrator


def test_build_only_leaves_the_input_system_untouched():
    case = _hybrid(periodic=True)
    before = mm.XmlSerializer.serialize(case.system)
    _leg(case, run=False)
    assert mm.XmlSerializer.serialize(case.system) == before


@pytest.mark.parametrize("sampler", ["hrex", "independent", "fepplus_rest2", "ACT", None])
def test_only_the_act_sampler_can_be_run(sampler):
    with pytest.raises(ValueError, match="sampler must be 'act'"):
        _leg(_hybrid(), run=True, sampler=sampler)


def test_sampler_is_not_looked_at_when_only_building():
    assert _leg(_hybrid(), run=False, sampler="hrex")["n_states"] is None


def test_unknown_keyword_is_a_type_error():
    for run in (False, True):
        with pytest.raises(TypeError, match="n_decharge"):
            _leg(_hybrid(), run=run, n_decharge=4)


def test_unknown_sampling_option_is_a_type_error():
    with pytest.raises(TypeError, match="n_decharge"):
        _leg(_hybrid(), run=True, act_kwargs={"n_decharge": 4})


# --------------------------------------------------------------------------------------------
# Ensemble and net charge
# --------------------------------------------------------------------------------------------

def _barostats(system):
    return [force for force in system.getForces()
            if isinstance(force, mm.MonteCarloBarostat)]


def test_vacuum_leg_has_no_barostat():
    assert _barostats(_leg(_hybrid(), run=False)["alch"].system) == []


def test_periodic_leg_gets_one_barostat_at_the_requested_pressure():
    built = _leg(_hybrid(periodic=True), run=False, pressure_bar=2.0, barostat_frequency=40)
    barostats = _barostats(built["alch"].system)
    assert len(barostats) == 1
    assert barostats[0].getDefaultPressure().value_in_unit(unit.bar) == pytest.approx(2.0)
    assert barostats[0].getDefaultTemperature().value_in_unit(unit.kelvin) == pytest.approx(
        298.15)
    assert barostats[0].getFrequency() == 40


def test_charge_changing_edge_is_neutralised_by_an_existing_bulk_ion():
    """A is -1 with a +1 cation in the bulk; B is neutral, so the cation is switched off."""
    case = _hybrid(ion="last", charged=True)
    uncorrected = relative_endpoint_charges(_leg(case, run=False, coion=False)["alch"].system)
    assert uncorrected == pytest.approx((0.0, 1.0), abs=1e-9)
    built = _leg(case, run=False)                    # coion="auto"
    assert relative_endpoint_charges(built["alch"].system) == pytest.approx((0.0, 0.0),
                                                                           abs=1e-7)
    explicit = _leg(case, run=False, coion=case.ion)
    assert relative_endpoint_charges(explicit["alch"].system) == pytest.approx((0.0, 0.0),
                                                                              abs=1e-7)


@pytest.mark.xfail(strict=True, reason="a counter-ion at particle index 0 is ignored: the "
                   "index is compared with `in (False, None, 'auto')` and 0 == False")
def test_counter_ion_may_be_the_first_particle():
    case = _hybrid(ion="first", charged=True)
    assert case.ion == 0
    built = _leg(case, run=False)
    assert relative_endpoint_charges(built["alch"].system) == pytest.approx((0.0, 0.0),
                                                                           abs=1e-7)


def test_charge_changing_edge_without_a_bulk_ion_is_refused():
    with pytest.raises(ValueError, match="cannot be neutralized"):
        _leg(_hybrid(charged=True), run=False)


def test_counter_ion_must_be_an_atom_index():
    with pytest.raises(ValueError, match="atom index of an existing bulk counterion"):
        _leg(_hybrid(ion="last", charged=True), run=False, coion=True)


# --------------------------------------------------------------------------------------------
# What the runner hands to the sampler
# --------------------------------------------------------------------------------------------

@pytest.fixture()
def sampler_probe(monkeypatch):
    """Replace the ACT leg by a recorder, so only the runner's own logic executes."""
    calls = []

    def recorder(alch, ligand_atoms, positions, temperature, platform, **kwargs):
        calls.append({"alch": alch, "hot": list(ligand_atoms), "platform": platform,
                      "temperature": temperature, **kwargs})
        return {"dG": 1.25, "sampler": "act"}

    monkeypatch.setattr(rbfe, "_run_relative_leg_act", recorder)
    return calls


def test_default_tempered_region_is_the_whole_ligand(sampler_probe):
    case = _hybrid()
    result = _leg(case, run=True)
    call, = sampler_probe
    assert call["hot"] == case.ligand
    assert call["platform"] == "Reference" and call["temperature"] == 298.15
    assert call["diagnostic_atoms"] == sorted(case.morph)
    assert call["pose_alignment_atoms"] == []        # nothing to align on in vacuum
    assert call["pose_abort"] is None
    assert result["dG"] == 1.25 and result["success"] is True
    assert result["act_hot_region"]["mode"] == "whole_ligand"
    assert result["act_hot_atom_count"] == 6 and result["act_ligand_atom_count"] == 6
    assert result["endpoint_charges"] == pytest.approx((0.0, 0.0), abs=1e-9)
    assert result["uncorrected_endpoint_charges"] == pytest.approx((0.0, 0.0), abs=1e-9)
    assert result["counterion"] is None
    assert result["ensemble"] == "NVT" and result["pressure_bar"] is None


def test_periodic_leg_is_reported_as_constant_pressure(sampler_probe):
    result = _leg(_hybrid(periodic=True), run=True, pressure_bar=2.0)
    assert result["ensemble"] == "NPT" and result["pressure_bar"] == 2.0
    assert len(_barostats(sampler_probe[0]["alch"].system)) == 1


def test_counter_ion_is_reported_with_both_sets_of_endpoint_charges(sampler_probe):
    case = _hybrid(ion="last", charged=True)
    result = _leg(case, run=True)
    assert result["counterion"] == case.ion
    assert result["uncorrected_endpoint_charges"] == pytest.approx((0.0, 1.0), abs=1e-9)
    assert result["endpoint_charges"] == pytest.approx((0.0, 0.0), abs=1e-7)


def test_alchemical_region_narrows_the_tempered_atoms(sampler_probe):
    """Unique atoms plus the core atom they are attached to."""
    case = _hybrid()
    result = _leg(case, run=True, act_kwargs={"hot_region": "alchemical_region"})
    assert sampler_probe[0]["hot"] == [3, 4, 5]
    assert result["act_hot_region"]["mode"] == "alchemical_region"
    assert result["act_hot_atom_count"] == 3
    assert result["act_ligand_atom_count"] == 6      # still the whole bonded ligand


@pytest.mark.parametrize("mode", ["whole_ligand", "alchemical_region"])
def test_pose_is_measured_against_the_environment_whatever_is_tempered(sampler_probe, mode):
    case = _hybrid(n_environment=24)
    _leg(case, run=True, act_kwargs={"hot_region": mode})
    call, = sampler_probe
    assert call["pose_alignment_atoms"] == case.environment
    assert call["diagnostic_atoms"] == sorted(case.morph)
    assert not set(call["hot"]) & set(case.environment)


def test_a_small_environment_is_not_used_as_an_alignment_frame(sampler_probe):
    """Fewer than twenty bonded atoms is a solvent molecule, not a receptor."""
    _leg(_hybrid(n_environment=12), run=True)
    assert sampler_probe[0]["pose_alignment_atoms"] == []


def test_region_options_are_resolved_and_the_rest_is_forwarded(sampler_probe):
    options = {"hot_region": "ligand_minus_anchor", "anchor_atoms": [0],
               "include_region_hydrogens": False, "boundary_atoms": (),
               "region_topology": None, "n_sweep": 17, "seed": 3}
    before = dict(options)
    result = _leg(_hybrid(), run=True, act_kwargs=options)
    call, = sampler_probe
    assert call["hot"] == [1, 2, 3, 4, 5]            # everything but the anchor
    assert call["n_sweep"] == 17 and call["seed"] == 3
    for consumed in ("hot_region", "anchor_atoms", "include_region_hydrogens",
                     "boundary_atoms", "region_topology", "prest_atoms"):
        assert consumed not in call
    assert options == before                         # the caller's dict is not modified
    assert result["act_hot_region"]["anchor_atom_count"] == 1


def test_receptor_atoms_can_be_added_to_the_tempered_region(sampler_probe):
    case = _hybrid(n_environment=24)
    chosen = case.environment[:2]
    result = _leg(case, run=True, act_kwargs={"hot_region": "alchemical_plus_prest",
                                              "prest_atoms": chosen})
    assert sampler_probe[0]["hot"] == [3, 4, 5] + chosen
    assert result["act_hot_region"]["prest_atoms"] == chosen
    assert result["act_hot_atom_count"] == 5 and result["act_ligand_atom_count"] == 6


def test_an_invalid_region_stops_the_leg_before_sampling(sampler_probe):
    with pytest.raises(ValueError, match="unknown hot-region mode"):
        _leg(_hybrid(), run=True, act_kwargs={"hot_region": "everything"})
    with pytest.raises(ValueError, match="anchor_atoms"):
        _leg(_hybrid(), run=True, act_kwargs={"hot_region": "ligand_minus_anchor"})
    assert sampler_probe == []


def test_pose_abort_options_become_a_policy(sampler_probe):
    _leg(_hybrid(), run=True, act_kwargs={"pose_abort": {"thresholds_nm": {"near": 0.6},
                                                         "window": 7}})
    _leg(_hybrid(), run=True, act_kwargs={"pose_abort": {"thresholds_nm": {}}})
    policy = sampler_probe[0]["pose_abort"]
    assert isinstance(policy, PoseAbortPolicy) and policy.enabled
    assert sampler_probe[1]["pose_abort"] is None    # no thresholds, no abort


def test_a_lost_pose_is_a_labelled_outcome_not_an_exception(monkeypatch):
    verdict = {"abort": True, "retained_count": 0, "sweep": 12, "state": 3}

    def lose_the_pose(*args, **kwargs):
        raise PoseLostAbort(verdict)

    monkeypatch.setattr(rbfe, "_run_relative_leg_act", lose_the_pose)
    result = _leg(_hybrid(), run=True)
    assert result["status"] == "aborted_pose_lost" and result["success"] is False
    assert result["pose_abort"] == verdict
    assert result["dG_kJ_mol"] is None and result["n_states"] is None
    assert result["act_hot_atom_count"] == 6 and result["ensemble"] == "NVT"
    assert "dG" not in result


# --------------------------------------------------------------------------------------------
# What the ACT leg hands to the orchestration, and when it retries
# --------------------------------------------------------------------------------------------

class _Stop(RuntimeError):
    """Raised by the stand-in orchestration; not an instability, so it is never retried."""


@pytest.fixture()
def orchestration_probe(monkeypatch):
    """Replace `run_unified_ee` and choose what each call raises."""
    calls = []
    failures = []

    def recorder(fep, ctx, **kwargs):
        positions = ctx.getState(getPositions=True).getPositions().value_in_unit(
            unit.nanometer)
        calls.append({"fep": fep, "n_tempered": len(fep.tempered),
                      "positions": np.asarray(positions), **kwargs})
        raise (failures.pop(0) if failures else _Stop("stop here"))

    monkeypatch.setattr(unified_ee, "run_unified_ee", recorder)
    return SimpleNamespace(calls=calls, failures=failures)


QUICK = {"equil_steps": 10, "n_sweep": 30, "n_md": 10, "max_retries": 3}


def test_sampling_options_reach_the_orchestration(orchestration_probe):
    options = dict(QUICK, seed=5, bootstrap=7, n_walkers=2, adaptation_sweeps=20,
                   production_mode="stratified", stratified_replicates=2,
                   minimum_lambda_states=4, lam_build=0.4, frame_stride=5,
                   retain_frames=True, structural_stride=3, checkpoint_fractions=(0.5, 1.0),
                   max_production_nan_fraction=0.01,
                   contact_groups={"near": {"ligand": [0], "receptor": [1]}})
    with pytest.raises(_Stop):
        _leg(_hybrid(), run=True, act_kwargs=options)
    call, = orchestration_probe.calls
    assert call["temperature"] == 298.15
    for name in ("n_sweep", "n_md", "bootstrap", "n_walkers", "adaptation_sweeps",
                 "production_mode", "stratified_replicates", "lam_build", "frame_stride",
                 "retain_frames", "structural_stride", "checkpoint_fractions",
                 "max_production_nan_fraction", "contact_groups"):
        assert call[name] == options[name], name
    assert call["seed"] == 5
    assert call["K_min"] == 4 and call["auto_K"] is True
    assert call["frozen_production"] is True
    assert call["diagnostic_atoms"] == [3] and call["pose_alignment_atoms"] == []
    assert callable(call["context_factory"]) and callable(call["walker_initializer"])
    assert callable(call["phi"])                     # a ligand torsion is followed


def test_the_adaptation_walk_is_always_allowed_to_recover_its_start(orchestration_probe):
    """The warm-up ends at lambda = 0, which is what the gradual start recovery assumes."""
    with pytest.raises(_Stop):
        _leg(_hybrid(), run=True, act_kwargs=QUICK)
    assert orchestration_probe.calls[0]["adaptation_start_recovery"] is True


def test_warm_up_leaves_a_finite_relaxed_configuration(orchestration_probe):
    case = _hybrid()
    with pytest.raises(_Stop):
        _leg(case, run=True, act_kwargs=QUICK)
    positions = orchestration_probe.calls[0]["positions"]
    assert positions.shape == (6, 3) and np.isfinite(positions).all()
    start = np.asarray(case.positions.value_in_unit(unit.nanometer))
    assert not np.allclose(positions, start)         # minimised and equilibrated
    assert np.abs(positions - start).max() < 0.5     # but still the same molecule


@pytest.mark.parametrize("options, expected", [
    ({}, 3),                                          # whole ligand: all three torsions
    ({"hot_region": "ligand_minus_anchor", "anchor_atoms": [0]}, 2),
    ({"hot_region": "alchemical_region"}, 0),         # no torsion has four atoms in it
])
def test_tempered_region_decides_which_torsions_are_tempered(orchestration_probe, options,
                                                            expected):
    with pytest.raises(_Stop):
        _leg(_hybrid(), run=True, act_kwargs=dict(QUICK, **options))
    assert orchestration_probe.calls[0]["n_tempered"] == expected


def test_tempering_depth_and_grid_reach_the_hamiltonian(orchestration_probe):
    with pytest.raises(_Stop):
        _leg(_hybrid(), run=True,
             act_kwargs=dict(QUICK, rest_min=0.5, build_kwargs={"n_grid": 21}))
    fep = orchestration_probe.calls[0]["fep"]
    assert fep.n_grid == 21
    # Three tempered torsions of 6 kJ/mol: s_min = -(1 - rest_min) * 2 * 18 * 1.2 - 5.
    assert fep.s_min == pytest.approx(-(1.0 - 0.5) * 2.0 * 18.0 * 1.2 - 5.0)


def test_tempering_depth_is_an_option_at_every_level():
    assert "rest_min" in inspect.signature(rbfe._run_relative_leg_act).parameters
    assert "rest_min" in inspect.signature(unified_ee.RelativeEEFep.__init__).parameters


def test_an_unstable_run_is_retried_on_a_new_trajectory(orchestration_probe):
    orchestration_probe.failures.extend(
        [RuntimeError("Particle coordinate is NaN"),
         RuntimeError("free-energy estimate failed: both estimators returned non-finite")])
    with pytest.raises(_Stop):
        _leg(_hybrid(), run=True, act_kwargs=dict(QUICK, seed=5))
    seeds = [call["seed"] for call in orchestration_probe.calls]
    assert seeds == [5, 1005, 2005]                  # two retries, each on its own seed
    first, second = orchestration_probe.calls[:2]
    assert not np.allclose(first["positions"], second["positions"])   # fresh velocities


def test_retries_stop_at_the_limit(orchestration_probe):
    orchestration_probe.failures.extend([RuntimeError("Particle coordinate is NaN")] * 5)
    with pytest.raises(RuntimeError, match="NaN"):
        _leg(_hybrid(), run=True, act_kwargs=QUICK)
    assert len(orchestration_probe.calls) == QUICK["max_retries"]


def test_errors_that_are_not_instabilities_are_not_retried(orchestration_probe):
    orchestration_probe.failures.append(KeyError("lam_grid"))
    with pytest.raises(KeyError):
        _leg(_hybrid(), run=True, act_kwargs=QUICK)
    assert len(orchestration_probe.calls) == 1


def test_a_lost_pose_is_never_retried(orchestration_probe):
    """Its message contains "consecutive", which is also a retry keyword for instabilities."""
    verdict = {"abort": True, "reason": "2 consecutive windows below the retained minimum"}
    orchestration_probe.failures.append(PoseLostAbort(verdict))
    result = _leg(_hybrid(), run=True, act_kwargs=QUICK)
    assert len(orchestration_probe.calls) == 1
    assert result["status"] == "aborted_pose_lost" and result["pose_abort"] == verdict


# --------------------------------------------------------------------------------------------
# The binding workflow around the two legs
# --------------------------------------------------------------------------------------------

@pytest.fixture()
def binding_stubs(monkeypatch):
    """Stand-ins for preparation and assembly; the legs record what they are asked to run."""
    legs = []
    hybrid = mm.System()
    for _ in range(3):
        hybrid.addParticle(12.0 * unit.amu)
    monkeypatch.setattr(rbfe, "_prepare_hybrid", lambda a, b: (
        hybrid, [1], [2], np.zeros((3, 3)), {0: (0.0, 0.3, 0.1)}))
    monkeypatch.setattr(rbfe, "solvate_hybrid",
                        lambda *args, **kwargs: ("solvent system", "solvent positions", 10))
    monkeypatch.setattr(rbfe, "combine_protein_hybrid", lambda *args, **kwargs: (
        "complex system", "complex positions", 100, "complex topology"))

    def leg(system, unique_a, unique_b, morph, positions, temperature, run, **kwargs):
        legs.append(SimpleNamespace(system=system, unique_a=unique_a, unique_b=unique_b,
                                    morph=morph, run=run, kwargs=kwargs))
        return {"alch": None}

    monkeypatch.setattr(rbfe, "run_relative_leg", leg)
    return legs


POSED = SimpleNamespace(n_conformers=1)


def test_binding_run_has_no_receptor_region_argument():
    parameters = inspect.signature(rbfe.run_rbfe).parameters
    assert "prest_atoms" not in parameters
    assert {"temper_pocket", "pocket_cutoff_nm", "pocket_residues"} <= set(parameters)


def test_binding_run_needs_posed_ligands():
    with pytest.raises(ValueError, match="positioned"):
        rbfe.run_rbfe("protein", "c1ccccc1", "Cc1ccccc1")
    with pytest.raises(ValueError, match="positioned conformers"):
        rbfe.run_rbfe("protein", SimpleNamespace(n_conformers=0), POSED)


def test_both_legs_are_built_on_their_own_atom_numbering(binding_stubs):
    out = rbfe.run_rbfe("protein", POSED, POSED)
    solvent, complex_ = binding_stubs
    assert (solvent.system, complex_.system) == ("solvent system", "complex system")
    assert (solvent.unique_a, solvent.unique_b, list(solvent.morph)) == ([11], [12], [10])
    assert (complex_.unique_a, complex_.unique_b, list(complex_.morph)) == ([101], [102], [100])
    assert solvent.kwargs == {} and complex_.kwargs == {}
    assert solvent.run is False and complex_.run is False
    assert (out["n_core"], out["n_uniqueA"], out["n_uniqueB"]) == (1, 1, 1)
    assert set(out) >= {"solvent", "complex"} and "ddG_bind" not in out


def test_pocket_tempering_reaches_only_the_complex_leg(binding_stubs, monkeypatch):
    seen = {}

    def nearby(topology, positions, ligand, cutoff_nm):
        seen.update(topology=topology, ligand=ligand, cutoff_nm=cutoff_nm)
        return [(7, 8), (8, 9)]

    monkeypatch.setattr(rbfe, "pocket_chi_bonds", nearby)
    out = rbfe.run_rbfe("protein", POSED, POSED, temper_pocket=True, pocket_cutoff_nm=0.5,
                        leg_kwargs={"platform": "Reference", "act_kwargs": {"n_sweep": 9}})
    solvent, complex_ = binding_stubs
    assert seen == {"topology": "complex topology", "ligand": [100, 101, 102],
                    "cutoff_nm": 0.5}
    # No sampler has to be named for the pocket bonds to be passed on.
    assert solvent.kwargs == {"platform": "Reference", "act_kwargs": {"n_sweep": 9}}
    assert complex_.kwargs == {"platform": "Reference", "act_kwargs": {
        "n_sweep": 9, "build_kwargs": {"hot_bonds": [(7, 8), (8, 9)]}}}
    assert out["n_pocket_bonds"] == 2
    assert out["act_targeted_pocket_torsion_cv"]["selector"] == "cutoff_all_nearby_chi_bonds"


def test_named_pocket_residues_replace_the_distance_selection(binding_stubs, monkeypatch):
    from act import restregion
    seen = {}

    def named(topology, positions, ligand, residues, *, cutoff_nm):
        seen.update(residues=residues, ligand=ligand)
        return ((4, 5),), {"selector": "named residues"}

    monkeypatch.setattr(restregion, "select_pocket_chi_bonds", named)
    monkeypatch.setattr(rbfe, "pocket_chi_bonds", lambda *args, **kwargs: pytest.fail(
        "the distance selection must not run when residues are named"))
    out = rbfe.run_rbfe("protein", POSED, POSED, temper_pocket=True,
                        pocket_residues=("ARG10",))
    assert seen == {"residues": ("ARG10",), "ligand": [100, 101, 102]}
    assert binding_stubs[1].kwargs["act_kwargs"]["build_kwargs"]["hot_bonds"] == ((4, 5),)
    assert out["act_targeted_pocket_torsion_cv"] == {"selector": "named residues"}


def test_binding_free_energy_is_complex_minus_solvent(binding_stubs, monkeypatch):
    results = iter([{"dG": 3.0, "sigma": 0.3}, {"dG": 5.5, "sigma": 0.4}])
    monkeypatch.setattr(rbfe, "run_relative_leg", lambda *args, **kwargs: next(results))
    out = rbfe.run_rbfe("protein", POSED, POSED, run=True)
    assert out["ddG_bind"] == pytest.approx(2.5)     # solvent leg runs first
    assert out["ddG_sigma"] == pytest.approx(0.5)    # the two errors add in quadrature


# --------------------------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_relative_leg_runs_end_to_end_on_the_reference_platform():
    """A complete ACT leg in vacuum: pilot, adaptation, frozen production, estimate."""
    minimum_states = 4
    result = _leg(_hybrid(), run=True, platform="Reference", act_kwargs=dict(
        n_sweep=30, n_md=10, equil_steps=200, bootstrap=5, n_walkers=2,
        adaptation_sweeps=20, production_mode="stratified",
        minimum_lambda_states=minimum_states, max_retries=1, seed=7, dt_ps=0.002))
    assert result["success"] is True
    assert result["sampler"] == "act"
    assert np.isfinite(result["dG"]) and np.isfinite(result["dG_mbar"])
    assert result["n_states"] >= minimum_states
    assert len(result["N_k"]) == result["n_states"]
    assert all(count > 0 for count in result["N_k"])
    assert isinstance(result["convergence"], dict) and result["convergence"]
